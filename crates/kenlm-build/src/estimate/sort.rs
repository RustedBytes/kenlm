//! External merge sort over fixed-width `u32` records.
//!
//! A record is a key followed by a payload. Records are ordered
//! lexicographically by key, so callers choose an n-gram order (suffix,
//! context, prefix) by choosing how they lay words out in the key.

use std::cmp::Ordering;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use rayon::prelude::*;

const WORD: usize = size_of::<u32>();
const MIN_READ_BYTES: usize = 16 * 1024;
const MAX_READ_BYTES: usize = 1024 * 1024;
const WRITE_BYTES: usize = 256 * 1024;
/// Runs merged at once. More runs are first merged into longer ones.
pub(crate) const MERGE_FAN_IN: usize = 128;

/// A record position together with its leading key words, which resolves most
/// comparisons without touching the record itself.
type SortKey = (u64, u32);

#[derive(Clone, Copy, Debug)]
pub(crate) struct RecordLayout {
    pub(crate) key: usize,
    pub(crate) payload: usize,
    /// Adds up the trailing `u64` count of records with equal keys.
    pub(crate) sum_counts: bool,
}

impl RecordLayout {
    fn width(self) -> usize {
        self.key + self.payload
    }
}

pub(crate) fn put_u64(words: &mut [u32], value: u64) {
    words[0] = value as u32;
    words[1] = (value >> 32) as u32;
}

pub(crate) fn get_u64(words: &[u32]) -> u64 {
    u64::from(words[0]) | (u64::from(words[1]) << 32)
}

pub(crate) struct Sorter {
    layout: RecordLayout,
    temp_prefix: PathBuf,
    max_records: usize,
    data: Vec<u32>,
    spill: Option<SpillWriter>,
}

impl Sorter {
    pub(crate) fn new(layout: RecordLayout, temp_prefix: &Path, budget_bytes: usize) -> Self {
        let record_bytes = layout.width() * WORD + size_of::<SortKey>();
        Self {
            layout,
            temp_prefix: temp_prefix.to_path_buf(),
            max_records: (budget_bytes / record_bytes).clamp(1, u32::MAX as usize),
            data: Vec::new(),
            spill: None,
        }
    }

    pub(crate) fn push(&mut self, record: &[u32]) -> io::Result<()> {
        debug_assert_eq!(record.len(), self.layout.width());
        let limit = self.max_records.saturating_mul(self.layout.width());
        if self.data.len() >= limit {
            self.spill()?;
        }
        if self.data.len() + record.len() > self.data.capacity() {
            // Plain doubling could overshoot the budget by a factor of two.
            let wanted = (self.data.capacity() * 2)
                .max(1024 * record.len())
                .min(limit);
            self.data
                .reserve_exact(wanted.max(self.data.len() + record.len()) - self.data.len());
        }
        self.data.extend_from_slice(record);
        Ok(())
    }

    fn spill(&mut self) -> io::Result<()> {
        let order = sorted_positions(&self.data, self.layout);
        let spill = match &mut self.spill {
            Some(spill) => spill,
            None => self.spill.insert(SpillWriter::create(&self.temp_prefix)?),
        };
        let mut memory = MemoryRun {
            data: std::mem::take(&mut self.data),
            order,
            next: 0,
        };
        spill.write_run(self.layout, |record| memory.next(self.layout, record))?;
        memory.data.clear();
        self.data = memory.data;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> io::Result<SortedRecords> {
        let width = self.layout.width();
        let source = if self.spill.is_none() {
            let order = sorted_positions(&self.data, self.layout);
            self.data.shrink_to_fit();
            Source::Memory(MemoryRun {
                data: self.data,
                order,
                next: 0,
            })
        } else {
            if !self.data.is_empty() {
                self.spill()?;
            }
            let budget = self.max_records.saturating_mul(width * WORD);
            drop(std::mem::take(&mut self.data));
            let Some(mut spill) = self.spill.take() else {
                return Err(io::Error::other("sort spill disappeared"));
            };
            while spill.runs.len() > MERGE_FAN_IN {
                spill = merge_pass(&spill, self.layout, &self.temp_prefix, budget)?;
            }
            Source::Merge(Merge::open(&spill.file, &spill.runs, self.layout, budget)?)
        };
        let mut sorted = SortedRecords {
            layout: self.layout,
            source,
            current: vec![0; width],
            upcoming: vec![0; width],
            has_upcoming: false,
        };
        sorted.has_upcoming = sorted.source.next(self.layout, &mut sorted.upcoming)?;
        Ok(sorted)
    }
}

fn sorted_positions(data: &[u32], layout: RecordLayout) -> Vec<SortKey> {
    let width = layout.width();
    let lead = layout.key.min(2);
    let mut order: Vec<SortKey> = data
        .chunks_exact(width)
        .enumerate()
        .map(|(index, record)| {
            let first = u64::from(record[0]) << 32;
            let second = if lead == 2 { u64::from(record[1]) } else { 0 };
            (first | second, index as u32)
        })
        .collect();
    order.par_sort_unstable_by(|left, right| {
        left.0.cmp(&right.0).then_with(|| {
            let left = left.1 as usize * width;
            let right = right.1 as usize * width;
            data[left + lead..left + layout.key].cmp(&data[right + lead..right + layout.key])
        })
    });
    order
}

/// Sorted records with duplicates combined according to the layout.
pub(crate) struct SortedRecords {
    layout: RecordLayout,
    source: Source,
    current: Vec<u32>,
    upcoming: Vec<u32>,
    has_upcoming: bool,
}

impl SortedRecords {
    pub(crate) fn peek(&self) -> Option<&[u32]> {
        self.has_upcoming.then_some(self.upcoming.as_slice())
    }

    pub(crate) fn next(&mut self) -> io::Result<Option<&[u32]>> {
        if !self.has_upcoming {
            return Ok(None);
        }
        std::mem::swap(&mut self.current, &mut self.upcoming);
        self.has_upcoming = self.source.next(self.layout, &mut self.upcoming)?;
        while self.layout.sum_counts
            && self.has_upcoming
            && self.current[..self.layout.key] == self.upcoming[..self.layout.key]
        {
            add_count(&mut self.current, &self.upcoming);
            self.has_upcoming = self.source.next(self.layout, &mut self.upcoming)?;
        }
        Ok(Some(&self.current))
    }
}

fn add_count(target: &mut [u32], source: &[u32]) {
    let at = target.len() - 2;
    let total = get_u64(&target[at..]) + get_u64(&source[at..]);
    put_u64(&mut target[at..], total);
}

enum Source {
    Memory(MemoryRun),
    Merge(Merge),
}

impl Source {
    fn next(&mut self, layout: RecordLayout, record: &mut [u32]) -> io::Result<bool> {
        match self {
            Self::Memory(run) => run.next(layout, record),
            Self::Merge(merge) => merge.next(layout, record),
        }
    }
}

struct MemoryRun {
    data: Vec<u32>,
    order: Vec<SortKey>,
    next: usize,
}

impl MemoryRun {
    fn next(&mut self, layout: RecordLayout, record: &mut [u32]) -> io::Result<bool> {
        let Some(&(_, index)) = self.order.get(self.next) else {
            return Ok(false);
        };
        let start = index as usize * layout.width();
        record.copy_from_slice(&self.data[start..start + layout.width()]);
        self.next += 1;
        Ok(true)
    }
}

/// Byte range of one sorted run inside a spill file.
#[derive(Clone, Copy)]
struct Run {
    start: u64,
    end: u64,
}

struct SpillWriter {
    file: Arc<TempFile>,
    runs: Vec<Run>,
    offset: u64,
}

impl SpillWriter {
    fn create(temp_prefix: &Path) -> io::Result<Self> {
        Ok(Self {
            file: Arc::new(TempFile::create(temp_prefix)?),
            runs: Vec::new(),
            offset: 0,
        })
    }

    /// Appends one run, combining equal neighbours so that repeated n-grams
    /// take up space only once per run.
    fn write_run(
        &mut self,
        layout: RecordLayout,
        mut next: impl FnMut(&mut [u32]) -> io::Result<bool>,
    ) -> io::Result<()> {
        let start = self.offset;
        let mut buffer = Vec::with_capacity(WRITE_BYTES + layout.width() * WORD);
        let mut pending = vec![0; layout.width()];
        let mut record = vec![0; layout.width()];
        let mut has_pending = next(&mut pending)?;
        while has_pending {
            has_pending = next(&mut record)?;
            if has_pending && layout.sum_counts && record[..layout.key] == pending[..layout.key] {
                add_count(&mut pending, &record);
                continue;
            }
            for word in &pending {
                buffer.extend_from_slice(&word.to_le_bytes());
            }
            if buffer.len() >= WRITE_BYTES {
                self.flush(&mut buffer)?;
            }
            std::mem::swap(&mut pending, &mut record);
        }
        self.flush(&mut buffer)?;
        self.runs.push(Run {
            start,
            end: self.offset,
        });
        Ok(())
    }

    fn flush(&mut self, buffer: &mut Vec<u8>) -> io::Result<()> {
        write_all_at(&self.file.file, buffer, self.offset)?;
        self.offset += buffer.len() as u64;
        buffer.clear();
        Ok(())
    }
}

fn merge_pass(
    spill: &SpillWriter,
    layout: RecordLayout,
    temp_prefix: &Path,
    budget: usize,
) -> io::Result<SpillWriter> {
    log::info!(
        "merging {} sorted runs before the final pass",
        spill.runs.len()
    );
    let mut merged = SpillWriter::create(temp_prefix)?;
    for runs in spill.runs.chunks(MERGE_FAN_IN) {
        let mut merge = Merge::open(&spill.file, runs, layout, budget)?;
        merged.write_run(layout, |record| merge.next(layout, record))?;
    }
    Ok(merged)
}

/// K-way merge that keeps the readers in a binary min-heap by current key.
struct Merge {
    heap: Vec<RunReader>,
}

impl Merge {
    fn open(
        file: &Arc<TempFile>,
        runs: &[Run],
        layout: RecordLayout,
        budget: usize,
    ) -> io::Result<Self> {
        let width_bytes = layout.width() * WORD;
        let read_bytes = (budget / runs.len().max(1)).clamp(MIN_READ_BYTES, MAX_READ_BYTES);
        let read_bytes = (read_bytes / width_bytes).max(1) * width_bytes;
        let mut heap = Vec::with_capacity(runs.len());
        for run in runs {
            let mut reader = RunReader {
                file: Arc::clone(file),
                run: *run,
                bytes: Vec::new(),
                words: Vec::new(),
                position: 0,
                read_bytes,
            };
            if reader.refill()? {
                heap.push(reader);
            }
        }
        let mut merge = Self { heap };
        for index in (0..merge.heap.len() / 2).rev() {
            merge.sift_down(index, layout.key);
        }
        Ok(merge)
    }

    fn next(&mut self, layout: RecordLayout, record: &mut [u32]) -> io::Result<bool> {
        let Some(top) = self.heap.first_mut() else {
            return Ok(false);
        };
        let width = layout.width();
        record.copy_from_slice(&top.words[top.position..top.position + width]);
        top.position += width;
        if top.position == top.words.len() && !top.refill()? {
            self.heap.swap_remove(0);
        }
        self.sift_down(0, layout.key);
        Ok(true)
    }

    fn sift_down(&mut self, mut index: usize, key: usize) {
        loop {
            let left = 2 * index + 1;
            if left >= self.heap.len() {
                return;
            }
            let right = left + 1;
            let child = if right < self.heap.len()
                && self.heap[right].compare(&self.heap[left], key) == Ordering::Less
            {
                right
            } else {
                left
            };
            if self.heap[child].compare(&self.heap[index], key) != Ordering::Less {
                return;
            }
            self.heap.swap(index, child);
            index = child;
        }
    }
}

struct RunReader {
    file: Arc<TempFile>,
    run: Run,
    bytes: Vec<u8>,
    words: Vec<u32>,
    position: usize,
    read_bytes: usize,
}

impl RunReader {
    fn compare(&self, other: &Self, key: usize) -> Ordering {
        self.words[self.position..self.position + key]
            .cmp(&other.words[other.position..other.position + key])
    }

    fn refill(&mut self) -> io::Result<bool> {
        self.position = 0;
        self.words.clear();
        let len = (self.run.end - self.run.start).min(self.read_bytes as u64) as usize;
        if len == 0 {
            return Ok(false);
        }
        self.bytes.resize(len, 0);
        read_exact_at(&self.file.file, &mut self.bytes, self.run.start)?;
        self.run.start += len as u64;
        let (words, _) = self.bytes.as_chunks::<WORD>();
        self.words
            .extend(words.iter().map(|bytes| u32::from_le_bytes(*bytes)));
        Ok(true)
    }
}

/// Temporary file that never outlives the process: on Unix it is unlinked
/// right after creation, elsewhere it is removed on drop.
struct TempFile {
    file: File,
    path: Option<PathBuf>,
}

impl TempFile {
    fn create(prefix: &Path) -> io::Result<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let prefix = if prefix.is_dir() {
            prefix.join("kenlm")
        } else {
            prefix.to_path_buf()
        };
        loop {
            let mut path = prefix.clone().into_os_string();
            path.push(format!(
                ".sort.{}.{}",
                std::process::id(),
                NEXT_ID.fetch_add(1, AtomicOrdering::Relaxed)
            ));
            let path = PathBuf::from(path);
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => {
                    let path = if cfg!(unix) {
                        fs::remove_file(&path)?;
                        None
                    } else {
                        Some(path)
                    };
                    return Ok(Self { file, path });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => {
                    return Err(io::Error::new(
                        error.kind(),
                        format!("cannot create temporary file {}: {error}", path.display()),
                    ));
                }
            }
        }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(path) = &self.path
            && let Err(error) = fs::remove_file(path)
        {
            log::warn!("failed to remove {}: {error}", path.display());
        }
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, bytes: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, bytes, offset)
}

#[cfg(unix)]
fn write_all_at(file: &File, bytes: &[u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut bytes: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let read = std::os::windows::fs::FileExt::seek_read(file, bytes, offset)?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        bytes = &mut bytes[read..];
        offset += read as u64;
    }
    Ok(())
}

#[cfg(windows)]
fn write_all_at(file: &File, mut bytes: &[u8], mut offset: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let written = std::os::windows::fs::FileExt::seek_write(file, bytes, offset)?;
        if written == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[written..];
        offset += written as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(records: usize, budget: usize) -> Vec<(Vec<u32>, u64)> {
        let layout = RecordLayout {
            key: 3,
            payload: 2,
            sum_counts: true,
        };
        let prefix = std::env::temp_dir().join("kenlm-sorter-test");
        let mut sorter = Sorter::new(layout, &prefix, budget);
        let mut state = 7_u32;
        for _ in 0..records {
            let mut record = [0; 5];
            for word in &mut record[..3] {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *word = (state >> 16) % 9;
            }
            put_u64(&mut record[3..], 1);
            sorter.push(&record).unwrap();
        }
        let mut sorted = sorter.finish().unwrap();
        let mut output = Vec::new();
        while let Some(record) = sorted.next().unwrap() {
            output.push((record[..3].to_vec(), get_u64(&record[3..])));
        }
        output
    }

    #[test]
    fn spilled_sort_matches_in_memory_sort() {
        let in_memory = collect(5000, usize::MAX);
        assert!(in_memory.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(in_memory.iter().map(|(_, count)| count).sum::<u64>(), 5000);
        // 36 bytes per record: 10 records a run needs several merge passes.
        for budget in [1, 360, 36_000] {
            assert_eq!(collect(5000, budget), in_memory, "budget {budget}");
        }
    }

    #[test]
    fn empty_sort_yields_nothing() {
        assert!(collect(0, 1024).is_empty());
    }
}
