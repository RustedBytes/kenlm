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
/// Sorted records are read ahead by this many, which processors share.
const BATCH_RECORDS: usize = 1 << 14;
/// Runs merged at once. More runs are first merged into longer ones.
pub(crate) const MERGE_FAN_IN: usize = 128;

/// The first three words of a key followed by the position of the record. This
/// resolves most comparisons without touching the record itself.
type SortKey = u128;
const LEADING_WORDS: usize = 3;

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
        let mut source = Source::Memory(MemoryRun {
            data: std::mem::take(&mut self.data),
            order,
            next: 0,
        });
        spill.write_run(self.layout, &mut source)?;
        if let Source::Memory(memory) = source {
            self.data = memory.data;
            self.data.clear();
        }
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
            batch: Vec::new(),
            position: 0,
            last: vec![0; width],
        };
        sorted.source.fill(self.layout, &mut sorted.batch)?;
        Ok(sorted)
    }
}

fn sorted_positions(data: &[u32], layout: RecordLayout) -> Vec<u32> {
    let width = layout.width();
    let mut order: Vec<SortKey> = data
        .par_chunks_exact(width)
        .enumerate()
        .map(|(index, record)| {
            let mut words = [0; LEADING_WORDS];
            let lead = layout.key.min(LEADING_WORDS);
            words[..lead].copy_from_slice(&record[..lead]);
            words
                .into_iter()
                .chain([index as u32])
                .fold(0, |key, word| key << u32::BITS | SortKey::from(word))
        })
        .collect();
    if layout.key <= LEADING_WORDS {
        order.par_sort_unstable();
    } else {
        let rest = |key: SortKey| {
            let start = key as u32 as usize * width;
            &data[start + LEADING_WORDS..start + layout.key]
        };
        order.par_sort_unstable_by(|left, right| {
            (left >> u32::BITS)
                .cmp(&(right >> u32::BITS))
                .then_with(|| rest(*left).cmp(rest(*right)))
        });
    }
    order.par_iter().map(|key| *key as u32).collect()
}

/// Sorted records with duplicates combined according to the layout.
pub(crate) struct SortedRecords {
    layout: RecordLayout,
    source: Source,
    /// Empty only at the end.
    batch: Vec<u32>,
    /// Start of the upcoming record in the batch.
    position: usize,
    /// The last record of the batch before.
    last: Vec<u32>,
}

impl SortedRecords {
    pub(crate) fn peek(&self) -> Option<&[u32]> {
        self.batch
            .get(self.position..self.position + self.layout.width())
    }

    pub(crate) fn next(&mut self) -> io::Result<Option<&[u32]>> {
        let start = self.position;
        let end = start + self.layout.width();
        if end > self.batch.len() {
            return Ok(None);
        }
        if end < self.batch.len() {
            self.position = end;
            return Ok(Some(&self.batch[start..end]));
        }
        self.last.copy_from_slice(&self.batch[start..end]);
        self.advance()?;
        Ok(Some(&self.last))
    }

    /// Moves the upcoming records to `batch`, or none at the end.
    pub(crate) fn next_batch(&mut self, batch: &mut Vec<u32>) -> io::Result<()> {
        batch.clear();
        batch.extend_from_slice(&self.batch[self.position..]);
        self.advance()
    }

    fn advance(&mut self) -> io::Result<()> {
        self.position = 0;
        self.source.fill(self.layout, &mut self.batch)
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
    /// Replaces the contents of `batch` with the next records.
    fn fill(&mut self, layout: RecordLayout, batch: &mut Vec<u32>) -> io::Result<()> {
        match self {
            Self::Memory(run) => {
                run.fill(layout, batch);
                Ok(())
            }
            Self::Merge(merge) => merge.fill(layout, batch),
        }
    }
}

struct MemoryRun {
    data: Vec<u32>,
    order: Vec<u32>,
    next: usize,
}

impl MemoryRun {
    fn record(&self, layout: RecordLayout, position: usize) -> Option<&[u32]> {
        let start = *self.order.get(position)? as usize * layout.width();
        self.data.get(start..start + layout.width())
    }

    fn fill(&mut self, layout: RecordLayout, batch: &mut Vec<u32>) {
        let width = layout.width();
        let end = self.order.len().min(self.next + BATCH_RECORDS);
        let positions = &self.order[self.next..end];
        batch.resize(positions.len() * width, 0);
        // Records are all over the memory, so most time is spent waiting for it.
        batch
            .par_chunks_mut(BATCH_RECORDS / 8 * width)
            .zip(positions.par_chunks(BATCH_RECORDS / 8))
            .for_each(|(records, positions)| {
                for (record, position) in records.chunks_exact_mut(width).zip(positions) {
                    let start = *position as usize * width;
                    record.copy_from_slice(&self.data[start..start + width]);
                }
            });
        self.next = end;
        if !layout.sum_counts || batch.is_empty() {
            return;
        }

        let mut last = 0;
        for start in (width..batch.len()).step_by(width) {
            let (before, record) = batch.split_at_mut(start);
            if before[last..last + layout.key] == record[..layout.key] {
                add_count(&mut before[last..last + width], &record[..width]);
            } else {
                last += width;
                batch.copy_within(start..start + width, last);
            }
        }
        batch.truncate(last + width);
        while let Some(record) = self.record(layout, self.next)
            && record[..layout.key] == batch[last..last + layout.key]
        {
            add_count(&mut batch[last..], record);
            self.next += 1;
        }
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

    /// Appends one run. Equal records have been combined, so that repeated
    /// n-grams take up space only once per run.
    fn write_run(&mut self, layout: RecordLayout, source: &mut Source) -> io::Result<()> {
        let start = self.offset;
        let mut buffer = Vec::with_capacity(WRITE_BYTES + layout.width() * WORD);
        let mut batch = Vec::new();
        loop {
            source.fill(layout, &mut batch)?;
            if batch.is_empty() {
                break;
            }
            for words in batch.chunks(WRITE_BYTES / WORD) {
                buffer.extend(words.iter().flat_map(|word| word.to_le_bytes()));
                self.flush(&mut buffer)?;
            }
        }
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
        let merge = Merge::open(&spill.file, runs, layout, budget)?;
        merged.write_run(layout, &mut Source::Merge(merge))?;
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

    fn fill(&mut self, layout: RecordLayout, batch: &mut Vec<u32>) -> io::Result<()> {
        let width = layout.width();
        batch.clear();
        while let Some(top) = self.heap.first_mut() {
            let record = &top.words[top.position..top.position + width];
            let last = batch.len().saturating_sub(width);
            if layout.sum_counts
                && !batch.is_empty()
                && batch[last..last + layout.key] == record[..layout.key]
            {
                add_count(&mut batch[last..], record);
            } else if batch.len() == BATCH_RECORDS * width {
                break;
            } else {
                batch.extend_from_slice(record);
            }
            top.position += width;
            if top.position == top.words.len() && !top.refill()? {
                self.heap.swap_remove(0);
            }
            self.sift_down(0, layout.key);
        }
        Ok(())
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
    fn equal_records_are_combined_across_batches() {
        let count = 5 * BATCH_RECORDS;
        for budget in [usize::MAX, 1 << 20] {
            let sorted = collect(count, budget);
            assert_eq!(sorted.len(), 9 * 9 * 9, "budget {budget}");
            assert_eq!(
                sorted.iter().map(|(_, count)| count).sum::<u64>(),
                count as u64
            );
        }
    }

    #[test]
    fn records_are_the_same_one_by_one_and_in_batches() {
        let layout = RecordLayout {
            key: 1,
            payload: 0,
            sum_counts: false,
        };
        let count = 2 * BATCH_RECORDS as u32 + 5;
        for budget in [usize::MAX, 1 << 16] {
            let mut sorter = Sorter::new(layout, &std::env::temp_dir().join("kenlm"), budget);
            for word in (0..count).rev() {
                sorter.push(&[word]).unwrap();
            }
            let mut sorted = sorter.finish().unwrap();
            let mut words = Vec::new();
            for _ in 0..BATCH_RECORDS + 1 {
                assert_eq!(sorted.peek(), Some([words.len() as u32].as_slice()));
                words.extend_from_slice(sorted.next().unwrap().unwrap());
            }
            let mut batch = Vec::new();
            loop {
                sorted.next_batch(&mut batch).unwrap();
                if batch.is_empty() {
                    break;
                }
                words.extend_from_slice(&batch);
            }
            assert!(words.into_iter().eq(0..count));
            assert!(sorted.peek().is_none() && sorted.next().unwrap().is_none());
        }
    }

    #[test]
    fn empty_sort_yields_nothing() {
        assert!(collect(0, 1024).is_empty());
    }
}
