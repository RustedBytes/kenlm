use std::cmp::Ordering as CmpOrdering;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::estimate::count::TokenInterner;
use crate::estimate::error::CountError;

pub(crate) fn cleanup_spilled_count_paths<'a>(paths: impl IntoIterator<Item = &'a PathBuf>) {
    for path in paths {
        if let Err(error) = fs::remove_file(path)
            && error.kind() != io::ErrorKind::NotFound
        {
            log::warn!(
                "failed to remove spilled count chunk {}: {}",
                path.display(),
                error
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn write_count_chunk(path: &Path, chunk: &[Vec<String>]) -> Result<(), CountError> {
    let mut builder = CountChunkBuilder::with_capacity(chunk.len());
    for ngram in chunk {
        builder.push_strings(ngram);
    }
    builder.sort();
    write_compact_count_chunk(path, &builder)
}

#[derive(Default)]
pub(crate) struct CountChunkBuilder {
    interner: TokenInterner,
    ngrams: Vec<Vec<u32>>,
}

impl CountChunkBuilder {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            interner: TokenInterner::default(),
            ngrams: Vec::with_capacity(capacity),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.ngrams.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ngrams.is_empty()
    }

    pub(crate) fn push(&mut self, words: &[&str]) {
        let ngram = words
            .iter()
            .map(|word| self.interner.intern(word))
            .collect::<Vec<_>>();
        self.ngrams.push(ngram);
    }

    #[cfg(test)]
    fn push_strings(&mut self, words: &[String]) {
        let ngram = words
            .iter()
            .map(|word| self.interner.intern(word))
            .collect::<Vec<_>>();
        self.ngrams.push(ngram);
    }

    pub(crate) fn sort(&mut self) {
        let interner = &self.interner;
        self.ngrams
            .par_sort_unstable_by(|left, right| compare_interned_ngrams(left, right, interner));
    }
}

fn compare_interned_ngrams(left: &[u32], right: &[u32], interner: &TokenInterner) -> CmpOrdering {
    for (left_id, right_id) in left.iter().zip(right.iter()) {
        match interner.word(*left_id).cmp(interner.word(*right_id)) {
            CmpOrdering::Equal => {}
            ordering => return ordering,
        }
    }
    left.len().cmp(&right.len())
}

const COUNT_CHUNK_MAGIC: &[u8; 8] = b"KLCNT001";

pub(crate) fn write_compact_count_chunk(
    path: &Path,
    chunk: &CountChunkBuilder,
) -> Result<(), CountError> {
    let mut file = fs::File::create(path)?;
    file.write_all(COUNT_CHUNK_MAGIC)?;
    write_u64(&mut file, chunk.interner.words.len() as u64)?;
    for word in &chunk.interner.words {
        let bytes = word.as_bytes();
        write_u64(&mut file, bytes.len() as u64)?;
        file.write_all(bytes)?;
    }
    let mut idx = 0usize;
    while idx < chunk.ngrams.len() {
        let mut count = 1_u64;
        while idx + (count as usize) < chunk.ngrams.len()
            && chunk.ngrams[idx + count as usize] == chunk.ngrams[idx]
        {
            count += 1;
        }
        write_u64(&mut file, count)?;
        write_u64(&mut file, chunk.ngrams[idx].len() as u64)?;
        for id in &chunk.ngrams[idx] {
            file.write_all(&id.to_le_bytes())?;
        }
        idx += count as usize;
    }
    Ok(())
}

fn write_u64<W: Write>(writer: &mut W, value: u64) -> io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

fn read_u64<R: Read>(reader: &mut R) -> io::Result<Option<u64>> {
    let mut bytes = [0_u8; 8];
    let mut read = 0usize;
    while read < bytes.len() {
        match reader.read(&mut bytes[read..])? {
            0 if read == 0 => return Ok(None),
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated count chunk",
                ));
            }
            n => read += n,
        }
    }
    Ok(Some(u64::from_le_bytes(bytes)))
}

pub(crate) fn write_count_record<W: Write>(
    writer: &mut W,
    ngram: &[String],
    count: u64,
) -> io::Result<()> {
    write!(writer, "{count}")?;
    for word in ngram {
        write!(writer, "\t{word}")?;
    }
    writeln!(writer)
}

enum CountChunkReaderMode {
    Compact {
        reader: BufReader<fs::File>,
        words: Vec<String>,
    },
    Text {
        lines: io::Lines<BufReader<fs::File>>,
    },
}

pub(crate) struct CountChunkReader {
    path: PathBuf,
    mode: CountChunkReaderMode,
}

impl CountChunkReader {
    pub(crate) fn open(path: &PathBuf) -> Result<Self, CountError> {
        let mut file = fs::File::open(path)?;
        let mut magic = [0_u8; 8];
        let bytes_read = file.read(&mut magic)?;
        file.seek(SeekFrom::Start(0))?;
        if bytes_read < magic.len() || &magic != COUNT_CHUNK_MAGIC {
            return Ok(Self {
                path: path.clone(),
                mode: CountChunkReaderMode::Text {
                    lines: BufReader::new(file).lines(),
                },
            });
        }
        let mut reader = BufReader::new(file);
        reader.read_exact(&mut magic)?;
        if &magic != COUNT_CHUNK_MAGIC {
            return Err(CountError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid count chunk header in {}", path.display()),
            )));
        }
        let word_count = read_required_u64(&mut reader, path, "word count")?;
        let mut words = Vec::with_capacity(usize::try_from(word_count).unwrap_or(usize::MAX));
        for _ in 0..word_count {
            let len = read_required_u64(&mut reader, path, "word length")?;
            let len = usize::try_from(len).map_err(|_| {
                CountError::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("word length too large in {}", path.display()),
                ))
            })?;
            let mut bytes = vec![0_u8; len];
            reader.read_exact(&mut bytes)?;
            let word = String::from_utf8(bytes).map_err(|error| {
                CountError::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid UTF-8 in {}: {error}", path.display()),
                ))
            })?;
            words.push(word);
        }
        Ok(Self {
            path: path.clone(),
            mode: CountChunkReaderMode::Compact { reader, words },
        })
    }

    pub(crate) fn next_record(&mut self) -> Result<Option<(Vec<String>, u64)>, CountError> {
        match &mut self.mode {
            CountChunkReaderMode::Text { lines } => {
                let Some(line) = lines.next() else {
                    return Ok(None);
                };
                parse_count_chunk_line(&self.path, &line?).map(Some)
            }
            CountChunkReaderMode::Compact { reader, words } => {
                let Some(count) = read_u64(reader)? else {
                    return Ok(None);
                };
                let len = read_required_u64(reader, &self.path, "n-gram length")?;
                let len = usize::try_from(len).map_err(|_| {
                    CountError::Io(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("n-gram length too large in {}", self.path.display()),
                    ))
                })?;
                if len == 0 {
                    return Err(CountError::Io(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("empty n-gram in {}", self.path.display()),
                    )));
                }
                let mut ngram = Vec::with_capacity(len);
                for _ in 0..len {
                    let mut id_bytes = [0_u8; 4];
                    reader.read_exact(&mut id_bytes)?;
                    let id = u32::from_le_bytes(id_bytes) as usize;
                    let word = words.get(id).ok_or_else(|| {
                        CountError::Io(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("word id {id} out of range in {}", self.path.display()),
                        ))
                    })?;
                    ngram.push(word.clone());
                }
                Ok(Some((ngram, count)))
            }
        }
    }
}

fn read_required_u64<R: Read>(reader: &mut R, path: &Path, field: &str) -> Result<u64, CountError> {
    read_u64(reader)?.ok_or_else(|| {
        CountError::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("missing {field} in {}", path.display()),
        ))
    })
}

#[derive(Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct CountChunkRecord {
    pub(crate) ngram: Vec<String>,
    pub(crate) source: usize,
    pub(crate) count: u64,
}

fn parse_count_chunk_line(path: &Path, line: &str) -> Result<(Vec<String>, u64), CountError> {
    let mut fields = line.split('\t');
    let raw_count = fields.next().unwrap_or_default();
    let count = raw_count.parse::<u64>().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid count {raw_count:?} in {}", path.display()),
        )
    })?;
    let ngram = fields.map(ToOwned::to_owned).collect::<Vec<_>>();
    if ngram.is_empty() {
        return Err(CountError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("empty n-gram in {}", path.display()),
        )));
    }
    Ok((ngram, count))
}
