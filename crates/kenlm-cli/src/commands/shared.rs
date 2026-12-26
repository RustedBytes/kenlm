use std::fs;
use std::io::{self, BufRead, BufReader};

use clap::error::ErrorKind;
use clap::{Args, Parser};

use crate::commands::tabular::TabularDirCorpusReader;

/// Returns the program name and its options. `Err` holds the exit status after
/// printing an error, or the help if it was requested.
pub(crate) fn parse_args<T: Parser>(
    args: impl IntoIterator<Item = String>,
    default_program: &str,
) -> Result<(String, T), i32> {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or(default_program, String::as_str);
    match T::try_parse_from(&args) {
        Ok(options) => Ok((program.to_owned(), options)),
        Err(error) => Err(report(&error)),
    }
}

/// Reports options that are valid only on their own. Returns the exit status.
pub(crate) fn usage_error<T: Parser>(message: impl std::fmt::Display) -> i32 {
    report(&T::command().error(ErrorKind::ValueValidation, message))
}

fn report(error: &clap::Error) -> i32 {
    // There is nowhere else to report that this failed.
    let _ = error.print();
    error.exit_code()
}

pub(crate) fn positive_integer(raw: &str) -> Result<usize, &'static str> {
    match raw.parse() {
        Ok(value) if value > 0 => Ok(value),
        _ => Err("must be a positive integer"),
    }
}

/// Limits the threads of rayon. The default is one per processor.
pub(crate) fn configure_threads(program: &str, threads: Option<usize>) -> Result<(), i32> {
    let Some(threads) = threads else {
        return Ok(());
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .map_err(|err| {
            eprintln!("{program}: failed to configure --threads {threads}: {err}");
            1
        })
}

/// Where to read text from. The default is stdin.
#[derive(Args, Debug)]
pub(crate) struct TextInput {
    /// Read text from this file instead of stdin
    #[arg(long, value_name = "FILE", conflicts_with = "text_dir")]
    pub(crate) text: Option<String>,
    /// Read text from the .jsonl, .ndjson and .parquet files in this directory
    #[arg(long = "text_dir", value_name = "DIR", requires = "text_field")]
    pub(crate) text_dir: Option<String>,
    /// Field with the text in the files of --text_dir
    #[arg(long = "text_field", value_name = "FIELD", requires = "text_dir")]
    pub(crate) text_field: Option<String>,
}

impl TextInput {
    /// For log messages.
    pub(crate) fn path(&self) -> &str {
        self.text.as_deref().unwrap_or("<stdin>")
    }

    /// For log messages.
    pub(crate) fn directory(&self) -> &str {
        self.text_dir.as_deref().unwrap_or_default()
    }
}

pub(crate) fn with_text_input_reader<T>(
    program: &str,
    input: &TextInput,
    callback: impl FnOnce(&mut dyn BufRead) -> Option<T>,
) -> Option<T> {
    match &input.text {
        Some(path) => {
            let input = match fs::File::open(path) {
                Ok(input) => input,
                Err(err) => {
                    eprintln!("{program}: failed to read text {path}: {err}");
                    return None;
                }
            };
            let mut reader = BufReader::new(input);
            callback(&mut reader)
        }
        None => {
            if let Some(path) = &input.text_dir {
                let mut reader = match TabularDirCorpusReader::open(
                    path,
                    input.text_field.as_deref().unwrap_or_default(),
                ) {
                    Ok(reader) => reader,
                    Err(err) => {
                        eprintln!("{program}: failed to read --text_dir {path}: {err}");
                        return None;
                    }
                };
                callback(&mut reader)
            } else {
                let stdin = io::stdin();
                let mut reader = stdin.lock();
                callback(&mut reader)
            }
        }
    }
}

pub(crate) fn collect_text_input_lines(program: &str, input: &TextInput) -> Option<Vec<String>> {
    with_text_input_reader(program, input, |reader| match read_lines(reader) {
        Ok(lines) => Some(lines),
        Err(err) => {
            eprintln!("{program}: failed to read corpus: {err}");
            None
        }
    })
}

pub(crate) fn process_text_input_lines(
    program: &str,
    input: &TextInput,
    mut callback: impl FnMut(String) -> bool,
) -> bool {
    with_text_input_reader(program, input, |reader| {
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => return Some(true),
                Ok(_) => {
                    trim_line_end(&mut line);
                    if !callback(line.clone()) {
                        return None;
                    }
                }
                Err(err) => {
                    eprintln!("{program}: failed to read corpus: {err}");
                    return None;
                }
            }
        }
    })
    .unwrap_or(false)
}

/// Calls `callback` with many lines at once, joined by newlines.
///
/// A batch from a stream has only what is there already, so that programs can
/// write a line and wait for the answer.
pub(crate) fn process_text_input_batches(
    program: &str,
    input: &TextInput,
    mut callback: impl FnMut(&str) -> bool,
) -> bool {
    const BATCH_SIZE: usize = 1 << 20;
    // Rows of tables arrive in small pieces.
    let batch_size = if input.text_dir.is_some() {
        BATCH_SIZE
    } else {
        1
    };
    with_text_input_reader(program, input, |reader| {
        // Large reads bypass the smaller buffer of `reader`.
        let mut reader = BufReader::with_capacity(BATCH_SIZE, reader);
        let mut batch = Vec::new();
        loop {
            let error = read_batch(&mut reader, batch_size, &mut batch).err();
            let last = error.is_some() || !batch.ends_with(b"\n");
            let valid = match std::str::from_utf8(&batch) {
                Ok(text) => text.len(),
                Err(error) => {
                    let valid = &batch[..error.valid_up_to()];
                    valid
                        .iter()
                        .rposition(|byte| *byte == b'\n')
                        .map_or(0, |end| end + 1)
                }
            };
            let text = std::str::from_utf8(&batch[..valid]).unwrap_or_default();
            if !text.is_empty() && !callback(text) {
                return None;
            }
            let error = error.or_else(|| {
                (valid < batch.len()).then(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "stream did not contain valid UTF-8",
                    )
                })
            });
            if let Some(error) = error {
                eprintln!("{program}: failed to read corpus: {error}");
                return None;
            }
            if last {
                return Some(true);
            }
        }
    })
    .unwrap_or(false)
}

/// Replaces `batch` by at least `size` bytes of whole lines, or by the rest of
/// the input.
fn read_batch(reader: &mut impl BufRead, size: usize, batch: &mut Vec<u8>) -> io::Result<()> {
    batch.clear();
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            return Ok(());
        }
        let lines = available.iter().rposition(|byte| *byte == b'\n');
        match lines {
            Some(end) if batch.len() + end + 1 >= size => {
                batch.extend_from_slice(&available[..=end]);
                reader.consume(end + 1);
                return Ok(());
            }
            _ => {
                let length = available.len();
                batch.extend_from_slice(available);
                reader.consume(length);
            }
        }
    }
}

fn read_lines(reader: &mut dyn BufRead) -> io::Result<Vec<String>> {
    let mut lines = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        trim_line_end(&mut line);
        lines.push(line.clone());
    }
    Ok(lines)
}

fn trim_line_end(line: &mut String) {
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
}

/// The line without its end.
pub(crate) fn without_line_end(line: &str) -> &str {
    match line.strip_suffix('\n') {
        Some(line) => line.strip_suffix('\r').unwrap_or(line),
        None => line,
    }
}

pub fn unsupported_main(command: &str, area: &str) -> i32 {
    eprintln!("{command}: Rust {area} port is scaffolded but not implemented yet");
    1
}

pub(crate) fn parse_lmplz_size(raw: &str) -> std::result::Result<usize, String> {
    if raw.is_empty() {
        return Err("size must not be empty".to_owned());
    }
    if let Some(percent) = raw.strip_suffix('%') {
        let percent = percent
            .parse::<usize>()
            .map_err(|_| format!("invalid percentage size {raw}"))?;
        return Ok((percent.max(1) * 1024 * 1024).max(1));
    }
    let (number, multiplier) = match raw.as_bytes().last().copied() {
        Some(b'b') => (&raw[..raw.len() - 1], 1usize),
        Some(b'K' | b'k') => (&raw[..raw.len() - 1], 1024usize),
        Some(b'M' | b'm') => (&raw[..raw.len() - 1], 1024usize.pow(2)),
        Some(b'G' | b'g') => (&raw[..raw.len() - 1], 1024usize.pow(3)),
        Some(byte) if byte.is_ascii_digit() => (raw, 1024usize),
        _ => return Err(format!("invalid size {raw}")),
    };
    let value = number
        .parse::<usize>()
        .map_err(|_| format!("invalid size {raw}"))?;
    value
        .checked_mul(multiplier)
        .ok_or_else(|| format!("size {raw} is too large"))
}

#[cfg(test)]
mod tests {
    use std::io::BufReader;

    use super::read_batch;

    #[test]
    fn batches_have_whole_lines_and_everything() {
        let text = "one\n\nthree and more\nfour\r\nlast";
        for size in 1..40 {
            for capacity in 1..40 {
                let mut reader = BufReader::with_capacity(capacity, text.as_bytes());
                let mut batch = Vec::new();
                let mut all = Vec::new();
                loop {
                    read_batch(&mut reader, size, &mut batch).unwrap();
                    all.extend_from_slice(&batch);
                    if !batch.ends_with(b"\n") {
                        break;
                    }
                    assert!(batch.len() >= size);
                }
                assert_eq!(all, text.as_bytes());
            }
        }
    }
}
