use std::fs;
use std::io::{self, BufRead, BufReader};

use clap::{Arg, Command};

use crate::commands::tabular::TabularDirCorpusReader;

pub(crate) fn string_arg(matches: &clap::ArgMatches, id: &str) -> Option<String> {
    matches.get_one::<String>(id).cloned()
}

pub(crate) fn string_values(matches: &clap::ArgMatches, id: &str) -> Vec<String> {
    matches
        .get_many::<String>(id)
        .map_or_default(|values| values.cloned().collect())
}

/// Returns the exit status after reporting an invalid value.
pub(crate) fn positive_integer(
    program: &str,
    matches: &clap::ArgMatches,
    id: &str,
    label: &str,
) -> Result<Option<usize>, i32> {
    let Some(raw) = matches.get_one::<String>(id) else {
        return Ok(None);
    };
    match raw.parse::<usize>() {
        Ok(value) if value > 0 => Ok(Some(value)),
        _ => {
            eprintln!("{program}: {label} must be a positive integer");
            Err(2)
        }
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

pub(crate) fn add_text_input_args(command: Command) -> Command {
    command
        .arg(Arg::new("text").long("text").num_args(1))
        .arg(Arg::new("text-dir").long("text_dir").num_args(1))
        .arg(Arg::new("text-field").long("text_field").num_args(1))
}

pub(crate) fn validate_text_input_args(
    program: &str,
    text_path: Option<&str>,
    text_dir: Option<&str>,
    text_field: Option<&str>,
) -> bool {
    if text_path.is_some() && text_dir.is_some() {
        eprintln!("{program}: use only one of --text or --text_dir");
        return false;
    }
    if text_dir.is_some() && text_field.is_none() {
        eprintln!("{program}: --text_dir requires --text_field");
        return false;
    }
    if text_dir.is_none() && text_field.is_some() {
        eprintln!("{program}: --text_field requires --text_dir");
        return false;
    }
    true
}

pub(crate) fn with_text_input_reader<T>(
    program: &str,
    text_path: Option<&str>,
    text_dir: Option<&str>,
    text_field: Option<&str>,
    callback: impl FnOnce(&mut dyn BufRead) -> Option<T>,
) -> Option<T> {
    match text_path {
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
            if let Some(path) = text_dir {
                let mut reader =
                    match TabularDirCorpusReader::open(path, text_field.unwrap_or_default()) {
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

pub(crate) fn collect_text_input_lines(
    program: &str,
    text_path: Option<&str>,
    text_dir: Option<&str>,
    text_field: Option<&str>,
) -> Option<Vec<String>> {
    with_text_input_reader(
        program,
        text_path,
        text_dir,
        text_field,
        |reader| match read_lines(reader) {
            Ok(lines) => Some(lines),
            Err(err) => {
                eprintln!("{program}: failed to read corpus: {err}");
                None
            }
        },
    )
}

pub(crate) fn process_text_input_lines(
    program: &str,
    text_path: Option<&str>,
    text_dir: Option<&str>,
    text_field: Option<&str>,
    mut callback: impl FnMut(String) -> bool,
) -> bool {
    with_text_input_reader(program, text_path, text_dir, text_field, |reader| {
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
    text_path: Option<&str>,
    text_dir: Option<&str>,
    text_field: Option<&str>,
    mut callback: impl FnMut(&str) -> bool,
) -> bool {
    const BATCH_SIZE: usize = 1 << 20;
    // Rows of tables arrive in small pieces.
    let batch_size = if text_dir.is_some() { BATCH_SIZE } else { 1 };
    with_text_input_reader(program, text_path, text_dir, text_field, |reader| {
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
