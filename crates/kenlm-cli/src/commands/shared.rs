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
