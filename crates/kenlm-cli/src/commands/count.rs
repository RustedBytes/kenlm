use std::fs;
use std::io::{self, BufRead, Read, Write};

use clap::Parser;

use crate::commands::shared::{TextInput, parse_args, positive_integer, with_text_input_reader};

/// Count the n-grams of a text and print them as "count<TAB>ngram"
#[derive(Debug, Parser)]
#[command(name = "count_ngrams", version)]
struct CountNgramsArgs {
    /// Length of the longest n-grams
    #[arg(short, long, value_name = "N", value_parser = positive_integer)]
    order: usize,
    #[command(flatten)]
    input: TextInput,
}

pub fn count_ngrams_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<CountNgramsArgs>(args, "count_ngrams") {
        Ok((program, options)) => count_ngrams(&program, &options),
        Err(status) => status,
    }
}

fn count_ngrams(program: &str, options: &CountNgramsArgs) -> i32 {
    let order = options.order;
    log::info!(
        "starting count_ngrams: order={} text_path={} text_dir={}",
        order,
        options.input.path(),
        options.input.directory()
    );
    let counts = with_text_input_reader(program, &options.input, |reader| {
        count_ngrams_from_reader(program, reader, order)
    });
    let Some(counts) = counts else {
        return 1;
    };
    for (ngram, count) in counts {
        println!("{count}\t{}", ngram.join(" "));
    }
    log::info!("finished count_ngrams");
    0
}

fn count_ngrams_from_reader<R: BufRead + ?Sized>(
    program: &str,
    reader: &mut R,
    order: usize,
) -> Option<kenlm_build::CountMap> {
    match kenlm_build::count_ngrams(reader, order) {
        Ok(counts) => Some(counts),
        Err(err) => {
            eprintln!("{program}: failed to read corpus: {err}");
            None
        }
    }
}

/// Print a binary file with counts as text
///
/// The file has records of ORDER 4-byte vocabulary ids followed by an 8-byte count.
#[derive(Debug, Parser)]
#[command(name = "dump_counts", version)]
struct DumpCountsArgs {
    /// File with counts
    #[arg(value_name = "COUNTS")]
    counts: String,
    /// File with the words by id, each followed by a NUL byte
    #[arg(value_name = "VOCABULARY")]
    vocabulary: String,
    /// Length of the n-grams in the file
    #[arg(value_name = "ORDER", value_parser = positive_integer)]
    order: usize,
}

pub fn dump_counts_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<DumpCountsArgs>(args, "dump_counts") {
        Ok((program, options)) => dump_counts(&program, &options),
        Err(status) => status,
    }
}

fn dump_counts(program: &str, options: &DumpCountsArgs) -> i32 {
    let DumpCountsArgs {
        counts: counts_path,
        vocabulary: vocab_path,
        order,
    } = options;
    let order = *order;
    log::info!("starting dump_counts: counts={counts_path} vocabulary={vocab_path} order={order}");
    let vocab_bytes = match fs::read(vocab_path) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("{program}: failed to read vocabulary {vocab_path}: {err}");
            return 1;
        }
    };
    let vocab = vocab_bytes
        .split(|byte| *byte == 0)
        .filter(|word| !word.is_empty())
        .map(|word| String::from_utf8_lossy(word).into_owned())
        .collect::<Vec<_>>();
    if vocab.is_empty() {
        eprintln!("{program}: vocabulary is empty");
        return 1;
    }

    let mut input = match fs::File::open(counts_path) {
        Ok(file) => file,
        Err(err) => {
            eprintln!("{program}: failed to read counts {counts_path}: {err}");
            return 1;
        }
    };
    let record_len = order
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(8))
        .expect("record length overflow");
    let mut record = vec![0_u8; record_len];
    let stdout = io::stdout();
    let mut out = stdout.lock();
    loop {
        let mut filled = 0usize;
        while filled < record.len() {
            match input.read(&mut record[filled..]) {
                Ok(0) if filled == 0 => return 0,
                Ok(0) => {
                    eprintln!(
                        "{program}: counts file ended with an incomplete record of {filled} byte(s)"
                    );
                    return 1;
                }
                Ok(read) => filled += read,
                Err(err) => {
                    eprintln!("{program}: failed to read counts {counts_path}: {err}");
                    return 1;
                }
            }
        }

        for word_idx in 0..order {
            let offset = word_idx * 4;
            let id = u32::from_le_bytes(
                record[offset..offset + 4]
                    .try_into()
                    .expect("fixed record slice"),
            ) as usize;
            let Some(word) = vocab.get(id) else {
                eprintln!(
                    "{program}: vocab id {id} is larger than the vocabulary size {}",
                    vocab.len()
                );
                return 1;
            };
            if write!(out, "{word} ").is_err() {
                return 1;
            }
        }
        let count_offset = order * 4;
        let count = u64::from_le_bytes(
            record[count_offset..count_offset + 8]
                .try_into()
                .expect("fixed count slice"),
        );
        if writeln!(out, "{count}").is_err() {
            return 1;
        }
    }
}
