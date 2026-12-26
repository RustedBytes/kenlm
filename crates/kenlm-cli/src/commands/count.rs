use std::fs;
use std::io::{self, BufRead, Read, Write};

use clap::{Arg, ArgAction, Command};

use crate::commands::shared::{
    add_text_input_args, string_arg, validate_text_input_args, with_text_input_reader,
};

pub fn count_ngrams_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("count_ngrams", String::as_str);
    let matches = match add_text_input_args(
        Command::new("count_ngrams")
            .disable_help_flag(true)
            .arg(Arg::new("order").short('o').long("order").num_args(1)),
    )
    .arg(
        Arg::new("help")
            .short('h')
            .long("help")
            .action(ArgAction::SetTrue),
    )
    .try_get_matches_from(args.clone())
    {
        Ok(matches) => matches,
        Err(err) => {
            eprintln!("{err}");
            count_usage(program);
            return 2;
        }
    };
    if matches.get_flag("help") {
        count_usage(program);
        return 0;
    }
    let order = if let Some(raw) = matches.get_one::<String>("order") {
        match raw.parse::<usize>() {
            Ok(value) if value > 0 => value,
            _ => {
                eprintln!("{program}: order must be a positive integer");
                return 2;
            }
        }
    } else {
        count_usage(program);
        return 2;
    };
    let text_path = string_arg(&matches, "text");
    let text_dir = string_arg(&matches, "text-dir");
    let text_field = string_arg(&matches, "text-field");
    if !validate_text_input_args(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
    ) {
        return 2;
    }

    log::info!(
        "starting count_ngrams: order={} text_path={} text_dir={}",
        order,
        text_path.as_deref().unwrap_or("<stdin>"),
        text_dir.as_deref().unwrap_or("")
    );
    let counts = with_text_input_reader(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
        |reader| count_ngrams_from_reader(program, reader, order),
    );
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

pub fn dump_counts_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("dump_counts", String::as_str);
    let matches = match Command::new("dump_counts")
        .disable_help_flag(true)
        .arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("counts")
                .num_args(1)
                .required_unless_present("help"),
        )
        .arg(
            Arg::new("vocabulary")
                .num_args(1)
                .required_unless_present("help"),
        )
        .arg(
            Arg::new("order")
                .num_args(1)
                .required_unless_present("help"),
        )
        .try_get_matches_from(args.clone())
    {
        Ok(matches) => matches,
        Err(err) => {
            eprintln!("{err}");
            eprintln!("usage: {program} counts vocabulary order");
            eprintln!(
                "The counts file contains order many 4-byte vocabulary ids followed by an 8-byte count per record."
            );
            return 2;
        }
    };
    if matches.get_flag("help") {
        eprintln!("usage: {program} counts vocabulary order");
        eprintln!(
            "The counts file contains order many 4-byte vocabulary ids followed by an 8-byte count per record."
        );
        return 0;
    }

    let counts_path = matches
        .get_one::<String>("counts")
        .expect("required by clap");
    let vocab_path = matches
        .get_one::<String>("vocabulary")
        .expect("required by clap");
    let order = match matches
        .get_one::<String>("order")
        .expect("required by clap")
        .parse::<usize>()
    {
        Ok(order) if order > 0 => order,
        _ => {
            eprintln!("{program}: order must be a positive integer");
            return 2;
        }
    };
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

pub(crate) fn count_usage(program: &str) {
    eprintln!(
        "usage: {program} -o ORDER [--text CORPUS | --text_dir DIR --text_field FIELD] < corpus"
    );
    eprintln!(
        "Rust count_ngrams prints text counts as: count<TAB>ngram. --text_dir reads .jsonl, .ndjson, and .parquet files from FIELD."
    );
}
