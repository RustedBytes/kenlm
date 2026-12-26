use std::fs;
use std::io;

use clap::{Arg, ArgAction, Command};
use kenlm_core::Model;

use crate::commands::shared::{collect_text_input_lines, string_arg, string_values};

pub fn interpolate_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("interpolate", String::as_str);
    let matches = match Command::new("interpolate")
        .disable_help_flag(true)
        .arg(Arg::new("model").short('m').long("model").num_args(1..))
        .arg(Arg::new("weight").short('w').long("weight").num_args(1..))
        .arg(Arg::new("tuning").short('t').long("tuning").num_args(1))
        .arg(Arg::new("text-dir").long("text_dir").num_args(1))
        .arg(Arg::new("text-field").long("text_field").num_args(1))
        .arg(
            Arg::new("just-tune")
                .long("just_tune")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("temp-prefix")
                .short('T')
                .long("temp_prefix")
                .num_args(1),
        )
        .arg(
            Arg::new("memory")
                .short('S')
                .long("memory")
                .alias("sort_block")
                .num_args(1)
                .action(ArgAction::Append),
        )
        .arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .action(ArgAction::SetTrue),
        )
        .arg(Arg::new("extra").num_args(0..).allow_hyphen_values(true))
        .try_get_matches_from(args.clone())
    {
        Ok(matches) => matches,
        Err(err) => {
            eprintln!("{err}");
            interpolate_usage(program);
            return 2;
        }
    };
    if matches.get_flag("help") {
        interpolate_usage(program);
        return 0;
    }
    if matches.contains_id("extra") && !string_values(&matches, "extra").is_empty() {
        interpolate_usage(program);
        return 2;
    }
    let model_paths = string_values(&matches, "model");
    let tuning_file = string_arg(&matches, "tuning");
    let tuning_text_dir = string_arg(&matches, "text-dir");
    let tuning_text_field = string_arg(&matches, "text-field");
    let just_tune = matches.get_flag("just-tune");
    if tuning_file.is_some() && tuning_text_dir.is_some() {
        eprintln!("{program}: provide -t/--tuning xor --text_dir, not both");
        return 2;
    }
    if tuning_text_dir.is_some() && tuning_text_field.is_none() {
        eprintln!("{program}: --text_dir requires --text_field");
        return 2;
    }
    if tuning_text_dir.is_none() && tuning_text_field.is_some() {
        eprintln!("{program}: --text_field requires --text_dir");
        return 2;
    }
    let has_tuning_input = tuning_file.is_some() || tuning_text_dir.is_some();
    let mut weights = Vec::<f64>::new();
    for raw in string_values(&matches, "weight") {
        if let Ok(weight) = raw.parse::<f64>() {
            weights.push(weight);
        } else {
            eprintln!("{program}: invalid weight {raw}");
            return 2;
        }
    }
    if model_paths.is_empty() || (weights.is_empty() && !has_tuning_input) {
        interpolate_usage(program);
        return 2;
    }
    if !weights.is_empty() && has_tuning_input {
        eprintln!("{program}: provide weights xor tuning input, not both");
        return 2;
    }
    if just_tune && !has_tuning_input {
        eprintln!("{program}: --just_tune requires -t/--tuning or --text_dir");
        return 2;
    }

    let use_intermediate = model_paths.iter().all(|path| {
        let marker = format!("{path}.kenlm_intermediate");
        std::path::Path::new(&marker).exists()
    });
    log::info!(
        "starting interpolate: models={} use_intermediate={} tuning_file={} tuning_text_dir={} just_tune={}",
        model_paths.len(),
        use_intermediate,
        tuning_file.as_deref().unwrap_or(""),
        tuning_text_dir.as_deref().unwrap_or(""),
        just_tune
    );
    let mut models = Vec::new();
    if !use_intermediate {
        models.reserve(model_paths.len());
        for path in &model_paths {
            match Model::load(path) {
                Ok(model) => models.push(model),
                Err(err) => {
                    eprintln!("{program}: failed to read model {path}: {err}");
                    return 1;
                }
            }
        }
    }
    if has_tuning_input {
        let lines = match tuning_file {
            Some(path) => {
                let heldout = match fs::read_to_string(&path) {
                    Ok(text) => text,
                    Err(err) => {
                        eprintln!("{program}: failed to read tuning file {path}: {err}");
                        return 1;
                    }
                };
                heldout.lines().map(ToOwned::to_owned).collect::<Vec<_>>()
            }
            None => match collect_text_input_lines(
                program,
                None,
                tuning_text_dir.as_deref(),
                tuning_text_field.as_deref(),
            ) {
                Some(lines) => lines,
                None => return 1,
            },
        };
        weights = if use_intermediate {
            match kenlm_interpolate::tune_weights_from_intermediate_heldout(
                &model_paths,
                lines.iter(),
            ) {
                Ok(weights) => weights,
                Err(err) => {
                    eprintln!("{program}: {err}");
                    return 1;
                }
            }
        } else {
            match kenlm_interpolate::tune_weights_from_heldout(&models, lines.iter()) {
                Ok(weights) => weights,
                Err(err) => {
                    eprintln!("{program}: {err}");
                    return 1;
                }
            }
        };
        if just_tune {
            println!(
                "{}",
                weights
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            return 0;
        }
    }
    let (entries, order) = if use_intermediate {
        let entries =
            match kenlm_interpolate::linear_interpolate_intermediate(&model_paths, &weights) {
                Ok(entries) => entries,
                Err(err) => {
                    eprintln!("{program}: {err}");
                    return 1;
                }
            };
        let order = model_paths
            .iter()
            .filter_map(|path| {
                kenlm_interpolate::read_intermediate(path)
                    .ok()
                    .map(|model| model.order)
            })
            .max()
            .unwrap_or(1);
        (entries, order)
    } else {
        let entries = match kenlm_interpolate::linear_interpolate(&models, &weights) {
            Ok(entries) => entries,
            Err(err) => {
                eprintln!("{program}: {err}");
                return 1;
            }
        };
        let order = models.iter().map(Model::order).max().unwrap_or(1);
        (entries, order)
    };
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    if let Err(err) = kenlm_core::write_arpa_entries(order, entries.iter(), &mut handle) {
        eprintln!("{program}: failed to write ARPA: {err}");
        return 1;
    }
    log::info!(
        "finished interpolate: order={} entries={} weights={:?}",
        order,
        entries.len(),
        weights
    );
    0
}

fn interpolate_usage(program: &str) {
    eprintln!(
        "usage: {program} -m MODEL... (-w WEIGHT... | -t HELDOUT | --text_dir DIR --text_field FIELD [--just_tune]) [-T TEMP] [-S MEMORY] [--sort_block SIZE] > model.arpa"
    );
    eprintln!(
        "Rust interpolate performs normalized linear ARPA/intermediate interpolation with lightweight heldout tuning. --text_dir reads .jsonl, .ndjson, and .parquet heldout rows from FIELD."
    );
}
