use std::fs;
use std::io;

use clap::{ArgAction, ArgGroup, Parser};
use kenlm_core::Model;

use crate::commands::shared::{TextInput, collect_text_input_lines, parse_args};

/// Interpolate language models and write the result as ARPA
///
/// Models are ARPA files, binary files or the intermediate files of lmplz.
#[derive(Debug, Parser)]
#[command(
    name = "interpolate",
    version,
    group = ArgGroup::new("weights")
        .args(["weight", "tuning", "text_dir"])
        .required(true),
    group = ArgGroup::new("heldout").args(["tuning", "text_dir"])
)]
struct InterpolateArgs {
    /// Models to interpolate
    #[arg(short, long, value_name = "MODEL", num_args = 1.., required = true)]
    model: Vec<String>,
    /// Weight of every model
    #[arg(
        short,
        long,
        value_name = "WEIGHT",
        num_args = 1..,
        allow_negative_numbers = true,
        conflicts_with = "text_field"
    )]
    weight: Vec<f64>,
    /// Choose the weights that suit the text in this file
    #[arg(short, long, value_name = "FILE")]
    tuning: Option<String>,
    /// Choose the weights with the .jsonl, .ndjson and .parquet files in this directory
    #[arg(long = "text_dir", value_name = "DIR", requires = "text_field")]
    text_dir: Option<String>,
    /// Field with the text in the files of --text_dir
    #[arg(long = "text_field", value_name = "FIELD", requires = "text_dir")]
    text_field: Option<String>,
    /// Print the chosen weights and stop
    #[arg(long = "just_tune", requires = "heldout")]
    just_tune: bool,
    /// Accepted for compatibility
    #[arg(short = 'T', long = "temp_prefix", value_name = "PREFIX")]
    temp_prefix: Option<String>,
    /// Accepted for compatibility
    #[arg(
        short = 'S',
        long,
        alias = "sort_block",
        value_name = "SIZE",
        action = ArgAction::Append
    )]
    memory: Vec<String>,
}

pub fn interpolate_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<InterpolateArgs>(args, "interpolate") {
        Ok((program, options)) => interpolate(&program, &options),
        Err(status) => status,
    }
}

fn interpolate(program: &str, options: &InterpolateArgs) -> i32 {
    let InterpolateArgs {
        model: model_paths,
        weight,
        tuning: tuning_file,
        text_dir: tuning_text_dir,
        text_field: tuning_text_field,
        just_tune,
        ..
    } = options;
    let mut weights = weight.clone();
    let has_tuning_input = tuning_file.is_some() || tuning_text_dir.is_some();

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
        for path in model_paths {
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
                let heldout = match fs::read_to_string(path) {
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
                &TextInput {
                    text: None,
                    text_dir: tuning_text_dir.clone(),
                    text_field: tuning_text_field.clone(),
                },
            ) {
                Some(lines) => lines,
                None => return 1,
            },
        };
        weights = if use_intermediate {
            match kenlm_interpolate::tune_weights_from_intermediate_heldout(
                model_paths,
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
        if *just_tune {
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
            match kenlm_interpolate::linear_interpolate_intermediate(model_paths, &weights) {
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
