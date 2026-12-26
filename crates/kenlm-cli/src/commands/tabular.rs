use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};

use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use parquet::record::reader::RowIter;
use parquet::schema::types::Type;

/// Reads one text field from all tabular files of a directory, one line per
/// row and without loading whole files.
pub(crate) struct TabularDirCorpusReader {
    files: std::vec::IntoIter<PathBuf>,
    text_field: String,
    current: Option<TextRows>,
    buffer: Vec<u8>,
    position: usize,
    rows: usize,
}

/// Text collected before it is handed to the caller.
const BUFFER_BYTES: usize = 64 * 1024;

impl TabularDirCorpusReader {
    pub(crate) fn open(path: &str, text_field: &str) -> Result<Self, String> {
        let input_dir = Path::new(path);
        if !input_dir.is_dir() {
            return Err(format!("--text_dir {path} is not a directory"));
        }

        let mut files = Vec::new();
        for entry in fs::read_dir(input_dir)
            .map_err(|err| format!("failed to read --text_dir {path}: {err}"))?
        {
            let entry = entry.map_err(|err| format!("failed to read --text_dir entry: {err}"))?;
            let file_path = entry.path();
            if file_path.is_file() && tabular_corpus_format(&file_path).is_some() {
                files.push(file_path);
            }
        }
        files.sort();
        log::info!(
            "found {} tabular corpus file(s) in {}",
            files.len(),
            input_dir.display()
        );
        if files.is_empty() {
            return Err(format!(
                "--text_dir {path} contains no .jsonl, .ndjson, or .parquet files"
            ));
        }

        Ok(Self {
            files: files.into_iter(),
            text_field: text_field.to_owned(),
            current: None,
            buffer: Vec::new(),
            position: 0,
            rows: 0,
        })
    }

    fn refill(&mut self) -> io::Result<()> {
        self.buffer.clear();
        self.position = 0;
        while self.buffer.len() < BUFFER_BYTES {
            let Some(rows) = &mut self.current else {
                let Some(path) = self.files.next() else {
                    break;
                };
                self.current = Some(TextRows::open(&path, &self.text_field).map_err(invalid_data)?);
                continue;
            };
            if let Some(text) = rows.next_text(&self.text_field).map_err(invalid_data)? {
                self.rows += 1;
                self.buffer.extend_from_slice(text.as_bytes());
                self.buffer.push(b'\n');
            } else {
                self.current = None;
            }
        }
        if self.buffer.is_empty() && self.rows == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "--text_dir did not contain any non-null values in field {}",
                    self.text_field
                ),
            ));
        }
        Ok(())
    }
}

impl io::Read for TabularDirCorpusReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let available = self.fill_buf()?;
        let len = available.len().min(output.len());
        output[..len].copy_from_slice(&available[..len]);
        self.consume(len);
        Ok(len)
    }
}

impl BufRead for TabularDirCorpusReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.position >= self.buffer.len() {
            self.refill()?;
        }
        Ok(&self.buffer[self.position..])
    }

    fn consume(&mut self, amount: usize) {
        self.position = (self.position + amount).min(self.buffer.len());
    }
}

#[derive(Clone, Copy)]
enum TabularCorpusFormat {
    JsonLines,
    Parquet,
}

fn tabular_corpus_format(path: &Path) -> Option<TabularCorpusFormat> {
    match path.extension().and_then(|extension| extension.to_str()) {
        Some(extension) if extension.eq_ignore_ascii_case("jsonl") => {
            Some(TabularCorpusFormat::JsonLines)
        }
        Some(extension) if extension.eq_ignore_ascii_case("ndjson") => {
            Some(TabularCorpusFormat::JsonLines)
        }
        Some(extension) if extension.eq_ignore_ascii_case("parquet") => {
            Some(TabularCorpusFormat::Parquet)
        }
        _ => None,
    }
}

fn invalid_data(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Rows of one corpus file.
struct TextRows {
    path: PathBuf,
    source: RowSource,
}

enum RowSource {
    JsonLines {
        reader: BufReader<File>,
        line: String,
        line_number: usize,
        /// Whether any row had the text field. A misspelled field name must
        /// not look like an empty corpus.
        found_field: bool,
    },
    Parquet(RowIter<'static>),
}

impl TextRows {
    fn open(path: &Path, text_field: &str) -> Result<Self, String> {
        let input = File::open(path)
            .map_err(|err| format!("failed to open corpus file {}: {err}", path.display()))?;
        let format = tabular_corpus_format(path)
            .ok_or_else(|| format!("unsupported corpus file {}", path.display()))?;
        let source = match format {
            TabularCorpusFormat::JsonLines => RowSource::JsonLines {
                reader: BufReader::new(input),
                line: String::new(),
                line_number: 0,
                found_field: false,
            },
            TabularCorpusFormat::Parquet => {
                RowSource::Parquet(parquet_rows(input, path, text_field)?)
            }
        };
        Ok(Self {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Returns the next text that is not null.
    fn next_text(&mut self, text_field: &str) -> Result<Option<String>, String> {
        let path = self.path.display();
        let read_error =
            |err: &dyn std::fmt::Display| format!("failed to read corpus file {path}: {err}");
        let not_a_string = || format!("field {text_field} in {path} must contain string values");
        match &mut self.source {
            RowSource::JsonLines {
                reader,
                line,
                line_number,
                found_field,
            } => loop {
                line.clear();
                if reader.read_line(line).map_err(|err| read_error(&err))? == 0 {
                    if *found_field || *line_number == 0 {
                        return Ok(None);
                    }
                    return Err(format!("missing field {text_field} in {path}"));
                }
                *line_number += 1;
                if line.trim().is_empty() {
                    continue;
                }
                let mut row = serde_json::from_str::<serde_json::Map<_, _>>(line)
                    .map_err(|err| read_error(&format!("row {line_number}: {err}")))?;
                match row.remove(text_field) {
                    Some(serde_json::Value::String(text)) => {
                        *found_field = true;
                        return Ok(Some(text));
                    }
                    Some(serde_json::Value::Null) => *found_field = true,
                    None => {}
                    Some(_) => return Err(not_a_string()),
                }
            },
            RowSource::Parquet(rows) => {
                for row in rows {
                    let row = row.map_err(|err| read_error(&err))?;
                    match row.into_columns().pop() {
                        Some((_, Field::Str(text))) => return Ok(Some(text)),
                        Some((_, Field::Null)) => {}
                        _ => return Err(not_a_string()),
                    }
                }
                Ok(None)
            }
        }
    }
}

/// Iterates over the text column only.
fn parquet_rows(input: File, path: &Path, text_field: &str) -> Result<RowIter<'static>, String> {
    let read_error = |err| format!("failed to read corpus file {}: {err}", path.display());
    let reader = SerializedFileReader::new(input).map_err(read_error)?;
    let schema = reader.metadata().file_metadata().schema();
    let column = schema
        .get_fields()
        .iter()
        .find(|column| column.name() == text_field)
        .ok_or_else(|| format!("missing field {text_field} in {}", path.display()))?;
    let projection = Type::group_type_builder(schema.name())
        .with_fields(vec![column.clone()])
        .build()
        .map_err(read_error)?;
    RowIter::from_file_into(Box::new(reader))
        .project(Some(projection))
        .map_err(read_error)
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;

    fn read(name: &str, files: &[(&str, &str)], field: &str) -> io::Result<String> {
        let directory =
            std::env::temp_dir().join(format!("kenlm-tabular-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        for (file, content) in files {
            fs::write(directory.join(file), content).unwrap();
        }
        let mut text = String::new();
        let result = TabularDirCorpusReader::open(directory.to_str().unwrap(), field)
            .unwrap()
            .read_to_string(&mut text);
        fs::remove_dir_all(&directory).unwrap();
        result.map(|_| text)
    }

    #[test]
    fn json_lines_skip_nulls_and_missing_values() {
        let files = [
            ("b.jsonl", "{\"text\":\"third\"}"),
            (
                "a.ndjson",
                "{\"text\":\"first\"}\n{\"text\":null}\n\n{\"other\":1}\n{\"text\":\"second\"}\n",
            ),
        ];
        assert_eq!(
            read("rows", &files, "text").unwrap(),
            "first\nsecond\nthird\n"
        );
    }

    #[test]
    fn unusable_text_fields_are_errors() {
        let error = read("missing", &[("a.jsonl", "{\"other\":1}\n")], "text").unwrap_err();
        assert!(error.to_string().contains("missing field text"), "{error}");
        let error = read("number", &[("a.jsonl", "{\"text\":1}\n")], "text").unwrap_err();
        assert!(error.to_string().contains("string values"), "{error}");
        let error = read("broken", &[("a.jsonl", "{\"text\":\n")], "text").unwrap_err();
        assert!(error.to_string().contains("row 1"), "{error}");
        let error = read("nulls", &[("a.jsonl", "{\"text\":null}\n")], "text").unwrap_err();
        assert!(error.to_string().contains("non-null"), "{error}");
    }
}
