use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use kenlm_core::{ArpaLoadComplain, Config, LoadMethod as CoreLoadMethod, Model, State};
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

#[pyclass(name = "LoadMethod")]
struct LoadMethod;

#[pymethods]
impl LoadMethod {
    #[classattr]
    const LAZY: u8 = 0;
    #[classattr]
    const POPULATE_OR_LAZY: u8 = 1;
    #[classattr]
    const POPULATE_OR_READ: u8 = 2;
    #[classattr]
    const READ: u8 = 3;
    #[classattr]
    const PARALLEL_READ: u8 = 4;
}

#[pyclass(name = "ARPALoadComplain")]
struct PyArpaLoadComplain;

#[pymethods]
impl PyArpaLoadComplain {
    #[classattr]
    const ALL: u8 = 0;
    #[classattr]
    const EXPENSIVE: u8 = 1;
    #[classattr]
    const NONE: u8 = 2;
}

#[pyclass(name = "FullScoreReturn")]
struct PyFullScoreReturn {
    #[pyo3(get)]
    log_prob: f32,
    #[pyo3(get)]
    ngram_length: usize,
    #[pyo3(get)]
    oov: bool,
}

#[pymethods]
impl PyFullScoreReturn {
    #[new]
    fn new(log_prob: f32, ngram_length: usize, oov: bool) -> Self {
        Self {
            log_prob,
            ngram_length,
            oov,
        }
    }

    fn __repr__(&self) -> String {
        let oov = if self.oov { "True" } else { "False" };
        format!(
            "FullScoreReturn({}, {}, {})",
            f64::from(self.log_prob),
            self.ngram_length,
            oov
        )
    }
}

#[pyclass(name = "State")]
#[derive(Clone)]
struct PyState {
    inner: State,
}

#[pymethods]
impl PyState {
    #[new]
    fn new() -> Self {
        Self {
            inner: State::new(),
        }
    }

    fn __richcmp__(&self, other: PyRef<'_, PyState>, op: CompareOp) -> bool {
        match op {
            CompareOp::Eq => self.inner == other.inner,
            CompareOp::Ne => self.inner != other.inner,
            CompareOp::Lt => self.inner < other.inner,
            CompareOp::Le => self.inner <= other.inner,
            CompareOp::Gt => self.inner > other.inner,
            CompareOp::Ge => self.inner >= other.inner,
        }
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, pyo3::types::PyDict>) -> Self {
        self.clone()
    }
}

#[pyclass(name = "Config")]
#[derive(Clone)]
struct PyConfig {
    #[pyo3(get, set)]
    load_method: u8,
    #[pyo3(get, set)]
    show_progress: bool,
    #[pyo3(get, set)]
    arpa_complain: u8,
    #[pyo3(get, set)]
    unknown_missing_logprob: f32,
}

#[pymethods]
impl PyConfig {
    #[new]
    fn new() -> Self {
        Self {
            load_method: LoadMethod::POPULATE_OR_READ,
            show_progress: true,
            arpa_complain: PyArpaLoadComplain::ALL,
            unknown_missing_logprob: -100.0,
        }
    }
}

impl From<&PyConfig> for Config {
    fn from(value: &PyConfig) -> Self {
        let arpa_complain = match value.arpa_complain {
            PyArpaLoadComplain::EXPENSIVE => ArpaLoadComplain::Expensive,
            PyArpaLoadComplain::NONE => ArpaLoadComplain::None,
            _ => ArpaLoadComplain::All,
        };
        let load_method = match value.load_method {
            LoadMethod::LAZY => CoreLoadMethod::Lazy,
            LoadMethod::POPULATE_OR_LAZY => CoreLoadMethod::PopulateOrLazy,
            LoadMethod::READ => CoreLoadMethod::Read,
            LoadMethod::PARALLEL_READ => CoreLoadMethod::ParallelRead,
            _ => CoreLoadMethod::PopulateOrRead,
        };
        Self {
            load_method,
            show_progress: value.show_progress,
            arpa_complain,
            unknown_missing_logprob: value.unknown_missing_logprob,
        }
    }
}

#[pyclass(name = "Model")]
struct PyModel {
    inner: Model,
    #[pyo3(get)]
    path: String,
}

#[pymethods]
impl PyModel {
    #[new]
    #[pyo3(signature = (path, config = None))]
    fn new(py: Python<'_>, path: String, config: Option<PyRef<'_, PyConfig>>) -> PyResult<Self> {
        let core_config = config.as_deref().map_or_default(Config::from);
        let inner = py
            .detach(|| Model::load_with_config(&path, &core_config))
            .map_err(|err| PyOSError::new_err(format!("Cannot read model '{path}' ({err})")))?;
        Ok(Self { inner, path })
    }

    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    #[pyo3(signature = (sentence, bos = true, eos = true))]
    fn score(&self, py: Python<'_>, sentence: &str, bos: bool, eos: bool) -> f32 {
        py.detach(|| self.inner.score_sentence(sentence, bos, eos))
    }

    fn perplexity(&self, py: Python<'_>, sentence: &str) -> f64 {
        py.detach(|| self.inner.perplexity(sentence))
    }

    #[pyo3(signature = (sentence, bos = true, eos = true))]
    fn full_scores(
        &self,
        py: Python<'_>,
        sentence: &str,
        bos: bool,
        eos: bool,
    ) -> Vec<(f32, usize, bool)> {
        py.detach(|| self.inner.full_scores(sentence, bos, eos))
            .into_iter()
            .map(|score| (score.log_prob, score.ngram_length, score.oov))
            .collect()
    }

    #[expect(non_snake_case)]
    fn BeginSentenceWrite(&self, mut state: PyRefMut<'_, PyState>) {
        state.inner = self.inner.begin_sentence_state();
    }

    #[expect(non_snake_case)]
    fn NullContextWrite(&self, mut state: PyRefMut<'_, PyState>) {
        state.inner = self.inner.null_context_state();
    }

    #[expect(non_snake_case)]
    fn BaseScore(
        &self,
        in_state: PyRef<'_, PyState>,
        word: &str,
        mut out_state: PyRefMut<'_, PyState>,
    ) -> f32 {
        let (score, next) = self.inner.score(&in_state.inner, word);
        out_state.inner = next;
        score
    }

    #[expect(non_snake_case)]
    fn BaseFullScore(
        &self,
        in_state: PyRef<'_, PyState>,
        word: &str,
        mut out_state: PyRefMut<'_, PyState>,
    ) -> PyFullScoreReturn {
        let (full, next) = self.inner.full_score_with_state(&in_state.inner, word);
        out_state.inner = next;
        PyFullScoreReturn::new(full.log_prob, full.ngram_length, full.oov)
    }

    fn __contains__(&self, word: &str) -> bool {
        self.inner.vocabulary().contains(word)
    }

    fn __repr__(&self) -> String {
        format!("<Model from {}>", self.path)
    }
}

#[pymodule]
fn kenlm(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LoadMethod>()?;
    module.add_class::<PyArpaLoadComplain>()?;
    module.add_class::<PyFullScoreReturn>()?;
    module.add_class::<PyState>()?;
    module.add_class::<PyConfig>()?;
    module.add_class::<PyModel>()?;
    let model = module.getattr("Model")?;
    module.add("LanguageModel", model)?;
    Ok(())
}
