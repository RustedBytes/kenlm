use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use kenlm_core::{FullScore, Model, State};

use ctc::Labels;

mod ctc;

#[cfg(target_os = "android")]
#[expect(unreachable_pub, reason = "the JVM finds JNI functions by symbol name")]
mod android;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

#[repr(C)]
pub struct KenlmMobileModel {
    inner: Model,
}

#[repr(C)]
pub struct KenlmMobileState {
    inner: State,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KenlmMobileFullScore {
    pub log_prob: c_float,
    pub ngram_length: usize,
    pub oov: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KenlmMobileFullScores {
    pub ptr: *mut KenlmMobileFullScore,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KenlmMobileCtcConfig {
    pub blank_index: usize,
    pub beam_width: usize,
    pub lm_weight: c_float,
    pub word_insertion_score: c_float,
    pub bos: bool,
    pub eos: bool,
    pub min_label_log_prob: c_float,
}

impl Default for KenlmMobileCtcConfig {
    fn default() -> Self {
        Self {
            blank_index: 0,
            beam_width: 32,
            lm_weight: 0.5,
            word_insertion_score: 0.0,
            bos: true,
            eos: true,
            min_label_log_prob: -10.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KenlmMobileCtcResult {
    pub text: *mut c_char,
    pub acoustic_score: c_float,
    pub lm_score: c_float,
    pub total_score: c_float,
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn set_last_error(message: impl Into<String>) {
    let sanitized = message.into().replace('\0', "\\0");
    let error = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("KenLM mobile error").expect("static string is valid"));
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(error);
    });
}

fn ptr_to_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("{name} must not be null"));
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|err| format!("{name} must be valid UTF-8 ({err})"))
}

fn model_ref<'a>(model: *const KenlmMobileModel) -> Result<&'a KenlmMobileModel, String> {
    unsafe {
        model
            .as_ref()
            .ok_or_else(|| "model must not be null".to_owned())
    }
}

fn state_ref<'a>(
    state: *const KenlmMobileState,
    name: &str,
) -> Result<&'a KenlmMobileState, String> {
    unsafe {
        state
            .as_ref()
            .ok_or_else(|| format!("{name} must not be null"))
    }
}

fn state_mut<'a>(
    state: *mut KenlmMobileState,
    name: &str,
) -> Result<&'a mut KenlmMobileState, String> {
    unsafe {
        state
            .as_mut()
            .ok_or_else(|| format!("{name} must not be null"))
    }
}

fn ffi_result<T>(fallback: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => {
            clear_last_error();
            value
        }
        Ok(Err(err)) => {
            set_last_error(err);
            fallback
        }
        Err(_) => {
            set_last_error("panic crossed KenLM mobile FFI boundary");
            fallback
        }
    }
}

fn full_score_to_ffi(score: FullScore) -> KenlmMobileFullScore {
    KenlmMobileFullScore {
        log_prob: score.log_prob,
        ngram_length: score.ngram_length,
        oov: score.oov,
    }
}

fn ptr_to_labels<'a>(
    labels: *const *const c_char,
    label_count: usize,
) -> Result<Vec<&'a str>, String> {
    if labels.is_null() {
        return Err("labels must not be null".to_owned());
    }
    if label_count == 0 {
        return Err("label_count must be greater than zero".to_owned());
    }
    (0..label_count)
        .map(|idx| {
            let ptr = unsafe { *labels.add(idx) };
            ptr_to_str(ptr, &format!("labels[{idx}]"))
        })
        .collect()
}

fn decode_ctc(
    model: &Model,
    emissions: *const c_float,
    time_steps: usize,
    labels: &[&str],
    word_delimiter: &str,
    config: KenlmMobileCtcConfig,
) -> Result<KenlmMobileCtcResult, String> {
    if emissions.is_null() {
        return Err("emissions must not be null".to_owned());
    }
    if time_steps == 0 {
        return Err("time_steps must be greater than zero".to_owned());
    }
    if config.blank_index >= labels.len() {
        return Err(format!(
            "blank_index {} is outside label_count {}",
            config.blank_index,
            labels.len()
        ));
    }
    if config.beam_width == 0 {
        return Err("beam_width must be greater than zero".to_owned());
    }
    if !config.lm_weight.is_finite() || !config.word_insertion_score.is_finite() {
        return Err("CTC score weights must be finite".to_owned());
    }
    if config.min_label_log_prob.is_nan() {
        return Err("min_label_log_prob must not be NaN".to_owned());
    }

    let length = time_steps
        .checked_mul(labels.len())
        .filter(|length| *length <= isize::MAX as usize / size_of::<c_float>())
        .ok_or_else(|| "emissions are too large".to_owned())?;
    let emissions = unsafe { std::slice::from_raw_parts(emissions, length) };
    if let Some(position) = emissions.iter().position(|log_prob| !log_prob.is_finite()) {
        return Err(format!(
            "emissions[{},{}] must be a finite log probability",
            position / labels.len(),
            position % labels.len()
        ));
    }
    let labels = Labels {
        names: labels,
        word_delimiter,
    };
    let best = ctc::decode(model, emissions, &labels, &config)
        .ok_or_else(|| "CTC decoder produced no hypotheses".to_owned())?;
    let text = CString::new(best.text.replace('\0', "\\0"))
        .map_err(|err| format!("decoded text contains invalid byte ({err})"))?;
    Ok(KenlmMobileCtcResult {
        text: text.into_raw(),
        acoustic_score: best.acoustic_score,
        lm_score: best.lm_score,
        total_score: best.total_score,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_last_error_message() -> *const c_char {
    LAST_ERROR.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(ptr::null(), |error| error.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_model_load(path: *const c_char) -> *mut KenlmMobileModel {
    ffi_result(ptr::null_mut(), || {
        let path = ptr_to_str(path, "path")?;
        let inner =
            Model::load(path).map_err(|err| format!("cannot read model '{path}' ({err})"))?;
        Ok(Box::into_raw(Box::new(KenlmMobileModel { inner })))
    })
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `model` must be null or a pointer returned by `kenlm_mobile_model_load` that
/// has not already been freed.
pub unsafe extern "C" fn kenlm_mobile_model_free(model: *mut KenlmMobileModel) {
    unsafe {
        if !model.is_null() {
            drop(Box::from_raw(model));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_model_order(model: *const KenlmMobileModel) -> usize {
    ffi_result(0, || Ok(model_ref(model)?.inner.order()))
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_model_contains(
    model: *const KenlmMobileModel,
    word: *const c_char,
) -> bool {
    ffi_result(false, || {
        let model = model_ref(model)?;
        let word = ptr_to_str(word, "word")?;
        Ok(model.inner.vocabulary().contains(word))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_model_score_sentence(
    model: *const KenlmMobileModel,
    sentence: *const c_char,
    bos: bool,
    eos: bool,
) -> c_float {
    ffi_result(c_float::NAN, || {
        let model = model_ref(model)?;
        let sentence = ptr_to_str(sentence, "sentence")?;
        Ok(model.inner.score_sentence(sentence, bos, eos))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_model_perplexity(
    model: *const KenlmMobileModel,
    sentence: *const c_char,
) -> f64 {
    ffi_result(f64::NAN, || {
        let model = model_ref(model)?;
        let sentence = ptr_to_str(sentence, "sentence")?;
        Ok(model.inner.perplexity(sentence))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_ctc_config_default() -> KenlmMobileCtcConfig {
    KenlmMobileCtcConfig::default()
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_model_decode_ctc(
    model: *const KenlmMobileModel,
    emissions: *const c_float,
    time_steps: usize,
    labels: *const *const c_char,
    label_count: usize,
    word_delimiter: *const c_char,
    config: KenlmMobileCtcConfig,
) -> KenlmMobileCtcResult {
    ffi_result(
        KenlmMobileCtcResult {
            text: ptr::null_mut(),
            acoustic_score: c_float::NAN,
            lm_score: c_float::NAN,
            total_score: c_float::NAN,
        },
        || {
            let model = model_ref(model)?;
            let labels = ptr_to_labels(labels, label_count)?;
            let word_delimiter = ptr_to_str(word_delimiter, "word_delimiter")?;
            decode_ctc(
                &model.inner,
                emissions,
                time_steps,
                &labels,
                word_delimiter,
                config,
            )
        },
    )
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `result` must be a value returned by `kenlm_mobile_model_decode_ctc` whose
/// `text` pointer has not already been freed.
pub unsafe extern "C" fn kenlm_mobile_ctc_result_free(result: KenlmMobileCtcResult) {
    unsafe {
        if !result.text.is_null() {
            drop(CString::from_raw(result.text));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_model_full_scores(
    model: *const KenlmMobileModel,
    sentence: *const c_char,
    bos: bool,
    eos: bool,
) -> KenlmMobileFullScores {
    ffi_result(
        KenlmMobileFullScores {
            ptr: ptr::null_mut(),
            len: 0,
        },
        || {
            let model = model_ref(model)?;
            let sentence = ptr_to_str(sentence, "sentence")?;
            let mut scores = model
                .inner
                .full_scores(sentence, bos, eos)
                .into_iter()
                .map(full_score_to_ffi)
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let len = scores.len();
            let ptr = scores.as_mut_ptr();
            std::mem::forget(scores);
            Ok(KenlmMobileFullScores { ptr, len })
        },
    )
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `scores` must be a value returned by `kenlm_mobile_model_full_scores` that
/// has not already been freed.
pub unsafe extern "C" fn kenlm_mobile_full_scores_free(scores: KenlmMobileFullScores) {
    unsafe {
        if !scores.ptr.is_null() {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                scores.ptr, scores.len,
            )));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_state_new() -> *mut KenlmMobileState {
    ffi_result(ptr::null_mut(), || {
        Ok(Box::into_raw(Box::new(KenlmMobileState {
            inner: State::new(),
        })))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_state_clone(
    state: *const KenlmMobileState,
) -> *mut KenlmMobileState {
    ffi_result(ptr::null_mut(), || {
        let state = state_ref(state, "state")?;
        Ok(Box::into_raw(Box::new(KenlmMobileState {
            inner: state.inner.clone(),
        })))
    })
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `state` must be null or a pointer returned by `kenlm_mobile_state_new` or
/// `kenlm_mobile_state_clone` that has not already been freed.
pub unsafe extern "C" fn kenlm_mobile_state_free(state: *mut KenlmMobileState) {
    unsafe {
        if !state.is_null() {
            drop(Box::from_raw(state));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_begin_sentence_write(
    model: *const KenlmMobileModel,
    state: *mut KenlmMobileState,
) -> c_int {
    ffi_result(-1, || {
        let model = model_ref(model)?;
        let state = state_mut(state, "state")?;
        state.inner = model.inner.begin_sentence_state();
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_null_context_write(
    model: *const KenlmMobileModel,
    state: *mut KenlmMobileState,
) -> c_int {
    ffi_result(-1, || {
        let model = model_ref(model)?;
        let state = state_mut(state, "state")?;
        state.inner = model.inner.null_context_state();
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_base_score(
    model: *const KenlmMobileModel,
    in_state: *const KenlmMobileState,
    word: *const c_char,
    out_state: *mut KenlmMobileState,
) -> c_float {
    ffi_result(c_float::NAN, || {
        let model = model_ref(model)?;
        let in_state = state_ref(in_state, "in_state")?;
        let word = ptr_to_str(word, "word")?;
        let out_state = state_mut(out_state, "out_state")?;
        let (score, next) = model.inner.score(&in_state.inner, word);
        out_state.inner = next;
        Ok(score)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kenlm_mobile_base_full_score(
    model: *const KenlmMobileModel,
    in_state: *const KenlmMobileState,
    word: *const c_char,
    out_state: *mut KenlmMobileState,
) -> KenlmMobileFullScore {
    ffi_result(
        KenlmMobileFullScore {
            log_prob: c_float::NAN,
            ngram_length: 0,
            oov: false,
        },
        || {
            let model = model_ref(model)?;
            let in_state = state_ref(in_state, "in_state")?;
            let word = ptr_to_str(word, "word")?;
            let out_state = state_mut(out_state, "out_state")?;
            let (full, next) = model.inner.full_score_with_state(&in_state.inner, word);
            out_state.inner = next;
            Ok(full_score_to_ffi(full))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c_string(value: &str) -> CString {
        CString::new(value).unwrap()
    }

    #[test]
    fn c_abi_loads_and_scores_fixture() {
        let path = c_string("../../lm/test.arpa");
        let model = kenlm_mobile_model_load(path.as_ptr());
        assert!(!model.is_null());
        assert_eq!(kenlm_mobile_model_order(model), 5);

        let sentence = c_string("this is a sentence .");
        let score = kenlm_mobile_model_score_sentence(model, sentence.as_ptr(), true, true);
        assert!(score.is_finite());

        let word = c_string("looking");
        assert!(kenlm_mobile_model_contains(model, word.as_ptr()));

        let scores = kenlm_mobile_model_full_scores(model, sentence.as_ptr(), true, true);
        assert!(!scores.ptr.is_null());
        assert_eq!(scores.len, 6);
        unsafe {
            kenlm_mobile_full_scores_free(scores);
            kenlm_mobile_model_free(model);
        }
    }

    #[test]
    fn c_abi_reports_errors() {
        let model = kenlm_mobile_model_load(ptr::null());
        assert!(model.is_null());
        let error = kenlm_mobile_last_error_message();
        assert!(!error.is_null());
        let message = unsafe { CStr::from_ptr(error) }.to_str().unwrap();
        assert!(message.contains("path must not be null"));
    }

    #[test]
    fn c_abi_decodes_ctc_with_language_model() {
        let path = c_string("../../lm/test.arpa");
        let model = kenlm_mobile_model_load(path.as_ptr());
        assert!(!model.is_null());

        let labels = [
            c_string("<blank>"),
            c_string("l"),
            c_string("o"),
            c_string("k"),
            c_string("i"),
            c_string("n"),
            c_string("g"),
            c_string("|"),
        ];
        let label_ptrs = labels
            .iter()
            .map(|label| label.as_ptr())
            .collect::<Vec<_>>();
        let delimiter = c_string("|");
        let sequence = [1usize, 2, 2, 0, 3, 4, 5, 6, 7];
        let mut emissions = vec![-8.0f32; sequence.len() * labels.len()];
        for (time, label) in sequence.iter().copied().enumerate() {
            emissions[time * labels.len() + label] = 0.0;
        }

        let result = kenlm_mobile_model_decode_ctc(
            model,
            emissions.as_ptr(),
            sequence.len(),
            label_ptrs.as_ptr(),
            label_ptrs.len(),
            delimiter.as_ptr(),
            KenlmMobileCtcConfig {
                beam_width: 4,
                ..KenlmMobileCtcConfig::default()
            },
        );
        assert!(!result.text.is_null());
        let text = unsafe { CStr::from_ptr(result.text) }.to_str().unwrap();
        assert_eq!(text, "loking");
        assert!(result.total_score.is_finite());
        unsafe {
            kenlm_mobile_ctc_result_free(result);
            kenlm_mobile_model_free(model);
        }
    }
}
