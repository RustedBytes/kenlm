use std::ptr;

use jni::errors::ThrowRuntimeExAndDefault;
use jni::objects::{JClass, JFloatArray, JObject, JObjectArray, JString, JValue};
use jni::strings::JNIString;
use jni::sys::{jboolean, jdouble, jfloat, jfloatArray, jint, jlong, jobjectArray};
use jni::{Env, EnvUnowned, jni_sig, jni_str};
use kenlm_core::{Model, State};

use crate::{
    KenlmMobileCtcConfig, KenlmMobileModel, KenlmMobileState, decode_ctc, full_score_to_ffi,
};

/// Runs `body` with a usable JNI environment. A panic in `body` is raised as a
/// Java `RuntimeException` and `fallback` is returned.
fn with_env<'local, T>(
    env: &mut EnvUnowned<'local>,
    fallback: T,
    body: impl FnOnce(&mut Env<'local>) -> T,
) -> T {
    let mut result = fallback;
    env.with_env(|env| {
        result = body(env);
        jni::errors::Result::Ok(())
    })
    .resolve::<ThrowRuntimeExAndDefault>();
    result
}

fn throw(env: &mut Env<'_>, class: &str, message: impl Into<String>) {
    let _ = env.throw_new(JNIString::new(class), JNIString::new(message.into()));
}

fn string_from_jni(env: &mut Env<'_>, value: &JString<'_>, name: &str) -> Option<String> {
    match value.try_to_string(env) {
        Ok(value) => Some(value),
        Err(err) => {
            throw(
                env,
                "java/lang/IllegalArgumentException",
                format!("{name} must be a valid Java string ({err})"),
            );
            None
        }
    }
}

fn string_array_from_jni(
    env: &mut Env<'_>,
    values: JObjectArray<'_, JString<'_>>,
    name: &str,
) -> Option<Vec<String>> {
    let len = match values.len(env) {
        Ok(len) => len,
        Err(err) => {
            throw(
                env,
                "java/lang/IllegalArgumentException",
                format!("{name} must be a valid string array ({err})"),
            );
            return None;
        }
    };
    let mut strings = Vec::with_capacity(len);
    for index in 0..len {
        let string = match values.get_element(env, index) {
            Ok(string) => string,
            Err(err) => {
                throw(
                    env,
                    "java/lang/IllegalArgumentException",
                    format!("{name}[{index}] is not readable ({err})"),
                );
                return None;
            }
        };
        strings.push(string_from_jni(env, &string, &format!("{name}[{index}]"))?);
    }
    Some(strings)
}

fn ctc_result_array(
    env: &mut Env<'_>,
    text: String,
    acoustic_score: f32,
    lm_score: f32,
    total_score: f32,
) -> Option<jobjectArray> {
    let array = match env.new_object_array(4, jni_str!("java/lang/Object"), JObject::null()) {
        Ok(array) => array,
        Err(err) => {
            throw(
                env,
                "java/lang/IllegalStateException",
                format!("Cannot allocate CTC result array ({err})"),
            );
            return None;
        }
    };
    let text = match env.new_string(text) {
        Ok(text) => text,
        Err(err) => {
            throw(
                env,
                "java/lang/IllegalStateException",
                format!("Cannot allocate CTC text string ({err})"),
            );
            return None;
        }
    };
    if array.set_element(env, 0, text).is_err() {
        throw(
            env,
            "java/lang/IllegalStateException",
            "Cannot write CTC text",
        );
        return None;
    }
    for (index, value) in [acoustic_score, lm_score, total_score]
        .into_iter()
        .enumerate()
    {
        let boxed = match env.call_static_method(
            jni_str!("java/lang/Float"),
            jni_str!("valueOf"),
            jni_sig!("(F)Ljava/lang/Float;"),
            &[JValue::Float(value)],
        ) {
            Ok(boxed) => match boxed.l() {
                Ok(boxed) => boxed,
                Err(err) => {
                    throw(
                        env,
                        "java/lang/IllegalStateException",
                        format!("Cannot box CTC score ({err})"),
                    );
                    return None;
                }
            },
            Err(err) => {
                throw(
                    env,
                    "java/lang/IllegalStateException",
                    format!("Cannot box CTC score ({err})"),
                );
                return None;
            }
        };
        if array.set_element(env, index + 1, boxed).is_err() {
            throw(
                env,
                "java/lang/IllegalStateException",
                "Cannot write CTC score",
            );
            return None;
        }
    }
    Some(array.into_raw())
}

unsafe fn model_ref<'a>(env: &mut Env<'_>, handle: jlong) -> Option<&'a KenlmMobileModel> {
    unsafe {
        if handle == 0 {
            throw(env, "java/lang/IllegalStateException", "Model is closed");
            None
        } else {
            (handle as *const KenlmMobileModel).as_ref()
        }
    }
}

unsafe fn state_ref<'a>(
    env: &mut Env<'_>,
    handle: jlong,
    name: &str,
) -> Option<&'a KenlmMobileState> {
    unsafe {
        if handle == 0 {
            throw(
                env,
                "java/lang/IllegalStateException",
                format!("{name} is closed"),
            );
            None
        } else {
            (handle as *const KenlmMobileState).as_ref()
        }
    }
}

unsafe fn state_mut<'a>(
    env: &mut Env<'_>,
    handle: jlong,
    name: &str,
) -> Option<&'a mut KenlmMobileState> {
    unsafe {
        if handle == 0 {
            throw(
                env,
                "java/lang/IllegalStateException",
                format!("{name} is closed"),
            );
            None
        } else {
            (handle as *mut KenlmMobileState).as_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_load(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    path: JString<'_>,
) -> jlong {
    with_env(&mut env, 0, |env| {
        let Some(path) = string_from_jni(env, &path, "path") else {
            return 0;
        };
        match Model::load(&path) {
            Ok(inner) => Box::into_raw(Box::new(KenlmMobileModel { inner })) as jlong,
            Err(err) => {
                throw(
                    env,
                    "java/io/IOException",
                    format!("Cannot read model '{path}' ({err})"),
                );
                0
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_free(
    _env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    if handle != 0 {
        unsafe {
            drop(Box::from_raw(handle as *mut KenlmMobileModel));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_order(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    with_env(&mut env, 0, |env| unsafe {
        model_ref(env, handle).map_or(0, |model| model.inner.order() as jint)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_contains(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
    word: JString<'_>,
) -> jboolean {
    with_env(&mut env, false, |env| {
        let Some(word) = string_from_jni(env, &word, "word") else {
            return false;
        };
        unsafe {
            model_ref(env, handle).is_some_and(|model| model.inner.vocabulary().contains(&word))
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_scoreSentence(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
    sentence: JString<'_>,
    bos: jboolean,
    eos: jboolean,
) -> jfloat {
    with_env(&mut env, jfloat::NAN, |env| {
        let Some(sentence) = string_from_jni(env, &sentence, "sentence") else {
            return jfloat::NAN;
        };
        unsafe {
            model_ref(env, handle).map_or(jfloat::NAN, |model| {
                model.inner.score_sentence(&sentence, bos, eos)
            })
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_perplexity(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
    sentence: JString<'_>,
) -> jdouble {
    with_env(&mut env, jdouble::NAN, |env| {
        let Some(sentence) = string_from_jni(env, &sentence, "sentence") else {
            return jdouble::NAN;
        };
        unsafe {
            model_ref(env, handle).map_or(jdouble::NAN, |model| model.inner.perplexity(&sentence))
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_fullScores(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
    sentence: JString<'_>,
    bos: jboolean,
    eos: jboolean,
) -> jfloatArray {
    with_env(&mut env, ptr::null_mut(), |env| {
        let Some(sentence) = string_from_jni(env, &sentence, "sentence") else {
            return ptr::null_mut();
        };
        unsafe {
            let Some(model) = model_ref(env, handle) else {
                return ptr::null_mut();
            };
            let values = model
                .inner
                .full_scores(&sentence, bos, eos)
                .into_iter()
                .flat_map(|score| {
                    [
                        score.log_prob,
                        score.ngram_length as jfloat,
                        if score.oov { 1.0 } else { 0.0 },
                    ]
                })
                .collect::<Vec<_>>();
            match env.new_float_array(values.len()) {
                Ok(array) => match array.set_region(env, 0, &values) {
                    Err(err) => {
                        throw(
                            env,
                            "java/lang/IllegalStateException",
                            format!("Cannot write score array ({err})"),
                        );
                        ptr::null_mut()
                    }
                    _ => array.into_raw(),
                },
                Err(err) => {
                    throw(
                        env,
                        "java/lang/IllegalStateException",
                        format!("Cannot allocate score array ({err})"),
                    );
                    ptr::null_mut()
                }
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_decodeCtc(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
    emissions: JFloatArray<'_>,
    time_steps: jint,
    labels: JObjectArray<'_, JString<'_>>,
    word_delimiter: JString<'_>,
    blank_index: jint,
    beam_width: jint,
    lm_weight: jfloat,
    word_insertion_score: jfloat,
    bos: jboolean,
    eos: jboolean,
    min_label_log_prob: jfloat,
) -> jobjectArray {
    with_env(&mut env, ptr::null_mut(), |env| {
        let emission_len = match emissions.len(env) {
            Ok(len) => len,
            Err(err) => {
                throw(
                    env,
                    "java/lang/IllegalArgumentException",
                    format!("emissions must be a valid float array ({err})"),
                );
                return ptr::null_mut();
            }
        };
        let mut emission_values = vec![0.0f32; emission_len];
        if let Err(err) = emissions.get_region(env, 0, &mut emission_values) {
            throw(
                env,
                "java/lang/IllegalArgumentException",
                format!("Cannot read emissions ({err})"),
            );
            return ptr::null_mut();
        }
        let Some(labels) = string_array_from_jni(env, labels, "labels") else {
            return ptr::null_mut();
        };
        let Some(word_delimiter) = string_from_jni(env, &word_delimiter, "wordDelimiter") else {
            return ptr::null_mut();
        };
        let label_refs = labels.iter().map(String::as_str).collect::<Vec<_>>();
        let config = KenlmMobileCtcConfig {
            blank_index: blank_index.max(0) as usize,
            beam_width: beam_width.max(0) as usize,
            lm_weight,
            word_insertion_score,
            bos,
            eos,
            min_label_log_prob,
        };
        unsafe {
            let Some(model) = model_ref(env, handle) else {
                return ptr::null_mut();
            };
            match decode_ctc(
                &model.inner,
                emission_values.as_ptr(),
                time_steps.max(0) as usize,
                &label_refs,
                &word_delimiter,
                config,
            ) {
                Ok(result) => {
                    let text = if result.text.is_null() {
                        String::new()
                    } else {
                        let text = std::ffi::CStr::from_ptr(result.text)
                            .to_string_lossy()
                            .into_owned();
                        drop(std::ffi::CString::from_raw(result.text));
                        text
                    };
                    ctc_result_array(
                        env,
                        text,
                        result.acoustic_score,
                        result.lm_score,
                        result.total_score,
                    )
                    .unwrap_or(ptr::null_mut())
                }
                Err(err) => {
                    throw(env, "java/lang/IllegalArgumentException", err);
                    ptr::null_mut()
                }
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_stateCreate(
    _env: EnvUnowned<'_>,
    _class: JClass<'_>,
) -> jlong {
    Box::into_raw(Box::new(KenlmMobileState {
        inner: State::new(),
    })) as jlong
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_stateFree(
    _env: EnvUnowned<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    if handle != 0 {
        unsafe {
            drop(Box::from_raw(handle as *mut KenlmMobileState));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_beginSentenceWrite(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    model_handle: jlong,
    state_handle: jlong,
) {
    with_env(&mut env, (), |env| unsafe {
        let Some(model) = model_ref(env, model_handle) else {
            return;
        };
        let Some(state) = state_mut(env, state_handle, "state") else {
            return;
        };
        state.inner = model.inner.begin_sentence_state();
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_nullContextWrite(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    model_handle: jlong,
    state_handle: jlong,
) {
    with_env(&mut env, (), |env| unsafe {
        let Some(model) = model_ref(env, model_handle) else {
            return;
        };
        let Some(state) = state_mut(env, state_handle, "state") else {
            return;
        };
        state.inner = model.inner.null_context_state();
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_baseScore(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    model_handle: jlong,
    in_state_handle: jlong,
    word: JString<'_>,
    out_state_handle: jlong,
) -> jfloat {
    with_env(&mut env, jfloat::NAN, |env| {
        let Some(word) = string_from_jni(env, &word, "word") else {
            return jfloat::NAN;
        };
        unsafe {
            let Some(model) = model_ref(env, model_handle) else {
                return jfloat::NAN;
            };
            let Some(in_state) = state_ref(env, in_state_handle, "inState") else {
                return jfloat::NAN;
            };
            let Some(out_state) = state_mut(env, out_state_handle, "outState") else {
                return jfloat::NAN;
            };
            let (score, next) = model.inner.score(&in_state.inner, &word);
            out_state.inner = next;
            score
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rustedbytes_kenlm_KenlmNative_baseFullScore(
    mut env: EnvUnowned<'_>,
    _class: JClass<'_>,
    model_handle: jlong,
    in_state_handle: jlong,
    word: JString<'_>,
    out_state_handle: jlong,
) -> jfloatArray {
    with_env(&mut env, ptr::null_mut(), |env| {
        let Some(word) = string_from_jni(env, &word, "word") else {
            return ptr::null_mut();
        };
        unsafe {
            let Some(model) = model_ref(env, model_handle) else {
                return ptr::null_mut();
            };
            let Some(in_state) = state_ref(env, in_state_handle, "inState") else {
                return ptr::null_mut();
            };
            let Some(out_state) = state_mut(env, out_state_handle, "outState") else {
                return ptr::null_mut();
            };
            let (full, next) = model.inner.full_score_with_state(&in_state.inner, &word);
            let full = full_score_to_ffi(full);
            out_state.inner = next;
            let values = [
                full.log_prob,
                full.ngram_length as jfloat,
                if full.oov { 1.0 } else { 0.0 },
            ];
            match env.new_float_array(values.len()) {
                Ok(array) => match array.set_region(env, 0, &values) {
                    Err(err) => {
                        throw(
                            env,
                            "java/lang/IllegalStateException",
                            format!("Cannot write score array ({err})"),
                        );
                        ptr::null_mut()
                    }
                    _ => array.into_raw(),
                },
                Err(err) => {
                    throw(
                        env,
                        "java/lang/IllegalStateException",
                        format!("Cannot allocate score array ({err})"),
                    );
                    ptr::null_mut()
                }
            }
        }
    })
}
