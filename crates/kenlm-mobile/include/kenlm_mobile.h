/**
 * @file
 * C API for scoring text with KenLM language models and for decoding CTC
 * output with them.
 *
 * Strings are NUL-terminated UTF-8. Pointers must not be NULL unless noted.
 *
 * Scores are base 10 logarithms, except for the acoustic scores of the CTC
 * decoder, which are natural logarithms.
 *
 * Errors: a failing function returns the value documented for it, and
 * kenlm_mobile_last_error_message() describes the reason.
 *
 * Threads: a model never changes after loading, so threads may share it. A
 * state must not be used while another thread writes to it. Free an object only
 * when no thread uses it any more.
 */
#ifndef KENLM_MOBILE_H
#define KENLM_MOBILE_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** A loaded language model. Free it with kenlm_mobile_model_free(). */
typedef struct KenlmMobileModel KenlmMobileModel;

/**
 * The words that precede the next word to score. Free it with
 * kenlm_mobile_state_free().
 */
typedef struct KenlmMobileState KenlmMobileState;

/** Score of one word. */
typedef struct KenlmMobileFullScore {
  /** Log10 probability of the word in its context, NAN on error. */
  float log_prob;
  /** Number of words in the longest n-gram that matched. */
  size_t ngram_length;
  /** Whether the word is missing from the vocabulary. */
  bool oov;
} KenlmMobileFullScore;

/**
 * Scores of a sentence, one per word. Free them with
 * kenlm_mobile_full_scores_free().
 */
typedef struct KenlmMobileFullScores {
  /** NULL on error. Do not read from it if `len` is 0. */
  KenlmMobileFullScore *ptr;
  /** Number of scores. */
  size_t len;
} KenlmMobileFullScores;

/**
 * Settings of the CTC decoder. Start from kenlm_mobile_ctc_config_default().
 *
 * Hypotheses are ranked by `acoustic_score + lm_weight * lm_score`.
 */
typedef struct KenlmMobileCtcConfig {
  /** Index of the CTC blank in the labels. Default: 0. */
  size_t blank_index;
  /** Hypotheses kept after each time step, at least 1. Default: 32. */
  size_t beam_width;
  /** Weight of the language model score, finite. Default: 0.5. */
  float lm_weight;
  /**
   * Added to the language model score for every word, and thus multiplied by
   * `lm_weight`, too. Positive values favor more words. Default: 0.
   */
  float word_insertion_score;
  /** Whether the text starts at the beginning of a sentence. Default: true. */
  bool bos;
  /** Whether to score the end of the sentence. Default: true. */
  bool eos;
  /**
   * Labels with a lower log probability are not tried at that time step,
   * except the most likely label; the blank is always tried. Not NaN; -INFINITY
   * tries every label. Large vocabularies, such as SentencePiece pieces, need
   * this to decode in real time. Default: -10.
   */
  float min_label_log_prob;
} KenlmMobileCtcConfig;

/**
 * The best transcript. Free it with kenlm_mobile_ctc_result_free(). On error
 * `text` is NULL and all scores are NAN.
 */
typedef struct KenlmMobileCtcResult {
  /** Words separated by single spaces. */
  char *text;
  /**
   * Natural logarithm of the summed probability of the alignments that the beam
   * search found for the text.
   */
  float acoustic_score;
  /** Log10 score of the language model, including word insertion scores. */
  float lm_score;
  /** `acoustic_score + lm_weight * lm_score` */
  float total_score;
} KenlmMobileCtcResult;

/**
 * Describes why the last call on this thread failed.
 *
 * Returns NULL if it succeeded. The string belongs to the library and is valid
 * until the next call into it on the same thread. The free functions leave the
 * message alone.
 */
const char *kenlm_mobile_last_error_message(void);

/**
 * Loads an ARPA or binary model. Compressed ARPA files are not supported.
 *
 * Binary files may be memory-mapped: do not modify or truncate the file while
 * the model is loaded.
 *
 * Returns NULL on error.
 */
KenlmMobileModel *kenlm_mobile_model_load(const char *path);

/** Frees a model. NULL is allowed. */
void kenlm_mobile_model_free(KenlmMobileModel *model);

/** Returns the length of the longest n-grams in the model, 0 on error. */
size_t kenlm_mobile_model_order(const KenlmMobileModel *model);

/** Returns whether the vocabulary has the word, false on error. */
bool kenlm_mobile_model_contains(const KenlmMobileModel *model, const char *word);

/**
 * Returns the log10 probability of a sentence, NAN on error.
 *
 * ASCII whitespace separates words.
 *
 * @param bos Score the first word as the beginning of a sentence.
 * @param eos Add the score of the end of the sentence.
 */
float kenlm_mobile_model_score_sentence(
    const KenlmMobileModel *model,
    const char *sentence,
    bool bos,
    bool eos);

/**
 * Returns the perplexity of a sentence, NAN on error. It includes the end of
 * the sentence and words that are missing from the vocabulary.
 */
double kenlm_mobile_model_perplexity(
    const KenlmMobileModel *model,
    const char *sentence);

/** Returns the default settings of the CTC decoder. */
KenlmMobileCtcConfig kenlm_mobile_ctc_config_default(void);

/**
 * Finds the best transcript of CTC output with a prefix beam search.
 *
 * @param emissions `time_steps * label_count` natural log probabilities, one
 *     row of `label_count` values per time step. All must be finite: replace
 *     the logarithm of zero with a large negative number.
 * @param time_steps Number of rows, at least 1.
 * @param labels Text of every label in the order of the acoustic model. Labels
 *     are joined without spaces to form words.
 * @param label_count Number of labels, including the blank.
 * @param word_delimiter The label that ends a word, such as "|". A label that
 *     starts with it and is longer, such as the SentencePiece piece "▁word"
 *     with the delimiter "▁", ends the previous word and starts a new one with
 *     the rest of the label. An empty label adds no text.
 * @param config Settings of the decoder.
 */
KenlmMobileCtcResult kenlm_mobile_model_decode_ctc(
    const KenlmMobileModel *model,
    const float *emissions,
    size_t time_steps,
    const char *const *labels,
    size_t label_count,
    const char *word_delimiter,
    KenlmMobileCtcConfig config);

/** Frees a result of kenlm_mobile_model_decode_ctc(). */
void kenlm_mobile_ctc_result_free(KenlmMobileCtcResult result);

/**
 * Scores every word of a sentence.
 *
 * The parameters are those of kenlm_mobile_model_score_sentence(). With `eos`
 * the last score is that of the end of the sentence.
 */
KenlmMobileFullScores kenlm_mobile_model_full_scores(
    const KenlmMobileModel *model,
    const char *sentence,
    bool bos,
    bool eos);

/** Frees the result of kenlm_mobile_model_full_scores(). */
void kenlm_mobile_full_scores_free(KenlmMobileFullScores scores);

/** Creates a state without context. Returns NULL on error. */
KenlmMobileState *kenlm_mobile_state_new(void);

/** Copies a state. Returns NULL on error. */
KenlmMobileState *kenlm_mobile_state_clone(const KenlmMobileState *state);

/** Frees a state. NULL is allowed. */
void kenlm_mobile_state_free(KenlmMobileState *state);

/**
 * Sets a state to the beginning of a sentence.
 *
 * Returns 0 on success and -1 on error.
 */
int kenlm_mobile_begin_sentence_write(
    const KenlmMobileModel *model,
    KenlmMobileState *state);

/**
 * Sets a state to an empty context, as in the middle of unknown text.
 *
 * Returns 0 on success and -1 on error.
 */
int kenlm_mobile_null_context_write(
    const KenlmMobileModel *model,
    KenlmMobileState *state);

/**
 * Scores one word after the context in `in_state`.
 *
 * `out_state` receives the context for the next word. It must be a different
 * object than `in_state`: use two states and swap them after each word. Pass
 * "</s>" as the word to score the end of the sentence.
 *
 * Returns the log10 probability, or NAN on error, which leaves `out_state`
 * unchanged.
 */
float kenlm_mobile_base_score(
    const KenlmMobileModel *model,
    const KenlmMobileState *in_state,
    const char *word,
    KenlmMobileState *out_state);

/** Like kenlm_mobile_base_score(), but returns details about the match. */
KenlmMobileFullScore kenlm_mobile_base_full_score(
    const KenlmMobileModel *model,
    const KenlmMobileState *in_state,
    const char *word,
    KenlmMobileState *out_state);

#ifdef __cplusplus
}
#endif

#endif
