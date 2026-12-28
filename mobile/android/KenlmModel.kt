package com.rustedbytes.kenlm

import java.io.Closeable

data class FullScore(
    val logProbability: Float,
    val ngramLength: Int,
    val isOov: Boolean,
)

data class CtcConfig(
    val blankIndex: Int = 0,
    val beamWidth: Int = 32,
    val lmWeight: Float = 0.5f,
    val wordInsertionScore: Float = 0.0f,
    val bos: Boolean = true,
    val eos: Boolean = true,
    /** Labels less likely than this natural log probability are skipped, except the best of each step. */
    val minLabelLogProb: Float = -10.0f,
)

data class CtcResult(
    val text: String,
    val acousticScore: Float,
    val lmScore: Float,
    val totalScore: Float,
)

class KenlmState internal constructor(internal var handle: Long) : Closeable {
    constructor() : this(KenlmNative.stateCreate())

    override fun close() {
        val current = handle
        if (current != 0L) {
            handle = 0L
            KenlmNative.stateFree(current)
        }
    }
}

class KenlmModel(path: String) : Closeable {
    private var handle: Long = KenlmNative.load(path)

    val order: Int
        get() = KenlmNative.order(requiredHandle())

    fun contains(word: String): Boolean = KenlmNative.contains(requiredHandle(), word)

    @JvmOverloads
    fun score(sentence: String, bos: Boolean = true, eos: Boolean = true): Float =
        KenlmNative.scoreSentence(requiredHandle(), sentence, bos, eos)

    fun perplexity(sentence: String): Double =
        KenlmNative.perplexity(requiredHandle(), sentence)

    @JvmOverloads
    fun decodeCtc(
        emissions: FloatArray,
        timeSteps: Int,
        labels: Array<String>,
        wordDelimiter: String = "|",
        config: CtcConfig = CtcConfig(),
    ): CtcResult {
        require(timeSteps > 0) { "timeSteps must be greater than zero" }
        require(labels.isNotEmpty()) { "labels must not be empty" }
        require(emissions.size == timeSteps * labels.size) { "emissions must be timeSteps * labels.size" }
        val values = KenlmNative.decodeCtc(
            requiredHandle(),
            emissions,
            timeSteps,
            labels,
            wordDelimiter,
            config.blankIndex,
            config.beamWidth,
            config.lmWeight,
            config.wordInsertionScore,
            config.bos,
            config.eos,
            config.minLabelLogProb,
        )
        return CtcResult(
            text = values[0] as String,
            acousticScore = values[1] as Float,
            lmScore = values[2] as Float,
            totalScore = values[3] as Float,
        )
    }

    @JvmOverloads
    fun fullScores(sentence: String, bos: Boolean = true, eos: Boolean = true): List<FullScore> {
        val values = KenlmNative.fullScores(requiredHandle(), sentence, bos, eos)
        return values.asIterable()
            .chunked(3)
            .map { FullScore(it[0], it[1].toInt(), it[2] != 0.0f) }
    }

    fun beginSentenceWrite(state: KenlmState) {
        KenlmNative.beginSentenceWrite(requiredHandle(), state.requiredHandle())
    }

    fun nullContextWrite(state: KenlmState) {
        KenlmNative.nullContextWrite(requiredHandle(), state.requiredHandle())
    }

    fun baseScore(input: KenlmState, word: String, output: KenlmState): Float =
        KenlmNative.baseScore(requiredHandle(), input.requiredHandle(), word, output.requiredHandle())

    fun baseFullScore(input: KenlmState, word: String, output: KenlmState): FullScore {
        val values = KenlmNative.baseFullScore(
            requiredHandle(),
            input.requiredHandle(),
            word,
            output.requiredHandle(),
        )
        return FullScore(values[0], values[1].toInt(), values[2] != 0.0f)
    }

    override fun close() {
        val current = handle
        if (current != 0L) {
            handle = 0L
            KenlmNative.free(current)
        }
    }

    private fun requiredHandle(): Long {
        check(handle != 0L) { "KenlmModel is closed" }
        return handle
    }
}

private fun KenlmState.requiredHandle(): Long {
    check(handle != 0L) { "KenlmState is closed" }
    return handle
}

internal object KenlmNative {
    init {
        System.loadLibrary("kenlm_mobile")
    }

    @JvmStatic
    external fun load(path: String): Long
    @JvmStatic
    external fun free(handle: Long)
    @JvmStatic
    external fun order(handle: Long): Int
    @JvmStatic
    external fun contains(handle: Long, word: String): Boolean
    @JvmStatic
    external fun scoreSentence(handle: Long, sentence: String, bos: Boolean, eos: Boolean): Float
    @JvmStatic
    external fun perplexity(handle: Long, sentence: String): Double
    @JvmStatic
    external fun fullScores(handle: Long, sentence: String, bos: Boolean, eos: Boolean): FloatArray
    @JvmStatic
    external fun decodeCtc(
        handle: Long,
        emissions: FloatArray,
        timeSteps: Int,
        labels: Array<String>,
        wordDelimiter: String,
        blankIndex: Int,
        beamWidth: Int,
        lmWeight: Float,
        wordInsertionScore: Float,
        bos: Boolean,
        eos: Boolean,
        minLabelLogProb: Float,
    ): Array<Any>
    @JvmStatic
    external fun stateCreate(): Long
    @JvmStatic
    external fun stateFree(handle: Long)
    @JvmStatic
    external fun beginSentenceWrite(modelHandle: Long, stateHandle: Long)
    @JvmStatic
    external fun nullContextWrite(modelHandle: Long, stateHandle: Long)
    @JvmStatic
    external fun baseScore(modelHandle: Long, inputStateHandle: Long, word: String, outputStateHandle: Long): Float
    @JvmStatic
    external fun baseFullScore(modelHandle: Long, inputStateHandle: Long, word: String, outputStateHandle: Long): FloatArray
}
