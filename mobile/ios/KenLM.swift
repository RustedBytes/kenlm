import Foundation

public struct KenLMFullScore: Equatable {
    public let logProbability: Float
    public let ngramLength: Int
    public let isOov: Bool
}

public struct KenLMCtcConfig: Equatable {
    public var blankIndex: Int
    public var beamWidth: Int
    public var lmWeight: Float
    public var wordInsertionScore: Float
    public var bos: Bool
    public var eos: Bool
    /// Labels less likely than this natural log probability are skipped, except the best of each step.
    public var minLabelLogProb: Float

    public init(
        blankIndex: Int = 0,
        beamWidth: Int = 32,
        lmWeight: Float = 0.5,
        wordInsertionScore: Float = 0.0,
        bos: Bool = true,
        eos: Bool = true,
        minLabelLogProb: Float = -10.0
    ) {
        self.blankIndex = blankIndex
        self.beamWidth = beamWidth
        self.lmWeight = lmWeight
        self.wordInsertionScore = wordInsertionScore
        self.bos = bos
        self.eos = eos
        self.minLabelLogProb = minLabelLogProb
    }

    fileprivate var native: KenlmMobileCtcConfig {
        KenlmMobileCtcConfig(
            blank_index: blankIndex,
            beam_width: beamWidth,
            lm_weight: lmWeight,
            word_insertion_score: wordInsertionScore,
            bos: bos,
            eos: eos,
            min_label_log_prob: minLabelLogProb)
    }
}

public struct KenLMCtcResult: Equatable {
    public let text: String
    public let acousticScore: Float
    public let lmScore: Float
    public let totalScore: Float
}

public final class KenLMState {
    fileprivate var handle: OpaquePointer?

    public init() throws {
        guard let handle = kenlm_mobile_state_new() else {
            throw KenLMError.native(lastKenLMError())
        }
        self.handle = handle
    }

    deinit {
        if let handle {
            kenlm_mobile_state_free(handle)
        }
    }
}

public final class KenLMModel {
    private var handle: OpaquePointer?

    public init(path: String) throws {
        guard let handle = kenlm_mobile_model_load(path) else {
            throw KenLMError.native(lastKenLMError())
        }
        self.handle = handle
    }

    deinit {
        if let handle {
            kenlm_mobile_model_free(handle)
        }
    }

    public var order: Int {
        Int(kenlm_mobile_model_order(requiredHandle()))
    }

    public func contains(_ word: String) -> Bool {
        kenlm_mobile_model_contains(requiredHandle(), word)
    }

    public func score(_ sentence: String, bos: Bool = true, eos: Bool = true) throws -> Float {
        let value = kenlm_mobile_model_score_sentence(requiredHandle(), sentence, bos, eos)
        if value.isNaN {
            throw KenLMError.native(lastKenLMError())
        }
        return value
    }

    public func perplexity(_ sentence: String) throws -> Double {
        let value = kenlm_mobile_model_perplexity(requiredHandle(), sentence)
        if value.isNaN {
            throw KenLMError.native(lastKenLMError())
        }
        return value
    }

    public func decodeCtc(
        emissions: [Float],
        timeSteps: Int,
        labels: [String],
        wordDelimiter: String = "|",
        config: KenLMCtcConfig = KenLMCtcConfig()
    ) throws -> KenLMCtcResult {
        precondition(timeSteps > 0, "timeSteps must be greater than zero")
        precondition(!labels.isEmpty, "labels must not be empty")
        precondition(emissions.count == timeSteps * labels.count, "emissions must be timeSteps * labels.count")

        let native = config.native
        let result = labels.withCStringArray { labelPointers in
            emissions.withUnsafeBufferPointer { emissionBuffer in
                kenlm_mobile_model_decode_ctc(
                    requiredHandle(),
                    emissionBuffer.baseAddress,
                    timeSteps,
                    labelPointers,
                    labels.count,
                    wordDelimiter,
                    native)
            }
        }
        defer { kenlm_mobile_ctc_result_free(result) }
        guard let text = result.text else {
            throw KenLMError.native(lastKenLMError())
        }
        return KenLMCtcResult(
            text: String(cString: text),
            acousticScore: result.acoustic_score,
            lmScore: result.lm_score,
            totalScore: result.total_score)
    }

    public func fullScores(_ sentence: String, bos: Bool = true, eos: Bool = true) throws -> [KenLMFullScore] {
        let scores = kenlm_mobile_model_full_scores(requiredHandle(), sentence, bos, eos)
        defer { kenlm_mobile_full_scores_free(scores) }
        if scores.ptr == nil && scores.len == 0 {
            throw KenLMError.native(lastKenLMError())
        }
        return UnsafeBufferPointer(start: scores.ptr, count: scores.len).map {
            KenLMFullScore(
                logProbability: $0.log_prob,
                ngramLength: Int($0.ngram_length),
                isOov: $0.oov)
        }
    }

    public func beginSentence(write state: KenLMState) throws {
        if kenlm_mobile_begin_sentence_write(requiredHandle(), state.requiredHandle()) != 0 {
            throw KenLMError.native(lastKenLMError())
        }
    }

    public func nullContext(write state: KenLMState) throws {
        if kenlm_mobile_null_context_write(requiredHandle(), state.requiredHandle()) != 0 {
            throw KenLMError.native(lastKenLMError())
        }
    }

    public func baseScore(from input: KenLMState, word: String, to output: KenLMState) throws -> Float {
        let value = kenlm_mobile_base_score(requiredHandle(), input.requiredHandle(), word, output.requiredHandle())
        if value.isNaN {
            throw KenLMError.native(lastKenLMError())
        }
        return value
    }

    public func baseFullScore(from input: KenLMState, word: String, to output: KenLMState) throws -> KenLMFullScore {
        let value = kenlm_mobile_base_full_score(requiredHandle(), input.requiredHandle(), word, output.requiredHandle())
        if value.log_prob.isNaN {
            throw KenLMError.native(lastKenLMError())
        }
        return KenLMFullScore(
            logProbability: value.log_prob,
            ngramLength: Int(value.ngram_length),
            isOov: value.oov)
    }

    private func requiredHandle() -> OpaquePointer {
        precondition(handle != nil, "KenLMModel is closed")
        return handle!
    }
}

public enum KenLMError: Error, LocalizedError {
    case native(String)

    public var errorDescription: String? {
        switch self {
        case .native(let message):
            return message
        }
    }
}

private extension KenLMState {
    func requiredHandle() -> OpaquePointer {
        precondition(handle != nil, "KenLMState is closed")
        return handle!
    }
}

private func lastKenLMError() -> String {
    guard let error = kenlm_mobile_last_error_message() else {
        return "Unknown KenLM error"
    }
    return String(cString: error)
}

private extension Array where Element == String {
    func withCStringArray<Result>(_ body: ([UnsafePointer<CChar>?]) throws -> Result) rethrows -> Result {
        let cStrings = map { strdup($0) }
        defer {
            for string in cStrings {
                free(string)
            }
        }
        let pointers = cStrings.map { UnsafePointer<CChar>($0) }
        return try body(pointers)
    }
}
