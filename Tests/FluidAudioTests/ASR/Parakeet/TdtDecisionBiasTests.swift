import XCTest

@testable import FluidAudio

final class TdtDecisionBiasTests: XCTestCase {

    private let blankId = 8192

    /// Returns `replacement` from every `adjust` call and counts the calls.
    private final class StubBias: TdtDecisionBias {
        let replacement: Int
        private(set) var adjustCalls = 0

        init(replacement: Int) {
            self.replacement = replacement
        }

        func adjust(label: Int, topKIds: [Int], topKLogits: [Float], blankId: Int) -> Int {
            adjustCalls += 1
            return replacement
        }

        func didEmit(_ token: Int) {}
    }

    func testBiasReplacesLabelWithTopKCandidate() {
        let bias = StubBias(replacement: 20)
        let result = TdtDecoderV3.applyDecisionBias(
            label: 10, score: 0.6, tokenProbability: 0.6,
            topKIds: [10, 20, blankId], topKLogits: [5.0, 4.0, 1.0],
            bias: bias, blankId: blankId)
        XCTAssertEqual(result.label, 20)
    }

    func testReplacedConfidenceUsesHighestLogitWhenTopKIsUnsorted() {
        // The argmax (10, logit 5) is second: Core ML doesn't promise sorted top-K.
        let result = TdtDecoderV3.applyDecisionBias(
            label: 10, score: 0.5, tokenProbability: 0.5,
            topKIds: [20, 10, blankId], topKLogits: [3.0, 5.0, 1.0],
            bias: StubBias(replacement: 20), blankId: blankId)
        XCTAssertEqual(result.label, 20)
        // exp(3 - 5) · 0.5
        XCTAssertEqual(result.score, 0.067_667_6, accuracy: 1e-6)
    }

    func testReplacedConfidenceUsesRawTokenProbabilityAfterLanguageFilter() {
        // The language filter swapped the argmax 10 for 30 and set the score to
        // its top-K softmax (0.9); the joint's own probability was 0.4.
        let result = TdtDecoderV3.applyDecisionBias(
            label: 30, score: 0.9, tokenProbability: 0.4,
            topKIds: [10, 30, 20, blankId], topKLogits: [5.0, 4.5, 4.0, 1.0],
            bias: StubBias(replacement: 20), blankId: blankId)
        XCTAssertEqual(result.label, 20)
        // exp(4 - 5) · 0.4
        XCTAssertEqual(result.score, 0.147_151_8, accuracy: 1e-6)
    }

    func testBiasIsNotCalledForBlankLabel() {
        // A token on a blank step would inherit the blank's duration.
        let bias = StubBias(replacement: 20)
        let result = TdtDecoderV3.applyDecisionBias(
            label: blankId, score: 0.8, tokenProbability: 0.8,
            topKIds: [blankId, 20], topKLogits: [5.0, 4.0],
            bias: bias, blankId: blankId)
        XCTAssertEqual(bias.adjustCalls, 0)
        XCTAssertEqual(result.label, blankId)
        XCTAssertEqual(result.score, 0.8)
    }

    func testBiasIsNotCalledWithoutTopK() {
        let bias = StubBias(replacement: 20)
        for (ids, logits) in [([Int]?.none, [Float]?.none), ([], [])] {
            let result = TdtDecoderV3.applyDecisionBias(
                label: 10, score: 0.7, tokenProbability: 0.7,
                topKIds: ids, topKLogits: logits,
                bias: bias, blankId: blankId)
            XCTAssertEqual(result.label, 10)
            XCTAssertEqual(result.score, 0.7)
        }
        XCTAssertEqual(bias.adjustCalls, 0)
    }

    func testLabelOutsideTopKIsIgnored() {
        let bias = StubBias(replacement: 99)
        let result = TdtDecoderV3.applyDecisionBias(
            label: 10, score: 0.6, tokenProbability: 0.6,
            topKIds: [10, 20, blankId], topKLogits: [5.0, 4.0, 1.0],
            bias: bias, blankId: blankId)
        XCTAssertEqual(bias.adjustCalls, 1)
        XCTAssertEqual(result.label, 10)
        XCTAssertEqual(result.score, 0.6)
    }

    func testBiasCannotTurnSpeechIntoBlankOrBypassScriptFiltering() {
        for replacement in [blankId, 20] {
            let result = TdtDecoderV3.applyDecisionBias(
                label: 10, score: 0.6, tokenProbability: 0.6,
                topKIds: [10, 20, blankId], topKLogits: [5.0, 4.0, 1.0],
                bias: StubBias(replacement: replacement), blankId: blankId,
                language: .dutch, vocabulary: [10: " vergadering", 20: " встреча"])
            XCTAssertEqual(result.label, 10)
            XCTAssertEqual(result.score, 0.6)
        }
    }

    func testNoBiasLeavesLabelAndScore() {
        let result = TdtDecoderV3.applyDecisionBias(
            label: 30, score: 0.9, tokenProbability: 0.4,
            topKIds: [10, 30, blankId], topKLogits: [5.0, 4.5, 1.0],
            bias: nil, blankId: blankId)
        XCTAssertEqual(result.label, 30)
        XCTAssertEqual(result.score, 0.9)
    }
}
