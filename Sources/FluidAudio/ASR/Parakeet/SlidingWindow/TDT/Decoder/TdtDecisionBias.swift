import Foundation

/// A caller's hook into TDT v3 batch decoding: it may swap the label of a joint
/// decision for another candidate from the joint's top-K.
///
/// The decoder makes one instance per decode call from a `TdtDecisionBiasFactory`
/// and uses it only inside that call, so an instance may keep mutable state
/// without locking. Parallel windows each get their own instance.
public protocol TdtDecisionBias: AnyObject {
    /// Called for every non-blank label in the main and inner decode loops, after
    /// the language filter and the English blocklist, whenever the top-K is
    /// present. Never called for blank or while flushing the last chunk.
    ///
    /// - Parameters:
    ///   - label: The label FluidAudio chose.
    ///   - topKIds: The joint's top-K token ids, blank included. Core ML does not
    ///     guarantee their order.
    ///   - topKLogits: The raw logits of `topKIds`, index for index.
    ///   - blankId: The blank token id.
    /// - Returns: The label to use. Blank, out-of-list, and language-incompatible labels are ignored.
    func adjust(label: Int, topKIds: [Int], topKLogits: [Float], blankId: Int) -> Int

    /// Called for every non-blank token the main and inner loops decode,
    /// including tokens suppressed before `emitTokensAfterGlobalFrame`, in order.
    func didEmit(_ token: Int)
}

/// Makes the `TdtDecisionBias` for one decode call.
public typealias TdtDecisionBiasFactory = @Sendable () -> any TdtDecisionBias
