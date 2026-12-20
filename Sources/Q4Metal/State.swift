import Foundation
import Metal

/// Per-step intermediate state capture for ZERO-REPLAY MTP speculative verification!
/// Stores post-step GDN recurrent states, GDN conv states, and PLE conv states for up to `maxSteps` (4) tokens
/// during a batched verify pass (~245 MB total on Qwen4-35B-A3B). On partial rejection at step `accepted`,
/// a single <0.1 ms GPU blit commits the exact accepted state with ZERO second 40-layer replay pass!
public final class Qwen4VerifyStateCapture: @unchecked Sendable {
    public let maxSteps: Int
    public let config: Qwen4Config
    public var gdnStepStates: [MTLBuffer?]
    public var gdnConvStepStates: [MTLBuffer?]
    public var pleConvStepStates: MTLBuffer?

    public let gdnSingleStepBytes: Int
    public let gdnConvSingleStepBytes: Int
    public let pleConvSingleStepBytes: Int

    public init(ctx: MetalContext, config: Qwen4Config, maxSteps: Int = 4) throws {
        self.maxSteps = maxSteps
        self.config = config
        let L = config.numHiddenLayers
        self.gdnSingleStepBytes = config.linearNumValueHeads * config.linearKeyHeadDim * config.linearValueHeadDim * 4
        self.gdnConvSingleStepBytes = config.linearConvDim * max(config.linearConvKernelDim - 1, 1) * 2
        let pleConvLen = (config.pleConvKernelSize - 1) * config.ngramSize
        self.pleConvSingleStepBytes = config.hcHiddenSize * pleConvLen * 2

        gdnStepStates = Array(repeating: nil, count: L)
        gdnConvStepStates = Array(repeating: nil, count: L)
        for l in 0..<L where config.layerTypes[l] == .linearAttention {
            gdnStepStates[l] = try ctx.makeBuffer(length: maxSteps * gdnSingleStepBytes)
            gdnConvStepStates[l] = try ctx.makeBuffer(length: maxSteps * gdnConvSingleStepBytes)
        }
        if !config.pleLayerIds.isEmpty {
            pleConvStepStates = try ctx.makeBuffer(length: maxSteps * pleConvSingleStepBytes)
        }
    }

    /// Commits exact cache state after `stepIdx` (0-based, i.e., `stepIdx = accepted` out of `0..<batchCount`) via a single GPU blit (<0.1 ms, zero replay!).
    public func commitAcceptedStep(
        stepIdx: Int,
        startPos: Int,
        initialPLEHistory: [Int32],
        verifyBatch: [Int32],
        into cache: Qwen4Cache,
        commandQueue: MTLCommandQueue
    ) {
        guard stepIdx >= 0 && stepIdx < maxSteps && stepIdx < verifyBatch.count else { return }
        let countAccepted = stepIdx + 1
        cache.position = startPos + countAccepted

        // Reconstruct exact PLE token history after `countAccepted` tokens
        let ctxLen = max(config.ngramSize - 1, 1)
        let combined = initialPLEHistory + Array(verifyBatch.prefix(countAccepted))
        if combined.count >= ctxLen {
            cache.pleTokenHistory = Array(combined[(combined.count - ctxLen)..<combined.count])
        }
        for l in 0..<config.numHiddenLayers where config.layerTypes[l] == .fullAttention {
            cache.qsaNumCompressedBlocks[l] = cache.position / config.indexerCompressRatio
        }

        // If the entire verify batch was accepted, live cache buffers are already at the final step!
        if stepIdx == verifyBatch.count - 1 { return }

        guard let cb = commandQueue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else { return }
        for l in 0..<config.numHiddenLayers {
            if let src = gdnStepStates[l], let dst = cache.gdnState[l] {
                blit.copy(from: src, sourceOffset: stepIdx * gdnSingleStepBytes, to: dst, destinationOffset: 0, size: gdnSingleStepBytes)
            }
            if let src = gdnConvStepStates[l], let dst = cache.gdnConvState[l] {
                blit.copy(from: src, sourceOffset: stepIdx * gdnConvSingleStepBytes, to: dst, destinationOffset: 0, size: gdnConvSingleStepBytes)
            }
        }
        if let src = pleConvStepStates, let dst = cache.pleConvState {
            blit.copy(from: src, sourceOffset: stepIdx * pleConvSingleStepBytes, to: dst, destinationOffset: 0, size: pleConvSingleStepBytes)
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }
}

/// Prefix prompt cache entry storing a verified token prefix + GDN/conv/PLE snapshot + last 4-stream hidden state.
/// Full-attention KV caches (`kCache`, `vCache`, `mtpKCache`, `mtpVCache`) already stay intact in-place up to `tokens.count`!
public final class Qwen4PrefixEntry: @unchecked Sendable {
    public var tokens: [Int32] = []
    public let snapshot: Qwen4CacheSnapshot
    public let lastResStreams: MTLBuffer // [hc_count * hidden_size] FP16 for MTP continuity

    public init(ctx: MetalContext, config: Qwen4Config) throws {
        self.snapshot = try Qwen4CacheSnapshot(ctx: ctx, config: config)
        self.lastResStreams = try ctx.makeBuffer(length: config.hcHiddenSize * 2)
    }

    /// Returns true if `newPrompt` strictly extends `tokens` (leaving at least 1 new suffix token to run).
    public func matchesPrefix(of newPrompt: [Int32]) -> Bool {
        guard !tokens.isEmpty, newPrompt.count > tokens.count else { return false }
        for i in 0..<tokens.count {
            if newPrompt[i] != tokens[i] { return false }
        }
        return true
    }

    public func save(tokens: [Int32], from cache: Qwen4Cache, lastResPtr: UnsafeRawPointer, commandQueue: MTLCommandQueue) {
        self.tokens = tokens
        cache.saveSnapshot(to: snapshot, commandQueue: commandQueue)
        memcpy(lastResStreams.contents(), lastResPtr, lastResStreams.length)
    }

    public func restore(into cache: Qwen4Cache, dstResPtr: UnsafeMutableRawPointer?, commandQueue: MTLCommandQueue) {
        cache.restoreSnapshot(from: snapshot, commandQueue: commandQueue)
        if let dst = dstResPtr {
            memcpy(dst, lastResStreams.contents(), lastResStreams.length)
        }
    }
}

/// Lightweight GPU state snapshot used by MTP speculative decoding for exact rollback on rejected drafts.
public final class Qwen4CacheSnapshot: @unchecked Sendable {
    public var position: Int = 0
    public var gdnState: [MTLBuffer?]
    public var gdnConvState: [MTLBuffer?]
    public var pleConvState: MTLBuffer?
    public var pleTokenHistory: [Int32] = []
    public var qsaNumCompressedBlocks: [Int] = []
    public var qsaTailStartPos: [Int] = []

    public init(ctx: MetalContext, config: Qwen4Config) throws {
        let L = config.numHiddenLayers
        gdnState = Array(repeating: nil, count: L)
        gdnConvState = Array(repeating: nil, count: L)
        for l in 0..<L where config.layerTypes[l] == .linearAttention {
            let stateBytes = config.linearNumValueHeads * config.linearKeyHeadDim * config.linearValueHeadDim * 4
            let convBytes = config.linearConvDim * max(config.linearConvKernelDim - 1, 1) * 2
            gdnState[l] = try ctx.makeBuffer(length: stateBytes)
            gdnConvState[l] = try ctx.makeBuffer(length: convBytes)
        }
        if !config.pleLayerIds.isEmpty {
            let pleConvLen = (config.pleConvKernelSize - 1) * config.ngramSize
            pleConvState = try ctx.makeBuffer(length: config.hcHiddenSize * pleConvLen * 2)
        }
    }
}

/// Holds all persistent inference caches for a single Qwen4-35B-A3B sequence.
public final class Qwen4Cache: @unchecked Sendable {
    public let config: Qwen4Config
    public let maxSeqLen: Int
    public var position: Int = 0
    public var mtpPosition: Int = 0

    // Per-layer Gated DeltaNet state (only allocated for linear_attention layers)
    public var gdnState: [MTLBuffer?]
    public var gdnConvState: [MTLBuffer?]

    // Per-layer Full Attention KV cache (only allocated for full_attention layers)
    public var kCache: [MTLBuffer?]
    public var vCache: [MTLBuffer?]

    // QSA compressed indexer key cache (for full_attention layers):
    // qsaRawK[l]: [maxSeqLen, indexer_head_dim] in FP16 (only 256 B/token/layer -> 2.5 MB @ 10k ctx!)
    // qsaCompressedK[l]: [maxBlocks, indexer_head_dim] in FP16 (compressed mean -> norm -> RoPE blocks)
    public var qsaRawK: [MTLBuffer?]
    public var qsaCompressedK: [MTLBuffer?]
    public var qsaTailStartPos: [Int]
    public var qsaNumCompressedBlocks: [Int]

    // PLE (Layer 1) caches
    public var pleConvState: MTLBuffer?
    public var pleTokenHistory: [Int32]

    // MTP full-attention KV cache (1 layer)
    public var mtpKCache: MTLBuffer?
    public var mtpVCache: MTLBuffer?

    public init(ctx: MetalContext, config: Qwen4Config, maxSeqLen: Int = 8192) throws {
        guard maxSeqLen >= 16 && maxSeqLen <= 1_048_576 else {
            throw Q4MetalError.invalidModel("Invalid maxSeqLen \(maxSeqLen) (expected 16...1048576)")
        }
        self.config = config
        self.maxSeqLen = maxSeqLen
        let L = config.numHiddenLayers

        self.gdnState = Array(repeating: nil, count: L)
        self.gdnConvState = Array(repeating: nil, count: L)
        self.kCache = Array(repeating: nil, count: L)
        self.vCache = Array(repeating: nil, count: L)
        self.qsaRawK = Array(repeating: nil, count: L)
        self.qsaCompressedK = Array(repeating: nil, count: L)
        self.qsaTailStartPos = Array(repeating: 0, count: L)
        self.qsaNumCompressedBlocks = Array(repeating: 0, count: L)

        for l in 0..<L {
            switch config.layerTypes[l] {
            case .linearAttention:
                let stateBytes = config.linearNumValueHeads * config.linearKeyHeadDim * config.linearValueHeadDim * 4
                let convBytes = config.linearConvDim * max(config.linearConvKernelDim - 1, 1) * 2
                gdnState[l] = try ctx.makeBuffer(length: stateBytes)
                gdnConvState[l] = try ctx.makeBuffer(length: convBytes)
            case .fullAttention:
                let kvBytes = maxSeqLen * config.numKeyValueHeads * config.headDim * 2
                kCache[l] = try ctx.makeBuffer(length: kvBytes)
                vCache[l] = try ctx.makeBuffer(length: kvBytes)

                let rawIdxBytes = maxSeqLen * config.indexerHeadDim * 2
                let maxBlocks = max(1, (maxSeqLen + config.indexerCompressRatio - 1) / config.indexerCompressRatio)
                let compBytes = maxBlocks * config.indexerHeadDim * 2
                qsaRawK[l] = try ctx.makeBuffer(length: rawIdxBytes)
                qsaCompressedK[l] = try ctx.makeBuffer(length: compBytes)
            }
        }

        if !config.pleLayerIds.isEmpty {
            let pleConvLen = (config.pleConvKernelSize - 1) * config.ngramSize
            pleConvState = try ctx.makeBuffer(length: config.hcHiddenSize * pleConvLen * 2)
        }
        let eos = Int32(config.eosTokenIds.first ?? 0)
        self.pleTokenHistory = Array(repeating: eos, count: max(config.ngramSize - 1, 1))

        if config.mtpNumHiddenLayers > 0 {
            let kvBytes = maxSeqLen * config.numKeyValueHeads * config.headDim * 2
            mtpKCache = try ctx.makeBuffer(length: kvBytes)
            mtpVCache = try ctx.makeBuffer(length: kvBytes)
        }

        reset()
    }

    public func reset() {
        position = 0
        mtpPosition = 0
        for b in gdnState.compactMap({ $0 }) { memset(b.contents(), 0, b.length) }
        for b in gdnConvState.compactMap({ $0 }) { memset(b.contents(), 0, b.length) }
        for l in 0..<config.numHiddenLayers {
            qsaTailStartPos[l] = 0
            qsaNumCompressedBlocks[l] = 0
        }
        if let ple = pleConvState { memset(ple.contents(), 0, ple.length) }
        let eos = Int32(config.eosTokenIds.first ?? 0)
        pleTokenHistory = Array(repeating: eos, count: max(config.ngramSize - 1, 1))
    }

    /// Saves GDN/conv/PLE state into `snap` via GPU blit (<0.1 ms on M5 Max unified memory).
    public func saveSnapshot(to snap: Qwen4CacheSnapshot, commandQueue: MTLCommandQueue) {
        snap.position = position
        snap.pleTokenHistory = pleTokenHistory
        snap.qsaNumCompressedBlocks = qsaNumCompressedBlocks
        snap.qsaTailStartPos = qsaTailStartPos

        guard let cb = commandQueue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else { return }
        for l in 0..<config.numHiddenLayers {
            if let src = gdnState[l], let dst = snap.gdnState[l] {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
            }
            if let src = gdnConvState[l], let dst = snap.gdnConvState[l] {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
            }
        }
        if let src = pleConvState, let dst = snap.pleConvState {
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    /// Restores GDN/conv/PLE state from `snap` (used on speculative draft rejection before replaying accepted tokens).
    public func restoreSnapshot(from snap: Qwen4CacheSnapshot, commandQueue: MTLCommandQueue) {
        position = snap.position
        pleTokenHistory = snap.pleTokenHistory
        qsaNumCompressedBlocks = snap.qsaNumCompressedBlocks
        qsaTailStartPos = snap.qsaTailStartPos

        guard let cb = commandQueue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else { return }
        for l in 0..<config.numHiddenLayers {
            if let src = snap.gdnState[l], let dst = gdnState[l] {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
            }
            if let src = snap.gdnConvState[l], let dst = gdnConvState[l] {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
            }
        }
        if let src = snap.pleConvState, let dst = pleConvState {
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }
}
