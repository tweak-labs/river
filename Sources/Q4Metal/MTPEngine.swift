import Foundation
import Metal

// MARK: - BF16 MTP Speculative-Draft Weights (model-00013-of-00013.safetensors)

public struct BF16HCWeights: @unchecked Sendable {
    public let hcNorm: TensorView
    public let down: TensorView
    public let up: TensorView
    public let blockInject: TensorView?
}

public struct MTPWeights: @unchecked Sendable {
    public let preFcNormEmbedding: TensorView
    public let preFcNormHidden: TensorView
    public let fcEmbedding: TensorView
    public let fcHidden: TensorView

    public let attnHC: BF16HCWeights
    public let qProj: TensorView
    public let kProj: TensorView
    public let vProj: TensorView
    public let oProj: TensorView
    public let qNorm: TensorView
    public let kNorm: TensorView

    public let mlpHC: BF16HCWeights
    public let routerGate: TensorView
    public let expertsGateUp: TensorView // [E, 2*inter, hidden] bf16
    public let expertsDown: TensorView   // [E, hidden, inter] bf16
    public let sharedGate: TensorView
    public let sharedUp: TensorView
    public let sharedDown: TensorView
    public let sharedExpertGate: TensorView

    public let finalHC: BF16HCWeights

    public static func tryLoad(from store: ShardedSafetensors) -> MTPWeights? {
        let p = "language_model.model.mtp"
        let l0 = "\(p).layers.0"
        guard let preEmb = store.tensor("\(p).pre_fc_norm_embedding.weight"),
              let preHid = store.tensor("\(p).pre_fc_norm_hidden.weight"),
              let fcEmb = store.tensor("\(p).fc_embedding.weight"),
              let fcHid = store.tensor("\(p).fc_hidden.weight"),
              let aNorm = store.tensor("\(l0).attn_hyper_connection.hc_norm.weight"),
              let aDown = store.tensor("\(l0).attn_hyper_connection.input_mix_weight_down.weight"),
              let aUp = store.tensor("\(l0).attn_hyper_connection.input_mix_weight_up.weight"),
              let aInj = store.tensor("\(l0).attn_hyper_connection.block_inject_weight.weight"),
              let qP = store.tensor("\(l0).self_attn.q_proj.weight"),
              let kP = store.tensor("\(l0).self_attn.k_proj.weight"),
              let vP = store.tensor("\(l0).self_attn.v_proj.weight"),
              let oP = store.tensor("\(l0).self_attn.o_proj.weight"),
              let qN = store.tensor("\(l0).self_attn.q_norm.weight"),
              let kN = store.tensor("\(l0).self_attn.k_norm.weight"),
              let mNorm = store.tensor("\(l0).mlp_hyper_connection.hc_norm.weight"),
              let mDown = store.tensor("\(l0).mlp_hyper_connection.input_mix_weight_down.weight"),
              let mUp = store.tensor("\(l0).mlp_hyper_connection.input_mix_weight_up.weight"),
              let mInj = store.tensor("\(l0).mlp_hyper_connection.block_inject_weight.weight"),
              let rGate = store.tensor("\(l0).mlp.gate.weight"),
              let eGU = store.tensor("\(l0).mlp.experts.gate_up_proj"),
              let eDown = store.tensor("\(l0).mlp.experts.down_proj"),
              let sGate = store.tensor("\(l0).mlp.shared_expert.gate_proj.weight"),
              let sUp = store.tensor("\(l0).mlp.shared_expert.up_proj.weight"),
              let sDown = store.tensor("\(l0).mlp.shared_expert.down_proj.weight"),
              let sEG = store.tensor("\(l0).mlp.shared_expert_gate.weight"),
              let fNorm = store.tensor("\(p).hyper_connection_mixer.hc_norm.weight"),
              let fDown = store.tensor("\(p).hyper_connection_mixer.input_mix_weight_down.weight"),
              let fUp = store.tensor("\(p).hyper_connection_mixer.input_mix_weight_up.weight")
        else { return nil }

        let allTensors = [preEmb, preHid, fcEmb, fcHid, aNorm, aDown, aUp, aInj, qP, kP, vP, oP, qN, kN,
                          mNorm, mDown, mUp, mInj, rGate, eGU, eDown, sGate, sUp, sDown, sEG, fNorm, fDown, fUp]
        guard allTensors.allSatisfy({ $0.dtype == .bf16 }) else { return nil }

        return MTPWeights(
            preFcNormEmbedding: preEmb,
            preFcNormHidden: preHid,
            fcEmbedding: fcEmb,
            fcHidden: fcHid,
            attnHC: BF16HCWeights(hcNorm: aNorm, down: aDown, up: aUp, blockInject: aInj),
            qProj: qP, kProj: kP, vProj: vP, oProj: oP, qNorm: qN, kNorm: kN,
            mlpHC: BF16HCWeights(hcNorm: mNorm, down: mDown, up: mUp, blockInject: mInj),
            routerGate: rGate, expertsGateUp: eGU, expertsDown: eDown,
            sharedGate: sGate, sharedUp: sUp, sharedDown: sDown, sharedExpertGate: sEG,
            finalHC: BF16HCWeights(hcNorm: fNorm, down: fDown, up: fUp, blockInject: nil)
        )
    }
}

/// GPU-quantized Q8 representation of the BF16 MTP head (~2x less DRAM bandwidth + enables Metal 4 NAX batched prefill!).
public struct QuantizedMTPWeights: @unchecked Sendable {
    public let preFcNormEmbedding: TensorView
    public let preFcNormHidden: TensorView
    public let fcEmbedding: QuantizedTensor
    public let fcHidden: QuantizedTensor

    public let attnHC: GatedResidualWeights
    public let qProj: QuantizedTensor
    public let kProj: QuantizedTensor
    public let vProj: QuantizedTensor
    public let oProj: QuantizedTensor
    public let qNorm: TensorView
    public let kNorm: TensorView

    public let mlpHC: GatedResidualWeights
    public let moe: SparseMoEWeights
    public let finalHC: GatedResidualWeights

    public static func build(from bf16: MTPWeights, kernels: Q4Kernels, config: Qwen4Config) throws -> QuantizedMTPWeights {
        let D = config.hiddenSize
        let HCD = config.hcHiddenSize
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim

        func checkNorm(_ t: TensorView, expected: Int, name: String) throws -> TensorView {
            guard t.dtype == .bf16 && t.elementCount == expected else {
                throw Q4MetalError.invalidModel("MTP norm \(name) mismatch: got \(t.dtype.rawValue)[\(t.elementCount)], expected BF16[\(expected)]")
            }
            return t
        }

        func qHC(_ hc: BF16HCWeights, name: String) throws -> GatedResidualWeights {
            GatedResidualWeights(
                hcNorm: try checkNorm(hc.hcNorm, expected: HCD, name: "\(name).hc_norm"),
                down: try kernels.quantizeBF16TensorToQ8(hc.down, outFeatures: config.hcLowrank, inFeatures: HCD),
                up: try kernels.quantizeBF16TensorToQ8(hc.up, outFeatures: HCD, inFeatures: config.hcLowrank),
                blockInject: try hc.blockInject.map { try kernels.quantizeBF16TensorToQ8($0, outFeatures: config.hcCount, inFeatures: HCD) }
            )
        }

        let moe = SparseMoEWeights(
            routerGate: try kernels.quantizeBF16TensorToQ8(bf16.routerGate, outFeatures: config.numExperts, inFeatures: D),
            switchGateProj: try kernels.quantizeBF16TensorToQ8(bf16.expertsGateUp, outFeatures: config.moeIntermediateSize, inFeatures: D, numExperts: config.numExperts, rowOffset: 0, rowStride: 2 * config.moeIntermediateSize),
            switchUpProj: try kernels.quantizeBF16TensorToQ8(bf16.expertsGateUp, outFeatures: config.moeIntermediateSize, inFeatures: D, numExperts: config.numExperts, rowOffset: config.moeIntermediateSize, rowStride: 2 * config.moeIntermediateSize),
            switchDownProj: try kernels.quantizeBF16TensorToQ8(bf16.expertsDown, outFeatures: D, inFeatures: config.moeIntermediateSize, numExperts: config.numExperts),
            sharedGateProj: try kernels.quantizeBF16TensorToQ8(bf16.sharedGate, outFeatures: config.sharedExpertIntermediateSize, inFeatures: D),
            sharedUpProj: try kernels.quantizeBF16TensorToQ8(bf16.sharedUp, outFeatures: config.sharedExpertIntermediateSize, inFeatures: D),
            sharedDownProj: try kernels.quantizeBF16TensorToQ8(bf16.sharedDown, outFeatures: D, inFeatures: config.sharedExpertIntermediateSize),
            sharedExpertGate: try kernels.quantizeBF16TensorToQ8(bf16.sharedExpertGate, outFeatures: 1, inFeatures: D)
        )

        return QuantizedMTPWeights(
            preFcNormEmbedding: try checkNorm(bf16.preFcNormEmbedding, expected: D, name: "pre_fc_norm_embedding"),
            preFcNormHidden: try checkNorm(bf16.preFcNormHidden, expected: HCD, name: "pre_fc_norm_hidden"),
            fcEmbedding: try kernels.quantizeBF16TensorToQ8(bf16.fcEmbedding, outFeatures: D, inFeatures: D),
            fcHidden: try kernels.quantizeBF16TensorToQ8(bf16.fcHidden, outFeatures: D, inFeatures: D),
            attnHC: try qHC(bf16.attnHC, name: "attn_hc"),
            qProj: try kernels.quantizeBF16TensorToQ8(bf16.qProj, outFeatures: qDim * 2, inFeatures: D),
            kProj: try kernels.quantizeBF16TensorToQ8(bf16.kProj, outFeatures: kvDim, inFeatures: D),
            vProj: try kernels.quantizeBF16TensorToQ8(bf16.vProj, outFeatures: kvDim, inFeatures: D),
            oProj: try kernels.quantizeBF16TensorToQ8(bf16.oProj, outFeatures: D, inFeatures: qDim),
            qNorm: try checkNorm(bf16.qNorm, expected: config.headDim, name: "q_norm"),
            kNorm: try checkNorm(bf16.kNorm, expected: config.headDim, name: "k_norm"),
            mlpHC: try qHC(bf16.mlpHC, name: "mlp_hc"),
            moe: moe,
            finalHC: try qHC(bf16.finalHC, name: "final_hc")
        )
    }
}

// MARK: - Generation Result & Metrics

public struct GenerationStats: Sendable {
    public let promptTokens: Int
    public let generatedTokens: Int
    public let prefillSeconds: Double
    public let decodeSeconds: Double
    public let mtpDrafted: Int
    public let mtpAccepted: Int

    public var prefillTokPerSec: Double { prefillSeconds > 0 ? Double(promptTokens) / prefillSeconds : 0 }
    public var decodeTokPerSec: Double { decodeSeconds > 0 ? Double(generatedTokens) / decodeSeconds : 0 }
    public var mtpAcceptRate: Double { mtpDrafted > 0 ? Double(mtpAccepted) / Double(mtpDrafted) : 0 }
}

// MARK: - Adaptive Draft-Depth Controller (K = 0..4 based on Rolling EWMA Acceptance)

public struct AdaptiveMTPController: Sendable {
    public var ewmaAccept: Float = 0.65
    private var skipCountdown: Int = 0

    public init() {}

    public mutating func nextDraftCount(maxK: Int) -> Int {
        if skipCountdown > 0 {
            skipCountdown -= 1
            return 0
        }
        if ewmaAccept >= 0.72 { return min(4, maxK) }
        if ewmaAccept >= 0.48 { return min(3, maxK) }
        if ewmaAccept >= 0.30 { return min(2, maxK) }
        if ewmaAccept >= 0.18 { return min(1, maxK) }
        // Very unpredictable output: pause MTP for 4 pure M=1 steps, then probe with K=1
        skipCountdown = 4
        return 0
    }

    public mutating func record(accepted: Int, drafted: Int) {
        guard drafted > 0 else { return }
        let rate = Float(accepted) / Float(drafted)
        ewmaAccept = 0.70 * ewmaAccept + 0.30 * rate
    }
}

// MARK: - Reusable Q8-Accelerated MTP Drafter (Batched Single-CB Prefill + GPU Argmax!)

public final class MTPDrafter: @unchecked Sendable {
    public let model: Qwen4Model
    public let qMTP: QuantizedMTPWeights?
    /// Lightweight 4-bit shadow lm_head (271 MB vs 542 MB) used ONLY for fast drafting; main verify uses full 8-bit lm_head (100% lossless!).
    public let draftLMHead: QuantizedTensor
    public let scratchEmb: MTLBuffer      // [maxBatch, D]
    public let scratchHidNorm: MTLBuffer  // [maxBatch, hc_count * D]
    public let scratchHidProj: MTLBuffer  // [maxBatch, hc_count * D]
    public let hiddenBuf: MTLBuffer       // [hc_count * D] (4-stream pre-final-mixer residual R_c)
    public let argmaxVals: MTLBuffer      // [8, 256] float32
    public let argmaxIds: MTLBuffer       // [8, 256] int32
    public let argmaxOut: MTLBuffer       // [8] int32
    public let draftChainToks: MTLBuffer  // [8] int32 (GPU-chained token IDs for zero-sync K-step drafting!)

    public init(model: Qwen4Model, maxPrefillBatch: Int = 512) throws {
        self.model = model
        let D = model.config.hiddenSize
        let HCD = model.config.hcHiddenSize
        if let rawMTP = model.mtpWeights {
            self.qMTP = try QuantizedMTPWeights.build(from: rawMTP, kernels: model.kernels, config: model.config)
            // Requantize 8-bit lm_head -> 4-bit shadow copy (<15 ms on GPU!) for 2x faster MTP drafting
            self.draftLMHead = try model.kernels.requantizeQ8TensorToQ4(model.lmHead)
        } else {
            self.qMTP = nil
            self.draftLMHead = model.lmHead
        }
        self.scratchEmb = try model.ctx.makeBuffer(length: maxPrefillBatch * D * 2)
        self.scratchHidNorm = try model.ctx.makeBuffer(length: maxPrefillBatch * HCD * 2)
        self.scratchHidProj = try model.ctx.makeBuffer(length: maxPrefillBatch * HCD * 2)
        self.hiddenBuf = try model.ctx.makeBuffer(length: HCD * 2)
        self.argmaxVals = try model.ctx.makeBuffer(length: 8 * 256 * 4)
        self.argmaxIds = try model.ctx.makeBuffer(length: 8 * 256 * 4)
        self.argmaxOut = try model.ctx.makeBuffer(length: 8 * 4)
        self.draftChainToks = try model.ctx.makeBuffer(length: 8 * 4)
    }

    /// Populates `mtpKCache`/`mtpVCache` for an ENTIRE prompt chunk `[startPos ..< startPos + M]` in
    /// ONE single Metal command buffer using Metal 4 NAX batched Q8 GEMMs (~20-30x faster than per-token loop!).
    public func prefillKV(
        nextTokens: [Int32],
        resStreamsIn: MTLBuffer,
        startPos: Int,
        cache: Qwen4Cache,
        scratch: Qwen4Scratchpad
    ) throws {
        let M = nextTokens.count
        let cfg = model.config
        let HCD = cfg.hcHiddenSize
        guard M > 0,
              M <= scratch.maxBatch,
              M * HCD * 2 <= scratchHidNorm.length,
              startPos >= 0,
              startPos + M <= cache.maxSeqLen,
              let q = qMTP,
              let kCache = cache.mtpKCache, let vCache = cache.mtpVCache,
              let cb = model.ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            return
        }
        let k = model.kernels
        let D = cfg.hiddenSize
        let HC = cfg.hcCount
        let invHC = 1.0 / Float(HC)

        let tokPtr = scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: M)
        for i in 0..<M {
            let tid = Int(nextTokens[i])
            guard tid >= 0 && tid < cfg.vocabSize else {
                throw Q4MetalError.invalidModel("MTP prefill token ID \(tid) out of bounds")
            }
            tokPtr[i] = nextTokens[i]
        }

        // 1. Batched embed + per-stream pre_fc_norm_hidden + pre_fc_norm_embedding
        k.encodeEmbedLookup(encoder: enc, tokenIds: scratch.tokenIds, embed: model.embedTokens, out: scratch.embedBuf, M: M, hiddenSize: D)
        k.encodeRMSNorm1PlusW(encoder: enc, x: resStreamsIn, weight: q.preFcNormHidden, y: scratchHidNorm, M: M, totalDim: HCD, groupSize: D, eps: cfg.rmsNormEps)
        enc.memoryBarrier(scope: .buffers)

        k.encodeRMSNorm1PlusW(encoder: enc, x: scratch.embedBuf, weight: q.preFcNormEmbedding, y: scratchEmb, M: M, totalDim: D, groupSize: D, eps: cfg.rmsNormEps)
        enc.memoryBarrier(scope: .buffers)

        // 2. Batched fc_embedding [M, D] and fc_hidden [M * HC, D] (contiguous `[M, HC, D]` = `[M*HC, D]` -> 1 NAX GEMM!!)
        k.encodeQuantizedLinear(encoder: enc, x: scratchEmb, weight: q.fcEmbedding, y: scratch.embedBuf, M: M)
        k.encodeQuantizedLinear(encoder: enc, x: scratchHidNorm, weight: q.fcHidden, y: scratchHidProj, M: M * HC)
        enc.memoryBarrier(scope: .buffers)

        // 3. R_in[m, s, d] = scratchHidProj[m, s, d] + e[m, d]
        var addDims = SIMD3<UInt32>(UInt32(M), UInt32(D), UInt32(HC))
        enc.setComputePipelineState(k.mtpAddEmbedStreams)
        enc.setBuffer(scratchHidProj, offset: 0, index: 0)
        enc.setBuffer(scratch.embedBuf, offset: 0, index: 1)
        enc.setBuffer(scratch.resStreams, offset: 0, index: 2)
        enc.setBytes(&addDims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (M * HCD + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 4. Batched attnHC mix -> K/V projections -> qsaPrepQKV writing mtpKCache/mtpVCache[startPos..<startPos+M]!
        k.encodeRMSNorm1PlusW(encoder: enc, x: scratch.resStreams, weight: q.attnHC.hcNorm, y: scratch.hcNormed, M: M, totalDim: HCD, groupSize: D, eps: cfg.rmsNormEps)
        enc.memoryBarrier(scope: .buffers)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.hcNormed, weight: q.attnHC.down, y: scratch.hcLowRank, M: M, scaleOut: invHC, applySiLU: true)
        enc.memoryBarrier(scope: .buffers)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.hcLowRank, weight: q.attnHC.up, y: scratch.hcGate, M: M)
        enc.memoryBarrier(scope: .buffers)
        k.encodeHCMixCombine(encoder: enc, xNorm: scratch.hcNormed, gate: scratch.hcGate, out: scratch.subInput, M: M, hiddenSize: D, hcCount: HC)
        enc.memoryBarrier(scope: .buffers)

        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.qProj, y: scratch.attnQGate, M: M)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.kProj, y: scratch.attnK, M: M)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.vProj, y: scratch.attnV, M: M)
        enc.memoryBarrier(scope: .buffers)

        var prep = AttnPrepParams(
            M: UInt32(M), startPos: UInt32(startPos),
            numQHeads: UInt32(cfg.numAttentionHeads), numKVHeads: UInt32(cfg.numKeyValueHeads),
            headDim: UInt32(cfg.headDim), rotaryDim: UInt32(cfg.rotaryDim),
            ropeTheta: cfg.mtpRopeTheta, eps: cfg.rmsNormEps
        )
        enc.setComputePipelineState(k.qsaPrepQKV)
        enc.setBuffer(scratch.attnQGate, offset: 0, index: 0)
        enc.setBuffer(scratch.attnK, offset: 0, index: 1)
        enc.setBuffer(scratch.attnV, offset: 0, index: 2)
        enc.setBuffer(q.qNorm.buffer, offset: q.qNorm.offset, index: 3)
        enc.setBuffer(q.kNorm.buffer, offset: q.kNorm.offset, index: 4)
        enc.setBuffer(scratch.attnQ, offset: 0, index: 5)
        enc.setBuffer(scratch.attnGate, offset: 0, index: 6)
        enc.setBuffer(kCache, offset: 0, index: 7)
        enc.setBuffer(vCache, offset: 0, index: 8)
        enc.setBytes(&prep, length: MemoryLayout<AttnPrepParams>.size, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: M * (cfg.numAttentionHeads + cfg.numKeyValueHeads), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    /// Runs a single Q8-accelerated MTP draft step (2x faster than BF16!) + optional GPU argmax in ONE command buffer!
    @discardableResult
    public func step(
        tokenId: Int32,
        hiddenIn: MTLBuffer,
        mtpPos: Int,
        cache: Qwen4Cache,
        scratch: Qwen4Scratchpad,
        runGPUArgmax: Bool = false
    ) throws -> Int32 {
        guard mtpPos >= 0 && mtpPos < cache.maxSeqLen,
              Int(tokenId) >= 0 && Int(tokenId) < model.config.vocabSize,
              let q = qMTP,
              let kCache = cache.mtpKCache, let vCache = cache.mtpVCache,
              let cb = model.ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }
        let cfg = model.config
        let k = model.kernels
        let D = cfg.hiddenSize
        let HC = cfg.hcCount
        let HCD = cfg.hcHiddenSize
        let invHC = 1.0 / Float(HC)

        scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: 1)[0] = tokenId
        k.encodeEmbedLookup(encoder: enc, tokenIds: scratch.tokenIds, embed: model.embedTokens, out: scratch.embedBuf, M: 1, hiddenSize: D)
        k.encodeRMSNorm1PlusW(encoder: enc, x: hiddenIn, weight: q.preFcNormHidden, y: scratchHidNorm, M: 1, totalDim: HCD, groupSize: D, eps: cfg.rmsNormEps)
        enc.memoryBarrier(scope: .buffers)

        k.encodeRMSNorm1PlusW(encoder: enc, x: scratch.embedBuf, weight: q.preFcNormEmbedding, y: scratchEmb, M: 1, totalDim: D, groupSize: D, eps: cfg.rmsNormEps)
        enc.memoryBarrier(scope: .buffers)

        // fc_embedding [1, D] + fc_hidden [4, D] (all 4 HC streams in ONE q8_gemm_m4 weight read!)
        k.encodeQuantizedLinear(encoder: enc, x: scratchEmb, weight: q.fcEmbedding, y: scratch.embedBuf, M: 1)
        k.encodeQuantizedLinear(encoder: enc, x: scratchHidNorm, weight: q.fcHidden, y: scratchHidProj, M: HC)
        enc.memoryBarrier(scope: .buffers)

        var addDims = SIMD3<UInt32>(1, UInt32(D), UInt32(HC))
        enc.setComputePipelineState(k.mtpAddEmbedStreams)
        enc.setBuffer(scratchHidProj, offset: 0, index: 0)
        enc.setBuffer(scratch.embedBuf, offset: 0, index: 1)
        enc.setBuffer(scratch.resStreams, offset: 0, index: 2)
        enc.setBytes(&addDims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (HCD + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        func encodeQ8HC(_ hc: GatedResidualWeights) {
            k.encodeRMSNorm1PlusW(encoder: enc, x: scratch.resStreams, weight: hc.hcNorm, y: scratch.hcNormed, M: 1, totalDim: HCD, groupSize: D, eps: cfg.rmsNormEps)
            enc.memoryBarrier(scope: .buffers)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.hcNormed, weight: hc.down, y: scratch.hcLowRank, M: 1, scaleOut: invHC, applySiLU: true)
            if let inj = hc.blockInject {
                k.encodeQuantizedLinear(encoder: enc, x: scratch.hcNormed, weight: inj, y: scratch.hcInjectRaw, M: 1, scaleOut: invHC)
            }
            enc.memoryBarrier(scope: .buffers)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.hcLowRank, weight: hc.up, y: scratch.hcGate, M: 1)
            enc.memoryBarrier(scope: .buffers)
            k.encodeHCMixCombine(encoder: enc, xNorm: scratch.hcNormed, gate: scratch.hcGate, out: scratch.subInput, M: 1, hiddenSize: D, hcCount: HC)
            enc.memoryBarrier(scope: .buffers)
        }

        // Full Attention (Q8)
        encodeQ8HC(q.attnHC)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.qProj, y: scratch.attnQGate, M: 1)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.kProj, y: scratch.attnK, M: 1)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.vProj, y: scratch.attnV, M: 1)
        enc.memoryBarrier(scope: .buffers)

        var prep = AttnPrepParams(
            M: 1, startPos: UInt32(mtpPos),
            numQHeads: UInt32(cfg.numAttentionHeads), numKVHeads: UInt32(cfg.numKeyValueHeads),
            headDim: UInt32(cfg.headDim), rotaryDim: UInt32(cfg.rotaryDim),
            ropeTheta: cfg.mtpRopeTheta, eps: cfg.rmsNormEps
        )
        enc.setComputePipelineState(k.qsaPrepQKV)
        enc.setBuffer(scratch.attnQGate, offset: 0, index: 0)
        enc.setBuffer(scratch.attnK, offset: 0, index: 1)
        enc.setBuffer(scratch.attnV, offset: 0, index: 2)
        enc.setBuffer(q.qNorm.buffer, offset: q.qNorm.offset, index: 3)
        enc.setBuffer(q.kNorm.buffer, offset: q.kNorm.offset, index: 4)
        enc.setBuffer(scratch.attnQ, offset: 0, index: 5)
        enc.setBuffer(scratch.attnGate, offset: 0, index: 6)
        enc.setBuffer(kCache, offset: 0, index: 7)
        enc.setBuffer(vCache, offset: 0, index: 8)
        enc.setBytes(&prep, length: MemoryLayout<AttnPrepParams>.size, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads + cfg.numKeyValueHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let kvLen = mtpPos + 1
        if cfg.headDim == 256 && kvLen >= 128 {
            let numSplits = min(16, max(4, kvLen / 64))
            var fParams = FlashAttnParams(
                M: 1, startPos: UInt32(mtpPos),
                numQHeads: UInt32(cfg.numAttentionHeads), numKVHeads: UInt32(cfg.numKeyValueHeads),
                headDim: UInt32(cfg.headDim), useTopK: 0, topkCount: 0, numSplits: UInt32(numSplits),
                scale: 1.0 / sqrt(Float(cfg.headDim))
            )
            enc.setComputePipelineState(k.qsaFlashDecodeSplit)
            enc.setBuffer(scratch.attnQ, offset: 0, index: 0)
            enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(vCache, offset: 0, index: 2)
            enc.setBuffer(scratch.attnPartialOut, offset: 0, index: 3)
            enc.setBuffer(scratch.attnPartialML, offset: 0, index: 4)
            enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads, height: numSplits, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            enc.setComputePipelineState(k.qsaFlashDecodeReduce)
            enc.setBuffer(scratch.attnPartialOut, offset: 0, index: 0)
            enc.setBuffer(scratch.attnPartialML, offset: 0, index: 1)
            enc.setBuffer(scratch.attnGate, offset: 0, index: 2)
            enc.setBuffer(scratch.attnOut, offset: 0, index: 3)
            enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            var fParams = FlashAttnParams(
                M: 1, startPos: UInt32(mtpPos),
                numQHeads: UInt32(cfg.numAttentionHeads), numKVHeads: UInt32(cfg.numKeyValueHeads),
                headDim: UInt32(cfg.headDim), useTopK: 0, topkCount: 0, numSplits: 1,
                scale: 1.0 / sqrt(Float(cfg.headDim))
            )
            enc.setComputePipelineState(k.qsaFlashAttnGated)
            enc.setBuffer(scratch.attnQ, offset: 0, index: 0)
            enc.setBuffer(scratch.attnGate, offset: 0, index: 1)
            enc.setBuffer(kCache, offset: 0, index: 2)
            enc.setBuffer(vCache, offset: 0, index: 3)
            enc.setBuffer(scratch.attnTopKDummy, offset: 0, index: 4)
            enc.setBuffer(scratch.attnOut, offset: 0, index: 5)
            enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        enc.memoryBarrier(scope: .buffers)

        k.encodeQuantizedLinear(encoder: enc, x: scratch.attnOut, weight: q.oProj, y: scratch.subOutput, M: 1)
        enc.memoryBarrier(scope: .buffers)
        k.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: 1, hiddenSize: D, hcCount: HC)
        enc.memoryBarrier(scope: .buffers)

        // Sparse MoE (Q8 — reuses our fast fused F16-specialized kernels!)
        encodeQ8HC(q.mlpHC)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.sharedGateProj, y: scratch.sharedGateBuf, M: 1)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.sharedUpProj, y: scratch.sharedUpBuf, M: 1)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.sharedExpertGate, y: scratch.sharedScalarGate, M: 1)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.routerGate, y: scratch.routerLogits, M: 1)
        enc.memoryBarrier(scope: .buffers)

        k.encodeSwiGLUMul(encoder: enc, gate: scratch.sharedGateBuf, up: scratch.sharedUpBuf, out: scratch.sharedGateBuf, count: cfg.sharedExpertIntermediateSize)
        k.encodeMoERouterTopK(encoder: enc, logits: scratch.routerLogits, topKIdx: scratch.routerTopKIdx, topKWeights: scratch.routerTopKW, M: 1, config: cfg)
        enc.memoryBarrier(scope: .buffers)

        k.encodeQuantizedLinear(encoder: enc, x: scratch.sharedGateBuf, weight: q.moe.sharedDownProj, y: scratch.sharedOutBuf, M: 1)
        k.encodeMoESwitchGateUp(encoder: enc, x: scratch.subInput, topKIdx: scratch.routerTopKIdx, gateW: q.moe.switchGateProj, upW: q.moe.switchUpProj, mid: scratch.moeMid, M: 1, config: cfg)
        enc.memoryBarrier(scope: .buffers)

        k.encodeMoESwitchDownCombine(
            encoder: enc, mid: scratch.moeMid, topKIdx: scratch.routerTopKIdx, topKWeights: scratch.routerTopKW,
            downW: q.moe.switchDownProj, sharedOut: scratch.sharedOutBuf, sharedGate: scratch.sharedScalarGate,
            out: scratch.subOutput, M: 1, config: cfg
        )
        enc.memoryBarrier(scope: .buffers)

        k.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: 1, hiddenSize: D, hcCount: HC)
        enc.memoryBarrier(scope: .buffers)

        // Final MTP HC mixer -> fast 4-bit shadow draft lm_head -> optional GPU argmax!
        encodeQ8HC(q.finalHC)
        k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: draftLMHead, y: scratch.logits, M: 1)
        if runGPUArgmax {
            enc.memoryBarrier(scope: .buffers)
            k.encodeGPUArgmax(encoder: enc, logits: scratch.logits, blockVals: argmaxVals, blockIds: argmaxIds, outIds: argmaxOut, M: 1, vocabSize: cfg.vocabSize)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        // Relay 4-stream pre-mixer R_out [hc_count * D] to the next chained draft step
        memcpy(hiddenBuf.contents(), scratch.resStreams.contents(), HCD * 2)
        return runGPUArgmax ? argmaxOut.contents().bindMemory(to: Int32.self, capacity: 1)[0] : -1
    }

    /// Encodes ALL `kDraft` greedy draft steps into ONE SINGLE Metal command buffer (ZERO CPU<->GPU sync between drafts!)
    /// using the 4-bit shadow draft lm_head (~2x faster drafting, 100% lossless via 8-bit main verify!).
    public func draftChainGreedy(
        firstToken: Int32,
        kDraft: Int,
        startMtpPos: Int,
        cache: Qwen4Cache,
        scratch: Qwen4Scratchpad
    ) throws -> [Int32] {
        guard kDraft >= 1 && kDraft <= 4,
              startMtpPos >= 0 && startMtpPos + kDraft <= cache.maxSeqLen,
              Int(firstToken) >= 0 && Int(firstToken) < model.config.vocabSize,
              let q = qMTP,
              let kCache = cache.mtpKCache, let vCache = cache.mtpVCache,
              let cb = model.ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }
        let cfg = model.config
        let k = model.kernels
        let D = cfg.hiddenSize
        let HC = cfg.hcCount
        let HCD = cfg.hcHiddenSize
        let invHC = 1.0 / Float(HC)

        draftChainToks.contents().bindMemory(to: Int32.self, capacity: 8)[0] = firstToken

        func encodeQ8HC(_ hc: GatedResidualWeights) {
            k.encodeRMSNorm1PlusW(encoder: enc, x: scratch.resStreams, weight: hc.hcNorm, y: scratch.hcNormed, M: 1, totalDim: HCD, groupSize: D, eps: cfg.rmsNormEps)
            enc.memoryBarrier(scope: .buffers)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.hcNormed, weight: hc.down, y: scratch.hcLowRank, M: 1, scaleOut: invHC, applySiLU: true)
            if let inj = hc.blockInject {
                k.encodeQuantizedLinear(encoder: enc, x: scratch.hcNormed, weight: inj, y: scratch.hcInjectRaw, M: 1, scaleOut: invHC)
            }
            enc.memoryBarrier(scope: .buffers)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.hcLowRank, weight: hc.up, y: scratch.hcGate, M: 1)
            enc.memoryBarrier(scope: .buffers)
            k.encodeHCMixCombine(encoder: enc, xNorm: scratch.hcNormed, gate: scratch.hcGate, out: scratch.subInput, M: 1, hiddenSize: D, hcCount: HC)
            enc.memoryBarrier(scope: .buffers)
        }

        for stepIdx in 0..<kDraft {
            let mtpPos = startMtpPos + stepIdx
            // Read token ID directly from GPU-chained draftChainToks[stepIdx]!
            k.encodeEmbedLookup(encoder: enc, tokenIds: draftChainToks, tokenIdsOffset: stepIdx * 4, embed: model.embedTokens, out: scratch.embedBuf, M: 1, hiddenSize: D)
            k.encodeRMSNorm1PlusW(encoder: enc, x: hiddenBuf, weight: q.preFcNormHidden, y: scratchHidNorm, M: 1, totalDim: HCD, groupSize: D, eps: cfg.rmsNormEps)
            enc.memoryBarrier(scope: .buffers)

            k.encodeRMSNorm1PlusW(encoder: enc, x: scratch.embedBuf, weight: q.preFcNormEmbedding, y: scratchEmb, M: 1, totalDim: D, groupSize: D, eps: cfg.rmsNormEps)
            enc.memoryBarrier(scope: .buffers)

            k.encodeQuantizedLinear(encoder: enc, x: scratchEmb, weight: q.fcEmbedding, y: scratch.embedBuf, M: 1)
            k.encodeQuantizedLinear(encoder: enc, x: scratchHidNorm, weight: q.fcHidden, y: scratchHidProj, M: HC)
            enc.memoryBarrier(scope: .buffers)

            var addDims = SIMD3<UInt32>(1, UInt32(D), UInt32(HC))
            enc.setComputePipelineState(k.mtpAddEmbedStreams)
            enc.setBuffer(scratchHidProj, offset: 0, index: 0)
            enc.setBuffer(scratch.embedBuf, offset: 0, index: 1)
            enc.setBuffer(scratch.resStreams, offset: 0, index: 2)
            enc.setBytes(&addDims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (HCD + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            encodeQ8HC(q.attnHC)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.qProj, y: scratch.attnQGate, M: 1)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.kProj, y: scratch.attnK, M: 1)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.vProj, y: scratch.attnV, M: 1)
            enc.memoryBarrier(scope: .buffers)

            var prep = AttnPrepParams(
                M: 1, startPos: UInt32(mtpPos),
                numQHeads: UInt32(cfg.numAttentionHeads), numKVHeads: UInt32(cfg.numKeyValueHeads),
                headDim: UInt32(cfg.headDim), rotaryDim: UInt32(cfg.rotaryDim),
                ropeTheta: cfg.mtpRopeTheta, eps: cfg.rmsNormEps
            )
            enc.setComputePipelineState(k.qsaPrepQKV)
            enc.setBuffer(scratch.attnQGate, offset: 0, index: 0)
            enc.setBuffer(scratch.attnK, offset: 0, index: 1)
            enc.setBuffer(scratch.attnV, offset: 0, index: 2)
            enc.setBuffer(q.qNorm.buffer, offset: q.qNorm.offset, index: 3)
            enc.setBuffer(q.kNorm.buffer, offset: q.kNorm.offset, index: 4)
            enc.setBuffer(scratch.attnQ, offset: 0, index: 5)
            enc.setBuffer(scratch.attnGate, offset: 0, index: 6)
            enc.setBuffer(kCache, offset: 0, index: 7)
            enc.setBuffer(vCache, offset: 0, index: 8)
            enc.setBytes(&prep, length: MemoryLayout<AttnPrepParams>.size, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads + cfg.numKeyValueHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            let kvLen = mtpPos + 1
            if cfg.headDim == 256 && kvLen >= 128 {
                let numSplits = min(16, max(4, kvLen / 64))
                var fParams = FlashAttnParams(
                    M: 1, startPos: UInt32(mtpPos),
                    numQHeads: UInt32(cfg.numAttentionHeads), numKVHeads: UInt32(cfg.numKeyValueHeads),
                    headDim: UInt32(cfg.headDim), useTopK: 0, topkCount: 0, numSplits: UInt32(numSplits),
                    scale: 1.0 / sqrt(Float(cfg.headDim))
                )
                enc.setComputePipelineState(k.qsaFlashDecodeSplit)
                enc.setBuffer(scratch.attnQ, offset: 0, index: 0)
                enc.setBuffer(kCache, offset: 0, index: 1)
                enc.setBuffer(vCache, offset: 0, index: 2)
                enc.setBuffer(scratch.attnPartialOut, offset: 0, index: 3)
                enc.setBuffer(scratch.attnPartialML, offset: 0, index: 4)
                enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads, height: numSplits, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                enc.setComputePipelineState(k.qsaFlashDecodeReduce)
                enc.setBuffer(scratch.attnPartialOut, offset: 0, index: 0)
                enc.setBuffer(scratch.attnPartialML, offset: 0, index: 1)
                enc.setBuffer(scratch.attnGate, offset: 0, index: 2)
                enc.setBuffer(scratch.attnOut, offset: 0, index: 3)
                enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                var fParams = FlashAttnParams(
                    M: 1, startPos: UInt32(mtpPos),
                    numQHeads: UInt32(cfg.numAttentionHeads), numKVHeads: UInt32(cfg.numKeyValueHeads),
                    headDim: UInt32(cfg.headDim), useTopK: 0, topkCount: 0, numSplits: 1,
                    scale: 1.0 / sqrt(Float(cfg.headDim))
                )
                enc.setComputePipelineState(k.qsaFlashAttnGated)
                enc.setBuffer(scratch.attnQ, offset: 0, index: 0)
                enc.setBuffer(scratch.attnGate, offset: 0, index: 1)
                enc.setBuffer(kCache, offset: 0, index: 2)
                enc.setBuffer(vCache, offset: 0, index: 3)
                enc.setBuffer(scratch.attnTopKDummy, offset: 0, index: 4)
                enc.setBuffer(scratch.attnOut, offset: 0, index: 5)
                enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: cfg.numAttentionHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            enc.memoryBarrier(scope: .buffers)

            k.encodeQuantizedLinear(encoder: enc, x: scratch.attnOut, weight: q.oProj, y: scratch.subOutput, M: 1)
            enc.memoryBarrier(scope: .buffers)
            k.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: 1, hiddenSize: D, hcCount: HC)
            enc.memoryBarrier(scope: .buffers)

            encodeQ8HC(q.mlpHC)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.sharedGateProj, y: scratch.sharedGateBuf, M: 1)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.sharedUpProj, y: scratch.sharedUpBuf, M: 1)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.sharedExpertGate, y: scratch.sharedScalarGate, M: 1)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: q.moe.routerGate, y: scratch.routerLogits, M: 1)
            enc.memoryBarrier(scope: .buffers)

            k.encodeSwiGLUMul(encoder: enc, gate: scratch.sharedGateBuf, up: scratch.sharedUpBuf, out: scratch.sharedGateBuf, count: cfg.sharedExpertIntermediateSize)
            k.encodeMoERouterTopK(encoder: enc, logits: scratch.routerLogits, topKIdx: scratch.routerTopKIdx, topKWeights: scratch.routerTopKW, M: 1, config: cfg)
            enc.memoryBarrier(scope: .buffers)

            k.encodeQuantizedLinear(encoder: enc, x: scratch.sharedGateBuf, weight: q.moe.sharedDownProj, y: scratch.sharedOutBuf, M: 1)
            k.encodeMoESwitchGateUp(encoder: enc, x: scratch.subInput, topKIdx: scratch.routerTopKIdx, gateW: q.moe.switchGateProj, upW: q.moe.switchUpProj, mid: scratch.moeMid, M: 1, config: cfg)
            enc.memoryBarrier(scope: .buffers)

            k.encodeMoESwitchDownCombine(
                encoder: enc, mid: scratch.moeMid, topKIdx: scratch.routerTopKIdx, topKWeights: scratch.routerTopKW,
                downW: q.moe.switchDownProj, sharedOut: scratch.sharedOutBuf, sharedGate: scratch.sharedScalarGate,
                out: scratch.subOutput, M: 1, config: cfg
            )
            enc.memoryBarrier(scope: .buffers)

            k.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: 1, hiddenSize: D, hcCount: HC)
            enc.memoryBarrier(scope: .buffers)

            // Relay R_out -> hiddenBuf on GPU concurrently with finalHC!
            var hcdCount = UInt32(HCD)
            enc.setComputePipelineState(k.copyHalfBuf)
            enc.setBuffer(scratch.resStreams, offset: 0, index: 0)
            enc.setBuffer(hiddenBuf, offset: 0, index: 1)
            enc.setBytes(&hcdCount, length: 4, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (HCD + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // Final HC mixer -> fast 4-bit draft lm_head -> GPU argmax straight into draftChainToks[stepIdx + 1]!
            encodeQ8HC(q.finalHC)
            k.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: draftLMHead, y: scratch.logits, M: 1)
            enc.memoryBarrier(scope: .buffers)
            k.encodeGPUArgmax(
                encoder: enc, logits: scratch.logits,
                blockVals: argmaxVals, blockIds: argmaxIds,
                outIds: draftChainToks, outOffset: (stepIdx + 1) * 4,
                M: 1, vocabSize: cfg.vocabSize
            )
            enc.memoryBarrier(scope: .buffers)
        }

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            fputs("[MTL draftChainGreedy error] \(err)\n", stderr)
        }

        let ptr = draftChainToks.contents().bindMemory(to: Int32.self, capacity: kDraft + 1)
        return (1...kDraft).map { ptr[$0] }
    }

    public func gpuArgmaxBatch(logits: MTLBuffer, M: Int, vocabSize: Int) throws -> [Int32] {
        guard M >= 1 && M <= 8 && vocabSize > 0 else {
            throw Q4MetalError.invalidModel("Invalid gpuArgmaxBatch dimensions (M=\(M), V=\(vocabSize))")
        }
        guard let cb = model.ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }
        model.kernels.encodeGPUArgmax(encoder: enc, logits: logits, blockVals: argmaxVals, blockIds: argmaxIds, outIds: argmaxOut, M: M, vocabSize: vocabSize)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let ptr = argmaxOut.contents().bindMemory(to: Int32.self, capacity: M)
        return (0..<M).map { ptr[$0] }
    }
}

// MARK: - High-Level Streaming Generator (Batched MTP Prefill + Adaptive Zero-Replay Q8 MTP!)

public final class Qwen4Generator: @unchecked Sendable {
    public let model: Qwen4Model
    public let tokenizer: Qwen4Tokenizer
    public let cache: Qwen4Cache
    public let scratch: Qwen4Scratchpad
    private let drafter: MTPDrafter
    private var verifyCapture: Qwen4VerifyStateCapture?
    private let promptPrefixCache: Qwen4PrefixEntry
    private let convPrefixCache: Qwen4PrefixEntry

    public init(model: Qwen4Model, tokenizer: Qwen4Tokenizer, maxSeqLen: Int = 8192, maxBatch: Int = 512) throws {
        self.model = model
        self.tokenizer = tokenizer
        self.cache = try Qwen4Cache(ctx: model.ctx, config: model.config, maxSeqLen: maxSeqLen)
        self.scratch = try Qwen4Scratchpad(ctx: model.ctx, config: model.config, maxBatch: maxBatch, maxSeqLen: maxSeqLen)
        self.drafter = try MTPDrafter(model: model, maxPrefillBatch: maxBatch)
        self.promptPrefixCache = try Qwen4PrefixEntry(ctx: model.ctx, config: model.config)
        self.convPrefixCache = try Qwen4PrefixEntry(ctx: model.ctx, config: model.config)
        if model.mtpWeights != nil {
            self.verifyCapture = try Qwen4VerifyStateCapture(ctx: model.ctx, config: model.config, maxSteps: 5)
        }
    }

    public func clearPrefixCache() {
        promptPrefixCache.tokens = []
        convPrefixCache.tokens = []
    }

    @discardableResult
    public func generate(
        promptTokens: [Int32],
        maxTokens: Int = 32_768,
        sampling: SamplingParams = .qwen4Default,
        useMTP: Bool = true,
        mtpDraftCount: Int = 4,
        onToken: (Int32, String) -> Void
    ) throws -> GenerationStats {
        guard !promptTokens.isEmpty else {
            throw Q4MetalError.invalidModel("Prompt cannot be empty")
        }
        guard promptTokens.count < cache.maxSeqLen else {
            throw Q4MetalError.invalidModel("Prompt length \(promptTokens.count) exceeds maxSeqLen \(cache.maxSeqLen)")
        }
        tokenizer.resetStreamState()
        let sampler = Sampler(seed: sampling.seed)
        let V = model.config.vocabSize
        let HCD = model.config.hcHiddenSize
        let isGreedy = (sampling.temperature <= 1e-5 || sampling.topK == 1)

        // 0. Automatic Prefix Prompt Caching (reuses intact KV + restores GDN/conv/PLE snapshot in <0.1 ms!)
        let canMTP = useMTP && drafter.qMTP != nil && verifyCapture != nil && mtpDraftCount >= 1
        let maxK = min(4, mtpDraftCount)
        let tPrefill0 = DispatchTime.now().uptimeNanoseconds

        var offset = 0
        var reusedPrefixLen = 0
        if convPrefixCache.matchesPrefix(of: promptTokens) {
            convPrefixCache.restore(into: cache, dstResPtr: drafter.hiddenBuf.contents(), commandQueue: model.ctx.commandQueue)
            offset = convPrefixCache.tokens.count
            reusedPrefixLen = offset
        } else if promptPrefixCache.matchesPrefix(of: promptTokens) {
            promptPrefixCache.restore(into: cache, dstResPtr: drafter.hiddenBuf.contents(), commandQueue: model.ctx.commandQueue)
            offset = promptPrefixCache.tokens.count
            reusedPrefixLen = offset
        } else {
            cache.reset()
        }

        // 1. Chunked prefill of ONLY the uncached suffix + batched MTP KV prefill!
        let mtpResCopy: MTLBuffer? = canMTP ? try model.ctx.makeBuffer(length: scratch.maxBatch * HCD * 2) : nil
        // If we resumed from a cached prefix, populate MTP KV for the boundary position (reusedPrefixLen - 1) using promptTokens[reusedPrefixLen]
        if canMTP && reusedPrefixLen > 0 {
            try drafter.prefillKV(nextTokens: [promptTokens[reusedPrefixLen]], resStreamsIn: drafter.hiddenBuf, startPos: reusedPrefixLen - 1, cache: cache, scratch: scratch)
        }
        while offset < promptTokens.count {
            let chunkEnd = min(offset + scratch.maxBatch, promptTokens.count)
            let chunk = Array(promptTokens[offset..<chunkEnd])
            try model.forward(tokens: chunk, cache: cache, scratch: scratch, allLogits: false)

            if canMTP, let resCopy = mtpResCopy {
                memcpy(resCopy.contents(), scratch.resStreams.contents(), chunk.count * HCD * 2)
                if chunkEnd == promptTokens.count {
                    memcpy(drafter.hiddenBuf.contents(), resCopy.contents().advanced(by: (chunk.count - 1) * HCD * 2), HCD * 2)
                }
                let mtpCount = min(chunkEnd, promptTokens.count - 1) - offset
                if mtpCount > 0 {
                    let shiftedTokens = Array(promptTokens[(offset + 1)..<(offset + 1 + mtpCount)])
                    try drafter.prefillKV(nextTokens: shiftedTokens, resStreamsIn: resCopy, startPos: offset, cache: cache, scratch: scratch)
                }
            }
            offset = chunkEnd
        }
        let prefillSec = Double(DispatchTime.now().uptimeNanoseconds - tPrefill0) / 1e9

        // Save prompt prefix snapshot for future turns sharing this prompt/system prefix
        let lastChunkCount = ((promptTokens.count - reusedPrefixLen - 1) % scratch.maxBatch) + 1
        let lastResPtr = canMTP ? UnsafeRawPointer(drafter.hiddenBuf.contents()) : UnsafeRawPointer(scratch.resStreams.contents().advanced(by: max(0, lastChunkCount - 1) * HCD * 2))
        if promptTokens.count >= 8 {
            promptPrefixCache.save(tokens: promptTokens, from: cache, lastResPtr: lastResPtr, commandQueue: model.ctx.commandQueue)
        }

        var generated: [Int32] = []
        generated.reserveCapacity(min(maxTokens, 4096))
        var mtpDrafted = 0
        var mtpAccepted = 0
        var adaptive = AdaptiveMTPController()

        let tDecode0 = DispatchTime.now().uptimeNanoseconds

        var nextTok: Int32
        if isGreedy {
            nextTok = try drafter.gpuArgmaxBatch(logits: scratch.logits, M: 1, vocabSize: V)[0]
        } else {
            let logitsPtr = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
            nextTok = sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: sampling, recentTokens: generated)
        }

        func emit(_ tok: Int32) -> Bool {
            if tokenizer.eosTokenIds.contains(tok) { return false }
            generated.append(tok)
            let piece = tokenizer.decodeStreaming(tok, skipSpecial: false)
            if !piece.isEmpty { onToken(tok, piece) }
            return generated.count < maxTokens
        }

        guard emit(nextTok) else {
            let tail = tokenizer.flushPendingUTF8()
            if !tail.isEmpty { onToken(-1, tail) }
            return GenerationStats(promptTokens: promptTokens.count, generatedTokens: generated.count, prefillSeconds: prefillSec, decodeSeconds: 0, mtpDrafted: 0, mtpAccepted: 0)
        }

        // 2. Adaptive Zero-Replay Q8-MTP Decode Loop
        if canMTP, let capture = verifyCapture {
            while generated.count < maxTokens && cache.position + maxK + 2 < cache.maxSeqLen {
                let kDraft = adaptive.nextDraftCount(maxK: maxK)

                if kDraft == 0 {
                    // Low-acceptance regime: pure M=1 step (still keeps MTP KV & hiddenBuf synced!)
                    try model.forward(tokens: [nextTok], cache: cache, scratch: scratch, allLogits: false)
                    memcpy(drafter.hiddenBuf.contents(), scratch.resStreams.contents(), HCD * 2)
                    if isGreedy {
                        nextTok = try drafter.gpuArgmaxBatch(logits: scratch.logits, M: 1, vocabSize: V)[0]
                    } else {
                        let lp = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                        nextTok = sampler.sample(logitsPtr: lp, vocabSize: V, params: sampling, recentTokens: generated)
                    }
                    if !emit(nextTok) { break }
                    continue
                }

                // Draft kDraft tokens: All-GPU single-CB chain for greedy (zero CPU sync!), or Q8+4bit-lmhead step for stochastic
                var drafts: [Int32] = []
                var draftProbs: [Float] = []
                if isGreedy {
                    drafts = try drafter.draftChainGreedy(
                        firstToken: nextTok,
                        kDraft: kDraft,
                        startMtpPos: max(0, cache.position - 1),
                        cache: cache,
                        scratch: scratch
                    )
                    draftProbs = Array(repeating: 1.0, count: drafts.count)
                } else {
                    drafts.reserveCapacity(kDraft)
                    var curTok = nextTok
                    var curMtpPos = cache.position - 1
                    for _ in 0..<kDraft {
                        _ = try drafter.step(
                            tokenId: curTok,
                            hiddenIn: drafter.hiddenBuf,
                            mtpPos: max(0, curMtpPos),
                            cache: cache,
                            scratch: scratch,
                            runGPUArgmax: false
                        )
                        let dLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                        let dTok = sampler.sample(logitsPtr: dLogits, vocabSize: V, params: sampling, recentTokens: generated + drafts)
                        let qProb = sampler.tokenProbability(logitsPtr: dLogits, vocabSize: V, tokenId: dTok, temperature: sampling.temperature)
                        drafts.append(dTok)
                        draftProbs.append(qProb)
                        curTok = dTok
                        curMtpPos += 1
                    }
                }
                mtpDrafted += drafts.count

                // Single batched verify pass with per-step GDN/conv state capture -> ZERO REPLAY!
                let startPos = cache.position
                let prePLEHist = cache.pleTokenHistory
                let verifyBatch = [nextTok] + drafts
                try model.forward(tokens: verifyBatch, cache: cache, scratch: scratch, allLogits: true, verifyCapture: capture)

                var accepted = 0
                var correctionTok: Int32 = -1
                var stopped = false

                if isGreedy {
                    let verifyArgmax = try drafter.gpuArgmaxBatch(logits: scratch.logits, M: verifyBatch.count, vocabSize: V)
                    for j in 0..<drafts.count {
                        if verifyArgmax[j] == drafts[j] {
                            accepted += 1
                            mtpAccepted += 1
                            if !emit(drafts[j]) { stopped = true; break }
                        } else {
                            correctionTok = verifyArgmax[j]
                            break
                        }
                    }
                    if !stopped && accepted == drafts.count {
                        correctionTok = verifyArgmax[drafts.count]
                    }
                } else {
                    let allLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: verifyBatch.count * V)
                    for j in 0..<drafts.count {
                        let rowPtr = allLogits.advanced(by: j * V)
                        let dTok = drafts[j]
                        let pProb = sampler.tokenProbability(logitsPtr: rowPtr, vocabSize: V, tokenId: dTok, temperature: sampling.temperature)
                        let qProb = max(draftProbs[j], 1e-9)
                        if sampler.nextUniform() <= min(1.0, pProb / qProb) {
                            accepted += 1
                            mtpAccepted += 1
                            if !emit(dTok) { stopped = true; break }
                        } else {
                            correctionTok = sampler.sample(logitsPtr: rowPtr, vocabSize: V, params: sampling, recentTokens: generated)
                            break
                        }
                    }
                    if !stopped && accepted == drafts.count {
                        let bonusPtr = allLogits.advanced(by: drafts.count * V)
                        correctionTok = sampler.sample(logitsPtr: bonusPtr, vocabSize: V, params: sampling, recentTokens: generated)
                    }
                }

                adaptive.record(accepted: accepted, drafted: drafts.count)

                capture.commitAcceptedStep(
                    stepIdx: accepted,
                    startPos: startPos,
                    initialPLEHistory: prePLEHist,
                    verifyBatch: verifyBatch,
                    into: cache,
                    commandQueue: model.ctx.commandQueue
                )
                if stopped { break }

                memcpy(drafter.hiddenBuf.contents(), scratch.resStreams.contents().advanced(by: accepted * HCD * 2), HCD * 2)
                nextTok = correctionTok
                if !emit(nextTok) { break }
            }
        } else {
            while generated.count < maxTokens && cache.position + 1 < cache.maxSeqLen {
                try model.forward(tokens: [nextTok], cache: cache, scratch: scratch, allLogits: false)
                if isGreedy {
                    nextTok = try drafter.gpuArgmaxBatch(logits: scratch.logits, M: 1, vocabSize: V)[0]
                } else {
                    let lp = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                    nextTok = sampler.sample(logitsPtr: lp, vocabSize: V, params: sampling, recentTokens: generated)
                }
                if !emit(nextTok) { break }
            }
        }

        // Save conversation prefix snapshot covering tokens actually processed into `cache` (prompt + generated prefix)
        let processedCount = cache.position
        let allToks = promptTokens + generated
        if processedCount >= promptTokens.count && processedCount <= allToks.count {
            let savedToks = Array(allToks.prefix(processedCount))
            let endResPtr = canMTP ? UnsafeRawPointer(drafter.hiddenBuf.contents()) : UnsafeRawPointer(scratch.resStreams.contents())
            convPrefixCache.save(tokens: savedToks, from: cache, lastResPtr: endResPtr, commandQueue: model.ctx.commandQueue)
        }

        let tail = tokenizer.flushPendingUTF8()
        if !tail.isEmpty { onToken(-1, tail) }
        let decodeSec = Double(DispatchTime.now().uptimeNanoseconds - tDecode0) / 1e9

        return GenerationStats(
            promptTokens: promptTokens.count - reusedPrefixLen,
            generatedTokens: generated.count,
            prefillSeconds: prefillSec,
            decodeSeconds: decodeSec,
            mtpDrafted: mtpDrafted,
            mtpAccepted: mtpAccepted
        )
    }
}
