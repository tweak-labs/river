import Foundation
import Metal

// MARK: - Weight Structures

public struct GatedResidualWeights: @unchecked Sendable {
    public let hcNorm: TensorView            // [hc_count * hidden_size] bf16
    public let down: QuantizedTensor         // [hc_lowrank, hc_count * hidden_size]
    public let up: QuantizedTensor           // [hc_count * hidden_size, hc_lowrank]
    public let blockInject: QuantizedTensor? // [hc_count, hc_count * hidden_size] (nil for final mixer)
}

public struct GatedDeltaNetWeights: @unchecked Sendable {
    public let inProjQKV: QuantizedTensor
    public let inProjZ: QuantizedTensor
    public let inProjA: QuantizedTensor
    public let inProjB: QuantizedTensor
    public let conv1dWeight: TensorView      // [conv_dim, kernel_size] bf16
    public let aLog: TensorView              // [num_v_heads] f32
    public let dtBias: TensorView            // [num_v_heads] bf16
    public let normWeight: TensorView        // [head_v_dim] bf16
    public let outProj: QuantizedTensor
}

public struct FullAttentionWeights: @unchecked Sendable {
    public let qProj: QuantizedTensor        // [num_q_heads * 2 * head_dim, hidden]
    public let kProj: QuantizedTensor        // [num_kv_heads * head_dim, hidden]
    public let vProj: QuantizedTensor        // [num_kv_heads * head_dim, hidden]
    public let oProj: QuantizedTensor        // [hidden, num_q_heads * head_dim]
    public let qNorm: TensorView             // [head_dim] bf16
    public let kNorm: TensorView             // [head_dim] bf16
    public let indexerQKProj: QuantizedTensor?
    public let indexerQNorm: TensorView?
    public let indexerKNorm: TensorView?
}

public struct SparseMoEWeights: @unchecked Sendable {
    public let routerGate: QuantizedTensor         // [num_experts, hidden]
    public let switchGateProj: QuantizedTensor     // [num_experts, moe_inter, hidden]
    public let switchUpProj: QuantizedTensor       // [num_experts, moe_inter, hidden]
    public let switchDownProj: QuantizedTensor     // [num_experts, hidden, moe_inter]
    public let sharedGateProj: QuantizedTensor     // [shared_inter, hidden]
    public let sharedUpProj: QuantizedTensor       // [shared_inter, hidden]
    public let sharedDownProj: QuantizedTensor     // [hidden, shared_inter]
    public let sharedExpertGate: QuantizedTensor   // [1, hidden]
}

public struct PLEWeights: @unchecked Sendable {
    public let ngramShards: [QuantizedTensor]      // split_ngram_parts shards covering total vocab
    public let rowsPerShard: Int
    public let keyProj: QuantizedTensor            // [hc_hidden, ple_embed_dim]
    public let valueProj: QuantizedTensor          // [hidden, ple_embed_dim]
    public let normKey: TensorView                 // [hc_hidden] bf16
    public let normQuery: TensorView               // [hc_hidden] bf16
    public let normConv: TensorView                // [hc_hidden] bf16
    public let conv1dWeight: TensorView            // [hc_hidden, ple_conv_kernel_size] bf16
    public let hasher: PLENGramHasher
}

public struct DecoderLayerWeights: @unchecked Sendable {
    public let layerIdx: Int
    public let type: Qwen4LayerType
    public let ple: PLEWeights?
    public let attnHC: GatedResidualWeights
    public let linearAttn: GatedDeltaNetWeights?
    public let fullAttn: FullAttentionWeights?
    public let mlpHC: GatedResidualWeights
    public let moe: SparseMoEWeights
}

// MARK: - Exact Qwen4 PLE SplitMix64 N-Gram Hasher

public struct PLENGramHasher: Sendable {
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let ngramHeads: Int
    public let headVocabSizes: [UInt64]
    public let headOffsets: [UInt64]
    public let multipliers: [UInt64]
    public let eosTokenId: Int32
    public let totalVocabSize: UInt64

    public init(config: Qwen4Config, pleLayerIndex: Int) {
        self.ngramSize = config.ngramSize
        self.headsPerNgram = config.headsPerNgram
        self.ngramHeads = (config.ngramSize - 1) * config.headsPerNgram
        self.eosTokenId = Int32(config.eosTokenIds.first ?? 248_044)

        var sizes: [UInt64] = []
        var offsets: [UInt64] = []
        var offset: UInt64 = 0
        for h in 0..<self.ngramHeads {
            let globalHead = pleLayerIndex * self.ngramHeads + h
            let p = Self.findNthPrime(after: UInt64(config.ngramVocabSizeBase - 1), count: globalHead + 1)
            sizes.append(p)
            offsets.append(offset)
            offset += p
        }
        self.headVocabSizes = sizes
        self.headOffsets = offsets
        self.totalVocabSize = offset
        self.multipliers = Self.buildLayerMultipliers(
            unigramVocabSize: UInt64(config.vocabSize),
            ngramSize: config.ngramSize,
            pleLayerIndex: pleLayerIndex,
            seed: UInt64(config.pleSeed)
        )
    }

    private static func splitmix64(_ input: UInt64) -> UInt64 {
        var x = input &+ 0x9E3779B97F4A7C15
        x = (x ^ (x >> 30)) &* 0xBF58476D1CE4E5B9
        x = (x ^ (x >> 27)) &* 0x94D049BB133111EB
        return x ^ (x >> 31)
    }

    private static func buildLayerMultipliers(unigramVocabSize: UInt64, ngramSize: Int, pleLayerIndex: Int, seed: UInt64) -> [UInt64] {
        let maxLong: UInt64 = (1 << 63) - 1
        let multMax = maxLong / max(unigramVocabSize, 1)
        let halfBound = max(1, multMax / 2)
        let baseSeed = seed &+ 10007 &* UInt64(pleLayerIndex)
        var out: [UInt64] = []
        for idx in 0..<ngramSize {
            let v = baseSeed &+ 0x9E3779B97F4A7C15 &* UInt64(idx + 1)
            out.append(2 &* (splitmix64(v) % halfBound) &+ 1)
        }
        return out
    }

    private static func isPrime(_ n: UInt64) -> Bool {
        if n < 2 { return false }
        if n % 2 == 0 { return n == 2 }
        var d: UInt64 = 3
        while d * d <= n {
            if n % d == 0 { return false }
            d += 2
        }
        return true
    }

    private static func findNthPrime(after start: UInt64, count: Int) -> UInt64 {
        var p = start
        for _ in 0..<count {
            p += 1
            while !isPrime(p) { p += 1 }
        }
        return p
    }

    /// Computes `[tokens.count, ngramHeads]` global row indices and updates `history` in-place.
    public func hashRows(tokens: [Int32], history: inout [Int32]) -> [UInt64] {
        let ctxLen = ngramSize - 1
        let full = history + tokens
        let fullLen = full.count

        // Update history with last ctxLen tokens
        if fullLen >= ctxLen {
            history = Array(full[(fullLen - ctxLen)..<fullLen])
        }

        // Compute segment starts (reset after each EOS)
        var segStart = Array(repeating: 0, count: fullLen)
        var lastEos = -1
        for i in 0..<fullLen {
            segStart[i] = lastEos + 1
            if full[i] == eosTokenId {
                lastEos = i
            }
        }

        var result = Array(repeating: UInt64(0), count: tokens.count * ngramHeads)
        for ti in 0..<tokens.count {
            let pos = ctxLen + ti
            let posInSeg = pos - segStart[pos]
            var shifted = Array(repeating: UInt64(eosTokenId), count: ngramSize)
            for s in 0..<ngramSize {
                if s == 0 || (posInSeg >= s && pos >= s) {
                    shifted[s] = UInt64(bitPattern: Int64(full[pos - s]))
                }
            }
            for ng in 2...ngramSize {
                var mixed = shifted[0] &* multipliers[0]
                for p in 1..<ng {
                    mixed ^= (shifted[p] &* multipliers[p])
                }
                let startH = (ng - 2) * headsPerNgram
                for h in 0..<headsPerNgram {
                    let headIdx = startH + h
                    let rem = mixed % headVocabSizes[headIdx]
                    result[ti * ngramHeads + headIdx] = rem + headOffsets[headIdx]
                }
            }
        }
        return result
    }
}

// MARK: - Scratchpad Buffers (Preallocated Once — Zero Per-Token Allocation!)

public final class Qwen4Scratchpad: @unchecked Sendable {
    public let maxBatch: Int
    public let tokenIds: MTLBuffer
    public let embedBuf: MTLBuffer
    public let resStreams: MTLBuffer       // [maxBatch, hc_hidden]
    public let hcNormed: MTLBuffer         // [maxBatch, hc_hidden]
    public let hcLowRank: MTLBuffer        // [maxBatch, hc_lowrank]
    public let hcGate: MTLBuffer           // [maxBatch, hc_hidden]
    public let hcInjectRaw: MTLBuffer      // [maxBatch, hc_count]
    public let subInput: MTLBuffer         // [maxBatch, hidden]
    public let subOutput: MTLBuffer        // [maxBatch, hidden]

    // GDN scratch
    public let gdnQKV: MTLBuffer           // [maxBatch, conv_dim]
    public let gdnQKVConv: MTLBuffer       // [maxBatch, conv_dim]
    public let gdnZ: MTLBuffer             // [maxBatch, value_dim]
    public let gdnA: MTLBuffer             // [maxBatch, num_v_heads]
    public let gdnB: MTLBuffer             // [maxBatch, num_v_heads]
    public let gdnCoreOut: MTLBuffer       // [maxBatch, value_dim]
    // Chunk-64 NAX GDN Prefill scratch (shared across all 30 GDN layers -> only ~22 MB total @ maxBatch=512!)
    public let gdnChunkU: MTLBuffer
    public let gdnChunkW: MTLBuffer
    public let gdnChunkIA: MTLBuffer
    public let gdnChunkQ: MTLBuffer
    public let gdnChunkK: MTLBuffer
    public let gdnChunkDecay: MTLBuffer

    // Full Attention scratch
    public let attnQGate: MTLBuffer        // [maxBatch, num_q_heads * 2 * head_dim]
    public let attnQ: MTLBuffer            // [maxBatch, num_q_heads * head_dim]
    public let attnGate: MTLBuffer         // [maxBatch, num_q_heads * head_dim]
    public let attnK: MTLBuffer            // [maxBatch, num_kv_heads * head_dim]
    public let attnV: MTLBuffer            // [maxBatch, num_kv_heads * head_dim]
    public let attnOut: MTLBuffer          // [maxBatch, num_q_heads * head_dim]
    public let attnTopKDummy: MTLBuffer    // [maxBatch, budget + compress_ratio]
    public let attnPartialOut: MTLBuffer   // [8, num_q_heads, 16, head_dim] float32 (Split-KV FlashDecoding)
    public let attnPartialML: MTLBuffer    // [8, num_q_heads, 16, 2] float32
    // QSA Sparse Indexer scratch
    public let qsaQKProj: MTLBuffer        // [maxBatch, (indexer_n_heads + 1) * indexer_head_dim]
    public let qsaQIdx: MTLBuffer          // [maxBatch, indexer_n_heads * indexer_head_dim]
    public let qsaBlockScores: MTLBuffer   // [maxBatch, maxBlocks] float32

    // MoE scratch
    public let routerLogits: MTLBuffer     // [maxBatch, num_experts]
    public let routerTopKIdx: MTLBuffer    // [maxBatch, top_k] uint32
    public let routerTopKW: MTLBuffer      // [maxBatch, top_k] float32
    public let moeMid: MTLBuffer           // [maxBatch, top_k * moe_inter]
    public let moeExpertCounts: MTLBuffer  // [num_experts] uint32
    public let moeExpertHits: MTLBuffer    // [num_experts, maxBatch] uint32
    public let moeMidDown: MTLBuffer       // [maxBatch, top_k * hidden]
    public let sharedGateBuf: MTLBuffer    // [maxBatch, shared_inter]
    public let sharedUpBuf: MTLBuffer      // [maxBatch, shared_inter]
    public let sharedOutBuf: MTLBuffer     // [maxBatch, hidden]
    public let sharedScalarGate: MTLBuffer // [maxBatch, 1]

    // PLE scratch
    public let pleEmbed: MTLBuffer         // [maxBatch, ple_embed_dim]
    public let pleKey: MTLBuffer           // [maxBatch, hc_hidden]
    public let pleKeyNorm: MTLBuffer       // [maxBatch, hc_hidden]
    public let pleQueryNorm: MTLBuffer     // [maxBatch, hc_hidden]
    public let pleValue: MTLBuffer         // [maxBatch, hidden]
    public let pleGated: MTLBuffer         // [maxBatch, hc_hidden]
    public let pleGatedNorm: MTLBuffer     // [maxBatch, hc_hidden]
    public let pleConvOut: MTLBuffer       // [maxBatch, hc_hidden]

    // Final logits
    public let logits: MTLBuffer           // [maxBatch, vocab_size]

    public init(ctx: MetalContext, config: Qwen4Config, maxBatch: Int, maxSeqLen: Int = 32768) throws {
        self.maxBatch = maxBatch
        let B = maxBatch
        let D = config.hiddenSize
        let HCD = config.hcHiddenSize

        tokenIds = try ctx.makeBuffer(length: B * 4)
        embedBuf = try ctx.makeBuffer(length: B * D * 2)
        resStreams = try ctx.makeBuffer(length: B * HCD * 2)
        hcNormed = try ctx.makeBuffer(length: B * HCD * 2)
        hcLowRank = try ctx.makeBuffer(length: B * config.hcLowrank * 2)
        hcGate = try ctx.makeBuffer(length: B * HCD * 2)
        hcInjectRaw = try ctx.makeBuffer(length: B * config.hcCount * 2)
        subInput = try ctx.makeBuffer(length: B * D * 2)
        subOutput = try ctx.makeBuffer(length: B * D * 2)

        gdnQKV = try ctx.makeBuffer(length: B * config.linearConvDim * 2)
        gdnQKVConv = try ctx.makeBuffer(length: B * config.linearConvDim * 2)
        gdnZ = try ctx.makeBuffer(length: B * config.linearValueDim * 2)
        gdnA = try ctx.makeBuffer(length: B * config.linearNumValueHeads * 2)
        gdnB = try ctx.makeBuffer(length: B * config.linearNumValueHeads * 2)
        gdnCoreOut = try ctx.makeBuffer(length: B * config.linearValueDim * 2)
        let maxChunks = max(1, B / 64)
        let chunkElemBytes = maxChunks * config.linearNumValueHeads * 64 * 128 * 2
        gdnChunkU = try ctx.makeBuffer(length: chunkElemBytes)
        gdnChunkW = try ctx.makeBuffer(length: chunkElemBytes)
        gdnChunkIA = try ctx.makeBuffer(length: maxChunks * config.linearNumValueHeads * 64 * 64 * 2)
        gdnChunkQ = try ctx.makeBuffer(length: chunkElemBytes)
        gdnChunkK = try ctx.makeBuffer(length: chunkElemBytes)
        gdnChunkDecay = try ctx.makeBuffer(length: maxChunks * config.linearNumValueHeads * 4)

        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        attnQGate = try ctx.makeBuffer(length: B * qDim * 2 * 2)
        attnQ = try ctx.makeBuffer(length: B * qDim * 2)
        attnGate = try ctx.makeBuffer(length: B * qDim * 2)
        attnK = try ctx.makeBuffer(length: B * kvDim * 2)
        attnV = try ctx.makeBuffer(length: B * kvDim * 2)
        attnOut = try ctx.makeBuffer(length: B * qDim * 2)
        let topKStride = config.indexerBudget + config.indexerCompressRatio
        attnTopKDummy = try ctx.makeBuffer(length: B * topKStride * 4)
        attnPartialOut = try ctx.makeBuffer(length: 8 * config.numAttentionHeads * 16 * config.headDim * 4)
        attnPartialML = try ctx.makeBuffer(length: 8 * config.numAttentionHeads * 16 * 2 * 4)
        qsaQKProj = try ctx.makeBuffer(length: B * (config.indexerNHeads + config.indexerKVHeads) * config.indexerHeadDim * 2)
        qsaQIdx = try ctx.makeBuffer(length: B * config.indexerNHeads * config.indexerHeadDim * 2)
        let maxBlocks = max(64, (maxSeqLen + config.indexerCompressRatio - 1) / config.indexerCompressRatio)
        qsaBlockScores = try ctx.makeBuffer(length: B * maxBlocks * 4)

        routerLogits = try ctx.makeBuffer(length: B * config.numExperts * 2)
        routerTopKIdx = try ctx.makeBuffer(length: B * config.numExpertsPerTok * 4)
        routerTopKW = try ctx.makeBuffer(length: B * config.numExpertsPerTok * 4)
        moeMid = try ctx.makeBuffer(length: B * config.numExpertsPerTok * config.moeIntermediateSize * 2)
        moeExpertCounts = try ctx.makeBuffer(length: config.numExperts * 4)
        moeExpertHits = try ctx.makeBuffer(length: config.numExperts * B * 4)
        moeMidDown = try ctx.makeBuffer(length: B * config.numExpertsPerTok * D * 2)
        sharedGateBuf = try ctx.makeBuffer(length: B * config.sharedExpertIntermediateSize * 2)
        sharedUpBuf = try ctx.makeBuffer(length: B * config.sharedExpertIntermediateSize * 2)
        sharedOutBuf = try ctx.makeBuffer(length: B * D * 2)
        sharedScalarGate = try ctx.makeBuffer(length: B * 4)

        pleEmbed = try ctx.makeBuffer(length: B * config.pleEmbedDim * 2)
        pleKey = try ctx.makeBuffer(length: B * HCD * 2)
        pleKeyNorm = try ctx.makeBuffer(length: B * HCD * 2)
        pleQueryNorm = try ctx.makeBuffer(length: B * HCD * 2)
        pleValue = try ctx.makeBuffer(length: B * D * 2)
        pleGated = try ctx.makeBuffer(length: B * HCD * 2)
        pleGatedNorm = try ctx.makeBuffer(length: B * HCD * 2)
        pleConvOut = try ctx.makeBuffer(length: B * HCD * 2)

        logits = try ctx.makeBuffer(length: B * config.vocabSize * 2)
    }
}

// MARK: - Full Qwen4-35B-A3B Model Engine

public final class Qwen4Model: @unchecked Sendable {
    public let ctx: MetalContext
    public let kernels: Q4Kernels
    public let config: Qwen4Config
    public let embedTokens: QuantizedTensor
    public let layers: [DecoderLayerWeights]
    public let finalHCMixer: GatedResidualWeights
    public let lmHead: QuantizedTensor
    public let mtpWeights: MTPWeights?
    private let shardStore: ShardedSafetensors?

    public init(
        ctx: MetalContext,
        kernels: Q4Kernels,
        config: Qwen4Config,
        embedTokens: QuantizedTensor,
        layers: [DecoderLayerWeights],
        finalHCMixer: GatedResidualWeights,
        lmHead: QuantizedTensor,
        mtpWeights: MTPWeights? = nil,
        shardStore: ShardedSafetensors? = nil
    ) {
        self.ctx = ctx
        self.kernels = kernels
        self.config = config
        self.embedTokens = embedTokens
        self.layers = layers
        self.finalHCMixer = finalHCMixer
        self.lmHead = lmHead
        self.mtpWeights = mtpWeights
        self.shardStore = shardStore
    }

    /// Loads a Hugging Face MLX checkpoint directory (e.g. `ukisai/Swift-Qwen4-35B-A3B-MLX-8bit`) via zero-copy mmap.
    public static func load(directory: URL, ctx: MetalContext, kernels: Q4Kernels) throws -> Qwen4Model {
        let config = try Qwen4Config.load(from: directory.appendingPathComponent("config.json"))
        let store = try ShardedSafetensors(directory: directory, device: ctx.device)

        let D = config.hiddenSize
        let HCD = config.hcHiddenSize
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim

        func requireBF16(_ name: String, elements expected: Int) throws -> TensorView {
            let t = try store.requireTensor(name)
            guard t.dtype == .bf16 && t.elementCount == expected else {
                throw Q4MetalError.invalidModel("Tensor \(name) mismatch: got \(t.dtype.rawValue)[\(t.elementCount)], expected BF16[\(expected)]")
            }
            return t
        }

        func requireQuant(_ prefix: String, out: Int, in inF: Int, experts: Int = 1, requireGPUAlignment: Bool = true) throws -> QuantizedTensor {
            let q = try store.quantized(prefix, config: config, requireGPUAlignment: requireGPUAlignment)
            guard q.numExperts == experts && q.outFeatures == out && q.inFeatures == inF else {
                throw Q4MetalError.invalidModel("Quantized tensor \(prefix) shape mismatch: got [\(q.numExperts), \(q.outFeatures), \(q.inFeatures)], expected [\(experts), \(out), \(inF)]")
            }
            return q
        }

        func loadHC(_ prefix: String, hasInject: Bool) throws -> GatedResidualWeights {
            GatedResidualWeights(
                hcNorm: try requireBF16("\(prefix).hc_norm.weight", elements: HCD),
                down: try requireQuant("\(prefix).input_mix_weight_down", out: config.hcLowrank, in: HCD),
                up: try requireQuant("\(prefix).input_mix_weight_up", out: HCD, in: config.hcLowrank),
                blockInject: hasInject ? try requireQuant("\(prefix).block_inject_weight", out: config.hcCount, in: HCD) : nil
            )
        }

        // Helper to normalize A_log to FP32 buffer if stored as BF16/F16 (rejects unsupported dtypes & size mismatches)
        func loadFloat32Vector(_ name: String, elements expected: Int) throws -> TensorView {
            let t = try store.requireTensor(name)
            guard t.elementCount == expected else {
                throw Q4MetalError.invalidModel("Tensor \(name) element count mismatch: got \(t.elementCount), expected \(expected)")
            }
            if t.dtype == .f32 { return t }
            guard t.dtype == .bf16 || t.dtype == .f16 else {
                throw Q4MetalError.invalidModel("Unsupported dtype \(t.dtype.rawValue) for float32 vector \(name)")
            }
            let count = t.elementCount
            let buf = try ctx.makeBuffer(length: count * 4)
            let dst = buf.contents().bindMemory(to: Float.self, capacity: count)
            if t.dtype == .bf16 {
                let src = t.buffer.contents().advanced(by: t.offset).bindMemory(to: UInt16.self, capacity: count)
                for i in 0..<count {
                    dst[i] = Float(bitPattern: UInt32(src[i]) << 16)
                }
            } else {
                let src = t.buffer.contents().advanced(by: t.offset).bindMemory(to: Float16.self, capacity: count)
                for i in 0..<count { dst[i] = Float(src[i]) }
            }
            return TensorView(buffer: buf, offset: 0, shape: t.shape, dtype: .f32)
        }

        let embed = try requireQuant("language_model.model.embed_tokens", out: config.vocabSize, in: D)
        let lmHead = try requireQuant("language_model.lm_head", out: config.vocabSize, in: D)
        let finalHC = try loadHC("language_model.model.hyper_connection_mixer", hasInject: false)

        var layers: [DecoderLayerWeights] = []
        layers.reserveCapacity(config.numHiddenLayers)

        for l in 0..<config.numHiddenLayers {
            let p = "language_model.model.layers.\(l)"
            let lType = config.layerTypes[l]

            var pleWeights: PLEWeights? = nil
            if let pleIdx = config.pleLayerIndex(forLayer: l) {
                var shards: [QuantizedTensor] = []
                shards.reserveCapacity(config.splitNgramParts)
                for s in 0..<config.splitNgramParts {
                    // PLE n-gram tables (20 GB) are read on CPU via loadUnaligned -> keep 100% zero-copy lazy mmap!
                    let sh = try store.quantized("\(p).ple.ple_embedding.ngram_embedding.shards.\(s)", config: config, requireGPUAlignment: false)
                    guard sh.numExperts == 1 && sh.outFeatures > 0 && sh.inFeatures == config.ngramHeadDim else {
                        throw Q4MetalError.invalidModel("PLE shard \(s) dimension mismatch: inF=\(sh.inFeatures), expected \(config.ngramHeadDim)")
                    }
                    shards.append(sh)
                }
                let rowsPerShard = shards.first?.outFeatures ?? 1
                pleWeights = PLEWeights(
                    ngramShards: shards,
                    rowsPerShard: rowsPerShard,
                    keyProj: try requireQuant("\(p).ple.key_proj", out: HCD, in: config.pleEmbedDim),
                    valueProj: try requireQuant("\(p).ple.value_proj", out: D, in: config.pleEmbedDim),
                    normKey: try requireBF16("\(p).ple.norm_key.weight", elements: HCD),
                    normQuery: try requireBF16("\(p).ple.norm_query.weight", elements: HCD),
                    normConv: try requireBF16("\(p).ple.norm_conv.weight", elements: HCD),
                    conv1dWeight: try requireBF16("\(p).ple.conv1d.weight", elements: HCD * config.pleConvKernelSize),
                    hasher: PLENGramHasher(config: config, pleLayerIndex: pleIdx)
                )
            }

            let attnHC = try loadHC("\(p).attn_hyper_connection", hasInject: true)
            let mlpHC = try loadHC("\(p).mlp_hyper_connection", hasInject: true)

            var gdn: GatedDeltaNetWeights? = nil
            var full: FullAttentionWeights? = nil
            switch lType {
            case .linearAttention:
                gdn = GatedDeltaNetWeights(
                    inProjQKV: try requireQuant("\(p).linear_attn.in_proj_qkv", out: config.linearConvDim, in: D),
                    inProjZ: try requireQuant("\(p).linear_attn.in_proj_z", out: config.linearValueDim, in: D),
                    inProjA: try requireQuant("\(p).linear_attn.in_proj_a", out: config.linearNumValueHeads, in: D),
                    inProjB: try requireQuant("\(p).linear_attn.in_proj_b", out: config.linearNumValueHeads, in: D),
                    conv1dWeight: try requireBF16("\(p).linear_attn.conv1d.weight", elements: config.linearConvDim * config.linearConvKernelDim),
                    aLog: try loadFloat32Vector("\(p).linear_attn.A_log", elements: config.linearNumValueHeads),
                    dtBias: try requireBF16("\(p).linear_attn.dt_bias", elements: config.linearNumValueHeads),
                    normWeight: try requireBF16("\(p).linear_attn.norm.weight", elements: config.linearValueHeadDim),
                    outProj: try requireQuant("\(p).linear_attn.out_proj", out: D, in: config.linearValueDim)
                )
            case .fullAttention:
                let idxOut = (config.indexerNHeads + config.indexerKVHeads) * config.indexerHeadDim
                let idxProj = try? requireQuant("\(p).self_attn.indexer.index_qk_proj", out: idxOut, in: D)
                let idxQNorm = try? requireBF16("\(p).self_attn.indexer.q_layernorm.weight", elements: config.indexerHeadDim)
                let idxKNorm = try? requireBF16("\(p).self_attn.indexer.k_layernorm.weight", elements: config.indexerHeadDim)
                full = FullAttentionWeights(
                    qProj: try requireQuant("\(p).self_attn.q_proj", out: qDim * 2, in: D),
                    kProj: try requireQuant("\(p).self_attn.k_proj", out: kvDim, in: D),
                    vProj: try requireQuant("\(p).self_attn.v_proj", out: kvDim, in: D),
                    oProj: try requireQuant("\(p).self_attn.o_proj", out: D, in: qDim),
                    qNorm: try requireBF16("\(p).self_attn.q_norm.weight", elements: config.headDim),
                    kNorm: try requireBF16("\(p).self_attn.k_norm.weight", elements: config.headDim),
                    indexerQKProj: (idxProj != nil && idxQNorm != nil && idxKNorm != nil) ? idxProj : nil,
                    indexerQNorm: (idxProj != nil && idxQNorm != nil && idxKNorm != nil) ? idxQNorm : nil,
                    indexerKNorm: (idxProj != nil && idxQNorm != nil && idxKNorm != nil) ? idxKNorm : nil
                )
            }

            let moe = SparseMoEWeights(
                routerGate: try requireQuant("\(p).mlp.gate", out: config.numExperts, in: D),
                switchGateProj: try requireQuant("\(p).mlp.switch_mlp.gate_proj", out: config.moeIntermediateSize, in: D, experts: config.numExperts),
                switchUpProj: try requireQuant("\(p).mlp.switch_mlp.up_proj", out: config.moeIntermediateSize, in: D, experts: config.numExperts),
                switchDownProj: try requireQuant("\(p).mlp.switch_mlp.down_proj", out: D, in: config.moeIntermediateSize, experts: config.numExperts),
                sharedGateProj: try requireQuant("\(p).mlp.shared_expert.gate_proj", out: config.sharedExpertIntermediateSize, in: D),
                sharedUpProj: try requireQuant("\(p).mlp.shared_expert.up_proj", out: config.sharedExpertIntermediateSize, in: D),
                sharedDownProj: try requireQuant("\(p).mlp.shared_expert.down_proj", out: D, in: config.sharedExpertIntermediateSize),
                sharedExpertGate: try requireQuant("\(p).mlp.shared_expert_gate", out: 1, in: D)
            )

            layers.append(DecoderLayerWeights(
                layerIdx: l,
                type: lType,
                ple: pleWeights,
                attnHC: attnHC,
                linearAttn: gdn,
                fullAttn: full,
                mlpHC: mlpHC,
                moe: moe
            ))
        }

        let mtp = MTPWeights.tryLoad(from: store)

        return Qwen4Model(
            ctx: ctx,
            kernels: kernels,
            config: config,
            embedTokens: embed,
            layers: layers,
            finalHCMixer: finalHC,
            lmHead: lmHead,
            mtpWeights: mtp,
            shardStore: store
        )
    }

    // MARK: - Single-Command-Buffer Forward Pass (Zero Mid-Layer CPU Sync!)

    /// Runs a full forward pass for `tokens` (`M = tokens.count`) and writes logits for the last token (or all tokens if `allLogits = true`) into `scratch.logits`.
    public func forward(
        tokens: [Int32],
        cache: Qwen4Cache,
        scratch: Qwen4Scratchpad,
        allLogits: Bool = false,
        verifyCapture: Qwen4VerifyStateCapture? = nil
    ) throws {
        let M = tokens.count
        guard M > 0 && M <= scratch.maxBatch else {
            throw Q4MetalError.invalidModel("Invalid batch size \(M) (max \(scratch.maxBatch))")
        }
        guard cache.position + M <= cache.maxSeqLen else {
            throw Q4MetalError.invalidModel("Sequence length \(cache.position + M) exceeds cache maxSeqLen \(cache.maxSeqLen)")
        }
        if let vc = verifyCapture, M > vc.maxSteps {
            throw Q4MetalError.invalidModel("Verify batch size \(M) exceeds verifyCapture.maxSteps \(vc.maxSteps)")
        }
        let startPos = cache.position

        // Bounds-check every token ID against vocabSize before writing to GPU (prevents GPU OOB reads!)
        let tokPtr = scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: M)
        for i in 0..<M {
            let tid = Int(tokens[i])
            guard tid >= 0 && tid < config.vocabSize else {
                throw Q4MetalError.invalidModel("Token ID \(tid) out of bounds [0..<\(config.vocabSize)]")
            }
            tokPtr[i] = tokens[i]
        }

        // Pre-gather PLE n-gram rows directly on CPU from mmap'd unified memory shards (only 16 rows per token!)
        for layer in layers {
            if let ple = layer.ple {
                gatherPLENGrams(tokens: tokens, ple: ple, cache: cache, dstBuffer: scratch.pleEmbed)
            }
        }

        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }

        // 1. Token embedding lookup (4-bit / 6-bit / 8-bit) -> repeat across hc_count streams
        kernels.encodeEmbedLookup(encoder: enc, tokenIds: scratch.tokenIds, embed: embedTokens, out: scratch.embedBuf, M: M, hiddenSize: config.hiddenSize)
        enc.memoryBarrier(scope: .buffers)

        kernels.encodeHCRepeatEmbed(
            encoder: enc,
            embed: scratch.embedBuf,
            res: scratch.resStreams,
            M: M,
            hiddenSize: config.hiddenSize,
            hcCount: config.hcCount
        )
        enc.memoryBarrier(scope: .buffers)

        // 2. 40 Decoder Layers (30 GDN + 10 Full Attention, PLE on layer 1)
        for layer in layers {
            let l = layer.layerIdx

            if let ple = layer.ple, let pleConvState = cache.pleConvState {
                encodePLE(encoder: enc, ple: ple, convState: pleConvState, scratch: scratch, M: M, convStepStates: verifyCapture?.pleConvStepStates)
                enc.memoryBarrier(scope: .buffers)
            }

            encodeHCMix(encoder: enc, hc: layer.attnHC, scratch: scratch, M: M)
            enc.memoryBarrier(scope: .buffers)

            switch layer.type {
            case .linearAttention:
                guard let gdn = layer.linearAttn,
                      let state = cache.gdnState[l],
                      let convState = cache.gdnConvState[l] else { continue }
                encodeGatedDeltaNet(
                    encoder: enc,
                    gdn: gdn,
                    state: state,
                    convState: convState,
                    scratch: scratch,
                    M: M,
                    gdnStepStates: verifyCapture?.gdnStepStates[l],
                    convStepStates: verifyCapture?.gdnConvStepStates[l]
                )

            case .fullAttention:
                guard let attn = layer.fullAttn,
                      let kCache = cache.kCache[l],
                      let vCache = cache.vCache[l] else { continue }
                encodeFullAttention(
                    encoder: enc,
                    layerIdx: l,
                    attn: attn,
                    kCache: kCache,
                    vCache: vCache,
                    cache: cache,
                    startPos: startPos,
                    scratch: scratch,
                    M: M
                )
            }
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeHCResidualInject(
                encoder: enc,
                res: scratch.resStreams,
                subOut: scratch.subOutput,
                injRaw: scratch.hcInjectRaw,
                M: M,
                hiddenSize: config.hiddenSize,
                hcCount: config.hcCount
            )
            enc.memoryBarrier(scope: .buffers)

            encodeHCMix(encoder: enc, hc: layer.mlpHC, scratch: scratch, M: M)
            enc.memoryBarrier(scope: .buffers)

            encodeSparseMoE(encoder: enc, moe: layer.moe, scratch: scratch, M: M)
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeHCResidualInject(
                encoder: enc,
                res: scratch.resStreams,
                subOut: scratch.subOutput,
                injRaw: scratch.hcInjectRaw,
                M: M,
                hiddenSize: config.hiddenSize,
                hcCount: config.hcCount
            )
            enc.memoryBarrier(scope: .buffers)
        }

        // 3. Final Hyper-Connection Mixer (4 streams -> 1 hidden vector)
        encodeHCMix(encoder: enc, hc: finalHCMixer, scratch: scratch, M: M)
        enc.memoryBarrier(scope: .buffers)

        // 4. LM Head
        if allLogits || M == 1 {
            kernels.encodeQuantizedLinear(
                encoder: enc,
                x: scratch.subInput,
                weight: lmHead,
                y: scratch.logits,
                M: M
            )
        } else {
            let lastOffset = (M - 1) * config.hiddenSize * 2
            kernels.encodeQuantizedLinear(
                encoder: enc,
                x: scratch.subInput,
                xOffset: lastOffset,
                weight: lmHead,
                y: scratch.logits,
                M: 1
            )
        }

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            fputs("[MTL forward error M=\(M)] \(err)\n", stderr)
        }

        cache.position += M
    }

    // MARK: - Continuous Batching Forward Pass (B Independent Sequences Sharing 1 Weight Read!)

    /// Executes 1 decode token for each of `items.count` independent active sequences in a SINGLE
    /// Metal command buffer. All dense projections, Hyper-Connections, MoE, and `lm_head` read weights
    /// ONCE across all B sequences (~3.2x throughput on M5 Max!), while per-sequence GDN, PLE conv, and
    /// Full-Attention KV/QSA kernels run concurrently across all 40 M5 Max GPU cores.
    public func forwardBatch(
        items: [(token: Int32, cache: Qwen4Cache)],
        scratch: Qwen4Scratchpad
    ) throws {
        let B = items.count
        guard B > 0 && B <= scratch.maxBatch else {
            throw Q4MetalError.invalidModel("Invalid continuous batch size \(B) (max \(scratch.maxBatch))")
        }
        if B == 1 {
            try forward(tokens: [items[0].token], cache: items[0].cache, scratch: scratch, allLogits: true)
            return
        }

        // Validate token IDs and cache capacities up front
        let tokPtr = scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: B)
        for s in 0..<B {
            let tid = Int(items[s].token)
            guard tid >= 0 && tid < config.vocabSize else {
                throw Q4MetalError.invalidModel("Token ID \(tid) out of bounds [0..<\(config.vocabSize)]")
            }
            guard items[s].cache.position + 1 <= items[s].cache.maxSeqLen else {
                throw Q4MetalError.invalidModel("Batch slot \(s) exceeded maxSeqLen \(items[s].cache.maxSeqLen)")
            }
            tokPtr[s] = items[s].token
        }

        // Gather each slot's 16 PLE n-gram rows independently from unified mmap'd shards
        for layer in layers {
            if let ple = layer.ple {
                for s in 0..<B {
                    gatherPLENGrams(
                        tokens: [items[s].token],
                        ple: ple,
                        cache: items[s].cache,
                        dstBuffer: scratch.pleEmbed,
                        dstElementOffset: s * config.pleEmbedDim
                    )
                }
            }
        }

        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }

        // 1. Batched token embedding lookup + Hyper-Connection repeat across all B sequences
        kernels.encodeEmbedLookup(encoder: enc, tokenIds: scratch.tokenIds, embed: embedTokens, out: scratch.embedBuf, M: B, hiddenSize: config.hiddenSize)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeHCRepeatEmbed(encoder: enc, embed: scratch.embedBuf, res: scratch.resStreams, M: B, hiddenSize: config.hiddenSize, hcCount: config.hcCount)
        enc.memoryBarrier(scope: .buffers)

        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        let topKStride = config.indexerBudget + config.indexerCompressRatio - 1
        let idxStrideDim = (config.indexerNHeads + config.indexerKVHeads) * config.indexerHeadDim
        let idxQDim = config.indexerNHeads * config.indexerHeadDim
        let maxBlocksCapacity = scratch.qsaBlockScores.length / (max(scratch.maxBatch, 1) * 4)

        // 2. 40 Decoder Layers
        for layer in layers {
            let l = layer.layerIdx

            // Optional PLE (batched projections/norms + concurrent per-slot dilated conv1d)
            if let ple = layer.ple {
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.pleEmbed, weight: ple.keyProj, y: scratch.pleKey, M: B)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.pleEmbed, weight: ple.valueProj, y: scratch.pleValue, M: B)
                kernels.encodeRMSNorm1PlusW(encoder: enc, x: scratch.resStreams, weight: ple.normQuery, y: scratch.pleQueryNorm, M: B, totalDim: config.hcHiddenSize, groupSize: config.hiddenSize, eps: config.rmsNormEps)
                enc.memoryBarrier(scope: .buffers)

                kernels.encodeRMSNorm1PlusW(encoder: enc, x: scratch.pleKey, weight: ple.normKey, y: scratch.pleKeyNorm, M: B, totalDim: config.hcHiddenSize, groupSize: config.hiddenSize, eps: config.rmsNormEps)
                enc.memoryBarrier(scope: .buffers)

                var pDims = SIMD3<UInt32>(UInt32(B), UInt32(config.hiddenSize), UInt32(config.hcCount))
                enc.setComputePipelineState(kernels.pleSignedSqrtGate)
                enc.setBuffer(scratch.pleKeyNorm, offset: 0, index: 0)
                enc.setBuffer(scratch.pleQueryNorm, offset: 0, index: 1)
                enc.setBuffer(scratch.pleValue, offset: 0, index: 2)
                enc.setBuffer(scratch.pleGated, offset: 0, index: 3)
                enc.setBytes(&pDims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: B * config.hcCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                kernels.encodeRMSNorm1PlusW(encoder: enc, x: scratch.pleGated, weight: ple.normConv, y: scratch.pleGatedNorm, M: B, totalDim: config.hcHiddenSize, groupSize: config.hiddenSize, eps: config.rmsNormEps)
                enc.memoryBarrier(scope: .buffers)

                // Concurrent per-slot dilated conv1d!
                for s in 0..<B {
                    if let pleSt = items[s].cache.pleConvState {
                        let byteOff = s * config.hcHiddenSize * 2
                        kernels.encodeCausalConv1dSiLU(
                            encoder: enc,
                            x: scratch.pleGatedNorm, xOffset: byteOff,
                            state: pleSt,
                            weight: ple.conv1dWeight,
                            y: scratch.pleConvOut, yOffset: byteOff,
                            M: 1, channels: config.hcHiddenSize, kernelSize: config.pleConvKernelSize, dilation: config.ngramSize
                        )
                    }
                }
                enc.memoryBarrier(scope: .buffers)

                var total = UInt32(B * config.hcHiddenSize)
                enc.setComputePipelineState(kernels.add3Inplace)
                enc.setBuffer(scratch.resStreams, offset: 0, index: 0)
                enc.setBuffer(scratch.pleGated, offset: 0, index: 1)
                enc.setBuffer(scratch.pleConvOut, offset: 0, index: 2)
                enc.setBytes(&total, length: 4, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (Int(total) + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
            }

            // Batched Attention Hyper-Connection mix
            encodeHCMix(encoder: enc, hc: layer.attnHC, scratch: scratch, M: B)
            enc.memoryBarrier(scope: .buffers)

            // Attention sublayer: batched linear projections + concurrent per-slot stateful kernels!
            switch layer.type {
            case .linearAttention:
                guard let gdn = layer.linearAttn else { continue }
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: gdn.inProjQKV, y: scratch.gdnQKV, M: B)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: gdn.inProjZ, y: scratch.gdnZ, M: B)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: gdn.inProjA, y: scratch.gdnA, M: B)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: gdn.inProjB, y: scratch.gdnB, M: B)
                enc.memoryBarrier(scope: .buffers)

                // All B slots' causal_conv1d run CONCURRENTLY
                for s in 0..<B {
                    guard let convSt = items[s].cache.gdnConvState[l] else { continue }
                    let qkvOff = s * config.linearConvDim * 2
                    kernels.encodeCausalConv1dSiLU(
                        encoder: enc,
                        x: scratch.gdnQKV, xOffset: qkvOff,
                        state: convSt,
                        weight: gdn.conv1dWeight,
                        y: scratch.gdnQKVConv, yOffset: qkvOff,
                        M: 1, channels: config.linearConvDim, kernelSize: config.linearConvKernelDim, dilation: 1
                    )
                }
                enc.memoryBarrier(scope: .buffers)

                // All B slots' register-resident GDN recurrence run CONCURRENTLY across all 40 cores!
                for s in 0..<B {
                    guard let gdnSt = items[s].cache.gdnState[l] else { continue }
                    kernels.encodeGDNRecurrent(
                        encoder: enc,
                        qkv: scratch.gdnQKVConv, qkvOffset: s * config.linearConvDim * 2,
                        aProj: scratch.gdnA, aOffset: s * config.linearNumValueHeads * 2,
                        bProj: scratch.gdnB, bOffset: s * config.linearNumValueHeads * 2,
                        aLog: gdn.aLog,
                        dtBias: gdn.dtBias,
                        state: gdnSt,
                        out: scratch.gdnCoreOut, outOffset: s * config.linearValueDim * 2,
                        M: 1, config: config
                    )
                }
                enc.memoryBarrier(scope: .buffers)

                // Batched GDN output norm + out_proj (1 weight read for all B slots!)
                kernels.encodeGDNRMSNormGated(encoder: enc, x: scratch.gdnCoreOut, gate: scratch.gdnZ, weight: gdn.normWeight, M: B, numVHeads: config.linearNumValueHeads, headVDim: config.linearValueHeadDim, eps: config.rmsNormEps)
                enc.memoryBarrier(scope: .buffers)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.gdnCoreOut, weight: gdn.outProj, y: scratch.subOutput, M: B)

            case .fullAttention:
                guard let attn = layer.fullAttn else { continue }
                let hasQSA = (attn.indexerQKProj != nil && attn.indexerQNorm != nil && attn.indexerKNorm != nil)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: attn.qProj, y: scratch.attnQGate, M: B)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: attn.kProj, y: scratch.attnK, M: B)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: attn.vProj, y: scratch.attnV, M: B)
                if hasQSA, let idxProj = attn.indexerQKProj {
                    kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: idxProj, y: scratch.qsaQKProj, M: B)
                }
                enc.memoryBarrier(scope: .buffers)

                // Per-slot QKV norm + RoPE + KV cache write (all B slots CONCURRENT!)
                for s in 0..<B {
                    guard let kCache = items[s].cache.kCache[l], let vCache = items[s].cache.vCache[l] else { continue }
                    let pos = items[s].cache.position
                    var prep = AttnPrepParams(
                        M: 1, startPos: UInt32(pos),
                        numQHeads: UInt32(config.numAttentionHeads), numKVHeads: UInt32(config.numKeyValueHeads),
                        headDim: UInt32(config.headDim), rotaryDim: UInt32(config.rotaryDim),
                        ropeTheta: config.ropeParams.ropeTheta, eps: config.rmsNormEps
                    )
                    enc.setComputePipelineState(kernels.qsaPrepQKV)
                    enc.setBuffer(scratch.attnQGate, offset: s * qDim * 2 * 2, index: 0)
                    enc.setBuffer(scratch.attnK, offset: s * kvDim * 2, index: 1)
                    enc.setBuffer(scratch.attnV, offset: s * kvDim * 2, index: 2)
                    enc.setBuffer(attn.qNorm.buffer, offset: attn.qNorm.offset, index: 3)
                    enc.setBuffer(attn.kNorm.buffer, offset: attn.kNorm.offset, index: 4)
                    enc.setBuffer(scratch.attnQ, offset: s * qDim * 2, index: 5)
                    enc.setBuffer(scratch.attnGate, offset: s * qDim * 2, index: 6)
                    enc.setBuffer(kCache, offset: 0, index: 7)
                    enc.setBuffer(vCache, offset: 0, index: 8)
                    enc.setBytes(&prep, length: MemoryLayout<AttnPrepParams>.size, index: 9)
                    enc.dispatchThreadgroups(
                        MTLSize(width: config.numAttentionHeads + config.numKeyValueHeads, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: config.headDim, height: 1, depth: 1)
                    )
                }

                // Per-slot QSA indexer prep + compress if present
                var slotUseSparse = Array(repeating: false, count: B)
                if hasQSA, let qNorm = attn.indexerQNorm, let kNorm = attn.indexerKNorm {
                    for s in 0..<B {
                        guard let rawK = items[s].cache.qsaRawK[l], let compK = items[s].cache.qsaCompressedK[l] else { continue }
                        let pos = items[s].cache.position
                        let totalBlocks = (pos + 1) / config.indexerCompressRatio
                        let prevBlocks = items[s].cache.qsaNumCompressedBlocks[l]
                        var idxP = QSAIndexerParams(
                            M: 1, startPos: UInt32(pos),
                            nHeads: UInt32(config.indexerNHeads), headDim: UInt32(config.indexerHeadDim),
                            rotaryDim: UInt32(config.rotaryDim), compressRatio: UInt32(config.indexerCompressRatio),
                            budget: UInt32(config.indexerBudget), numBlocks: UInt32(max(totalBlocks, 1)),
                            ropeTheta: config.ropeParams.ropeTheta, eps: config.rmsNormEps
                        )
                        enc.setComputePipelineState(kernels.qsaIndexerPrep)
                        enc.setBuffer(scratch.qsaQKProj, offset: s * idxStrideDim * 2, index: 0)
                        enc.setBuffer(qNorm.buffer, offset: qNorm.offset, index: 1)
                        enc.setBuffer(scratch.qsaQIdx, offset: s * idxQDim * 2, index: 2)
                        enc.setBuffer(rawK, offset: 0, index: 3)
                        enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 4)
                        enc.dispatchThreadgroups(MTLSize(width: config.indexerNHeads + 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: config.indexerHeadDim, height: 1, depth: 1))
                        enc.memoryBarrier(scope: .buffers)

                        if totalBlocks > prevBlocks {
                            var firstBlk = UInt32(prevBlocks)
                            enc.setComputePipelineState(kernels.qsaIndexerCompress)
                            enc.setBuffer(rawK, offset: 0, index: 0)
                            enc.setBuffer(kNorm.buffer, offset: kNorm.offset, index: 1)
                            enc.setBuffer(compK, offset: 0, index: 2)
                            enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 3)
                            enc.setBytes(&firstBlk, length: 4, index: 4)
                            enc.dispatchThreadgroups(MTLSize(width: totalBlocks - prevBlocks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: config.indexerHeadDim, height: 1, depth: 1))
                            items[s].cache.qsaNumCompressedBlocks[l] = totalBlocks
                            enc.memoryBarrier(scope: .buffers)
                        }

                        if pos + 1 > config.indexerBudget && totalBlocks > 0 && totalBlocks <= maxBlocksCapacity {
                            slotUseSparse[s] = true
                            let scoreOff = s * maxBlocksCapacity * 4
                            let tkOff = s * (config.indexerBudget + config.indexerCompressRatio) * 4
                            enc.setComputePipelineState(kernels.qsaIndexerScore)
                            enc.setBuffer(scratch.qsaQIdx, offset: s * idxQDim * 2, index: 0)
                            enc.setBuffer(compK, offset: 0, index: 1)
                            enc.setBuffer(scratch.qsaBlockScores, offset: scoreOff, index: 2)
                            enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 3)
                            enc.dispatchThreadgroups(MTLSize(width: totalBlocks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                            enc.memoryBarrier(scope: .buffers)

                            enc.setComputePipelineState(kernels.qsaIndexerSelectTopK)
                            enc.setBuffer(scratch.qsaBlockScores, offset: scoreOff, index: 0)
                            enc.setBuffer(scratch.attnTopKDummy, offset: tkOff, index: 1)
                            enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 2)
                            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        }
                    }
                }
                enc.memoryBarrier(scope: .buffers)

                // Per-slot FlashDecoding / FlashAttention (all B slots CONCURRENT!)
                var needsSplitReduce: [(slot: Int, params: FlashAttnParams)] = []
                for s in 0..<B {
                    guard let kCache = items[s].cache.kCache[l], let vCache = items[s].cache.vCache[l] else { continue }
                    let pos = items[s].cache.position
                    let kvLen = pos + 1
                    let qOff = s * qDim * 2
                    let tkOff = s * (config.indexerBudget + config.indexerCompressRatio) * 4

                    if !slotUseSparse[s] && config.headDim == 256 && kvLen >= 128 && s < 8 {
                        let numSplits = min(16, max(4, kvLen / 64))
                        var fParams = FlashAttnParams(
                            M: 1, startPos: UInt32(pos),
                            numQHeads: UInt32(config.numAttentionHeads), numKVHeads: UInt32(config.numKeyValueHeads),
                            headDim: UInt32(config.headDim), useTopK: 0, topkCount: 0,
                            numSplits: UInt32(numSplits), scale: 1.0 / sqrt(Float(config.headDim))
                        )
                        let pOutOff = s * config.numAttentionHeads * 16 * config.headDim * 4
                        let pMLOff = s * config.numAttentionHeads * 16 * 2 * 4
                        enc.setComputePipelineState(kernels.qsaFlashDecodeSplit)
                        enc.setBuffer(scratch.attnQ, offset: qOff, index: 0)
                        enc.setBuffer(kCache, offset: 0, index: 1)
                        enc.setBuffer(vCache, offset: 0, index: 2)
                        enc.setBuffer(scratch.attnPartialOut, offset: pOutOff, index: 3)
                        enc.setBuffer(scratch.attnPartialML, offset: pMLOff, index: 4)
                        enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 5)
                        enc.dispatchThreadgroups(MTLSize(width: config.numAttentionHeads, height: numSplits, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        needsSplitReduce.append((s, fParams))
                    } else {
                        var fParams = FlashAttnParams(
                            M: 1, startPos: UInt32(pos),
                            numQHeads: UInt32(config.numAttentionHeads), numKVHeads: UInt32(config.numKeyValueHeads),
                            headDim: UInt32(config.headDim),
                            useTopK: slotUseSparse[s] ? 1 : 0,
                            topkCount: slotUseSparse[s] ? UInt32(topKStride) : 0,
                            numSplits: 1, scale: 1.0 / sqrt(Float(config.headDim))
                        )
                        enc.setComputePipelineState(kernels.qsaFlashAttnGated)
                        enc.setBuffer(scratch.attnQ, offset: qOff, index: 0)
                        enc.setBuffer(scratch.attnGate, offset: qOff, index: 1)
                        enc.setBuffer(kCache, offset: 0, index: 2)
                        enc.setBuffer(vCache, offset: 0, index: 3)
                        enc.setBuffer(scratch.attnTopKDummy, offset: tkOff, index: 4)
                        enc.setBuffer(scratch.attnOut, offset: qOff, index: 5)
                        enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 6)
                        enc.dispatchThreadgroups(MTLSize(width: config.numAttentionHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    }
                }
                if !needsSplitReduce.isEmpty {
                    enc.memoryBarrier(scope: .buffers)
                    for entry in needsSplitReduce {
                        let s = entry.slot
                        var fParams = entry.params
                        let qOff = s * qDim * 2
                        let pOutOff = s * config.numAttentionHeads * 16 * config.headDim * 4
                        let pMLOff = s * config.numAttentionHeads * 16 * 2 * 4
                        enc.setComputePipelineState(kernels.qsaFlashDecodeReduce)
                        enc.setBuffer(scratch.attnPartialOut, offset: pOutOff, index: 0)
                        enc.setBuffer(scratch.attnPartialML, offset: pMLOff, index: 1)
                        enc.setBuffer(scratch.attnGate, offset: qOff, index: 2)
                        enc.setBuffer(scratch.attnOut, offset: qOff, index: 3)
                        enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 4)
                        enc.dispatchThreadgroups(MTLSize(width: config.numAttentionHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                }
                enc.memoryBarrier(scope: .buffers)

                // Batched o_proj (1 weight read for all B slots!)
                kernels.encodeQuantizedLinear(encoder: enc, x: scratch.attnOut, weight: attn.oProj, y: scratch.subOutput, M: B)
            }
            enc.memoryBarrier(scope: .buffers)

            // Batched Attention HC inject + MoE HC mix + Sparse MoE + MoE HC inject
            kernels.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: B, hiddenSize: config.hiddenSize, hcCount: config.hcCount)
            enc.memoryBarrier(scope: .buffers)

            encodeHCMix(encoder: enc, hc: layer.mlpHC, scratch: scratch, M: B)
            enc.memoryBarrier(scope: .buffers)

            encodeSparseMoE(encoder: enc, moe: layer.moe, scratch: scratch, M: B)
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: B, hiddenSize: config.hiddenSize, hcCount: config.hcCount)
            enc.memoryBarrier(scope: .buffers)
        }

        // 3. Final Batched HC Mixer + Batched LM Head (reads 542 MB lm_head ONCE for all B sequences!)
        encodeHCMix(encoder: enc, hc: finalHCMixer, scratch: scratch, M: B)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: lmHead, y: scratch.logits, M: B)

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        for s in 0..<B {
            items[s].cache.position += 1
        }
    }

    // MARK: - Sublayer Encoders (Concurrent Dispatch + Minimal Barriers!)

    public func encodeHCMixPublic(encoder: MTLComputeCommandEncoder, hc: GatedResidualWeights, scratch: Qwen4Scratchpad, M: Int) {
        encodeHCMix(encoder: encoder, hc: hc, scratch: scratch, M: M)
    }
    public func encodeGDNPublic(encoder: MTLComputeCommandEncoder, gdn: GatedDeltaNetWeights, state: MTLBuffer, convState: MTLBuffer, scratch: Qwen4Scratchpad, M: Int) {
        encodeGatedDeltaNet(encoder: encoder, gdn: gdn, state: state, convState: convState, scratch: scratch, M: M)
    }
    public func encodeFullAttnPublic(encoder: MTLComputeCommandEncoder, attn: FullAttentionWeights, kCache: MTLBuffer, vCache: MTLBuffer, startPos: Int, scratch: Qwen4Scratchpad, M: Int) {
        encodeFullAttention(encoder: encoder, layerIdx: 0, attn: attn, kCache: kCache, vCache: vCache, cache: nil, startPos: startPos, scratch: scratch, M: M)
    }
    public func encodeMoEPublic(encoder: MTLComputeCommandEncoder, moe: SparseMoEWeights, scratch: Qwen4Scratchpad, M: Int) {
        encodeSparseMoE(encoder: encoder, moe: moe, scratch: scratch, M: M)
    }

    public func debugTraceSingleToken(token: Int32, cache: Qwen4Cache, scratch: Qwen4Scratchpad) throws {
        func stats(_ buf: MTLBuffer, count: Int, label: String) {
            let p = buf.contents().bindMemory(to: Float16.self, capacity: count)
            var mn: Float = .infinity, mx: Float = -.infinity, nans = 0, infs = 0
            for i in 0..<count {
                let v = Float(p[i])
                if v.isNaN { nans += 1 }
                else if v.isInfinite { infs += 1 }
                else { mn = min(mn, v); mx = max(mx, v) }
            }
            print(String(format: "  %-28s: min=%10.4f max=%10.4f nan=%d inf=%d first3=[%.4f, %.4f, %.4f]",
                         (label as NSString).utf8String!, mn, mx, nans, infs, Float(p[0]), Float(p[1]), Float(p[2])))
        }
        func runOne(_ body: (MTLComputeCommandEncoder) -> Void) {
            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
            body(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        }

        scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: 1)[0] = token
        runOne { enc in
            kernels.encodeEmbedLookup(encoder: enc, tokenIds: scratch.tokenIds, embed: embedTokens, out: scratch.embedBuf, M: 1, hiddenSize: config.hiddenSize)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeHCRepeatEmbed(encoder: enc, embed: scratch.embedBuf, res: scratch.resStreams, M: 1, hiddenSize: config.hiddenSize, hcCount: config.hcCount)
        }
        stats(scratch.embedBuf, count: config.hiddenSize, label: "embed")

        for layer in layers {
            let l = layer.layerIdx
            if let ple = layer.ple, let pleConv = cache.pleConvState {
                gatherPLENGrams(tokens: [token], ple: ple, cache: cache, dstBuffer: scratch.pleEmbed)
                stats(scratch.pleEmbed, count: config.pleEmbedDim, label: "L\(l) ple_embed")
                runOne { enc in encodePLE(encoder: enc, ple: ple, convState: pleConv, scratch: scratch, M: 1) }
                stats(scratch.resStreams, count: config.hcHiddenSize, label: "L\(l) after_ple")
            }
            runOne { enc in encodeHCMix(encoder: enc, hc: layer.attnHC, scratch: scratch, M: 1) }
            if l <= 4 || l == 39 { stats(scratch.subInput, count: config.hiddenSize, label: "L\(l) attn_hc_in") }
            runOne { enc in
                switch layer.type {
                case .linearAttention:
                    encodeGatedDeltaNet(encoder: enc, gdn: layer.linearAttn!, state: cache.gdnState[l]!, convState: cache.gdnConvState[l]!, scratch: scratch, M: 1)
                case .fullAttention:
                    encodeFullAttention(encoder: enc, layerIdx: l, attn: layer.fullAttn!, kCache: cache.kCache[l]!, vCache: cache.vCache[l]!, cache: cache, startPos: 0, scratch: scratch, M: 1)
                }
            }
            if l <= 4 || l == 39 { stats(scratch.subOutput, count: config.hiddenSize, label: "L\(l) attn_out") }
            runOne { enc in
                kernels.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: 1, hiddenSize: config.hiddenSize, hcCount: config.hcCount)
                enc.memoryBarrier(scope: .buffers)
                encodeHCMix(encoder: enc, hc: layer.mlpHC, scratch: scratch, M: 1)
                enc.memoryBarrier(scope: .buffers)
                encodeSparseMoE(encoder: enc, moe: layer.moe, scratch: scratch, M: 1)
                enc.memoryBarrier(scope: .buffers)
                kernels.encodeHCResidualInject(encoder: enc, res: scratch.resStreams, subOut: scratch.subOutput, injRaw: scratch.hcInjectRaw, M: 1, hiddenSize: config.hiddenSize, hcCount: config.hcCount)
            }
            stats(scratch.resStreams, count: config.hcHiddenSize, label: "L\(l) end")
        }
        runOne { enc in
            encodeHCMix(encoder: enc, hc: finalHCMixer, scratch: scratch, M: 1)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: lmHead, y: scratch.logits, M: 1)
        }
        stats(scratch.logits, count: config.vocabSize, label: "logits")
    }

    private func encodeHCMix(encoder: MTLComputeCommandEncoder, hc: GatedResidualWeights, scratch: Qwen4Scratchpad, M: Int) {
        let invHC = 1.0 / Float(config.hcCount)
        kernels.encodeRMSNorm1PlusW(
            encoder: encoder,
            x: scratch.resStreams,
            weight: hc.hcNorm,
            y: scratch.hcNormed,
            M: M,
            totalDim: config.hcHiddenSize,
            groupSize: config.hiddenSize,
            eps: config.rmsNormEps
        )
        encoder.memoryBarrier(scope: .buffers)

        // hc.down (with fused SiLU!) and hc.blockInject BOTH read hcNormed -> run CONCURRENTLY!
        kernels.encodeQuantizedLinear(
            encoder: encoder,
            x: scratch.hcNormed,
            weight: hc.down,
            y: scratch.hcLowRank,
            M: M,
            scaleOut: invHC,
            applySiLU: true
        )
        if let inject = hc.blockInject {
            kernels.encodeQuantizedLinear(
                encoder: encoder,
                x: scratch.hcNormed,
                weight: inject,
                y: scratch.hcInjectRaw,
                M: M,
                scaleOut: invHC
            )
        }
        encoder.memoryBarrier(scope: .buffers)

        if M == 1 && hc.up.bits == 8 {
            kernels.encodeQ8HCUpMixM1(
                encoder: encoder,
                xLowRank: scratch.hcLowRank,
                upWeight: hc.up,
                xNorm: scratch.hcNormed,
                out: scratch.subInput,
                hiddenSize: config.hiddenSize,
                hcCount: config.hcCount
            )
        } else {
            kernels.encodeQuantizedLinear(
                encoder: encoder,
                x: scratch.hcLowRank,
                weight: hc.up,
                y: scratch.hcGate,
                M: M
            )
            encoder.memoryBarrier(scope: .buffers)

            kernels.encodeHCMixCombine(
                encoder: encoder,
                xNorm: scratch.hcNormed,
                gate: scratch.hcGate,
                out: scratch.subInput,
                M: M,
                hiddenSize: config.hiddenSize,
                hcCount: config.hcCount
            )
        }
    }

    private func encodeGatedDeltaNet(
        encoder: MTLComputeCommandEncoder,
        gdn: GatedDeltaNetWeights,
        state: MTLBuffer,
        convState: MTLBuffer,
        scratch: Qwen4Scratchpad,
        M: Int,
        gdnStepStates: MTLBuffer? = nil,
        convStepStates: MTLBuffer? = nil
    ) {
        // All 4 input projections read subInput -> run ALL 4 CONCURRENTLY across M5 Max cores!
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: gdn.inProjQKV, y: scratch.gdnQKV, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: gdn.inProjZ, y: scratch.gdnZ, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: gdn.inProjA, y: scratch.gdnA, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: gdn.inProjB, y: scratch.gdnB, M: M)
        encoder.memoryBarrier(scope: .buffers)

        kernels.encodeCausalConv1dSiLU(
            encoder: encoder,
            x: scratch.gdnQKV,
            state: convState,
            weight: gdn.conv1dWeight,
            y: scratch.gdnQKVConv,
            M: M,
            channels: config.linearConvDim,
            kernelSize: config.linearConvKernelDim,
            dilation: 1,
            stepStates: convStepStates
        )
        encoder.memoryBarrier(scope: .buffers)

        if M >= 64 && gdnStepStates == nil && config.linearKeyHeadDim == 128 && config.linearValueHeadDim == 128 && kernels.gdnChunk64NAXScan != nil {
            kernels.encodeGDNChunkedNAX(
                encoder: encoder,
                qkv: scratch.gdnQKVConv,
                aProj: scratch.gdnA,
                bProj: scratch.gdnB,
                aLog: gdn.aLog,
                dtBias: gdn.dtBias,
                state: state,
                out: scratch.gdnCoreOut,
                newValues: scratch.gdnChunkU,
                kCumDecay: scratch.gdnChunkW,
                intraAttn: scratch.gdnChunkIA,
                qDecayed: scratch.gdnChunkQ,
                kDecayed: scratch.gdnChunkK,
                chunkDecay: scratch.gdnChunkDecay,
                M: M,
                config: config
            )
        } else {
            kernels.encodeGDNRecurrent(
                encoder: encoder,
                qkv: scratch.gdnQKVConv,
                aProj: scratch.gdnA,
                bProj: scratch.gdnB,
                aLog: gdn.aLog,
                dtBias: gdn.dtBias,
                state: state,
                out: scratch.gdnCoreOut,
                M: M,
                config: config,
                stepStates: gdnStepStates
            )
        }
        encoder.memoryBarrier(scope: .buffers)

        kernels.encodeGDNRMSNormGated(
            encoder: encoder,
            x: scratch.gdnCoreOut,
            gate: scratch.gdnZ,
            weight: gdn.normWeight,
            M: M,
            numVHeads: config.linearNumValueHeads,
            headVDim: config.linearValueHeadDim,
            eps: config.rmsNormEps
        )
        encoder.memoryBarrier(scope: .buffers)

        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.gdnCoreOut, weight: gdn.outProj, y: scratch.subOutput, M: M)
    }

    private func encodeFullAttention(
        encoder: MTLComputeCommandEncoder,
        layerIdx: Int,
        attn: FullAttentionWeights,
        kCache: MTLBuffer,
        vCache: MTLBuffer,
        cache: Qwen4Cache?,
        startPos: Int,
        scratch: Qwen4Scratchpad,
        M: Int
    ) {
        // q_proj, k_proj, v_proj (and optional QSA index_qk_proj) ALL read subInput -> CONCURRENT!
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: attn.qProj, y: scratch.attnQGate, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: attn.kProj, y: scratch.attnK, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: attn.vProj, y: scratch.attnV, M: M)

        let hasQSA = (attn.indexerQKProj != nil && attn.indexerQNorm != nil && attn.indexerKNorm != nil && cache?.qsaRawK[layerIdx] != nil && cache?.qsaCompressedK[layerIdx] != nil)
        if hasQSA, let idxProj = attn.indexerQKProj {
            kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: idxProj, y: scratch.qsaQKProj, M: M)
        }
        encoder.memoryBarrier(scope: .buffers)

        var prep = AttnPrepParams(
            M: UInt32(M),
            startPos: UInt32(startPos),
            numQHeads: UInt32(config.numAttentionHeads),
            numKVHeads: UInt32(config.numKeyValueHeads),
            headDim: UInt32(config.headDim),
            rotaryDim: UInt32(config.rotaryDim),
            ropeTheta: config.ropeParams.ropeTheta,
            eps: config.rmsNormEps
        )
        encoder.setComputePipelineState(kernels.qsaPrepQKV)
        encoder.setBuffer(scratch.attnQGate, offset: 0, index: 0)
        encoder.setBuffer(scratch.attnK, offset: 0, index: 1)
        encoder.setBuffer(scratch.attnV, offset: 0, index: 2)
        encoder.setBuffer(attn.qNorm.buffer, offset: attn.qNorm.offset, index: 3)
        encoder.setBuffer(attn.kNorm.buffer, offset: attn.kNorm.offset, index: 4)
        encoder.setBuffer(scratch.attnQ, offset: 0, index: 5)
        encoder.setBuffer(scratch.attnGate, offset: 0, index: 6)
        encoder.setBuffer(kCache, offset: 0, index: 7)
        encoder.setBuffer(vCache, offset: 0, index: 8)
        encoder.setBytes(&prep, length: MemoryLayout<AttnPrepParams>.size, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: M * (config.numAttentionHeads + config.numKeyValueHeads), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: config.headDim, height: 1, depth: 1)
        )

        let maxKVLen = startPos + M
        var useSparseTopK = false
        let topKStride = config.indexerBudget + config.indexerCompressRatio - 1

        // Update QSA compressed block cache; run top-k selection automatically when context exceeds budget!
        if hasQSA,
           let qNorm = attn.indexerQNorm,
           let kNorm = attn.indexerKNorm,
           let rawK = cache?.qsaRawK[layerIdx],
           let compK = cache?.qsaCompressedK[layerIdx] {
            let totalBlocks = maxKVLen / config.indexerCompressRatio
            let prevBlocks = cache?.qsaNumCompressedBlocks[layerIdx] ?? 0
            var idxP = QSAIndexerParams(
                M: UInt32(M),
                startPos: UInt32(startPos),
                nHeads: UInt32(config.indexerNHeads),
                headDim: UInt32(config.indexerHeadDim),
                rotaryDim: UInt32(config.rotaryDim),
                compressRatio: UInt32(config.indexerCompressRatio),
                budget: UInt32(config.indexerBudget),
                numBlocks: UInt32(max(totalBlocks, 1)),
                ropeTheta: config.ropeParams.ropeTheta,
                eps: config.rmsNormEps
            )
            encoder.setComputePipelineState(kernels.qsaIndexerPrep)
            encoder.setBuffer(scratch.qsaQKProj, offset: 0, index: 0)
            encoder.setBuffer(qNorm.buffer, offset: qNorm.offset, index: 1)
            encoder.setBuffer(scratch.qsaQIdx, offset: 0, index: 2)
            encoder.setBuffer(rawK, offset: 0, index: 3)
            encoder.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: M * (config.indexerNHeads + 1), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: config.indexerHeadDim, height: 1, depth: 1)
            )
            let needsCompress = (totalBlocks > prevBlocks)
            let needsSparse = (maxKVLen > config.indexerBudget && totalBlocks > 0)
            if needsCompress || needsSparse {
                encoder.memoryBarrier(scope: .buffers)
            }

            if needsCompress {
                var firstBlk = UInt32(prevBlocks)
                encoder.setComputePipelineState(kernels.qsaIndexerCompress)
                encoder.setBuffer(rawK, offset: 0, index: 0)
                encoder.setBuffer(kNorm.buffer, offset: kNorm.offset, index: 1)
                encoder.setBuffer(compK, offset: 0, index: 2)
                encoder.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 3)
                encoder.setBytes(&firstBlk, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: totalBlocks - prevBlocks, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: config.indexerHeadDim, height: 1, depth: 1)
                )
                cache?.qsaNumCompressedBlocks[layerIdx] = totalBlocks
                if needsSparse {
                    encoder.memoryBarrier(scope: .buffers)
                }
            }

            if needsSparse {
                useSparseTopK = true
                encoder.setComputePipelineState(kernels.qsaIndexerScore)
                encoder.setBuffer(scratch.qsaQIdx, offset: 0, index: 0)
                encoder.setBuffer(compK, offset: 0, index: 1)
                encoder.setBuffer(scratch.qsaBlockScores, offset: 0, index: 2)
                encoder.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 3)
                encoder.dispatchThreadgroups(
                    MTLSize(width: totalBlocks, height: M, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                encoder.memoryBarrier(scope: .buffers)

                encoder.setComputePipelineState(kernels.qsaIndexerSelectTopK)
                encoder.setBuffer(scratch.qsaBlockScores, offset: 0, index: 0)
                encoder.setBuffer(scratch.attnTopKDummy, offset: 0, index: 1)
                encoder.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 2)
                encoder.dispatchThreadgroups(
                    MTLSize(width: M, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
            }
        }
        encoder.memoryBarrier(scope: .buffers)

        if !useSparseTopK && M <= 8 && config.headDim == 256 && maxKVLen >= 128 {
            // Split-KV FlashDecoding across all 40 M5 Max cores!
            let numSplits = min(16, max(4, maxKVLen / 64))
            var fParams = FlashAttnParams(
                M: UInt32(M),
                startPos: UInt32(startPos),
                numQHeads: UInt32(config.numAttentionHeads),
                numKVHeads: UInt32(config.numKeyValueHeads),
                headDim: UInt32(config.headDim),
                useTopK: 0,
                topkCount: 0,
                numSplits: UInt32(numSplits),
                scale: 1.0 / sqrt(Float(config.headDim))
            )
            encoder.setComputePipelineState(kernels.qsaFlashDecodeSplit)
            encoder.setBuffer(scratch.attnQ, offset: 0, index: 0)
            encoder.setBuffer(kCache, offset: 0, index: 1)
            encoder.setBuffer(vCache, offset: 0, index: 2)
            encoder.setBuffer(scratch.attnPartialOut, offset: 0, index: 3)
            encoder.setBuffer(scratch.attnPartialML, offset: 0, index: 4)
            encoder.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: config.numAttentionHeads, height: numSplits, depth: M),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            encoder.memoryBarrier(scope: .buffers)

            encoder.setComputePipelineState(kernels.qsaFlashDecodeReduce)
            encoder.setBuffer(scratch.attnPartialOut, offset: 0, index: 0)
            encoder.setBuffer(scratch.attnPartialML, offset: 0, index: 1)
            encoder.setBuffer(scratch.attnGate, offset: 0, index: 2)
            encoder.setBuffer(scratch.attnOut, offset: 0, index: 3)
            encoder.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: config.numAttentionHeads, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        } else {
            var fParams = FlashAttnParams(
                M: UInt32(M),
                startPos: UInt32(startPos),
                numQHeads: UInt32(config.numAttentionHeads),
                numKVHeads: UInt32(config.numKeyValueHeads),
                headDim: UInt32(config.headDim),
                useTopK: useSparseTopK ? 1 : 0,
                topkCount: useSparseTopK ? UInt32(topKStride) : 0,
                numSplits: 1,
                scale: 1.0 / sqrt(Float(config.headDim))
            )
            encoder.setComputePipelineState(kernels.qsaFlashAttnGated)
            encoder.setBuffer(scratch.attnQ, offset: 0, index: 0)
            encoder.setBuffer(scratch.attnGate, offset: 0, index: 1)
            encoder.setBuffer(kCache, offset: 0, index: 2)
            encoder.setBuffer(vCache, offset: 0, index: 3)
            encoder.setBuffer(scratch.attnTopKDummy, offset: 0, index: 4)
            encoder.setBuffer(scratch.attnOut, offset: 0, index: 5)
            encoder.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: config.numAttentionHeads, height: (M + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
        encoder.memoryBarrier(scope: .buffers)

        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.attnOut, weight: attn.oProj, y: scratch.subOutput, M: M)
    }

    private func encodeSparseMoE(encoder: MTLComputeCommandEncoder, moe: SparseMoEWeights, scratch: Qwen4Scratchpad, M: Int) {
        // 4 independent projections reading subInput -> ALL 4 CONCURRENT!
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: moe.sharedGateProj, y: scratch.sharedGateBuf, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: moe.sharedUpProj, y: scratch.sharedUpBuf, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: moe.sharedExpertGate, y: scratch.sharedScalarGate, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.subInput, weight: moe.routerGate, y: scratch.routerLogits, M: M)
        encoder.memoryBarrier(scope: .buffers)

        // SwiGLU for shared expert + Router Top-K run CONCURRENTLY!
        kernels.encodeSwiGLUMul(encoder: encoder, gate: scratch.sharedGateBuf, up: scratch.sharedUpBuf, out: scratch.sharedGateBuf, count: M * config.sharedExpertIntermediateSize)
        kernels.encodeMoERouterTopK(encoder: encoder, logits: scratch.routerLogits, topKIdx: scratch.routerTopKIdx, topKWeights: scratch.routerTopKW, M: M, config: config)
        encoder.memoryBarrier(scope: .buffers)

        if M >= 64 && moe.switchGateProj.bits == 8 {
            // Prefill: sharedDown + GPU expert-bucketed batched MoE!
            kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.sharedGateBuf, weight: moe.sharedDownProj, y: scratch.sharedOutBuf, M: M)
            kernels.encodeMoEBatchedPrefill(
                encoder: encoder,
                x: scratch.subInput,
                topKIdx: scratch.routerTopKIdx,
                topKWeights: scratch.routerTopKW,
                expertCounts: scratch.moeExpertCounts,
                expertHits: scratch.moeExpertHits,
                gateW: moe.switchGateProj,
                upW: moe.switchUpProj,
                downW: moe.switchDownProj,
                mid: scratch.moeMid,
                midDown: scratch.moeMidDown,
                sharedOut: scratch.sharedOutBuf,
                sharedGate: scratch.sharedScalarGate,
                out: scratch.subOutput,
                M: M,
                config: config
            )
        } else {
            // Decode (M=1..15): sharedDown + routed gate/up run CONCURRENTLY!
            kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.sharedGateBuf, weight: moe.sharedDownProj, y: scratch.sharedOutBuf, M: M)
            kernels.encodeMoESwitchGateUp(encoder: encoder, x: scratch.subInput, topKIdx: scratch.routerTopKIdx, gateW: moe.switchGateProj, upW: moe.switchUpProj, mid: scratch.moeMid, M: M, config: config)
            encoder.memoryBarrier(scope: .buffers)

            kernels.encodeMoESwitchDownCombine(
                encoder: encoder,
                mid: scratch.moeMid,
                topKIdx: scratch.routerTopKIdx,
                topKWeights: scratch.routerTopKW,
                downW: moe.switchDownProj,
                sharedOut: scratch.sharedOutBuf,
                sharedGate: scratch.sharedScalarGate,
                out: scratch.subOutput,
                M: M,
                config: config
            )
        }
    }

    private func encodePLE(encoder: MTLComputeCommandEncoder, ple: PLEWeights, convState: MTLBuffer, scratch: Qwen4Scratchpad, M: Int, convStepStates: MTLBuffer? = nil) {
        // keyProj, valueProj, and normQuery are all independent -> CONCURRENT!
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.pleEmbed, weight: ple.keyProj, y: scratch.pleKey, M: M)
        kernels.encodeQuantizedLinear(encoder: encoder, x: scratch.pleEmbed, weight: ple.valueProj, y: scratch.pleValue, M: M)
        kernels.encodeRMSNorm1PlusW(encoder: encoder, x: scratch.resStreams, weight: ple.normQuery, y: scratch.pleQueryNorm, M: M, totalDim: config.hcHiddenSize, groupSize: config.hiddenSize, eps: config.rmsNormEps)
        encoder.memoryBarrier(scope: .buffers)

        kernels.encodeRMSNorm1PlusW(encoder: encoder, x: scratch.pleKey, weight: ple.normKey, y: scratch.pleKeyNorm, M: M, totalDim: config.hcHiddenSize, groupSize: config.hiddenSize, eps: config.rmsNormEps)
        encoder.memoryBarrier(scope: .buffers)

        var dims = SIMD3<UInt32>(UInt32(M), UInt32(config.hiddenSize), UInt32(config.hcCount))
        encoder.setComputePipelineState(kernels.pleSignedSqrtGate)
        encoder.setBuffer(scratch.pleKeyNorm, offset: 0, index: 0)
        encoder.setBuffer(scratch.pleQueryNorm, offset: 0, index: 1)
        encoder.setBuffer(scratch.pleValue, offset: 0, index: 2)
        encoder.setBuffer(scratch.pleGated, offset: 0, index: 3)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: M * config.hcCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        encoder.memoryBarrier(scope: .buffers)

        kernels.encodeRMSNorm1PlusW(encoder: encoder, x: scratch.pleGated, weight: ple.normConv, y: scratch.pleGatedNorm, M: M, totalDim: config.hcHiddenSize, groupSize: config.hiddenSize, eps: config.rmsNormEps)
        encoder.memoryBarrier(scope: .buffers)

        kernels.encodeCausalConv1dSiLU(
            encoder: encoder,
            x: scratch.pleGatedNorm,
            state: convState,
            weight: ple.conv1dWeight,
            y: scratch.pleConvOut,
            M: M,
            channels: config.hcHiddenSize,
            kernelSize: config.pleConvKernelSize,
            dilation: config.ngramSize,
            stepStates: convStepStates
        )
        encoder.memoryBarrier(scope: .buffers)

        var total = UInt32(M * config.hcHiddenSize)
        encoder.setComputePipelineState(kernels.add3Inplace)
        encoder.setBuffer(scratch.resStreams, offset: 0, index: 0)
        encoder.setBuffer(scratch.pleGated, offset: 0, index: 1)
        encoder.setBuffer(scratch.pleConvOut, offset: 0, index: 2)
        encoder.setBytes(&total, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(total) + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    /// Reads only the 16 hashed n-gram rows per token straight from unified mmap'd shards and dequantizes into `dstBuffer`.
    private func gatherPLENGrams(tokens: [Int32], ple: PLEWeights, cache: Qwen4Cache, dstBuffer: MTLBuffer, dstElementOffset: Int = 0) {
        guard !tokens.isEmpty, !ple.ngramShards.isEmpty, ple.rowsPerShard > 0 else { return }
        let rows = ple.hasher.hashRows(tokens: tokens, history: &cache.pleTokenHistory)
        let headDim = config.ngramHeadDim
        let ngramHeads = config.ngramHeads
        let dstCapacity = dstBuffer.length / MemoryLayout<Float16>.stride
        guard dstElementOffset >= 0, dstElementOffset + tokens.count * config.pleEmbedDim <= dstCapacity else { return }
        let dst = dstBuffer.contents().bindMemory(to: Float16.self, capacity: dstCapacity)

        for t in 0..<tokens.count {
            for h in 0..<ngramHeads {
                let globalRow = max(0, Int(rows[t * ngramHeads + h]))
                let shardIdx = min(globalRow / ple.rowsPerShard, ple.ngramShards.count - 1)
                let localRow = globalRow - shardIdx * ple.rowsPerShard
                let shard = ple.ngramShards[shardIdx]
                guard shard.outFeatures > 0, shard.inFeatures <= headDim else { continue }
                let packedD = shard.packedInFeatures
                let numGroups = shard.numGroups

                let wRaw = shard.weight.buffer.contents().advanced(by: shard.weight.offset)
                let sRawPtr = shard.scales.buffer.contents().advanced(by: shard.scales.offset)
                let bRawPtr = shard.biases.buffer.contents().advanced(by: shard.biases.offset)

                let rowClamped = max(0, min(localRow, shard.outFeatures - 1))
                let dstOff = dstElementOffset + t * config.pleEmbedDim + h * headDim

                let isBF16 = (shard.scales.dtype == .bf16)
                for g in 0..<numGroups {
                    let sbByteOff = (rowClamped * numGroups + g) * 2
                    let s: Float
                    let b: Float
                    if isBF16 {
                        let sRaw = sRawPtr.loadUnaligned(fromByteOffset: sbByteOff, as: UInt16.self)
                        let bRaw = bRawPtr.loadUnaligned(fromByteOffset: sbByteOff, as: UInt16.self)
                        s = Float(bitPattern: UInt32(sRaw) << 16)
                        b = Float(bitPattern: UInt32(bRaw) << 16)
                    } else {
                        s = Float(sRawPtr.loadUnaligned(fromByteOffset: sbByteOff, as: Float16.self))
                        b = Float(bRawPtr.loadUnaligned(fromByteOffset: sbByteOff, as: Float16.self))
                    }
                    for d in 0..<shard.groupSize {
                        let col = g * shard.groupSize + d
                        let q: Float
                        if shard.bits == 4 {
                            let packed = wRaw.loadUnaligned(fromByteOffset: (rowClamped * packedD + (col >> 3)) * 4, as: UInt32.self)
                            q = Float((packed >> ((col & 7) * 4)) & 0xF)
                        } else if shard.bits == 6 {
                            let bitPos = col * 6
                            let wIdx = bitPos >> 5
                            let bitOff = bitPos & 31
                            let w0 = wRaw.loadUnaligned(fromByteOffset: (rowClamped * packedD + wIdx) * 4, as: UInt32.self)
                            var bitsVal = (w0 >> bitOff) & 0x3F
                            if bitOff > 26 {
                                let w1 = wRaw.loadUnaligned(fromByteOffset: (rowClamped * packedD + wIdx + 1) * 4, as: UInt32.self)
                                bitsVal |= (w1 << (32 - bitOff)) & 0x3F
                            }
                            q = Float(bitsVal)
                        } else {
                            let packed = wRaw.loadUnaligned(fromByteOffset: (rowClamped * packedD + (col >> 2)) * 4, as: UInt32.self)
                            q = Float((packed >> ((col & 3) * 8)) & 0xFF)
                        }
                        dst[dstOff + col] = Float16(q * s + b)
                    }
                }
            }
        }
    }
}

// MARK: - Synthetic Qwen4 Weight Builder (for Zero-Download Tests & Full-Scale M5 Max Benchmarks!)

public enum SyntheticQwen4Builder {
    public static func makeQuantized(
        ctx: MetalContext,
        outFeatures: Int,
        inFeatures: Int,
        numExperts: Int = 1,
        bits: Int = 8,
        groupSize: Int = 64,
        seed: UInt64 = 1,
        fillRandom: Bool = false
    ) throws -> QuantizedTensor {
        let packedIn = (inFeatures * bits) / 32
        let numGroups = inFeatures / groupSize
        let totalRows = numExperts * outFeatures

        let wBuf = try ctx.makeBuffer(length: totalRows * packedIn * 4)
        let sBuf = try ctx.makeBuffer(length: totalRows * numGroups * 2)
        let bBuf = try ctx.makeBuffer(length: totalRows * numGroups * 2)

        if fillRandom {
            var rng = seed ^ 0x9E3779B97F4A7C15
            @inline(__always) func nextU32() -> UInt32 {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17
                return UInt32(truncatingIfNeeded: rng)
            }
            let wPtr = wBuf.contents().bindMemory(to: UInt32.self, capacity: totalRows * packedIn)
            for i in 0..<(totalRows * packedIn) { wPtr[i] = nextU32() }

            let sPtr = sBuf.contents().bindMemory(to: UInt16.self, capacity: totalRows * numGroups)
            let bPtr = bBuf.contents().bindMemory(to: UInt16.self, capacity: totalRows * numGroups)
            let scaleVal: Float = 0.002 / sqrt(Float(inFeatures))
            let biasVal: Float = -128.0 * scaleVal
            let sBF = UInt16(scaleVal.bitPattern >> 16)
            let bBF = UInt16(biasVal.bitPattern >> 16)
            for i in 0..<(totalRows * numGroups) {
                sPtr[i] = sBF
                bPtr[i] = bBF
            }
        } else {
            // Fast pattern fill so DRAM pages are physically backed without slow per-element Swift loops
            memset(wBuf.contents(), 0x80, wBuf.length)
            let sPtr = sBuf.contents().bindMemory(to: UInt16.self, capacity: totalRows * numGroups)
            let bPtr = bBuf.contents().bindMemory(to: UInt16.self, capacity: totalRows * numGroups)
            let scaleVal: Float = 0.001 / sqrt(Float(inFeatures))
            let biasVal: Float = -128.0 * scaleVal
            let sBF = UInt16(scaleVal.bitPattern >> 16)
            let bBF = UInt16(biasVal.bitPattern >> 16)
            for i in 0..<(totalRows * numGroups) {
                sPtr[i] = sBF
                bPtr[i] = bBF
            }
        }

        let wShape = numExperts > 1 ? [numExperts, outFeatures, packedIn] : [outFeatures, packedIn]
        let gShape = numExperts > 1 ? [numExperts, outFeatures, numGroups] : [outFeatures, numGroups]
        return QuantizedTensor(
            weight: TensorView(buffer: wBuf, offset: 0, shape: wShape, dtype: .u32),
            scales: TensorView(buffer: sBuf, offset: 0, shape: gShape, dtype: .bf16),
            biases: TensorView(buffer: bBuf, offset: 0, shape: gShape, dtype: .bf16),
            bits: bits,
            groupSize: groupSize,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            numExperts: numExperts
        )
    }

    public static func makeBF16(ctx: MetalContext, shape: [Int], fillValue: Float = 0.0) throws -> TensorView {
        let count = shape.reduce(1, *)
        let buf = try ctx.makeBuffer(length: count * 2)
        let ptr = buf.contents().bindMemory(to: UInt16.self, capacity: count)
        let bf = UInt16(fillValue.bitPattern >> 16)
        for i in 0..<count { ptr[i] = bf }
        return TensorView(buffer: buf, offset: 0, shape: shape, dtype: .bf16)
    }

    public static func makeF32(ctx: MetalContext, shape: [Int], fillValue: Float = 0.0) throws -> TensorView {
        let count = shape.reduce(1, *)
        let buf = try ctx.makeBuffer(length: count * 4)
        let ptr = buf.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { ptr[i] = fillValue }
        return TensorView(buffer: buf, offset: 0, shape: shape, dtype: .f32)
    }

    /// Builds a complete synthetic Qwen4 model with distinct DRAM-resident weights per layer.
    /// For full 40-layer Qwen4-35B-A3B benchmarking without needing 61 GB RAM, `benchExpertCap`
    /// caps allocated experts per layer (e.g. 16 instead of 256 — still > 8 active experts and > 5 GB total DRAM!).
    public static func build(
        ctx: MetalContext,
        kernels: Q4Kernels,
        config: Qwen4Config,
        benchExpertCap: Int? = nil,
        fillRandom: Bool = false
    ) throws -> Qwen4Model {
        let bits = config.defaultQuant.bits
        let gs = config.defaultQuant.groupSize
        let allocExperts = min(config.numExperts, benchExpertCap ?? config.numExperts)
        let effectiveConfig = (allocExperts == config.numExperts) ? config : Qwen4Config(
            vocabSize: config.vocabSize,
            hiddenSize: config.hiddenSize,
            numHiddenLayers: config.numHiddenLayers,
            layerTypes: config.layerTypes,
            hcCount: config.hcCount,
            hcLowrank: config.hcLowrank,
            numAttentionHeads: config.numAttentionHeads,
            numKeyValueHeads: config.numKeyValueHeads,
            headDim: config.headDim,
            partialRotaryFactor: config.partialRotaryFactor,
            ropeParams: config.ropeParams,
            indexerNHeads: config.indexerNHeads,
            indexerKVHeads: config.indexerKVHeads,
            indexerHeadDim: config.indexerHeadDim,
            indexerCompressRatio: config.indexerCompressRatio,
            indexerBudget: config.indexerBudget,
            linearNumKeyHeads: config.linearNumKeyHeads,
            linearNumValueHeads: config.linearNumValueHeads,
            linearKeyHeadDim: config.linearKeyHeadDim,
            linearValueHeadDim: config.linearValueHeadDim,
            linearConvKernelDim: config.linearConvKernelDim,
            outputGateType: config.outputGateType,
            numExperts: allocExperts,
            numExpertsPerTok: config.numExpertsPerTok,
            moeIntermediateSize: config.moeIntermediateSize,
            sharedExpertIntermediateSize: config.sharedExpertIntermediateSize,
            normTopkProb: config.normTopkProb,
            pleLayerIds: config.pleLayerIds,
            pleEmbedDim: config.pleEmbedDim,
            pleConvKernelSize: config.pleConvKernelSize,
            ngramSize: config.ngramSize,
            headsPerNgram: config.headsPerNgram,
            ngramVocabSizeBase: min(config.ngramVocabSizeBase, 1024),
            makeNgramVocabDivisibleBy: config.makeNgramVocabDivisibleBy,
            splitNgramParts: min(config.splitNgramParts, 2),
            pleSeed: config.pleSeed,
            mtpNumHiddenLayers: config.mtpNumHiddenLayers,
            mtpRopeTheta: config.mtpRopeTheta,
            rmsNormEps: config.rmsNormEps,
            bosTokenId: config.bosTokenId,
            eosTokenIds: config.eosTokenIds,
            defaultQuant: config.defaultQuant,
            layerQuantOverrides: config.layerQuantOverrides
        )

        func makeHC(hasInject: Bool, seed: UInt64) throws -> GatedResidualWeights {
            GatedResidualWeights(
                hcNorm: try makeBF16(ctx: ctx, shape: [effectiveConfig.hcHiddenSize], fillValue: 0.0),
                down: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hcLowrank, inFeatures: effectiveConfig.hcHiddenSize, bits: bits, groupSize: gs, seed: seed, fillRandom: fillRandom),
                up: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hcHiddenSize, inFeatures: effectiveConfig.hcLowrank, bits: bits, groupSize: gs, seed: seed + 1, fillRandom: fillRandom),
                blockInject: hasInject ? try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hcCount, inFeatures: effectiveConfig.hcHiddenSize, bits: bits, groupSize: gs, seed: seed + 2, fillRandom: fillRandom) : nil
            )
        }

        let embed = try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.vocabSize, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: 10, fillRandom: fillRandom)
        let lmHead = try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.vocabSize, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: 20, fillRandom: fillRandom)
        let finalHC = try makeHC(hasInject: false, seed: 30)

        var layers: [DecoderLayerWeights] = []
        layers.reserveCapacity(effectiveConfig.numHiddenLayers)

        for l in 0..<effectiveConfig.numHiddenLayers {
            let baseSeed = UInt64(100 + l * 50)
            let lType = effectiveConfig.layerTypes[l]

            var pleWeights: PLEWeights? = nil
            if let pleIdx = effectiveConfig.pleLayerIndex(forLayer: l) {
                let hasher = PLENGramHasher(config: effectiveConfig, pleLayerIndex: pleIdx)
                let rowsPerShard = max(64, Int((hasher.totalVocabSize + UInt64(effectiveConfig.splitNgramParts) - 1) / UInt64(effectiveConfig.splitNgramParts)))
                var shards: [QuantizedTensor] = []
                for s in 0..<effectiveConfig.splitNgramParts {
                    shards.append(try makeQuantized(ctx: ctx, outFeatures: rowsPerShard, inFeatures: effectiveConfig.ngramHeadDim, bits: bits, groupSize: gs, seed: baseSeed + UInt64(s), fillRandom: fillRandom))
                }
                pleWeights = PLEWeights(
                    ngramShards: shards,
                    rowsPerShard: rowsPerShard,
                    keyProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hcHiddenSize, inFeatures: effectiveConfig.pleEmbedDim, bits: bits, groupSize: gs, seed: baseSeed + 5, fillRandom: fillRandom),
                    valueProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hiddenSize, inFeatures: effectiveConfig.pleEmbedDim, bits: bits, groupSize: gs, seed: baseSeed + 6, fillRandom: fillRandom),
                    normKey: try makeBF16(ctx: ctx, shape: [effectiveConfig.hcHiddenSize]),
                    normQuery: try makeBF16(ctx: ctx, shape: [effectiveConfig.hcHiddenSize]),
                    normConv: try makeBF16(ctx: ctx, shape: [effectiveConfig.hcHiddenSize]),
                    conv1dWeight: try makeBF16(ctx: ctx, shape: [effectiveConfig.hcHiddenSize, effectiveConfig.pleConvKernelSize], fillValue: 0.25),
                    hasher: hasher
                )
            }

            var gdn: GatedDeltaNetWeights? = nil
            var full: FullAttentionWeights? = nil
            switch lType {
            case .linearAttention:
                gdn = GatedDeltaNetWeights(
                    inProjQKV: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.linearConvDim, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 10, fillRandom: fillRandom),
                    inProjZ: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.linearValueDim, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 11, fillRandom: fillRandom),
                    inProjA: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.linearNumValueHeads, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 12, fillRandom: fillRandom),
                    inProjB: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.linearNumValueHeads, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 13, fillRandom: fillRandom),
                    conv1dWeight: try makeBF16(ctx: ctx, shape: [effectiveConfig.linearConvDim, effectiveConfig.linearConvKernelDim], fillValue: 0.25),
                    aLog: try makeF32(ctx: ctx, shape: [effectiveConfig.linearNumValueHeads], fillValue: -1.0),
                    dtBias: try makeBF16(ctx: ctx, shape: [effectiveConfig.linearNumValueHeads], fillValue: 0.5),
                    normWeight: try makeBF16(ctx: ctx, shape: [effectiveConfig.linearValueHeadDim], fillValue: 1.0),
                    outProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hiddenSize, inFeatures: effectiveConfig.linearValueDim, bits: bits, groupSize: gs, seed: baseSeed + 14, fillRandom: fillRandom)
                )
            case .fullAttention:
                full = FullAttentionWeights(
                    qProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.numAttentionHeads * 2 * effectiveConfig.headDim, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 10, fillRandom: fillRandom),
                    kProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.numKeyValueHeads * effectiveConfig.headDim, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 11, fillRandom: fillRandom),
                    vProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.numKeyValueHeads * effectiveConfig.headDim, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 12, fillRandom: fillRandom),
                    oProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hiddenSize, inFeatures: effectiveConfig.numAttentionHeads * effectiveConfig.headDim, bits: bits, groupSize: gs, seed: baseSeed + 13, fillRandom: fillRandom),
                    qNorm: try makeBF16(ctx: ctx, shape: [effectiveConfig.headDim]),
                    kNorm: try makeBF16(ctx: ctx, shape: [effectiveConfig.headDim]),
                    indexerQKProj: nil,
                    indexerQNorm: nil,
                    indexerKNorm: nil
                )
            }

            let moe = SparseMoEWeights(
                routerGate: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.numExperts, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 20, fillRandom: fillRandom),
                switchGateProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.moeIntermediateSize, inFeatures: effectiveConfig.hiddenSize, numExperts: effectiveConfig.numExperts, bits: bits, groupSize: gs, seed: baseSeed + 21, fillRandom: fillRandom),
                switchUpProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.moeIntermediateSize, inFeatures: effectiveConfig.hiddenSize, numExperts: effectiveConfig.numExperts, bits: bits, groupSize: gs, seed: baseSeed + 22, fillRandom: fillRandom),
                switchDownProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hiddenSize, inFeatures: effectiveConfig.moeIntermediateSize, numExperts: effectiveConfig.numExperts, bits: bits, groupSize: gs, seed: baseSeed + 23, fillRandom: fillRandom),
                sharedGateProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.sharedExpertIntermediateSize, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 24, fillRandom: fillRandom),
                sharedUpProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.sharedExpertIntermediateSize, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 25, fillRandom: fillRandom),
                sharedDownProj: try makeQuantized(ctx: ctx, outFeatures: effectiveConfig.hiddenSize, inFeatures: effectiveConfig.sharedExpertIntermediateSize, bits: bits, groupSize: gs, seed: baseSeed + 26, fillRandom: fillRandom),
                sharedExpertGate: try makeQuantized(ctx: ctx, outFeatures: 1, inFeatures: effectiveConfig.hiddenSize, bits: bits, groupSize: gs, seed: baseSeed + 27, fillRandom: fillRandom)
            )

            layers.append(DecoderLayerWeights(
                layerIdx: l,
                type: lType,
                ple: pleWeights,
                attnHC: try makeHC(hasInject: true, seed: baseSeed + 30),
                linearAttn: gdn,
                fullAttn: full,
                mlpHC: try makeHC(hasInject: true, seed: baseSeed + 40),
                moe: moe
            ))
        }

        return Qwen4Model(
            ctx: ctx,
            kernels: kernels,
            config: effectiveConfig,
            embedTokens: embed,
            layers: layers,
            finalHCMixer: finalHC,
            lmHead: lmHead
        )
    }
}
