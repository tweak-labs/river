import Foundation

public enum Qwen4LayerType: String, Codable, Sendable {
    case linearAttention = "linear_attention"
    case fullAttention = "full_attention"
}

public struct QuantizationSpec: Codable, Sendable, Equatable {
    public let groupSize: Int
    public let bits: Int
    public let mode: String

    enum CodingKeys: String, CodingKey {
        case groupSize = "group_size"
        case bits
        case mode
    }

    public init(groupSize: Int = 64, bits: Int = 8, mode: String = "affine") {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
    }
}

public struct RopeParameters: Codable, Sendable {
    public let ropeTheta: Float
    public let partialRotaryFactor: Float
    public let mropeSection: [Int]
    public let mropeInterleaved: Bool

    enum CodingKeys: String, CodingKey {
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case mropeSection = "mrope_section"
        case mropeInterleaved = "mrope_interleaved"
    }

    public init(
        ropeTheta: Float = 10_000_000.0,
        partialRotaryFactor: Float = 0.25,
        mropeSection: [Int] = [11, 11, 10],
        mropeInterleaved: Bool = true
    ) {
        self.ropeTheta = ropeTheta
        self.partialRotaryFactor = partialRotaryFactor
        self.mropeSection = mropeSection
        self.mropeInterleaved = mropeInterleaved
    }
}

public struct Qwen4Config: Sendable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let layerTypes: [Qwen4LayerType]

    // Hyper-connections (GatedResidual)
    public let hcCount: Int
    public let hcLowrank: Int

    // Full attention + QSA sparse indexer
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let partialRotaryFactor: Float
    public let ropeParams: RopeParameters
    public let indexerNHeads: Int
    public let indexerKVHeads: Int
    public let indexerHeadDim: Int
    public let indexerCompressRatio: Int
    public let indexerBudget: Int

    // Gated DeltaNet (linear attention)
    public let linearNumKeyHeads: Int
    public let linearNumValueHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernelDim: Int
    public let outputGateType: String

    // MoE
    public let numExperts: Int
    public let numExpertsPerTok: Int
    public let moeIntermediateSize: Int
    public let sharedExpertIntermediateSize: Int
    public let normTopkProb: Bool

    // PLE (Per-Layer N-Gram Embedding / Engram)
    public let pleLayerIds: [Int] // 1-based layer indices from config.json
    public let pleEmbedDim: Int
    public let pleConvKernelSize: Int
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let ngramVocabSizeBase: Int
    public let makeNgramVocabDivisibleBy: Int
    public let splitNgramParts: Int
    public let pleSeed: Int

    // MTP speculative decoding
    public let mtpNumHiddenLayers: Int
    public let mtpRopeTheta: Float

    // Norms & tokens
    public let rmsNormEps: Float
    public let bosTokenId: Int
    public let eosTokenIds: [Int]

    // Quantization policy
    public let defaultQuant: QuantizationSpec
    public let layerQuantOverrides: [String: QuantizationSpec]

    public var rotaryDim: Int { Int(Float(headDim) * partialRotaryFactor) }
    public var hcHiddenSize: Int { hcCount * hiddenSize }
    public var linearKeyDim: Int { linearNumKeyHeads * linearKeyHeadDim }
    public var linearValueDim: Int { linearNumValueHeads * linearValueHeadDim }
    public var linearConvDim: Int { linearKeyDim * 2 + linearValueDim }
    public var ngramHeads: Int { (ngramSize - 1) * headsPerNgram }
    public var ngramHeadDim: Int { pleEmbedDim / max(ngramHeads, 1) }

    public func quantSpec(for tensorPrefix: String) -> QuantizationSpec {
        layerQuantOverrides[tensorPrefix] ?? defaultQuant
    }

    public func pleLayerIndex(forLayer layerIdx: Int) -> Int? {
        pleLayerIds.firstIndex(of: layerIdx + 1)
    }

    /// Exact preset for `ukisai/Swift-Qwen4-35B-A3B-MLX-8bit` (or 4bit/6bit)
    public static func qwen4_35B_A3B(bits: Int = 8) -> Qwen4Config {
        var types: [Qwen4LayerType] = []
        for i in 0..<40 {
            types.append((i + 1) % 4 == 0 ? .fullAttention : .linearAttention)
        }
        return Qwen4Config(
            vocabSize: 248_320,
            hiddenSize: 2048,
            numHiddenLayers: 40,
            layerTypes: types,
            hcCount: 4,
            hcLowrank: 256,
            numAttentionHeads: 16,
            numKeyValueHeads: 2,
            headDim: 256,
            partialRotaryFactor: 0.25,
            ropeParams: RopeParameters(),
            indexerNHeads: 4,
            indexerKVHeads: 1,
            indexerHeadDim: 128,
            indexerCompressRatio: 4,
            indexerBudget: 2048,
            linearNumKeyHeads: 16,
            linearNumValueHeads: 32,
            linearKeyHeadDim: 128,
            linearValueHeadDim: 128,
            linearConvKernelDim: 4,
            outputGateType: "sigmoid",
            numExperts: 256,
            numExpertsPerTok: 8,
            moeIntermediateSize: 512,
            sharedExpertIntermediateSize: 512,
            normTopkProb: true,
            pleLayerIds: [2],
            pleEmbedDim: 2048,
            pleConvKernelSize: 4,
            ngramSize: 3,
            headsPerNgram: 8,
            ngramVocabSizeBase: 10_000_000,
            makeNgramVocabDivisibleBy: 512,
            splitNgramParts: 128,
            pleSeed: 42,
            mtpNumHiddenLayers: 1,
            mtpRopeTheta: 10_000_000,
            rmsNormEps: 1e-6,
            bosTokenId: 248_044,
            eosTokenIds: [248_046, 248_044],
            defaultQuant: QuantizationSpec(groupSize: 64, bits: bits, mode: "affine"),
            layerQuantOverrides: [:]
        )
    }

    /// Tiny Qwen4 config with every feature enabled (GDN + QSA Full Attn + PLE + HC + MoE) for fast bit-exact CPU-vs-GPU verification.
    public static func tinyTest(bits: Int = 8) -> Qwen4Config {
        Qwen4Config(
            vocabSize: 512,
            hiddenSize: 256,
            numHiddenLayers: 4,
            layerTypes: [.linearAttention, .linearAttention, .linearAttention, .fullAttention],
            hcCount: 4,
            hcLowrank: 64,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 64,
            partialRotaryFactor: 0.25,
            ropeParams: RopeParameters(ropeTheta: 10_000, partialRotaryFactor: 0.25, mropeSection: [3, 3, 2], mropeInterleaved: true),
            indexerNHeads: 2,
            indexerKVHeads: 1,
            indexerHeadDim: 64,
            indexerCompressRatio: 4,
            indexerBudget: 32,
            linearNumKeyHeads: 2,
            linearNumValueHeads: 4,
            linearKeyHeadDim: 64,
            linearValueHeadDim: 64,
            linearConvKernelDim: 4,
            outputGateType: "sigmoid",
            numExperts: 16,
            numExpertsPerTok: 4,
            moeIntermediateSize: 128,
            sharedExpertIntermediateSize: 128,
            normTopkProb: true,
            pleLayerIds: [2],
            pleEmbedDim: 256,
            pleConvKernelSize: 4,
            ngramSize: 3,
            headsPerNgram: 4,
            ngramVocabSizeBase: 101,
            makeNgramVocabDivisibleBy: 64,
            splitNgramParts: 2,
            pleSeed: 42,
            mtpNumHiddenLayers: 0,
            mtpRopeTheta: 10_000,
            rmsNormEps: 1e-6,
            bosTokenId: 1,
            eosTokenIds: [2],
            defaultQuant: QuantizationSpec(groupSize: 64, bits: bits, mode: "affine"),
            layerQuantOverrides: [:]
        )
    }

    public static func load(from url: URL) throws -> Qwen4Config {
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let fileSize = (attrs[.size] as? NSNumber)?.intValue ?? 0
        guard fileSize > 0 && fileSize <= 16 * 1024 * 1024 else {
            throw Q4MetalError.invalidModel("config.json size (\(fileSize)) exceeds 16 MB limit")
        }
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Q4MetalError.invalidModel("config.json root is not an object")
        }
        let text = (root["text_config"] as? [String: Any]) ?? root

        func intVal(_ key: String, _ fallback: Int, in dict: [String: Any] = text) -> Int {
            (dict[key] as? NSNumber)?.intValue ?? fallback
        }
        func floatVal(_ key: String, _ fallback: Float, in dict: [String: Any] = text) -> Float {
            (dict[key] as? NSNumber)?.floatValue ?? fallback
        }
        func boolVal(_ key: String, _ fallback: Bool, in dict: [String: Any] = text) -> Bool {
            (dict[key] as? NSNumber)?.boolValue ?? fallback
        }

        let numLayers = intVal("num_hidden_layers", 40)
        var layerTypes: [Qwen4LayerType] = []
        if let rawTypes = text["layer_types"] as? [String] {
            layerTypes = rawTypes.compactMap { Qwen4LayerType(rawValue: $0) }
        }
        if layerTypes.count != numLayers {
            let interval = intVal("full_attention_interval", 4)
            guard interval > 0 else {
                throw Q4MetalError.invalidModel("Invalid config.json: full_attention_interval must be > 0")
            }
            guard numLayers >= 1 && numLayers <= 256 else {
                throw Q4MetalError.invalidModel("Invalid config.json: num_hidden_layers out of range: \(numLayers)")
            }
            layerTypes = (0..<numLayers).map { ($0 + 1) % interval == 0 ? .fullAttention : .linearAttention }
        }

        let ropeDict = text["rope_parameters"] as? [String: Any] ?? [:]
        let partialRotary = floatVal("partial_rotary_factor", floatVal("partial_rotary_factor", 0.25), in: ropeDict)
        let ropeParams = RopeParameters(
            ropeTheta: floatVal("rope_theta", 10_000_000, in: ropeDict),
            partialRotaryFactor: partialRotary,
            mropeSection: (ropeDict["mrope_section"] as? [Int]) ?? [11, 11, 10],
            mropeInterleaved: boolVal("mrope_interleaved", true, in: ropeDict)
        )

        var defaultQuant = QuantizationSpec(groupSize: 64, bits: 8, mode: "affine")
        var overrides: [String: QuantizationSpec] = [:]
        if let qDict = root["quantization"] as? [String: Any] {
            defaultQuant = QuantizationSpec(
                groupSize: intVal("group_size", 64, in: qDict),
                bits: intVal("bits", 8, in: qDict),
                mode: (qDict["mode"] as? String) ?? "affine"
            )
            for (k, v) in qDict {
                if let sub = v as? [String: Any] {
                    overrides[k] = QuantizationSpec(
                        groupSize: intVal("group_size", defaultQuant.groupSize, in: sub),
                        bits: intVal("bits", defaultQuant.bits, in: sub),
                        mode: (sub["mode"] as? String) ?? defaultQuant.mode
                    )
                }
            }
        }

        var eosIds: [Int] = []
        if let arr = root["eos_token_id"] as? [Int] {
            eosIds = arr
        } else if let single = root["eos_token_id"] as? Int {
            eosIds = [single]
        } else if let single = text["eos_token_id"] as? Int {
            eosIds = [single]
        } else {
            eosIds = [248_046, 248_044]
        }

        let mtpDict = text["mtp"] as? [String: Any] ?? [:]

        let cfg = Qwen4Config(
            vocabSize: intVal("vocab_size", 248_320),
            hiddenSize: intVal("hidden_size", 2048),
            numHiddenLayers: numLayers,
            layerTypes: layerTypes,
            hcCount: intVal("hc_count", 4),
            hcLowrank: intVal("hc_lowrank", 256),
            numAttentionHeads: intVal("num_attention_heads", 16),
            numKeyValueHeads: intVal("num_key_value_heads", 2),
            headDim: intVal("head_dim", 256),
            partialRotaryFactor: partialRotary,
            ropeParams: ropeParams,
            indexerNHeads: intVal("indexer_n_heads", 4),
            indexerKVHeads: intVal("indexer_kv_heads", 1),
            indexerHeadDim: intVal("indexer_head_dim", 128),
            indexerCompressRatio: intVal("indexer_compress_ratio", 4),
            indexerBudget: intVal("indexer_budget", 2048),
            linearNumKeyHeads: intVal("linear_num_key_heads", 16),
            linearNumValueHeads: intVal("linear_num_value_heads", 32),
            linearKeyHeadDim: intVal("linear_key_head_dim", 128),
            linearValueHeadDim: intVal("linear_value_head_dim", 128),
            linearConvKernelDim: intVal("linear_conv_kernel_dim", 4),
            outputGateType: (text["output_gate_type"] as? String) ?? "sigmoid",
            numExperts: intVal("num_experts", 256),
            numExpertsPerTok: intVal("num_experts_per_tok", 8),
            moeIntermediateSize: intVal("moe_intermediate_size", 512),
            sharedExpertIntermediateSize: intVal("shared_expert_intermediate_size", 512),
            normTopkProb: boolVal("norm_topk_prob", true),
            pleLayerIds: (text["ple_layer_ids"] as? [Int]) ?? [2],
            pleEmbedDim: intVal("ple_embed_dim", 2048),
            pleConvKernelSize: intVal("ple_conv_kernel_size", 4),
            ngramSize: intVal("ngram_size", 3),
            headsPerNgram: intVal("heads_per_ngram", 8),
            ngramVocabSizeBase: intVal("ngram_vocab_size_base", 10_000_000),
            makeNgramVocabDivisibleBy: intVal("make_ngram_vocab_size_divisible_by", 512),
            splitNgramParts: intVal("split_ngram_parts", 128),
            pleSeed: intVal("seed", 42),
            mtpNumHiddenLayers: intVal("mtp_num_hidden_layers", intVal("num_hidden_layers", 1, in: mtpDict)),
            mtpRopeTheta: floatVal("rope_theta", ropeParams.ropeTheta, in: mtpDict),
            rmsNormEps: floatVal("rms_norm_eps", 1e-6),
            bosTokenId: intVal("bos_token_id", 248_044),
            eosTokenIds: eosIds,
            defaultQuant: defaultQuant,
            layerQuantOverrides: overrides
        )
        try cfg.validate()
        return cfg
    }

    /// Strict sanity checks against crafted/corrupted config.json values (prevents div-by-zero, OOM, and GPU OOB).
    public func validate() throws {
        func check(_ cond: Bool, _ msg: String) throws {
            if !cond { throw Q4MetalError.invalidModel("Invalid config.json: \(msg)") }
        }
        try check((1...1_000_000).contains(vocabSize), "vocab_size out of range: \(vocabSize)")
        try check((64...32768).contains(hiddenSize) && hiddenSize % 64 == 0, "hidden_size must be a multiple of 64: \(hiddenSize)")
        try check((1...256).contains(numHiddenLayers) && layerTypes.count == numHiddenLayers, "num_hidden_layers invalid: \(numHiddenLayers)")
        try check((1...16).contains(hcCount), "hc_count out of range: \(hcCount)")
        try check((64...4096).contains(hcLowrank) && hcLowrank % 64 == 0, "hc_lowrank invalid: \(hcLowrank)")
        try check((1...256).contains(numAttentionHeads) && (1...256).contains(numKeyValueHeads) && numAttentionHeads % numKeyValueHeads == 0, "invalid GQA head counts")
        try check(headDim == 64 || headDim == 128 || headDim == 256, "unsupported head_dim: \(headDim)")
        try check(rotaryDim > 0 && rotaryDim <= headDim && rotaryDim % 2 == 0, "invalid rotary_dim: \(rotaryDim)")
        try check((1...128).contains(linearNumKeyHeads) && (1...256).contains(linearNumValueHeads) && linearNumValueHeads % linearNumKeyHeads == 0, "invalid GDN head counts")
        try check(linearKeyHeadDim == 64 || linearKeyHeadDim == 128, "unsupported linear_key_head_dim: \(linearKeyHeadDim)")
        try check(linearValueHeadDim == linearKeyHeadDim, "linear_value_head_dim must match linear_key_head_dim")
        try check(linearConvKernelDim == 4, "unsupported linear_conv_kernel_dim: \(linearConvKernelDim)")
        // Must match Metal shader fixed register arrays in moe_router_topk (vals[8]*32=256, sel[8]=8)
        try check((1...256).contains(numExperts), "num_experts out of range (max 256): \(numExperts)")
        try check((1...min(8, numExperts)).contains(numExpertsPerTok), "num_experts_per_tok out of range (max 8): \(numExpertsPerTok)")
        try check((64...16384).contains(moeIntermediateSize) && moeIntermediateSize % 64 == 0, "moe_intermediate_size invalid")
        try check((64...16384).contains(sharedExpertIntermediateSize) && sharedExpertIntermediateSize % 64 == 0, "shared_expert_intermediate_size invalid")
        try check((1...64).contains(indexerNHeads) && indexerKVHeads == 1, "invalid indexer head counts")
        try check((1...16).contains(indexerCompressRatio), "indexer_compress_ratio out of range")
        try check(indexerHeadDim == 64 || indexerHeadDim == 128, "unsupported indexer_head_dim")
        try check((1...65536).contains(indexerBudget) && indexerBudget % indexerCompressRatio == 0, "indexer_budget invalid")
        try check((1...1024).contains(splitNgramParts), "split_ngram_parts out of range")
        // Must match causal_conv1d_silu hist[12] ((pleConvKernelSize - 1) * ngramSize <= 12 -> ngramSize <= 4)
        try check(ngramSize >= 2 && ngramSize <= 4 && headsPerNgram >= 1 && headsPerNgram <= 32, "invalid ngram config")
        try check((1...32768).contains(pleEmbedDim) && pleEmbedDim % ngramHeads == 0 && (pleEmbedDim / ngramHeads) % 64 == 0, "invalid ple_embed_dim")
        try check(pleConvKernelSize == 4, "unsupported ple_conv_kernel_size")
        try check(ngramVocabSizeBase > 0 && makeNgramVocabDivisibleBy > 0, "invalid ngram vocab parameters")
        try check((0...16).contains(mtpNumHiddenLayers), "mtp_num_hidden_layers out of range")
        try check(ropeParams.ropeTheta > 0 && ropeParams.ropeTheta.isFinite && mtpRopeTheta > 0 && mtpRopeTheta.isFinite, "invalid rope_theta")
        try check(rmsNormEps > 0 && rmsNormEps.isFinite, "invalid rms_norm_eps")
        for spec in [defaultQuant] + Array(layerQuantOverrides.values) {
            try check(spec.bits == 4 || spec.bits == 6 || spec.bits == 8, "unsupported quantization bits: \(spec.bits)")
            try check(spec.groupSize == 64, "unsupported quantization group_size: \(spec.groupSize)")
        }
    }
}
