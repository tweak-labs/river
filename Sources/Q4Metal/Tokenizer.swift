import Foundation

/// Per-request thread-safe UTF-8 stream decoder (allows concurrent requests to share one immutable Qwen4Tokenizer!).
public struct StreamingUTF8Decoder: Sendable {
    private var pending: Data = Data()

    public init() {}

    public mutating func decode(_ token: Int32, using tokenizer: Qwen4Tokenizer, skipSpecial: Bool = false) -> String {
        if skipSpecial, tokenizer.idToSpecial[token] != nil { return "" }
        if let sp = tokenizer.idToSpecial[token] {
            let flushed = flush()
            return flushed + sp
        }
        guard let d = tokenizer.decoder[token] else { return "" }
        pending.append(d)

        var validLen = pending.count
        while validLen > 0 {
            let slice = pending.prefix(validLen)
            if let str = String(data: slice, encoding: .utf8) {
                pending.removeFirst(validLen)
                return str
            }
            if pending.count - validLen >= 4 {
                let fallback = String(decoding: pending, as: UTF8.self)
                pending.removeAll(keepingCapacity: true)
                return fallback
            }
            validLen -= 1
        }
        return ""
    }

    public mutating func flush() -> String {
        guard !pending.isEmpty else { return "" }
        let s = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: true)
        return s
    }
}

public struct ChatMessage: Codable, Sendable {
    public let role: String
    public let content: String
    public let toolCalls: [ChatToolCall]
    public let toolCallId: String?
    public let reasoningContent: String?

    public init(
        role: String,
        content: String,
        toolCalls: [ChatToolCall] = [],
        toolCallId: String? = nil,
        reasoningContent: String? = nil
    ) {
        self.role = role
        self.content = content
        self.toolCalls = toolCalls
        self.toolCallId = toolCallId
        self.reasoningContent = reasoningContent
    }

    enum CodingKeys: String, CodingKey {
        case role, content
        case toolCalls = "tool_calls"
        case toolCallId = "tool_call_id"
        case reasoningContent = "reasoning_content"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        role = try c.decode(String.self, forKey: .role)
        content = try c.decodeIfPresent(String.self, forKey: .content) ?? ""
        toolCalls = try c.decodeIfPresent([ChatToolCall].self, forKey: .toolCalls) ?? []
        toolCallId = try c.decodeIfPresent(String.self, forKey: .toolCallId)
        reasoningContent = try c.decodeIfPresent(String.self, forKey: .reasoningContent)
    }
}

/// Zero-dependency pure-Swift Qwen4 Byte-Level BPE Tokenizer supporting `tiktoken.model` + `tokenizer_config.json`
/// (and fallback to `tokenizer-compat/tokenizer.json`).
public final class Qwen4Tokenizer: @unchecked Sendable {
    public let encoder: [Data: Int32]
    public let decoder: [Int32: Data]
    public let specialToId: [String: Int32]
    public let idToSpecial: [Int32: String]
    public let eosTokenIds: Set<Int32>
    public let imStartId: Int32
    public let imEndId: Int32
    public let thinkStartId: Int32
    public let thinkEndId: Int32
    public let toolCallStartId: Int32
    public let toolCallEndId: Int32
    private let pretokenizeRegex: NSRegularExpression
    private let specialRegex: NSRegularExpression?
    private var utf8Pending: Data = Data()

    public init(directory: URL) throws {
        let tiktokenURL = directory.appendingPathComponent("tiktoken.model")
        let tokConfigURL = directory.appendingPathComponent("tokenizer_config.json")
        let compatTokJSON = directory.appendingPathComponent("tokenizer-compat/tokenizer.json")
        let rootTokJSON = directory.appendingPathComponent("tokenizer.json")

        var enc: [Data: Int32] = [:]
        var dec: [Int32: Data] = [:]
        var specToId: [String: Int32] = [:]
        var idToSpec: [Int32: String] = [:]
        var pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

        let maxTokFileBytes = 64 * 1024 * 1024 // 64 MB cap against crafted oversized tokenizer files
        func readBounded(_ url: URL) throws -> Data {
            let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
            let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
            guard size > 0 && size <= maxTokFileBytes else {
                throw Q4MetalError.invalidModel("Tokenizer file \(url.lastPathComponent) size (\(size)) exceeds 64 MB limit")
            }
            return try Data(contentsOf: url)
        }

        // 1. Parse tokenizer_config.json for added/special tokens and pretokenize regex
        if FileManager.default.fileExists(atPath: tokConfigURL.path),
           let cfgData = try? readBounded(tokConfigURL),
           let cfg = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any] {
            if let rx = cfg["pretokenize_regex"] as? String, !rx.isEmpty, rx.count <= 512 {
                pattern = rx
            }
            if let added = cfg["added_tokens_decoder"] as? [String: Any] {
                for (idStr, val) in added {
                    if let id = Int32(idStr), id >= 0,
                       let info = val as? [String: Any],
                       let content = info["content"] as? String {
                        specToId[content] = id
                        idToSpec[id] = content
                        if let d = content.data(using: .utf8) {
                            dec[id] = d
                        }
                    }
                }
            }
        }

        // 2. Load base BPE ranks from tiktoken.model (preferred) or tokenizer.json
        if FileManager.default.fileExists(atPath: tiktokenURL.path) {
            let rawData = try readBounded(tiktokenURL)
            enc.reserveCapacity(250_000)
            dec.reserveCapacity(250_000)
            // Split raw UTF-8 bytes by '\n' (0x0A) so Windows '\r\n' line endings split cleanly & fast
            for rawLine in rawData.split(separator: 0x0A, omittingEmptySubsequences: true) {
                var lineSlice = rawLine
                if lineSlice.last == 0x0D { lineSlice = lineSlice.dropLast() }
                guard let spaceIdx = lineSlice.firstIndex(of: 0x20) else { continue }
                let b64Data = Data(lineSlice[..<spaceIdx])
                let rankStr = String(decoding: lineSlice[lineSlice.index(after: spaceIdx)...], as: UTF8.self)
                if let rank = Int32(rankStr), rank >= 0, let bytes = Data(base64Encoded: b64Data) {
                    enc[bytes] = rank
                    dec[rank] = bytes
                }
            }
        } else {
            let jsonURL = FileManager.default.fileExists(atPath: rootTokJSON.path) ? rootTokJSON : compatTokJSON
            guard FileManager.default.fileExists(atPath: jsonURL.path) else {
                throw Q4MetalError.invalidModel("Neither tiktoken.model nor tokenizer.json found in \(directory.lastPathComponent)")
            }
            let data = try readBounded(jsonURL)
            guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let model = root["model"] as? [String: Any],
                  let vocab = model["vocab"] as? [String: Int] else {
                throw Q4MetalError.invalidModel("Malformed tokenizer.json")
            }
            let byteMap = Self.gpt2UnicodeToByte()
            enc.reserveCapacity(vocab.count)
            dec.reserveCapacity(vocab.count)
            for (tokStr, idInt) in vocab where idInt >= 0 && idInt <= Int(Int32.max) {
                let id = Int32(idInt)
                var raw = Data()
                raw.reserveCapacity(tokStr.count)
                for scalar in tokStr.unicodeScalars {
                    if let b = byteMap[scalar] {
                        raw.append(b)
                    } else {
                        raw.append(contentsOf: String(scalar).utf8)
                    }
                }
                enc[raw] = id
                dec[id] = raw
            }
            if let addedList = root["added_tokens"] as? [[String: Any]] {
                for item in addedList {
                    if let idInt = item["id"] as? Int, idInt >= 0 && idInt <= Int(Int32.max),
                       let content = item["content"] as? String {
                        let id = Int32(idInt)
                        specToId[content] = id
                        idToSpec[id] = content
                        if let d = content.data(using: .utf8) { dec[id] = d }
                    }
                }
            }
        }

        self.encoder = enc
        self.decoder = dec
        self.specialToId = specToId
        self.idToSpecial = idToSpec
        self.imStartId = specToId["<|im_start|>"] ?? 248_045
        self.imEndId = specToId["<|im_end|>"] ?? 248_046
        self.thinkStartId = specToId["<think>"] ?? 248_068
        self.thinkEndId = specToId["</think>"] ?? 248_069
        self.toolCallStartId = specToId["<tool_call>"] ?? 248_058
        self.toolCallEndId = specToId["</tool_call>"] ?? 248_059
        self.eosTokenIds = Set([
            specToId["<|im_end|>"] ?? 248_046,
            specToId["<|endoftext|>"] ?? 248_044
        ])

        self.pretokenizeRegex = try NSRegularExpression(pattern: pattern, options: [])

        if !specToId.isEmpty {
            let escaped = specToId.keys.sorted { $0.count > $1.count }.map { NSRegularExpression.escapedPattern(for: $0) }
            self.specialRegex = try? NSRegularExpression(pattern: escaped.joined(separator: "|"), options: [])
        } else {
            self.specialRegex = nil
        }
    }

    /// Creates a minimal synthetic tokenizer for unit testing without model files on disk.
    public init(syntheticVocab: [String]) {
        var enc: [Data: Int32] = [:]
        var dec: [Int32: Data] = [:]
        for b in 0..<256 {
            let d = Data([UInt8(b)])
            enc[d] = Int32(b)
            dec[Int32(b)] = d
        }
        var nextId: Int32 = 256
        for s in syntheticVocab {
            let d = Data(s.utf8)
            if enc[d] == nil {
                enc[d] = nextId
                dec[nextId] = d
                nextId += 1
            }
        }
        self.encoder = enc
        self.decoder = dec
        let specToId: [String: Int32] = [
            "<|endoftext|>": 500, "<|im_start|>": 501, "<|im_end|>": 502,
            "<think>": 503, "</think>": 504, "<tool_call>": 505, "</tool_call>": 506
        ]
        var idToSpec: [Int32: String] = [:]
        for (s, id) in specToId {
            idToSpec[id] = s
            dec[id] = Data(s.utf8)
        }
        self.specialToId = specToId
        self.idToSpecial = idToSpec
        self.imStartId = 501
        self.imEndId = 502
        self.thinkStartId = 503
        self.thinkEndId = 504
        self.toolCallStartId = 505
        self.toolCallEndId = 506
        self.eosTokenIds = [500, 502]
        self.pretokenizeRegex = try! NSRegularExpression(pattern: #"\S+|\s+"#, options: [])
        let escaped = specToId.keys.sorted { $0.count > $1.count }.map { NSRegularExpression.escapedPattern(for: $0) }
        self.specialRegex = try? NSRegularExpression(pattern: escaped.joined(separator: "|"), options: [])
    }

    // MARK: - Byte-Pair Encoding

    public func encode(_ text: String, allowSpecial: Bool = false) -> [Int32] {
        guard !text.isEmpty else { return [] }
        if !allowSpecial || specialRegex == nil {
            return encodeOrdinary(text)
        }

        var result: [Int32] = []
        let ns = text as NSString
        let matches = specialRegex!.matches(in: text, range: NSRange(location: 0, length: ns.length))
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let slice = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                result.append(contentsOf: encodeOrdinary(slice))
            }
            let spStr = ns.substring(with: m.range)
            if let sid = specialToId[spStr] {
                result.append(sid)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            result.append(contentsOf: encodeOrdinary(ns.substring(from: cursor)))
        }
        return result
    }

    private func encodeOrdinary(_ text: String) -> [Int32] {
        var ids: [Int32] = []
        let ns = text as NSString
        let matches = pretokenizeRegex.matches(in: text, range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let piece = ns.substring(with: m.range)
            let bytes = Data(piece.utf8)
            if let direct = encoder[bytes] {
                ids.append(direct)
            } else {
                ids.append(contentsOf: bpeMerge(bytes))
            }
        }
        return ids
    }

    private func bpeMerge(_ piece: Data) -> [Int32] {
        let n = piece.count
        if n == 0 { return [] }
        if n == 1 {
            if let id = encoder[piece] { return [id] }
            return []
        }

        // Cap single-piece BPE merge length to prevent O(n^2) CPU DoS on adversarial unbroken strings
        let maxChunkBytes = 256
        if n > maxChunkBytes {
            var allOut: [Int32] = []
            var pos = 0
            while pos < n {
                let end = min(pos + maxChunkBytes, n)
                allOut.append(contentsOf: bpeMerge(piece.subdata(in: pos..<end)))
                pos = end
            }
            return allOut
        }

        // Standard tiktoken rank-ordered BPE merge
        var parts: [(start: Int, end: Int)] = (0..<n).map { ($0, $0 + 1) }

        while parts.count > 1 {
            var bestRank = Int32.max
            var bestIdx = -1
            for i in 0..<(parts.count - 1) {
                let sub = piece.subdata(in: parts[i].start..<parts[i + 1].end)
                if let r = encoder[sub], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            parts[bestIdx] = (parts[bestIdx].start, parts[bestIdx + 1].end)
            parts.remove(at: bestIdx + 1)
        }

        var out: [Int32] = []
        out.reserveCapacity(parts.count)
        for p in parts {
            let sub = piece.subdata(in: p.start..<p.end)
            if let id = encoder[sub] {
                out.append(id)
            }
        }
        return out
    }

    // MARK: - Decoding (with Streaming UTF-8 Reassembly)

    public func decode(_ tokens: [Int32], skipSpecial: Bool = false) -> String {
        var bytes = Data()
        for t in tokens {
            if skipSpecial, idToSpecial[t] != nil { continue }
            if let d = decoder[t] {
                bytes.append(d)
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Decodes a single streamed token, buffering incomplete multi-byte UTF-8 sequences until complete.
    public func decodeStreaming(_ token: Int32, skipSpecial: Bool = false) -> String {
        if skipSpecial, idToSpecial[token] != nil { return "" }
        if let sp = idToSpecial[token] {
            let flushed = flushPendingUTF8()
            return flushed + sp
        }
        guard let d = decoder[token] else { return "" }
        utf8Pending.append(d)

        // Emit longest valid UTF-8 prefix
        var validLen = utf8Pending.count
        while validLen > 0 {
            let slice = utf8Pending.prefix(validLen)
            if let str = String(data: slice, encoding: .utf8) {
                utf8Pending.removeFirst(validLen)
                return str
            }
            // Only wait if tail looks like an incomplete multi-byte UTF-8 sequence (<= 3 trailing bytes)
            if utf8Pending.count - validLen >= 4 {
                let fallback = String(decoding: utf8Pending, as: UTF8.self)
                utf8Pending.removeAll(keepingCapacity: true)
                return fallback
            }
            validLen -= 1
        }
        return ""
    }

    public func flushPendingUTF8() -> String {
        guard !utf8Pending.isEmpty else { return "" }
        let s = String(decoding: utf8Pending, as: UTF8.self)
        utf8Pending.removeAll(keepingCapacity: true)
        return s
    }

    public func resetStreamState() {
        utf8Pending.removeAll(keepingCapacity: true)
    }

    // MARK: - Exact Qwen4 Chat Template (Anti-Injection: Message Text Tokenized with allowSpecial=false!)

    public func encodeChatPrompt(
        messages: [ChatMessage],
        reasoningEffort: String = "xhigh",
        addGenerationPrompt: Bool = true,
        tools: [ChatTool] = []
    ) -> [Int32] {
        var ids: [Int32] = []
        let nl = encodeOrdinary("\n")

        let allowedRoles: Set<String> = ["system", "user", "assistant", "tool"]
        let safeEffort: String = ["xhigh", "high", "low", "off"].contains(reasoningEffort) ? reasoningEffort : "xhigh"
        let ordered = ToolCalling.reorderToolResults(messages)

        // Qwen4 always opens with Reasoning Effort system block
        ids.append(imStartId)
        ids.append(contentsOf: encodeOrdinary("system\nReasoning effort is set to \(safeEffort)."))
        if !tools.isEmpty {
            ids.append(contentsOf: encodeOrdinary("\n\n"))
            ids.append(contentsOf: encodeOrdinary(ToolCalling.toolsPromptPrefix()))
            for tool in tools {
                ids.append(contentsOf: encode(tool.jsonLine, allowSpecial: false))
                ids.append(contentsOf: nl)
            }
            // Trusted template text: the example <tool_call> tags must be real special tokens.
            ids.append(contentsOf: encode(ToolCalling.toolsPromptSuffix(), allowSpecial: true))
        }
        ids.append(imEndId)
        ids.append(contentsOf: nl)

        for msg in ordered {
            let mapped = (msg.role == "developer") ? "system" : msg.role
            let role = allowedRoles.contains(mapped) ? mapped : "user"
            ids.append(imStartId)
            ids.append(contentsOf: encodeOrdinary("\(role)\n"))
            if role == "assistant" {
                ids.append(thinkStartId)
                if let reasoning = msg.reasoningContent, !reasoning.isEmpty {
                    ids.append(contentsOf: encode(reasoning, allowSpecial: false))
                }
                ids.append(thinkEndId)
                ids.append(contentsOf: encode(msg.content, allowSpecial: false))
                if !msg.toolCalls.isEmpty {
                    ids.append(contentsOf: ToolCalling.encodeHistoryToolCalls(msg.toolCalls, tokenizer: self))
                }
            } else if role == "tool" {
                ids.append(contentsOf: encode(msg.content, allowSpecial: false))
                ids.append(contentsOf: nl)
            } else {
                ids.append(contentsOf: encode(msg.content, allowSpecial: false))
            }
            ids.append(imEndId)
            ids.append(contentsOf: nl)
        }

        if addGenerationPrompt {
            ids.append(imStartId)
            ids.append(contentsOf: encodeOrdinary("assistant\n"))
            ids.append(thinkStartId)
            if safeEffort == "off" {
                ids.append(thinkEndId)
            }
        }
        return ids
    }

    private static func gpt2UnicodeToByte() -> [UnicodeScalar: UInt8] {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var map: [UnicodeScalar: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            if let sc = UnicodeScalar(c) {
                map[sc] = UInt8(b)
            }
        }
        return map
    }
}
