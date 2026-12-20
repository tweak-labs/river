import Foundation

/// OpenAI-style function call returned by river. Clients execute the tool; river only speaks the protocol.
public struct ChatToolCall: Codable, Sendable {
    public let id: String
    public let name: String
    /// JSON object encoded as a string, matching the OpenAI `function.arguments` field.
    public let argumentsJSON: String

    public init(id: String, name: String, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

/// One OpenAI `tools[]` entry, already normalized to `{type:function,function:{...}}`.
public struct ChatTool: Sendable {
    public let name: String
    public let jsonLine: String
    public let parameterTypes: [String: String]

    public init(name: String, jsonLine: String, parameterTypes: [String: String]) {
        self.name = name
        self.jsonLine = jsonLine
        self.parameterTypes = parameterTypes
    }
}

public enum ToolCallingError: Error {
    case badRequest(String)
}

/// Parsed assistant turn after stripping Qwen `<tool_call>` markup.
public struct ParsedAssistantTurn: Sendable {
    public let content: String
    public let toolCalls: [ChatToolCall]

    public init(content: String, toolCalls: [ChatToolCall]) {
        self.content = content
        self.toolCalls = toolCalls
    }
}

/// Holds back a possible `<tool_call>` prefix so streaming clients never see raw tool XML.
public struct ToolCallStreamGate: Sendable {
    public private(set) var rawContent = ""
    private var pending = ""
    private var capturing = false
    private static let marker = "<tool_call>"

    public init() {}

    public mutating func push(_ text: String) -> String {
        guard !text.isEmpty else { return "" }
        rawContent += text
        if capturing { return "" }
        pending += text
        if let range = pending.range(of: Self.marker) {
            let visible = String(pending[..<range.lowerBound])
            pending = String(pending[range.lowerBound...])
            capturing = true
            return visible
        }
        let keep = Self.holdbackCount(pending, marker: Self.marker)
        if keep == pending.count { return "" }
        let visible = String(pending.dropLast(keep))
        pending = String(pending.suffix(keep))
        return visible
    }

    /// Remaining visible text that was held back because it might have started a tool call.
    public mutating func finishVisible() -> String {
        if capturing { return "" }
        let tail = pending
        pending = ""
        return tail
    }

    private static func holdbackCount(_ text: String, marker: String) -> Int {
        let maxKeep = min(text.count, marker.count - 1)
        if maxKeep <= 0 { return 0 }
        for n in stride(from: maxKeep, through: 1, by: -1) {
            if marker.hasPrefix(String(text.suffix(n))) { return n }
        }
        return 0
    }
}

public enum ToolCalling {
    public static let maxTools = 64
    public static let maxToolCalls = 16
    public static let maxNameLength = 128

    public static func parseRequest(json: [String: Any]) throws -> (tools: [ChatTool], enabled: Bool) {
        let tools = try parseTools(json["tools"])
        let choice = try parseToolChoice(json["tool_choice"])
        switch choice {
        case .auto:
            return (tools, !tools.isEmpty)
        case .none:
            return (tools, false)
        }
    }

    public static func parseChatMessage(_ raw: [String: Any], allowedRoles: Set<String>) throws -> ChatMessage {
        guard let role = raw["role"] as? String, allowedRoles.contains(role) else {
            throw ToolCallingError.badRequest("Invalid message role")
        }
        let textContent = try parseContent(raw["content"])
        let reasoning = (raw["reasoning_content"] as? String) ?? (raw["reasoning"] as? String)
        let toolCallId = raw["tool_call_id"] as? String
        let toolCalls = try parseAssistantToolCalls(raw["tool_calls"])
        return ChatMessage(
            role: role,
            content: textContent,
            toolCalls: toolCalls,
            toolCallId: toolCallId,
            reasoningContent: reasoning
        )
    }

    /// Reorder contiguous `tool` messages to match the preceding assistant `tool_calls` ids when every id resolves.
    public static func reorderToolResults(_ messages: [ChatMessage]) -> [ChatMessage] {
        var out: [ChatMessage] = []
        var pending: [ChatMessage] = []
        var callIds: [String] = []

        func flushPending() {
            if pending.isEmpty { return }
            var unresolved = false
            var ranked: [(Int, ChatMessage)] = []
            for msg in pending {
                guard let cid = msg.toolCallId, let pos = callIds.firstIndex(of: cid) else {
                    unresolved = true
                    break
                }
                ranked.append((pos, msg))
            }
            if unresolved {
                out.append(contentsOf: pending)
            } else {
                out.append(contentsOf: ranked.sorted { $0.0 < $1.0 }.map(\.1))
            }
            pending.removeAll(keepingCapacity: true)
        }

        for msg in messages {
            if msg.role == "tool" {
                pending.append(msg)
            } else {
                flushPending()
                if msg.role == "assistant" {
                    callIds = msg.toolCalls.map(\.id)
                }
                out.append(msg)
            }
        }
        flushPending()
        return out
    }

    public static func toolsPromptPrefix() -> String {
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    }

    public static func toolsPromptSuffix() -> String {
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    }

    public static func encodeHistoryToolCalls(_ calls: [ChatToolCall], tokenizer: Qwen4Tokenizer) -> [Int32] {
        var ids: [Int32] = []
        for call in calls.prefix(maxToolCalls) {
            let name = sanitizeName(call.name)
            guard !name.isEmpty else { continue }
            ids.append(tokenizer.toolCallStartId)
            var body = "\n<function=\(name)>\n"
            if let args = parseJSONObject(call.argumentsJSON) {
                for (argName, argValue) in args {
                    let key = sanitizeName(argName)
                    guard !key.isEmpty else { continue }
                    body += "<parameter=\(key)>\n"
                    body += renderParameterValue(argValue)
                    body += "\n</parameter>\n"
                }
            }
            body += "</function>\n"
            ids.append(contentsOf: tokenizer.encode(body, allowSpecial: false))
            ids.append(tokenizer.toolCallEndId)
        }
        return ids
    }

    public static func parseAssistantOutput(_ text: String, tools: [ChatTool]) -> ParsedAssistantTurn {
        let typesByTool = Dictionary(uniqueKeysWithValues: tools.map { ($0.name, $0.parameterTypes) })
        var toolCalls: [ChatToolCall] = []
        var content = ""
        var cursor = text.startIndex
        let startTag = "<tool_call>"
        let endTag = "</tool_call>"

        while let start = text.range(of: startTag, range: cursor..<text.endIndex) {
            content += text[cursor..<start.lowerBound]
            let afterStart = start.upperBound
            let end = text.range(of: endTag, range: afterStart..<text.endIndex)
            let innerEnd = end?.lowerBound ?? text.endIndex
            let inner = String(text[afterStart..<innerEnd])
            if let call = parseOneToolCall(inner, typesByTool: typesByTool) {
                toolCalls.append(call)
                if toolCalls.count >= maxToolCalls { break }
            } else {
                content += text[start.lowerBound..<innerEnd]
                if end != nil { content += endTag }
            }
            cursor = end?.upperBound ?? text.endIndex
            if end == nil { break }
        }
        if cursor < text.endIndex {
            content += text[cursor...]
        }
        return ParsedAssistantTurn(content: content.trimmingCharacters(in: .whitespacesAndNewlines), toolCalls: toolCalls)
    }

    public static func openAIToolCallsJSON(_ calls: [ChatToolCall], includeIndex: Bool) -> [[String: Any]] {
        calls.enumerated().map { idx, call in
            var obj: [String: Any] = [
                "id": call.id,
                "type": "function",
                "function": [
                    "name": call.name,
                    "arguments": call.argumentsJSON
                ]
            ]
            if includeIndex { obj["index"] = idx }
            return obj
        }
    }

    // MARK: - Request parsing

    private enum ToolChoice {
        case auto
        case none
    }

    private static func parseTools(_ raw: Any?) throws -> [ChatTool] {
        guard let raw else { return [] }
        guard let arr = raw as? [Any] else {
            throw ToolCallingError.badRequest("tools must be an array")
        }
        if arr.count > maxTools {
            throw ToolCallingError.badRequest("Too many tools (max \(maxTools))")
        }
        var tools: [ChatTool] = []
        tools.reserveCapacity(arr.count)
        for item in arr {
            guard let dict = item as? [String: Any] else {
                throw ToolCallingError.badRequest("Each tool must be an object")
            }
            let function: [String: Any]
            if let fn = dict["function"] as? [String: Any] {
                function = fn
            } else if dict["name"] is String {
                function = dict
            } else {
                throw ToolCallingError.badRequest("Each tool needs a function schema")
            }
            guard let name = function["name"] as? String else {
                throw ToolCallingError.badRequest("Tool function name is required")
            }
            let safeName = sanitizeName(name)
            guard !safeName.isEmpty, safeName.count <= maxNameLength else {
                throw ToolCallingError.badRequest("Invalid tool function name")
            }
            var normalizedFn = function
            normalizedFn["name"] = safeName
            let wrapped: [String: Any] = ["type": "function", "function": normalizedFn]
            guard JSONSerialization.isValidJSONObject(wrapped),
                  let data = try? JSONSerialization.data(withJSONObject: wrapped, options: [.sortedKeys]),
                  let line = String(data: data, encoding: .utf8) else {
                throw ToolCallingError.badRequest("Tool schema is not valid JSON")
            }
            tools.append(ChatTool(name: safeName, jsonLine: line, parameterTypes: parameterTypes(from: function)))
        }
        return tools
    }

    private static func parseToolChoice(_ raw: Any?) throws -> ToolChoice {
        guard let raw else { return .auto }
        if let s = raw as? String {
            switch s {
            case "auto": return .auto
            case "none": return .none
            case "required":
                throw ToolCallingError.badRequest("tool_choice required is not supported; use auto or none")
            default:
                throw ToolCallingError.badRequest("tool_choice must be auto or none")
            }
        }
        throw ToolCallingError.badRequest("tool_choice must be auto or none")
    }

    private static func parseContent(_ raw: Any?) throws -> String {
        if raw == nil || raw is NSNull { return "" }
        if let str = raw as? String { return str }
        if let parts = raw as? [[String: Any]] {
            return parts.compactMap { part -> String? in
                guard (part["type"] as? String) == "text" else { return nil }
                return part["text"] as? String
            }.joined()
        }
        throw ToolCallingError.badRequest("Invalid message content")
    }

    private static func parseAssistantToolCalls(_ raw: Any?) throws -> [ChatToolCall] {
        guard let raw else { return [] }
        if raw is NSNull { return [] }
        guard let arr = raw as? [Any] else {
            throw ToolCallingError.badRequest("tool_calls must be an array")
        }
        if arr.count > maxToolCalls {
            throw ToolCallingError.badRequest("Too many tool_calls (max \(maxToolCalls))")
        }
        var calls: [ChatToolCall] = []
        for item in arr {
            guard let dict = item as? [String: Any] else {
                throw ToolCallingError.badRequest("Each tool_call must be an object")
            }
            let fn = dict["function"] as? [String: Any]
            let name = (fn?["name"] as? String) ?? (dict["name"] as? String) ?? ""
            let safeName = sanitizeName(name)
            guard !safeName.isEmpty else {
                throw ToolCallingError.badRequest("tool_call function name is required")
            }
            let argsValue = fn?["arguments"] ?? dict["arguments"]
            let argumentsJSON = try normalizeArguments(argsValue)
            let id = (dict["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? newCallId()
            calls.append(ChatToolCall(id: id, name: safeName, argumentsJSON: argumentsJSON))
        }
        return calls
    }

    private static func normalizeArguments(_ raw: Any?) throws -> String {
        if raw == nil || raw is NSNull { return "{}" }
        if let s = raw as? String {
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { return "{}" }
            if parseJSONObject(trimmed) != nil { return trimmed }
            throw ToolCallingError.badRequest("tool_call arguments must be a JSON object")
        }
        if let dict = raw as? [String: Any] {
            guard JSONSerialization.isValidJSONObject(dict),
                  let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]),
                  let s = String(data: data, encoding: .utf8) else {
                throw ToolCallingError.badRequest("tool_call arguments must be a JSON object")
            }
            return s
        }
        throw ToolCallingError.badRequest("tool_call arguments must be a JSON object")
    }

    // MARK: - Output parsing

    private static func parseOneToolCall(_ inner: String, typesByTool: [String: [String: String]]) -> ChatToolCall? {
        let trimmed = inner.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("{") {
            return parseJSONToolCall(trimmed)
        }
        return parseXMLToolCall(trimmed, typesByTool: typesByTool)
    }

    private static func parseJSONToolCall(_ inner: String) -> ChatToolCall? {
        guard let obj = parseJSONObject(inner) else { return nil }
        let fn = obj["function"] as? [String: Any]
        let name = sanitizeName((fn?["name"] as? String) ?? (obj["name"] as? String) ?? "")
        guard !name.isEmpty else { return nil }
        let args = fn?["arguments"] ?? obj["arguments"] ?? [:]
        let argumentsJSON: String
        if let s = args as? String, parseJSONObject(s) != nil {
            argumentsJSON = s
        } else if let dict = args as? [String: Any],
                  JSONSerialization.isValidJSONObject(dict),
                  let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]),
                  let s = String(data: data, encoding: .utf8) {
            argumentsJSON = s
        } else {
            argumentsJSON = "{}"
        }
        return ChatToolCall(id: newCallId(), name: name, argumentsJSON: argumentsJSON)
    }

    private static func parseXMLToolCall(_ inner: String, typesByTool: [String: [String: String]]) -> ChatToolCall? {
        guard let fnStart = inner.range(of: "<function=") else { return nil }
        let afterName = inner[fnStart.upperBound...]
        guard let nameEnd = afterName.firstIndex(of: ">") else { return nil }
        let name = sanitizeName(String(afterName[..<nameEnd]))
        guard !name.isEmpty else { return nil }
        let bodyStart = afterName.index(after: nameEnd)
        let body: Substring
        if let fnEnd = inner.range(of: "</function>", range: bodyStart..<inner.endIndex) {
            body = inner[bodyStart..<fnEnd.lowerBound]
        } else {
            body = inner[bodyStart...]
        }
        let types = typesByTool[name] ?? [:]
        var args: [String: Any] = [:]
        var search = body.startIndex
        while let pStart = body.range(of: "<parameter=", range: search..<body.endIndex) {
            let after = body[pStart.upperBound...]
            guard let keyEnd = after.firstIndex(of: ">") else { break }
            let key = sanitizeName(String(after[..<keyEnd]))
            let valueStart = after.index(after: keyEnd)
            let valueEnd: Substring.Index
            let nextSearch: Substring.Index
            if let pEnd = body.range(of: "</parameter>", range: valueStart..<body.endIndex) {
                valueEnd = pEnd.lowerBound
                nextSearch = pEnd.upperBound
            } else {
                valueEnd = body.endIndex
                nextSearch = body.endIndex
            }
            if !key.isEmpty {
                let rawValue = stripEnclosingNewlines(String(body[valueStart..<valueEnd]))
                args[key] = coerceParameter(rawValue, type: types[key])
            }
            search = nextSearch
        }
        let argumentsJSON: String
        if JSONSerialization.isValidJSONObject(args),
           let data = try? JSONSerialization.data(withJSONObject: args, options: [.sortedKeys]),
           let s = String(data: data, encoding: .utf8) {
            argumentsJSON = s
        } else {
            argumentsJSON = "{}"
        }
        return ChatToolCall(id: newCallId(), name: name, argumentsJSON: argumentsJSON)
    }

    private static func coerceParameter(_ raw: String, type: String?) -> Any {
        if type == "string" { return raw }
        if let data = raw.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) {
            if obj is NSNull { return NSNull() }
            return obj
        }
        return raw
    }

    private static func renderParameterValue(_ value: Any) -> String {
        if let s = value as? String { return s }
        if value is NSNull { return "null" }
        if JSONSerialization.isValidJSONObject(value) || value is NSNumber {
            if let data = try? JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed, .sortedKeys]),
               let s = String(data: data, encoding: .utf8) {
                return s
            }
        }
        return String(describing: value)
    }

    private static func parameterTypes(from function: [String: Any]) -> [String: String] {
        guard let params = function["parameters"] as? [String: Any],
              let props = params["properties"] as? [String: Any] else { return [:] }
        var types: [String: String] = [:]
        for (key, val) in props {
            guard let schema = val as? [String: Any] else { continue }
            if let t = schema["type"] as? String {
                types[key] = t
            } else if let arr = schema["type"] as? [String], let t = arr.first(where: { $0 != "null" }) {
                types[key] = t
            }
        }
        return types
    }

    private static func parseJSONObject(_ text: String) -> [String: Any]? {
        guard let data = text.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return obj
    }

    private static func sanitizeName(_ name: String) -> String {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "" }
        if trimmed.contains(where: { $0 == "<" || $0 == ">" || $0 == "\n" || $0 == "\r" }) { return "" }
        return trimmed
    }

    private static func stripEnclosingNewlines(_ value: String) -> String {
        var s = value
        if s.hasPrefix("\r\n") { s.removeFirst(2) }
        else if s.hasPrefix("\n") { s.removeFirst() }
        if s.hasSuffix("\r\n") { s.removeLast(2) }
        else if s.hasSuffix("\n") { s.removeLast() }
        return s
    }

    private static func newCallId() -> String {
        "call_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24)
    }
}
