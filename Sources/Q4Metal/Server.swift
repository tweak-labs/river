import Darwin
import Foundation

/// Thread-safe bounded channel decoupling the GPU scheduler thread from per-client TCP socket I/O.
/// - GPU thread pushes tokens in <1 µs without ever blocking on `send()`.
/// - If a slow/stalled client lets >`maxBuffered` tokens pile up, `push` returns `false` to evict
///   that client and recycle its GPU slot immediately without stalling any other user!
private final class ClientStreamChannel: @unchecked Sendable {
    private let cond = NSCondition()
    private var items: [(Int32, String)] = []
    private var finished: Result<GenerationStats, Error>?
    private var cancelled: Bool = false
    private let maxBuffered: Int

    init(maxBuffered: Int = 512) {
        self.maxBuffered = maxBuffered
    }

    func push(_ token: Int32, _ text: String) -> Bool {
        cond.lock()
        defer { cond.unlock() }
        if cancelled || items.count >= maxBuffered {
            cancelled = true
            cond.signal()
            return false
        }
        items.append((token, text))
        cond.signal()
        return true
    }

    func finish(_ result: Result<GenerationStats, Error>) {
        cond.lock()
        finished = result
        cond.signal()
        cond.unlock()
    }

    func cancel() {
        cond.lock()
        cancelled = true
        cond.signal()
        cond.unlock()
    }

    enum NextEvent {
        case tokens([(Int32, String)])
        case done(Result<GenerationStats, Error>)
        case cancelled
    }

    func popBatch() -> NextEvent {
        cond.lock()
        defer { cond.unlock() }
        while items.isEmpty && finished == nil && !cancelled {
            cond.wait()
        }
        if !items.isEmpty {
            let batch = items
            items.removeAll(keepingCapacity: true)
            return .tokens(batch)
        }
        if let res = finished {
            return .done(res)
        }
        return .cancelled
    }
}

/// Multi-client OpenAI-compatible HTTP/1.1 + SSE Streaming Server powered by `ContinuousBatchScheduler`.
/// - `GET /health` & `GET /v1/models` respond immediately (<1 ms) even under heavy GPU load.
/// - `POST /v1/chat/completions` streams concurrently across up to `maxSlots` active GPU requests sharing 1 weight read.
/// - Hardened: defaults to `127.0.0.1`, decouples GPU thread from socket I/O (immune to slow-reader DoS),
///   caps concurrent connections & payload sizes, rejects truncated/smuggled requests, and cancels GPU slots on disconnect.
public final class Q4OpenAIServer: @unchecked Sendable {
    public let scheduler: ContinuousBatchScheduler
    public let modelName: String
    public let host: String
    public let port: UInt16
    public let defaultEffort: String
    public let allowCORSOrigin: String?

    private let connectionQueue = DispatchQueue(label: "river.http.clients", attributes: .concurrent)
    private let connectionLimiter: DispatchSemaphore

    private static let maxHeaderBytes = 64 * 1024
    private static let maxRequestBytes = 16 * 1024 * 1024
    private static let maxConcurrentConnections = 64
    private static let validEfforts: Set<String> = ["xhigh", "high", "low", "off"]
    private static let allowedRoles: Set<String> = ["system", "developer", "user", "assistant", "tool"]

    public init(
        scheduler: ContinuousBatchScheduler,
        modelName: String,
        host: String = "127.0.0.1",
        port: UInt16 = 8080,
        defaultEffort: String = "xhigh",
        allowCORSOrigin: String? = nil
    ) {
        self.scheduler = scheduler
        self.modelName = modelName
        self.host = host
        self.port = port
        self.defaultEffort = Self.validEfforts.contains(defaultEffort) ? defaultEffort : "xhigh"
        self.connectionLimiter = DispatchSemaphore(value: Self.maxConcurrentConnections)
        if let rawOrigin = allowCORSOrigin,
           !rawOrigin.contains("\r"), !rawOrigin.contains("\n"),
           rawOrigin.unicodeScalars.allSatisfy({ $0.value >= 0x20 && $0.value < 0x7F }) {
            self.allowCORSOrigin = rawOrigin
        } else {
            self.allowCORSOrigin = nil
        }
    }

    public func start() throws {
        signal(SIGPIPE, SIG_IGN)

        let serverFD = socket(AF_INET, SOCK_STREAM, 0)
        guard serverFD >= 0 else {
            throw Q4MetalError.invalidModel("Failed to create socket (errno=\(errno))")
        }
        var opt: Int32 = 1
        setsockopt(serverFD, SOL_SOCKET, SO_REUSEADDR, &opt, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian

        var inAddr = in_addr()
        guard host.withCString({ inet_pton(AF_INET, $0, &inAddr) }) == 1 else {
            close(serverFD)
            throw Q4MetalError.invalidModel("Invalid IPv4 bind host: \(host)")
        }
        addr.sin_addr = inAddr

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(serverFD, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            close(serverFD)
            throw Q4MetalError.invalidModel("Failed to bind \(host):\(port) (errno=\(errno))")
        }
        guard listen(serverFD, 64) == 0 else {
            close(serverFD)
            throw Q4MetalError.invalidModel("Failed to listen on \(host):\(port)")
        }

        print("river OpenAI API server listening on http://\(host):\(port)/v1")
        print("  Model: \(modelName) | Continuous Batching: \(scheduler.maxSlots) slots | Solo-MTP: \(scheduler.useSoloMTP ? "auto" : "off") | Max Ctx: \(scheduler.maxSeqLen) | Default reasoning_effort: \(defaultEffort)")

        // Graceful shutdown on SIGINT (Ctrl-C) / SIGTERM: unblock accept() and drain scheduler cleanly
        final class ShutdownState: @unchecked Sendable {
            private let lock = NSLock()
            private var stopped = false
            private var fd: Int32
            init(fd: Int32) { self.fd = fd }
            var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }
            func trigger(scheduler: ContinuousBatchScheduler) {
                lock.lock()
                if stopped { lock.unlock(); return }
                stopped = true
                let curFD = fd
                fd = -1
                lock.unlock()
                print("\nriver shutting down...")
                if curFD >= 0 {
                    Darwin.shutdown(curFD, SHUT_RDWR)
                    close(curFD)
                }
                scheduler.shutdown()
            }
            func closeIfNeeded() {
                lock.lock()
                let curFD = fd
                fd = -1
                lock.unlock()
                if curFD >= 0 { close(curFD) }
            }
        }

        let state = ShutdownState(fd: serverFD)
        let sigQueue = DispatchQueue(label: "river.http.signals")
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
        let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)
        let schedRef = self.scheduler
        sigInt.setEventHandler { state.trigger(scheduler: schedRef) }
        sigTerm.setEventHandler { state.trigger(scheduler: schedRef) }
        sigInt.resume()
        sigTerm.resume()
        defer {
            sigInt.cancel()
            sigTerm.cancel()
            state.closeIfNeeded()
        }

        while !state.isStopped {
            var clientAddr = sockaddr_in()
            var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let clientFD = withUnsafeMutablePointer(to: &clientAddr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    accept(serverFD, $0, &clientLen)
                }
            }
            if clientFD < 0 {
                if state.isStopped { break }
                continue
            }

            var noSigPipe: Int32 = 1
            setsockopt(clientFD, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

            // Non-blocking capacity check; use non-blocking send for 429 so accept() loop can NEVER stall!
            if connectionLimiter.wait(timeout: .now()) == .timedOut {
                let body = Data("{\"error\":{\"message\":\"Too many concurrent connections\"}}".utf8)
                let msg = Data("HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n".utf8) + body
                msg.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { _ = send(clientFD, base, msg.count, MSG_DONTWAIT) }
                }
                close(clientFD)
                continue
            }

            var tv = timeval(tv_sec: 30, tv_usec: 0)
            setsockopt(clientFD, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
            setsockopt(clientFD, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

            let limiter = self.connectionLimiter
            connectionQueue.async { [weak self] in
                defer {
                    close(clientFD)
                    limiter.signal()
                }
                self?.handleClient(fd: clientFD)
            }
        }
    }

    private func handleClient(fd: Int32) {
        let reqResult = readHTTPRequest(fd: fd)
        guard case .ok(let requestData) = reqResult else {
            if case .tooLarge = reqResult {
                sendJSONError(fd: fd, status: "413 Payload Too Large", message: "Request exceeds maximum allowed size")
            } else {
                sendJSONError(fd: fd, status: "400 Bad Request", message: "Malformed or truncated HTTP request")
            }
            return
        }
        guard let headerEndRange = requestData.range(of: Data("\r\n\r\n".utf8)) else {
            sendJSONError(fd: fd, status: "400 Bad Request", message: "Malformed HTTP request")
            return
        }
        let headerStr = String(decoding: requestData[..<headerEndRange.lowerBound], as: UTF8.self)
        let bodyData = Data(requestData[headerEndRange.upperBound...])
        let lines = headerStr.split(separator: "\r\n", omittingEmptySubsequences: false)
        guard let firstLine = lines.first else { return }
        let parts = firstLine.split(separator: " ")
        guard parts.count >= 2 else { return }
        let method = String(parts[0])
        let rawPath = String(parts[1])
        let path = rawPath.split(separator: "?", maxSplits: 1).first.map(String.init) ?? rawPath

        if method == "OPTIONS" {
            sendResponse(fd: fd, status: "204 No Content", contentType: "text/plain", body: Data())
            return
        }

        if method == "GET" && (path == "/health" || path == "/v1/health") {
            let st = scheduler.status()
            let payload: [String: Any] = [
                "status": "ok",
                "model": modelName,
                "max_slots": st.maxSlots,
                "active_slots": st.activeSlots,
                "queued_requests": st.queuedRequests,
                "solo_mtp": st.soloMTPEnabled
            ]
            if let data = try? JSONSerialization.data(withJSONObject: payload) {
                sendResponse(fd: fd, status: "200 OK", contentType: "application/json", body: data)
            }
            return
        }

        if method == "GET" && (path == "/v1/models" || path == "/models") {
            let payload: [String: Any] = [
                "object": "list",
                "data": [[
                    "id": modelName,
                    "object": "model",
                    "created": Int(Date().timeIntervalSince1970),
                    "owned_by": "river"
                ]]
            ]
            if let data = try? JSONSerialization.data(withJSONObject: payload) {
                sendResponse(fd: fd, status: "200 OK", contentType: "application/json", body: data)
            }
            return
        }

        if method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions") {
            handleChatCompletions(fd: fd, bodyData: bodyData)
            return
        }

        sendJSONError(fd: fd, status: "404 Not Found", message: "Not found")
    }

    private func handleChatCompletions(fd: Int32, bodyData: Data) {
        guard let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any],
              let rawMsgs = json["messages"] as? [[String: Any]],
              !rawMsgs.isEmpty else {
            sendJSONError(fd: fd, status: "400 Bad Request", message: "Invalid JSON or missing messages")
            return
        }

        var messages: [ChatMessage] = []
        for m in rawMsgs {
            do {
                messages.append(try ToolCalling.parseChatMessage(m, allowedRoles: Self.allowedRoles))
            } catch ToolCallingError.badRequest(let message) {
                sendJSONError(fd: fd, status: "400 Bad Request", message: message)
                return
            } catch {
                sendJSONError(fd: fd, status: "400 Bad Request", message: "Invalid message")
                return
            }
        }

        let tools: [ChatTool]
        let toolsEnabled: Bool
        do {
            let parsed = try ToolCalling.parseRequest(json: json)
            tools = parsed.tools
            toolsEnabled = parsed.enabled
        } catch ToolCallingError.badRequest(let message) {
            sendJSONError(fd: fd, status: "400 Bad Request", message: message)
            return
        } catch {
            sendJSONError(fd: fd, status: "400 Bad Request", message: "Invalid tools")
            return
        }

        let stream = (json["stream"] as? Bool) ?? false
        let rawMaxTok = (json["max_tokens"] as? Int) ?? (json["max_completion_tokens"] as? Int) ?? 32_768
        let maxTokens = max(1, min(rawMaxTok, scheduler.maxSeqLen))

        let requestedEffort = (json["reasoning_effort"] as? String) ?? defaultEffort
        guard Self.validEfforts.contains(requestedEffort) else {
            sendJSONError(fd: fd, status: "400 Bad Request", message: "Invalid reasoning_effort; expected xhigh, high, low, or off")
            return
        }

        var sampling = SamplingParams.qwen4Default
        if let t = (json["temperature"] as? NSNumber)?.floatValue, t.isFinite { sampling.temperature = max(0.0, min(t, 5.0)) }
        if let p = (json["top_p"] as? NSNumber)?.floatValue, p.isFinite { sampling.topP = max(0.01, min(p, 1.0)) }
        if let k = (json["top_k"] as? NSNumber)?.intValue { sampling.topK = max(1, min(k, 256)) }

        let promptTokens = scheduler.tokenizer.encodeChatPrompt(
            messages: messages,
            reasoningEffort: requestedEffort,
            tools: toolsEnabled ? tools : []
        )
        guard promptTokens.count < scheduler.maxSeqLen else {
            sendJSONError(fd: fd, status: "400 Bad Request", message: "Prompt length (\(promptTokens.count)) exceeds server max context (\(scheduler.maxSeqLen))")
            return
        }

        let reqId = "chatcmpl-\(UUID().uuidString.prefix(12))"
        let created = Int(Date().timeIntervalSince1970)
        let thinkStartId = scheduler.tokenizer.thinkStartId
        let thinkEndId = scheduler.tokenizer.thinkEndId

        if stream {
            // Submit FIRST through a bounded non-blocking channel so queueFull returns real 429
            // AND the GPU thread NEVER blocks on TCP socket writes!
            let channel = ClientStreamChannel(maxBuffered: 512)
            let req = BatchRequest(
                id: reqId,
                promptTokens: promptTokens,
                maxTokens: maxTokens,
                sampling: sampling,
                onToken: { tok, text in channel.push(tok, text) },
                onFinish: { res in channel.finish(res) }
            )

            do {
                try scheduler.submit(req)
            } catch SchedulerError.queueFull {
                sendJSONError(fd: fd, status: "429 Too Many Requests", message: "Server busy; retry shortly")
                return
            } catch {
                sendJSONError(fd: fd, status: "400 Bad Request", message: "Request rejected")
                return
            }

            var headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n"
            if let origin = allowCORSOrigin { headers += "Access-Control-Allow-Origin: \(origin)\r\n" }
            headers += "\r\n"
            guard writeAll(fd: fd, data: Data(headers.utf8)) else {
                channel.cancel()
                return
            }

            var inThinking = (requestedEffort != "off")
            var toolGate = ToolCallStreamGate()
            var streamedContentBytes = 0
            while true {
                switch channel.popBatch() {
                case .tokens(let batch):
                    for (tok, text) in batch {
                        if tok == thinkEndId { inThinking = false; continue }
                        if tok == thinkStartId { inThinking = true; continue }
                        let visible: String
                        if inThinking {
                            visible = text
                        } else if toolsEnabled {
                            streamedContentBytes += text.utf8.count
                            if streamedContentBytes > 32 * 1024 * 1024 {
                                channel.cancel()
                                return
                            }
                            visible = toolGate.push(text)
                        } else {
                            visible = text
                        }
                        if visible.isEmpty { continue }
                        let delta: [String: Any] = inThinking ? ["reasoning_content": visible] : ["content": visible]
                        let chunk: [String: Any] = [
                            "id": reqId,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": modelName,
                            "choices": [["index": 0, "delta": delta, "finish_reason": NSNull()]]
                        ]
                        if let d = try? JSONSerialization.data(withJSONObject: chunk),
                           let s = String(data: d, encoding: .utf8) {
                            if !writeAll(fd: fd, data: Data("data: \(s)\n\n".utf8)) {
                                channel.cancel()
                                return
                            }
                        }
                    }
                case .done(let res):
                    if case .success(let stats) = res {
                        if toolsEnabled {
                            let tail = toolGate.finishVisible()
                            if !tail.isEmpty {
                                let chunk: [String: Any] = [
                                    "id": reqId,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": modelName,
                                    "choices": [["index": 0, "delta": ["content": tail], "finish_reason": NSNull()]]
                                ]
                                if let d = try? JSONSerialization.data(withJSONObject: chunk),
                                   let s = String(data: d, encoding: .utf8) {
                                    _ = writeAll(fd: fd, data: Data("data: \(s)\n\n".utf8))
                                }
                            }
                        }
                        let parsed = toolsEnabled ? ToolCalling.parseAssistantOutput(toolGate.rawContent, tools: tools) : ParsedAssistantTurn(content: "", toolCalls: [])
                        var finishReason = "stop"
                        if toolsEnabled && !parsed.toolCalls.isEmpty {
                            finishReason = "tool_calls"
                            let toolChunk: [String: Any] = [
                                "id": reqId,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": modelName,
                                "choices": [[
                                    "index": 0,
                                    "delta": ["tool_calls": ToolCalling.openAIToolCallsJSON(parsed.toolCalls, includeIndex: true)],
                                    "finish_reason": NSNull()
                                ]]
                            ]
                            if let d = try? JSONSerialization.data(withJSONObject: toolChunk),
                               let s = String(data: d, encoding: .utf8) {
                                _ = writeAll(fd: fd, data: Data("data: \(s)\n\n".utf8))
                            }
                        }
                        let finalChunk: [String: Any] = [
                            "id": reqId,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": modelName,
                            "choices": [["index": 0, "delta": [String: Any](), "finish_reason": finishReason]],
                            "usage": [
                                "prompt_tokens": stats.promptTokens,
                                "completion_tokens": stats.generatedTokens,
                                "total_tokens": stats.promptTokens + stats.generatedTokens
                            ]
                        ]
                        if let d = try? JSONSerialization.data(withJSONObject: finalChunk),
                           let s = String(data: d, encoding: .utf8) {
                            _ = writeAll(fd: fd, data: Data("data: \(s)\n\n".utf8))
                        }
                    }
                    _ = writeAll(fd: fd, data: Data("data: [DONE]\n\n".utf8))
                    return
                case .cancelled:
                    return
                }
            }
        } else {
            let done = DispatchSemaphore(value: 0)
            final class ResultBox: @unchecked Sendable {
                var inThinking: Bool
                var reasoningBuf = ""
                var contentBuf = ""
                var result: Result<GenerationStats, Error>?
                init(inThinking: Bool) { self.inThinking = inThinking }
            }
            let box = ResultBox(inThinking: requestedEffort != "off")
            let req = BatchRequest(
                id: reqId,
                promptTokens: promptTokens,
                maxTokens: maxTokens,
                sampling: sampling,
                onToken: { tok, text in
                    if tok == thinkEndId { box.inThinking = false; return true }
                    if tok == thinkStartId { box.inThinking = true; return true }
                    // Cap non-streaming accumulated text at 32 MB to prevent memory exhaustion
                    if box.reasoningBuf.utf8.count + box.contentBuf.utf8.count + text.utf8.count > 32 * 1024 * 1024 {
                        return false
                    }
                    if box.inThinking { box.reasoningBuf += text } else { box.contentBuf += text }
                    return true
                },
                onFinish: { res in
                    box.result = res
                    done.signal()
                }
            )

            do {
                try scheduler.submit(req)
            } catch SchedulerError.queueFull {
                sendJSONError(fd: fd, status: "429 Too Many Requests", message: "Server busy; retry shortly")
                return
            } catch {
                sendJSONError(fd: fd, status: "400 Bad Request", message: "Request rejected")
                return
            }

            done.wait()
            switch box.result {
            case .success(let stats):
                let parsed = toolsEnabled ? ToolCalling.parseAssistantOutput(box.contentBuf, tools: tools) : ParsedAssistantTurn(content: box.contentBuf, toolCalls: [])
                var msgObj: [String: Any] = ["role": "assistant"]
                if parsed.toolCalls.isEmpty {
                    msgObj["content"] = parsed.content
                } else {
                    msgObj["content"] = parsed.content.isEmpty ? NSNull() : parsed.content
                    msgObj["tool_calls"] = ToolCalling.openAIToolCallsJSON(parsed.toolCalls, includeIndex: false)
                }
                if !box.reasoningBuf.isEmpty { msgObj["reasoning_content"] = box.reasoningBuf }
                let resp: [String: Any] = [
                    "id": reqId,
                    "object": "chat.completion",
                    "created": created,
                    "model": modelName,
                    "choices": [["index": 0, "message": msgObj, "finish_reason": parsed.toolCalls.isEmpty ? "stop" : "tool_calls"]],
                    "usage": [
                        "prompt_tokens": stats.promptTokens,
                        "completion_tokens": stats.generatedTokens,
                        "total_tokens": stats.promptTokens + stats.generatedTokens
                    ]
                ]
                if let data = try? JSONSerialization.data(withJSONObject: resp) {
                    sendResponse(fd: fd, status: "200 OK", contentType: "application/json", body: data)
                }
            default:
                sendJSONError(fd: fd, status: "500 Internal Server Error", message: "Generation failed")
            }
        }
    }

    private enum ReadResult {
        case ok(Data)
        case tooLarge
        case failed
    }

    private func readHTTPRequest(fd: Int32) -> ReadResult {
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 8192)
        var contentLength: Int? = nil
        var headerEndOffset: Int? = nil
        // Enforce a 30s total wall-clock read deadline (mitigates Slowloris 1-byte-per-25s attacks)
        let deadlineNs = DispatchTime.now().uptimeNanoseconds + 30_000_000_000

        while true {
            if DispatchTime.now().uptimeNanoseconds > deadlineNs { return .failed }
            let n = recv(fd, &chunk, chunk.count, 0)
            if n <= 0 { break }
            if buffer.count + n > Self.maxRequestBytes { return .tooLarge }
            buffer.append(chunk, count: n)

            if headerEndOffset == nil {
                if let range = buffer.range(of: Data("\r\n\r\n".utf8)) {
                    if range.upperBound > Self.maxHeaderBytes { return .tooLarge }
                    headerEndOffset = range.upperBound
                    let hdr = String(decoding: buffer[..<range.lowerBound], as: UTF8.self)
                    for line in hdr.split(separator: "\r\n") {
                        let lower = line.lowercased()
                        if lower.hasPrefix("transfer-encoding:") { return .failed }
                        if lower.hasPrefix("content-length:") {
                            let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
                            guard let cl = Int(val), cl >= 0 else { return .failed }
                            guard cl <= Self.maxRequestBytes - range.upperBound else { return .tooLarge }
                            if let prev = contentLength, prev != cl { return .failed }
                            contentLength = cl
                        }
                    }
                    if contentLength == nil { break }
                } else if buffer.count > Self.maxHeaderBytes {
                    return .tooLarge
                }
            }
            if let end = headerEndOffset, let cl = contentLength, buffer.count >= end + cl {
                break
            }
        }
        guard !buffer.isEmpty, let end = headerEndOffset else { return .failed }
        if let cl = contentLength {
            guard buffer.count >= end + cl else { return .failed } // Reject truncated HTTP bodies
            return .ok(Data(buffer[..<(end + cl)])) // Trim any trailing pipelined bytes past Content-Length
        }
        return .ok(Data(buffer[..<end]))
    }

    private func sendJSONError(fd: Int32, status: String, message: String) {
        let payload: [String: Any] = ["error": ["message": message]]
        let body = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"error\":{\"message\":\"Error\"}}".utf8)
        sendResponse(fd: fd, status: status, contentType: "application/json", body: body)
    }

    private func sendResponse(fd: Int32, status: String, contentType: String, body: Data) {
        var header = "HTTP/1.1 \(status)\r\nContent-Type: \(contentType)\r\nContent-Length: \(body.count)\r\nConnection: close\r\n"
        if let origin = allowCORSOrigin {
            header += "Access-Control-Allow-Origin: \(origin)\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        }
        header += "\r\n"
        _ = writeAll(fd: fd, data: Data(header.utf8))
        if !body.isEmpty { _ = writeAll(fd: fd, data: body) }
    }

    @discardableResult
    private func writeAll(fd: Int32, data: Data) -> Bool {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            var sent = 0
            while sent < data.count {
                let n = send(fd, base.advanced(by: sent), data.count - sent, 0)
                if n <= 0 { return false }
                sent += n
            }
            return true
        }
    }
}
