import AnvilCore
import AnvilEngine
import AnvilServer
import Darwin
import Foundation
import Testing

@Suite("AnvilServer End-to-End HTTP, SSE, Management, and Security Tests")
struct AnvilServerTests {
    // MARK: - Shared Test Harness

    private static func makeSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 10
        config.timeoutIntervalForResource = 15
        config.urlCache = nil
        return URLSession(configuration: config)
    }

    private static func startTestServer(
        backend: MockInferenceBackend? = MockInferenceBackend(),
        apiKey: String? = nil,
        configuration: AnvilConfiguration? = nil,
        configurationStore: ConfigurationStore? = nil,
        backendLoader: AnvilHTTPServer.BackendLoader? = nil
    ) async throws -> (server: AnvilHTTPServer, address: ServerAddress, backend: MockInferenceBackend?) {
        var config = configuration ?? AnvilConfiguration(
            model: "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
            host: "127.0.0.1",
            port: 0,
            context: 262_144,
            globalKv: "q4_0",
            drafter: "dflash2"
        )
        config.host = "127.0.0.1"
        config.port = 0

        let server = AnvilHTTPServer(
            configuration: config,
            configurationStore: configurationStore,
            apiKey: apiKey,
            backendLoader: backendLoader
        )
        let address = try await server.start(initialBackend: backend, loadInBackground: false)
        return (server, address, backend)
    }

    private static func request(
        session: URLSession,
        address: ServerAddress,
        method: String = "GET",
        path: String,
        headers: [String: String] = [:],
        jsonBody: Any? = nil
    ) async throws -> (statusCode: Int, headers: [AnyHashable: Any], data: Data) {
        let url = URL(string: "\(address.baseURLString)\(path)")!
        var req = URLRequest(url: url)
        req.httpMethod = method
        for (key, value) in headers {
            req.setValue(value, forHTTPHeaderField: key)
        }
        if let jsonBody {
            req.httpBody = try JSONSerialization.data(withJSONObject: jsonBody, options: [.withoutEscapingSlashes])
            if req.value(forHTTPHeaderField: "Content-Type") == nil {
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            }
        }
        let (data, response) = try await session.data(for: req)
        let http = try #require(response as? HTTPURLResponse)
        return (http.statusCode, http.allHeaderFields, data)
    }

    /// Sends a raw HTTP/1.1 request over a loopback TCP socket so exact `Host:` headers hit the wire.
    private static func sendRawHTTP(port: Int, rawRequest: String) throws -> (statusCode: Int, body: String) {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        #expect(fd >= 0)
        defer { Darwin.close(fd) }

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = UInt16(port).bigEndian
        _ = inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)

        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { addrPtr in
                Darwin.connect(fd, addrPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        #expect(rc == 0)

        let outData = Data(rawRequest.utf8)
        outData.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                _ = Darwin.write(fd, base, raw.count)
            }
        }

        var responseData = Data()
        var buf = [UInt8](repeating: 0, count: 4096)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n <= 0 { break }
            responseData.append(contentsOf: buf.prefix(n))
        }

        let fullText = String(decoding: responseData, as: UTF8.self)
        let firstLine = fullText.components(separatedBy: "\r\n").first ?? ""
        let parts = firstLine.split(separator: " ")
        let status = parts.count >= 2 ? (Int(parts[1]) ?? 0) : 0
        let body = fullText.components(separatedBy: "\r\n\r\n").dropFirst().joined(separator: "\r\n\r\n")
        return (status, body)
    }

    // MARK: - Health, Models, Status & Non-Content Telemetry

    @Test("GET /health, GET /v1/models, and GET /v1/status return exact telemetry with zero prompt text stored")
    func healthModelsAndStatusTelemetry() async throws {
        let session = Self.makeSession()
        let (server, address, _) = try await Self.startTestServer()
        defer { Task { await server.stop() } }

        // 1. GET /health -> 200
        let health = try await Self.request(session: session, address: address, path: "/health")
        #expect(health.statusCode == 200)
        let healthJSON = try #require(JSONSerialization.jsonObject(with: health.data) as? [String: Any])
        #expect(healthJSON["status"] as? String == "ok")

        // 2. GET /v1/models -> advertises mock backend
        let models = try await Self.request(session: session, address: address, path: "/v1/models")
        #expect(models.statusCode == 200)
        let modelsJSON = try #require(JSONSerialization.jsonObject(with: models.data) as? [String: Any])
        let dataList = try #require(modelsJSON["data"] as? [[String: Any]])
        #expect(dataList.count == 1)
        #expect(dataList[0]["id"] as? String == "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit")

        // 3. Execute a completion containing a distinct secret sentinel prompt
        let secretPrompt = "TOP_SECRET_SENTINEL_PROMPT_DO_NOT_LEAK_99123"
        let completion = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
                "messages": [["role": "user", "content": secretPrompt]],
            ]
        )
        #expect(completion.statusCode == 200)

        // 4. GET /v1/status decodes cleanly into AnvilCore.ServerStatus and contains zero prompt/output text
        let statusResp = try await Self.request(session: session, address: address, path: "/v1/status")
        #expect(statusResp.statusCode == 200)

        let rawStatusText = String(decoding: statusResp.data, as: UTF8.self)
        #expect(!rawStatusText.contains(secretPrompt))
        #expect(!rawStatusText.contains("The answer is"))
        #expect(!rawStatusText.contains("multiply 17 by 23"))

        let status = try JSONDecoder().decode(ServerStatus.self, from: statusResp.data)
        #expect(status.phase == .ready)
        #expect(status.requestsServed == 1)
        #expect(status.activeRequests == 0)
        #expect(status.lastPrefillTps == 612.4)
        #expect(status.lastGenerationTps == 74.8)
        #expect(status.aneDispatches == 19)
        #expect(status.recentRequests.count == 1)
        #expect(status.recentRequests[0].promptTokens == 42)
        #expect(status.recentRequests[0].cachedTokens == 16)
        #expect(status.recentRequests[0].genTokens == 24)
        #expect(status.recentRequests[0].cacheHit)

        let sysMem = try #require(status.systemMemory)
        #expect(sysMem.totalBytes > 0)
        #expect(sysMem.usedBytes >= 0)
    }

    // MARK: - OpenAI Chat Completions (Non-Streaming & Streaming SSE)

    @Test("POST /v1/chat/completions supports non-streaming and streaming SSE with reasoning, content, tools, and usage")
    func openAIChatCompletions() async throws {
        let session = Self.makeSession()
        let (server, address, _) = try await Self.startTestServer()
        defer { Task { await server.stop() } }

        // Non-streaming
        let nonStream = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
                "messages": [
                    ["role": "system", "content": "Be concise."],
                    ["role": "user", "content": "What is 17 * 23?"],
                ],
                "reasoning_effort": "high",
                "stream": false,
            ]
        )
        #expect(nonStream.statusCode == 200)
        let json = try #require(JSONSerialization.jsonObject(with: nonStream.data) as? [String: Any])
        #expect(json["object"] as? String == "chat.completion")
        let choices = try #require(json["choices"] as? [[String: Any]])
        #expect(choices.count == 1)
        #expect(choices[0]["finish_reason"] as? String == "tool_calls")
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] as? String == "The answer is 391.")
        #expect(message["reasoning_content"] as? String == "Step 1: multiply 17 by 23.")
        let toolCalls = try #require(message["tool_calls"] as? [[String: Any]])
        #expect(toolCalls.count == 1)
        #expect(toolCalls[0]["id"] as? String == "call_mock_01")
        let fn = try #require(toolCalls[0]["function"] as? [String: Any])
        #expect(fn["name"] as? String == "calculator")
        #expect(fn["arguments"] as? String == #"{"expression":"17*23"}"#)

        let usage = try #require(json["usage"] as? [String: Any])
        #expect(usage["prompt_tokens"] as? Int == 42)
        #expect(usage["completion_tokens"] as? Int == 24)
        #expect(usage["total_tokens"] as? Int == 66)

        // Streaming SSE with stream_options.include_usage
        let streamResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
                "messages": [["role": "user", "content": "Stream it"]],
                "stream": true,
                "stream_options": ["include_usage": true],
            ]
        )
        #expect(streamResp.statusCode == 200)
        let sseBody = String(decoding: streamResp.data, as: UTF8.self)
        #expect(sseBody.contains("data: [DONE]"))

        let dataLines = sseBody
            .components(separatedBy: "\n")
            .filter { $0.hasPrefix("data: ") }
            .map { String($0.dropFirst("data: ".count)) }
            .filter { $0 != "[DONE]" }

        var seenReasoning = ""
        var seenContent = ""
        var seenToolCallName: String?
        var seenUsageTokens: Int?

        for line in dataLines {
            let chunk = try #require(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
            #expect(chunk["object"] as? String == "chat.completion.chunk")
            if let usageObj = chunk["usage"] as? [String: Any] {
                seenUsageTokens = usageObj["total_tokens"] as? Int
            }
            if let chunkChoices = chunk["choices"] as? [[String: Any]], let first = chunkChoices.first,
               let delta = first["delta"] as? [String: Any]
            {
                if let r = delta["reasoning_content"] as? String { seenReasoning += r }
                if let c = delta["content"] as? String { seenContent += c }
                if let tcs = delta["tool_calls"] as? [[String: Any]],
                   let tcFn = tcs.first?["function"] as? [String: Any]
                {
                    seenToolCallName = tcFn["name"] as? String
                }
            }
        }

        #expect(seenReasoning == "Step 1: multiply 17 by 23.")
        #expect(seenContent == "The answer is 391.")
        #expect(seenToolCallName == "calculator")
        #expect(seenUsageTokens == 66)
    }

    // MARK: - OpenAI Responses API

    @Test("POST /v1/responses supports both non-streaming and streaming SSE for Codex CLI")
    func openAIResponsesAPI() async throws {
        let session = Self.makeSession()
        let (server, address, _) = try await Self.startTestServer()
        defer { Task { await server.stop() } }

        // Non-streaming
        let nonStream = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/responses",
            jsonBody: [
                "model": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
                "instructions": "You are Codex.",
                "input": "Compute 17 * 23",
                "stream": false,
            ]
        )
        #expect(nonStream.statusCode == 200)
        let json = try #require(JSONSerialization.jsonObject(with: nonStream.data) as? [String: Any])
        #expect(json["object"] as? String == "response")
        #expect(json["status"] as? String == "completed")
        #expect(json["output_text"] as? String == "The answer is 391.")
        let output = try #require(json["output"] as? [[String: Any]])
        let outputTypes = output.compactMap { $0["type"] as? String }
        #expect(outputTypes.contains("reasoning"))
        #expect(outputTypes.contains("message"))
        #expect(outputTypes.contains("function_call"))

        // Streaming SSE
        let streamResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/responses",
            jsonBody: [
                "model": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
                "input": "Compute 17 * 23",
                "stream": true,
            ]
        )
        #expect(streamResp.statusCode == 200)
        let sse = String(decoding: streamResp.data, as: UTF8.self)
        #expect(sse.contains("event: response.created"))
        #expect(sse.contains("event: response.output_text.delta"))
        #expect(sse.contains("event: response.function_call_arguments.delta"))
        #expect(sse.contains("event: response.completed"))
    }

    // MARK: - Anthropic Messages API

    @Test("POST /v1/messages supports non-streaming and streaming SSE with thinking, text, and tool_use blocks")
    func anthropicMessagesAPI() async throws {
        let session = Self.makeSession()
        let (server, address, _) = try await Self.startTestServer()
        defer { Task { await server.stop() } }

        let requestBody: [String: Any] = [
            "model": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
            "max_tokens": 512,
            "system": [["type": "text", "text": "You are a helpful math assistant."]],
            "thinking": ["type": "enabled", "budget_tokens": 2048],
            "tools": [
                [
                    "name": "calculator",
                    "description": "Evaluates arithmetic.",
                    "input_schema": [
                        "type": "object",
                        "properties": ["expression": ["type": "string"]],
                    ],
                ],
            ],
            "messages": [
                [
                    "role": "user",
                    "content": [["type": "text", "text": "Compute 17 * 23."]],
                ],
            ],
            "stream": false,
        ]

        // Non-streaming
        let nonStream = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/messages",
            jsonBody: requestBody
        )
        #expect(nonStream.statusCode == 200)
        let msg = try #require(JSONSerialization.jsonObject(with: nonStream.data) as? [String: Any])
        #expect(msg["type"] as? String == "message")
        #expect(msg["role"] as? String == "assistant")
        #expect(msg["stop_reason"] as? String == "tool_use")

        let blocks = try #require(msg["content"] as? [[String: Any]])
        #expect(blocks.count == 3)
        #expect(blocks[0]["type"] as? String == "thinking")
        #expect(blocks[0]["thinking"] as? String == "Step 1: multiply 17 by 23.")
        #expect(blocks[1]["type"] as? String == "text")
        #expect(blocks[1]["text"] as? String == "The answer is 391.")
        #expect(blocks[2]["type"] as? String == "tool_use")
        #expect(blocks[2]["id"] as? String == "call_mock_01")
        #expect(blocks[2]["name"] as? String == "calculator")
        let toolInput = try #require(blocks[2]["input"] as? [String: Any])
        #expect(toolInput["expression"] as? String == "17*23")

        // Streaming SSE
        var streamingBody = requestBody
        streamingBody["stream"] = true
        let streamResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/messages",
            jsonBody: streamingBody
        )
        #expect(streamResp.statusCode == 200)
        let sse = String(decoding: streamResp.data, as: UTF8.self)
        #expect(sse.contains("event: message_start"))
        #expect(sse.contains("event: content_block_start"))
        #expect(sse.contains("thinking_delta"))
        #expect(sse.contains("text_delta"))
        #expect(sse.contains("input_json_delta"))
        #expect(sse.contains("event: content_block_stop"))
        #expect(sse.contains("event: message_delta"))
        #expect(sse.contains("event: message_stop"))
    }

    // MARK: - Management, Capacity, Cache, Profiles, Settings, Tokenize & Lifecycle

    @Test("Management endpoints handle capacity, cache clear, profiles CRUD, settings, tokenize, unload, and load")
    func managementAndTokenizationEndpoints() async throws {
        let session = Self.makeSession()
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("anvil-server-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let configURL = tempDir.appendingPathComponent("config.json")
        let store = ConfigurationStore(fileURL: configURL)
        let cacheDir = tempDir.appendingPathComponent("prompt-cache", isDirectory: true)
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let dummySnap = cacheDir.appendingPathComponent("snap1.safetensors")
        try Data(repeating: 0xAB, count: 1024).write(to: dummySnap)

        let baseConfig = AnvilConfiguration(
            model: "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
            host: "127.0.0.1",
            port: 0,
            promptCacheDir: cacheDir.path
        )

        let initialBackend = MockInferenceBackend()
        let (server, address, _) = try await Self.startTestServer(
            backend: initialBackend,
            configuration: baseConfig,
            configurationStore: store,
            backendLoader: { cfg, _ in
                MockInferenceBackend(
                    modelRef: cfg.model,
                    modelId: cfg.effectiveServedModelId
                )
            }
        )
        defer { Task { await server.stop() } }

        // Capacity GET / POST
        let capSet = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/capacity",
            jsonBody: ["capacity": 73]
        )
        #expect(capSet.statusCode == 200)
        let capDecoded = try JSONDecoder().decode(CapacityResponse.self, from: capSet.data)
        #expect(capDecoded.capacity == 70)
        #expect(await initialBackend.currentCapacity() == 70)

        // Tokenize & Detokenize
        let tokResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/tokenize",
            jsonBody: ["content": "Anvil", "add_special": true]
        )
        #expect(tokResp.statusCode == 200)
        let tokJSON = try #require(JSONSerialization.jsonObject(with: tokResp.data) as? [String: Any])
        let tokenIds = try #require(tokJSON["tokens"] as? [Int])
        #expect(tokenIds.count == 6)

        let detokResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/detokenize",
            jsonBody: ["tokens": tokenIds]
        )
        #expect(detokResp.statusCode == 200)
        let detokJSON = try #require(JSONSerialization.jsonObject(with: detokResp.data) as? [String: Any])
        #expect(detokJSON["content"] as? String == "Anvil")

        // Live cache clear (delegates to backend)
        let liveClear = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/cache/clear",
            jsonBody: [:]
        )
        #expect(liveClear.statusCode == 200)
        let liveClearDecoded = try JSONDecoder().decode(CacheClearResponse.self, from: liveClear.data)
        #expect(liveClearDecoded.clearedBytes == 4096)
        #expect(liveClearDecoded.removedFiles == 3)
        #expect(await initialBackend.clearCacheInvocations() == 1)

        // PATCH /v1/settings
        let patchResp = try await Self.request(
            session: session,
            address: address,
            method: "PATCH",
            path: "/v1/settings",
            jsonBody: ["reasoning_effort": "high", "temp": 0.4]
        )
        #expect(patchResp.statusCode == 200)
        let settings = try JSONDecoder().decode(LiveSettingsSnapshot.self, from: patchResp.data)
        #expect(settings.reasoningEffort == "high")
        #expect(settings.temp == 0.4)

        // Profiles CRUD: POST, GET, DELETE
        let createProfile = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/profiles",
            jsonBody: ["from_current": true, "name": "Fast Dev"]
        )
        #expect(createProfile.statusCode == 200)
        let savedProfile = try JSONDecoder().decode(ServerProfile.self, from: createProfile.data)
        #expect(savedProfile.id == "fast-dev")

        let listProfiles = try await Self.request(session: session, address: address, path: "/v1/profiles")
        #expect(listProfiles.statusCode == 200)
        let listJSON = try #require(JSONSerialization.jsonObject(with: listProfiles.data) as? [String: Any])
        let profileArray = try #require(listJSON["profiles"] as? [[String: Any]])
        #expect(profileArray.contains { ($0["id"] as? String) == "fast-dev" })

        let deleteProfile = try await Self.request(
            session: session,
            address: address,
            method: "DELETE",
            path: "/v1/profiles/fast-dev"
        )
        #expect(deleteProfile.statusCode == 200)

        // Unload model -> health 503, inference 503, offline cache clear removes dummySnap!
        let unloadResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/models/unload",
            jsonBody: [:]
        )
        #expect(unloadResp.statusCode == 200)
        #expect(await initialBackend.wasClosed())

        let healthUnloaded = try await Self.request(session: session, address: address, path: "/health")
        #expect(healthUnloaded.statusCode == 503)

        let offlineClear = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/cache/clear",
            jsonBody: [:]
        )
        #expect(offlineClear.statusCode == 200)
        let offlineDecoded = try JSONDecoder().decode(CacheClearResponse.self, from: offlineClear.data)
        #expect(offlineDecoded.clearedBytes == 1024)
        #expect(offlineDecoded.removedFiles == 1)

        // Load model via POST /v1/models/load -> 202 and becomes ready
        let loadResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/models/load",
            jsonBody: ["model": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"]
        )
        #expect(loadResp.statusCode == 202)

        // Wait briefly for async mock loader to install new backend
        var becameReady = false
        for _ in 0..<20 {
            let statusCheck = try await Self.request(session: session, address: address, path: "/v1/status")
            let decoded = try JSONDecoder().decode(ServerStatus.self, from: statusCheck.data)
            if decoded.phase == .ready && decoded.model == "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB" {
                becameReady = true
                break
            }
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(becameReady)
    }

    // MARK: - Security Middleware Tests

    @Test("SecurityMiddleware rejects unauthorized API keys, forged Host headers, and forged Origin headers")
    func securityEnforcement() async throws {
        let session = Self.makeSession()
        let secretKey = "anvil-test-secret-token"
        let (server, address, _) = try await Self.startTestServer(apiKey: secretKey)
        defer { Task { await server.stop() } }

        // 1. Missing API key -> 401
        let missingKey = try await Self.request(session: session, address: address, path: "/v1/models")
        #expect(missingKey.statusCode == 401)

        // 2. Wrong API key -> 401
        let wrongKey = try await Self.request(
            session: session,
            address: address,
            path: "/v1/models",
            headers: ["Authorization": "Bearer wrong-key"]
        )
        #expect(wrongKey.statusCode == 401)

        // 3. Valid Bearer key -> 200
        let validBearer = try await Self.request(
            session: session,
            address: address,
            path: "/v1/models",
            headers: ["Authorization": "Bearer \(secretKey)"]
        )
        #expect(validBearer.statusCode == 200)

        // 4. Valid x-api-key header -> 200
        let validXApiKey = try await Self.request(
            session: session,
            address: address,
            path: "/v1/models",
            headers: ["x-api-key": secretKey]
        )
        #expect(validXApiKey.statusCode == 200)

        // 5. Forged Origin header -> 403
        let forgedOrigin = try await Self.request(
            session: session,
            address: address,
            path: "/v1/models",
            headers: [
                "Authorization": "Bearer \(secretKey)",
                "Origin": "https://evil.attacker.example",
            ]
        )
        #expect(forgedOrigin.statusCode == 403)

        // 6. CORS OPTIONS preflight: allowed loopback origin -> 204; forged origin -> 403
        let allowedPreflight = try await Self.request(
            session: session,
            address: address,
            method: "OPTIONS",
            path: "/v1/chat/completions",
            headers: ["Origin": "http://localhost:3000"]
        )
        #expect(allowedPreflight.statusCode == 204)

        let forgedPreflight = try await Self.request(
            session: session,
            address: address,
            method: "OPTIONS",
            path: "/v1/chat/completions",
            headers: ["Origin": "https://evil.example"]
        )
        #expect(forgedPreflight.statusCode == 403)

        // 7. Forged Host header (DNS rebinding) over raw loopback TCP -> 403
        let forgedHostRaw = try Self.sendRawHTTP(
            port: address.port,
            rawRequest: "GET /v1/models HTTP/1.1\r\nHost: evil.attacker.com\r\nAuthorization: Bearer \(secretKey)\r\nConnection: close\r\n\r\n"
        )
        #expect(forgedHostRaw.statusCode == 403)

        // 8. Valid forwarded Tailscale *.ts.net Host over loopback -> 200
        let tailscaleHostRaw = try Self.sendRawHTTP(
            port: address.port,
            rawRequest: "GET /v1/models HTTP/1.1\r\nHost: mac-studio.tail1234.ts.net\r\nX-Forwarded-Proto: https\r\nAuthorization: Bearer \(secretKey)\r\nConnection: close\r\n\r\n"
        )
        #expect(tailscaleHostRaw.statusCode == 200)
    }

    // MARK: - TelemetryRecorder Bounded Ring Buffer

    @Test("TelemetryRecorder bounds recentRequests to maxCount (64) and tracks latest prefill/decode throughput")
    func telemetryRecorderRingBuffer() async {
        let recorder = TelemetryRecorder(maxCount: 64)
        for index in 1...80 {
            await recorder.beginRequest()
            await recorder.record(
                RequestMetric(
                    timestamp: Double(1_735_000_000 + index),
                    promptTokens: index * 10,
                    cachedTokens: 0,
                    genTokens: index,
                    prefillTps: Double(index) * 10.0,
                    decodeTps: Double(index) * 1.5
                )
            )
            await recorder.endRequest()
        }

        let snap = await recorder.snapshot()
        #expect(snap.activeRequests == 0)
        #expect(snap.requestsServed == 80)
        #expect(snap.recentRequests.count == 64)
        #expect(snap.recentRequests.first?.genTokens == 17)
        #expect(snap.recentRequests.last?.genTokens == 80)
        #expect(snap.lastPrefillTps == 800.0)
        #expect(snap.lastGenerationTps == 120.0)
    }

    // MARK: - AnvilCore.ServerClient Wire Compatibility & Profile Apply

    @Test("AnvilCore.ServerClient interoperates end-to-end with live AnvilHTTPServer including profile apply and unload")
    func serverClientWireCompatibility() async throws {
        let (server, address, _) = try await Self.startTestServer(
            backend: MockInferenceBackend(),
            backendLoader: { cfg, _ in
                MockInferenceBackend(
                    modelRef: cfg.model,
                    modelId: cfg.effectiveServedModelId
                )
            }
        )
        defer { Task { await server.stop() } }

        let clientConfig = AnvilConfiguration(host: "127.0.0.1", port: address.port)
        let client = ServerClient(timeout: 5.0)

        let status = try await client.fetchStatus(from: clientConfig)
        #expect(status.phase == .ready)
        #expect(status.managementEnabled)

        let probe = await client.probeModels(from: clientConfig)
        #expect(probe.isReachable)
        #expect(probe.modelIds == ["Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit"])

        let cap = try await client.setCapacity(60, on: clientConfig)
        #expect(cap.capacity == 60)

        let clear = try await client.clearPromptCache(on: clientConfig)
        #expect(clear.clearedBytes == 4096)

        try await client.applyProfile(id: "coding", on: clientConfig)

        var appliedReady = false
        for _ in 0..<20 {
            let s = try await client.fetchStatus(from: clientConfig)
            if s.phase == .ready && s.activeProfile == "coding" {
                appliedReady = true
                break
            }
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(appliedReady)

        try await client.unloadModel(on: clientConfig)
        let afterUnload = try await client.fetchStatus(from: clientConfig)
        #expect(afterUnload.phase == .unloaded)
    }

    // MARK: - HTTP Edge Cases (Body Limit, Forced tool_choice, Chunked Body)

    @Test("HTTPTransport enforces maxRequestBodyBytes (413), parses chunked transfer encoding, and rejects forced tool_choice (400)")
    func httpTransportAndProtocolEdgeCases() async throws {
        let session = Self.makeSession()
        let config = AnvilConfiguration(host: "127.0.0.1", port: 0)
        let server = AnvilHTTPServer(
            configuration: config,
            maxRequestBodyBytes: 2048
        )
        let address = try await server.start(initialBackend: MockInferenceBackend(), loadInBackground: false)
        defer { Task { await server.stop() } }

        // 1. Forced tool_choice -> 400
        let forcedTool = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "test",
                "messages": [["role": "user", "content": "hi"]],
                "tool_choice": "required",
            ]
        )
        #expect(forcedTool.statusCode == 400)

        // 2. Oversized body (> 2048 bytes) -> 413
        let huge = String(repeating: "A", count: 4096)
        let rawOversized = "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:\(address.port)\r\nContent-Type: application/json\r\nContent-Length: \(huge.utf8.count)\r\nConnection: close\r\n\r\n\(huge)"
        let oversizedResp = try Self.sendRawHTTP(port: address.port, rawRequest: rawOversized)
        #expect(oversizedResp.statusCode == 413)

        // 3. Chunked Transfer-Encoding -> 200
        let chunkPayload = #"{"content":"Hi"}"#
        let hexLen = String(chunkPayload.utf8.count, radix: 16)
        let rawChunked = "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:\(address.port)\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n\(hexLen)\r\n\(chunkPayload)\r\n0\r\n\r\n"
        let chunkedResp = try Self.sendRawHTTP(port: address.port, rawRequest: rawChunked)
        #expect(chunkedResp.statusCode == 200)
        #expect(chunkedResp.body.contains("\"count\":2"))
    }

    // MARK: - Rank 9B (#7367): OpenAI response_format & /v1/responses text.format

    @Test("POST /v1/chat/completions response_format and POST /v1/responses text.format parse valid formats and reject malformed payloads")
    func responseFormatAndTextFormat() async throws {
        let session = Self.makeSession()
        let backend = MockInferenceBackend()
        let (server, address, _) = try await Self.startTestServer(backend: backend)
        defer { Task { await server.stop() } }

        // 1. /v1/chat/completions with {"type": "text"} -> nil responseFormat
        let textResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "test",
                "messages": [["role": "user", "content": "hello"]],
                "response_format": ["type": "text"],
            ]
        )
        #expect(textResp.statusCode == 200)
        #expect(await backend.lastRequest()?.responseFormat == nil)

        // 2. /v1/chat/completions with {"type": "json_object"}
        let jsonObjResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "test",
                "messages": [["role": "user", "content": "return json"]],
                "response_format": ["type": "json_object"],
            ]
        )
        #expect(jsonObjResp.statusCode == 200)
        #expect(await backend.lastRequest()?.responseFormat == .jsonObject)

        // 3. /v1/chat/completions with full json_schema (canonical compact sorted-keys serialization)
        let chatSchemaResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "test",
                "messages": [["role": "user", "content": "compute"]],
                "response_format": [
                    "type": "json_schema",
                    "json_schema": [
                        "name": "math_answer",
                        "description": "Arithmetic result",
                        "strict": true,
                        "schema": [
                            "type": "object",
                            "required": ["answer"],
                            "properties": [
                                "answer": ["type": "integer"],
                            ],
                        ],
                    ],
                ],
            ]
        )
        #expect(chatSchemaResp.statusCode == 200)
        let expectedSchema = #"{"properties":{"answer":{"type":"integer"}},"required":["answer"],"type":"object"}"#
        #expect(
            await backend.lastRequest()?.responseFormat
                == .jsonSchema(
                    name: "math_answer",
                    description: "Arithmetic result",
                    schemaJSON: expectedSchema,
                    strict: true
                )
        )

        // 4. /v1/chat/completions malformed response_format cases -> HTTP 400
        let malformedChatPayloads: [[String: Any]] = [
            ["model": "test", "messages": [["role": "user", "content": "hi"]], "response_format": "json_object"],
            ["model": "test", "messages": [["role": "user", "content": "hi"]], "response_format": ["type": "xml"]],
            ["model": "test", "messages": [["role": "user", "content": "hi"]], "response_format": ["type": "json_schema"]],
            [
                "model": "test",
                "messages": [["role": "user", "content": "hi"]],
                "response_format": ["type": "json_schema", "json_schema": ["name": "missing_schema"]],
            ],
            [
                "model": "test",
                "messages": [["role": "user", "content": "hi"]],
                "response_format": [
                    "type": "json_schema",
                    "json_schema": ["name": "bad_strict", "schema": ["type": "object"], "strict": "true"],
                ],
            ],
        ]
        for body in malformedChatPayloads {
            let bad = try await Self.request(
                session: session,
                address: address,
                method: "POST",
                path: "/v1/chat/completions",
                jsonBody: body
            )
            #expect(bad.statusCode == 400)
        }

        // 5. /v1/responses with text.format = text / json_object / json_schema
        let respText = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/responses",
            jsonBody: [
                "model": "test",
                "input": "hello",
                "text": ["format": ["type": "text"]],
            ]
        )
        #expect(respText.statusCode == 200)
        #expect(await backend.lastRequest()?.responseFormat == nil)

        let respJsonObj = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/responses",
            jsonBody: [
                "model": "test",
                "input": "hello",
                "text": ["format": ["type": "json_object"]],
            ]
        )
        #expect(respJsonObj.statusCode == 200)
        #expect(await backend.lastRequest()?.responseFormat == .jsonObject)

        let respJsonSchema = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/responses",
            jsonBody: [
                "model": "test",
                "input": "compute",
                "text": [
                    "format": [
                        "type": "json_schema",
                        "name": "codex_result",
                        "strict": true,
                        "schema": [
                            "type": "object",
                            "properties": ["ok": ["type": "boolean"]],
                            "required": ["ok"],
                        ],
                    ],
                ],
            ]
        )
        #expect(respJsonSchema.statusCode == 200)
        #expect(
            await backend.lastRequest()?.responseFormat
                == .jsonSchema(
                    name: "codex_result",
                    description: nil,
                    schemaJSON: #"{"properties":{"ok":{"type":"boolean"}},"required":["ok"],"type":"object"}"#,
                    strict: true
                )
        )

        // 6. /v1/responses malformed text.format -> HTTP 400
        let badRespSchema = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/responses",
            jsonBody: [
                "model": "test",
                "input": "compute",
                "text": ["format": ["type": "json_schema", "name": "missing_schema"]],
            ]
        )
        #expect(badRespSchema.statusCode == 400)
    }

    // MARK: - Multi-Turn Reasoning & Tool Calls Preservation Across Protocols

    @Test("POST /v1/chat/completions, /v1/responses, and /v1/messages preserve multi-turn reasoning and tool_calls history")
    func multiTurnReasoningAndToolCallsHistory() async throws {
        let session = Self.makeSession()
        let backend = MockInferenceBackend()
        let (server, address, _) = try await Self.startTestServer(backend: backend)
        defer { Task { await server.stop() } }

        // 1. /v1/chat/completions: reasoning_content, reasoning fallback, reasoning_text fallback,
        // empty reasoning -> nil, function tool_calls (string / dict / omitted args / omitted id), Pi custom tool_calls, and tool role without name.
        let chatResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/chat/completions",
            jsonBody: [
                "model": "test",
                "messages": [
                    ["role": "user", "content": "Inspect files"],
                    [
                        "role": "assistant",
                        "content": "Checking files.",
                        "reasoning_content": "First read main.swift.",
                        "tool_calls": [
                            [
                                "id": "call_read_1",
                                "type": "function",
                                "function": ["name": "read", "arguments": #"{"path":"main.swift","limit":20}"#],
                            ],
                            [
                                "type": "function",
                                "function": ["name": "stat", "arguments": ["path": "main.swift", "follow": true]],
                            ],
                            [
                                "id": "call_empty",
                                "type": "function",
                                "function": ["name": "pwd"],
                            ],
                            [
                                "id": "call_custom",
                                "type": "custom",
                                "custom": ["name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"],
                            ],
                        ],
                    ],
                    ["role": "tool", "tool_call_id": "call_read_1", "content": "print(1)"],
                    ["role": "assistant", "reasoning": "Fallback reasoning.", "content": "Part 1"],
                    ["role": "user", "content": "Continue"],
                    ["role": "assistant", "reasoning_content": "", "reasoning_text": "Third fallback.", "content": "Part 2"],
                    ["role": "user", "content": "Final"],
                    ["role": "assistant", "reasoning_content": "", "content": "Empty reasoning"],
                    ["role": "user", "content": "Done?"],
                ],
            ]
        )
        #expect(chatResp.statusCode == 200)
        let chatRecorded = try #require(await backend.lastRequest())
        #expect(chatRecorded.messages.count == 9)
        let a1 = chatRecorded.messages[1]
        #expect(a1.role == "assistant")
        #expect(a1.content == "Checking files.")
        #expect(a1.reasoningContent == "First read main.swift.")
        #expect(a1.toolCalls.count == 4)
        #expect(a1.toolCalls[0] == ParsedToolCall(id: "call_read_1", name: "read", argumentsJSON: #"{"path":"main.swift","limit":20}"#))
        #expect(a1.toolCalls[1].id.hasPrefix("call_"))
        #expect(a1.toolCalls[1].name == "stat")
        #expect(a1.toolCalls[1].argumentsJSON == #"{"follow":true,"path":"main.swift"}"#)
        #expect(a1.toolCalls[2] == ParsedToolCall(id: "call_empty", name: "pwd", argumentsJSON: "{}"))
        #expect(a1.toolCalls[3] == ParsedToolCall(id: "call_custom", name: "apply_patch", argumentsJSON: "*** Begin Patch\n*** End Patch"))
        #expect(chatRecorded.messages[2] == ChatMessage(role: "tool", content: "print(1)", name: nil, toolCallId: "call_read_1"))
        #expect(chatRecorded.messages[3].reasoningContent == "Fallback reasoning.")
        #expect(chatRecorded.messages[5].reasoningContent == "Third fallback.")
        #expect(chatRecorded.messages[7].reasoningContent == nil)

        // 2. /v1/responses: reasoning (summary + content), commentary + parallel function_call items, standalone reasoning + function_call, and function_call_output.
        let responsesResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/responses",
            jsonBody: [
                "model": "test",
                "input": [
                    ["role": "user", "content": "Check a and b"],
                    ["type": "reasoning", "summary": [["type": "summary_text", "text": "Plan step 1"]]],
                    ["type": "message", "role": "assistant", "content": [["type": "output_text", "text": "Opening both."]]],
                    ["type": "function_call", "call_id": "fc_1", "name": "read", "arguments": #"{"path":"a"}"#],
                    ["type": "function_call", "id": "fc_2", "name": "read", "arguments": ["path": "b"]],
                    ["type": "function_call_output", "call_id": "fc_1", "output": "content a"],
                    ["type": "function_call_output", "call_id": "fc_2", "output": "content b"],
                    ["type": "reasoning", "content": [["type": "reasoning_text", "text": "Now inspect c"]]],
                    ["type": "function_call", "call_id": "fc_3", "name": "read", "arguments": #"{"path":"c"}"#],
                    ["type": "function_call_output", "call_id": "fc_3", "output": "content c"],
                ],
            ]
        )
        #expect(responsesResp.statusCode == 200)
        let respRecorded = try #require(await backend.lastRequest())
        #expect(respRecorded.messages.count == 6)
        #expect(respRecorded.messages[0] == ChatMessage(role: "user", content: "Check a and b"))
        #expect(respRecorded.messages[1].role == "assistant")
        #expect(respRecorded.messages[1].content == "Opening both.")
        #expect(respRecorded.messages[1].reasoningContent == "Plan step 1")
        #expect(respRecorded.messages[1].toolCalls == [
            ParsedToolCall(id: "fc_1", name: "read", argumentsJSON: #"{"path":"a"}"#),
            ParsedToolCall(id: "fc_2", name: "read", argumentsJSON: #"{"path":"b"}"#),
        ])
        #expect(respRecorded.messages[2] == ChatMessage(role: "tool", content: "content a", toolCallId: "fc_1"))
        #expect(respRecorded.messages[3] == ChatMessage(role: "tool", content: "content b", toolCallId: "fc_2"))
        #expect(respRecorded.messages[4] == ChatMessage(
            role: "assistant",
            content: "",
            reasoningContent: "Now inspect c",
            toolCalls: [ParsedToolCall(id: "fc_3", name: "read", argumentsJSON: #"{"path":"c"}"#)]
        ))
        #expect(respRecorded.messages[5] == ChatMessage(role: "tool", content: "content c", toolCallId: "fc_3"))

        // 3. /v1/messages: Anthropic thinking + text + tool_use blocks and tool_result blocks.
        let anthropicResp = try await Self.request(
            session: session,
            address: address,
            method: "POST",
            path: "/v1/messages",
            jsonBody: [
                "model": "test",
                "max_tokens": 256,
                "messages": [
                    ["role": "user", "content": "Read foo.swift"],
                    [
                        "role": "assistant",
                        "content": [
                            ["type": "thinking", "thinking": "Need to read foo.swift first."],
                            ["type": "text", "text": "Reading foo.swift."],
                            ["type": "tool_use", "id": "toolu_01", "name": "read", "input": ["path": "foo.swift", "limit": 5]],
                        ],
                    ],
                    [
                        "role": "user",
                        "content": [
                            ["type": "tool_result", "tool_use_id": "toolu_01", "content": "let a = 1"],
                        ],
                    ],
                    [
                        "role": "assistant",
                        "content": [
                            ["type": "thinking", "thinking": "Now call stat with no visible text."],
                            ["type": "tool_use", "id": "toolu_02", "name": "stat", "input": ["path": "foo.swift"]],
                        ],
                    ],
                    [
                        "role": "user",
                        "content": [
                            ["type": "tool_result", "tool_use_id": "toolu_02", "content": [["type": "text", "text": "12 bytes"]]],
                            ["type": "text", "text": "Summarize"],
                        ],
                    ],
                ],
            ]
        )
        #expect(anthropicResp.statusCode == 200)
        let anthRecorded = try #require(await backend.lastRequest())
        #expect(anthRecorded.messages.count == 6)
        #expect(anthRecorded.messages[1] == ChatMessage(
            role: "assistant",
            content: "Reading foo.swift.",
            reasoningContent: "Need to read foo.swift first.",
            toolCalls: [ParsedToolCall(id: "toolu_01", name: "read", argumentsJSON: #"{"limit":5,"path":"foo.swift"}"#)]
        ))
        #expect(!anthRecorded.messages[1].content.contains("<tool_use"))
        #expect(anthRecorded.messages[2] == ChatMessage(role: "tool", content: "let a = 1", toolCallId: "toolu_01"))
        #expect(anthRecorded.messages[3] == ChatMessage(
            role: "assistant",
            content: "",
            reasoningContent: "Now call stat with no visible text.",
            toolCalls: [ParsedToolCall(id: "toolu_02", name: "stat", argumentsJSON: #"{"path":"foo.swift"}"#)]
        ))
        #expect(anthRecorded.messages[4] == ChatMessage(role: "tool", content: "12 bytes", toolCallId: "toolu_02"))
        #expect(anthRecorded.messages[5] == ChatMessage(role: "user", content: "Summarize"))
    }
}
