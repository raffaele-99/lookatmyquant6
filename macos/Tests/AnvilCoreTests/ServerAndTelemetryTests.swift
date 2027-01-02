import AnvilCore
import Foundation
import Testing

@Suite("ServerStatus, TelemetryHistory, and ServerClient")
struct ServerAndTelemetryTests {
    @Test("ServerStatus decodes full telemetry payload including SystemMemoryStatus and RequestMetric")
    func serverStatusDecoding() throws {
        let json = """
        {
          "status": "ready",
          "phase": "ready",
          "pid": 4242,
          "uptime_seconds": 125.5,
          "model": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
          "model_id": "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
          "active_profile": "coding",
          "format": "glimmer-lamq-1",
          "swift_overlay": false,
          "drafter": "dflash2",
          "reasoning_effort": "medium",
          "available_reasoning_efforts": ["off", "low", "medium", "high"],
          "vision_supported": false,
          "management_enabled": true,
          "device_name": "Apple M4 Pro",
          "host": "127.0.0.1",
          "port": 5267,
          "context_length": 262144,
          "kv_mode": "q4_0",
          "mtp_enabled": true,
          "capacity": 80,
          "busy": false,
          "active_requests": 0,
          "requests_served": 3,
          "last_generation_tps": 64.2,
          "last_prefill_tps": 512.8,
          "ane_dispatches": 14,
          "memory": {
            "active_bytes": 14000000000,
            "peak_bytes": 15200000000,
            "cache_bytes": 512000000,
            "system_total_bytes": 25769803776,
            "recommended_working_set_bytes": 19327352832
          },
          "system_memory": {
            "total_bytes": 25769803776,
            "used_bytes": 18000000000,
            "app_bytes": 11000000000,
            "wired_bytes": 5000000000,
            "compressed_bytes": 2000000000,
            "cached_files_bytes": 4000000000,
            "free_bytes": 3769803776,
            "available_bytes": 7769803776,
            "swap_total_bytes": 2147483648,
            "swap_used_bytes": 134217728,
            "swap_free_bytes": 2013265920,
            "pressure": "normal",
            "free_percent": 68
          },
          "prompt_cache": {
            "enabled": true,
            "dir": "/Volumes/SampleSSD/Anvil/prompt-cache",
            "budget_gb": 20.0,
            "used_bytes": 1073741824,
            "snapshot_count": 4,
            "memory_entries": 1
          },
          "download": {
            "active": false,
            "completed_bytes": 0,
            "total_bytes": 0,
            "current_file": null
          },
          "recent_requests": [
            {
              "timestamp": 1735000000.5,
              "prompt_tokens": 1024,
              "cached_tokens": 512,
              "gen_tokens": 128,
              "prefill_tps": 512.8,
              "decode_tps": 64.2,
              "ttft_ms": 145.0,
              "total_ms": 2140.0,
              "cache_hit": true
            }
          ]
        }
        """

        let status = try JSONDecoder().decode(ServerStatus.self, from: Data(json.utf8))
        #expect(status.phase == .ready)
        #expect(!status.phase.isTransitioning)
        #expect(status.managementEnabled)
        #expect(!status.visionSupported)
        #expect(status.reasoningEffort == "medium")
        #expect(status.availableReasoningEfforts == ["off", "low", "medium", "high"])
        #expect(status.lastGenerationTps == 64.2)
        #expect(status.lastPrefillTps == 512.8)
        #expect(status.aneDispatches == 14)

        let sysMem = try #require(status.systemMemory)
        #expect(sysMem.totalBytes == 25_769_803_776)
        #expect(sysMem.swapUsedBytes == 134_217_728)
        #expect(sysMem.hasSwap)
        #expect(sysMem.pressure == "normal")
        #expect(sysMem.freePercent == 68)

        #expect(status.recentRequests.count == 1)
        let metric = try #require(status.recentRequests.first)
        #expect(metric.promptTokens == 1024)
        #expect(metric.cachedTokens == 512)
        #expect(metric.genTokens == 128)
        #expect(metric.cacheHit)
        #expect(metric.decodeTps == 64.2)
    }

    @Test("TelemetryHistory records genuine request completions without fake idle duplication and prunes at 15m")
    func telemetryHistoryDeduplicationAndPruning() {
        var history = TelemetryHistory()
        let base = Date(timeIntervalSince1970: 1_735_000_000)

        // Poll 1: idle, 0 requests served
        let idleStatus = ServerStatus(
            phase: .ready,
            requestsServed: 0,
            lastGenerationTps: nil,
            memory: MemoryStatus(activeBytes: 10_000_000_000),
            systemMemory: SystemMemoryStatus(swapUsedBytes: 0)
        )
        history.record(status: idleStatus, at: base)
        #expect(history.samples.count == 1)
        #expect(history.samples[0].decodeTps == nil)

        // Poll 2: request 1 completed
        let req1 = RequestMetric(
            timestamp: base.addingTimeInterval(5).timeIntervalSince1970,
            promptTokens: 512,
            genTokens: 64,
            prefillTps: 420.0,
            decodeTps: 58.5
        )
        let afterReq1 = ServerStatus(
            phase: .ready,
            requestsServed: 1,
            lastGenerationTps: 58.5,
            lastPrefillTps: 420.0,
            memory: MemoryStatus(activeBytes: 12_000_000_000),
            systemMemory: SystemMemoryStatus(swapUsedBytes: 1024),
            recentRequests: [req1]
        )
        history.record(status: afterReq1, at: base.addingTimeInterval(10))
        #expect(history.samples.count == 2)
        #expect(history.samples[1].decodeTps == 58.5)
        #expect(history.samples[1].prefillTps == 420.0)
        #expect(history.requestMetrics.count == 1)

        // Poll 3: idle again with the SAME stale lastGenerationTps & recentRequests — must NOT duplicate throughput!
        history.record(status: afterReq1, at: base.addingTimeInterval(20))
        #expect(history.samples.count == 3)
        #expect(history.samples[2].decodeTps == nil)
        #expect(history.samples[2].prefillTps == nil)
        #expect(history.throughputSamples(in: .oneMinute).count == 1)

        // Poll 4: 16 minutes later prunes samples older than 15 minutes
        let later = base.addingTimeInterval(16 * 60)
        let req2 = RequestMetric(
            timestamp: later.addingTimeInterval(-2).timeIntervalSince1970,
            promptTokens: 256,
            genTokens: 32,
            prefillTps: 600.0,
            decodeTps: 72.0
        )
        let afterReq2 = ServerStatus(
            phase: .ready,
            requestsServed: 2,
            lastGenerationTps: 72.0,
            lastPrefillTps: 600.0,
            memory: MemoryStatus(activeBytes: 13_000_000_000),
            recentRequests: [req1, req2]
        )
        history.record(status: afterReq2, at: later)
        #expect(history.samples.count == 1)
        #expect(history.samples[0].decodeTps == 72.0)
        #expect(history.peakActiveMemoryBytes(in: .fifteenMinutes) == 13_000_000_000)
        #expect(history.averageDecodeTps(in: .fiveMinutes) == 72.0)
    }

    @Test("ServerClient handles status, models probe, capacity, cache clear, profile apply, and unload")
    func serverClientEndpoints() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockAnvilURLProtocol.self]
        let session = URLSession(configuration: config)
        let client = ServerClient(session: session, timeout: 2.0, apiKey: "test-key")

        let appConfig = AnvilConfiguration(host: "127.0.0.1", port: 5267)

        let status = try await client.fetchStatus(from: appConfig)
        #expect(status.phase == .ready)
        #expect(status.capacity == 90)

        let probe = await client.probeModels(from: appConfig)
        #expect(probe.isReachable)
        #expect(probe.modelIds == ["Qwen4-35B-A3B-LookAtMyQuant-14.0GB"])
        #expect(probe.latencyMs != nil)

        let cap = try await client.setCapacity(70, on: appConfig)
        #expect(cap.capacity == 70)

        let cleared = try await client.clearPromptCache(on: appConfig)
        #expect(cleared.clearedBytes == 2048)
        #expect(cleared.removedFiles == 2)

        try await client.applyProfile(id: "coding", on: appConfig)
        try await client.unloadModel(on: appConfig)
    }
}

private final class MockAnvilURLProtocol: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool {
        true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        guard let url = request.url else { return }
        let path = url.path
        let payload: String
        let statusCode: Int

        switch path {
        case "/v1/status":
            statusCode = 200
            payload = #"{"status":"ready","phase":"ready","capacity":90}"#
        case "/v1/models":
            statusCode = 200
            payload = #"{"object":"list","data":[{"id":"Qwen4-35B-A3B-LookAtMyQuant-14.0GB"}]}"#
        case "/v1/capacity":
            statusCode = 200
            payload = #"{"capacity":70}"#
        case "/v1/cache/clear":
            statusCode = 200
            payload = #"{"cleared_bytes":2048,"removed_files":2}"#
        case "/v1/profiles/coding/apply":
            statusCode = 200
            payload = #"{"active_profile":"coding"}"#
        case "/v1/model/unload":
            statusCode = 200
            payload = #"{"status":"unloaded"}"#
        default:
            statusCode = 404
            payload = #"{"error":"not found"}"#
        }

        let response = HTTPURLResponse(
            url: url,
            statusCode: statusCode,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "application/json"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(payload.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
