import Foundation
import LookAtMyQuantCore
import XCTest

final class ServerStatusTests: XCTestCase {
    func testDecodesFullReadyStatusPayload() throws {
        let json = """
        {
          "status": "ready",
          "phase": "ready",
          "error": null,
          "pid": 12345,
          "uptime_seconds": 120.5,
          "model": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
          "model_id": "Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
          "model_path": "/path/to/snapshot",
          "format": "qwen4-packed-1",
          "swift_overlay": true,
          "device_name": "Apple M6",
          "host": "127.0.0.1",
          "port": 5267,
          "context_length": 262144,
          "kv_mode": "q8_0",
          "embed_mode": "stream",
          "prefill_chunk": 256,
          "mtp_enabled": true,
          "capacity": 70,
          "busy": false,
          "active_requests": 0,
          "requests_served": 14,
          "last_generation_tps": 47.2,
          "memory": {
            "active_bytes": 15784000000,
            "peak_bytes": 16385000000,
            "cache_bytes": 120000000,
            "system_total_bytes": 25769803776,
            "recommended_working_set_bytes": 19069665280
          },
          "prompt_cache": {
            "enabled": true,
            "dir": "/path/to/prompt-cache",
            "budget_gb": 20.0,
            "used_bytes": 4120000000,
            "snapshot_count": 6,
            "memory_entries": 0
          },
          "download": {
            "active": false,
            "completed_bytes": 0,
            "total_bytes": 0,
            "current_file": null
          }
        }
        """
        let status = try JSONDecoder().decode(ServerStatus.self, from: Data(json.utf8))
        XCTAssertEqual(status.phase, .ready)
        XCTAssertEqual(status.pid, 12345)
        XCTAssertEqual(status.uptimeSeconds, 120.5, accuracy: 0.01)
        XCTAssertEqual(status.modelId, "Qwen4-35B-A3B-LookAtMyQuant-14.0GB")
        XCTAssertTrue(status.swiftOverlay)
        XCTAssertEqual(status.deviceName, "Apple M6")
        XCTAssertEqual(status.host, "127.0.0.1")
        XCTAssertEqual(status.port, 5267)
        XCTAssertEqual(status.contextLength, 262_144)
        XCTAssertEqual(status.kvMode, "q8_0")
        XCTAssertEqual(status.mtpEnabled, true)
        XCTAssertEqual(status.capacity, 70)
        XCTAssertFalse(status.busy)
        XCTAssertEqual(status.requestsServed, 14)
        XCTAssertEqual(status.lastGenerationTps ?? 0, 47.2, accuracy: 0.01)
        XCTAssertEqual(status.memory?.activeBytes, 15_784_000_000)
        XCTAssertEqual(status.memory?.recommendedWorkingSetBytes, 19_069_665_280)
        XCTAssertEqual(status.promptCache?.enabled, true)
        XCTAssertEqual(status.promptCache?.snapshotCount, 6)
        XCTAssertEqual(status.download?.active, false)
        XCTAssertNil(status.download?.progress)
    }

    func testDecodesAllLifecyclePhases() throws {
        let phases: [(String, ServerPhase)] = [
            ("starting", .starting),
            ("downloading", .downloading),
            ("loading", .loading),
            ("warming_up", .warmingUp),
            ("ready", .ready),
            ("error", .error),
            ("unexpected_future_phase", .unknown),
        ]

        for (raw, expected) in phases {
            let json = """
            {
              "status": "\(raw)",
              "phase": "\(raw)",
              "error": \(raw == "error" ? "\"Out of memory\"" : "null"),
              "download": {
                "active": \(raw == "downloading" ? "true" : "false"),
                "completed_bytes": 5000000000,
                "total_bytes": 20000000000,
                "current_file": "model-00001.safetensors"
              }
            }
            """
            let decoded = try JSONDecoder().decode(ServerStatus.self, from: Data(json.utf8))
            XCTAssertEqual(decoded.phase, expected)
            if raw == "error" {
                XCTAssertEqual(decoded.error, "Out of memory")
            }
            if raw == "downloading" {
                XCTAssertEqual(decoded.download?.active, true)
                XCTAssertEqual(decoded.download?.progress ?? 0, 0.25, accuracy: 0.0001)
                XCTAssertEqual(decoded.download?.currentFile, "model-00001.safetensors")
            }
        }
    }

    func testDecodesCacheClearResponse() throws {
        let json = #"{"cleared_bytes": 4120000000, "removed_files": 6}"#
        let response = try JSONDecoder().decode(CacheClearResponse.self, from: Data(json.utf8))
        XCTAssertEqual(response.clearedBytes, 4_120_000_000)
        XCTAssertEqual(response.removedFiles, 6)
    }

    func testDecodesCapacityResponse() throws {
        let json = #"{"capacity": 60}"#
        let response = try JSONDecoder().decode(CapacityResponse.self, from: Data(json.utf8))
        XCTAssertEqual(response.capacity, 60)
    }
}
