import AnvilCore
import AnvilEngine
import Foundation

/// Implements health, telemetry, capacity, cache, profile, model lifecycle, settings, and tokenization routes.
public enum ManagementRoutes {
    /// Callback invoked by management routes to initiate a background model load or swap.
    public typealias ModelReloadHandler = @Sendable (AnvilConfiguration) async -> Void

    // MARK: - Health & Status

    /// Handles `GET /health`. Returns HTTP 200 when ready, or HTTP 503 with the current phase otherwise.
    public static func handleHealth(state: ServerState) async -> HTTPResponse {
        let phase = await state.currentPhase()
        if phase == .ready {
            return encodeJSONObject(["status": "ok", "phase": phase.rawValue], status: 200)
        }
        return encodeJSONObject(["status": "unavailable", "phase": phase.rawValue], status: 503)
    }

    /// Handles `GET /v1/status`, returning the exact `AnvilCore.ServerStatus` JSON schema.
    public static func handleStatus(state: ServerState) async -> HTTPResponse {
        let status = await state.buildServerStatus()
        return .json(status: 200, status)
    }

    // MARK: - Capacity

    /// Handles `GET /v1/capacity`.
    public static func handleGetCapacity(state: ServerState) async -> HTTPResponse {
        let cap = await state.currentCapacity()
        return .json(status: 200, CapacityResponse(capacity: cap))
    }

    /// Handles `POST /v1/capacity`.
    public static func handlePostCapacity(request: HTTPRequest, state: ServerState) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        guard let requested = parseCapacityBody(request.body) else {
            return .error(status: 400, type: "invalid_request_error", message: "Field 'capacity' must be an integer.")
        }
        let applied = await state.setCapacity(requested)
        return .json(status: 200, CapacityResponse(capacity: applied))
    }

    // MARK: - Prompt Cache Clear

    /// Handles `POST /v1/cache/clear`.
    public static func handleClearCache(state: ServerState) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        do {
            let result = try await state.clearPromptCache()
            return .json(status: 200, result)
        } catch AnvilEngineError.serverBusy {
            return .error(status: 409, type: "conflict", message: "Cannot clear prompt cache while inference is active.")
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    // MARK: - Profiles

    /// Handles `GET /v1/profiles`.
    public static func handleGetProfiles(state: ServerState) async -> HTTPResponse {
        let (profiles, activeProfile) = await state.listProfiles()
        struct ProfilesPayload: Encodable {
            let activeProfile: String?
            let profiles: [ServerProfile]

            enum CodingKeys: String, CodingKey {
                case activeProfile = "active_profile"
                case profiles
            }
        }
        return .json(status: 200, ProfilesPayload(activeProfile: activeProfile, profiles: profiles))
    }

    /// Handles `POST /v1/profiles`.
    public static func handlePostProfiles(request: HTTPRequest, state: ServerState) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        let currentConfig = await state.currentConfiguration()
        let profile: ServerProfile
        do {
            profile = try parseProfileBody(request.body, currentConfig: currentConfig)
        } catch let err as RouteValidationError {
            return .error(status: 400, type: "invalid_request_error", message: err.message)
        } catch {
            return .error(status: 400, type: "invalid_request_error", message: "Invalid profile JSON payload.")
        }

        do {
            let saved = try await state.upsertProfile(profile)
            return .json(status: 200, saved)
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    /// Handles `DELETE /v1/profiles/{id}`.
    public static func handleDeleteProfile(id: String, state: ServerState) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        do {
            let removed = try await state.deleteProfile(id: id)
            guard removed else {
                return .error(status: 404, type: "not_found", message: "Profile '\(id)' not found.")
            }
            return encodeJSONObject(["deleted": ServerProfile.normalizeId(id)])
        } catch AnvilEngineError.serverBusy {
            return .error(status: 409, type: "conflict", message: "Cannot delete profile during active generation or model transition.")
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    /// Handles `POST /v1/profiles/{id}/apply`.
    public static func handleApplyProfile(
        id: String,
        state: ServerState,
        onModelReload: ModelReloadHandler?
    ) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        do {
            guard let applied = try await state.applyProfileToConfiguration(id: id) else {
                return .error(status: 404, type: "not_found", message: "Profile '\(id)' not found.")
            }
            let guardResult = VolumeInspector.validateStorage(for: applied.config)
            if !guardResult.isOK {
                return .error(
                    status: 400,
                    type: "storage_guard_blocked",
                    message: guardResult.userMessage ?? "Storage validation failed."
                )
            }

            if let onModelReload {
                await onModelReload(applied.config)
                return encodeJSONObject(
                    [
                        "status": "loading",
                        "active_profile": applied.profile.id,
                        "model": applied.config.model,
                    ],
                    status: 202
                )
            }

            return encodeJSONObject(
                [
                    "status": "applied",
                    "active_profile": applied.profile.id,
                    "model": applied.config.model,
                ],
                status: 200
            )
        } catch AnvilEngineError.serverBusy {
            return .error(status: 409, type: "conflict", message: "Cannot apply profile during active generation or model transition.")
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    // MARK: - Model Lifecycle (Load / Unload)

    /// Handles `POST /v1/models/load` and `POST /v1/model/load`.
    public static func handleModelLoad(
        request: HTTPRequest,
        state: ServerState,
        onModelReload: ModelReloadHandler?
    ) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        if await state.isBusyOrTransitioning() {
            return .error(status: 409, type: "conflict", message: "Server is busy or already transitioning models.")
        }
        guard let onModelReload else {
            return .error(status: 501, type: "not_implemented", message: "Dynamic model loader is not configured on this server.")
        }

        let currentConfig = await state.currentConfiguration()
        let nextConfig: AnvilConfiguration
        do {
            nextConfig = try parseModelLoadBody(request.body, base: currentConfig)
        } catch let err as RouteValidationError {
            return .error(status: 400, type: "invalid_request_error", message: err.message)
        } catch {
            return .error(status: 400, type: "invalid_request_error", message: "Malformed model load request.")
        }

        let guardResult = VolumeInspector.validateStorage(for: nextConfig)
        if !guardResult.isOK {
            return .error(
                status: 400,
                type: "storage_guard_blocked",
                message: guardResult.userMessage ?? "Storage validation failed."
            )
        }

        await state.updateConfiguration(nextConfig)
        await onModelReload(nextConfig)

        return encodeJSONObject(
            [
                "status": "loading",
                "model": nextConfig.model,
            ],
            status: 202
        )
    }

    /// Handles `POST /v1/models/unload` and `POST /v1/model/unload`.
    public static func handleModelUnload(state: ServerState) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        do {
            let freedBytes = try await state.unloadBackend()
            return encodeJSONObject([
                "status": "unloaded",
                "freed_bytes": freedBytes,
            ])
        } catch AnvilEngineError.serverBusy {
            return .error(status: 409, type: "conflict", message: "Cannot unload model during active generation or model transition.")
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    // MARK: - Live Settings

    /// Handles `GET /v1/settings`.
    public static func handleGetSettings(state: ServerState) async -> HTTPResponse {
        let snapshot = await state.settingsSnapshot()
        return .json(status: 200, snapshot)
    }

    /// Handles `PATCH /v1/settings` and `POST /v1/settings`.
    public static func handlePatchSettings(request: HTTPRequest, state: ServerState) async -> HTTPResponse {
        guard state.managementEnabled else {
            return managementDisabledResponse()
        }
        let patch: SettingsPatch
        do {
            patch = try parseSettingsPatchBody(request.body)
        } catch let err as RouteValidationError {
            return .error(status: 400, type: "invalid_request_error", message: err.message)
        } catch {
            return .error(status: 400, type: "invalid_request_error", message: "Invalid settings JSON payload.")
        }

        do {
            let updated = try await state.applySettingsPatch(patch)
            return .json(status: 200, updated)
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    // MARK: - Tokenization

    /// Handles `POST /tokenize` and `POST /v1/tokenize`.
    public static func handleTokenize(request: HTTPRequest, state: ServerState) async -> HTTPResponse {
        guard let backend = await state.activeBackend() else {
            return .error(status: 503, type: "model_unloaded", message: "No model is currently loaded.")
        }
        guard let (text, addSpecial) = parseTokenizeBody(request.body) else {
            return .error(status: 400, type: "invalid_request_error", message: "Field 'content' (string) is required.")
        }
        do {
            let tokens = try await backend.tokenize(text, addSpecial: addSpecial)
            return encodeJSONObject([
                "tokens": tokens,
                "count": tokens.count,
            ])
        } catch let engineError as AnvilEngineError {
            return OpenAIProtocol.responseForEngineError(engineError)
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    /// Handles `POST /detokenize` and `POST /v1/detokenize`.
    public static func handleDetokenize(request: HTTPRequest, state: ServerState) async -> HTTPResponse {
        guard let backend = await state.activeBackend() else {
            return .error(status: 503, type: "model_unloaded", message: "No model is currently loaded.")
        }
        guard let tokens = parseDetokenizeBody(request.body) else {
            return .error(status: 400, type: "invalid_request_error", message: "Field 'tokens' ([Int]) is required.")
        }
        do {
            let text = try await backend.detokenize(tokens)
            return encodeJSONObject([
                "content": text,
            ])
        } catch let engineError as AnvilEngineError {
            return OpenAIProtocol.responseForEngineError(engineError)
        } catch {
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    // MARK: - Synchronous Body Parsers

    private struct RouteValidationError: Error {
        let message: String
    }

    private static func managementDisabledResponse() -> HTTPResponse {
        .error(status: 403, type: "forbidden", message: "Management endpoints are restricted to loopback servers.")
    }

    private static func parseCapacityBody(_ data: Data) -> Int? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        if let cap = root["capacity"] as? Int {
            return cap
        }
        if let num = root["capacity"] as? NSNumber {
            return num.intValue
        }
        return nil
    }

    private static func parseProfileBody(_ data: Data, currentConfig: AnvilConfiguration) throws -> ServerProfile {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RouteValidationError(message: "Request body must be a JSON object.")
        }
        if (root["from_current"] as? Bool) == true {
            let name = (root["name"] as? String) ?? ""
            let id = root["id"] as? String
            guard let captured = currentConfig.captureProfile(name: name, id: id) else {
                throw RouteValidationError(message: "Field 'name' or 'id' must yield a valid profile slug.")
            }
            return captured
        }
        return try JSONDecoder().decode(ServerProfile.self, from: data)
    }

    private static func parseModelLoadBody(_ data: Data, base: AnvilConfiguration) throws -> AnvilConfiguration {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RouteValidationError(message: "Request body must be a JSON object.")
        }
        guard let model = (root["model"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !model.isEmpty
        else {
            throw RouteValidationError(message: "Field 'model' is required.")
        }
        var updated = base
        updated.model = model
        if let modelId = root["model_id"] as? String {
            updated.modelId = modelId
        } else if root["model_id"] is NSNull {
            updated.modelId = nil
        }
        if let context = (root["context"] as? NSNumber)?.intValue, context > 0 {
            updated.context = context
        }
        if let globalKv = root["global_kv"] as? String {
            updated.globalKv = globalKv
        }
        if let drafter = root["drafter"] as? String {
            updated.drafter = (drafter == "auto") ? nil : drafter
        } else if root["drafter"] is NSNull {
            updated.drafter = nil
        }
        if let effort = root["reasoning_effort"] as? String {
            updated.reasoningEffort = effort
        }
        if let preset = root["preset"] as? String {
            updated.preset = preset
        }
        if let routerMode = root["router_mode"] as? String {
            updated.routerMode = routerMode
        }
        if let anePrefill = root["ane_prefill"] as? String {
            updated.anePrefill = anePrefill
        }
        if let sparseK = (root["global_sparse_k"] as? NSNumber)?.intValue {
            updated.globalSparseK = sparseK
        }
        if let swift = root["swift"] as? Bool {
            updated.swiftOverlay = swift
        }
        updated.activeProfile = nil
        return updated
    }

    private static func parseSettingsPatchBody(_ data: Data) throws -> SettingsPatch {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RouteValidationError(message: "Request body must be a JSON object.")
        }

        let capacity = (root["capacity"] as? NSNumber)?.intValue
        let reasoningEffort = root["reasoning_effort"] as? String
        let repeatGuard = root["repeat_guard"] as? Bool
        let resetSampling = (root["reset_sampling"] as? Bool) ?? false

        func optionalDouble(_ key: String) -> Double?? {
            guard root.keys.contains(key) else { return nil }
            if root[key] is NSNull { return .some(nil) }
            if let num = root[key] as? NSNumber { return .some(num.doubleValue) }
            return nil
        }

        func optionalInt(_ key: String) -> Int?? {
            guard root.keys.contains(key) else { return nil }
            if root[key] is NSNull { return .some(nil) }
            if let num = root[key] as? NSNumber { return .some(num.intValue) }
            return nil
        }

        func optionalUInt64(_ key: String) -> UInt64?? {
            guard root.keys.contains(key) else { return nil }
            if root[key] is NSNull { return .some(nil) }
            if let num = root[key] as? NSNumber, num.int64Value >= 0 {
                return .some(UInt64(num.int64Value))
            }
            return nil
        }

        return SettingsPatch(
            capacity: capacity,
            reasoningEffort: reasoningEffort,
            repeatGuard: repeatGuard,
            resetSampling: resetSampling,
            temp: optionalDouble("temp"),
            topP: optionalDouble("top_p"),
            topK: optionalInt("top_k"),
            minP: optionalDouble("min_p"),
            maxTokens: optionalInt("max_tokens"),
            seed: optionalUInt64("seed"),
            contextLength: (root["context_length"] as? NSNumber)?.intValue
        )
    }

    private static func parseTokenizeBody(_ data: Data) -> (text: String, addSpecial: Bool)? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        guard let text = (root["content"] as? String) ?? (root["text"] as? String) else {
            return nil
        }
        let addSpecial = (root["add_special"] as? Bool) ?? false
        return (text, addSpecial)
    }

    private static func parseDetokenizeBody(_ data: Data) -> [Int]? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        if let ints = root["tokens"] as? [Int] {
            return ints
        }
        if let numbers = root["tokens"] as? [NSNumber] {
            return numbers.map(\.intValue)
        }
        return nil
    }

    private static func encodeJSONObject(_ object: [String: Any], status: Int = 200) -> HTTPResponse {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]) else {
            return .error(status: 500, type: "internal_error", message: "Failed to serialize JSON response.")
        }
        return .jsonData(status: status, data: data)
    }
}
