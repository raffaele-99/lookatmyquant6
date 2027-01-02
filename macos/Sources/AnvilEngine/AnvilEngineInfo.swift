import CAnvilGlimmer
import CAnvilMetalCore
import CAnvilMistral5
import CAnvilQwen4
import Foundation

/// Entry point namespace for the native zero-Python Anvil Metal 4.1 inference engine.
public enum AnvilEngineInfo {
    /// Returns true if the local Apple Silicon GPU supports Metal 4.
    public static func supportsMetal4() -> Bool {
        guard let ctx = lamq_metal_create(nil) else { return false }
        defer { lamq_metal_destroy(ctx) }
        return lamq_metal_supports_metal4(ctx) != 0
    }
}
