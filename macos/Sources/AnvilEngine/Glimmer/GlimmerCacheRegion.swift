/// A head-major cache plane borrowed for synchronous snapshot I/O.
struct GlimmerCacheRegion {
    let name: String
    let pointer: UnsafeMutableRawPointer
    let heads: Int
    let capacity: Int
    let bytesPerRow: Int
    let ring: Bool
}
