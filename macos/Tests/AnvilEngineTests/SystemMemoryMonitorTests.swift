import AnvilEngine
import Foundation
import Testing

@Suite
struct SystemMemoryMonitorTests {
    @Test
    func hostMemoryAndSwap() throws {
        let status = SystemMemoryMonitor.snapshot()
        #expect(status.totalBytes > 0)
        #expect(status.totalBytes == Int64(ProcessInfo.processInfo.physicalMemory))
        #expect(
            status.usedBytes == min(status.totalBytes, status.appBytes + status.wiredBytes + status.compressedBytes))
        #expect(status.availableBytes + status.usedBytes == status.totalBytes)
        #expect(status.cachedFilesBytes >= 0)
        #expect(status.freeBytes >= 0)
        #expect(["normal", "warning", "critical", "unknown"].contains(status.pressure))
        let percent = try #require(status.freePercent)
        #expect((0...100).contains(percent))
        #expect(status.swapUsedBytes >= 0)
        #expect(status.swapFreeBytes >= 0)
        #expect(status.swapTotalBytes == status.swapUsedBytes + status.swapFreeBytes)
    }
}
