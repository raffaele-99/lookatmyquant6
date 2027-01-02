import Foundation
import Testing

@testable import AnvilEngine

@Suite
struct CapacityControllerTests {
    @Test
    func targetPauses() {
        #expect(CapacityController.pause(for: .seconds(1), capacity: 100) == .zero)
        #expect(CapacityController.pause(for: .seconds(2), capacity: 80) == .milliseconds(500))
        #expect(CapacityController.pause(for: .seconds(1), capacity: 20) == .seconds(4))
        #expect(CapacityController.pause(for: .seconds(10), capacity: 20) == .seconds(15))
        #expect(CapacityController.pause(for: .seconds(-1), capacity: 50) == .zero)
    }

    @Test
    func validPercentagesAndFullSpeed() async throws {
        let controller = CapacityController(initial: 0)
        #expect(controller.capacity == 20)
        #expect(controller.setCapacity(47) == 50)
        #expect(controller.setCapacity(110) == 100)
        let elapsed = try await controller.pace(active: .seconds(60))
        #expect(elapsed == .zero)
    }

    @Test
    func liveUpdateInterruptsLongPause() async throws {
        let controller = CapacityController(initial: 20)
        let task = Task { try await controller.pace(active: .seconds(10)) }
        try await Task.sleep(for: .milliseconds(5))
        controller.setCapacity(100)
        let elapsed = try await task.value
        #expect(elapsed < .seconds(2))
    }

    @Test(arguments: [20, 100])
    func cancellation(percent: Int) async {
        let controller = CapacityController(initial: percent)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await controller.pace(active: .seconds(10))
        }
        await #expect(throws: CancellationError.self) { try await task.value }
    }

    @Test
    func cancelsPendingSleep() async throws {
        let controller = CapacityController(initial: 20)
        let task = Task { try await controller.pace(active: .seconds(10)) }
        try await Task.sleep(for: .milliseconds(5))
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
    }
}
