// Obtain the active MLX queue from its public Metal extension interface.
#include <mlx/backend/metal/device.h>
#include <mlx/stream.h>
#import <Metal/Metal.h>

extern "C" void *q4_mlx_command_queue() noexcept {
    using namespace mlx::core;
    try {
        const auto stream = default_stream(Device(Device::gpu));
        void *raw = metal::get_command_encoder(stream).get_command_buffer();
        id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)raw;
        return (__bridge void *)buffer.commandQueue;
    } catch (...) {
        return nullptr;
    }
}
