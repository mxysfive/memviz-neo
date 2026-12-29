// The allocator invokes this callback under its lock. Never call Python,
// allocate, or acquire a lock here. The tracker outlives individual captures.
#include <atomic>
#include <mutex>
#ifdef MEMVIZ_NPU
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
namespace allocator = c10_npu::NPUCachingAllocator;
#else
#include <c10/cuda/CUDACachingAllocator.h>
namespace allocator = c10::cuda::CUDACachingAllocator;
#endif

namespace {
std::atomic<uint64_t> count{0};
std::atomic<int> device{-1};
std::once_flag installed;
}

extern "C" int start_cursor(int index) noexcept {
    try {
        std::call_once(installed, [] {
            allocator::attachAllocatorTraceTracker([](const allocator::TraceEntry& entry) {
                if (entry.action_ == allocator::TraceEntry::SNAPSHOT) return;
#ifdef MEMVIZ_NPU
                if (entry.action_ == allocator::TraceEntry::WORKSPACE_SNAPSHOT) return;
#endif
                if (entry.device_ == device.load(std::memory_order_relaxed))
                    count.fetch_add(1, std::memory_order_relaxed);
            });
        });
        count.store(0);
        device.store(index);
        return 0;
    } catch (...) {
        return -1;
    }
}
extern "C" void stop_cursor() { device.store(-1); }
extern "C" uint64_t read_cursor() { return count.load(); }
