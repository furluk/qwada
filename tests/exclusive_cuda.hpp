#pragma once

#include "qwada/core/device.hpp"
#include "qwada/platform/gpu.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>

namespace qwada::test {
inline bool claim_cuda() {
    for (const auto& note : qwada::platform::cuda_recover()) std::printf("%s\n", note.c_str());
    int dev = 0;
    std::string bus, note, err = "no PCI bus id";
    if (cudaGetDevice(&dev) != cudaSuccess || !qwada::core::device_pci_bus_id(dev, bus) ||
        !qwada::platform::cuda_claim(bus, note, err)) {
        std::printf("CUDA claim failed: %s\n", err.c_str());
        return false;
    }
    std::printf("--exclusive-cuda %s\n", note.empty() ? bus.c_str() : note.c_str());
    return true;
}
}  // namespace qwada::test
