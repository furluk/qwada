// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include "qwada/core/vmm.hpp"

#include <cuda_runtime.h>
#include <cuda.h>

namespace qwada::core::vmm {
namespace {
struct Fns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                               unsigned long long) = nullptr;
    CUresult (CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (CUDAAPI* map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    bool ok = false;
};

template <class F> bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

const Fns& fns() {
    static const Fns v = [] {
        Fns x;
        x.ok = entry("cuDeviceGet", x.device_get) && entry("cuDeviceGetAttribute", x.attribute) &&
               entry("cuMemGetAllocationGranularity", x.granularity) && entry("cuMemAddressReserve", x.reserve) &&
               entry("cuMemAddressFree", x.address_free) && entry("cuMemCreate", x.create) &&
               entry("cuMemRelease", x.release) && entry("cuMemMap", x.map) && entry("cuMemUnmap", x.unmap) &&
               entry("cuMemSetAccess", x.set_access);
        return x;
    }();
    return v;
}

int current_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
}

CUmemAllocationProp device_prop(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    return prop;
}
}  // namespace

bool supported() {
    const Fns& v = fns();
    int supported = 0;
    CUdevice cu = 0;
    return v.ok && v.device_get(&cu, current_device()) == CUDA_SUCCESS &&
           v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS &&
           supported != 0;
}

uint64_t granularity() {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const CUmemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return (uint64_t) g;
}

uint8_t* reserve(uint64_t bytes) {
    const Fns& v = fns();
    CUdeviceptr va = 0;
    if (!v.ok || v.reserve(&va, (size_t) bytes, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
    return reinterpret_cast<uint8_t*>(va);
}

void release_range(uint8_t* va, uint64_t bytes) {
    const Fns& v = fns();
    if (v.ok && va != nullptr && bytes > 0) v.address_free(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
}

Transfer::Transfer(uint64_t granule, uint64_t limit) : granule_(granule), limit_(limit) {
    if (granule_ && limit_ >= granule_) device_ = current_device();
}

Transfer::~Transfer() { clear(); }

void Transfer::clear() {
    for (auto h : handles_) fns().release(h);
    handles_.clear();
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* oom, Transfer* pages) {
    if (oom) *oom = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const int dev = current_device();
    const CUmemAllocationProp prop = device_prop(dev);
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    CUmemGenericAllocationHandle h = 0;
    const bool reuse = pages && pages->granule_ == bytes && pages->device_ == dev && !pages->handles_.empty();
    if (reuse) {
        h = pages->handles_.back();
        pages->handles_.pop_back();
    } else {
        // A larger mapping cannot use the individual handles. Free them before requesting new backing.
        if (pages) pages->clear();
        const CUresult status = v.create(&h, (size_t) bytes, &prop, 0);
        if (status != CUDA_SUCCESS) {
            if (oom) *oom = status == CUDA_ERROR_OUT_OF_MEMORY;
            return 0;
        }
    }
    const CUresult mapped = v.map(p, (size_t) bytes, 0, h, 0);
    if (mapped != CUDA_SUCCESS) {
        const CUresult released = v.release(h);
        if (oom) *oom = mapped == CUDA_ERROR_OUT_OF_MEMORY && released == CUDA_SUCCESS;
        return 0;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const CUresult granted = v.set_access(p, (size_t) bytes, &access, 1);
    if (granted != CUDA_SUCCESS) {
        const CUresult unmapped = v.unmap(p, (size_t) bytes);
        const CUresult released = v.release(h);
        if (oom) *oom = granted == CUDA_ERROR_OUT_OF_MEMORY && unmapped == CUDA_SUCCESS && released == CUDA_SUCCESS;
        return 0;
    }
    if (reuse) pages->reused_ += bytes;
    return (unsigned long long) h;
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle, Transfer* pages) {
    const Fns& v = fns();
    if (!v.ok || handle == 0) return false;
    if (v.unmap(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes) != CUDA_SUCCESS) return false;
    if (pages && bytes == pages->granule_ && pages->bytes() + bytes <= pages->limit_ &&
        current_device() == pages->device_) {
        pages->handles_.push_back(handle);
        return true;
    }
    return v.release((CUmemGenericAllocationHandle) handle) == CUDA_SUCCESS;
}

}  // namespace qwada::core::vmm
