// include/qwada/platform/gpu.hpp - the other programs on the engine's GPUs: what each holds there, and keeping their
// CUDA off the cards while the engine runs.
//
// Under a driver that pages device memory (`gpu_memory_pages`), another program's allocation on a full card makes the
// driver move memory of a process past its share to system RAM, and it stays there. These calls say who else is on a
// card and how much of this process's memory is still on it, and take the cards out of the driver's choice for CUDA
// programs started later.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwada::platform {

/// One process's memory on a GPU, from the OS's per-process GPU counters.
struct GpuProcess {
    int64_t pid = 0;
    std::string name;         ///< the executable's file name; empty when not asked for or the OS does not say
    uint64_t dedicated = 0;   ///< bytes in the card's own memory
    uint64_t shared = 0;      ///< bytes of system memory the card maps for it
};

/// The processes that have the GPU adapter `luid` open (the OS's adapter id, as the CUDA runtime reports it), with
/// what each holds there; `names` fills in the executable names. False where the OS keeps no such counters.
bool gpu_processes(uint64_t luid, std::vector<GpuProcess>& out, bool names);

/// Takes the GPU at PCI bus id `bus_id` ("0000:0C:00.0") out of the cards that CUDA programs started from now on may
/// use, until `cuda_release` or this process's exit. Call it once this process has started CUDA: the driver reads the
/// setting when a program does, so this process keeps the card. A marker file in the temp directory records each
/// claim, so a later `cuda_recover` puts back one that its process could not. A card that was out already stays as
/// it was, with `note` saying so. False with `err` where the driver has no such setting or refused the change.
bool cuda_claim(const std::string& bus_id, std::string& note, std::string& err);

/// Puts back what this process's claims changed. Runs at exit by itself; safe to call again.
void cuda_release();

/// Puts back the claims of processes that ended without doing so. One line per marker found: what was put back, or
/// which live process holds its card, or that the driver refused.
std::vector<std::string> cuda_recover();

/// The driver setting's list of excluded GPUs, entries joined by ';' ("none" or empty for no entry): whether an entry
/// names the card `entry` names, the list with it added, and the list without it. Plain text, for any platform.
bool cuda_list_has(const std::string& list, const std::string& entry);
std::string cuda_list_with(const std::string& list, const std::string& entry);
std::string cuda_list_without(const std::string& list, const std::string& entry);

}  // namespace qwada::platform
