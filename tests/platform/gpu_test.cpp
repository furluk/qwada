// tests/platform/gpu_test.cpp - the GPU-sharing seams in basalt/platform/gpu.hpp. CPU only: the text of the driver
// setting's list, and the calls that must answer without a GPU. Nothing here changes the driver's settings: the claims
// tried name cards that are not there.
#include "basalt/platform/gpu.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("gpu %-64s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
}  // namespace

int main() {
    using namespace basalt::platform;
    const std::string ours = "id,2.0:268410DE,00000C00";
    const std::string full = "id,2.0:268410DE,00000C00,GF - (400,2,161) @ (24576)";
    const std::string other = "id,2.0:13BA10DE,00000200,GL - (272,7,162) @ (4096)";

    check(!cuda_list_has("", ours) && !cuda_list_has("none", ours), "an unset list and 'none' name no card");
    check(cuda_list_has(full, ours) && cuda_list_has(ours, full), "an entry names its card with or without the tail");
    check(cuda_list_has("id,2.0:268410de,00000c00", ours), "the hex digits' case does not matter");
    check(!cuda_list_has("id,2.0:268410DE,00000D00", ours), "another bus is another card");
    check(!cuda_list_has("id,2.0:268410DE", ours), "a device id alone names no card");
    check(cuda_list_has(other + " ; " + full, ours), "entries are found past the first, spaces around ';' aside");
    check(cuda_list_with("", ours) == ours && cuda_list_with("none", ours) == ours, "added to an empty list it is the list");
    check(cuda_list_with(other, ours) == other + ";" + ours, "added after the entries there, joined by ';'");
    check(cuda_list_with(other + ";" + full, ours) == other + ";" + full, "a card already named is not added again");
    check(cuda_list_without(other + ";" + full, ours) == other, "taken out, the other entries stay");
    check(cuda_list_without(full, ours).empty(), "taken out of a list of one, nothing is left");
    check(cuda_list_without(other, ours) == other, "taking out a card not named changes nothing");

    std::vector<GpuProcess> procs;
    check(!gpu_processes(0, procs, true) && procs.empty(), "no adapter id, no counters");
    std::string note, err;
    check(!cuda_claim("not a bus id", note, err) && !err.empty(), "a bus id that cannot be read is refused, with the reason");
    check(!cuda_claim("0000:FF:1F.7", note, err) && !err.empty(), "so is a card that is not there");
    cuda_release();   // nothing claimed, so nothing to put back

    std::printf(failures ? "gpu_test FAILED\n" : "gpu_test passed\n");
    return failures;
}
