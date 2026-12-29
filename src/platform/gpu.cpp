// src/platform/gpu.cpp - see include/qwada/platform/gpu.hpp.
#include "qwada/platform/gpu.hpp"

#include "qwada/platform/file.hpp"
#include "qwada/platform/system.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#include "qwada/platform/dynlib.hpp"
#include "qwada/platform/win.hpp"
#include <csignal>
#include <pdh.h>
#include <pdhmsg.h>
#include <tlhelp32.h>
#endif

namespace qwada::platform {

namespace {
/// The list's entries; "none" and empty pieces are none.
std::vector<std::string> list_entries(const std::string& list) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= list.size()) {
        size_t end = list.find(';', at);
        if (end == std::string::npos) end = list.size();
        size_t a = at, b = end;
        while (a < b && std::isspace((unsigned char) list[a])) ++a;
        while (b > a && std::isspace((unsigned char) list[b - 1])) --b;
        std::string e = list.substr(a, b - a);
        std::string low = e;
        for (char& c : low) c = (char) std::tolower((unsigned char) c);
        if (!e.empty() && low != "none") out.push_back(e);
        at = end + 1;
    }
    return out;
}

/// The part of an entry the driver matches a card by: "id,2.0:<device and vendor id>,<location>", in upper case.
std::string card_key(const std::string& entry) {
    size_t i = 0;
    for (int commas = 0; i < entry.size(); ++i)
        if (entry[i] == ',' && ++commas == 3) break;
    std::string k = entry.substr(0, i);
    for (char& c : k) c = (char) std::toupper((unsigned char) c);
    return k;
}

std::string joined(const std::vector<std::string>& entries) {
    std::string out;
    for (const std::string& e : entries) out += (out.empty() ? "" : ";") + e;
    return out;
}
}  // namespace

bool cuda_list_has(const std::string& list, const std::string& entry) {
    const std::string k = card_key(entry);
    for (const std::string& e : list_entries(list))
        if (card_key(e) == k) return true;
    return false;
}

std::string cuda_list_with(const std::string& list, const std::string& entry) {
    std::vector<std::string> entries = list_entries(list);
    if (!cuda_list_has(list, entry)) entries.push_back(entry);
    return joined(entries);
}

std::string cuda_list_without(const std::string& list, const std::string& entry) {
    const std::string k = card_key(entry);
    std::vector<std::string> kept;
    for (const std::string& e : list_entries(list))
        if (card_key(e) != k) kept.push_back(e);
    return joined(kept);
}

#if defined(_WIN32)
// --------------------------------------------------------------------------------------------- Windows

namespace {

// ---- the per-process GPU memory counters

/// The two counters, opened once; every read collects a fresh sample.
struct Counters {
    std::mutex mu;
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER dedicated = nullptr, shared = nullptr;
    bool tried = false;

    bool open() {
        if (tried) return query != nullptr;
        tried = true;
        if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) {
            query = nullptr;
            return false;
        }
        if (PdhAddEnglishCounterW(query, L"\\GPU Process Memory(*)\\Dedicated Usage", 0, &dedicated) != ERROR_SUCCESS ||
            PdhAddEnglishCounterW(query, L"\\GPU Process Memory(*)\\Shared Usage", 0, &shared) != ERROR_SUCCESS) {
            PdhCloseQuery(query);
            query = nullptr;
            return false;
        }
        return true;
    }
};

// never destroyed: a thread may still read the counters while the process exits
Counters& counters() {
    static Counters* c = new Counters;
    return *c;
}

/// An instance is "pid_<pid>_luid_0x<high>_0x<low>_phys_<n>": the process and the adapter it counts.
bool parse_instance(const wchar_t* name, int64_t& pid, uint64_t& luid) {
    if (std::wcsncmp(name, L"pid_", 4) != 0) return false;
    wchar_t* end = nullptr;
    const unsigned long p = std::wcstoul(name + 4, &end, 10);
    if (end == name + 4 || std::wcsncmp(end, L"_luid_0x", 8) != 0) return false;
    const wchar_t* at = end + 8;
    const unsigned long hi = std::wcstoul(at, &end, 16);
    if (end == at || std::wcsncmp(end, L"_0x", 3) != 0) return false;
    at = end + 3;
    const unsigned long lo = std::wcstoul(at, &end, 16);
    if (end == at) return false;
    pid = (int64_t) p;
    luid = (uint64_t) hi << 32 | lo;
    return true;
}

/// Calls `f(instance, bytes)` for each instance of `c` in the last sample. False when the counter cannot be read.
template <class F>
bool each_value(PDH_HCOUNTER c, F&& f) {
    DWORD size = 0, count = 0;
    PDH_STATUS r = PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &size, &count, nullptr);
    if (r == ERROR_SUCCESS) return true;   // no instance
    if ((DWORD) r != (DWORD) PDH_MORE_DATA) return false;
    std::vector<unsigned char> buf(size);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
    if (PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &size, &count, items) != ERROR_SUCCESS) return false;
    for (DWORD i = 0; i < count; ++i) {
        const DWORD st = items[i].FmtValue.CStatus;
        if (st == PDH_CSTATUS_VALID_DATA || st == PDH_CSTATUS_NEW_DATA)
            f(items[i].szName, items[i].FmtValue.largeValue);
    }
    return true;
}

/// Every process's executable name, from one snapshot of the process list: it needs no access to the processes, so
/// those of other accounts (the desktop's compositor) are named too.
void name_processes(std::vector<GpuProcess>& procs) {
    const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    PROCESSENTRY32W e{};
    e.dwSize = sizeof e;
    for (BOOL more = Process32FirstW(snap, &e); more; more = Process32NextW(snap, &e))
        for (GpuProcess& p : procs)
            if (p.pid == (int64_t) e.th32ProcessID) p.name = to_utf8(e.szExeFile);
    CloseHandle(snap);
}

// ---- the driver's "CUDA - GPUs" setting, through NVAPI's driver-settings calls

#pragma pack(push, 4)
/// NVDRS_SETTING (version 1): a setting of a driver profile with its value.
struct DrsSetting {
    uint32_t version;
    wchar_t name[2048];
    uint32_t id;
    uint32_t type;
    uint32_t location;
    uint32_t is_current_predefined;
    uint32_t is_predefined_valid;
    union Value {
        uint32_t u32;
        uint8_t binary[4100];
        wchar_t wsz[2048];
    } predefined, current;
};
#pragma pack(pop)
static_assert(sizeof(wchar_t) == 2 && sizeof(DrsSetting) == 12320, "NVDRS_SETTING_V1's layout");

constexpr uint32_t kCudaExcludedGpus = 0x10354FF8;   // CUDA_EXCLUDED_GPUS: the GPUs CUDA programs do not see
constexpr uint32_t kWideString = 3;                  // NVDRS_WSTRING_TYPE
constexpr int kOk = 0, kSettingNotFound = -160;      // NVAPI_OK, NVAPI_SETTING_NOT_FOUND

struct Nvapi {
    int (*initialize)() = nullptr;
    int (*create_session)(void**) = nullptr;
    int (*destroy_session)(void*) = nullptr;
    int (*load_settings)(void*) = nullptr;
    int (*save_settings)(void*) = nullptr;
    int (*global_profile)(void*, void**) = nullptr;
    int (*get_setting)(void*, void*, uint32_t, DrsSetting*) = nullptr;
    int (*set_setting)(void*, void*, DrsSetting*) = nullptr;
    int (*delete_setting)(void*, void*, uint32_t) = nullptr;
    int (*enum_gpus)(void**, uint32_t*) = nullptr;
    int (*bus_id)(void*, uint32_t*) = nullptr;
    int (*bus_slot)(void*, uint32_t*) = nullptr;
    int (*pci_ids)(void*, uint32_t*, uint32_t*, uint32_t*, uint32_t*) = nullptr;
    bool ok = false;
};

/// NVAPI hands out its functions by interface id through its one export.
const Nvapi& nvapi() {
    static const Nvapi n = [] {
        Nvapi a;
        const DynLib lib = DynLib::open_nvapi();
        const auto query = lib.sym<void* (*)(uint32_t)>("nvapi_QueryInterface");
        if (!query) return a;
        bool all = true;
        auto get = [&](auto& f, uint32_t id) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(query(id));
            all = all && f != nullptr;
        };
        get(a.initialize, 0x0150E828);
        get(a.create_session, 0x0694D52E);
        get(a.destroy_session, 0xDAD9CFF8);
        get(a.load_settings, 0x375DBD6B);
        get(a.save_settings, 0xFCBC7E14);
        get(a.global_profile, 0x617BFF9F);
        get(a.get_setting, 0x73BF8338);
        get(a.set_setting, 0x577DD202);
        get(a.delete_setting, 0xE4A26362);
        get(a.enum_gpus, 0xE5AC921F);
        get(a.bus_id, 0x1BE0B8E5);
        get(a.bus_slot, 0x2A0A350F);
        get(a.pci_ids, 0x2DDFB66E);
        a.ok = all && a.initialize() == kOk;
        return a;
    }();
    return n;
}

/// The driver's settings, loaded, with the global profile every program without a setting of its own takes.
class DrsSession {
public:
    DrsSession() {
        const Nvapi& n = nvapi();
        if (!n.ok || n.create_session(&s_) != kOk) {
            s_ = nullptr;
            return;
        }
        if (n.load_settings(s_) != kOk || n.global_profile(s_, &g_) != kOk) {
            n.destroy_session(s_);
            s_ = nullptr;
        }
    }
    ~DrsSession() {
        if (s_ != nullptr) nvapi().destroy_session(s_);
    }
    DrsSession(const DrsSession&) = delete;
    DrsSession& operator=(const DrsSession&) = delete;
    explicit operator bool() const { return s_ != nullptr; }

    /// The global list; empty when the setting is the driver's default. False when it cannot be read.
    bool read(std::string& list) {
        const std::unique_ptr<DrsSetting> st(new DrsSetting{});
        st->version = (uint32_t) sizeof(DrsSetting) | (1u << 16);
        const int r = nvapi().get_setting(s_, g_, kCudaExcludedGpus, st.get());
        list.clear();
        if (r == kSettingNotFound) return true;
        if (r != kOk || st->type != kWideString) return false;
        st->current.wsz[2047] = 0;
        list = to_utf8(st->current.wsz);
        return true;
    }

    /// Sets the global list and saves; an empty one is the driver's default again.
    bool write(const std::string& list) {
        const Nvapi& n = nvapi();
        int r = kOk;
        if (list.empty()) {
            r = n.delete_setting(s_, g_, kCudaExcludedGpus);
            if (r == kSettingNotFound) r = kOk;
        } else {
            const std::wstring w = to_wide(list);
            if (w.size() >= 2048) return false;
            const std::unique_ptr<DrsSetting> st(new DrsSetting{});
            st->version = (uint32_t) sizeof(DrsSetting) | (1u << 16);
            st->id = kCudaExcludedGpus;
            st->type = kWideString;
            std::memcpy(st->current.wsz, w.c_str(), (w.size() + 1) * sizeof(wchar_t));
            r = n.set_setting(s_, g_, st.get());
        }
        return r == kOk && n.save_settings(s_) == kOk;
    }

private:
    void* s_ = nullptr;
    void* g_ = nullptr;
};

/// How the setting names the card at `bus_id`: "id,2.0:<PCI device and vendor id>,<bus << 8 | slot << 3 | function>".
bool card_entry(const std::string& bus_id, std::string& entry, std::string& err) {
    unsigned long part[4] = {};   // domain:bus:device.function, in hex
    const char* at = bus_id.c_str();
    for (int i = 0; i < 4; ++i) {
        char* end = nullptr;
        part[i] = std::strtoul(at, &end, 16);
        if (end == at || *end != (i < 2 ? ':' : i == 2 ? '.' : '\0')) {
            err = "cannot read the PCI bus id '" + bus_id + "'";
            return false;
        }
        at = end + 1;
    }
    const uint32_t bus = (uint32_t) part[1], dev = (uint32_t) part[2], fn = (uint32_t) part[3];
    const Nvapi& n = nvapi();
    void* gpus[64] = {};
    uint32_t count = 0;
    if (n.enum_gpus(gpus, &count) != kOk) count = 0;
    for (uint32_t i = 0; i < count && i < 64; ++i) {
        uint32_t b = 0, slot = 0, ids = 0, sub = 0, rev = 0, ext = 0;
        if (n.bus_id(gpus[i], &b) != kOk || b != bus || n.pci_ids(gpus[i], &ids, &sub, &rev, &ext) != kOk) continue;
        if (n.bus_slot(gpus[i], &slot) != kOk) slot = dev;
        char buf[64];
        std::snprintf(buf, sizeof buf, "id,2.0:%08X,%08X", ids, bus << 8 | slot << 3 | fn);
        entry = buf;
        return true;
    }
    err = "the NVIDIA driver lists no GPU at " + bus_id;
    return false;
}

// ---- the marker files

/// What a claim changed and whose it is: the process (id and start time, as a pid is reused) and the entry.
struct Marker {
    int64_t pid = 0;
    uint64_t started = 0;
    std::string bus, entry;
};

const char kMarkerPrefix[] = "qwada-cuda-claim-";

std::string marker_path(const std::string& bus_id) {
    std::string k;
    for (char c : bus_id) k += std::isalnum((unsigned char) c) ? c : '-';
    return temp_dir() + "\\" + kMarkerPrefix + k + ".txt";
}

uint64_t process_started(HANDLE h) {
    FILETIME c{}, e{}, k{}, u{};
    return GetProcessTimes(h, &c, &e, &k, &u) ? ((uint64_t) c.dwHighDateTime << 32 | c.dwLowDateTime) : 0;
}

bool write_marker(const std::string& path, const Marker& m) {
    const std::string tmp = path + ".tmp";
    std::FILE* f = open_file_utf8(tmp, "wb");
    if (f == nullptr) return false;
    const bool ok = std::fprintf(f, "pid %lld\nstarted %llu\nbus %s\nentry %s\n", (long long) m.pid,
                                 (unsigned long long) m.started, m.bus.c_str(), m.entry.c_str()) > 0;
    const bool closed = std::fclose(f) == 0;
    if (!ok || !closed || !rename_replace(tmp, path)) {
        remove_file(tmp);
        return false;
    }
    return true;
}

bool read_marker(const std::string& path, Marker& m) {
    std::FILE* f = open_file_utf8(path, "rb");
    if (f == nullptr) return false;
    char line[1024];
    while (std::fgets(line, sizeof line, f) != nullptr) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        const size_t sp = s.find(' ');
        if (sp == std::string::npos) continue;
        const std::string key = s.substr(0, sp), value = s.substr(sp + 1);
        if (key == "pid") m.pid = std::atoll(value.c_str());
        else if (key == "started") m.started = std::strtoull(value.c_str(), nullptr, 10);
        else if (key == "bus") m.bus = value;
        else if (key == "entry") m.entry = value;
    }
    std::fclose(f);
    return m.pid > 0 && !m.entry.empty();
}

/// Whether the claim's process still runs. One that cannot be opened for lack of rights counts as running.
bool owner_running(const Marker& m) {
    const HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, (DWORD) m.pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;
    const bool running = WaitForSingleObject(h, 0) == WAIT_TIMEOUT && process_started(h) == m.started;
    CloseHandle(h);
    return running;
}

// ---- this process's claims

struct Claim {
    std::string entry, marker;
};

// never destroyed, like the counters: the abort and console handlers can run while the process exits
std::recursive_mutex& claim_mu() {
    static std::recursive_mutex* mu = new std::recursive_mutex;
    return *mu;
}

std::vector<Claim>& claims() {
    static std::vector<Claim>* c = new std::vector<Claim>;
    return *c;
}

void release_on_abort(int) { cuda_release(); }   // abort ends the process once the handler returns

BOOL WINAPI release_on_console(DWORD) {
    cuda_release();
    return FALSE;   // the next handler, or the default one that ends the process
}

/// The exits that do not unwind: abort and the console's close, logoff and shutdown. A normal exit runs atexit.
void hook_exits_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        std::atexit([] { cuda_release(); });
        SetConsoleCtrlHandler(release_on_console, TRUE);
        std::signal(SIGABRT, release_on_abort);
    });
}

}  // namespace

bool gpu_processes(uint64_t luid, std::vector<GpuProcess>& out, bool names) {
    out.clear();
    Counters& c = counters();
    std::lock_guard<std::mutex> lk(c.mu);
    if (luid == 0 || !c.open() || PdhCollectQueryData(c.query) != ERROR_SUCCESS) return false;
    auto add = [&](const wchar_t* instance, LONGLONG bytes, bool dedicated) {
        int64_t pid = 0;
        uint64_t l = 0;
        if (!parse_instance(instance, pid, l) || l != luid) return;
        auto it = std::find_if(out.begin(), out.end(), [&](const GpuProcess& p) { return p.pid == pid; });
        if (it == out.end()) {
            out.push_back(GpuProcess{});
            out.back().pid = pid;
            it = out.end() - 1;
        }
        (dedicated ? it->dedicated : it->shared) += (uint64_t) std::max<LONGLONG>(bytes, 0);
    };
    if (!each_value(c.dedicated, [&](const wchar_t* n, LONGLONG v) { add(n, v, true); }) ||
        !each_value(c.shared, [&](const wchar_t* n, LONGLONG v) { add(n, v, false); }))
        return false;
    if (names) name_processes(out);
    return true;
}

bool cuda_claim(const std::string& bus_id, std::string& note, std::string& err) {
    note.clear();
    err.clear();
    if (!nvapi().ok) {
        err = "the NVIDIA driver's settings interface (nvapi64.dll) did not load";
        return false;
    }
    std::string entry;
    if (!card_entry(bus_id, entry, err)) return false;
    std::lock_guard<std::recursive_mutex> lk(claim_mu());
    DrsSession s;
    std::string list;
    if (!s || !s.read(list)) {
        err = "the driver's settings could not be read";
        return false;
    }
    if (cuda_list_has(list, entry)) {
        note = bus_id + " is hidden from CUDA programs already (the driver's CUDA - GPUs setting)";
        return true;
    }
    Marker m;
    m.pid = process_id();
    m.started = process_started(GetCurrentProcess());
    m.bus = bus_id;
    m.entry = entry;
    const std::string path = marker_path(bus_id);
    if (!write_marker(path, m)) {
        err = "cannot write " + path;
        return false;
    }
    if (!s.write(cuda_list_with(list, entry))) {
        remove_file(path);
        err = "the driver did not take the change";
        return false;
    }
    claims().push_back(Claim{entry, path});
    hook_exits_once();
    return true;
}

void cuda_release() {
    std::lock_guard<std::recursive_mutex> lk(claim_mu());
    std::vector<Claim>& c = claims();
    if (c.empty()) return;
    DrsSession s;
    std::string list;
    if (!s || !s.read(list)) return;   // the markers stay, for the next start to put back
    std::string out = list;
    for (const Claim& k : c) out = cuda_list_without(out, k.entry);
    if (out != list && !s.write(out)) return;
    for (const Claim& k : c) remove_file(k.marker);
    c.clear();
}

std::vector<std::string> cuda_recover() {
    std::vector<std::string> notes;
    std::vector<DirFile> files;
    const std::string dir = temp_dir();
    if (!list_files(dir, files)) return notes;
    std::vector<std::pair<std::string, Marker>> ended;
    for (const DirFile& f : files) {
        const size_t pl = sizeof kMarkerPrefix - 1;
        if (f.name.size() <= pl + 4 || f.name.compare(0, pl, kMarkerPrefix) != 0 ||
            f.name.compare(f.name.size() - 4, 4, ".txt") != 0)
            continue;
        const std::string path = dir + "\\" + f.name;
        Marker m;
        if (!read_marker(path, m)) continue;
        if (owner_running(m)) {
            notes.push_back(m.bus + " is hidden from CUDA programs by pid " + std::to_string((long long) m.pid));
            continue;
        }
        ended.emplace_back(path, m);
    }
    if (ended.empty()) return notes;
    std::lock_guard<std::recursive_mutex> lk(claim_mu());
    DrsSession s;
    std::string list, out;
    bool done = s && s.read(list);
    if (done) {
        out = list;
        for (const auto& e : ended) out = cuda_list_without(out, e.second.entry);
        done = out == list || s.write(out);
    }
    if (!done) {
        for (const auto& e : ended)
            notes.push_back(e.second.bus + " is still hidden from CUDA programs: the driver did not take the change");
        return notes;
    }
    for (const auto& e : ended) {
        remove_file(e.first);
        if (cuda_list_has(list, e.second.entry))   // a marker whose entry is gone already only goes
            notes.push_back(e.second.bus + " is visible to CUDA programs again (pid " +
                            std::to_string((long long) e.second.pid) + " hid it and ended)");
    }
    return notes;
}

#else
// --------------------------------------------------------------------------------------------- Linux

bool gpu_processes(uint64_t, std::vector<GpuProcess>& out, bool) {
    out.clear();
    return false;   // no such counters
}

bool cuda_claim(const std::string&, std::string& note, std::string& err) {
    note.clear();
    err = "the GPU driver here has no setting for the cards CUDA programs may use";
    return false;
}

void cuda_release() {}

std::vector<std::string> cuda_recover() { return {}; }

#endif

}  // namespace qwada::platform
