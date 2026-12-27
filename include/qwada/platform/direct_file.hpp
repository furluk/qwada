// include/qwada/platform/direct_file.hpp - unbuffered asynchronous file reads.
//
// The n-gram table (26.8 GiB) stays on the SSD and out of the process's memory. A memory map cannot promise that;
// a positional read can. Linux reads it with O_DIRECT preads issued from a thread pool (submit only queues), so
// many reads are in flight and the OS file cache never holds it. Windows reads the same file with overlapped reads
// completed through an I/O completion port and FILE_FLAG_NO_BUFFERING. When `open` is told the file is mapped
// elsewhere, Windows prefetches batches of pages in a view of its own instead; the queue of reads is the same.
//
// Contract of every read: offset, length and buffer address are multiples of `alignment()` (4096 here).
// Reads past end of file return the bytes that exist; `Completion::bytes` says how many.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace qwada::platform {

struct Completion {
    uint64_t tag = 0;      ///< the caller's tag from `submit`
    uint32_t bytes = 0;    ///< bytes transferred (short only at end of file)
    bool ok = false;
};

/// One read to queue; `tag` comes back in its completion.
struct ReadRequest {
    uint64_t offset = 0;
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `workers` is 0 for the platform default, or 1..256 issuing threads. An unbuffered open the file system
    /// refuses (no O_DIRECT / NO_BUFFERING there) fails with `err`, and the caller reads through its own handle.
    /// `mapped_elsewhere`: the process also maps the file or reads it through the file cache. Windows then reads it
    /// through a view and the file cache, because NTFS runs the unbuffered reads of a file that has a mapped view or
    /// cached reads one at a time. The view's pages leave the working set when the reads pause. Linux reads around the
    /// cache either way. The alignment contract does not change.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false);
    void close();
    bool is_open() const;
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }

    /// Queue one read. Returns false (and sets `err`) if the request could not be queued; a queued request
    /// always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Queue `n` reads at once, all or none.
    bool submit(const ReadRequest* reads, size_t n, std::string& err);

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG`.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Hands it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& path, std::string& err, int workers);
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Monotonic time in microseconds, for latency accounting.
double now_us();

}  // namespace qwada::platform
