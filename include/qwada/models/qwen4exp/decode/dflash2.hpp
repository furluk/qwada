#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace qwada::core {

class NativeHead;

class DFlash2 {
public:
    static constexpr int hidden = 2048;
    static constexpr int block = 8;
    static constexpr int window = 2048;
    // Each checkpoint tap reads the following layer's attention mix.
    static constexpr std::array<int, 5> capture_layers = {20, 24, 28, 32, 36};

    DFlash2();
    ~DFlash2();
    DFlash2(const DFlash2&) = delete;
    DFlash2& operator=(const DFlash2&) = delete;

    static bool uses_mtp(const std::string& directory);
    bool load(const std::string& directory, const NativeHead& head, int64_t vocab, int context_cap, std::string& err);
    bool uses_mtp() const;
    void reset();
    bool ready(int64_t next) const;
    bool wait(std::string& err);

    bool tap_prefill(int64_t layer, const uint16_t* rows, int count, void* stream, std::string& err);
    void tap_verify(int64_t layer, const float* rows, int count, void* stream);
    bool commit_prefill(int64_t pos, int rows, void* stream, std::string& err);
    bool commit_verify(int64_t pos, int rows, std::string& err);
    bool propose(int32_t anchor, int64_t pos, int count, int32_t* drafts, std::string& err,
                 const float* mtp_hidden = nullptr);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace qwada::core
