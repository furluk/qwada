// src/models/mistral5/draft_vocab.hpp - the tokens the drafter chooses from: the lowest ids, scored in the head itself, and the
// tokens the conversations brought, whose head rows are copied beside each other. A token left out costs an accepted draft at
// most, since the model checks every one.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace qwada::models::mistral5 {

struct Mx8;

class DraftVocab {
public:
    static constexpr int kBase = 65536, kMore = 4096;   ///< the lowest ids, and the room for others (a multiple of 16 each)

    DraftVocab() = default;
    ~DraftVocab();
    DraftVocab(const DraftVocab&) = delete;
    DraftVocab& operator=(const DraftVocab&) = delete;
    bool init(const Mx8& head);

    /// Tokens a conversation holds. One past the room takes the place of the one that came first.
    void note(const int32_t* tokens, int n);
    /// The noted tokens' rows on `stream`, before a draft's launches.
    void bring(cudaStream_t stream);

    int base() const { return base_; }
    int more() const { return more_; }
    const uint8_t* rows() const { return rows_; }     ///< [more][a head row]
    const int32_t* tokens() const { return ids_; }    ///< [more] on the card: each row's token, -1 for an unused one

private:
    const uint8_t* head_ = nullptr;
    int64_t row_bytes_ = 0;
    int base_ = 0, more_ = 0, next_ = 0;
    std::vector<int32_t> place_, held_;   // [token] its row, -1; [row] its token, -1
    std::vector<int32_t> fresh_;          // rows to copy
    uint8_t* rows_ = nullptr;
    int32_t *ids_ = nullptr, *put_ = nullptr;   // put_ mapped [2 * more]: tokens, rows
    cudaEvent_t read_ = nullptr;          // put_ is free again
};

}  // namespace qwada::models::mistral5
