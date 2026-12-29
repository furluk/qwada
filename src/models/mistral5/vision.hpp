// src/models/mistral5/vision.hpp - Mistral 5's pictures: the release's preprocessing and its image encoder (a transformer over
// 14-pixel patches with 2D rotary positions, a 2x2 patch merger and a two-layer adapter to the text model's width). Adapted from
// Basalt.
//
// A picture is scaled down so its longer side is at most the encoder's image size, then resized (bicubic, a = -0.75, the
// release's cv2 INTER_CUBIC on float pixels) to whole cells of 28 pixels and normalised. In the prompt it is a row of [IMG] a
// cell column and an [IMG_BREAK] after each cell row, [IMG_END] after the last. The encoder's rows stand in for the [IMG] tokens'
// embeddings; the other two keep their own.
#pragma once

#include "qwada/core/load_progress.hpp"
#include "qwada/vision/preprocess.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwada::models::mistral5 {

struct Pack;

/// A picture's cells across and down.
struct ImagePlan {
    static constexpr int kCell = 28;   ///< pixels a cell's side
    int cols = 0, rows = 0;
    int w() const { return cols * kCell; }
    int h() const { return rows * kCell; }
    int block_rows() const { return rows * (cols + 1); }   ///< its rows in the prompt
};
/// The release's plan of a w x h picture for an encoder of `image_size` pixels a side at most; smaller when that takes more
/// than `max_rows` rows of the prompt (0: any).
ImagePlan plan_image(int w, int h, int image_size, int max_rows = 0);
/// The picture at the plan's size as planar [3][h][w].
void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar);

struct Picture {
    ImagePlan plan;
    std::vector<float> planar;
};

/// The encoder's BF16 weights stay in page-locked RAM; a run streams them through the card a layer at a time.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Reads the pack's image tensors from `fd`; `progress` counts their bytes.
    bool load(const Pack& pack, int fd, int max_rows, core::LoadProgress& progress, std::string& err);
    bool loaded() const { return impl_ != nullptr; }
    uint64_t weight_bytes() const;
    /// A picture file decoded (a transparent one over white) and preprocessed.
    bool open(const uint8_t* data, size_t bytes, Picture& out, std::string& err) const;
    /// The device memory a run of the plan takes.
    uint64_t region_bytes(const ImagePlan& p) const;
    /// The picture's cells in raster order, [rows * cols][text width], computed in `region`. `step` (or empty) is called
    /// between layers, the ones before finished, with the share done; false, with its reason, stops the run.
    bool run(const Picture& pic, uint8_t* region, const std::function<bool(double, std::string&)>& step, std::vector<float>& cells,
             std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwada::models::mistral5
