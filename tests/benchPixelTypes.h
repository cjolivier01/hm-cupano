#pragma once

// Pixel-type variants the stitching benchmarks sweep.
//
// `u8-f32`, `u8-f16` and `f16-f16` are the three stitchers production instantiates (hstream's
// STITCHER_FP32, STITCHER_FP16 and STITCHER_RGB10_FP16, and its AMD video stages), so a speedup
// measured only on uchar4/float4 says nothing about the configuration most frames go through.
// `rgb10-f16` adds the packed input that fuses RGB10 unpacking into the remap; it is the same
// stitcher as `f16-f16` with a different input type, which is the point of measuring both.

#include "cupano/cuda/cudaTypes.h"
#include "cupano/pano/cudaMat.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/opencv.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace hm {
namespace bench {

enum class PixelTypes {
  kU8F32, // uchar4 in, uchar4 canvas, float4 compute - hstream STITCHER_FP32
  kU8F16, // uchar4 in, uchar4 canvas, half3 compute  - hstream STITCHER_FP16
  kF16F16, // half4 in, half4 canvas, half4 compute   - hstream STITCHER_RGB10_FP16
  kRgb10F16, // packed RGB10A2 in, half4 canvas, half4 compute - fused unpack+remap
};

inline const char* pixel_types_name(PixelTypes types) {
  switch (types) {
    case PixelTypes::kU8F32:
      return "u8-f32";
    case PixelTypes::kU8F16:
      return "u8-f16";
    case PixelTypes::kF16F16:
      return "f16-f16";
    case PixelTypes::kRgb10F16:
      return "rgb10-f16";
  }
  return "?";
}

inline bool parse_pixel_types(const std::string& name, PixelTypes* out) {
  if (name == "u8-f32") {
    *out = PixelTypes::kU8F32;
  } else if (name == "u8-f16") {
    *out = PixelTypes::kU8F16;
  } else if (name == "f16-f16") {
    *out = PixelTypes::kF16F16;
  } else if (name == "rgb10-f16") {
    *out = PixelTypes::kRgb10F16;
  } else {
    return false;
  }
  return true;
}

inline const char* pixel_types_usage() {
  return "u8-f32|u8-f16|f16-f16|rgb10-f16";
}

// Converts a CV_8UC3 frame as loaded by cv::imread into the cv::Mat that `CudaMat<T_input>`
// uploads from. Every variant keeps the channel order and the 0..255 value range the uchar4 one
// has, so the `--output` images of the four are comparable: the same where a pixel is copied, and
// within one code where it is blended, because an 8-bit canvas truncates the blend and
// to_writable_mat() rounds a half one.
template <typename T_input>
cv::Mat to_input_mat(const cv::Mat& bgr);

template <>
inline cv::Mat to_input_mat<uchar4>(const cv::Mat& bgr) {
  cv::Mat bgra;
  cv::cvtColor(bgr, bgra, cv::COLOR_BGR2BGRA);
  return bgra;
}

template <>
inline cv::Mat to_input_mat<half4>(const cv::Mat& bgr) {
  cv::Mat bgra;
  cv::cvtColor(bgr, bgra, cv::COLOR_BGR2BGRA);
  // Scale 1.0, not 1/255: the fused RGB10 unpack lands in 0..255 (255/1023 per code), so that is
  // what the rest of the pipeline treats as full scale. Integers to 2048 are exact in half.
  cv::Mat half_mat;
  bgra.convertTo(half_mat, CV_16FC4, 1.0);
  return half_mat;
}

template <>
inline cv::Mat to_input_mat<Rgb10A2>(const cv::Mat& bgr) {
  // Channel 0 of the source goes in bits 0..9, matching how the unpack hands bits 0..9 to `.x`.
  // The struct names those bits R because that is the NVIDIA format's name for them; what reaches
  // the canvas is whichever channel came first, so packing channel 0 there keeps a BGR source
  // looking the same through this variant as through the uchar4 one.
  CV_Assert(bgr.type() == CV_8UC3);
  cv::Mat packed(bgr.rows, bgr.cols, CV_32SC1);
  for (int y = 0; y < bgr.rows; ++y) {
    const uint8_t* src = bgr.ptr<uint8_t>(y);
    uint32_t* dst = packed.ptr<uint32_t>(y);
    for (int x = 0; x < bgr.cols; ++x) {
      // 0..255 -> 0..1023 with the same rounding the unpack inverts.
      const uint32_t c0 = static_cast<uint32_t>(src[3 * x + 0] * 1023 + 127) / 255u;
      const uint32_t c1 = static_cast<uint32_t>(src[3 * x + 1] * 1023 + 127) / 255u;
      const uint32_t c2 = static_cast<uint32_t>(src[3 * x + 2] * 1023 + 127) / 255u;
      // Alpha bits are ignored by the unpack, which forces a valid sample opaque.
      dst[x] = c0 | (c1 << 10) | (c2 << 20) | (3u << 30);
    }
  }
  return packed;
}

// A second frame for --canvas-hash: the picture inverted, so that every channel of every pixel
// differs from the first frame's whatever the picture is. Flipping or shifting it would leave a
// flat area, or a channel that only varies the other way, as it was.
inline cv::Mat other_frame(const cv::Mat& bgr) {
  cv::Mat inverted;
  cv::bitwise_not(bgr, inverted);
  return inverted;
}

// cv::imwrite cannot write CV_16F. Bring a half canvas back to 8-bit so `--output` produces a
// PNG for every variant. That rounds, so two half canvases with the same PNG need not be the same
// canvas; canvas_hash() is for that question.
inline cv::Mat to_writable_mat(const cv::Mat& canvas) {
  if (canvas.depth() != CV_16F && canvas.depth() != CV_32F) {
    return canvas;
  }
  cv::Mat out;
  canvas.convertTo(out, CV_8U, 1.0);
  return out;
}

// FNV-1a over the canvas as the stitcher wrote it, every image of the batch, row padding left
// out. Two runs print the same hash when their canvases are the same bytes, whatever the pixel
// type, where the 8-bit PNG of a half canvas only says they round alike.
template <typename T>
uint64_t canvas_hash(const CudaMat<T>& canvas) {
  uint64_t hash = 14695981039346656037ull;
  for (int b = 0; b < canvas.batch_size(); ++b) {
    const cv::Mat image = canvas.download(b);
    const size_t row_bytes = static_cast<size_t>(image.cols) * image.elemSize();
    for (int y = 0; y < image.rows; ++y) {
      const uint8_t* row = image.ptr<uint8_t>(y);
      for (size_t i = 0; i < row_bytes; ++i) {
        hash = (hash ^ row[i]) * 1099511628211ull;
      }
    }
  }
  return hash;
}

// The canvas a benchmark hands the stitcher, kept the way hstream keeps its own.
//
// By default the caller owns one canvas and passes it in for every frame, which is what hstream's
// 8-bit stages and its AMD stage do. With `borrow` the first call passes none and asks for the
// workspace's own output, which is what hstream's high-bit stage does: a borrowed view is good
// until the next call and is not passed back, while a result that owns its memory (a hard seam,
// a minimized blend, differing pixel types) is, so neither way allocates per frame. Without
// `borrow`, a stitcher whose pipeline and compute types are the same pays for a copy of the
// whole canvas that the high-bit stage never makes.
template <typename T_pipeline>
class Canvas {
 public:
  Canvas(bool borrow, int batch_size, int width, int height) : borrow_(borrow) {
    if (!borrow_) {
      owned_ = std::make_unique<CudaMat<T_pipeline>>(batch_size, width, height);
    }
  }

  bool borrow() const {
    return borrow_;
  }
  // The canvas argument of the next process() call. The last view dies with that call.
  std::unique_ptr<CudaMat<T_pipeline>> take() {
    view_.reset();
    return std::move(owned_);
  }
  void put(std::unique_ptr<CudaMat<T_pipeline>> result) {
    (result->owns_memory() ? owned_ : view_) = std::move(result);
  }
  const CudaMat<T_pipeline>& latest() const {
    return view_ ? *view_ : *owned_;
  }

 private:
  bool borrow_;
  std::unique_ptr<CudaMat<T_pipeline>> owned_;
  std::unique_ptr<CudaMat<T_pipeline>> view_;
};

} // namespace bench
} // namespace hm

// Calls `run<T_input, T_pipeline, T_compute>(...)` for the selected variant. The three type
// parameters are what differs between the benchmarks' configurations; everything else about the
// run is the same, so each binary writes one `run` template and lets this pick the instantiation.
// The Vulkan backend has kernels for the first variant only.
#if GPU_BACKEND_VULKAN
#define BENCH_DISPATCH_PIXEL_TYPES(_types$, ...)                                                                      \
  do {                                                                                                                \
    if ((_types$) == ::hm::bench::PixelTypes::kU8F32) {                                                               \
      return run<uchar4, uchar4, float4>(__VA_ARGS__);                                                                \
    }                                                                                                                 \
    std::cerr << "--pixel-types " << ::hm::bench::pixel_types_name(_types$) << " is not built for the Vulkan backend" \
              << std::endl;                                                                                           \
    return 2;                                                                                                         \
  } while (false)
#else
#define BENCH_DISPATCH_PIXEL_TYPES(_types$, ...)         \
  do {                                                   \
    switch (_types$) {                                   \
      case ::hm::bench::PixelTypes::kU8F32:              \
        return run<uchar4, uchar4, float4>(__VA_ARGS__); \
      case ::hm::bench::PixelTypes::kU8F16:              \
        return run<uchar4, uchar4, half3>(__VA_ARGS__);  \
      case ::hm::bench::PixelTypes::kF16F16:             \
        return run<half4, half4, half4>(__VA_ARGS__);    \
      case ::hm::bench::PixelTypes::kRgb10F16:           \
        return run<Rgb10A2, half4, half4>(__VA_ARGS__);  \
    }                                                    \
    return 2;                                            \
  } while (false)
#endif
