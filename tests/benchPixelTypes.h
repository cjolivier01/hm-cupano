#pragma once

// Pixel-type variants the stitching benchmarks sweep.
//
// The three combinations below `u8-f32` are the ones production actually instantiates (hstream's
// STITCHER_FP32 / STITCHER_FP16 / STITCHER_RGB10_FP16 and its AMD video stages), so a speedup
// measured only on uchar4/float4 says nothing about the configuration most frames go through.
// `rgb10-f16` adds the packed input that fuses RGB10 unpacking into the remap; it is the same
// stitcher as `f16-f16` with a different input type, which is the point of measuring both.

#include "cupano/cuda/cudaTypes.h"
#include "cupano/pano/cudaMat.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/opencv.hpp>

#include <cstdint>
#include <string>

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
// has, so the same `--output` image comes back out of all four and they stay comparable.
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

// cv::imwrite cannot write CV_16F. Bring a half canvas back to 8-bit so `--output` produces the
// same comparable PNG for every variant.
inline cv::Mat to_writable_mat(const cv::Mat& canvas) {
  if (canvas.depth() != CV_16F && canvas.depth() != CV_32F) {
    return canvas;
  }
  cv::Mat out;
  canvas.convertTo(out, CV_8U, 1.0);
  return out;
}

} // namespace bench
} // namespace hm

// Calls `run<T_input, T_pipeline, T_compute>(...)` for the selected variant. The three type
// parameters are what differs between the benchmarks' configurations; everything else about the
// run is the same, so each binary writes one `run` template and lets this pick the instantiation.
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
