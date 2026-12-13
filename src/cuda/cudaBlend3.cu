// cudaBlend3.cu
#include "pthread_clock_compat.h"

#include "cudaBlend3.h"
#include "cudaTypes.h"
#include "cudaUtils.cuh"
#include "cupano/utils/imageUtils.h"
#include "cupano/utils/showImage.h"

#include <cupano/gpu/gpu_runtime.h>
#include <device_launch_parameters.h>

#include <cassert>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <vector>

using namespace hm::cupano::cuda;

// Keep unexpected alpha diagnostics available in production, matching the two-image path.
#define PRINT_STRANGE_ALPHAS

namespace {

#define SHOWIMG(_img$)                                                                                                 \
  do {                                                                                                                 \
    context.show_image(std::string(#_img$) + " level " + std::to_string(level), context._img$, level, channels, true); \
  } while (false)

#define SHOWIMGLOCAL(_img$, _level$)                                                                               \
  do {                                                                                                             \
    context.show_image(std::string(#_img$) + " level " + std::to_string(_level$), _img$, _level$, channels, true); \
  } while (false)

#define SHOWIMGLVL(_img$, _level$)                                                                            \
  do {                                                                                                        \
    context.show_image(                                                                                       \
        std::string(#_img$) + " level " + std::to_string(_level$), context._img$, (_level$), channels, true); \
  } while (false)

#define SHOWIMGLVL_SCALED(_img$, _level$, _scale$)                                                                     \
  do {                                                                                                                 \
    context.show_image(                                                                                                \
        std::string(#_img$) + " level " + std::to_string(_level$), context._img$, (_level$), channels, true, _scale$); \
  } while (false)

#define SHOWIMGLVL_SCALEDSQ(_img$, _level$, _scale$)               \
  do {                                                             \
    context.show_image(                                            \
        std::string(#_img$) + " level " + std::to_string(_level$), \
        context._img$,                                             \
        (_level$),                                                 \
        channels,                                                  \
        /*wait=*/true,                                             \
        (_scale$),                                                 \
        /*squished=*/true);                                        \
  } while (false)

template <typename T>
void print_min_max(CudaBatchLaplacianBlendContext3<T>& context, const std::vector<T*>& vec, int level, int channels) {
  std::vector<std::pair<double, double>> min_max =
      hm::utils::getMinMaxPerChannel(context.download(vec, level, channels));
  for (int i = 0; i < min_max.size(); ++i) {
    const auto& itm = min_max[i];
    std::cout << i << "] min=" << itm.first << ", max=" << itm.second << "\n";
  }
  std::cout << std::flush;
}

// =============================================================================
// Macro to check CUDA calls and return on error.
#define CUDA_CHECK(call)                                                                          \
  do {                                                                                            \
    cudaError_t _err = (call);                                                                    \
    if (_err != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
      return _err;                                                                                \
    }                                                                                             \
  } while (0)

#define T_CONST(_v$) static_cast<T>(_v$)
#define F_T_CONST(_v$) static_cast<F_T>(_v$)

template <typename T>
inline __device__ bool is_strange_alpha(const T& alpha) {
  return alpha != T_CONST(0) && alpha != T_CONST(255);
}

// =============================================================================
// Templated CUDA Kernels for Batched Laplacian Blending of THREE images
// =============================================================================

// -----------------------------------------------------------------------------
// One image's share of FusedBatchedDownsampleKernel3: the average of the 2x2 block at (inX, inY).
// "channels" is either 3 (RGB) or 4 (RGBA). A pixel whose alpha is zero is left out of the
// average, and the alpha channel is max-pooled.
// `pixel_at(ix, iy)` is the image: a load from a flat buffer, or a camera read through its maps.
template <typename T, typename F_T, int CHANNELS, typename PixelAt>
__device__ __forceinline__ Pixel<T, CHANNELS> downsample_pixel(
    const PixelAt& pixel_at,
    int inWidth,
    int inHeight,
    int inX,
    int inY) {
  // we only average RGB channels
  const int sumCh = CHANNELS > 3 ? 3 : CHANNELS;

  F_T sums[3] = {0};
  int count = 0;
  // max-pooled alpha
  T alpha = 0;

  // loop over 2x2 block
#pragma unroll
  for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
    for (int dx = 0; dx < 2; ++dx) {
      int ix = inX + dx;
      int iy = inY + dy;
      if (ix >= inWidth || iy >= inHeight)
        continue;

      // One wide access instead of one per channel. Same values, same order.
      const Pixel<T, CHANNELS> p = pixel_at(ix, iy);

      bool keep = true;
      if constexpr (CHANNELS == 4) {
        T a = p[3];
        if (static_cast<F_T>(a) > static_cast<F_T>(alpha)) {
          alpha = a;
        }
        keep = (static_cast<F_T>(a) != F_T(0));
      }
      if (keep) {
#pragma unroll
        for (int c = 0; c < sumCh; ++c)
          sums[c] += static_cast<F_T>(p[c]);
        ++count;
      }
    }
  }

  Pixel<T, CHANNELS> out;
  if (count > 0) {
#pragma unroll
    for (int c = 0; c < sumCh; ++c)
      out[c] = static_cast<T>(sums[c] / count);
  } else {
    // no contributing pixels -> zero RGB
#pragma unroll
    for (int c = 0; c < sumCh; ++c)
      out[c] = T(0);
  }
  if constexpr (CHANNELS == 4) {
    out[3] = alpha; // still max-pooled over entire block
  }
  return out;
}

// -----------------------------------------------------------------------------
// Fused downsample kernel for THREE images (RGB or RGBA).
// Each output pixel is computed by averaging a 2x2 block in each of the three inputs; see
// downsample_pixel().
//
// `extent1` to `extent3` are where each *output* can be non-zero, and a pixel outside one is
// neither computed nor stored for that image: its block is all zeros, which average to the zero
// the level buffer already holds there. See CudaBatchLaplacianBlendContext3::imageExtents. The
// three images are done one after the other rather than tap by tap, which is the same arithmetic
// in the same order for each of them.
template <typename T, typename F_T = float, int CHANNELS>
__global__ void FusedBatchedDownsampleKernel3(
    const T* __restrict__ input1,
    const T* __restrict__ input2,
    const T* __restrict__ input3,
    int inWidth,
    int inHeight,
    T* __restrict__ output1,
    T* __restrict__ output2,
    T* __restrict__ output3,
    int outWidth,
    int outHeight,
    int batchSize,
    ImageExtent extent1,
    ImageExtent extent2,
    ImageExtent extent3) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outWidth || y >= outHeight)
    return;

  const int inImageSize = inWidth * inHeight * CHANNELS;
  const int outImageSize = outWidth * outHeight * CHANNELS;
  const int outIdx = (y * outWidth + x) * CHANNELS;

  if (extent_contains(extent1, x, y)) {
    const T* in1 = input1 + b * inImageSize;
    store_pixel<T, CHANNELS>(
        output1 + b * outImageSize + outIdx,
        downsample_pixel<T, F_T, CHANNELS>(
            [&](int ix, int iy) { return load_pixel<T, CHANNELS>(in1 + (iy * inWidth + ix) * CHANNELS); },
            inWidth,
            inHeight,
            x * 2,
            y * 2));
  }
  if (extent_contains(extent2, x, y)) {
    const T* in2 = input2 + b * inImageSize;
    store_pixel<T, CHANNELS>(
        output2 + b * outImageSize + outIdx,
        downsample_pixel<T, F_T, CHANNELS>(
            [&](int ix, int iy) { return load_pixel<T, CHANNELS>(in2 + (iy * inWidth + ix) * CHANNELS); },
            inWidth,
            inHeight,
            x * 2,
            y * 2));
  }
  if (extent_contains(extent3, x, y)) {
    const T* in3 = input3 + b * inImageSize;
    store_pixel<T, CHANNELS>(
        output3 + b * outImageSize + outIdx,
        downsample_pixel<T, F_T, CHANNELS>(
            [&](int ix, int iy) { return load_pixel<T, CHANNELS>(in3 + (iy * inWidth + ix) * CHANNELS); },
            inWidth,
            inHeight,
            x * 2,
            y * 2));
  }
}

// FusedBatchedDownsampleKernel3 for the first level of three cameras that are remapped as they
// are read (RemapSource): each 2x2 block is gathered through its camera's maps, so level 1 is
// built from the frames and the full-resolution remapped images are never stored.
// remapped_pixel() returns what the remap would have left in the buffer the other kernel reads,
// so the averages are the same bits.
template <typename T, typename F_T, int CHANNELS, typename T_in>
__global__ void FusedBatchedDownsampleRemappedKernel3(
    const RemapSource<T_in> image1,
    const RemapSource<T_in> image2,
    const RemapSource<T_in> image3,
    int inWidth,
    int inHeight,
    T* __restrict__ output1,
    T* __restrict__ output2,
    T* __restrict__ output3,
    int outWidth,
    int outHeight,
    int batchSize,
    ImageExtent extent1,
    ImageExtent extent2,
    ImageExtent extent3) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outWidth || y >= outHeight)
    return;

  const int outImageSize = outWidth * outHeight * CHANNELS;
  const int outIdx = (y * outWidth + x) * CHANNELS;

  if (extent_contains(extent1, x, y)) {
    store_pixel<T, CHANNELS>(
        output1 + b * outImageSize + outIdx,
        downsample_pixel<T, F_T, CHANNELS>(
            [&](int ix, int iy) { return remapped_pixel<T, CHANNELS>(image1, b, ix, iy); },
            inWidth,
            inHeight,
            x * 2,
            y * 2));
  }
  if (extent_contains(extent2, x, y)) {
    store_pixel<T, CHANNELS>(
        output2 + b * outImageSize + outIdx,
        downsample_pixel<T, F_T, CHANNELS>(
            [&](int ix, int iy) { return remapped_pixel<T, CHANNELS>(image2, b, ix, iy); },
            inWidth,
            inHeight,
            x * 2,
            y * 2));
  }
  if (extent_contains(extent3, x, y)) {
    store_pixel<T, CHANNELS>(
        output3 + b * outImageSize + outIdx,
        downsample_pixel<T, F_T, CHANNELS>(
            [&](int ix, int iy) { return remapped_pixel<T, CHANNELS>(image3, b, ix, iy); },
            inWidth,
            inHeight,
            x * 2,
            y * 2));
  }
}

// -----------------------------------------------------------------------------
// Fused downsample kernel for a **3-channel mask**.
// Each output mask-pixel is the per-channel average over the 2×2 block.
template <typename T, int CHANNELS = 3>
__global__ void FusedBatchedDownsampleMask3(
    const T* __restrict__ input, // [H×W×3], single (non-batched) mask
    int inWidth,
    int inHeight,
    T* __restrict__ output, // [outH×outW×3]
    int outWidth,
    int outHeight) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outWidth || y >= outHeight)
    return;

  int inX = x * 2;
  int inY = y * 2;
  float sums[CHANNELS] = {
      0.0f,
      0.0f,
      0.0f,
  };
  int count = 0;

  for (int dy = 0; dy < 2; dy++) {
    for (int dx = 0; dx < 2; dx++) {
      int ix = inX + dx;
      int iy = inY + dy;
      if (ix < inWidth && iy < inHeight) {
        int idx = (iy * inWidth + ix) * CHANNELS;
#pragma unroll
        for (int c = 0; c < CHANNELS; c++) {
          sums[c] += static_cast<float>(input[idx + c]);
        }
        count++;
      }
    }
  }

  int outIdx = (y * outWidth + x) * CHANNELS;
#pragma unroll
  for (int c = 0; c < CHANNELS; c++) {
    output[outIdx + c] = static_cast<T>(sums[c] / count);
  }
}

// -----------------------------------------------------------------------------
// One pixel of the Laplacian for **one** image (RGB or RGBA). Factored out so the fused
// Laplacian+blend kernel below computes the identical value from the identical expression rather
// than a second copy that could drift. `lowImage` is already advanced to this thread's batch
// slice.
//
// `high_pixel()` is the high-resolution pixel at (x, y): a load from a flat buffer for
// compute_laplacian_pixel() below, or one a kernel already holds because it gathered it through a
// camera's maps.
template <typename T, typename F_T, int CHANNELS, typename HighPixelAt>
__device__ __forceinline__ Pixel<T, CHANNELS> laplacian_pixel_from(
    const HighPixelAt& high_pixel,
    const T* lowImage,
    int lowWidth,
    int lowHeight,
    int x,
    int y) {
  // x / 2 is exact here. Compute the sample coordinates without floorf/F2I round trips.
  const int gxi = x >> 1;
  const int gyi = y >> 1;
  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);
  const int gxi1 = min(gxi + 1, lowWidth - 1);
  const int gyi1 = min(gyi + 1, lowHeight - 1);

  const int base00 = (gyi * lowWidth + gxi) * CHANNELS;
  const int base10 = (gyi * lowWidth + gxi1) * CHANNELS;
  const int base01 = (gyi1 * lowWidth + gxi) * CHANNELS;
  const int base11 = (gyi1 * lowWidth + gxi1) * CHANNELS;

  const Pixel<T, CHANNELS> p00 = load_pixel<T, CHANNELS>(lowImage + base00);
  const Pixel<T, CHANNELS> p10 = load_pixel<T, CHANNELS>(lowImage + base10);
  const Pixel<T, CHANNELS> p01 = load_pixel<T, CHANNELS>(lowImage + base01);
  const Pixel<T, CHANNELS> p11 = load_pixel<T, CHANNELS>(lowImage + base11);
  const Pixel<T, CHANNELS> pH = high_pixel();

  const F_T w00 = (1 - dx) * (1 - dy);
  const F_T w10 = dx * (1 - dy);
  const F_T w01 = (1 - dx) * dy;
  const F_T w11 = dx * dy;

  bool keep00 = true;
  bool keep10 = true;
  bool keep01 = true;
  bool keep11 = true;
  if constexpr (CHANNELS == 4) {
    keep00 = p00[3] != T(0);
    keep10 = p10[3] != T(0);
    keep01 = p01[3] != T(0);
    keep11 = p11[3] != T(0);
  }
  // dx and dy are each 0 or 0.5, so the four weights are exact and, with every neighbour kept,
  // sum to exactly 1. Dividing by that returns the numerator unchanged, so the division is skipped
  // rather than approximated.
  const bool all_kept = keep00 && keep10 && keep01 && keep11;

  Pixel<T, CHANNELS> out;
#pragma unroll
  for (int c = 0; c < CHANNELS; ++c) {
    if (CHANNELS == 4 && c == 3) {
      // alpha channel: just copy high-res alpha
      out[c] = pH[c];
    } else {
      // sample values
      F_T v00 = static_cast<F_T>(p00[c]);
      F_T v10 = static_cast<F_T>(p10[c]);
      F_T v01 = static_cast<F_T>(p01[c]);
      F_T v11 = static_cast<F_T>(p11[c]);

      F_T upVal;
      if constexpr (CHANNELS == 4) {
        // accumulate only non-transparent neighbors
        F_T sumW = 0, sumV = 0;
        if (keep00) {
          sumW += w00;
          sumV += v00 * w00;
        }
        if (keep10) {
          sumW += w10;
          sumV += v10 * w10;
        }
        if (keep01) {
          sumW += w01;
          sumV += v01 * w01;
        }
        if (keep11) {
          sumW += w11;
          sumV += v11 * w11;
        }

        if (all_kept) {
          upVal = sumV;
        } else {
          upVal = (sumW > 0) ? (sumV / sumW) : F_T(0);
        }
      } else {
        // standard bilinear
        F_T v0 = v00 * (1 - dx) + v10 * dx;
        F_T v1 = v01 * (1 - dx) + v11 * dx;
        upVal = v0 * (1 - dy) + v1 * dy;
      }

      // laplacian = high-res - upsampled
      out[c] = static_cast<T>(static_cast<F_T>(pH[c]) - upVal);
    }
  }
  return out;
}

// One image's full-resolution pixel, already read. blend_laplacian_pixel3() takes it in place of
// a pointer into the image's buffer when the camera is remapped as it is read and has no buffer;
// `present` stands for the pointer not being null.
template <typename T, int CHANNELS>
struct HighPixel {
  Pixel<T, CHANNELS> pixel;
  bool present;
};

// The Laplacian of an image in a flat buffer. `highImage` is already advanced to this thread's
// batch slice.
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> compute_laplacian_pixel(
    const T* highImage,
    int highWidth,
    const T* lowImage,
    int lowWidth,
    int lowHeight,
    int x,
    int y) {
  return laplacian_pixel_from<T, F_T, CHANNELS>(
      [&]() { return load_pixel<T, CHANNELS>(highImage + (y * highWidth + x) * CHANNELS); },
      lowImage,
      lowWidth,
      lowHeight,
      x,
      y);
}

// The Laplacian of an image whose full-resolution pixel is in hand.
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> compute_laplacian_pixel(
    const HighPixel<T, CHANNELS>& high,
    int /*highWidth*/,
    const T* lowImage,
    int lowWidth,
    int lowHeight,
    int x,
    int y) {
  return laplacian_pixel_from<T, F_T, CHANNELS>([&]() { return high.pixel; }, lowImage, lowWidth, lowHeight, x, y);
}

// Whether blend_laplacian_pixel3() was handed an image, and the alpha of its pixel; `idx` is the
// pixel's offset in a buffer.
template <typename T>
__device__ __forceinline__ bool has_high(const T* high) {
  return high != nullptr;
}
template <typename T, int CHANNELS>
__device__ __forceinline__ bool has_high(const HighPixel<T, CHANNELS>& high) {
  return high.present;
}
template <typename T>
__device__ __forceinline__ T high_alpha(const T* high, int idx) {
  return high[idx + 3];
}
template <typename T, int CHANNELS>
__device__ __forceinline__ T high_alpha(const HighPixel<T, CHANNELS>& high, int /*idx*/) {
  return high.pixel[3];
}

// Standalone Laplacian pyramid level. The per-frame panorama path fuses this into the blend; this
// kernel remains for the non-context API and for materializing the pyramids for diagnostic dumps.
template <typename T, typename F_T, int CHANNELS>
__global__ void BatchedComputeLaplacianKernel(
    const T* gaussHigh,
    int highWidth,
    int highHeight,
    const T* __restrict__ gaussLow,
    int lowWidth,
    int lowHeight,
    T* laplacian,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highWidth || y >= highHeight)
    return;

  const int highImageSize = highWidth * highHeight * CHANNELS;
  const int lowImageSize = lowWidth * lowHeight * CHANNELS;
  const Pixel<T, CHANNELS> out = compute_laplacian_pixel<T, F_T, CHANNELS>(
      gaussHigh + b * highImageSize, highWidth, gaussLow + b * lowImageSize, lowWidth, lowHeight, x, y);
  store_pixel<T, CHANNELS>(laplacian + b * highImageSize + (y * highWidth + x) * CHANNELS, out);
}

// -----------------------------------------------------------------------------
// Batched blend kernel for THREE images.
// For each channel, the three Laplacian pyramids are blended with a weighted average
// using a 3-channel mask (m₁, m₂, m₃). If channels==4, alpha is treated as a validity
// channel (alpha==0 => pixel invalid). Invalid pixels are excluded by zeroing their
// weights and renormalizing; if the mask selects only invalid pixels, we fall back
// to the valid contributor with the highest alpha (similar to cudaBlend.cu behavior).
//
// OUT is where the result goes: `T*` for a flat buffer like the inputs, which may be one of them,
// or a CudaSurface for the caller's canvas; see store_pixel_as().
//
// IN is what the three images are: `const T*` for flat buffers, or RemapSource for cameras that
// are remapped as they are read; see remapped_pixel(). Each load below then has two forms that
// produce the same pixel, and everything computed from the pixels is shared.
template <typename T, typename F_T, int CHANNELS, typename OUT = T*, typename IN = const T*>
__global__ void BatchedBlendKernel3(
    const typename NotDeduced<IN>::type lap1,
    const typename NotDeduced<IN>::type lap2,
    const typename NotDeduced<IN>::type lap3,
    const T* __restrict__ mask, // [H×W×3], single (non‐batched) mask
    OUT blended, // output [batch × H × W × channels], or a canvas
    int width,
    int height,
    int batchSize,
    const int* __restrict__ loneTaps = nullptr) {
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  int imageSize = width * height * channels;
  const T* lap1Image = nullptr;
  const T* lap2Image = nullptr;
  const T* lap3Image = nullptr;
  if constexpr (IsFlatInput<IN>::value) {
    lap1Image = lap1 + b * imageSize;
    lap2Image = lap2 + b * imageSize;
    lap3Image = lap3 + b * imageSize;
  }
  const T* maskImage = mask + (y * width + x) * 3; // 3 weights per pixel
  // A canvas is addressed by pixel rather than through a pointer; see store_pixel_as().
  T* blendImage = nullptr;
  if constexpr (IsFlatOutput<OUT>::value) {
    blendImage = blended + b * imageSize;
  }

  // Cameras that are gathered come with a lone-tap table (kNoLoneTap, cudaTypes.h). A tap says
  // the mask gives one camera all the weight here, which is the case the shortcut below answers
  // with that camera's pixel, and where in the camera's frame the maps put the pixel: this reads
  // the tap and that pixel, and neither the three weights nor the maps. Anything else is left to
  // the code below, which goes by the mask and the maps as it always has - no tap, a tap that
  // points outside the frame, and a transparent pixel, which has to pick another camera.
  if constexpr (!IsFlatInput<IN>::value) {
    const int tap = loneTaps[y * width + x];
    if (tap >= 0) {
      // No frames unless the tap names one of the three, and then lone_tap_pixel() reads nothing.
      CudaSurface<typename RemapPixelOf<IN>::type> frames{};
      if (lone_tap_camera(tap) == 0) {
        frames = lap1.src;
      } else if (lone_tap_camera(tap) == 1) {
        frames = lap2.src;
      } else if (lone_tap_camera(tap) == 2) {
        frames = lap3.src;
      }
      Pixel<T, CHANNELS> p;
      if (lone_tap_pixel<T, CHANNELS>(frames, tap, b, p)) {
        bool whole = true;
        if constexpr (channels == 4) {
          whole = static_cast<F_T>(p[3]) > static_cast<F_T>(0);
        }
        if (whole) {
          const Pixel<T, CHANNELS> sole = sole_pixel<T, F_T, CHANNELS>(p);
          if constexpr (IsFlatOutput<OUT>::value) {
            store_pixel<T, CHANNELS>(blendImage + (y * width + x) * channels, sole);
          } else {
            store_pixel_as(blended, b, x, y, sole);
          }
          return;
        }
      }
    }
  }

  // Fetch mask weights (cast to F_T)
  F_T m1 = static_cast<F_T>(maskImage[0]);
  F_T m2 = static_cast<F_T>(maskImage[1]);
  F_T m3 = static_cast<F_T>(maskImage[2]);

  // Compute flat index into each image’s pixel (all channels)
  int idx = (y * width + x) * channels;

  auto zero_pixel = []() {
    Pixel<T, CHANNELS> z;
#pragma unroll
    for (int c = 0; c < CHANNELS; ++c)
      z[c] = static_cast<T>(0);
    return z;
  };

  Pixel<T, CHANNELS> outPix;

  // One image with all the weight - most of a canvas, and all of it outside the seam bands. The
  // general path below would renormalize the weights to themselves and then evaluate
  // `1 * value + 0 * 0 + 0 * 0`, carrying that image's alpha: three divides and nine products to
  // hand back the pixel it loaded. sole_term() is that sum, so this returns the same bits without
  // doing the work.
  //
  // Only for an alpha above zero. Zero means the image is invalid here and the fallback below
  // has to pick another; a negative one the general path max-pools down to zero.
  //
  // Blending in place over that image - the stitcher does, over image 1 - the result is almost
  // always the pixel already there, and storing the same bits again would only cost the write.
  {
    const F_T zero = static_cast<F_T>(0);
    const F_T one = static_cast<F_T>(1);
    // The image itself where there is a buffer to compare with the output; a camera that is
    // gathered is told apart by number, and each one gathered in a branch of its own: taking the
    // address of a kernel parameter would move all three out of parameter space into the
    // thread's local memory.
    const T* only = nullptr;
    int soleCamera = -1;
    if (m1 == one && m2 == zero && m3 == zero) {
      only = lap1Image;
      soleCamera = 0;
    } else if (m1 == zero && m2 == one && m3 == zero) {
      only = lap2Image;
      soleCamera = 1;
    } else if (m1 == zero && m2 == zero && m3 == one) {
      only = lap3Image;
      soleCamera = 2;
    }
    if (IsFlatInput<IN>::value ? only != nullptr : soleCamera >= 0) {
      Pixel<T, CHANNELS> p;
      if constexpr (IsFlatInput<IN>::value) {
        p = load_pixel<T, CHANNELS>(only + idx);
      } else if (soleCamera == 0) {
        p = remapped_pixel<T, CHANNELS>(lap1, b, x, y);
      } else if (soleCamera == 1) {
        p = remapped_pixel<T, CHANNELS>(lap2, b, x, y);
      } else {
        p = remapped_pixel<T, CHANNELS>(lap3, b, x, y);
      }
      bool whole = true;
      if constexpr (channels == 4) {
        whole = static_cast<F_T>(p[3]) > zero;
      }
      if (whole) {
        outPix = p;
#pragma unroll
        for (int c = 0; c < (channels < 3 ? channels : 3); c++) {
          outPix[c] = sole_term<T, F_T>(p[c]);
        }
        if constexpr (IsFlatOutput<OUT>::value) {
          if (only != blendImage || !same_bits(outPix, p)) {
            store_pixel<T, CHANNELS>(blendImage + idx, outPix);
          }
        } else {
          store_pixel_as(blended, b, x, y, outPix);
        }
        return;
      }
    }
  }

  // `blended` may alias an input, so every pixel this thread needs is read before it writes.
  //
  // Only the contributors the mask gave a non-zero weight are loaded, the way
  // blend_laplacian_pixel3() below and BatchedBlendKernelN already do it. A zeroed contributor
  // cannot change `sum` whatever its alpha is, so its alpha matters only to the fallback, which
  // reads all three itself; and at four channels alpha shares a 32-byte sector with the colour,
  // so leaving the alpha unread is what leaves the sector unread. A seam mask is one-hot over
  // most of a canvas, which makes the skipped loads most of this kernel's traffic.
  //
  // A skipped contributor enters the sum as a zero pixel rather than by losing its term. The
  // expression below is the one this kernel has always evaluated, so it is contracted into the
  // same multiply-adds and every non-zero result keeps its last bit - re-associating it into an
  // accumulator, as the N-camera kernel is written, would not promise that. What the zero pixel
  // does change is `0 * value` into `0 * 0`: -0.0 into +0.0 wherever the value was negative or
  // a negative zero, and NaN into +0.0 wherever it was not finite. So a result that is exactly
  // zero can change sign, and a result that used to be NaN is now the blend of the weighted
  // contributors, and only when one behind a zero weight is negative, -0.0 or not finite. The
  // stitcher passes images and Gaussian levels here: never a negative, and neither of the other
  // two unless a floating-point frame holds one. The contextless Laplacian entry point passes
  // signed data and then reconstructs it through a sum that returns the same bits for either
  // zero.
  //
  // A camera that is gathered has no alpha to read on its own - the whole pixel comes through the
  // maps or none of it does - so a weighted one is gathered here, once, and kept for the sum.
  Pixel<T, CHANNELS> g1 = zero_pixel();
  Pixel<T, CHANNELS> g2 = zero_pixel();
  Pixel<T, CHANNELS> g3 = zero_pixel();
  if constexpr (!IsFlatInput<IN>::value) {
    if (m1 != static_cast<F_T>(0))
      g1 = remapped_pixel<T, CHANNELS>(lap1, b, x, y);
    if (m2 != static_cast<F_T>(0))
      g2 = remapped_pixel<T, CHANNELS>(lap2, b, x, y);
    if (m3 != static_cast<F_T>(0))
      g3 = remapped_pixel<T, CHANNELS>(lap3, b, x, y);
  }
  if constexpr (channels == 4) {
    // An image whose alpha is zero here is invalid and loses its mask weight; the survivors are
    // then renormalized. One scalar alpha per weighted contributor, so one that fails the test
    // never has its colour loaded at all.
    if constexpr (IsFlatInput<IN>::value) {
      if (m1 != static_cast<F_T>(0) && lap1Image[idx + 3] == static_cast<T>(0))
        m1 = static_cast<F_T>(0);
      if (m2 != static_cast<F_T>(0) && lap2Image[idx + 3] == static_cast<T>(0))
        m2 = static_cast<F_T>(0);
      if (m3 != static_cast<F_T>(0) && lap3Image[idx + 3] == static_cast<T>(0))
        m3 = static_cast<F_T>(0);
    } else {
      if (m1 != static_cast<F_T>(0) && g1[3] == static_cast<T>(0))
        m1 = static_cast<F_T>(0);
      if (m2 != static_cast<F_T>(0) && g2[3] == static_cast<T>(0))
        m2 = static_cast<F_T>(0);
      if (m3 != static_cast<F_T>(0) && g3[3] == static_cast<T>(0))
        m3 = static_cast<F_T>(0);
    }
    assert(m1 >= 0 && m1 <= 1);
    assert(m2 >= 0 && m2 <= 1);
    assert(m3 >= 0 && m3 <= 1);
    // Renormalize so that surviving weights sum to 1.0 (if any >0 remain)
    F_T sum = m1 + m2 + m3;
    if (sum > static_cast<F_T>(0)) {
      m1 /= sum;
      m2 /= sum;
      m3 /= sum;
    } else {
      // Mask selected only invalid pixels; fall back to any valid contributor.
      // This matches the 2-image behavior in cudaBlend.cu (transparent pixels lose regardless of mask).
      // The three alphas are compared as scalars and only the winner is loaded whole: this is the
      // rare branch, and holding three pixels for it would cost every thread the registers.
      if constexpr (IsFlatInput<IN>::value) {
        const T a1 = lap1Image[idx + 3];
        const T a2 = lap2Image[idx + 3];
        const T a3 = lap3Image[idx + 3];
        const T* srcImage = nullptr;
        T amax = static_cast<T>(0);
        if (a1 > amax) {
          amax = a1;
          srcImage = lap1Image;
        }
        if (a2 > amax) {
          amax = a2;
          srcImage = lap2Image;
        }
        if (a3 > amax) {
          amax = a3;
          srcImage = lap3Image;
        }
        // Copy the whole pixel (RGBA) from the chosen contributor, or zero if all are invalid.
        outPix = srcImage ? load_pixel<T, CHANNELS>(srcImage + idx) : zero_pixel();
      } else {
        // The same choice over gathered pixels: every camera is read here, weighted or not, and
        // the first of the highest alpha above zero is the one kept.
        outPix = zero_pixel();
        T amax = static_cast<T>(0);
        const Pixel<T, CHANNELS> f1 = remapped_pixel<T, CHANNELS>(lap1, b, x, y);
        if (f1[3] > amax) {
          amax = f1[3];
          outPix = f1;
        }
        const Pixel<T, CHANNELS> f2 = remapped_pixel<T, CHANNELS>(lap2, b, x, y);
        if (f2[3] > amax) {
          amax = f2[3];
          outPix = f2;
        }
        const Pixel<T, CHANNELS> f3 = remapped_pixel<T, CHANNELS>(lap3, b, x, y);
        if (f3[3] > amax) {
          amax = f3[3];
          outPix = f3;
        }
      }
      if constexpr (IsFlatOutput<OUT>::value) {
        store_pixel<T, CHANNELS>(blendImage + idx, outPix);
      } else {
        store_pixel_as(blended, b, x, y, outPix);
      }
      return;
    }
  }

  // A weighted image's pixel: read from its buffer, or the one gathered above. A camera the alpha
  // test took the weight from is a zero pixel here, as it is there. The three are initialized
  // with their pixels, not assigned them afterwards: a pixel of byte channels that is assigned
  // whole is kept packed in a register and taken apart again for the sum.
  const auto weighted_pixel = [](const T* image, int at, const Pixel<T, CHANNELS>& gathered) {
    if constexpr (IsFlatInput<IN>::value) {
      return load_pixel<T, CHANNELS>(image + at);
    } else {
      return gathered;
    }
  };
  const Pixel<T, CHANNELS> q1 = (m1 != static_cast<F_T>(0)) ? weighted_pixel(lap1Image, idx, g1) : zero_pixel();
  const Pixel<T, CHANNELS> q2 = (m2 != static_cast<F_T>(0)) ? weighted_pixel(lap2Image, idx, g2) : zero_pixel();
  const Pixel<T, CHANNELS> q3 = (m3 != static_cast<F_T>(0)) ? weighted_pixel(lap3Image, idx, g3) : zero_pixel();

  // Color channels (0..2) use m1/m2/m3; alpha is handled separately below.
  constexpr int blend_channels = channels < 3 ? channels : 3;
#pragma unroll
  for (int c = 0; c < blend_channels; c++) {
    const F_T v1 = static_cast<F_T>(q1[c]);
    const F_T v2 = static_cast<F_T>(q2[c]);
    const F_T v3 = static_cast<F_T>(q3[c]);
    outPix[c] = static_cast<T>(m1 * v1 + m2 * v2 + m3 * v3);
  }

  if constexpr (channels == 4) {
    // Alpha is max pooled over contributing (non-zero weight) pixels.
    T alpha_out = static_cast<T>(0);
    if (m1 > static_cast<F_T>(0) && static_cast<F_T>(q1[3]) > static_cast<F_T>(alpha_out))
      alpha_out = q1[3];
    if (m2 > static_cast<F_T>(0) && static_cast<F_T>(q2[3]) > static_cast<F_T>(alpha_out))
      alpha_out = q2[3];
    if (m3 > static_cast<F_T>(0) && static_cast<F_T>(q3[3]) > static_cast<F_T>(alpha_out))
      alpha_out = q3[3];
    outPix[3] = alpha_out;
  }
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(blendImage + idx, outPix);
  } else {
    store_pixel_as(blended, b, x, y, outPix);
  }
}

// -----------------------------------------------------------------------------
// Fused Laplacian + blend for THREE images.
//
// Same result as BatchedComputeLaplacianKernel on each of the three Gaussian pyramids followed by
// BatchedBlendKernel3, without materializing the three Laplacian pyramids: each image's Laplacian
// pixel is produced in registers by the shared compute_laplacian_pixel() and consumed immediately.
// That removes three full-size writes and three full-size reads per pyramid level. The blend
// below follows BatchedBlendKernel3 branch for branch, apart from the sign of a zero where one
// image has all the weight; see blend_laplacian_pixel3() for why that is left as it comes.
//
// `blended` is not __restrict__: in compact mode it aliases gaussHigh1. All three Laplacians are
// computed before anything is written, which is what makes the aliasing safe - the same property
// BatchedBlendKernel3 already relied on.
//
// One blended Laplacian pixel. Factored out so the fused Laplacian+blend+reconstruct kernel below
// consumes the identical value from the identical expression. All pointers are already advanced to
// this thread's batch slice.
//
// HIGH is how the full-resolution level of each image comes: `const T*` for a flat buffer, or
// HighPixel for the pixel of a camera that was read through its remap maps. Everything computed
// from the pixels is shared.
template <typename T, typename F_T, int CHANNELS, typename HIGH>
__device__ __forceinline__ Pixel<T, CHANNELS> blend_laplacian_pixel3(
    const HIGH high1,
    const T* low1,
    const HIGH high2,
    const T* low2,
    const HIGH high3,
    const T* low3,
    const T* mask, // [H×W×3], single (non-batched) mask
    int width,
    int lowWidth,
    int lowHeight,
    int x,
    int y) {
  constexpr int channels = CHANNELS;
  const int idx = (y * width + x) * channels;
  const T* maskImage = mask + (y * width + x) * 3; // 3 weights per pixel

  // One image's Laplacian pixel on demand. Only the images the blend actually weights are built,
  // which saves four low-resolution taps and a bilinear upsample per skipped image.
  auto laplacian = [&](const HIGH high, const T* low) {
    return compute_laplacian_pixel<T, F_T, CHANNELS>(high, width, low, lowWidth, lowHeight, x, y);
  };
  auto zero_pixel = []() {
    Pixel<T, CHANNELS> z;
#pragma unroll
    for (int c = 0; c < CHANNELS; ++c)
      z[c] = static_cast<T>(0);
    return z;
  };

  // Fetch mask weights (cast to F_T)
  F_T m1 = static_cast<F_T>(maskImage[0]);
  F_T m2 = static_cast<F_T>(maskImage[1]);
  F_T m3 = static_cast<F_T>(maskImage[2]);

  Pixel<T, CHANNELS> outPix;

  // One image with all the weight: the same shortcut as BatchedBlendKernel3, for the same reason.
  // The general path below would renormalize the weights to themselves and evaluate
  // `1 * laplacian + 0 * 0 + 0 * 0`, carrying that image's alpha, and the three divides and nine
  // products are not spent on most of a canvas. Alpha at or below zero takes the general path,
  // as there.
  //
  // That sum is the Laplacian itself for every value but -0.0, which it returns as +0.0.
  // BatchedBlendKernel3 spends a sole_term() to match it; this does not, because nothing
  // downstream can see the difference. A half Laplacian can round to -0.0, so the case is real,
  // but the pixel goes into reconstruct_pixel(), which adds it to an upsample that is never -0.0
  // and so returns the same bits for either zero, and no other reader of a blended Laplacian
  // exists. Normalizing the zero would cost three conversions each way per pixel in the widest
  // kernel of the blend for nothing, so the Laplacian is returned as it comes.
  {
    const F_T zero = static_cast<F_T>(0);
    const F_T one = static_cast<F_T>(1);
    HIGH onlyHigh{};
    const T* onlyLow = nullptr;
    if (m1 == one && m2 == zero && m3 == zero) {
      onlyHigh = high1;
      onlyLow = low1;
    } else if (m1 == zero && m2 == one && m3 == zero) {
      onlyHigh = high2;
      onlyLow = low2;
    } else if (m1 == zero && m2 == zero && m3 == one) {
      onlyHigh = high3;
      onlyLow = low3;
    }
    bool whole = has_high(onlyHigh);
    if constexpr (channels == 4) {
      whole = whole && static_cast<F_T>(high_alpha(onlyHigh, idx)) > zero;
    }
    if (whole) {
      return laplacian(onlyHigh, onlyLow);
    }
  }

  // If we have 4-channel input, an image whose alpha is zero here is invalid and loses its mask
  // weight; the survivors are then renormalized. The Laplacian passes alpha straight through, so
  // this reads the Gaussian alpha rather than building a Laplacian first - and only for images
  // the mask gave a non-zero weight, since a zero-weight image cannot change `sum` whatever its
  // alpha is. Its alpha matters only to the fallback, which reads all three itself.
  if constexpr (channels == 4) {
    if (m1 != static_cast<F_T>(0) && high_alpha(high1, idx) == static_cast<T>(0))
      m1 = static_cast<F_T>(0);
    if (m2 != static_cast<F_T>(0) && high_alpha(high2, idx) == static_cast<T>(0))
      m2 = static_cast<F_T>(0);
    if (m3 != static_cast<F_T>(0) && high_alpha(high3, idx) == static_cast<T>(0))
      m3 = static_cast<F_T>(0);
    assert(m1 >= 0 && m1 <= 1);
    assert(m2 >= 0 && m2 <= 1);
    assert(m3 >= 0 && m3 <= 1);
    // Renormalize so that surviving weights sum to 1.0 (if any >0 remain)
    F_T sum = m1 + m2 + m3;
    if (sum > static_cast<F_T>(0)) {
      m1 /= sum;
      m2 /= sum;
      m3 /= sum;
    } else {
      // Mask selected only invalid pixels; fall back to any valid contributor.
      // This matches the 2-image behavior in cudaBlend.cu (transparent pixels lose regardless of mask).
      HIGH srcHigh{};
      const T* srcLow = nullptr;
      T amax = static_cast<T>(0);
      if (high_alpha(high1, idx) > amax) {
        amax = high_alpha(high1, idx);
        srcHigh = high1;
        srcLow = low1;
      }
      if (high_alpha(high2, idx) > amax) {
        amax = high_alpha(high2, idx);
        srcHigh = high2;
        srcLow = low2;
      }
      if (high_alpha(high3, idx) > amax) {
        amax = high_alpha(high3, idx);
        srcHigh = high3;
        srcLow = low3;
      }
      // Copy the whole pixel (RGBA) from the chosen contributor, or zero if all are invalid.
      return has_high(srcHigh) ? laplacian(srcHigh, srcLow) : zero_pixel();
    }
  }

  const Pixel<T, CHANNELS> q1 = (m1 != static_cast<F_T>(0)) ? laplacian(high1, low1) : zero_pixel();
  const Pixel<T, CHANNELS> q2 = (m2 != static_cast<F_T>(0)) ? laplacian(high2, low2) : zero_pixel();
  const Pixel<T, CHANNELS> q3 = (m3 != static_cast<F_T>(0)) ? laplacian(high3, low3) : zero_pixel();

  // Color channels (0..2) use m1/m2/m3; alpha is handled separately below.
  constexpr int blend_channels = channels < 3 ? channels : 3;
#pragma unroll
  for (int c = 0; c < blend_channels; c++) {
    const F_T v1 = static_cast<F_T>(q1[c]);
    const F_T v2 = static_cast<F_T>(q2[c]);
    const F_T v3 = static_cast<F_T>(q3[c]);
    outPix[c] = static_cast<T>(m1 * v1 + m2 * v2 + m3 * v3);
  }

  if constexpr (channels == 4) {
    // Alpha is max pooled over contributing (non-zero weight) pixels.
    T alpha_out = static_cast<T>(0);
    if (m1 > static_cast<F_T>(0) && static_cast<F_T>(q1[3]) > static_cast<F_T>(alpha_out))
      alpha_out = q1[3];
    if (m2 > static_cast<F_T>(0) && static_cast<F_T>(q2[3]) > static_cast<F_T>(alpha_out))
      alpha_out = q2[3];
    if (m3 > static_cast<F_T>(0) && static_cast<F_T>(q3[3]) > static_cast<F_T>(alpha_out))
      alpha_out = q3[3];
    outPix[3] = alpha_out;
  }
  return outPix;
}

template <typename T, typename F_T, int CHANNELS>
__global__ void FusedBatchedLaplacianBlendKernel3(
    const T* gaussHigh1,
    const T* __restrict__ gaussLow1,
    const T* gaussHigh2,
    const T* __restrict__ gaussLow2,
    const T* gaussHigh3,
    const T* __restrict__ gaussLow3,
    const T* __restrict__ mask, // [H×W×3], single (non-batched) mask
    T* blended, // output [batch × H × W × channels]
    int width,
    int height,
    int lowWidth,
    int lowHeight,
    int batchSize) {
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  const int imageSize = width * height * channels;
  const int lowImageSize = lowWidth * lowHeight * channels;
  const int idx = (y * width + x) * channels;

  const Pixel<T, CHANNELS> outPix = blend_laplacian_pixel3<T, F_T, CHANNELS>(
      gaussHigh1 + b * imageSize,
      gaussLow1 + b * lowImageSize,
      gaussHigh2 + b * imageSize,
      gaussLow2 + b * lowImageSize,
      gaussHigh3 + b * imageSize,
      gaussLow3 + b * lowImageSize,
      mask,
      width,
      lowWidth,
      lowHeight,
      x,
      y);
  store_pixel<T, CHANNELS>(blended + b * imageSize + idx, outPix);
}

// -----------------------------------------------------------------------------
// One reconstructed pixel: bilinear upsample of `lowImage` at (x,y) plus the already-blended
// Laplacian pixel `pLap`. Factored out of BatchedReconstructKernel so the fused
// Laplacian+blend+reconstruct kernel adds the detail from the identical expression rather than
// from a second copy that could drift. `lowImage` is already advanced to this thread's batch slice.
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> reconstruct_pixel(
    const T* lowImage,
    int lowWidth,
    int lowHeight,
    int x,
    int y,
    const Pixel<T, CHANNELS>& pLap) {
  constexpr int channels = CHANNELS;
  const F_T F_ONE = static_cast<F_T>(1.0);

  // No center alignment — pure top-left pixel mapping.
  const int gxi = max(0, min(x >> 1, lowWidth - 1));
  const int gyi = max(0, min(y >> 1, lowHeight - 1));
  const int gxi1 = min(gxi + 1, lowWidth - 1);
  const int gyi1 = min(gyi + 1, lowHeight - 1);

  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);

  const int idx00 = (gyi * lowWidth + gxi) * channels;
  const int idx10 = (gyi * lowWidth + gxi1) * channels;
  const int idx01 = (gyi1 * lowWidth + gxi) * channels;
  const int idx11 = (gyi1 * lowWidth + gxi1) * channels;

  const Pixel<T, CHANNELS> p00 = load_pixel<T, CHANNELS>(lowImage + idx00);
  const Pixel<T, CHANNELS> p10 = load_pixel<T, CHANNELS>(lowImage + idx10);
  const Pixel<T, CHANNELS> p01 = load_pixel<T, CHANNELS>(lowImage + idx01);
  const Pixel<T, CHANNELS> p11 = load_pixel<T, CHANNELS>(lowImage + idx11);

  const F_T w00 = (F_ONE - dx) * (F_ONE - dy);
  const F_T w10 = dx * (F_ONE - dy);
  const F_T w01 = (F_ONE - dx) * dy;
  const F_T w11 = dx * dy;

  bool keep00 = true;
  bool keep10 = true;
  bool keep01 = true;
  bool keep11 = true;
  if constexpr (channels == 4) {
    keep00 = !(static_cast<F_T>(p00[3]) == F_T(0));
    keep10 = !(static_cast<F_T>(p10[3]) == F_T(0));
    keep01 = !(static_cast<F_T>(p01[3]) == F_T(0));
    keep11 = !(static_cast<F_T>(p11[3]) == F_T(0));
  }

  F_T weightSum = 0;
  if (keep00)
    weightSum += w00;
  if (keep10)
    weightSum += w10;
  if (keep01)
    weightSum += w01;
  if (keep11)
    weightSum += w11;
  // As in compute_laplacian_pixel(): with every neighbour kept the weights sum to exactly 1, and
  // a division by 1 changes nothing. Here that takes the clamp on gxi/gyi not firing, which is
  // what keeps dx and dy at 0 or 0.5; on a pyramid level, where the low level is half the high
  // one rounded up, it cannot.
  const bool all_kept = keep00 && keep10 && keep01 && keep11;

  constexpr int color_channels = channels == 4 ? 3 : channels;
  Pixel<T, CHANNELS> out;
#pragma unroll
  for (int c = 0; c < color_channels; ++c) {

    // Alpha-aware bilinear interpolation
    F_T sum = 0;

    auto try_add = [&](const Pixel<T, CHANNELS>& px, bool keep, F_T w) {
      if (!keep)
        return;
      sum += static_cast<F_T>(px[c]) * w;
    };

    try_add(p00, keep00, w00);
    try_add(p10, keep10, w10);
    try_add(p01, keep01, w01);
    try_add(p11, keep11, w11);

    // Normalize or fall back
    F_T upVal;
    if (all_kept) {
      upVal = sum;
    } else {
      upVal = (weightSum > F_T(0)) ? (sum / weightSum) : F_T(0);
    }

    // Add Laplacian detail
    F_T computedValue = upVal + static_cast<F_T>(pLap[c]);
    out[c] = static_cast<T>(computedValue);
  }

  // Alpha needs no interpolation.
  if constexpr (channels == 4) {
    out[3] = static_cast<T>(static_cast<F_T>(pLap[3]));
  }
  return out;
}

// -----------------------------------------------------------------------------
// Batched reconstruction kernel (same as two-image version).
// Standalone reconstruction level. A standard workspace never launches this: it folds the blend
// into the reconstruction instead, see FusedBatchedLaplacianBlendReconstructKernel3. What is left
// is the non-context API, which materializes every pyramid, and a compact workspace, where the
// reconstruction aliases the Gaussian scratch and the fused kernel's read order would not hold.
// Reconstructs the high-res image from a lower-res blended pyramid and adds the Laplacian.
// OUT is as for BatchedBlendKernel3: a flat buffer, or the caller's canvas at level 0.
template <typename T, typename F_T, int CHANNELS, typename OUT = T*>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
// SM 12.0 has 1536 resident threads per SM. Keep the 128-thread
// reconstruction blocks within the register budget for all 12 blocks.
__launch_bounds__(128, 12)
#endif
    void BatchedReconstructKernel(
        const T* __restrict__ lowerRes,
        int lowWidth,
        int lowHeight,
        const T* lap,
        int highWidth,
        int highHeight,
        OUT reconstruction,
        int batchSize) {
  constexpr int channels = CHANNELS;
  if constexpr (IsFlatOutput<OUT>::value) {
    assert(lowerRes != reconstruction);
  }
  // lap can equal reconstruction in destructive scratch mode.

  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highWidth || y >= highHeight)
    return;

  const int lowImageSize = lowWidth * lowHeight * channels;
  const int highImageSize = highWidth * highHeight * channels;
  const int idxOut = (y * highWidth + x) * channels;

  // `lap` can equal `reconstruction`, so read it before writing.
  const Pixel<T, CHANNELS> pLap = load_pixel<T, CHANNELS>(lap + b * highImageSize + idxOut);
  const Pixel<T, CHANNELS> out =
      reconstruct_pixel<T, F_T, CHANNELS>(lowerRes + b * lowImageSize, lowWidth, lowHeight, x, y, pLap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(reconstruction + b * highImageSize + idxOut, out);
  } else {
    store_pixel_as(reconstruction, b, x, y, out);
  }

#ifdef PRINT_STRANGE_ALPHAS
  if constexpr (channels == 4) {
    const F_T alpha = static_cast<F_T>(pLap[3]);
    if (alpha != F_T(0) && alpha != F_T(255)) {
      printf("BatchedReconstructKernel(): Strange alpha %f\n", static_cast<float>(alpha));
    }
  }
#endif
}

// -----------------------------------------------------------------------------
// Fused Laplacian + blend + reconstruct.
//
// Same result as FusedBatchedLaplacianBlendKernel3 followed by BatchedReconstructKernel, without
// materializing the blended Laplacian pyramid: the blended pixel stays in registers and the
// reconstruction's detail term reads it from there. That removes one full-resolution write and one
// full-resolution read per pyramid level.
//
// Runs the pyramid bottom-up, so it needs every image's Gaussian at `level + 1` to still hold the
// Gaussian. Compact workspaces alias the reconstruction onto gauss1, which that order would
// clobber, so they keep the two-pass route.
//
// `reconstruction` is not __restrict__: it may alias gaussHigh1. Everything is read before
// anything is written, as in the two kernels this replaces.
//
// CUPANO_ORIN_LAUNCH_BOUNDS: left alone this kernel takes 42 registers at <__half, float, 4> and
// 54 at <float, float, 4>, which gives an Orin SM ten and nine resident blocks of the twelve it
// has room for. Held to 40 it spills - a 40-byte frame at float4 - and the full-resolution launch
// still goes from 925 to 846 us at half4 and from 1245 to 1162 us at float4, on an Orin at
// 4096x1024. The three-channel instantiations fit already and do not change. SM 12.0, where
// BatchedReconstructKernel above has a bound of its own, has not been timed with one here.
//
// OUT is as for BatchedBlendKernel3: a flat buffer, or the caller's canvas at level 0.
template <typename T, typename F_T, int CHANNELS, typename OUT = T*>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendReconstructKernel3(
    const T* gaussHigh1,
    const T* __restrict__ gaussLow1,
    const T* gaussHigh2,
    const T* __restrict__ gaussLow2,
    const T* gaussHigh3,
    const T* __restrict__ gaussLow3,
    const T* __restrict__ mask,
    const T* __restrict__ reconLow,
    OUT reconstruction,
    int width,
    int height,
    int lowWidth,
    int lowHeight,
    int batchSize) {
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  const int imageSize = width * height * channels;
  const int lowImageSize = lowWidth * lowHeight * channels;
  const int idx = (y * width + x) * channels;

  const Pixel<T, CHANNELS> pLap = blend_laplacian_pixel3<T, F_T, CHANNELS>(
      gaussHigh1 + b * imageSize,
      gaussLow1 + b * lowImageSize,
      gaussHigh2 + b * imageSize,
      gaussLow2 + b * lowImageSize,
      gaussHigh3 + b * imageSize,
      gaussLow3 + b * lowImageSize,
      mask,
      width,
      lowWidth,
      lowHeight,
      x,
      y);
  const Pixel<T, CHANNELS> out =
      reconstruct_pixel<T, F_T, CHANNELS>(reconLow + b * lowImageSize, lowWidth, lowHeight, x, y, pLap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(reconstruction + b * imageSize + idx, out);
  } else {
    store_pixel_as(reconstruction, b, x, y, out);
  }

#ifdef PRINT_STRANGE_ALPHAS
  // The same check BatchedReconstructKernel runs on the blended Laplacian it loads from memory.
  // This kernel keeps that pixel in registers instead of writing it out, so without this copy the
  // diagnostic would go silent on the route almost every caller takes.
  if constexpr (channels == 4) {
    const F_T alpha = static_cast<F_T>(pLap[3]);
    if (alpha != F_T(0) && alpha != F_T(255)) {
      printf("FusedBatchedLaplacianBlendReconstructKernel3(): Strange alpha %f\n", static_cast<float>(alpha));
    }
  }
#endif
}

// -----------------------------------------------------------------------------
// The first pyramid level over cameras that are remapped as they are read.
//
// A Laplacian of more than one level reads each full-resolution remapped image twice: the
// downsample averages its 2x2 blocks into level 1, and the kernel that produces level 0 reads one
// pixel of it. Neither needs the image in a buffer. FusedBatchedDownsampleRemappedKernel3 gathers
// the blocks through the maps, and the kernels below gather the pixel, so the three remap passes
// and all three full-resolution buffers go, and every level above 0 is built and blended as
// before.
//
// blend_laplacian_pixel3() for that level. Where the lone-tap table (kNoLoneTap, cudaTypes.h) has
// a tap, the mask gives one camera all the weight and the tap says where in its frame the maps
// put the pixel: this reads the tap and that pixel, and neither the weights nor the maps. The
// result is that camera's Laplacian as it comes, which is what blend_laplacian_pixel3() returns
// for a camera with all the weight and an alpha above zero. Level 0 of a seam mask is one-hot, so
// that is every pixel a camera covers. Anything else - no tap, a tap that points outside the
// frame, a transparent pixel, which has to be handed on - gathers all three cameras through
// their maps and goes by the mask, as the flat kernels do from their buffers. `low1` to `low3`
// are already advanced to this thread's batch slice.
template <typename T, typename F_T, int CHANNELS, typename T_in>
__device__ __forceinline__ Pixel<T, CHANNELS> blend_laplacian_pixel3_remapped(
    const RemapSource<T_in>& image1,
    const T* low1,
    const RemapSource<T_in>& image2,
    const T* low2,
    const RemapSource<T_in>& image3,
    const T* low3,
    const T* mask, // [H×W×3], single (non-batched) mask
    const int* loneTaps,
    int width,
    int lowWidth,
    int lowHeight,
    int b,
    int x,
    int y) {
  const int tap = loneTaps[y * width + x];
  if (tap >= 0) {
    // No frames unless the tap names one of the three, and then lone_tap_pixel() reads nothing.
    CudaSurface<T_in> frames{};
    const T* low = nullptr;
    if (lone_tap_camera(tap) == 0) {
      frames = image1.src;
      low = low1;
    } else if (lone_tap_camera(tap) == 1) {
      frames = image2.src;
      low = low2;
    } else if (lone_tap_camera(tap) == 2) {
      frames = image3.src;
      low = low3;
    }
    HighPixel<T, CHANNELS> high{};
    if (lone_tap_pixel<T, CHANNELS>(frames, tap, b, high.pixel)) {
      bool whole = true;
      if constexpr (CHANNELS == 4) {
        whole = static_cast<F_T>(high.pixel[3]) > static_cast<F_T>(0);
      }
      if (whole) {
        return compute_laplacian_pixel<T, F_T, CHANNELS>(high, width, low, lowWidth, lowHeight, x, y);
      }
    }
  }

  const HighPixel<T, CHANNELS> high1{remapped_pixel<T, CHANNELS>(image1, b, x, y), true};
  const HighPixel<T, CHANNELS> high2{remapped_pixel<T, CHANNELS>(image2, b, x, y), true};
  const HighPixel<T, CHANNELS> high3{remapped_pixel<T, CHANNELS>(image3, b, x, y), true};
  return blend_laplacian_pixel3<T, F_T, CHANNELS>(
      high1, low1, high2, low2, high3, low3, mask, width, lowWidth, lowHeight, x, y);
}

// FusedBatchedLaplacianBlendKernel3 for level 0 of three cameras that are remapped as they are
// read. A compact workspace runs it: `blended` is the one full-resolution buffer that route still
// has, and it is none of the cameras' frames.
template <typename T, typename F_T, int CHANNELS, typename T_in>
__global__ void FusedBatchedLaplacianBlendRemappedKernel3(
    const RemapSource<T_in> image1,
    const T* __restrict__ gaussLow1,
    const RemapSource<T_in> image2,
    const T* __restrict__ gaussLow2,
    const RemapSource<T_in> image3,
    const T* __restrict__ gaussLow3,
    const T* __restrict__ mask, // [H×W×3], single (non-batched) mask
    const int* __restrict__ loneTaps,
    T* __restrict__ blended, // output [batch × H × W × channels]
    int width,
    int height,
    int lowWidth,
    int lowHeight,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  const int imageSize = width * height * CHANNELS;
  const int lowImageSize = lowWidth * lowHeight * CHANNELS;

  const Pixel<T, CHANNELS> outPix = blend_laplacian_pixel3_remapped<T, F_T, CHANNELS>(
      image1,
      gaussLow1 + b * lowImageSize,
      image2,
      gaussLow2 + b * lowImageSize,
      image3,
      gaussLow3 + b * lowImageSize,
      mask,
      loneTaps,
      width,
      lowWidth,
      lowHeight,
      b,
      x,
      y);
  store_pixel<T, CHANNELS>(blended + b * imageSize + (y * width + x) * CHANNELS, outPix);
}

// FusedBatchedLaplacianBlendReconstructKernel3 for level 0 of three cameras that are remapped as
// they are read: the kernel that writes the panorama, from a tap, a frame pixel and the three
// half-resolution levels under it. OUT is as for BatchedBlendKernel3.
//
// CUPANO_ORIN_LAUNCH_BOUNDS as on the kernel it stands in for, which runs this launch otherwise.
template <typename T, typename F_T, int CHANNELS, typename OUT, typename T_in>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendReconstructRemappedKernel3(
    const RemapSource<T_in> image1,
    const T* __restrict__ gaussLow1,
    const RemapSource<T_in> image2,
    const T* __restrict__ gaussLow2,
    const RemapSource<T_in> image3,
    const T* __restrict__ gaussLow3,
    const T* __restrict__ mask,
    const int* __restrict__ loneTaps,
    const T* __restrict__ reconLow,
    OUT reconstruction,
    int width,
    int height,
    int lowWidth,
    int lowHeight,
    int batchSize) {
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  const int imageSize = width * height * channels;
  const int lowImageSize = lowWidth * lowHeight * channels;
  const int idx = (y * width + x) * channels;

  const Pixel<T, CHANNELS> pLap = blend_laplacian_pixel3_remapped<T, F_T, CHANNELS>(
      image1,
      gaussLow1 + b * lowImageSize,
      image2,
      gaussLow2 + b * lowImageSize,
      image3,
      gaussLow3 + b * lowImageSize,
      mask,
      loneTaps,
      width,
      lowWidth,
      lowHeight,
      b,
      x,
      y);
  const Pixel<T, CHANNELS> out =
      reconstruct_pixel<T, F_T, CHANNELS>(reconLow + b * lowImageSize, lowWidth, lowHeight, x, y, pLap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(reconstruction + b * imageSize + idx, out);
  } else {
    store_pixel_as(reconstruction, b, x, y, out);
  }

#ifdef PRINT_STRANGE_ALPHAS
  // The check FusedBatchedLaplacianBlendReconstructKernel3 makes.
  if constexpr (channels == 4) {
    const F_T alpha = static_cast<F_T>(pLap[3]);
    if (alpha != F_T(0) && alpha != F_T(255)) {
      printf("FusedBatchedLaplacianBlendReconstructRemappedKernel3(): Strange alpha %f\n", static_cast<float>(alpha));
    }
  }
#endif
}
} // namespace

// The pyramid kernels take the channel count as a template parameter. The downsample and
// Laplacian launches below already spelled the 3-vs-4 choice out by hand; this macro does the
// same for the blend and reconstruction launches. Only 3 and 4 are supported, as before — the
// two pyramid entry points reject anything else up front, so the default arm is unreachable.
#define DISPATCH_CHANNELS_3_4(channels_, LAUNCH_) \
  do {                                            \
    if ((channels_) == 3) {                       \
      LAUNCH_(3);                                 \
    } else {                                      \
      LAUNCH_(4);                                 \
    }                                             \
  } while (0)

// The single-pass alpha composite has no pyramid and has always accepted [1, 4]; it validates the
// range itself, so the default arm here is unreachable too.
#define DISPATCH_CHANNELS_1_4(channels_, LAUNCH_) \
  switch (channels_) {                            \
    case 1:                                       \
      LAUNCH_(1);                                 \
      break;                                      \
    case 2:                                       \
      LAUNCH_(2);                                 \
      break;                                      \
    case 3:                                       \
      LAUNCH_(3);                                 \
      break;                                      \
    default:                                      \
      LAUNCH_(4);                                 \
      break;                                      \
  }

// =============================================================================
// Templated Host Functions: Batched Laplacian Blending for THREE images
// =============================================================================

template <typename T, typename F_T>
cudaError_t cudaBatchedLaplacianBlend3(
    const T* h_image1,
    const T* h_image2,
    const T* h_image3,
    const T* h_mask,
    T* h_output,
    int imageWidth,
    int imageHeight,
    int channels, // New parameter: 3 for RGB or 4 for RGBA
    int maxLevels,
    int batchSize,
    cudaStream_t stream) {
  if (maxLevels < 1) {
    return cudaErrorInvalidValue;
  }
  // The pyramid launches below are templated on 3 or 4 channels only.
  if (channels < 3 || channels > 4) {
    return cudaErrorInvalidValue;
  }

  // Compute widths/heights of each pyramid level:
  std::vector<int> widths(maxLevels), heights(maxLevels);
  widths[0] = imageWidth;
  heights[0] = imageHeight;
  for (int i = 1; i < maxLevels; i++) {
    int last_w = widths[i - 1];
    int last_h = heights[i - 1];
    // We can only go down so small
    constexpr int kSmallestAllowableSide = 2; // maybe useful for unit tests only
    if (last_w < kSmallestAllowableSide || last_h < kSmallestAllowableSide) {
      std::cerr << "Adjusting max levels from " << maxLevels << " to " << i << '\n' << std::flush;
      maxLevels = i;
      break;
    }
    widths[i] = (last_w + 1) / 2;
    heights[i] = (last_h + 1) / 2;
  }

  const int numLevels = maxLevels;
  widths.resize(numLevels);
  heights.resize(numLevels);

  // Size computations
  size_t imageSize = static_cast<size_t>(imageWidth) * imageHeight * channels * sizeof(T);
  // size_t maskSizeLevel = static_cast<size_t>(imageWidth) * imageHeight * 3 * sizeof(T); // 3-channel mask

  // Storage for device pointers per level:
  std::vector<T*> d_gauss1(numLevels), d_gauss2(numLevels), d_gauss3(numLevels);
  std::vector<T*> d_maskPyr(numLevels);
  std::vector<T*> d_lap1(numLevels), d_lap2(numLevels), d_lap3(numLevels);
  std::vector<T*> d_blend(numLevels);

  // --------------- Allocate level-0 arrays and copy input data to device ---------------
  size_t sizeImgLevel0 = static_cast<size_t>(widths[0]) * heights[0] * channels * batchSize * sizeof(T);
  size_t sizeMaskLevel0 = static_cast<size_t>(widths[0]) * heights[0] * 3 * sizeof(T);
  CUDA_CHECK(cudaMallocAsync((void**)&d_gauss1[0], sizeImgLevel0, stream));
  CUDA_CHECK(cudaMallocAsync((void**)&d_gauss2[0], sizeImgLevel0, stream));
  CUDA_CHECK(cudaMallocAsync((void**)&d_gauss3[0], sizeImgLevel0, stream));
  CUDA_CHECK(cudaMallocAsync((void**)&d_maskPyr[0], sizeMaskLevel0, stream));

  CUDA_CHECK(cudaMemcpyAsync(d_gauss1[0], h_image1, imageSize * batchSize, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_gauss2[0], h_image2, imageSize * batchSize, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_gauss3[0], h_image3, imageSize * batchSize, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_maskPyr[0], h_mask, sizeMaskLevel0, cudaMemcpyHostToDevice, stream));

  // --------------- Allocate device memory for higher pyramid levels (images + mask) ---------------
  for (int level = 1; level < numLevels; level++) {
    size_t sizeImg = static_cast<size_t>(widths[level]) * heights[level] * channels * batchSize * sizeof(T);
    size_t sizeMask = static_cast<size_t>(widths[level]) * heights[level] * 3 * sizeof(T);
    CUDA_CHECK(cudaMallocAsync((void**)&d_gauss1[level], sizeImg, stream));
    CUDA_CHECK(cudaMallocAsync((void**)&d_gauss2[level], sizeImg, stream));
    CUDA_CHECK(cudaMallocAsync((void**)&d_gauss3[level], sizeImg, stream));
    CUDA_CHECK(cudaMallocAsync((void**)&d_maskPyr[level], sizeMask, stream));
  }

  // --------------- Build Gaussian pyramids (downsample) ---------------
  dim3 block(32, 4, 1);
  for (int level = 0; level < numLevels - 1; level++) {
    int inW = widths[level];
    int inH = heights[level];
    int outW = widths[level + 1];
    int outH = heights[level + 1];

    dim3 gridImg((outW + block.x - 1) / block.x, (outH + block.y - 1) / block.y, batchSize);
    // These buffers are fresh from the allocator, so every pixel of a level has to be written.
    const ImageExtent whole{0, 0, outW, outH};
    assert(channels == 3 || channels == 4);
    if (channels == 3) {
      // Downsample the three image sets
      FusedBatchedDownsampleKernel3<T, F_T, 3><<<gridImg, block, 0, stream>>>(
          d_gauss1[level],
          d_gauss2[level],
          d_gauss3[level],
          inW,
          inH,
          d_gauss1[level + 1],
          d_gauss2[level + 1],
          d_gauss3[level + 1],
          outW,
          outH,
          batchSize,
          whole,
          whole,
          whole);
    } else {
      // Downsample the three image sets
      FusedBatchedDownsampleKernel3<T, F_T, 4><<<gridImg, block, 0, stream>>>(
          d_gauss1[level],
          d_gauss2[level],
          d_gauss3[level],
          inW,
          inH,
          d_gauss1[level + 1],
          d_gauss2[level + 1],
          d_gauss3[level + 1],
          outW,
          outH,
          batchSize,
          whole,
          whole,
          whole);
    }
    CUDA_CHECK(cudaGetLastError());

    // Downsample the 3-channel mask (non-batched)
    dim3 gridMask((outW + block.x - 1) / block.x, (outH + block.y - 1) / block.y, 1);

    FusedBatchedDownsampleMask3<T>
        <<<gridMask, block, 0, stream>>>(d_maskPyr[level], inW, inH, d_maskPyr[level + 1], outW, outH);
    CUDA_CHECK(cudaGetLastError());
  }

  // --------------- Build Laplacian pyramids ---------------
  for (int level = 0; level < numLevels; level++) {
    size_t sizeImg = static_cast<size_t>(widths[level]) * heights[level] * channels * batchSize * sizeof(T);
    CUDA_CHECK(cudaMallocAsync((void**)&d_lap1[level], sizeImg, stream));
    CUDA_CHECK(cudaMallocAsync((void**)&d_lap2[level], sizeImg, stream));
    CUDA_CHECK(cudaMallocAsync((void**)&d_lap3[level], sizeImg, stream));
  }

  // For levels 0..numLevels-2, compute laplacian = gaussHigh – upsample(gaussLow)
  for (int level = 0; level < numLevels - 1; level++) {
    int wH = widths[level];
    int hH = heights[level];
    int wL = widths[level + 1];
    int hL = heights[level + 1];
    dim3 gridLap((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, batchSize);
    assert(channels == 3 || channels == 4);
    if (channels == 3) {
      // Laplacian for image 1
      BatchedComputeLaplacianKernel<T, F_T, 3><<<gridLap, block, 0, stream>>>(
          d_gauss1[level], wH, hH, d_gauss1[level + 1], wL, hL, d_lap1[level], batchSize);
      CUDA_CHECK(cudaGetLastError());

      // Laplacian for image 2
      BatchedComputeLaplacianKernel<T, F_T, 3><<<gridLap, block, 0, stream>>>(
          d_gauss2[level], wH, hH, d_gauss2[level + 1], wL, hL, d_lap2[level], batchSize);
      CUDA_CHECK(cudaGetLastError());

      // Laplacian for image 3
      BatchedComputeLaplacianKernel<T, F_T, 3><<<gridLap, block, 0, stream>>>(
          d_gauss3[level], wH, hH, d_gauss3[level + 1], wL, hL, d_lap3[level], batchSize);
      CUDA_CHECK(cudaGetLastError());
    } else if (channels == 4) {
      // Laplacian for image 1
      BatchedComputeLaplacianKernel<T, F_T, 4><<<gridLap, block, 0, stream>>>(
          d_gauss1[level], wH, hH, d_gauss1[level + 1], wL, hL, d_lap1[level], batchSize);
      CUDA_CHECK(cudaGetLastError());

      // Laplacian for image 2
      BatchedComputeLaplacianKernel<T, F_T, 4><<<gridLap, block, 0, stream>>>(
          d_gauss2[level], wH, hH, d_gauss2[level + 1], wL, hL, d_lap2[level], batchSize);
      CUDA_CHECK(cudaGetLastError());

      // Laplacian for image 3
      BatchedComputeLaplacianKernel<T, F_T, 4><<<gridLap, block, 0, stream>>>(
          d_gauss3[level], wH, hH, d_gauss3[level + 1], wL, hL, d_lap3[level], batchSize);
      CUDA_CHECK(cudaGetLastError());
    } else {
      assert(false);
    }
  }

  // For the last (coarsest) level, copy Gaussian → Laplacian directly
  int last = numLevels - 1;
  size_t lastSize = static_cast<size_t>(widths[last]) * heights[last] * channels * batchSize * sizeof(T);
  CUDA_CHECK(cudaMemcpyAsync(d_lap1[last], d_gauss1[last], lastSize, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_lap2[last], d_gauss2[last], lastSize, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_lap3[last], d_gauss3[last], lastSize, cudaMemcpyDeviceToDevice, stream));

  // --------------- Blend the Laplacian pyramids using the 3-channel mask ---------------
  for (int level = 0; level < numLevels; level++) {
    int w = widths[level];
    int h = heights[level];
    size_t sizeImg = static_cast<size_t>(w) * h * channels * batchSize * sizeof(T);
    CUDA_CHECK(cudaMallocAsync((void**)&d_blend[level], sizeImg, stream));

    dim3 gridBlend((w + block.x - 1) / block.x, (h + block.y - 1) / block.y, batchSize);

#define LAUNCH_BLEND3(C)                                           \
  BatchedBlendKernel3<T, F_T, C><<<gridBlend, block, 0, stream>>>( \
      d_lap1[level],                                               \
      d_lap2[level],                                               \
      d_lap3[level],                                               \
      d_maskPyr[level], /* 3-channel mask at this level */         \
      d_blend[level],                                              \
      w,                                                           \
      h,                                                           \
      batchSize)
    DISPATCH_CHANNELS_3_4(channels, LAUNCH_BLEND3);
#undef LAUNCH_BLEND3
    CUDA_CHECK(cudaGetLastError());
  }

  // --------------- Reconstruct the final blended image (bottom-up) ---------------
  T* d_reconstruct = nullptr;
  size_t sizeCoarse = static_cast<size_t>(widths[last]) * heights[last] * channels * batchSize * sizeof(T);
  CUDA_CHECK(cudaMallocAsync((void**)&d_reconstruct, sizeCoarse, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_reconstruct, d_blend[last], sizeCoarse, cudaMemcpyDeviceToDevice, stream));

  for (int level = numLevels - 2; level >= 0; level--) {
    int wH = widths[level];
    int hH = heights[level];
    int wL = widths[level + 1];
    int hL = heights[level + 1];
    size_t sizeHigh = static_cast<size_t>(wH) * hH * channels * batchSize * sizeof(T);
    T* d_temp = nullptr;
    CUDA_CHECK(cudaMallocAsync((void**)&d_temp, sizeHigh, stream));

    dim3 gridRecon((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, batchSize);

#define LAUNCH_RECONSTRUCT3(C)        \
  BatchedReconstructKernel<T, F_T, C> \
      <<<gridRecon, block, 0, stream>>>(d_reconstruct, wL, hL, d_blend[level], wH, hH, d_temp, batchSize)
    DISPATCH_CHANNELS_3_4(channels, LAUNCH_RECONSTRUCT3);
#undef LAUNCH_RECONSTRUCT3
    CUDA_CHECK(cudaGetLastError());

    cudaFreeAsync(d_reconstruct, stream);
    d_reconstruct = d_temp;
  }

  // Copy final blended image(s) back to host
  CUDA_CHECK(cudaMemcpyAsync(h_output, d_reconstruct, imageSize * batchSize, cudaMemcpyDeviceToHost, stream));
  cudaFreeAsync(d_reconstruct, stream);

  // --------------- Cleanup allocated device memory ---------------
  for (int level = 0; level < numLevels; level++) {
    cudaFreeAsync(d_gauss1[level], stream);
    cudaFreeAsync(d_gauss2[level], stream);
    cudaFreeAsync(d_gauss3[level], stream);
    cudaFreeAsync(d_maskPyr[level], stream);
    cudaFreeAsync(d_lap1[level], stream);
    cudaFreeAsync(d_lap2[level], stream);
    cudaFreeAsync(d_lap3[level], stream);
    cudaFreeAsync(d_blend[level], stream);
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// Templated version with context, now accepting three images and a 3-channel mask.
// cudaBatchedLaplacianBlendWithContext3() and cudaBatchedLaplacianBlendToCanvas3(): OUT is `T*`
// for the one and a CudaSurface for the other. Only the kernel that produces level 0 sees the
// difference; every level above it is a flat buffer either way.
//
// IN is how the three images come. `const T*` is flat buffers, which are level 0 of the Gaussian
// pyramids. RemapSource<T_in> is cameras that are remapped as they are read, for
// cudaBatchedLaplacianBlendRemapped3() and ...ToCanvas3(), with GATHER_CHANNELS the channel count
// of their compute type. Those have no level-0 buffer: the downsample that builds level 1 and
// the kernel that produces level 0 gather their pixels through the maps, the latter by way of
// `d_loneTaps` where the table has a tap. Every level above 0 is built and blended as before. A
// compact workspace still blends level 0 into a full-resolution buffer before it reconstructs,
// and `d_scratch` is that buffer; nothing else reads either argument.
template <typename T, typename F_T, typename OUT, typename IN = const T*, int GATHER_CHANNELS = 0>
static cudaError_t laplacian_blend_with_context3(
    const typename NotDeduced<IN>::type& image1,
    const typename NotDeduced<IN>::type& image2,
    const typename NotDeduced<IN>::type& image3,
    T* d_scratch,
    const int* d_loneTaps,
    const T* d_mask,
    OUT d_output,
    CudaBatchLaplacianBlendContext3<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  constexpr bool kGathers = !IsFlatInput<IN>::value;
  // The pyramid launches below are templated on 3 or 4 channels only.
  if (channels < 3 || channels > 4) {
    return cudaErrorInvalidValue;
  }
  // The buffer a compact workspace blends level 0 into, when the cameras bring none.
  T* const level0Scratch = kGathers && context.reuseInputs ? d_scratch : nullptr;
  if constexpr (kGathers) {
    if (channels != GATHER_CHANNELS || !d_loneTaps)
      return cudaErrorInvalidValue;
    if (!remap_source_is_valid(image1) || !remap_source_is_valid(image2) || !remap_source_is_valid(image3))
      return cudaErrorInvalidValue;
    if (context.reuseInputs && context.numLevels > 1 && !d_scratch)
      return cudaErrorInvalidValue;
  }
  // A context belongs to the way its images came on the first call: level 0 of its second
  // Gaussian pyramid is the caller's buffer, or there is none. The other kind of call would read
  // a level that is not there, or blend buffers the caller never filled.
  if (context.initialized && kGathers != (context.d_gauss2[0] == nullptr))
    return cudaErrorInvalidValue;

  CUDA_CHECK(context.completion.initialize());
  hm::gpu::CudaStreamFence::RecordOnExit record_completion(context.completion, stream);

  // --------------- Initialization: allocate buffers if needed ---------------
  if (!context.initialized) {
    // A first call that failed further down left its extents latched, and comes back through
    // here. The levels below are allocated and zeroed afresh, so the latch goes with the old
    // ones and this call derives its own, as the two- and N-image blenders do.
    for (std::vector<ImageExtent>& extents : context.levelExtents)
      extents.clear();
    int maxLevels = context.numLevels;
    // Set up pyramid dimensions
    if (maxLevels < 1) {
      return cudaErrorInvalidValue;
    }

    // Compute widths/heights of each pyramid level:
    std::vector<int> widths(maxLevels), heights(maxLevels);
    context.widths[0] = context.imageWidth;
    context.heights[0] = context.imageHeight;
    for (int i = 1; i < maxLevels; i++) {
      int last_w = context.widths[i - 1];
      int last_h = context.heights[i - 1];
      // We can only go down so small
      constexpr int kSmallestAllowableSide = 2; // maybe useful for unit tests only
      if (last_w < kSmallestAllowableSide || last_h < kSmallestAllowableSide) {
        std::cerr << "Adjusting max levels from " << maxLevels << " to " << i << '\n' << std::flush;
        maxLevels = i;
        break;
      }
      context.widths[i] = (last_w + 1) / 2;
      context.heights[i] = (last_h + 1) / 2;
    }
    context.numLevels = maxLevels;
    widths.resize(context.numLevels);
    heights.resize(context.numLevels);

    for (int level = 0; level < context.numLevels; level++) {
      int w = context.widths[level];
      int h = context.heights[level];
      size_t sizeImg = static_cast<size_t>(w) * h * channels * context.batchSize * sizeof(T);
      size_t sizeMask = static_cast<size_t>(w) * h * 3 * sizeof(T);

      // Allocate the deepest blended level. A standard workspace produces each image's Laplacian
      // in registers and folds every finer blended level into the reconstruction, so d_lap1/2/3
      // and the finer d_blend levels are written by nothing: four pyramids, better than five
      // full-resolution frames, that used to be allocated and left untouched. With a single level
      // even the deepest one is the output.
      if (!context.reuseInputs && level > 0 && level == context.numLevels - 1) {
        CUDA_CHECK(cudaMallocAsync((void**)&context.d_blend[level], sizeImg, stream));
        context.allocation_size += sizeImg;
      }

      if (level > 0) {
        // For levels > 0, allocate gauss and mask as well
        CUDA_CHECK(cudaMallocAsync((void**)&context.d_maskPyr[level], sizeMask, stream));
        context.allocation_size += sizeMask;
        CUDA_CHECK(cudaMallocAsync((void**)&context.d_gauss1[level], sizeImg, stream));
        context.allocation_size += sizeImg;
        CUDA_CHECK(cudaMallocAsync((void**)&context.d_gauss2[level], sizeImg, stream));
        context.allocation_size += sizeImg;
        CUDA_CHECK(cudaMallocAsync((void**)&context.d_gauss3[level], sizeImg, stream));
        context.allocation_size += sizeImg;
        // The downsample only ever writes inside levelExtents, and this is the zero it leaves
        // the rest holding. Once, here. Two other things write a Gaussian level: a compact
        // workspace's blend, over image 1's, which are built whole for that reason, and
        // cudaBatchedLaplacianBlendOptimized3(), which drops the extents when it does.
        if (!context.reuseInputs)
          CUDA_CHECK(cudaMemsetAsync(context.d_gauss1[level], 0, sizeImg, stream));
        CUDA_CHECK(cudaMemsetAsync(context.d_gauss2[level], 0, sizeImg, stream));
        CUDA_CHECK(cudaMemsetAsync(context.d_gauss3[level], 0, sizeImg, stream));
        if (!context.reuseInputs) {
          if (level < context.numLevels - 1) {
            CUDA_CHECK(cudaMallocAsync((void**)&context.d_reconstruct[level], sizeImg, stream));
            context.allocation_size += sizeImg;
          } else {
            // The coarsest level is reconstructed where it is blended.
            context.d_reconstruct[level] = context.d_blend[level];
          }
        }
      } else {
        // Level 0: pointers come from user
        context.d_maskPyr[0] = const_cast<T*>(d_mask);
        if constexpr (kGathers) {
          // No level-0 images. A compact workspace blends level 0 into d_gauss1[0] all the same.
          context.d_gauss1[0] = level0Scratch;
          context.d_gauss2[0] = nullptr;
          context.d_gauss3[0] = nullptr;
        } else {
          context.d_gauss1[0] = const_cast<T*>(image1);
          context.d_gauss2[0] = const_cast<T*>(image2);
          context.d_gauss3[0] = const_cast<T*>(image3);
        }
      }
      if (context.reuseInputs) {
        context.d_lap1[level] = context.d_gauss1[level];
        context.d_lap2[level] = context.d_gauss2[level];
        context.d_lap3[level] = context.d_gauss3[level];
        context.d_blend[level] = context.d_gauss1[level];
        if (level > 0)
          context.d_reconstruct[level] = context.d_blend[level];
      }
    }
  }

  // SHOWIMGLVL_SCALED(d_gauss1, 0, 10);
  // SHOWIMGLVL(d_gauss2, 0);
  // SHOWIMGLVL(d_gauss3, 0);

  // Outside the block above because cudaBatchedLaplacianBlendOptimized3() may have initialized
  // this context first, or run on it since. The levels it allocates are never zeroed and the
  // ones it finds it writes end to end, so after it they are rebuilt whole whatever the caller
  // knows about the images. So are image 1's in a compact workspace, which blends and
  // reconstructs in place over them; images 2 and 3's only ever hold their Gaussians.
  if (context.levelExtents[0].empty()) {
    const ImageExtent whole{0, 0, context.imageWidth, context.imageHeight};
    for (size_t i = 0; i < context.levelExtents.size(); i++) {
      const bool zeroed = !context.initialized && !(context.reuseInputs && i == 0);
      std::vector<ImageExtent>& extents = context.levelExtents[i];
      extents.resize(context.numLevels);
      extents[0] = zeroed ? clip_extent(context.imageExtents[i], context.imageWidth, context.imageHeight) : whole;
      for (int level = 1; level < context.numLevels; level++) {
        extents[level] = halve_extent(extents[level - 1]);
      }
    }
  }
  // An extent that has grown since it was latched would be blended against levels that are still
  // zero outside the old one.
  if (!extents_within_latched(context.imageExtents, context.levelExtents, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4, 1);

  // The level-0 mask pointer is latched during initialization. Cache its derived levels by
  // default; callers that update the latched allocation in place can request a rebuild.
  if (!context.initialized || !cacheMaskPyramid) {
    for (int level = 0; level < context.numLevels - 1; level++) {
      const int wH = context.widths[level];
      const int hH = context.heights[level];
      const int wL = context.widths[level + 1];
      const int hL = context.heights[level + 1];
      dim3 gridMask((wL + block.x - 1) / block.x, (hL + block.y - 1) / block.y, 1);
      FusedBatchedDownsampleMask3<T>
          <<<gridMask, block, 0, stream>>>(context.d_maskPyr[level], wH, hH, context.d_maskPyr[level + 1], wL, hL);
      CUDA_CHECK(cudaGetLastError());
    }
  }
  if (context.initialized) {
    assert(context.d_maskPyr[0] == d_mask);
    if constexpr (kGathers) {
      assert(context.d_gauss1[0] == level0Scratch);
    } else {
      assert(context.d_gauss1[0] == image1);
      assert(context.d_gauss2[0] == image2);
      assert(context.d_gauss3[0] == image3);
    }
  }

  // --------------- Build Gaussian pyramids (downsample) ---------------
  for (int level = 0; level < context.numLevels - 1; level++) {
    int wH = context.widths[level];
    int hH = context.heights[level];
    int wL = context.widths[level + 1];
    int hL = context.heights[level + 1];

    dim3 gridImg((wL + block.x - 1) / block.x, (hL + block.y - 1) / block.y, context.batchSize);

    // Level 1 of cameras that are remapped as they are read comes straight from their frames.
    if constexpr (kGathers) {
      if (level == 0) {
        using T_in = typename RemapPixelOf<IN>::type;
        FusedBatchedDownsampleRemappedKernel3<T, F_T, GATHER_CHANNELS, T_in><<<gridImg, block, 0, stream>>>(
            image1,
            image2,
            image3,
            wH,
            hH,
            context.d_gauss1[1],
            context.d_gauss2[1],
            context.d_gauss3[1],
            wL,
            hL,
            context.batchSize,
            context.levelExtents[0][1],
            context.levelExtents[1][1],
            context.levelExtents[2][1]);
        CUDA_CHECK(cudaGetLastError());
        continue;
      }
    }

    assert(channels == 3 || channels == 4);
    if (channels == 3) {
      // Downsample the three image sets
      // Downsample the three image sets
      FusedBatchedDownsampleKernel3<T, F_T, 3><<<gridImg, block, 0, stream>>>(
          context.d_gauss1[level],
          context.d_gauss2[level],
          context.d_gauss3[level],
          wH,
          hH,
          context.d_gauss1[level + 1],
          context.d_gauss2[level + 1],
          context.d_gauss3[level + 1],
          wL,
          hL,
          context.batchSize,
          context.levelExtents[0][level + 1],
          context.levelExtents[1][level + 1],
          context.levelExtents[2][level + 1]);
    } else {
      // Downsample the three image sets
      // Downsample the three image sets
      FusedBatchedDownsampleKernel3<T, F_T, 4><<<gridImg, block, 0, stream>>>(
          context.d_gauss1[level],
          context.d_gauss2[level],
          context.d_gauss3[level],
          wH,
          hH,
          context.d_gauss1[level + 1],
          context.d_gauss2[level + 1],
          context.d_gauss3[level + 1],
          wL,
          hL,
          context.batchSize,
          context.levelExtents[0][level + 1],
          context.levelExtents[1][level + 1],
          context.levelExtents[2][level + 1]);
    }

    // print_min_max(context, context.d_gauss1, 0, channels);
    // print_min_max(context, context.d_gauss1, 1, channels);

    CUDA_CHECK(cudaGetLastError());

    // SHOWIMGLVL_SCALEDSQ(d_gauss1, level, 4.0);

    // context.show_image(std::string("d_gauss1 level ") + std::to_string(level), context.d_gauss1, level, channels,
    // true); context.show_image(std::string("d_gauss2 level ") + std::to_string(level), context.d_gauss2, level,
    // channels, true); context.show_image(std::string("d_gauss3 level ") + std::to_string(level), context.d_gauss3,
    // level, channels, true);
  }

  const int last = context.numLevels - 1;

  // --------------- Fused Laplacian + blend, levels [0, last) ---------------
  //
  // The three Laplacian pyramids are never materialized; see FusedBatchedLaplacianBlendKernel3.
  // Ascending level order is required (and was already required by the split kernels in compact
  // mode): level L reads Gaussian level L+1 as its upsample taps, and in compact mode level L+1's
  // own output aliases that buffer.
  //
  // A standard workspace skips this loop entirely and folds the blend into the reconstruction
  // below, because there the reconstruction has its own buffers and the bottom-up order is safe.
  for (int level = 0; context.reuseInputs && level < last; level++) {
    int wH = context.widths[level];
    int hH = context.heights[level];
    int wL = context.widths[level + 1];
    int hL = context.heights[level + 1];

    dim3 gridLap((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, context.batchSize);

    if constexpr (kGathers) {
      if (level == 0) {
        using T_in = typename RemapPixelOf<IN>::type;
        FusedBatchedLaplacianBlendRemappedKernel3<T, F_T, GATHER_CHANNELS, T_in><<<gridLap, block, 0, stream>>>(
            image1,
            context.d_gauss1[1],
            image2,
            context.d_gauss2[1],
            image3,
            context.d_gauss3[1],
            context.d_maskPyr[0],
            d_loneTaps,
            context.d_blend[0],
            wH,
            hH,
            wL,
            hL,
            context.batchSize);
        CUDA_CHECK(cudaGetLastError());
        continue;
      }
    }

#define LAUNCH_FUSED_LAPLACIAN_BLEND3(C)                                       \
  FusedBatchedLaplacianBlendKernel3<T, F_T, C><<<gridLap, block, 0, stream>>>( \
      context.d_gauss1[level],                                                 \
      context.d_gauss1[level + 1],                                             \
      context.d_gauss2[level],                                                 \
      context.d_gauss2[level + 1],                                             \
      context.d_gauss3[level],                                                 \
      context.d_gauss3[level + 1],                                             \
      context.d_maskPyr[level],                                                \
      context.d_blend[level],                                                  \
      wH,                                                                      \
      hH,                                                                      \
      wL,                                                                      \
      hL,                                                                      \
      context.batchSize)
    DISPATCH_CHANNELS_3_4(channels, LAUNCH_FUSED_LAPLACIAN_BLEND3);
#undef LAUNCH_FUSED_LAPLACIAN_BLEND3
    CUDA_CHECK(cudaGetLastError());
  }

  // --------------- Last level: its Laplacian is the Gaussian itself ---------------
  //
  // The plain blend reads the Gaussian directly, so the three coarsest-level device-to-device
  // copies are gone. This must be issued after the fused loop: in compact mode it writes
  // d_gauss1[last], which the level == last - 1 fused launch reads as its upsample taps.
  //
  // The result is the reconstruction of this level, so the loop below reads it where the blend
  // put it. With a single level there is nothing to reconstruct and the blend writes the output.
  {
    int w = context.widths[last];
    int h = context.heights[last];
    dim3 gridBlend((w + block.x - 1) / block.x, (h + block.y - 1) / block.y, context.batchSize);

#define LAUNCH_BLEND3(C, OUT_, output_)                                  \
  BatchedBlendKernel3<T, F_T, C, OUT_><<<gridBlend, block, 0, stream>>>( \
      context.d_gauss1[last],                                            \
      context.d_gauss2[last],                                            \
      context.d_gauss3[last],                                            \
      context.d_maskPyr[last],                                           \
      output_,                                                           \
      w,                                                                 \
      h,                                                                 \
      context.batchSize)
    if (last == 0) {
      if constexpr (kGathers) {
        // One level is the single-pass blend; see cudaBatchedAlphaBlendRemapped3().
        BatchedBlendKernel3<T, F_T, GATHER_CHANNELS, OUT, IN><<<gridBlend, block, 0, stream>>>(
            image1, image2, image3, context.d_maskPyr[0], d_output, w, h, context.batchSize, d_loneTaps);
      } else {
#define LAUNCH_ONLY_LEVEL3(C) LAUNCH_BLEND3(C, OUT, d_output)
        DISPATCH_CHANNELS_3_4(channels, LAUNCH_ONLY_LEVEL3);
#undef LAUNCH_ONLY_LEVEL3
      }
    } else {
#define LAUNCH_COARSEST_LEVEL3(C) LAUNCH_BLEND3(C, T*, context.d_blend[last])
      DISPATCH_CHANNELS_3_4(channels, LAUNCH_COARSEST_LEVEL3);
#undef LAUNCH_COARSEST_LEVEL3
    }
#undef LAUNCH_BLEND3
    CUDA_CHECK(cudaGetLastError());
  }

  // --------------- Reconstruct the final image ---------------
  // Down to level 1 in the context's own buffers, and from there into the output.
  T* d_reconstruct = (last > 0) ? context.d_blend[last] : nullptr;
  for (int level = context.numLevels - 2; level >= 0; level--) {
    int wH = context.widths[level];
    int hH = context.heights[level];
    int wL = context.widths[level + 1];
    int hL = context.heights[level + 1];

    T* d_temp = (level > 0) ? context.d_reconstruct[level] : nullptr;
    assert(d_temp || level == 0);

    dim3 gridRecon((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, context.batchSize);

#define LAUNCH_RECONSTRUCT3(C, OUT_, output_)                                 \
  BatchedReconstructKernel<T, F_T, C, OUT_><<<gridRecon, block, 0, stream>>>( \
      d_reconstruct, wL, hL, context.d_blend[level], wH, hH, output_, context.batchSize)
#define LAUNCH_FUSED_RECONSTRUCT3(C, OUT_, output_)                                               \
  FusedBatchedLaplacianBlendReconstructKernel3<T, F_T, C, OUT_><<<gridRecon, block, 0, stream>>>( \
      context.d_gauss1[level],                                                                    \
      context.d_gauss1[level + 1],                                                                \
      context.d_gauss2[level],                                                                    \
      context.d_gauss2[level + 1],                                                                \
      context.d_gauss3[level],                                                                    \
      context.d_gauss3[level + 1],                                                                \
      context.d_maskPyr[level],                                                                   \
      d_reconstruct,                                                                              \
      output_,                                                                                    \
      wH,                                                                                         \
      hH,                                                                                         \
      wL,                                                                                         \
      hL,                                                                                         \
      context.batchSize)
#define LAUNCH_LEVEL3(C)                      \
  if (context.reuseInputs) {                  \
    LAUNCH_RECONSTRUCT3(C, T*, d_temp);       \
  } else {                                    \
    LAUNCH_FUSED_RECONSTRUCT3(C, T*, d_temp); \
  }
#define LAUNCH_LEVEL3_0(C)                       \
  if (context.reuseInputs) {                     \
    LAUNCH_RECONSTRUCT3(C, OUT, d_output);       \
  } else {                                       \
    LAUNCH_FUSED_RECONSTRUCT3(C, OUT, d_output); \
  }
#define LAUNCH_COMPACT_LEVEL3_0(C) LAUNCH_RECONSTRUCT3(C, OUT, d_output)
    if (level > 0) {
      DISPATCH_CHANNELS_3_4(channels, LAUNCH_LEVEL3);
    } else if constexpr (kGathers) {
      // A compact workspace has level 0 blended in d_blend[0] by now, whichever way it was read.
      if (context.reuseInputs) {
        DISPATCH_CHANNELS_3_4(channels, LAUNCH_COMPACT_LEVEL3_0);
      } else {
        using T_in = typename RemapPixelOf<IN>::type;
        FusedBatchedLaplacianBlendReconstructRemappedKernel3<T, F_T, GATHER_CHANNELS, OUT, T_in>
            <<<gridRecon, block, 0, stream>>>(
                image1,
                context.d_gauss1[1],
                image2,
                context.d_gauss2[1],
                image3,
                context.d_gauss3[1],
                context.d_maskPyr[0],
                d_loneTaps,
                d_reconstruct,
                d_output,
                wH,
                hH,
                wL,
                hL,
                context.batchSize);
      }
    } else {
      DISPATCH_CHANNELS_3_4(channels, LAUNCH_LEVEL3_0);
    }
#undef LAUNCH_COMPACT_LEVEL3_0
#undef LAUNCH_LEVEL3_0
#undef LAUNCH_LEVEL3
#undef LAUNCH_FUSED_RECONSTRUCT3
#undef LAUNCH_RECONSTRUCT3

    CUDA_CHECK(cudaGetLastError());

    d_reconstruct = d_temp;
  }
  context.initialized = true;
  return cudaSuccess;
}

template <typename T, typename F_T>
cudaError_t cudaBatchedLaplacianBlendWithContext3(
    const T* d_image1,
    const T* d_image2,
    const T* d_image3,
    const T* d_mask,
    T* d_output,
    CudaBatchLaplacianBlendContext3<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  // The last kernel stores through this pointer, and a store that faults on the device comes
  // back, if at all, from some later call.
  if (!d_output)
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context3<T, F_T, T*>(
      d_image1, d_image2, d_image3, nullptr, nullptr, d_mask, d_output, context, channels, stream, cacheMaskPyramid);
}

template <typename T, typename T_out, typename F_T>
cudaError_t cudaBatchedLaplacianBlendToCanvas3(
    const T* d_image1,
    const T* d_image2,
    const T* d_image3,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext3<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  if (channels != 3 && channels != 4)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context3<T, F_T, CudaSurface<T_out>>(
      d_image1, d_image2, d_image3, nullptr, nullptr, d_mask, canvas, context, channels, stream, cacheMaskPyramid);
}

// -----------------------------------------------------------------------------
// The Laplacian blend over cameras that are remapped as they are read; see
// laplacian_blend_with_context3().
// -----------------------------------------------------------------------------
template <typename T_in, typename T_compute, typename F_T>
cudaError_t cudaBatchedLaplacianBlendRemapped3(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const RemapSource<T_in>& image3,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    BaseScalar_t<T_compute>* d_output,
    CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!d_mask || !d_output)
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context3<T, F_T, T*, RemapSource<T_in>, kChannels>(
      image1, image2, image3, d_scratch, d_loneTaps, d_mask, d_output, context, kChannels, stream, cacheMaskPyramid);
}

template <typename T_in, typename T_compute, typename T_out, typename F_T>
cudaError_t cudaBatchedLaplacianBlendRemappedToCanvas3(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const RemapSource<T_in>& image3,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!d_mask)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context3<T, F_T, CudaSurface<T_out>, RemapSource<T_in>, kChannels>(
      image1, image2, image3, d_scratch, d_loneTaps, d_mask, canvas, context, kChannels, stream, cacheMaskPyramid);
}

#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED3(T_in, T_compute)                     \
  template cudaError_t cudaBatchedLaplacianBlendRemapped3<T_in, T_compute, float>( \
      const RemapSource<T_in>&,                                                    \
      const RemapSource<T_in>&,                                                    \
      const RemapSource<T_in>&,                                                    \
      const BaseScalar_t<T_compute>*,                                              \
      const int*,                                                                  \
      BaseScalar_t<T_compute>*,                                                    \
      BaseScalar_t<T_compute>*,                                                    \
      CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>&,                   \
      cudaStream_t,                                                                \
      bool);
#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS3(T_in, T_compute)                           \
  template cudaError_t cudaBatchedLaplacianBlendRemappedToCanvas3<T_in, T_compute, uchar4, float>( \
      const RemapSource<T_in>&,                                                                    \
      const RemapSource<T_in>&,                                                                    \
      const RemapSource<T_in>&,                                                                    \
      const BaseScalar_t<T_compute>*,                                                              \
      const int*,                                                                                  \
      BaseScalar_t<T_compute>*,                                                                    \
      const CudaSurface<uchar4>&,                                                                  \
      CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>&,                                   \
      cudaStream_t,                                                                                \
      bool);

CUPANO_REMAPPED_ALPHA_PAIRS(INSTANTIATE_LAPLACIAN_BLEND_REMAPPED3)
CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS(INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS3)

#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS3
#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED3

// =============================================================================
// Explicit template instantiations (already declared in header).
// =============================================================================

/**
 * @brief Explicit template instantiations for supported data types (3-image version).
 *        Currently instantiated for float and unsigned char.
 */
#define INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND3(T)         \
  template cudaError_t cudaBatchedLaplacianBlend3<T, float>( \
      const T* h_image1,                                     \
      const T* h_image2,                                     \
      const T* h_image3,                                     \
      const T* h_mask,                                       \
      T* h_output,                                           \
      int imageWidth,                                        \
      int imageHeight,                                       \
      int channels,                                          \
      int maxLevels,                                         \
      int batchSize,                                         \
      cudaStream_t stream);

#define INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_WITH_CONTEXT3(T)       \
  template cudaError_t cudaBatchedLaplacianBlendWithContext3<T, float>( \
      const T* d_image1,                                                \
      const T* d_image2,                                                \
      const T* d_image3,                                                \
      const T* d_mask,                                                  \
      T* d_output,                                                      \
      CudaBatchLaplacianBlendContext3<T>& context,                      \
      int channels,                                                     \
      cudaStream_t stream,                                              \
      bool cacheMaskPyramid);

template cudaError_t cudaBatchedLaplacianBlend3<float, float>(
    const float* h_image1,
    const float* h_image2,
    const float* h_image3,
    const float* h_mask,
    float* h_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int numLevels,
    int batchSize,
    cudaStream_t stream);

template cudaError_t cudaBatchedLaplacianBlend3<unsigned char, float>(
    const unsigned char* h_image1,
    const unsigned char* h_image2,
    const unsigned char* h_image3,
    const unsigned char* h_mask,
    unsigned char* h_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int numLevels,
    int batchSize,
    cudaStream_t stream);

template cudaError_t cudaBatchedLaplacianBlend3<__half, float>(
    const __half* h_image1,
    const __half* h_image2,
    const __half* h_image3,
    const __half* h_mask,
    __half* h_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int numLevels,
    int batchSize,
    cudaStream_t stream);

template cudaError_t cudaBatchedLaplacianBlendWithContext3<float, float>(
    const float* d_image1,
    const float* d_image2,
    const float* d_image3,
    const float* d_mask,
    float* d_output,
    CudaBatchLaplacianBlendContext3<float>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid);

template cudaError_t cudaBatchedLaplacianBlendWithContext3<__half, float>(
    const __half* d_image1,
    const __half* d_image2,
    const __half* d_image3,
    const __half* d_mask,
    __half* d_output,
    CudaBatchLaplacianBlendContext3<__half>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid);

template cudaError_t cudaBatchedLaplacianBlendWithContext3<unsigned char, float>(
    const unsigned char* d_image1,
    const unsigned char* d_image2,
    const unsigned char* d_image3,
    const unsigned char* d_mask,
    unsigned char* d_output,
    CudaBatchLaplacianBlendContext3<unsigned char>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid);

#define INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS3(T, T_out)       \
  template cudaError_t cudaBatchedLaplacianBlendToCanvas3<T, T_out, float>( \
      const T* d_image1,                                                    \
      const T* d_image2,                                                    \
      const T* d_image3,                                                    \
      const T* d_mask,                                                      \
      const CudaSurface<T_out>& canvas,                                     \
      CudaBatchLaplacianBlendContext3<T>& context,                          \
      int channels,                                                         \
      cudaStream_t stream,                                                  \
      bool cacheMaskPyramid);

INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS3(__half, uchar4)
INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS3(float, uchar4)

#undef INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS3

// -----------------------------------------------------------------------------
// Single-pass alpha composite: level 0 of the Laplacian blend, without the pyramid.
// -----------------------------------------------------------------------------
template <typename T, typename F_T>
cudaError_t cudaBatchedAlphaBlend3(
    const T* d_image1,
    const T* d_image2,
    const T* d_image3,
    const T* d_mask,
    T* d_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int batchSize,
    cudaStream_t stream) {
  if (!d_image1 || !d_image2 || !d_image3 || !d_mask || !d_output)
    return cudaErrorInvalidValue;
  if (imageWidth <= 0 || imageHeight <= 0 || batchSize <= 0 || channels < 1 || channels > 4)
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
#define LAUNCH_ALPHA_BLEND3(C)   \
  BatchedBlendKernel3<T, F_T, C> \
      <<<grid, block, 0, stream>>>(d_image1, d_image2, d_image3, d_mask, d_output, imageWidth, imageHeight, batchSize)
  DISPATCH_CHANNELS_1_4(channels, LAUNCH_ALPHA_BLEND3);
#undef LAUNCH_ALPHA_BLEND3
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND3(T)         \
  template cudaError_t cudaBatchedAlphaBlend3<T, float>( \
      const T* d_image1,                                 \
      const T* d_image2,                                 \
      const T* d_image3,                                 \
      const T* d_mask,                                   \
      T* d_output,                                       \
      int imageWidth,                                    \
      int imageHeight,                                   \
      int channels,                                      \
      int batchSize,                                     \
      cudaStream_t stream);

INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND3(float)
INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND3(__half)
INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND3(unsigned char)

#undef INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND3

template <typename T, typename T_out, typename F_T>
cudaError_t cudaBatchedAlphaBlendToCanvas3(
    const T* d_image1,
    const T* d_image2,
    const T* d_image3,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int channels,
    int batchSize,
    cudaStream_t stream) {
  if (!d_image1 || !d_image2 || !d_image3 || !d_mask)
    return cudaErrorInvalidValue;
  if (batchSize <= 0 || (channels != 3 && channels != 4))
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, imageWidth, imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
#define LAUNCH_ALPHA_BLEND3(C)                       \
  BatchedBlendKernel3<T, F_T, C, CudaSurface<T_out>> \
      <<<grid, block, 0, stream>>>(d_image1, d_image2, d_image3, d_mask, canvas, imageWidth, imageHeight, batchSize)
  DISPATCH_CHANNELS_3_4(channels, LAUNCH_ALPHA_BLEND3);
#undef LAUNCH_ALPHA_BLEND3
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS3(T, T_out)       \
  template cudaError_t cudaBatchedAlphaBlendToCanvas3<T, T_out, float>( \
      const T* d_image1,                                                \
      const T* d_image2,                                                \
      const T* d_image3,                                                \
      const T* d_mask,                                                  \
      const CudaSurface<T_out>& canvas,                                 \
      int imageWidth,                                                   \
      int imageHeight,                                                  \
      int channels,                                                     \
      int batchSize,                                                    \
      cudaStream_t stream);

INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS3(float, uchar4)
INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS3(__half, uchar4)

#undef INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS3

// -----------------------------------------------------------------------------
// The alpha composite over cameras that are remapped as they are read; see remapped_pixel().
// -----------------------------------------------------------------------------
template <typename T_in, typename T_compute, typename F_T>
cudaError_t cudaBatchedAlphaBlendRemapped3(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const RemapSource<T_in>& image3,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_output,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!remap_source_is_valid(image1) || !remap_source_is_valid(image2) || !remap_source_is_valid(image3))
    return cudaErrorInvalidValue;
  if (!d_mask || !d_loneTaps || !d_output || imageWidth <= 0 || imageHeight <= 0 || batchSize <= 0)
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernel3<T, F_T, kChannels, T*, RemapSource<T_in>><<<grid, block, 0, stream>>>(
      image1, image2, image3, d_mask, d_output, imageWidth, imageHeight, batchSize, d_loneTaps);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

template <typename T_in, typename T_compute, typename T_out, typename F_T>
cudaError_t cudaBatchedAlphaBlendRemappedToCanvas3(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const RemapSource<T_in>& image3,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!remap_source_is_valid(image1) || !remap_source_is_valid(image2) || !remap_source_is_valid(image3))
    return cudaErrorInvalidValue;
  if (!d_mask || !d_loneTaps || batchSize <= 0)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, imageWidth, imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernel3<T, F_T, kChannels, CudaSurface<T_out>, RemapSource<T_in>><<<grid, block, 0, stream>>>(
      image1, image2, image3, d_mask, canvas, imageWidth, imageHeight, batchSize, d_loneTaps);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_ALPHA_BLEND_REMAPPED3(T_in, T_compute)                     \
  template cudaError_t cudaBatchedAlphaBlendRemapped3<T_in, T_compute, float>( \
      const RemapSource<T_in>&,                                                \
      const RemapSource<T_in>&,                                                \
      const RemapSource<T_in>&,                                                \
      const BaseScalar_t<T_compute>*,                                          \
      const int*,                                                              \
      BaseScalar_t<T_compute>*,                                                \
      int,                                                                     \
      int,                                                                     \
      int,                                                                     \
      cudaStream_t);
#define INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS3(T_in, T_compute)                           \
  template cudaError_t cudaBatchedAlphaBlendRemappedToCanvas3<T_in, T_compute, uchar4, float>( \
      const RemapSource<T_in>&,                                                                \
      const RemapSource<T_in>&,                                                                \
      const RemapSource<T_in>&,                                                                \
      const BaseScalar_t<T_compute>*,                                                          \
      const int*,                                                                              \
      const CudaSurface<uchar4>&,                                                              \
      int,                                                                                     \
      int,                                                                                     \
      int,                                                                                     \
      cudaStream_t);

CUPANO_REMAPPED_ALPHA_PAIRS(INSTANTIATE_ALPHA_BLEND_REMAPPED3)
CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS(INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS3)

#undef INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS3
#undef INSTANTIATE_ALPHA_BLEND_REMAPPED3
