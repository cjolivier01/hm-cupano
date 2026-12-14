// cudaBlendN.cu
#include <cupano/gpu/gpu_runtime.h>
#include <algorithm>
#include <iostream>
#include <vector>
#include "cudaBlendN.h"
#include "cudaUtils.cuh"

#define CUDA_CHECK(call)                                                                                    \
  do {                                                                                                      \
    cudaError_t e = (call);                                                                                 \
    if (e != cudaSuccess) {                                                                                 \
      std::cerr << "CUDA error " << cudaGetErrorString(e) << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
      return e;                                                                                             \
    }                                                                                                       \
  } while (0)
namespace {

using hm::cupano::cuda::canvas_fits;
using hm::cupano::cuda::IsFlatInput;
using hm::cupano::cuda::IsFlatOutput;
using hm::cupano::cuda::load_pixel;
using hm::cupano::cuda::lone_tap_pixel;
using hm::cupano::cuda::NotDeduced;
using hm::cupano::cuda::pick_surface;
using hm::cupano::cuda::Pixel;
using hm::cupano::cuda::remap_source_is_valid;
using hm::cupano::cuda::remapped_pixel;
using hm::cupano::cuda::RemapPixelOf;
using hm::cupano::cuda::same_bits;
using hm::cupano::cuda::sole_pixel;
using hm::cupano::cuda::sole_term;
using hm::cupano::cuda::store_pixel;
using hm::cupano::cuda::store_pixel_as;

// -----------------------------------------------------------------------------
// 1) Downsample ANY N_IMAGES-channel mask by simple averaging
// -----------------------------------------------------------------------------
template <typename T, int N_IMAGES>
__global__ void FusedBatchedDownsampleMaskN(
    const T* __restrict__ input, // [inH × inW × N_IMAGES]
    int inW,
    int inH,
    T* __restrict__ output, // [outH × outW × N_IMAGES]
    int outW,
    int outH) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outW || y >= outH)
    return;

  int inX = x * 2, inY = y * 2;
  float sums[N_IMAGES] = {0.0f};
  int count = 0;
  for (int dy = 0; dy < 2; ++dy)
    for (int dx = 0; dx < 2; ++dx) {
      int ix = inX + dx, iy = inY + dy;
      if (ix < inW && iy < inH) {
        const Pixel<T, N_IMAGES> tap = load_pixel<T, N_IMAGES>(input + (iy * inW + ix) * N_IMAGES);
#pragma unroll
        for (int c = 0; c < N_IMAGES; ++c)
          sums[c] += static_cast<float>(tap[c]);
        ++count;
      }
    }
  Pixel<T, N_IMAGES> outPix;
#pragma unroll
  for (int c = 0; c < N_IMAGES; ++c)
    outPix[c] = static_cast<T>(sums[c] / count);
  store_pixel<T, N_IMAGES>(output + (y * outW + x) * N_IMAGES, outPix);
}

// -----------------------------------------------------------------------------
// 2) Fused downsample kernel for N_IMAGES inputs (RGB or RGBA-like channels)
// -----------------------------------------------------------------------------
// Where each of the N_IMAGES outputs of one downsample can be non-zero. Passed by value: a table
// in device memory would cost every thread a load per image to find out it has nothing to do.
template <int N_IMAGES>
struct LevelExtents {
  ImageExtent of[N_IMAGES];
};

// Each output pixel is the average of a 2x2 block of its input. A pixel whose alpha is zero is
// left out of the average, and the alpha channel is max-pooled.
//
// A pixel outside `extents.of[i]` is neither computed nor stored for image i: its block is all
// zeros, which average to the zero the level buffer already holds there. See
// CudaBatchLaplacianBlendContextN::imageExtents.
//
// The images are done one after the other rather than tap by tap. That is the same arithmetic in
// the same order for each of them, and it keeps one image's accumulators live at a time instead
// of all N_IMAGES sets: tap by tap this kernel took 64 registers at eight four-channel images.
//
// FusedBatchedDownsampleRemappedKernelN below is this body again with another load. The two have
// to change together; cudaBlend_test.cpp holds them to the same bytes.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
__global__ void FusedBatchedDownsampleKernelN(
    const T* const* inputs,
    int inW,
    int inH,
    T* const* outputs,
    int outW,
    int outH,
    int batchSize,
    LevelExtents<N_IMAGES> extents) {
  constexpr int sumCh = (CHANNELS > 3 ? 3 : CHANNELS);
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outW || y >= outH)
    return;

  int inX = x * 2, inY = y * 2;
  int outBase = b * (outW * outH * CHANNELS) + (y * outW + x) * CHANNELS;
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (!extent_contains(extents.of[i], x, y))
      continue;
    const T* in = inputs[i] + b * (inW * inH * CHANNELS);

    // accumulators
    F_T sums[3] = {};
    int count = 0;
    T alpha = {};

#pragma unroll
    for (int dy = 0; dy < 2; ++dy)
#pragma unroll
      for (int dx = 0; dx < 2; ++dx) {
        int ix = inX + dx, iy = inY + dy;
        if (ix >= inW || iy >= inH)
          continue;
        const Pixel<T, CHANNELS> p = load_pixel<T, CHANNELS>(in + (iy * inW + ix) * CHANNELS);
        bool keep = true;
        if constexpr (CHANNELS == 4) {
          T a = p[3];
          if (static_cast<F_T>(a) > static_cast<F_T>(alpha)) {
            alpha = a;
          }
          keep = (static_cast<F_T>(a) != F_T(0));
        }
        if (!keep)
          continue;
#pragma unroll
        for (int c = 0; c < sumCh; ++c)
          sums[c] += static_cast<F_T>(p[c]);
        ++count;
      }

    Pixel<T, CHANNELS> o;
    if (count > 0) {
#pragma unroll
      for (int c = 0; c < sumCh; ++c)
        o[c] = static_cast<T>(sums[c] / count);
    } else {
#pragma unroll
      for (int c = 0; c < sumCh; ++c)
        o[c] = T(0);
    }
    if constexpr (CHANNELS == 4) {
      o[3] = alpha;
    }
    store_pixel<T, CHANNELS>(outputs[i] + outBase, o);
  }
}

// FusedBatchedDownsampleKernelN for the first level of cameras that are remapped as they are read
// (RemapSources): each 2x2 block is gathered through its camera's maps, so level 1 is built from
// the frames and the full-resolution remapped images are never stored. remapped_pixel() returns
// what the remap would have left in the buffer the other kernel reads, so the averages are the
// same bits. The cameras arrive by value and are indexed by the counter of the unrolled loop only;
// see BatchedBlendKernelN. Apart from the load the body is a copy of
// FusedBatchedDownsampleKernelN's, line for line, and has to change with it.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS, typename T_in>
__global__ void FusedBatchedDownsampleRemappedKernelN(
    const RemapSources<T_in, N_IMAGES> images,
    int inW,
    int inH,
    T* const* outputs,
    int outW,
    int outH,
    int batchSize,
    LevelExtents<N_IMAGES> extents) {
  constexpr int sumCh = (CHANNELS > 3 ? 3 : CHANNELS);
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outW || y >= outH)
    return;

  int inX = x * 2, inY = y * 2;
  int outBase = b * (outW * outH * CHANNELS) + (y * outW + x) * CHANNELS;
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (!extent_contains(extents.of[i], x, y))
      continue;

    // accumulators
    F_T sums[3] = {};
    int count = 0;
    T alpha = {};

#pragma unroll
    for (int dy = 0; dy < 2; ++dy)
#pragma unroll
      for (int dx = 0; dx < 2; ++dx) {
        int ix = inX + dx, iy = inY + dy;
        if (ix >= inW || iy >= inH)
          continue;
        const Pixel<T, CHANNELS> p = remapped_pixel<T, CHANNELS>(images.image[i], b, ix, iy);
        bool keep = true;
        if constexpr (CHANNELS == 4) {
          T a = p[3];
          if (static_cast<F_T>(a) > static_cast<F_T>(alpha)) {
            alpha = a;
          }
          keep = (static_cast<F_T>(a) != F_T(0));
        }
        if (!keep)
          continue;
#pragma unroll
        for (int c = 0; c < sumCh; ++c)
          sums[c] += static_cast<F_T>(p[c]);
        ++count;
      }

    Pixel<T, CHANNELS> o;
    if (count > 0) {
#pragma unroll
      for (int c = 0; c < sumCh; ++c)
        o[c] = static_cast<T>(sums[c] / count);
    } else {
#pragma unroll
      for (int c = 0; c < sumCh; ++c)
        o[c] = T(0);
    }
    if constexpr (CHANNELS == 4) {
      o[3] = alpha;
    }
    store_pixel<T, CHANNELS>(outputs[i] + outBase, o);
  }
}

// -----------------------------------------------------------------------------
// 3) Compute Laplacian for N_IMAGES inputs
// -----------------------------------------------------------------------------
// Standalone Laplacian pyramid level. The per-frame path fuses this into the blend; only
// cudaBatchedLaplacianBlendN(), the non-context API that materializes every pyramid, still
// launches it. There is no N-image counterpart to cudaMaterializeLaplacianPyramids().
template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
__global__ void BatchedComputeLaplacianKernelN(
    const T* const* gaussHigh,
    int highW,
    int highH,
    const T* const* gaussLow,
    int lowW,
    int lowH,
    T* const* laplacian,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highW || y >= highH)
    return;

  const int gxi = x >> 1;
  const int gyi = y >> 1;
  const int gxi1 = min(gxi + 1, lowW - 1);
  const int gyi1 = min(gyi + 1, lowH - 1);
  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);

  const F_T w00 = (1 - dx) * (1 - dy);
  const F_T w10 = dx * (1 - dy);
  const F_T w01 = (1 - dx) * dy;
  const F_T w11 = dx * dy;

  int baseH = b * (highW * highH * CHANNELS) + (y * highW + x) * CHANNELS;
  int base00 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi) * CHANNELS;
  int base10 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi1) * CHANNELS;
  int base01 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi) * CHANNELS;
  int base11 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi1) * CHANNELS;

#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    const Pixel<T, CHANNELS> H = load_pixel<T, CHANNELS>(gaussHigh[i] + baseH);
    const Pixel<T, CHANNELS> L00 = load_pixel<T, CHANNELS>(gaussLow[i] + base00);
    const Pixel<T, CHANNELS> L10 = load_pixel<T, CHANNELS>(gaussLow[i] + base10);
    const Pixel<T, CHANNELS> L01 = load_pixel<T, CHANNELS>(gaussLow[i] + base01);
    const Pixel<T, CHANNELS> L11 = load_pixel<T, CHANNELS>(gaussLow[i] + base11);
    Pixel<T, CHANNELS> out;

    bool keep00 = true;
    bool keep10 = true;
    bool keep01 = true;
    bool keep11 = true;
    if constexpr (CHANNELS == 4) {
      keep00 = L00[3] != T(0);
      keep10 = L10[3] != T(0);
      keep01 = L01[3] != T(0);
      keep11 = L11[3] != T(0);
    }
    // dx and dy are each 0 or 0.5, so the four weights are exact and, with every neighbour kept,
    // sum to exactly 1. Dividing by that returns the numerator unchanged, so the division is
    // skipped rather than approximated.
    const bool all_kept = keep00 && keep10 && keep01 && keep11;

#pragma unroll
    for (int c = 0; c < CHANNELS; ++c) {
      if (CHANNELS == 4 && c == 3) {
        out[3] = H[3];
      } else {
        F_T v00 = static_cast<F_T>(L00[c]);
        F_T v10 = static_cast<F_T>(L10[c]);
        F_T v01 = static_cast<F_T>(L01[c]);
        F_T v11 = static_cast<F_T>(L11[c]);
        F_T up;
        if constexpr (CHANNELS == 4) {
          F_T sW = 0, sV = 0;
          if (keep00) {
            sW += w00;
            sV += v00 * w00;
          }
          if (keep10) {
            sW += w10;
            sV += v10 * w10;
          }
          if (keep01) {
            sW += w01;
            sV += v01 * w01;
          }
          if (keep11) {
            sW += w11;
            sV += v11 * w11;
          }
          if (all_kept) {
            up = sV;
          } else {
            up = (sW > 0 ? sV / sW : F_T(0));
          }
        } else {
          F_T v0 = v00 * (1 - dx) + v10 * dx;
          F_T v1 = v01 * (1 - dx) + v11 * dx;
          up = v0 * (1 - dy) + v1 * dy;
        }
        out[c] = static_cast<T>(static_cast<F_T>(H[c]) - up);
      }
    }
    store_pixel<T, CHANNELS>(laplacian[i] + baseH, out);
  }
}

// -----------------------------------------------------------------------------
// 4) Blend N_IMAGES Laplacians with N_IMAGES-channel mask
//
// OUT is where the result goes: `T*` for a flat buffer like the inputs, which may be one of them,
// or a CudaSurface for the caller's canvas; see store_pixel_as().
//
// IN is what the images are: `const T* const*` for a table of flat buffers, or RemapSources for
// cameras that are remapped as they are read; see remapped_pixel(). Each load below then has two
// forms that produce the same pixel, and everything computed from the pixels is shared. The
// cameras arrive by value, so they are only ever indexed by the counter of a loop the compiler
// unrolls: an index known only at run time would move the whole table out of parameter space
// into the thread's stack frame.
// -----------------------------------------------------------------------------
template <typename T, typename F_T, int N_IMAGES, int CHANNELS, typename OUT = T*, typename IN = const T* const*>
__global__ void BatchedBlendKernelN(
    const typename NotDeduced<IN>::type laplacians,
    const T* mask, // [H×W×N_IMAGES]
    OUT out, // [batch×H×W×CHANNELS], or a canvas
    int width,
    int height,
    int batchSize,
    const int* __restrict__ loneTaps = nullptr) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  int pix = y * width + x;

  // Cameras that are gathered come with a lone-tap table (kNoLoneTap, cudaTypes.h). A tap says
  // the mask gives one camera all the weight here, which is the case the shortcut below answers
  // with that camera's pixel, and where in the camera's frame the maps put the pixel: this reads
  // the tap and that pixel, and neither the N_IMAGES weights nor the maps. Anything else is left
  // to the code below, which goes by the mask and the maps as it always has - no tap, a tap that
  // points outside the frame, and a transparent pixel, which has to pick another camera.
  if constexpr (!IsFlatInput<IN>::value) {
    const int tap = loneTaps[pix];
    if (tap >= 0) {
      // No frames unless the tap names one of these cameras, and then lone_tap_pixel() reads
      // nothing.
      const int camera = lone_tap_camera(tap);
      CudaSurface<typename RemapPixelOf<IN>::type> frames{};
#pragma unroll
      for (int i = 0; i < N_IMAGES; ++i) {
        frames = pick_surface(i == camera, laplacians.image[i].src, frames);
      }
      Pixel<T, CHANNELS> L;
      if (lone_tap_pixel<T, CHANNELS>(frames, tap, b, L)) {
        bool whole = true;
        if constexpr (CHANNELS == 4)
          whole = static_cast<F_T>(L[3]) > F_T(0);
        if (whole) {
          const Pixel<T, CHANNELS> sole = sole_pixel<T, F_T, CHANNELS>(L);
          if constexpr (IsFlatOutput<OUT>::value) {
            store_pixel<T, CHANNELS>(out + b * (width * height * CHANNELS) + pix * CHANNELS, sole);
          } else {
            store_pixel_as(out, b, x, y, sole);
          }
          return;
        }
      }
    }
  }

  const Pixel<T, N_IMAGES> maskPix = load_pixel<T, N_IMAGES>(mask + pix * N_IMAGES);
  F_T w[N_IMAGES], sumW = 0;
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    w[i] = static_cast<F_T>(maskPix[i]);
    sumW += w[i];
  }

  int base = b * (width * height * CHANNELS) + pix * CHANNELS;

  // One contributor with all the weight - most of a canvas, and all of it outside the seam bands.
  // Everything below would divide that weight by itself, and at four channels the 1 that leaves
  // by itself again, the other N_IMAGES - 1 zeros along with it each time, and then accumulate
  // `1 * value` into +0.0, carrying that contributor's alpha: up to 2 * N_IMAGES divides to hand
  // back the pixel it loaded. sole_term() is that sum, so this returns the same bits without
  // doing the work.
  //
  // The weight does not have to be 1. Any finite positive weight divided by itself is exactly 1,
  // so this is the general path's answer for all of them. An infinite one divides to NaN there
  // instead; a mask is a set of finite weights and never holds one.
  //
  // Only for an alpha above zero. Zero means the contributor is invalid here and the fallback
  // below has to pick another; a negative one never beats the zero the alpha scan starts from.
  //
  // Blending in place over that contributor - a compact workspace does, over contributor 0 - the
  // result is almost always the pixel already there, and storing the same bits again would only
  // cost the write.
  //
  // The weight is carried in a scalar of its own: w[only] would index the array by a value known
  // only at run time, and that takes it out of registers and into the thread's stack frame.
  int only = -1;
  int contributors = 0;
  F_T only_weight = F_T(0);
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (w[i] != F_T(0)) {
      only = i;
      only_weight = w[i];
      ++contributors;
    }
  }
  if (contributors == 1 && only_weight > F_T(0)) {
    const T* image = nullptr;
    Pixel<T, CHANNELS> L{};
    if constexpr (IsFlatInput<IN>::value) {
      image = laplacians[only];
      L = load_pixel<T, CHANNELS>(image + base);
    } else {
#pragma unroll
      for (int i = 0; i < N_IMAGES; ++i) {
        if (i == only)
          L = remapped_pixel<T, CHANNELS>(laplacians.image[i], b, x, y);
      }
    }
    bool whole = true;
    if constexpr (CHANNELS == 4)
      whole = static_cast<F_T>(L[3]) > F_T(0);
    if (whole) {
      Pixel<T, CHANNELS> outPix = L;
#pragma unroll
      for (int c = 0; c < ((CHANNELS == 4) ? 3 : CHANNELS); ++c)
        outPix[c] = sole_term<T, F_T>(L[c]);
      if constexpr (IsFlatOutput<OUT>::value) {
        if (image != out || !same_bits(outPix, L))
          store_pixel<T, CHANNELS>(out + base, outPix);
      } else {
        store_pixel_as(out, b, x, y, outPix);
      }
      return;
    }
  }

  if (sumW > 0)
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i)
      w[i] /= sumW;

  // Alpha-aware weight renormalization: if an input pixel has alpha==0, ignore it.
  // This prevents darkening from blending in zero-valued pixels outside a remapped region.
  //
  // Only contributors the mask already gave a non-zero weight are read here. A contributor the
  // mask zeroed adds nothing to sumW2 whatever its alpha is, and reading its alpha would touch
  // its cache line - the whole point of skipping it below. The max-alpha scan over *every*
  // contributor, which the fallback needs and which the mask weight does not gate, moves into
  // the fallback branch where it is the only thing that runs.
  if constexpr (CHANNELS == 4) {
    F_T sumW2 = 0;
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i) {
      if (w[i] == F_T(0))
        continue;
      // A camera that is gathered has no alpha to read on its own; the sum below gathers the
      // pixel again, from lines this thread has just read.
      T alpha;
      if constexpr (IsFlatInput<IN>::value) {
        alpha = laplacians[i][base + 3];
      } else {
        alpha = remapped_pixel<T, CHANNELS>(laplacians.image[i], b, x, y)[3];
      }
      if (static_cast<F_T>(alpha) == F_T(0)) {
        w[i] = F_T(0);
      } else {
        sumW2 += w[i];
      }
    }
    if (sumW2 > F_T(0)) {
#pragma unroll
      for (int i = 0; i < N_IMAGES; ++i) {
        w[i] /= sumW2;
      }
    } else {
      // Mask selected only transparent pixels; fall back to the valid contributor with the highest alpha.
      // This matches the alpha validity semantics used by the 2- and 3-image blend paths.
      T max_alpha = T(0);
      Pixel<T, CHANNELS> fallback;
      if constexpr (IsFlatInput<IN>::value) {
        int max_alpha_index = -1;
#pragma unroll
        for (int i = 0; i < N_IMAGES; ++i) {
          const T a = laplacians[i][base + 3];
          if (a > max_alpha) {
            max_alpha = a;
            max_alpha_index = i;
          }
        }
        if (max_alpha_index >= 0 && max_alpha != T(0)) {
          fallback = load_pixel<T, CHANNELS>(laplacians[max_alpha_index] + base);
        } else {
#pragma unroll
          for (int c = 0; c < CHANNELS; ++c)
            fallback[c] = T(0);
        }
      } else {
        // The same choice over gathered pixels: the first of the highest alpha above zero.
#pragma unroll
        for (int c = 0; c < CHANNELS; ++c)
          fallback[c] = T(0);
#pragma unroll
        for (int i = 0; i < N_IMAGES; ++i) {
          const Pixel<T, CHANNELS> candidate = remapped_pixel<T, CHANNELS>(laplacians.image[i], b, x, y);
          if (candidate[3] > max_alpha) {
            max_alpha = candidate[3];
            fallback = candidate;
          }
        }
      }
      if constexpr (IsFlatOutput<OUT>::value) {
        store_pixel<T, CHANNELS>(out + base, fallback);
      } else {
        store_pixel_as(out, b, x, y, fallback);
      }
      return;
    }
  }

  // One whole-pixel load per contributor instead of CHANNELS scalar loads, and no load at all for
  // a contributor whose weight is zero - its term was `0 * value`, and `acc` starts at +0.0, so
  // for a finite value it contributed nothing, not even a sign of zero. (`0 * inf` is NaN, so a
  // non-finite contributor the mask zeroed no longer poisons the sum. Nothing upstream produces
  // one.) Over most of a panorama the seam mask is one-hot, so this is where most of the loads
  // go. The per-channel accumulation order over the surviving contributors is unchanged.
  constexpr int color_channels = (CHANNELS == 4) ? 3 : CHANNELS;
  F_T acc[color_channels] = {};
  T alpha_out = T(0);
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (w[i] == F_T(0))
      continue;
    Pixel<T, CHANNELS> L;
    if constexpr (IsFlatInput<IN>::value) {
      L = load_pixel<T, CHANNELS>(laplacians[i] + base);
    } else {
      L = remapped_pixel<T, CHANNELS>(laplacians.image[i], b, x, y);
    }
#pragma unroll
    for (int c = 0; c < color_channels; ++c)
      acc[c] += w[i] * static_cast<F_T>(L[c]);
    if constexpr (CHANNELS == 4) {
      // Alpha: max of contributing alphas (typically 255 if any input is valid).
      if (static_cast<F_T>(L[3]) > static_cast<F_T>(alpha_out)) {
        alpha_out = L[3];
      }
    }
  }

  Pixel<T, CHANNELS> outPix;
#pragma unroll
  for (int c = 0; c < color_channels; ++c)
    outPix[c] = static_cast<T>(acc[c]);
  if constexpr (CHANNELS == 4)
    outPix[3] = alpha_out;
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(out + base, outPix);
  } else {
    store_pixel_as(out, b, x, y, outPix);
  }
}

// -----------------------------------------------------------------------------
// 4b) Fused Laplacian + blend for N_IMAGES inputs
//
// Identical result to running BatchedComputeLaplacianKernelN followed by
// BatchedBlendKernelN, without ever materializing the N Laplacian pyramids. Each contributor's
// Laplacian pixel is produced in registers and consumed immediately, which removes one full-size
// write and one full-size read per contributor per level. The per-channel accumulation order over
// the contributors, the sumW/sumW2 normalizations, the alpha-keep logic and the max-alpha fallback
// are copied verbatim from the split kernels, and the Laplacian is rounded back to T before it is
// weighted, so the output is bit-identical - apart from the sign of a zero where one contributor
// has all the weight, which the lone-contributor shortcut below leaves as it comes and explains.
//
// Neither `gaussHigh` nor `out` is __restrict__: in compact mode `out` aliases `gaussHigh[0]`.
// Every load of a given pixel precedes the single store to it, which is what makes the aliasing
// safe; a false __restrict__ would let ptxas reorder them.
// -----------------------------------------------------------------------------
template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> blend_laplacian_pixel_n(
    const T* const* gaussHigh,
    int highW,
    int highH,
    const T* const* gaussLow,
    int lowW,
    int lowH,
    const T* mask, // [highH × highW × N_IMAGES]
    int b,
    int x,
    int y) {
  const int pix = y * highW + x;
  const Pixel<T, N_IMAGES> maskPix = load_pixel<T, N_IMAGES>(mask + pix * N_IMAGES);
  F_T w[N_IMAGES], sumW = 0;
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    w[i] = static_cast<F_T>(maskPix[i]);
    sumW += w[i];
  }

  // Upsample geometry, shared by every contributor (from BatchedComputeLaplacianKernelN).
  const int gxi = x >> 1;
  const int gyi = y >> 1;
  const int gxi1 = min(gxi + 1, lowW - 1);
  const int gyi1 = min(gyi + 1, lowH - 1);
  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);

  const F_T w00 = (1 - dx) * (1 - dy);
  const F_T w10 = dx * (1 - dy);
  const F_T w01 = (1 - dx) * dy;
  const F_T w11 = dx * dy;

  const int baseH = b * (highW * highH * CHANNELS) + pix * CHANNELS;
  const int base00 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi) * CHANNELS;
  const int base10 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi1) * CHANNELS;
  const int base01 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi) * CHANNELS;
  const int base11 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi1) * CHANNELS;

  // One contributor's Laplacian pixel, in registers. Only one is live at a time.
  auto laplacian_of = [&](int i) -> Pixel<T, CHANNELS> {
    const Pixel<T, CHANNELS> H = load_pixel<T, CHANNELS>(gaussHigh[i] + baseH);
    const Pixel<T, CHANNELS> L00 = load_pixel<T, CHANNELS>(gaussLow[i] + base00);
    const Pixel<T, CHANNELS> L10 = load_pixel<T, CHANNELS>(gaussLow[i] + base10);
    const Pixel<T, CHANNELS> L01 = load_pixel<T, CHANNELS>(gaussLow[i] + base01);
    const Pixel<T, CHANNELS> L11 = load_pixel<T, CHANNELS>(gaussLow[i] + base11);

    bool keep00 = true;
    bool keep10 = true;
    bool keep01 = true;
    bool keep11 = true;
    if constexpr (CHANNELS == 4) {
      keep00 = L00[3] != T(0);
      keep10 = L10[3] != T(0);
      keep01 = L01[3] != T(0);
      keep11 = L11[3] != T(0);
    }
    // dx and dy are each 0 or 0.5, so the four weights are exact and, with every neighbour kept,
    // sum to exactly 1. Dividing by that returns the numerator unchanged, so the division is
    // skipped rather than approximated.
    const bool all_kept = keep00 && keep10 && keep01 && keep11;

    Pixel<T, CHANNELS> lap;
#pragma unroll
    for (int c = 0; c < CHANNELS; ++c) {
      if (CHANNELS == 4 && c == 3) {
        lap[3] = H[3];
      } else {
        F_T v00 = static_cast<F_T>(L00[c]);
        F_T v10 = static_cast<F_T>(L10[c]);
        F_T v01 = static_cast<F_T>(L01[c]);
        F_T v11 = static_cast<F_T>(L11[c]);
        F_T up;
        if constexpr (CHANNELS == 4) {
          F_T sW = 0, sV = 0;
          if (keep00) {
            sW += w00;
            sV += v00 * w00;
          }
          if (keep10) {
            sW += w10;
            sV += v10 * w10;
          }
          if (keep01) {
            sW += w01;
            sV += v01 * w01;
          }
          if (keep11) {
            sW += w11;
            sV += v11 * w11;
          }
          if (all_kept) {
            up = sV;
          } else {
            up = (sW > 0 ? sV / sW : F_T(0));
          }
        } else {
          F_T v0 = v00 * (1 - dx) + v10 * dx;
          F_T v1 = v01 * (1 - dx) + v11 * dx;
          up = v0 * (1 - dy) + v1 * dy;
        }
        // Round through T exactly as the split kernel's store did, so half-precision pipelines
        // see the same value the blend used to read back.
        lap[c] = static_cast<T>(static_cast<F_T>(H[c]) - up);
      }
    }
    return lap;
  };

  // One contributor with all the weight: the same shortcut as BatchedBlendKernelN, for the same
  // reason and under the same conditions. Everything below would divide that weight down to 1
  // and accumulate `1 * laplacian` into +0.0, carrying that contributor's alpha, and up to 2 *
  // N_IMAGES divides are not spent on most of a canvas. Alpha at or below zero takes the general
  // path, as there.
  //
  // That sum is the Laplacian itself for every value but -0.0, which it returns as +0.0.
  // BatchedBlendKernelN spends a sole_term() to match it; this does not, because nothing
  // downstream can see the difference. A half Laplacian can round to -0.0, so the case is real,
  // but the pixel goes into the reconstruction, which adds it to an upsample that is never -0.0
  // and so returns the same bits for either zero, and no other reader of a blended Laplacian
  // exists. Normalizing the zero would cost three conversions each way per pixel in the widest
  // kernel of the blend for nothing, so the Laplacian is returned as it comes.
  //
  // The weight is carried in a scalar of its own: w[only] would index the array by a value known
  // only at run time, and that takes it out of registers and into the thread's stack frame.
  int only = -1;
  int contributors = 0;
  F_T only_weight = F_T(0);
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (w[i] != F_T(0)) {
      only = i;
      only_weight = w[i];
      ++contributors;
    }
  }
  if (contributors == 1 && only_weight > F_T(0)) {
    bool whole = true;
    if constexpr (CHANNELS == 4)
      whole = static_cast<F_T>(gaussHigh[only][baseH + 3]) > F_T(0);
    if (whole)
      return laplacian_of(only);
  }

  if (sumW > 0)
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i)
      w[i] /= sumW;

  // Alpha-aware weight renormalization. The Laplacian copies alpha straight through
  // (lap[3] == H[3]), so this needs only the high-level alpha, not a full Laplacian - and only
  // for contributors the mask gave a non-zero weight, since a zeroed one adds nothing to sumW2
  // whatever its alpha is. The max-alpha scan over every contributor, which only the fallback
  // needs, lives in the fallback branch.
  if constexpr (CHANNELS == 4) {
    F_T sumW2 = 0;
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i) {
      if (w[i] == F_T(0))
        continue;
      if (static_cast<F_T>(gaussHigh[i][baseH + 3]) == F_T(0)) {
        w[i] = F_T(0);
      } else {
        sumW2 += w[i];
      }
    }
    if (sumW2 > F_T(0)) {
#pragma unroll
      for (int i = 0; i < N_IMAGES; ++i) {
        w[i] /= sumW2;
      }
    } else {
      T max_alpha = T(0);
      int max_alpha_index = -1;
#pragma unroll
      for (int i = 0; i < N_IMAGES; ++i) {
        const T a = gaussHigh[i][baseH + 3];
        if (a > max_alpha) {
          max_alpha = a;
          max_alpha_index = i;
        }
      }
      // Cold path: the mask selected only transparent pixels. Recompute just the winning
      // contributor's Laplacian rather than keeping all N live for a branch almost never taken.
      Pixel<T, CHANNELS> fallback;
      if (max_alpha_index >= 0 && max_alpha != T(0)) {
        fallback = laplacian_of(max_alpha_index);
      } else {
#pragma unroll
        for (int c = 0; c < CHANNELS; ++c)
          fallback[c] = T(0);
      }
      return fallback;
    }
  }

  // A contributor with zero weight added `0 * value` to every channel, and `acc` starts at +0.0,
  // so for a finite value its Laplacian - five pixel loads and a bilinear upsample - is never
  // worth computing. (`0 * inf` is NaN, so a non-finite contributor the mask zeroed no longer
  // poisons the sum. Nothing upstream produces one.) Over most of a panorama the seam mask is
  // one-hot and only one of the N contributors survives.
  constexpr int color_channels = (CHANNELS == 4) ? 3 : CHANNELS;
  F_T acc[color_channels] = {};
  T alpha_out = T(0);
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (w[i] == F_T(0))
      continue;
    const Pixel<T, CHANNELS> lap = laplacian_of(i);
#pragma unroll
    for (int c = 0; c < color_channels; ++c)
      acc[c] += w[i] * static_cast<F_T>(lap[c]);
    if constexpr (CHANNELS == 4) {
      if (static_cast<F_T>(lap[3]) > static_cast<F_T>(alpha_out)) {
        alpha_out = lap[3];
      }
    }
  }

  Pixel<T, CHANNELS> outPix;
#pragma unroll
  for (int c = 0; c < color_channels; ++c)
    outPix[c] = static_cast<T>(acc[c]);
  if constexpr (CHANNELS == 4)
    outPix[3] = alpha_out;
  return outPix;
}

// The compact workspaces' Laplacian + blend; a standard workspace folds it into the
// reconstruction instead, in FusedBatchedLaplacianBlendReconstructKernelN below.
//
// CUPANO_ORIN_LAUNCH_BOUNDS: left alone this kernel takes 46 to 56 registers at four channels,
// which gives an Orin SM ten or nine resident blocks of the twelve it has room for. Held to 40,
// the full-resolution launch goes from 1005 to 842 us at <__half, float, 4> and from 1615 to
// 1505 us at <float, float, 4>, on an Orin with four cameras at 5120x1024. The three-channel
// instantiations fit already and do not change. The two- and three-camera kernels of this name
// were timed with the bound too and did not move, so they do not carry it.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendKernelN(
    const T* const* gaussHigh,
    int highW,
    int highH,
    const T* const* gaussLow,
    int lowW,
    int lowH,
    const T* mask, // [highH × highW × N_IMAGES]
    T* out, // [batch × highH × highW × CHANNELS]
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highW || y >= highH)
    return;

  const Pixel<T, CHANNELS> outPix =
      blend_laplacian_pixel_n<T, F_T, N_IMAGES, CHANNELS>(gaussHigh, highW, highH, gaussLow, lowW, lowH, mask, b, x, y);
  store_pixel<T, CHANNELS>(out + b * (highW * highH * CHANNELS) + (y * highW + x) * CHANNELS, outPix);
}

// -----------------------------------------------------------------------------
// 5) Reconstruction: upsample low + add Laplacian for N_IMAGES inputs
// -----------------------------------------------------------------------------
//
// Nothing in this tree launches this - a stronger statement than the "a standard workspace never
// launches this" note the other reconstruct kernels carry, not a weaker one. Wherever a
// standalone N-camera reconstruction level does run it uses BatchedReconstructKernel1 over the
// single blended pyramid, because the blend has already collapsed the N Laplacians into one:
// that is the compact workspace, and the contextless cudaBatchedLaplacianBlendN(). A standard
// workspace reconstructs inside FusedBatchedLaplacianBlendReconstructKernelN and launches
// neither. This stays because cudaBlendN.h declares it.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
// SM 12.0 has 1536 resident threads per SM. Keep the 128-thread
// reconstruction blocks within the register budget for all 12 blocks.
__launch_bounds__(128, 12)
#endif
void BatchedReconstructKernelN(
    const T* const* lowerRes,
    int lowW,
    int lowH,
    T* const* laplacians,
    int highW,
    int highH,
    T* out,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highW || y >= highH)
    return;

  // Map to lower-res coordinates (no center alignment).
  const int gxi = max(0, min(x >> 1, lowW - 1));
  const int gyi = max(0, min(y >> 1, lowH - 1));
  const int gxi1 = min(gxi + 1, lowW - 1);
  const int gyi1 = min(gyi + 1, lowH - 1);
  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);

  // Output pixel location
  int baseH = b * (highW * highH * CHANNELS) + (y * highW + x) * CHANNELS;

  // Lower-res 2x2 base offsets
  int base00 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi) * CHANNELS;
  int base10 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi1) * CHANNELS;
  int base01 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi) * CHANNELS;
  int base11 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi1) * CHANNELS;

  // Loop over N_IMAGES
  for (int i = 0; i < N_IMAGES; ++i) {
    const T* L00 = lowerRes[i] + base00;
    const T* L10 = lowerRes[i] + base10;
    const T* L01 = lowerRes[i] + base01;
    const T* L11 = lowerRes[i] + base11;
    const T* lap = laplacians[i] + baseH;
    T* outPtr = out + baseH;

    const F_T w00 = (F_T(1) - dx) * (F_T(1) - dy);
    const F_T w10 = dx * (F_T(1) - dy);
    const F_T w01 = (F_T(1) - dx) * dy;
    const F_T w11 = dx * dy;

    bool keep00 = true;
    bool keep10 = true;
    bool keep01 = true;
    bool keep11 = true;
    if constexpr (CHANNELS == 4) {
      keep00 = !(static_cast<F_T>(L00[3]) == F_T(0));
      keep10 = !(static_cast<F_T>(L10[3]) == F_T(0));
      keep01 = !(static_cast<F_T>(L01[3]) == F_T(0));
      keep11 = !(static_cast<F_T>(L11[3]) == F_T(0));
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
    // With every neighbour kept the weights sum to exactly 1, and a division by 1 changes
    // nothing. That takes the clamp on gxi/gyi not firing, which is what keeps dx and dy at 0 or
    // 0.5; on a pyramid level, where the low level is half the high one rounded up, it cannot.
    const bool all_kept = keep00 && keep10 && keep01 && keep11;

    constexpr int color_channels = CHANNELS == 4 ? 3 : CHANNELS;
    for (int c = 0; c < color_channels; ++c) {

      F_T sum = 0;

      auto try_add = [&](const T* px, bool keep, F_T w) {
        if (!keep)
          return;
        sum += static_cast<F_T>(px[c]) * w;
      };

      try_add(L00, keep00, w00);
      try_add(L10, keep10, w10);
      try_add(L01, keep01, w01);
      try_add(L11, keep11, w11);

      F_T interp;
      if (all_kept) {
        interp = sum;
      } else {
        interp = (weightSum > F_T(0)) ? (sum / weightSum) : F_T(0);
      }
      outPtr[c] = static_cast<T>(interp + static_cast<F_T>(lap[c]));
    }
    if constexpr (CHANNELS == 4)
      outPtr[3] = lap[3];
  }
}

// -------------------------------------------------------------------------
// 5b) Reconstruction for a *single* blended pyramid (no N_IMAGES loop)
// -------------------------------------------------------------------------
//
// One reconstructed pixel: bilinear upsample of `lowerRes` at (x,y) plus the already-blended
// Laplacian pixel `lap`. Factored out of BatchedReconstructKernel1 so the fused
// Laplacian+blend+reconstruct kernel adds the detail from the identical expression rather than
// from a second copy that could drift.
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> reconstruct_pixel_1(
    const T* lowerRes,
    int lowW,
    int lowH,
    int b,
    int x,
    int y,
    const Pixel<T, CHANNELS>& lap) {
  // Map to lower-res coordinates (no center alignment).
  const int gxi = max(0, min(x >> 1, lowW - 1));
  const int gyi = max(0, min(y >> 1, lowH - 1));
  const int gxi1 = min(gxi + 1, lowW - 1);
  const int gyi1 = min(gyi + 1, lowH - 1);
  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);

  // Lower-res 2x2 base offsets
  int base00 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi) * CHANNELS;
  int base10 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi1) * CHANNELS;
  int base01 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi) * CHANNELS;
  int base11 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi1) * CHANNELS;

  const Pixel<T, CHANNELS> L00 = load_pixel<T, CHANNELS>(lowerRes + base00);
  const Pixel<T, CHANNELS> L10 = load_pixel<T, CHANNELS>(lowerRes + base10);
  const Pixel<T, CHANNELS> L01 = load_pixel<T, CHANNELS>(lowerRes + base01);
  const Pixel<T, CHANNELS> L11 = load_pixel<T, CHANNELS>(lowerRes + base11);
  Pixel<T, CHANNELS> outPix;

  const F_T w00 = (F_T(1) - dx) * (F_T(1) - dy);
  const F_T w10 = dx * (F_T(1) - dy);
  const F_T w01 = (F_T(1) - dx) * dy;
  const F_T w11 = dx * dy;

  bool keep00 = true;
  bool keep10 = true;
  bool keep01 = true;
  bool keep11 = true;
  if constexpr (CHANNELS == 4) {
    keep00 = !(static_cast<F_T>(L00[3]) == F_T(0));
    keep10 = !(static_cast<F_T>(L10[3]) == F_T(0));
    keep01 = !(static_cast<F_T>(L01[3]) == F_T(0));
    keep11 = !(static_cast<F_T>(L11[3]) == F_T(0));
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
  // With every neighbour kept the weights sum to exactly 1, and a division by 1 changes nothing.
  // That takes the clamp on gxi/gyi not firing, which is what keeps dx and dy at 0 or 0.5; on a
  // pyramid level, where the low level is half the high one rounded up, it cannot.
  const bool all_kept = keep00 && keep10 && keep01 && keep11;

  constexpr int color_channels = CHANNELS == 4 ? 3 : CHANNELS;
#pragma unroll
  for (int c = 0; c < color_channels; ++c) {

    F_T sum = 0;

    auto try_add = [&](const Pixel<T, CHANNELS>& px, bool keep, F_T w) {
      if (!keep)
        return;
      sum += static_cast<F_T>(px[c]) * w;
    };

    try_add(L00, keep00, w00);
    try_add(L10, keep10, w10);
    try_add(L01, keep01, w01);
    try_add(L11, keep11, w11);

    F_T interp;
    if (all_kept) {
      interp = sum;
    } else {
      interp = (weightSum > F_T(0)) ? (sum / weightSum) : F_T(0);
    }
    outPix[c] = static_cast<T>(interp + static_cast<F_T>(lap[c]));
  }
  if constexpr (CHANNELS == 4)
    outPix[3] = lap[3];
  return outPix;
}

// Standalone reconstruction level. A standard workspace never launches this: it folds the blend
// into the reconstruction instead, see FusedBatchedLaplacianBlendReconstructKernelN. What is left
// is the non-context API, which materializes every pyramid, and a compact workspace, where the
// reconstruction aliases the Gaussian scratch and the fused kernel's read order would not hold.
// OUT is as for BatchedBlendKernelN: a flat buffer, or the caller's canvas at level 0.
template <typename T, typename F_T, int CHANNELS, typename OUT = T*>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
// SM 12.0 has 1536 resident threads per SM. Keep the 128-thread
// reconstruction blocks within the register budget for all 12 blocks.
__launch_bounds__(128, 12)
#endif
    void BatchedReconstructKernel1(
        const T* lowerRes, // [batch×lowH×lowW×CHANNELS]
        int lowW,
        int lowH,
        const T* laplacian, // [batch×highH×highW×CHANNELS]
        int highW,
        int highH,
        OUT out, // [batch×highH×highW×CHANNELS], or a canvas
        int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highW || y >= highH)
    return;

  const int baseH = b * (highW * highH * CHANNELS) + (y * highW + x) * CHANNELS;
  // `laplacian` may alias `out` in destructive scratch mode, so read it before writing.
  const Pixel<T, CHANNELS> lap = load_pixel<T, CHANNELS>(laplacian + baseH);
  const Pixel<T, CHANNELS> outPix = reconstruct_pixel_1<T, F_T, CHANNELS>(lowerRes, lowW, lowH, b, x, y, lap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(out + baseH, outPix);
  } else {
    store_pixel_as(out, b, x, y, outPix);
  }
}

// -----------------------------------------------------------------------------
// Fused Laplacian + blend + reconstruct.
//
// Same result as FusedBatchedLaplacianBlendKernelN followed by BatchedReconstructKernel1, without
// materializing the blended Laplacian pyramid: the blended pixel stays in registers and the
// reconstruction's detail term reads it from there. That removes one full-resolution write and one
// full-resolution read per pyramid level.
//
// Runs the pyramid bottom-up, so it needs every image's Gaussian at `level + 1` to still hold the
// Gaussian. Compact workspaces alias the reconstruction onto the first image's Gaussian, which
// that order would clobber, so they keep the two-pass route.
//
// CUPANO_ORIN_LAUNCH_BOUNDS: left alone this kernel takes 46 to 56 registers at four channels,
// which gives an Orin SM ten or nine resident blocks of the twelve it has room for. Held to 40 it
// spills, and the full-resolution launch still goes from 1302 to 1111 us at <__half, float, 4>
// and from 2030 to 1711 us at <float, float, 4>, on an Orin with four cameras at 5120x1024. The
// three-channel instantiations fit already and do not change. SM 12.0, where
// BatchedReconstructKernel1 above has a bound of its own, has not been timed with one here.
//
// OUT is as for BatchedBlendKernelN: a flat buffer, or the caller's canvas at level 0.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS, typename OUT = T*>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendReconstructKernelN(
    const T* const* gaussHigh,
    int highW,
    int highH,
    const T* const* gaussLow,
    int lowW,
    int lowH,
    const T* mask, // [highH × highW × N_IMAGES]
    const T* reconLow, // [batch × lowH × lowW × CHANNELS]
    OUT out, // [batch × highH × highW × CHANNELS], or a canvas
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highW || y >= highH)
    return;

  const Pixel<T, CHANNELS> lap =
      blend_laplacian_pixel_n<T, F_T, N_IMAGES, CHANNELS>(gaussHigh, highW, highH, gaussLow, lowW, lowH, mask, b, x, y);
  const Pixel<T, CHANNELS> outPix = reconstruct_pixel_1<T, F_T, CHANNELS>(reconLow, lowW, lowH, b, x, y, lap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(out + b * (highW * highH * CHANNELS) + (y * highW + x) * CHANNELS, outPix);
  } else {
    store_pixel_as(out, b, x, y, outPix);
  }
  // No PRINT_STRANGE_ALPHAS counterpart to the two- and three-image fused kernels: the N path has
  // never defined that macro, so BatchedReconstructKernel1 does not run the check either and there
  // is no diagnostic here for the fusion to silence.
}

// -----------------------------------------------------------------------------
// The first pyramid level over cameras that are remapped as they are read.
//
// A Laplacian of more than one level reads each full-resolution remapped image twice: the
// downsample averages its 2x2 blocks into level 1, and the kernel that produces level 0 reads one
// pixel of it. Neither needs the image in a buffer. FusedBatchedDownsampleRemappedKernelN gathers
// the blocks through the maps, and the kernels below gather the pixel, so the N_IMAGES remap
// passes and full-resolution buffers go. Every level above 1 is built, and every level above 0
// blended, as before.
// -----------------------------------------------------------------------------

// Where the four low-resolution neighbours of one high-resolution pixel are, and what each weighs
// in its upsample: the geometry at the top of blend_laplacian_pixel_n(). The same for every
// contributor.
template <typename F_T>
struct UpsampleTapsN {
  F_T dx, dy;
  F_T w00, w10, w01, w11;
  int base00, base10, base01, base11;
};

template <typename F_T, int CHANNELS>
__device__ __forceinline__ UpsampleTapsN<F_T> upsample_taps_n(int lowW, int lowH, int b, int x, int y) {
  const int gxi = x >> 1;
  const int gyi = y >> 1;
  const int gxi1 = min(gxi + 1, lowW - 1);
  const int gyi1 = min(gyi + 1, lowH - 1);
  UpsampleTapsN<F_T> taps;
  taps.dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  taps.dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);

  taps.w00 = (1 - taps.dx) * (1 - taps.dy);
  taps.w10 = taps.dx * (1 - taps.dy);
  taps.w01 = (1 - taps.dx) * taps.dy;
  taps.w11 = taps.dx * taps.dy;

  taps.base00 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi) * CHANNELS;
  taps.base10 = b * (lowW * lowH * CHANNELS) + (gyi * lowW + gxi1) * CHANNELS;
  taps.base01 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi) * CHANNELS;
  taps.base11 = b * (lowW * lowH * CHANNELS) + (gyi1 * lowW + gxi1) * CHANNELS;
  return taps;
}

// One contributor's Laplacian pixel, in registers: laplacian_of() in blend_laplacian_pixel_n(),
// given the high-resolution pixel `H` instead of loading it. `low` is that contributor's low level,
// the whole batch's buffer.
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> laplacian_pixel_n(
    const Pixel<T, CHANNELS>& H,
    const T* low,
    const UpsampleTapsN<F_T>& taps) {
  const F_T dx = taps.dx, dy = taps.dy;
  const F_T w00 = taps.w00, w10 = taps.w10, w01 = taps.w01, w11 = taps.w11;

  const Pixel<T, CHANNELS> L00 = load_pixel<T, CHANNELS>(low + taps.base00);
  const Pixel<T, CHANNELS> L10 = load_pixel<T, CHANNELS>(low + taps.base10);
  const Pixel<T, CHANNELS> L01 = load_pixel<T, CHANNELS>(low + taps.base01);
  const Pixel<T, CHANNELS> L11 = load_pixel<T, CHANNELS>(low + taps.base11);

  bool keep00 = true;
  bool keep10 = true;
  bool keep01 = true;
  bool keep11 = true;
  if constexpr (CHANNELS == 4) {
    keep00 = L00[3] != T(0);
    keep10 = L10[3] != T(0);
    keep01 = L01[3] != T(0);
    keep11 = L11[3] != T(0);
  }
  // dx and dy are each 0 or 0.5, so the four weights are exact and, with every neighbour kept,
  // sum to exactly 1. Dividing by that returns the numerator unchanged, so the division is
  // skipped rather than approximated.
  const bool all_kept = keep00 && keep10 && keep01 && keep11;

  Pixel<T, CHANNELS> lap;
#pragma unroll
  for (int c = 0; c < CHANNELS; ++c) {
    if (CHANNELS == 4 && c == 3) {
      lap[3] = H[3];
    } else {
      F_T v00 = static_cast<F_T>(L00[c]);
      F_T v10 = static_cast<F_T>(L10[c]);
      F_T v01 = static_cast<F_T>(L01[c]);
      F_T v11 = static_cast<F_T>(L11[c]);
      F_T up;
      if constexpr (CHANNELS == 4) {
        F_T sW = 0, sV = 0;
        if (keep00) {
          sW += w00;
          sV += v00 * w00;
        }
        if (keep10) {
          sW += w10;
          sV += v10 * w10;
        }
        if (keep01) {
          sW += w01;
          sV += v01 * w01;
        }
        if (keep11) {
          sW += w11;
          sV += v11 * w11;
        }
        if (all_kept) {
          up = sV;
        } else {
          up = (sW > 0 ? sV / sW : F_T(0));
        }
      } else {
        F_T v0 = v00 * (1 - dx) + v10 * dx;
        F_T v1 = v01 * (1 - dx) + v11 * dx;
        up = v0 * (1 - dy) + v1 * dy;
      }
      // Round through T exactly as the split kernel's store did, so half-precision pipelines
      // see the same value the blend used to read back.
      lap[c] = static_cast<T>(static_cast<F_T>(H[c]) - up);
    }
  }
  return lap;
}

// blend_laplacian_pixel_n() for level 0 of cameras that are remapped as they are read: the same
// pixel, from the frames and the maps instead of from N_IMAGES remapped buffers.
//
// Where the lone-tap table (kNoLoneTap, cudaTypes.h) has a tap, the mask gives one camera all the
// weight and the tap says where in its frame the maps put the pixel: this reads the tap and that
// pixel, and neither the N_IMAGES weights nor the maps. The result is that camera's Laplacian as
// it comes, which is what blend_laplacian_pixel_n() returns for a lone contributor with an alpha
// above zero. Level 0 of a seam mask is one-hot, so that is every pixel a camera covers. Anything
// else - no tap, a tap that points outside the frame, a transparent pixel, which has to be handed
// on - goes by the mask and the maps, as the flat kernels go by the mask and their buffers.
//
// That second half is blend_laplacian_pixel_n() again, step for step, with remapped_pixel() where
// it loads; the comments there say why each step is what it is. It is a copy rather than a second
// form of each load in one body, which is how BatchedBlendKernelN takes its two kinds of input:
// the flat kernels carry launch bounds that were timed against the code they compile to, and
// a shared body changed that code. The two have to change together; cudaBlend_test.cpp holds
// them to the same bytes.
//
// The cameras arrive by value, so they are indexed by the counter of an unrolled loop only, and
// the frames of the camera a tap names, which is known at run time only, are picked with
// pick_surface(); see BatchedBlendKernelN. `gaussLow` is a table in device memory and takes any
// index.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS, typename T_in>
__device__ __forceinline__ Pixel<T, CHANNELS> blend_laplacian_pixel_n_remapped(
    const RemapSources<T_in, N_IMAGES>& images,
    int highW,
    const T* const* gaussLow,
    int lowW,
    int lowH,
    const T* mask, // [highH × highW × N_IMAGES]
    const int* loneTaps,
    int b,
    int x,
    int y) {
  const int pix = y * highW + x;

  // Upsample geometry, shared by every contributor.
  const UpsampleTapsN<F_T> taps = upsample_taps_n<F_T, CHANNELS>(lowW, lowH, b, x, y);

  const int tap = loneTaps[pix];
  if (tap >= 0) {
    // No frames unless the tap names one of these cameras, and then lone_tap_pixel() reads
    // nothing.
    const int camera = lone_tap_camera(tap);
    CudaSurface<T_in> frames{};
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i) {
      frames = pick_surface(i == camera, images.image[i].src, frames);
    }
    Pixel<T, CHANNELS> H;
    if (lone_tap_pixel<T, CHANNELS>(frames, tap, b, H)) {
      bool whole = true;
      if constexpr (CHANNELS == 4)
        whole = static_cast<F_T>(H[3]) > F_T(0);
      if (whole)
        return laplacian_pixel_n<T, F_T, CHANNELS>(H, gaussLow[camera], taps);
    }
  }

  const Pixel<T, N_IMAGES> maskPix = load_pixel<T, N_IMAGES>(mask + pix * N_IMAGES);
  F_T w[N_IMAGES], sumW = 0;
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    w[i] = static_cast<F_T>(maskPix[i]);
    sumW += w[i];
  }

  // One contributor with all the weight, and no tap for it.
  int only = -1;
  int contributors = 0;
  F_T only_weight = F_T(0);
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (w[i] != F_T(0)) {
      only = i;
      only_weight = w[i];
      ++contributors;
    }
  }
  if (contributors == 1 && only_weight > F_T(0)) {
    Pixel<T, CHANNELS> H{};
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i) {
      if (i == only)
        H = remapped_pixel<T, CHANNELS>(images.image[i], b, x, y);
    }
    bool whole = true;
    if constexpr (CHANNELS == 4)
      whole = static_cast<F_T>(H[3]) > F_T(0);
    if (whole)
      return laplacian_pixel_n<T, F_T, CHANNELS>(H, gaussLow[only], taps);
  }

  if (sumW > 0)
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i)
      w[i] /= sumW;

  // Alpha-aware weight renormalization.
  if constexpr (CHANNELS == 4) {
    F_T sumW2 = 0;
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i) {
      if (w[i] == F_T(0))
        continue;
      // A camera that is gathered has no alpha to read on its own; the sum below gathers the
      // pixel again, from lines this thread has just read.
      const T alpha = remapped_pixel<T, CHANNELS>(images.image[i], b, x, y)[3];
      if (static_cast<F_T>(alpha) == F_T(0)) {
        w[i] = F_T(0);
      } else {
        sumW2 += w[i];
      }
    }
    if (sumW2 > F_T(0)) {
#pragma unroll
      for (int i = 0; i < N_IMAGES; ++i) {
        w[i] /= sumW2;
      }
    } else {
      // The mask selected only transparent pixels: the first camera of the highest alpha above
      // zero, whose pixel is in hand by the time it has won.
      T max_alpha = T(0);
      int max_alpha_index = -1;
      Pixel<T, CHANNELS> max_alpha_pixel{};
#pragma unroll
      for (int i = 0; i < N_IMAGES; ++i) {
        const Pixel<T, CHANNELS> candidate = remapped_pixel<T, CHANNELS>(images.image[i], b, x, y);
        if (candidate[3] > max_alpha) {
          max_alpha = candidate[3];
          max_alpha_index = i;
          max_alpha_pixel = candidate;
        }
      }
      Pixel<T, CHANNELS> fallback;
      if (max_alpha_index >= 0 && max_alpha != T(0)) {
        fallback = laplacian_pixel_n<T, F_T, CHANNELS>(max_alpha_pixel, gaussLow[max_alpha_index], taps);
      } else {
#pragma unroll
        for (int c = 0; c < CHANNELS; ++c)
          fallback[c] = T(0);
      }
      return fallback;
    }
  }

  constexpr int color_channels = (CHANNELS == 4) ? 3 : CHANNELS;
  F_T acc[color_channels] = {};
  T alpha_out = T(0);
#pragma unroll
  for (int i = 0; i < N_IMAGES; ++i) {
    if (w[i] == F_T(0))
      continue;
    const Pixel<T, CHANNELS> lap =
        laplacian_pixel_n<T, F_T, CHANNELS>(remapped_pixel<T, CHANNELS>(images.image[i], b, x, y), gaussLow[i], taps);
#pragma unroll
    for (int c = 0; c < color_channels; ++c)
      acc[c] += w[i] * static_cast<F_T>(lap[c]);
    if constexpr (CHANNELS == 4) {
      if (static_cast<F_T>(lap[3]) > static_cast<F_T>(alpha_out)) {
        alpha_out = lap[3];
      }
    }
  }

  Pixel<T, CHANNELS> outPix;
#pragma unroll
  for (int c = 0; c < color_channels; ++c)
    outPix[c] = static_cast<T>(acc[c]);
  if constexpr (CHANNELS == 4)
    outPix[3] = alpha_out;
  return outPix;
}

// FusedBatchedLaplacianBlendKernelN for level 0 of cameras that are remapped as they are read. A
// compact workspace runs it: `out` is the one full-resolution buffer that route still has, and it
// is none of the cameras' frames. `gaussLow` is level 1 of every image.
//
// CUPANO_ORIN_LAUNCH_BOUNDS: left alone this kernel takes up to 48 registers at four channels
// through six cameras and up to 54 at seven and eight - 50 where the frames are uchar4, as in the
// float4-from-uchar4 timings here - which gives an Orin SM ten or nine resident blocks of the
// twelve it has room for. Held to 40 it spills - frames of up to 64 bytes, at eight cameras - and
// a compact frame of three levels still goes from 3.342 to 3.241 ms at float4 from uchar4, from
// 2.600 to 2.507 ms at half4 and from 2.321 to 2.259 ms at half4 from Rgb10A2, on an Orin with
// four cameras at 5120x1024. With two at 3072x1024 it goes from 1.851 to 1.805, from 1.480 to
// 1.426 and from 1.323 to 1.283 ms, with six at 7168x1024 from 4.947 to 4.862, from 3.869 to
// 3.845 and from 3.433 to 3.349 ms, and with eight at 9216x1024 from 6.897 to 6.501, from 5.191
// to 5.039 and from 4.607 to 4.481 ms. Three, five and seven cameras were not timed. The
// three-channel instantiations fit already and do not move.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS, typename T_in>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendRemappedKernelN(
    const RemapSources<T_in, N_IMAGES> images,
    int highW,
    int highH,
    const T* const* gaussLow,
    int lowW,
    int lowH,
    const T* __restrict__ mask, // [highH × highW × N_IMAGES]
    const int* __restrict__ loneTaps,
    T* __restrict__ out, // [batch × highH × highW × CHANNELS]
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highW || y >= highH)
    return;

  const Pixel<T, CHANNELS> outPix = blend_laplacian_pixel_n_remapped<T, F_T, N_IMAGES, CHANNELS>(
      images, highW, gaussLow, lowW, lowH, mask, loneTaps, b, x, y);
  store_pixel<T, CHANNELS>(out + b * (highW * highH * CHANNELS) + (y * highW + x) * CHANNELS, outPix);
}

// FusedBatchedLaplacianBlendReconstructKernelN for level 0 of cameras that are remapped as they
// are read: the kernel that writes the panorama, from a tap, a frame pixel and the half-resolution
// levels under it. OUT is as for BatchedBlendKernelN.
//
// CUPANO_ORIN_LAUNCH_BOUNDS: left alone this kernel takes up to 48 registers at four channels
// through six cameras and up to 53 at seven and eight - 51 where it writes a uchar4 canvas, as the
// float4-from-uchar4 frames timed here do - which gives an Orin SM ten or nine resident blocks of
// the twelve it has room for. Held to 40 it spills - frames of up to 48 bytes, at eight cameras -
// and a frame of three levels still goes from 2.429 to 2.310 ms at float4 from uchar4, from 2.185
// to 2.069 ms at half4 and from 1.894 to 1.807 ms at half4 from Rgb10A2, on an Orin with four
// cameras at 5120x1024. With two at 3072x1024 it goes from 1.356 to 1.270, from 1.262 to 1.184
// and from 1.095 to 1.034 ms, with six at 7168x1024 from 3.646 to 3.455, from 3.266 to 3.080 and
// from 2.816 to 2.686 ms, and with eight at 9216x1024 from 5.319 to 4.657, from 4.410 to 4.177
// and from 3.783 to 3.641 ms. Three, five and seven cameras were not timed. The three-channel
// instantiations fit already and do not move.
template <typename T, typename F_T, int N_IMAGES, int CHANNELS, typename OUT, typename T_in>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendReconstructRemappedKernelN(
    const RemapSources<T_in, N_IMAGES> images,
    int highW,
    int highH,
    const T* const* gaussLow,
    int lowW,
    int lowH,
    const T* __restrict__ mask, // [highH × highW × N_IMAGES]
    const int* __restrict__ loneTaps,
    const T* __restrict__ reconLow, // [batch × lowH × lowW × CHANNELS]
    OUT out, // [batch × highH × highW × CHANNELS], or a canvas
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highW || y >= highH)
    return;

  const Pixel<T, CHANNELS> lap = blend_laplacian_pixel_n_remapped<T, F_T, N_IMAGES, CHANNELS>(
      images, highW, gaussLow, lowW, lowH, mask, loneTaps, b, x, y);
  const Pixel<T, CHANNELS> outPix = reconstruct_pixel_1<T, F_T, CHANNELS>(reconLow, lowW, lowH, b, x, y, lap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(out + b * (highW * highH * CHANNELS) + (y * highW + x) * CHANNELS, outPix);
  } else {
    store_pixel_as(out, b, x, y, outPix);
  }
}

} // namespace

// -----------------------------------------------------------------------------
// 6) Host wrapper: allocate, copy, build pyramids, blend, reconstruct, free
// -----------------------------------------------------------------------------
template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedLaplacianBlendN(
    const std::vector<const T*>& h_imagePtrs,
    const T* h_mask,
    T* h_output,
    int imageWidth,
    int imageHeight,
    int maxLevels,
    int batchSize,
    cudaStream_t stream) {
  // 1) Validate
  if ((int)h_imagePtrs.size() != N_IMAGES)
    return cudaErrorInvalidValue;
  if (maxLevels < 1)
    return cudaErrorInvalidValue;

  // 2) Compute pyramid sizes
  std::vector<int> widths(maxLevels), heights(maxLevels);
  widths[0] = imageWidth;
  heights[0] = imageHeight;
  for (int lvl = 1; lvl < maxLevels; ++lvl) {
    int w = (widths[lvl - 1] + 1) / 2;
    int h = (heights[lvl - 1] + 1) / 2;
    if (w < 2 || h < 2) {
      maxLevels = lvl;
      break;
    }
    widths[lvl] = w;
    heights[lvl] = h;
  }
  int numLevels = maxLevels;
  widths.resize(numLevels);
  heights.resize(numLevels);

  // 3) Allocate device pointers arrays
  std::array<std::vector<T*>, N_IMAGES> d_gauss, d_lap;
  for (int i = 0; i < N_IMAGES; ++i) {
    d_gauss[i].resize(numLevels);
    d_lap[i].resize(numLevels);
  }
  std::vector<T*> d_maskPyr(numLevels);
  std::vector<T*> d_blend(numLevels);
  std::vector<T*> d_reconstruct(numLevels);

  // 4) Level-0 alloc + copy
  size_t level0ImgBytes = size_t(widths[0]) * heights[0] * CHANNELS * batchSize * sizeof(T);
  size_t level0MaskBytes = size_t(widths[0]) * heights[0] * N_IMAGES * sizeof(T);
  for (int i = 0; i < N_IMAGES; ++i) {
    CUDA_CHECK(cudaMallocAsync(&d_gauss[i][0], level0ImgBytes, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gauss[i][0], h_imagePtrs[i], level0ImgBytes, cudaMemcpyHostToDevice, stream));
  }
  CUDA_CHECK(cudaMallocAsync(&d_maskPyr[0], level0MaskBytes, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_maskPyr[0], h_mask, level0MaskBytes, cudaMemcpyHostToDevice, stream));

  // 5) Allocate higher levels
  for (int lvl = 1; lvl < numLevels; ++lvl) {
    size_t imgBytes = size_t(widths[lvl]) * heights[lvl] * CHANNELS * batchSize * sizeof(T);
    size_t maskBytes = size_t(widths[lvl]) * heights[lvl] * N_IMAGES * sizeof(T);
    for (int i = 0; i < N_IMAGES; ++i)
      CUDA_CHECK(cudaMallocAsync(&d_gauss[i][lvl], imgBytes, stream));
    CUDA_CHECK(cudaMallocAsync(&d_maskPyr[lvl], maskBytes, stream));
  }

  std::vector<std::vector<const T*>> host_const_tables;
  std::vector<std::vector<T*>> host_tables;
  host_const_tables.reserve(5 * numLevels);
  host_tables.reserve(numLevels);
  dim3 block(32, 4);
  // 6) Build Gaussian pyramids
  for (int lvl = 0; lvl < numLevels - 1; ++lvl) {
    int inW = widths[lvl], inH = heights[lvl];
    int outW = widths[lvl + 1], outH = heights[lvl + 1];
    dim3 gridImg((outW + block.x - 1) / block.x, (outH + block.y - 1) / block.y, batchSize);
    // prepare device-array-of-ptrs
    auto& h_in = host_const_tables.emplace_back(N_IMAGES);
    auto& h_out = host_const_tables.emplace_back(N_IMAGES);
    for (int i = 0; i < N_IMAGES; ++i) {
      h_in[i] = d_gauss[i][lvl];
      h_out[i] = d_gauss[i][lvl + 1];
    }
    const T** d_in;
    T** d_out;
    CUDA_CHECK(cudaMallocAsync(&d_in, N_IMAGES * sizeof(T*), stream));
    CUDA_CHECK(cudaMallocAsync(&d_out, N_IMAGES * sizeof(T*), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), N_IMAGES * sizeof(T*), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_out, h_out.data(), N_IMAGES * sizeof(T*), cudaMemcpyHostToDevice, stream));

    // These buffers are fresh from the allocator, so every pixel of a level has to be written.
    LevelExtents<N_IMAGES> whole;
    for (int i = 0; i < N_IMAGES; ++i)
      whole.of[i] = ImageExtent{0, 0, outW, outH};
    FusedBatchedDownsampleKernelN<T, F_T, N_IMAGES, CHANNELS>
        <<<gridImg, block, 0, stream>>>(d_in, inW, inH, d_out, outW, outH, batchSize, whole);
    CUDA_CHECK(cudaGetLastError());

    cudaFreeAsync(d_in, stream);
    cudaFreeAsync(d_out, stream);

    // mask downsample
    dim3 gridMask((outW + block.x - 1) / block.x, (outH + block.y - 1) / block.y);
    FusedBatchedDownsampleMaskN<T, N_IMAGES>
        <<<gridMask, block, 0, stream>>>(d_maskPyr[lvl], inW, inH, d_maskPyr[lvl + 1], outW, outH);
    CUDA_CHECK(cudaGetLastError());
  }

  // 7) Allocate Laplacian & blend & reconstruct buffers
  for (int lvl = 0; lvl < numLevels; ++lvl) {
    size_t imgBytes = size_t(widths[lvl]) * heights[lvl] * CHANNELS * batchSize * sizeof(T);
    for (int i = 0; i < N_IMAGES; ++i)
      CUDA_CHECK(cudaMallocAsync(&d_lap[i][lvl], imgBytes, stream));
    CUDA_CHECK(cudaMallocAsync(&d_blend[lvl], imgBytes, stream));
    CUDA_CHECK(cudaMallocAsync(&d_reconstruct[lvl], imgBytes, stream));
  }

  // 8) Compute Laplacians
  for (int lvl = 0; lvl < numLevels - 1; ++lvl) {
    int wH = widths[lvl], hH = heights[lvl];
    int wL = widths[lvl + 1], hL = heights[lvl + 1];
    dim3 gridLap((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, batchSize);

    // prepare ptr arrays
    auto& h_high = host_const_tables.emplace_back(N_IMAGES);
    auto& h_low = host_const_tables.emplace_back(N_IMAGES);
    auto& h_lap = host_tables.emplace_back(N_IMAGES);
    for (int i = 0; i < N_IMAGES; ++i) {
      h_high[i] = d_gauss[i][lvl];
      h_low[i] = d_gauss[i][lvl + 1];
      h_lap[i] = d_lap[i][lvl];
    }
    const T** d_high;
    const T** d_low;
    T** d_lapArr;
    CUDA_CHECK(cudaMallocAsync(&d_high, N_IMAGES * sizeof(T*), stream));
    CUDA_CHECK(cudaMallocAsync(&d_low, N_IMAGES * sizeof(T*), stream));
    CUDA_CHECK(cudaMallocAsync(&d_lapArr, N_IMAGES * sizeof(T*), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_high, h_high.data(), N_IMAGES * sizeof(T*), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_low, h_low.data(), N_IMAGES * sizeof(T*), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_lapArr, h_lap.data(), N_IMAGES * sizeof(T*), cudaMemcpyHostToDevice, stream));

    BatchedComputeLaplacianKernelN<T, F_T, N_IMAGES, CHANNELS>
        <<<gridLap, block, 0, stream>>>(d_high, wH, hH, d_low, wL, hL, d_lapArr, batchSize);
    CUDA_CHECK(cudaGetLastError());

    cudaFreeAsync(d_high, stream);
    cudaFreeAsync(d_low, stream);
    cudaFreeAsync(d_lapArr, stream);
  }
  // The coarsest level has nothing below it to take away: its Laplacian is its Gaussian.
  const int last = numLevels - 1;
  const size_t lastBytes = size_t(widths[last]) * heights[last] * CHANNELS * batchSize * sizeof(T);
  for (int i = 0; i < N_IMAGES; ++i)
    CUDA_CHECK(cudaMemcpyAsync(d_lap[i][last], d_gauss[i][last], lastBytes, cudaMemcpyDeviceToDevice, stream));

  // 9) Blend pyramids
  for (int lvl = 0; lvl < numLevels; ++lvl) {
    int w = widths[lvl], h = heights[lvl];
    dim3 gridBlend((w + block.x - 1) / block.x, (h + block.y - 1) / block.y, batchSize);

    auto& h_lap = host_const_tables.emplace_back(N_IMAGES);
    for (int i = 0; i < N_IMAGES; ++i)
      h_lap[i] = d_lap[i][lvl];
    const T** d_lapArr;
    CUDA_CHECK(cudaMallocAsync(&d_lapArr, N_IMAGES * sizeof(T*), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_lapArr, h_lap.data(), N_IMAGES * sizeof(T*), cudaMemcpyHostToDevice, stream));

    BatchedBlendKernelN<T, F_T, N_IMAGES, CHANNELS>
        <<<gridBlend, block, 0, stream>>>(d_lapArr, d_maskPyr[lvl], d_blend[lvl], w, h, batchSize);
    CUDA_CHECK(cudaGetLastError());
    cudaFreeAsync(d_lapArr, stream);
  }

  // 10) Reconstruct bottom-up into a device buffer at level 0.
  // Seed reconstruction from the smallest level (already blended).
  CUDA_CHECK(cudaMemcpyAsync(d_reconstruct[last], d_blend[last], lastBytes, cudaMemcpyDeviceToDevice, stream));

  for (int lvl = last - 1; lvl >= 0; --lvl) {
    int wH = widths[lvl], hH = heights[lvl];
    int wL = widths[lvl + 1], hL = heights[lvl + 1];
    dim3 gridRecon((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, batchSize);

    const T* low = d_reconstruct[lvl + 1];
    const T* lap = d_blend[lvl];
    T* out = d_reconstruct[lvl];
    BatchedReconstructKernel1<T, F_T, CHANNELS>
        <<<gridRecon, block, 0, stream>>>(low, wL, hL, lap, wH, hH, out, batchSize);
    CUDA_CHECK(cudaGetLastError());
  }

  // 11) Copy final output to host.
  size_t topBytes = size_t(imageWidth) * imageHeight * CHANNELS * batchSize * sizeof(T);
  CUDA_CHECK(cudaMemcpyAsync(h_output, d_reconstruct[0], topBytes, cudaMemcpyDeviceToHost, stream));

  // 12) Free all device memory
  for (int lvl = 0; lvl < numLevels; ++lvl) {
    for (int i = 0; i < N_IMAGES; ++i) {
      cudaFreeAsync(d_gauss[i][lvl], stream);
      cudaFreeAsync(d_lap[i][lvl], stream);
    }
    cudaFreeAsync(d_maskPyr[lvl], stream);
    cudaFreeAsync(d_blend[lvl], stream);
    cudaFreeAsync(d_reconstruct[lvl], stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 7) Host wrapper using pre-allocated context
//
// cudaBatchedLaplacianBlendWithContextN() and cudaBatchedLaplacianBlendToCanvasN(): OUT is `T*`
// for the one and a CudaSurface for the other. Only the kernel that produces level 0 sees the
// difference; every level above it is a flat buffer either way.
//
// IMAGES is how the images come. A vector of device pointers is flat buffers, which are level 0
// of the Gaussian pyramids. RemapSources<T_in, N_IMAGES> is cameras that are remapped as they are
// read, for cudaBatchedLaplacianBlendRemappedN() and ...ToCanvasN(). Those have no level-0
// buffer: the downsample that builds level 1 and the kernel that produces level 0 gather their
// pixels through the maps, the latter by way of `d_loneTaps` where the table has a tap. Every
// level above 1 is built, and every level above 0 blended, as before. A compact workspace still
// blends level 0 into a full-resolution buffer before it reconstructs, and `d_scratch` is that
// buffer; nothing else reads either argument.
// -----------------------------------------------------------------------------
template <typename T_in, int N_IMAGES>
static bool remap_sources_are_valid(const RemapSources<T_in, N_IMAGES>& images) {
  for (int i = 0; i < N_IMAGES; ++i) {
    if (!remap_source_is_valid(images.image[i]))
      return false;
  }
  return true;
}

template <typename T, typename F_T, int N_IMAGES, int CHANNELS, typename OUT, typename IMAGES = std::vector<const T*>>
static cudaError_t laplacian_blend_with_context_n(
    const typename NotDeduced<IMAGES>::type& images, // device pointers in[0..N_IMAGES), or cameras
    T* d_scratch,
    const int* d_loneTaps,
    const T* d_mask, // [H×W×N_IMAGES]
    OUT d_output, // [batch×H×W×CHANNELS], or a canvas
    CudaBatchLaplacianBlendContextN<T, N_IMAGES>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  constexpr bool kGathers = !std::is_same<IMAGES, std::vector<const T*>>::value;
  CUDA_CHECK(context.completion.initialize());
  hm::gpu::CudaStreamFence::RecordOnExit record_completion(context.completion, stream);

  // A compact workspace of more than one level blends level 0 into a buffer, which the cameras do
  // not bring. One level is a single pass that reads no scratch. The count is the one the image
  // has room for, which a first call that was not asked for its levels ahead has yet to lower
  // numLevels to.
  [[maybe_unused]] const bool compactPyramid = context.reuseInputs && context.levelsThatFit() > 1;

  // 1) Validate
  if constexpr (kGathers) {
    if (!remap_sources_are_valid(images) || !d_loneTaps)
      return cudaErrorInvalidValue;
    if (compactPyramid && !d_scratch)
      return cudaErrorInvalidValue;
  } else {
    if ((int)images.size() != N_IMAGES)
      return cudaErrorInvalidValue;
  }
  if (context.numLevels < 1)
    return cudaErrorInvalidValue;
  // The levels are sized for the channel count they were asked for with, ahead of the first blend
  // or by it, and one context serves every count of its scalar. A blend at another count would
  // write past the end of every level, or read the wrong scalars out of them.
  if (context.allocatedChannels && context.allocatedChannels != CHANNELS)
    return cudaErrorInvalidValue;
  // An extent that has grown since it was latched would be blended against levels that are still
  // zero outside the old one. Refused here, ahead of everything that records this call's
  // pointers: bound first, the mask's would pass for the one the levels below were built from, and
  // a later call that cached the mask pyramid would blend with the wrong levels. The first call
  // latches the extents further down and has nothing to outgrow.
  if (context.initialized &&
      !extents_within_latched(context.imageExtents, context.levelExtents, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;

  // This API historically accepts a new mask pointer on every call. Preserve that behavior by
  // rebuilding when the pointer changes even if caching is enabled. Same-pointer in-place updates
  // cannot be detected; callers must leave caching disabled (the API default) for those calls.
  const bool rebuildMaskPyramid = !context.initialized || !cacheMaskPyramid || context.d_maskPyr[0] != d_mask;

  // Bind level-0 pointers (safe even when already initialized).
  context.d_maskPyr[0] = const_cast<T*>(d_mask);
  for (int i = 0; i < N_IMAGES; ++i) {
    if constexpr (kGathers) {
      // No level-0 images. A compact workspace of more than one level blends level 0 into the
      // first one's place all the same. One level is a single pass that reads no scratch.
      context.d_gauss[i][0] = i == 0 && compactPyramid ? d_scratch : nullptr;
    } else {
      context.d_gauss[i][0] = const_cast<T*>(images[i]);
    }
    if (context.reuseInputs)
      context.d_lap[i][0] = context.d_gauss[i][0];
  }
  if (context.reuseInputs)
    context.d_blend[0] = context.d_gauss[0][0];

  // 2) Initialization: allocate buffers if needed
  if (!context.initialized) {
    // The level sizes, and whichever of the levels' buffers no call before this one was given.
    CUDA_CHECK(context.allocateLevels(CHANNELS, stream));

    for (int lvl = 1; lvl < context.numLevels; ++lvl) {
      int w = context.widths[lvl];
      int h = context.heights[lvl];
      const size_t sizeImg = static_cast<size_t>(w) * h * CHANNELS * context.batchSize * sizeof(T);
      for (int i = 0; i < N_IMAGES; ++i) {
        // The downsample only ever writes inside levelExtents, and this is the zero it leaves
        // the rest holding. Once, here: nothing else writes a Gaussian level, apart from a
        // compact workspace's blend over the first image's, which are built whole for that
        // reason.
        if (!context.reuseInputs || i > 0)
          CUDA_CHECK(cudaMemsetAsync(context.d_gauss[i][lvl], 0, sizeImg, stream));
      }
      if (context.reuseInputs) {
        for (int i = 0; i < N_IMAGES; ++i)
          context.d_lap[i][lvl] = context.d_gauss[i][lvl];
        context.d_blend[lvl] = context.d_gauss[0][lvl];
        context.d_reconstruct[lvl] = context.d_blend[lvl];
      } else if (lvl == context.numLevels - 1) {
        // The coarsest level is reconstructed where it is blended.
        context.d_reconstruct[lvl] = context.d_blend[lvl];
      }
    }

    // A compact workspace blends and reconstructs in place over the first image's levels, so
    // those are rebuilt whole whatever the caller knows about the image. The other images' only
    // ever hold their Gaussians, in either workspace.
    const ImageExtent whole{0, 0, context.imageWidth, context.imageHeight};
    for (int i = 0; i < N_IMAGES; ++i) {
      std::vector<ImageExtent>& extents = context.levelExtents[i];
      extents.resize(context.numLevels);
      const bool scratch = context.reuseInputs && i == 0;
      extents[0] = scratch ? whole : clip_extent(context.imageExtents[i], context.imageWidth, context.imageHeight);
      for (int lvl = 1; lvl < context.numLevels; ++lvl)
        extents[lvl] = halve_extent(extents[lvl - 1]);
    }
  }

  // The table of every level's image pointers; see d_levelPtrs. Level 0 is the caller's images,
  // which this API lets it change from one call to the next, so that row is uploaded again when
  // they do. A stitcher passes the same ones every frame and uploads nothing after the first.
  {
    const size_t rowBytes = N_IMAGES * sizeof(T*);
    size_t uploadBytes = 0;
    if (!context.initialized) {
      context.h_levelPtrs.resize(static_cast<size_t>(context.numLevels) * N_IMAGES);
      for (int lvl = 0; lvl < context.numLevels; ++lvl) {
        for (int i = 0; i < N_IMAGES; ++i)
          context.h_levelPtrs[lvl * N_IMAGES + i] = context.d_gauss[i][lvl];
      }
      uploadBytes = context.numLevels * rowBytes;
    } else {
      for (int i = 0; i < N_IMAGES; ++i) {
        if (context.h_levelPtrs[i] != context.d_gauss[i][0]) {
          context.h_levelPtrs[i] = context.d_gauss[i][0];
          uploadBytes = rowBytes;
        }
      }
    }
    if (uploadBytes) {
      const cudaError_t uploaded =
          cudaMemcpyAsync(context.d_levelPtrs, context.h_levelPtrs.data(), uploadBytes, cudaMemcpyHostToDevice, stream);
      if (uploaded != cudaSuccess) {
        // The host copy is the only record of what the device table holds, and its level-0 row
        // now names pointers that never got there. Forgetting them makes the next call upload
        // the row again whatever it is passed. The mask is in the same position: its pointer is
        // bound and its levels are not built yet, so it is forgotten too and the next call
        // builds them.
        std::fill_n(context.h_levelPtrs.begin(), N_IMAGES, nullptr);
        context.d_maskPyr[0] = nullptr;
        return uploaded;
      }
    }
  }
  const auto levelPtrs = [&context](int lvl) { return context.d_levelPtrs + lvl * N_IMAGES; };

  const int batchSize = context.batchSize;
  dim3 block(32, 4);

  if (rebuildMaskPyramid) {
    for (int lvl = 0; lvl < context.numLevels - 1; ++lvl) {
      const int inW = context.widths[lvl];
      const int inH = context.heights[lvl];
      const int outW = context.widths[lvl + 1];
      const int outH = context.heights[lvl + 1];
      dim3 gridMask((outW + block.x - 1) / block.x, (outH + block.y - 1) / block.y);
      FusedBatchedDownsampleMaskN<T, N_IMAGES>
          <<<gridMask, block, 0, stream>>>(context.d_maskPyr[lvl], inW, inH, context.d_maskPyr[lvl + 1], outW, outH);
      CUDA_CHECK(cudaGetLastError());
    }
  }

  // 3) Build Gaussian pyramids
  for (int lvl = 0; lvl < context.numLevels - 1; ++lvl) {
    int inW = context.widths[lvl], inH = context.heights[lvl];
    int outW = context.widths[lvl + 1], outH = context.heights[lvl + 1];
    dim3 gridImg((outW + block.x - 1) / block.x, (outH + block.y - 1) / block.y, batchSize);

    // call downsample
    LevelExtents<N_IMAGES> extents;
    for (int i = 0; i < N_IMAGES; ++i)
      extents.of[i] = context.levelExtents[i][lvl + 1];
    // Level 1 of cameras that are remapped as they are read comes straight from their frames.
    if constexpr (kGathers) {
      if (lvl == 0) {
        using T_in = typename RemapPixelOf<IMAGES>::type;
        FusedBatchedDownsampleRemappedKernelN<T, F_T, N_IMAGES, CHANNELS, T_in>
            <<<gridImg, block, 0, stream>>>(images, inW, inH, levelPtrs(1), outW, outH, batchSize, extents);
        CUDA_CHECK(cudaGetLastError());
        continue;
      }
    }
    FusedBatchedDownsampleKernelN<T, F_T, N_IMAGES, CHANNELS>
        <<<gridImg, block, 0, stream>>>(levelPtrs(lvl), inW, inH, levelPtrs(lvl + 1), outW, outH, batchSize, extents);
    CUDA_CHECK(cudaGetLastError());
  }

  const int last = context.numLevels - 1;

  // 4) Fused Laplacian + blend for levels [0, last).
  //
  // The Laplacian pyramids are never materialized: each contributor's Laplacian pixel is produced
  // in registers inside the blend. That removes one full-size write and one full-size read per
  // contributor per level, which is the dominant cost of this path.
  //
  // Ascending level order is required (and was already required by the split kernels in compact
  // mode): level lvl reads Gaussian level lvl+1 as its upsample taps, and in compact mode level
  // lvl+1's own output aliases that buffer.
  //
  // A standard workspace skips this loop entirely and folds the blend into the reconstruction in
  // step 6, because there the reconstruction has its own buffers and the bottom-up order is safe.
  for (int lvl = 0; context.reuseInputs && lvl < last; ++lvl) {
    int wH = context.widths[lvl], hH = context.heights[lvl];
    int wL = context.widths[lvl + 1], hL = context.heights[lvl + 1];
    dim3 gridLap((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, batchSize);

    if constexpr (kGathers) {
      if (lvl == 0) {
        using T_in = typename RemapPixelOf<IMAGES>::type;
        FusedBatchedLaplacianBlendRemappedKernelN<T, F_T, N_IMAGES, CHANNELS, T_in><<<gridLap, block, 0, stream>>>(
            images, wH, hH, levelPtrs(1), wL, hL, context.d_maskPyr[0], d_loneTaps, context.d_blend[0], batchSize);
        CUDA_CHECK(cudaGetLastError());
        continue;
      }
    }
    FusedBatchedLaplacianBlendKernelN<T, F_T, N_IMAGES, CHANNELS><<<gridLap, block, 0, stream>>>(
        levelPtrs(lvl), wH, hH, levelPtrs(lvl + 1), wL, hL, context.d_maskPyr[lvl], context.d_blend[lvl], batchSize);
    CUDA_CHECK(cudaGetLastError());
  }

  // 5) Last level: its Laplacian is the Gaussian itself, so the plain blend reads the Gaussian
  // directly and the level-`last` Laplacian copies are gone. This must be issued *after* the
  // fused loop: in compact mode it writes d_gauss[0][last], which the lvl == last-1 fused launch
  // reads as its upsample taps.
  //
  // The result is the reconstruction of this level, so step 6 reads it where the blend put it.
  // With a single level there is nothing to reconstruct and the blend writes the output.
  {
    int w = context.widths[last], h = context.heights[last];
    dim3 gridBlend((w + block.x - 1) / block.x, (h + block.y - 1) / block.y, batchSize);

    if (last == 0) {
      if constexpr (kGathers) {
        // One level is the single-pass blend; see cudaBatchedAlphaBlendRemappedN().
        BatchedBlendKernelN<T, F_T, N_IMAGES, CHANNELS, OUT, IMAGES>
            <<<gridBlend, block, 0, stream>>>(images, context.d_maskPyr[0], d_output, w, h, batchSize, d_loneTaps);
      } else {
        BatchedBlendKernelN<T, F_T, N_IMAGES, CHANNELS, OUT>
            <<<gridBlend, block, 0, stream>>>(levelPtrs(last), context.d_maskPyr[last], d_output, w, h, batchSize);
      }
    } else {
      BatchedBlendKernelN<T, F_T, N_IMAGES, CHANNELS><<<gridBlend, block, 0, stream>>>(
          levelPtrs(last), context.d_maskPyr[last], context.d_blend[last], w, h, batchSize);
    }
    CUDA_CHECK(cudaGetLastError());
  }

  // 6) Reconstruct bottom-up (single blended pyramid): down to level 1 in the context's own
  // buffers, and from there into the output.
  const T* low = last == 0 ? nullptr : context.d_blend[last];
  for (int lvl = last - 1; lvl >= 0; --lvl) {
    int wH = context.widths[lvl], hH = context.heights[lvl];
    int wL = context.widths[lvl + 1], hL = context.heights[lvl + 1];
    dim3 gridRecon((wH + block.x - 1) / block.x, (hH + block.y - 1) / block.y, batchSize);

#define LAUNCH_RECONSTRUCT_N(OUT_, output_)                                                                          \
  if (context.reuseInputs) {                                                                                         \
    BatchedReconstructKernel1<T, F_T, CHANNELS, OUT_>                                                                \
        <<<gridRecon, block, 0, stream>>>(low, wL, hL, context.d_blend[lvl], wH, hH, output_, batchSize);            \
  } else {                                                                                                           \
    FusedBatchedLaplacianBlendReconstructKernelN<T, F_T, N_IMAGES, CHANNELS, OUT_><<<gridRecon, block, 0, stream>>>( \
        levelPtrs(lvl), wH, hH, levelPtrs(lvl + 1), wL, hL, context.d_maskPyr[lvl], low, output_, batchSize);        \
  }
    if (lvl > 0) {
      LAUNCH_RECONSTRUCT_N(T*, context.d_reconstruct[lvl]);
      low = context.d_reconstruct[lvl];
    } else if constexpr (kGathers) {
      // A compact workspace has level 0 blended in d_blend[0] by now, whichever way it was read.
      if (context.reuseInputs) {
        BatchedReconstructKernel1<T, F_T, CHANNELS, OUT>
            <<<gridRecon, block, 0, stream>>>(low, wL, hL, context.d_blend[0], wH, hH, d_output, batchSize);
      } else {
        using T_in = typename RemapPixelOf<IMAGES>::type;
        FusedBatchedLaplacianBlendReconstructRemappedKernelN<T, F_T, N_IMAGES, CHANNELS, OUT, T_in>
            <<<gridRecon, block, 0, stream>>>(
                images, wH, hH, levelPtrs(1), wL, hL, context.d_maskPyr[0], d_loneTaps, low, d_output, batchSize);
      }
    } else {
      LAUNCH_RECONSTRUCT_N(OUT, d_output);
    }
#undef LAUNCH_RECONSTRUCT_N
    CUDA_CHECK(cudaGetLastError());
  }

  context.initialized = true;
  return cudaSuccess;
}

template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedLaplacianBlendWithContextN(
    const std::vector<const T*>& d_imagePtrs,
    const T* d_mask,
    T* d_output,
    CudaBatchLaplacianBlendContextN<T, N_IMAGES>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  // The last kernel stores through this pointer, and a store that faults on the device comes
  // back, if at all, from some later call.
  if (!d_output)
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context_n<T, F_T, N_IMAGES, CHANNELS, T*>(
      d_imagePtrs, nullptr, nullptr, d_mask, d_output, context, stream, cacheMaskPyramid);
}

template <typename T, typename T_out, typename F_T, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedLaplacianBlendToCanvasN(
    const std::vector<const T*>& d_imagePtrs,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContextN<T, N_IMAGES>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  if (!canvas_fits(canvas, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context_n<T, F_T, N_IMAGES, CHANNELS, CudaSurface<T_out>>(
      d_imagePtrs, nullptr, nullptr, d_mask, canvas, context, stream, cacheMaskPyramid);
}

// -----------------------------------------------------------------------------
// The Laplacian blend over cameras that are remapped as they are read; see
// laplacian_blend_with_context_n().
// -----------------------------------------------------------------------------
template <typename T_in, typename T_compute, int N_IMAGES, typename F_T>
cudaError_t cudaBatchedLaplacianBlendRemappedN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    BaseScalar_t<T_compute>* d_output,
    CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, N_IMAGES>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!d_mask || !d_output)
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context_n<T, F_T, N_IMAGES, kChannels, T*, RemapSources<T_in, N_IMAGES>>(
      images, d_scratch, d_loneTaps, d_mask, d_output, context, stream, cacheMaskPyramid);
}

template <typename T_in, typename T_compute, typename T_out, int N_IMAGES, typename F_T>
cudaError_t cudaBatchedLaplacianBlendRemappedToCanvasN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, N_IMAGES>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!d_mask)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context_n<T, F_T, N_IMAGES, kChannels, CudaSurface<T_out>, RemapSources<T_in, N_IMAGES>>(
      images, d_scratch, d_loneTaps, d_mask, canvas, context, stream, cacheMaskPyramid);
}

#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, N_IMAGES)                    \
  template cudaError_t cudaBatchedLaplacianBlendRemappedN<T_in, T_compute, N_IMAGES, float>( \
      const RemapSources<T_in, N_IMAGES>&,                                                   \
      const BaseScalar_t<T_compute>*,                                                        \
      const int*,                                                                            \
      BaseScalar_t<T_compute>*,                                                              \
      BaseScalar_t<T_compute>*,                                                              \
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, N_IMAGES>&,                   \
      cudaStream_t,                                                                          \
      bool);
#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, N_IMAGES)                          \
  template cudaError_t cudaBatchedLaplacianBlendRemappedToCanvasN<T_in, T_compute, uchar4, N_IMAGES, float>( \
      const RemapSources<T_in, N_IMAGES>&,                                                                   \
      const BaseScalar_t<T_compute>*,                                                                        \
      const int*,                                                                                            \
      BaseScalar_t<T_compute>*,                                                                              \
      const CudaSurface<uchar4>&,                                                                            \
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, N_IMAGES>&,                                   \
      cudaStream_t,                                                                                          \
      bool);

#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N_ALL(T_in, T_compute) \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, 2)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, 3)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, 4)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, 5)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, 6)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, 7)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N(T_in, T_compute, 8)
#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N_ALL(T_in, T_compute) \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 2)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 3)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 4)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 5)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 6)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 7)        \
  INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 8)

CUPANO_REMAPPED_ALPHA_PAIRS(INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N_ALL)
CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS(INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N_ALL)

#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N_ALL
#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N_ALL
#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS_N
#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_N

// -----------------------------------------------------------------------------
// Explicit instantiations for float, N_IMAGES=3, CHANNELS=4 (as example)
// -----------------------------------------------------------------------------
template cudaError_t cudaBatchedLaplacianBlendN<float, float, 3, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    int,
    int,
    int,
    int,
    cudaStream_t);

#define INSTANTIATE_HALF_BLEND_N(N_IMAGES, CHANNELS)                                  \
  template cudaError_t cudaBatchedLaplacianBlendN<__half, float, N_IMAGES, CHANNELS>( \
      const std::vector<const __half*>&, const __half*, __half*, int, int, int, int, cudaStream_t);

INSTANTIATE_HALF_BLEND_N(2, 3)
INSTANTIATE_HALF_BLEND_N(3, 3)
INSTANTIATE_HALF_BLEND_N(4, 3)
INSTANTIATE_HALF_BLEND_N(5, 3)
INSTANTIATE_HALF_BLEND_N(6, 3)
INSTANTIATE_HALF_BLEND_N(7, 3)
INSTANTIATE_HALF_BLEND_N(8, 3)
INSTANTIATE_HALF_BLEND_N(2, 4)
INSTANTIATE_HALF_BLEND_N(3, 4)
INSTANTIATE_HALF_BLEND_N(4, 4)
INSTANTIATE_HALF_BLEND_N(5, 4)
INSTANTIATE_HALF_BLEND_N(6, 4)
INSTANTIATE_HALF_BLEND_N(7, 4)
INSTANTIATE_HALF_BLEND_N(8, 4)

#undef INSTANTIATE_HALF_BLEND_N

// -----------------------------------------------------------------------------
// Single-pass alpha composite: level 0 of the Laplacian blend, without the pyramid.
// -----------------------------------------------------------------------------
template <typename T, typename F_T, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedAlphaBlendN(
    const T* const* d_imagePtrs,
    const T* d_mask,
    T* d_output,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  if (!d_imagePtrs || !d_mask || !d_output)
    return cudaErrorInvalidValue;
  if (imageWidth <= 0 || imageHeight <= 0 || batchSize <= 0)
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernelN<T, F_T, N_IMAGES, CHANNELS>
      <<<grid, block, 0, stream>>>(d_imagePtrs, d_mask, d_output, imageWidth, imageHeight, batchSize);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_ALPHA_BLEND_N(SCALAR, N_IMAGES, CHANNELS)                     \
  template cudaError_t cudaBatchedAlphaBlendN<SCALAR, float, N_IMAGES, CHANNELS>( \
      const SCALAR* const*, const SCALAR*, SCALAR*, int, int, int, cudaStream_t);

#define INSTANTIATE_ALPHA_BLEND_N_ALL(N_IMAGES)  \
  INSTANTIATE_ALPHA_BLEND_N(float, N_IMAGES, 3)  \
  INSTANTIATE_ALPHA_BLEND_N(float, N_IMAGES, 4)  \
  INSTANTIATE_ALPHA_BLEND_N(__half, N_IMAGES, 3) \
  INSTANTIATE_ALPHA_BLEND_N(__half, N_IMAGES, 4)

INSTANTIATE_ALPHA_BLEND_N_ALL(2)
INSTANTIATE_ALPHA_BLEND_N_ALL(3)
INSTANTIATE_ALPHA_BLEND_N_ALL(4)
INSTANTIATE_ALPHA_BLEND_N_ALL(5)
INSTANTIATE_ALPHA_BLEND_N_ALL(6)
INSTANTIATE_ALPHA_BLEND_N_ALL(7)
INSTANTIATE_ALPHA_BLEND_N_ALL(8)

#undef INSTANTIATE_ALPHA_BLEND_N_ALL
#undef INSTANTIATE_ALPHA_BLEND_N

template <typename T, typename T_out, typename F_T, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedAlphaBlendToCanvasN(
    const T* const* d_imagePtrs,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  if (!d_imagePtrs || !d_mask || batchSize <= 0)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, imageWidth, imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernelN<T, F_T, N_IMAGES, CHANNELS, CudaSurface<T_out>>
      <<<grid, block, 0, stream>>>(d_imagePtrs, d_mask, canvas, imageWidth, imageHeight, batchSize);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

// The canvas entry points: N in [2..8], three and four channels, float and half into uchar4.
#define INSTANTIATE_BLEND_TO_CANVAS_N(SCALAR, N_IMAGES, CHANNELS)                                     \
  template cudaError_t cudaBatchedLaplacianBlendToCanvasN<SCALAR, uchar4, float, N_IMAGES, CHANNELS>( \
      const std::vector<const SCALAR*>&,                                                              \
      const SCALAR*,                                                                                  \
      const CudaSurface<uchar4>&,                                                                     \
      CudaBatchLaplacianBlendContextN<SCALAR, N_IMAGES>&,                                             \
      cudaStream_t,                                                                                   \
      bool);                                                                                          \
  template cudaError_t cudaBatchedAlphaBlendToCanvasN<SCALAR, uchar4, float, N_IMAGES, CHANNELS>(     \
      const SCALAR* const*, const SCALAR*, const CudaSurface<uchar4>&, int, int, int, cudaStream_t);

#define INSTANTIATE_BLEND_TO_CANVAS_N_ALL(N_IMAGES)  \
  INSTANTIATE_BLEND_TO_CANVAS_N(float, N_IMAGES, 3)  \
  INSTANTIATE_BLEND_TO_CANVAS_N(float, N_IMAGES, 4)  \
  INSTANTIATE_BLEND_TO_CANVAS_N(__half, N_IMAGES, 3) \
  INSTANTIATE_BLEND_TO_CANVAS_N(__half, N_IMAGES, 4)

INSTANTIATE_BLEND_TO_CANVAS_N_ALL(2)
INSTANTIATE_BLEND_TO_CANVAS_N_ALL(3)
INSTANTIATE_BLEND_TO_CANVAS_N_ALL(4)
INSTANTIATE_BLEND_TO_CANVAS_N_ALL(5)
INSTANTIATE_BLEND_TO_CANVAS_N_ALL(6)
INSTANTIATE_BLEND_TO_CANVAS_N_ALL(7)
INSTANTIATE_BLEND_TO_CANVAS_N_ALL(8)

#undef INSTANTIATE_BLEND_TO_CANVAS_N_ALL
#undef INSTANTIATE_BLEND_TO_CANVAS_N

// -----------------------------------------------------------------------------
// The alpha composite over cameras that are remapped as they are read; see remapped_pixel().
// -----------------------------------------------------------------------------
template <typename T_in, typename T_compute, int N_IMAGES, typename F_T>
cudaError_t cudaBatchedAlphaBlendRemappedN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_output,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!remap_sources_are_valid(images) || !d_mask || !d_loneTaps || !d_output)
    return cudaErrorInvalidValue;
  if (imageWidth <= 0 || imageHeight <= 0 || batchSize <= 0)
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernelN<T, F_T, N_IMAGES, kChannels, T*, RemapSources<T_in, N_IMAGES>>
      <<<grid, block, 0, stream>>>(images, d_mask, d_output, imageWidth, imageHeight, batchSize, d_loneTaps);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

template <typename T_in, typename T_compute, typename T_out, int N_IMAGES, typename F_T>
cudaError_t cudaBatchedAlphaBlendRemappedToCanvasN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!remap_sources_are_valid(images) || !d_mask || !d_loneTaps || batchSize <= 0)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, imageWidth, imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernelN<T, F_T, N_IMAGES, kChannels, CudaSurface<T_out>, RemapSources<T_in, N_IMAGES>>
      <<<grid, block, 0, stream>>>(images, d_mask, canvas, imageWidth, imageHeight, batchSize, d_loneTaps);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, N_IMAGES)                    \
  template cudaError_t cudaBatchedAlphaBlendRemappedN<T_in, T_compute, N_IMAGES, float>( \
      const RemapSources<T_in, N_IMAGES>&,                                               \
      const BaseScalar_t<T_compute>*,                                                    \
      const int*,                                                                        \
      BaseScalar_t<T_compute>*,                                                          \
      int,                                                                               \
      int,                                                                               \
      int,                                                                               \
      cudaStream_t);
#define INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, N_IMAGES)                          \
  template cudaError_t cudaBatchedAlphaBlendRemappedToCanvasN<T_in, T_compute, uchar4, N_IMAGES, float>( \
      const RemapSources<T_in, N_IMAGES>&,                                                               \
      const BaseScalar_t<T_compute>*,                                                                    \
      const int*,                                                                                        \
      const CudaSurface<uchar4>&,                                                                        \
      int,                                                                                               \
      int,                                                                                               \
      int,                                                                                               \
      cudaStream_t);

#define INSTANTIATE_ALPHA_BLEND_REMAPPED_N_ALL(T_in, T_compute) \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, 2)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, 3)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, 4)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, 5)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, 6)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, 7)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_N(T_in, T_compute, 8)
#define INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N_ALL(T_in, T_compute) \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 2)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 3)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 4)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 5)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 6)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 7)        \
  INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N(T_in, T_compute, 8)

CUPANO_REMAPPED_ALPHA_PAIRS(INSTANTIATE_ALPHA_BLEND_REMAPPED_N_ALL)
CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS(INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N_ALL)

#undef INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N_ALL
#undef INSTANTIATE_ALPHA_BLEND_REMAPPED_N_ALL
#undef INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS_N
#undef INSTANTIATE_ALPHA_BLEND_REMAPPED_N

// Explicit instantiations for common pixel types and N in [2..8]
// float3 (3 channels)
// Base scalar float (mask and image buffers are passed as scalar arrays)
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 2, 3>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 2>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 3, 3>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 3>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 4, 3>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 4>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 5, 3>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 5>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 6, 3>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 6>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 7, 3>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 7>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 8, 3>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 8>&,
    cudaStream_t,
    bool);

template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 2, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 2>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 3, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 3>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 4, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 4>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 5, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 5>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 6, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 6>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 7, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 7>&,
    cudaStream_t,
    bool);
template cudaError_t cudaBatchedLaplacianBlendWithContextN<float, float, 8, 4>(
    const std::vector<const float*>&,
    const float*,
    float*,
    CudaBatchLaplacianBlendContextN<float, 8>&,
    cudaStream_t,
    bool);

#define INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(N_IMAGES, CHANNELS)                                \
  template cudaError_t cudaBatchedLaplacianBlendWithContextN<__half, float, N_IMAGES, CHANNELS>( \
      const std::vector<const __half*>&,                                                         \
      const __half*,                                                                             \
      __half*,                                                                                   \
      CudaBatchLaplacianBlendContextN<__half, N_IMAGES>&,                                        \
      cudaStream_t,                                                                              \
      bool);

INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(2, 3)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(3, 3)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(4, 3)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(5, 3)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(6, 3)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(7, 3)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(8, 3)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(2, 4)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(3, 4)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(4, 4)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(5, 4)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(6, 4)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(7, 4)
INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT(8, 4)

#undef INSTANTIATE_HALF_BLEND_N_WITH_CONTEXT
