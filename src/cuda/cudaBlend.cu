#include "pthread_clock_compat.h"

#include "cudaBlend.h"
#include "cudaUtils.cuh"

#include <cupano/gpu/gpu_runtime.h>

#include <device_launch_parameters.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

// Keep the device-side diagnostic enabled in every build so unexpected alpha values remain
// visible in production. The call site has a measurable kernel cost, but losing this diagnostic
// would make corrupt alpha values substantially harder to identify.
#define PRINT_STRANGE_ALPHAS

// NOTE: EXTRA_ALPHA_CHECKS is deliberately *not* guarded by NDEBUG. Despite the name it is not
// a diagnostic - it selects the alpha-aware kernel variants that exclude fully transparent
// source pixels from the 2x2 downsample average and from the bilinear upsample weights.
// Turning it off changes blended pixel output (transparent canvas bleeds across the seam), so
// it must stay identical between debug and release. The three-image and N-image paths
// (`cudaBlend3.cu`, `cudaBlendN.cu`) implement the same alpha handling unconditionally, with no
// macro at all.
#define EXTRA_ALPHA_CHECKS

using namespace hm::cupano::cuda;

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

// =============================================================================
// Templated CUDA Kernels for Batched Laplacian Blending (now with a "channels" parameter)
// =============================================================================

// -----------------------------------------------------------------------------
// Fused downsample kernel for two images.
// "channels" is either 3 (RGB) or 4 (RGBA). Each output pixel is computed by averaging a 2x2 block.
// CHANNELS is a template parameter rather than a kernel argument so the per-channel loops unroll
// and the whole pixel moves in one access through Pixel<T, CHANNELS>. The values read, the
// arithmetic and the order it is accumulated in are unchanged, so output is bit-identical.
#ifdef EXTRA_ALPHA_CHECKS
// One image's share of FusedBatchedDownsampleKernel: the average of the 2x2 block at (inX, inY).
// If CHANNELS==4, any pixel with alpha==0 is omitted from the average. Alpha is max-pooled.
// `pixel_at(ix, iy)` is the image: a load from a flat buffer, or a camera read through its maps.
template <typename T, typename F_T, int CHANNELS, typename PixelAt>
__device__ __forceinline__ Pixel<T, CHANNELS> downsample_pixel(
    const PixelAt& pixel_at,
    int inWidth,
    int inHeight,
    int inX,
    int inY) {
  constexpr int sumCh = CHANNELS < 3 ? CHANNELS : 3;

  F_T sums[3] = {0};
  int count = 0;
  // max-pooled alpha
  T alpha = 0;

  // loop over the 2x2 block
#pragma unroll
  for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
    for (int dx = 0; dx < 2; ++dx) {
      int ix = inX + dx, iy = inY + dy;
      if (ix >= inWidth || iy >= inHeight)
        continue;

      const Pixel<T, CHANNELS> p = pixel_at(ix, iy);

      bool keep = true;
      if constexpr (CHANNELS == 4) {
        T a = p[3];
        alpha = max_of(alpha, a);
        keep = !is_zero(a);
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
  // RGB averages (or zero if no contributors)
#pragma unroll
  for (int c = 0; c < sumCh; ++c)
    out[c] = count > 0 ? static_cast<T>(sums[c] / count) : T(0);

  // alpha as max-pooled
  if constexpr (CHANNELS == 4)
    out[3] = alpha;
  return out;
}

// Fused downsample kernel for TWO images (RGB or RGBA).
// Each output pixel is the average of a 2x2 block in each input; see downsample_pixel().
//
// `extent1` and `extent2` are where each *output* can be non-zero, and a pixel outside one is
// neither computed nor stored for that image: its block is all zeros, which average to the zero
// the level buffer already holds there. See CudaBatchLaplacianBlendContext::imageExtents. The
// two images are done one after the other rather than tap by tap, which is the same arithmetic
// in the same order for each of them.
template <typename T, typename F_T, int CHANNELS>
__global__ void FusedBatchedDownsampleKernel(
    const T* __restrict__ input1,
    const T* __restrict__ input2,
    int inWidth,
    int inHeight,
    T* __restrict__ output1,
    T* __restrict__ output2,
    int outWidth,
    int outHeight,
    int batchSize,
    ImageExtent extent1,
    ImageExtent extent2) {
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

  // max-pooled alpha of each image, zero where the image has nothing here
  T alpha1 = 0, alpha2 = 0;

  if (extent_contains(extent1, x, y)) {
    const T* in1 = input1 + b * inImageSize;
    const Pixel<T, CHANNELS> o1 = downsample_pixel<T, F_T, CHANNELS>(
        [&](int ix, int iy) { return load_pixel<T, CHANNELS>(in1 + (iy * inWidth + ix) * CHANNELS); },
        inWidth,
        inHeight,
        x * 2,
        y * 2);
    store_pixel<T, CHANNELS>(output1 + b * outImageSize + outIdx, o1);
    if constexpr (CHANNELS == 4)
      alpha1 = o1[3];
  }
  if (extent_contains(extent2, x, y)) {
    const T* in2 = input2 + b * inImageSize;
    const Pixel<T, CHANNELS> o2 = downsample_pixel<T, F_T, CHANNELS>(
        [&](int ix, int iy) { return load_pixel<T, CHANNELS>(in2 + (iy * inWidth + ix) * CHANNELS); },
        inWidth,
        inHeight,
        x * 2,
        y * 2);
    store_pixel<T, CHANNELS>(output2 + b * outImageSize + outIdx, o2);
    if constexpr (CHANNELS == 4)
      alpha2 = o2[3];
  }

#ifdef PRINT_STRANGE_ALPHAS
  // stupid overload issues
  if constexpr (!std::is_same<T, __half>::value) {
    if ((alpha1 != T_CONST(0) && alpha1 != T_CONST(255)) || (alpha2 != T_CONST(0) && alpha2 != T_CONST(255))) {
      printf("FusedBatchedDownsampleKernel(): Strange alphas %f and %f\n", (float)alpha1, (float)alpha2);
    }
  }
#endif
}

// FusedBatchedDownsampleKernel for the first level of two cameras that are remapped as they are
// read (RemapSource): each 2x2 block is gathered through its camera's maps, so level 1 is built
// from the frames and the full-resolution remapped images are never stored. remapped_pixel()
// returns what the remap would have left in the buffer the other kernel reads, so the averages
// are the same bits.
template <typename T, typename F_T, int CHANNELS, typename T_in>
__global__ void FusedBatchedDownsampleRemappedKernel(
    const RemapSource<T_in> image1,
    const RemapSource<T_in> image2,
    int inWidth,
    int inHeight,
    T* __restrict__ output1,
    T* __restrict__ output2,
    int outWidth,
    int outHeight,
    int batchSize,
    ImageExtent extent1,
    ImageExtent extent2) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outWidth || y >= outHeight)
    return;

  const int outImageSize = outWidth * outHeight * CHANNELS;
  const int outIdx = (y * outWidth + x) * CHANNELS;

  // max-pooled alpha of each image, zero where the image has nothing here
  T alpha1 = 0, alpha2 = 0;

  if (extent_contains(extent1, x, y)) {
    const Pixel<T, CHANNELS> o1 = downsample_pixel<T, F_T, CHANNELS>(
        [&](int ix, int iy) { return remapped_pixel<T, CHANNELS>(image1, b, ix, iy); },
        inWidth,
        inHeight,
        x * 2,
        y * 2);
    store_pixel<T, CHANNELS>(output1 + b * outImageSize + outIdx, o1);
    if constexpr (CHANNELS == 4)
      alpha1 = o1[3];
  }
  if (extent_contains(extent2, x, y)) {
    const Pixel<T, CHANNELS> o2 = downsample_pixel<T, F_T, CHANNELS>(
        [&](int ix, int iy) { return remapped_pixel<T, CHANNELS>(image2, b, ix, iy); },
        inWidth,
        inHeight,
        x * 2,
        y * 2);
    store_pixel<T, CHANNELS>(output2 + b * outImageSize + outIdx, o2);
    if constexpr (CHANNELS == 4)
      alpha2 = o2[3];
  }

#ifdef PRINT_STRANGE_ALPHAS
  // The check the flat kernel makes, so the diagnostic does not go quiet on this route.
  if constexpr (!std::is_same<T, __half>::value) {
    if ((alpha1 != T_CONST(0) && alpha1 != T_CONST(255)) || (alpha2 != T_CONST(0) && alpha2 != T_CONST(255))) {
      printf("FusedBatchedDownsampleRemappedKernel(): Strange alphas %f and %f\n", (float)alpha1, (float)alpha2);
    }
  }
#endif
}
#else
// Takes the extents for the signature's sake and averages everywhere, which is always right.
template <typename T, typename F_T, int CHANNELS>
__global__ void FusedBatchedDownsampleKernel(
    const T* __restrict__ input1,
    const T* __restrict__ input2,
    int inWidth,
    int inHeight,
    T* __restrict__ output1,
    T* __restrict__ output2,
    int outWidth,
    int outHeight,
    int batchSize,
    ImageExtent,
    ImageExtent) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outWidth || y >= outHeight)
    return;

  int inImageSize = inWidth * inHeight * CHANNELS;
  int outImageSize = outWidth * outHeight * CHANNELS;
  const T* inImage1 = input1 + b * inImageSize;
  const T* inImage2 = input2 + b * inImageSize;
  T* outImage1 = output1 + b * outImageSize;
  T* outImage2 = output2 + b * outImageSize;

  int inX = x * 2;
  int inY = y * 2;
  static_assert(CHANNELS <= 4);
  F_T sums1[3] = {0, 0, 0};
  F_T sums2[3] = {0, 0, 0};
  T alpha1 = 0;
  T alpha2 = 0;
  constexpr int sum_channels = CHANNELS < 3 ? CHANNELS : 3;
  int count = 0;
  for (int dy = 0; dy < 2; dy++) {
    for (int dx = 0; dx < 2; dx++) {
      int ix = inX + dx;
      int iy = inY + dy;
      if (ix < inWidth && iy < inHeight) {
        int idx = (iy * inWidth + ix) * CHANNELS;
        const Pixel<T, CHANNELS> p1 = load_pixel<T, CHANNELS>(inImage1 + idx);
        const Pixel<T, CHANNELS> p2 = load_pixel<T, CHANNELS>(inImage2 + idx);
        for (int c = 0; c < sum_channels; c++) {
          sums1[c] += static_cast<F_T>(p1[c]);
          sums2[c] += static_cast<F_T>(p2[c]);
        }
        if constexpr (CHANNELS == 4) {
          alpha1 = std::max(alpha1, p1[3]);
          alpha2 = std::max(alpha2, p2[3]);
        }
        count++;
      }
    }
  }
  int outIdx = (y * outWidth + x) * CHANNELS;
  Pixel<T, CHANNELS> o1;
  Pixel<T, CHANNELS> o2;
  for (int c = 0; c < sum_channels; c++) {
    o1[c] = static_cast<T>(sums1[c] / count);
    o2[c] = static_cast<T>(sums2[c] / count);
  }
  if constexpr (CHANNELS == 4) {
    o1[3] = alpha1;
    o2[3] = alpha2;
  }
  store_pixel<T, CHANNELS>(outImage1 + outIdx, o1);
  store_pixel<T, CHANNELS>(outImage2 + outIdx, o2);
#ifdef PRINT_STRANGE_ALPHAS
  if ((alpha1 != T_CONST(0) && alpha1 != T_CONST(255)) || (alpha2 != T_CONST(0) && alpha2 != T_CONST(255))) {
    printf("FusedBatchedDownsampleKernel(): Strange alphas %f and %f\n", (float)alpha1, (float)alpha2);
  }
#endif
}
#endif
// -----------------------------------------------------------------------------
// Batched downsample kernel for a single image (RGB or RGBA).
// template <typename T>
// __global__ void BatchedDownsampleKernel(
//     const T* __restrict__ input,
//     int inWidth,
//     int inHeight,
//     T* __restrict__ output,
//     int outWidth,
//     int outHeight,
//     int batchSize,
//     int channels) {
//   int b = blockIdx.z;
//   if (b >= batchSize)
//     return;

//   int x = blockIdx.x * blockDim.x + threadIdx.x;
//   int y = blockIdx.y * blockDim.y + threadIdx.y;
//   if (x >= outWidth || y >= outHeight)
//     return;

//   int inImageSize = inWidth * inHeight * channels;
//   int outImageSize = outWidth * outHeight * channels;
//   const T* inImage = input + b * inImageSize;
//   T* outImage = output + b * outImageSize;

//   int inX = x * 2;
//   int inY = y * 2;
//   float sums[4] = {0, 0, 0, 0};
//   int count = 0;
//   for (int dy = 0; dy < 2; dy++) {
//     for (int dx = 0; dx < 2; dx++) {
//       int ix = inX + dx;
//       int iy = inY + dy;
//       if (ix < inWidth && iy < inHeight) {
//         int idx = (iy * inWidth + ix) * channels;
//         for (int c = 0; c < channels; c++) {
//           sums[c] += static_cast<float>(inImage[idx + c]);
//         }
//         count++;
//       }
//     }
//   }
//   int outIdx = (y * outWidth + x) * channels;
//   for (int c = 0; c < channels; c++) {
//     outImage[outIdx + c] = static_cast<T>(sums[c] / count);
//   }
// }

// -----------------------------------------------------------------------------
// Batched downsample kernel for a single-channel mask (unchanged).
template <typename T>
__global__ void BatchedDownsampleKernelMask(
    const T* __restrict__ input,
    int inWidth,
    int inHeight,
    T* __restrict__ output,
    int outWidth,
    int outHeight) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= outWidth || y >= outHeight)
    return;

  int inX = x * 2;
  int inY = y * 2;
  float sum = 0.0f;
  int count = 0;
  for (int dy = 0; dy < 2; dy++) {
    for (int dx = 0; dx < 2; dx++) {
      int ix = inX + dx;
      int iy = inY + dy;
      if (ix < inWidth && iy < inHeight) {
        sum += static_cast<float>(input[iy * inWidth + ix]);
        count++;
      }
    }
  }
  output[y * outWidth + x] = static_cast<T>(sum / count);
}

// -----------------------------------------------------------------------------
// Batched upsample kernel for images (RGB or RGBA) using bilinear interpolation.
// template <typename T, typename F_T>
// __global__ void BatchedUpsampleKernel(
//     const T* __restrict__ input,
//     int inWidth,
//     int inHeight,
//     T* __restrict__ output,
//     int outWidth,
//     int outHeight,
//     int batchSize,
//     int channels) {
//   int b = blockIdx.z;
//   if (b >= batchSize)
//     return;

//   int x = blockIdx.x * blockDim.x + threadIdx.x;
//   int y = blockIdx.y * blockDim.y + threadIdx.y;
//   if (x >= outWidth || y >= outHeight)
//     return;

//   int inImageSize = inWidth * inHeight * channels;
//   int outImageSize = outWidth * outHeight * channels;
//   const T* inImage = input + b * inImageSize;
//   T* outImage = output + b * outImageSize;

//   F_T gx = static_cast<F_T>(x) / 2.0f;
//   F_T gy = static_cast<F_T>(y) / 2.0f;
//   int gxi = floorf(gx);
//   int gyi = floorf(gy);
//   F_T dx = gx - gxi;
//   F_T dy = gy - gyi;
//   int gxi1 = min(gxi + 1, inWidth - 1);
//   int gyi1 = min(gyi + 1, inHeight - 1);

//   int idx00 = (gyi * inWidth + gxi) * channels;
//   int idx10 = (gyi * inWidth + gxi1) * channels;
//   int idx01 = (gyi1 * inWidth + gxi) * channels;
//   int idx11 = (gyi1 * inWidth + gxi1) * channels;

//   int idxOut = (y * outWidth + x) * channels;
//   for (int c = 0; c < channels; c++) {
//     F_T val00 = static_cast<F_T>(inImage[idx00 + c]);
//     F_T val10 = static_cast<F_T>(inImage[idx10 + c]);
//     F_T val01 = static_cast<F_T>(inImage[idx01 + c]);
//     F_T val11 = static_cast<F_T>(inImage[idx11 + c]);
//     F_T val0 = val00 * (1.0f - dx) + val10 * dx;
//     F_T val1 = val01 * (1.0f - dx) + val11 * dx;
//     F_T outVal = val0 * (1.0f - dy) + val1 * dy;
//     outImage[idxOut + c] = static_cast<T>(outVal);
//   }
// }

// -----------------------------------------------------------------------------
// Batched computation of the Laplacian.
// For each channel, compute Laplacian = gaussHigh - upsample(gaussLow).
// For RGBA images (channels==4), the alpha channel (c==3) is simply copied.
// One pixel of the Laplacian. Factored out of BatchedComputeLaplacianKernel so that the fused
// Laplacian+blend kernel below computes the identical value from the identical expression, rather
// than from a second copy that could drift. `highImage` and `lowImage` are already advanced to
// this thread's batch slice.
#ifdef EXTRA_ALPHA_CHECKS
// `high_pixel()` is the high-resolution pixel at (x, y): a load from a flat buffer for
// compute_laplacian_pixel() below, or one a kernel already holds because it gathered it through a
// camera's maps.
template <typename T, typename F_T, int CHANNELS, typename HighPixel>
__device__ __forceinline__ Pixel<T, CHANNELS> laplacian_pixel_from(
    const HighPixel& high_pixel,
    const T* lowImage,
    int lowWidth,
    int lowHeight,
    int x,
    int y) {
  constexpr int channels = CHANNELS;
  // Map (x,y) in high-res to a fractional coord in low-res. As in BatchedReconstructKernel,
  // x / 2.0f is exact in binary32, so floorf(gx) == (x >> 1) and gx - gxi == (x - 2 * gxi) * 0.5f
  // bit-for-bit; doing it in integer arithmetic drops the floorf() and the F2I/I2F round trips.
  const int gxi = x >> 1;
  const int gyi = y >> 1;
  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);
  const int gxi1 = min(gxi + 1, lowWidth - 1);
  const int gyi1 = min(gyi + 1, lowHeight - 1);

  // Loop-invariant across the channel loop: neighbour base offsets, bilinear weights, and the
  // per-neighbour alpha predicates, all previously written inside the loop.
  //
  // As in BatchedReconstructKernel, nvcc -O2 already hoisted the four alpha loads, so no global
  // traffic is saved. Unlike that kernel this one pays off in the generated code: hoisting lets
  // nvcc fully unroll the channels == 4 path, which measures as -26% dynamic instructions
  // (264.6 -> 195.4 per thread) and 48 -> 40 registers, i.e. 83.3% -> 100% theoretical occupancy
  // for the float and __half instantiations.
  const int base00 = (gyi * lowWidth + gxi) * channels;
  const int base10 = (gyi * lowWidth + gxi1) * channels;
  const int base01 = (gyi1 * lowWidth + gxi) * channels;
  const int base11 = (gyi1 * lowWidth + gxi1) * channels;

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
  if constexpr (channels == 4) {
    // alpha offset
    constexpr int aOff = 3;
    keep00 = !is_zero(p00[aOff]);
    keep10 = !is_zero(p10[aOff]);
    keep01 = !is_zero(p01[aOff]);
    keep11 = !is_zero(p11[aOff]);
  }
  // dx and dy are each 0 or 0.5, so the four weights are exact and, with every neighbour kept,
  // sum to exactly 1. Dividing by that returns the numerator unchanged, so the division is skipped
  // rather than approximated.
  const bool all_kept = keep00 && keep10 && keep01 && keep11;

  Pixel<T, CHANNELS> out;
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    if (channels == 4 && c == 3) {
      // alpha channel: just copy high-res alpha
      out[c] = pH[c];
    } else {
      // sample values
      F_T v00 = static_cast<F_T>(p00[c]);
      F_T v10 = static_cast<F_T>(p10[c]);
      F_T v01 = static_cast<F_T>(p01[c]);
      F_T v11 = static_cast<F_T>(p11[c]);

      F_T upVal;
      if constexpr (channels == 4) {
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
#else
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> compute_laplacian_pixel(
    const T* highImage,
    int highWidth,
    const T* lowImage,
    int lowWidth,
    int lowHeight,
    int x,
    int y) {
  constexpr int channels = CHANNELS;
  F_T gx = static_cast<F_T>(x) / 2.0f;
  F_T gy = static_cast<F_T>(y) / 2.0f;
  int gxi = floorf(gx);
  int gyi = floorf(gy);
  F_T dx = gx - static_cast<F_T>(gxi);
  F_T dy = gy - static_cast<F_T>(gyi);
  int gxi1 = min(gxi + 1, lowWidth - 1);
  int gyi1 = min(gyi + 1, lowHeight - 1);

  int idxHigh = (y * highWidth + x) * channels;
  Pixel<T, CHANNELS> out;
  for (int c = 0; c < channels; c++) {
    if (channels == 4 && c == 3) {
      // For the alpha channel, copy the high resolution value.
      out[c] = highImage[idxHigh + c];
    } else {
      int idx00 = (gyi * lowWidth + gxi) * channels + c;
      int idx10 = (gyi * lowWidth + gxi1) * channels + c;
      int idx01 = (gyi1 * lowWidth + gxi) * channels + c;
      int idx11 = (gyi1 * lowWidth + gxi1) * channels + c;
      const F_T F_ONE = static_cast<F_T>(1.0);
      F_T val00 = static_cast<F_T>(lowImage[idx00]);
      F_T val10 = static_cast<F_T>(lowImage[idx10]);
      F_T val01 = static_cast<F_T>(lowImage[idx01]);
      F_T val11 = static_cast<F_T>(lowImage[idx11]);
      F_T val0 = val00 * (F_ONE - dx) + val10 * dx;
      F_T val1 = val01 * (F_ONE - dx) + val11 * dx;
      F_T upVal = val0 * (F_ONE - dy) + val1 * dy;
      out[c] = static_cast<T>(static_cast<F_T>(highImage[idxHigh + c]) - upVal);
    }
  }
  return out;
}
#endif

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
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highWidth || y >= highHeight)
    return;

  const int highImageSize = highWidth * highHeight * channels;
  const int lowImageSize = lowWidth * lowHeight * channels;
  const Pixel<T, CHANNELS> out = compute_laplacian_pixel<T, F_T, CHANNELS>(
      gaussHigh + b * highImageSize, highWidth, gaussLow + b * lowImageSize, lowWidth, lowHeight, x, y);
  store_pixel<T, CHANNELS>(laplacian + b * highImageSize + (y * highWidth + x) * channels, out);
}
// -----------------------------------------------------------------------------
// Batched blend kernel for images.
// For each channel the two Laplacian pyramids are blended with a weighted average.
// (For alpha in RGBA, a simple weighted blend is performed.)
//
// OUT is where the result goes: `T*` for a flat buffer like the inputs, which may be one of them,
// or a CudaSurface for the caller's canvas; see store_pixel_as().
template <typename T, typename F_T, int CHANNELS, typename OUT = T*, typename IN = const T*>
__global__ void BatchedBlendKernel(
    const typename NotDeduced<IN>::type lap1,
    const typename NotDeduced<IN>::type lap2,
    const T* __restrict__ mask,
    OUT blended,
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
  // Images still to be remapped have no buffer: their pixels are gathered; see remapped_pixel().
  const T* lap1Image = nullptr;
  const T* lap2Image = nullptr;
  if constexpr (IsFlatInput<IN>::value) {
    lap1Image = lap1 + b * imageSize;
    lap2Image = lap2 + b * imageSize;
  }
  // The mask is non-batched.
  const T* maskImage = mask;
  // A canvas is addressed by pixel rather than through a pointer; see store_pixel_as().
  T* blendImage = nullptr;
  if constexpr (IsFlatOutput<OUT>::value) {
    blendImage = blended + b * imageSize;
  }

  constexpr const F_T F_ONE = static_cast<F_T>(1.0);
  int idx = (y * width + x) * channels;

  // Cameras that are gathered come with a lone-tap table (kNoLoneTap, cudaTypes.h). A tap says
  // the mask gives one camera all the weight here, which is the case the shortcut below answers
  // with that camera's pixel, and where in the camera's frame the maps put the pixel: this reads
  // the tap and that pixel, and neither the weight nor the maps. Anything else is left to the
  // code below, which goes by the mask and the maps as it always has - no tap, a tap that points
  // outside the frame, and a transparent pixel, which has to be handed on.
  if constexpr (!IsFlatInput<IN>::value) {
    const int tap = loneTaps[y * width + x];
    if (tap >= 0) {
      // No frames unless the tap names one of the two, and then lone_tap_pixel() reads nothing.
      CudaSurface<typename RemapPixelOf<IN>::type> frames{};
      if (lone_tap_camera(tap) == 0) {
        frames = lap1.src;
      } else if (lone_tap_camera(tap) == 1) {
        frames = lap2.src;
      }
      Pixel<T, CHANNELS> p;
      if (lone_tap_pixel<T, CHANNELS>(frames, tap, b, p)) {
        bool valid = true;
        if constexpr (channels == 4) {
          valid = !is_zero(p[3]);
        }
        if (valid) {
          const Pixel<T, CHANNELS> out = sole_pixel<T, F_T, CHANNELS>(p);
          if constexpr (IsFlatOutput<OUT>::value) {
            store_pixel<T, CHANNELS>(blendImage + idx, out);
          } else {
            store_pixel_as(blended, b, x, y, out);
          }
          return;
        }
      }
    }
  }

  F_T m = static_cast<F_T>(maskImage[y * width + x]);
  F_T mm1 = F_ONE - m;
  constexpr int max_channel = channels < 3 ? channels : 3;

  // Where one camera has all the weight - most of a canvas, and all of it outside the seam band -
  // the other's term is `0 * value` and this one's is `1 * value`, so the answer is this camera's
  // pixel and the other one need not be loaded at all. That load is the whole cost of skipping
  // it: at four channels alpha shares a 32-byte sector with the colour, so there is no reading
  // one without the other. BatchedBlendKernelN and the fused kernels already skip this way.
  //
  // The result is sole_term() of the weighted camera's channel, the sum with the other camera's
  // term left out - the rule BatchedBlendKernel3 and BatchedBlendKernelN follow for a lone
  // contributor. It is what this kernel used to return for every finite input except a weighted
  // channel of -0.0, which now always comes out +0.0. The two-term sum made that -0.0 if the
  // other camera's channel was negative or -0.0 itself and +0.0 otherwise; and at four channels,
  // beside a transparent camera, the weighted pixel used to be copied as it stood, -0.0
  // included. So the sign of a zero can change, and only where the weighted camera holds a
  // negative zero. An 8-bit or packed 10-bit frame never does, nor does a Gaussian level built
  // from one; a floating-point frame does only if the caller put one there.
  // (`0 * inf` is NaN, so a non-finite pixel behind a zero weight used to turn the result into
  // NaN and no longer reaches it.)
  //
  // With alpha, the pixel also takes the weighted camera's alpha. The both-valid branch below
  // writes camera 2's instead, whichever camera carries the weight, on the stated assumption
  // that two valid alphas are the same value. That is the caller's contract - a valid pixel's
  // alpha is 255 - and under it the two agree, and camera 2 need not be read just to copy a
  // value camera 1 already holds. Nothing in this kernel checks it: PRINT_STRANGE_ALPHAS reports
  // other alphas from the pyramid kernels only. A transparent weighted camera hands the pixel
  // to the other one and falls through to the general path.
  //
  // Blending in place over the weighted camera - the stitcher does, over image 1 - the result is
  // almost always the pixel already there, and storing the same bits again would only cost the
  // write.
  if (m == F_T(0) || mm1 == F_T(0)) {
    const T* weighted = nullptr;
    Pixel<T, CHANNELS> p;
    if constexpr (IsFlatInput<IN>::value) {
      weighted = (m == F_T(0)) ? lap2Image : lap1Image;
      p = load_pixel<T, CHANNELS>(weighted + idx);
    } else {
      // A branch each, not a pointer to the chosen one: taking the address of a kernel parameter
      // moves the struct out of parameter space into the thread's local memory.
      if (m == F_T(0)) {
        p = remapped_pixel<T, CHANNELS>(lap2, b, x, y);
      } else {
        p = remapped_pixel<T, CHANNELS>(lap1, b, x, y);
      }
    }
    bool valid = true;
    if constexpr (channels == 4) {
      valid = !is_zero(p[3]);
    }
    if (valid) {
      Pixel<T, CHANNELS> out = p;
#pragma unroll
      for (int c = 0; c < max_channel; c++) {
        out[c] = sole_term<T, F_T>(p[c]);
      }
      if constexpr (IsFlatOutput<OUT>::value) {
        if (weighted != blendImage || !same_bits(out, p)) {
          store_pixel<T, CHANNELS>(blendImage + idx, out);
        }
      } else {
        store_pixel_as(blended, b, x, y, out);
      }
      return;
    }
  }

  // `blended` may alias either input, so both pixels are read before anything is written. That was
  // already true channel by channel; reading whole pixels keeps it true for the vector store.
  Pixel<T, CHANNELS> p1, p2;
  if constexpr (IsFlatInput<IN>::value) {
    p1 = load_pixel<T, CHANNELS>(lap1Image + idx);
    p2 = load_pixel<T, CHANNELS>(lap2Image + idx);
  } else {
    p1 = remapped_pixel<T, CHANNELS>(lap1, b, x, y);
    p2 = remapped_pixel<T, CHANNELS>(lap2, b, x, y);
  }
  Pixel<T, CHANNELS> out;

  if constexpr (channels == 4) {
    const T alpha1 = p1[3];
    const T alpha2 = p2[3];
    if (is_zero(alpha1)) {
#pragma unroll
      for (int c = 0; c < channels; c++) {
        out[c] = static_cast<T>(static_cast<F_T>(p2[c]));
      }
    } else if (is_zero(alpha2)) {
#pragma unroll
      for (int c = 0; c < channels; c++) {
        out[c] = static_cast<T>(static_cast<F_T>(p1[c]));
      }
    } else {
#pragma unroll
      for (int c = 0; c < max_channel; c++) {
        out[c] = static_cast<T>(m * static_cast<F_T>(p1[c]) + mm1 * static_cast<F_T>(p2[c]));
      }
      // Both alphas not zero, we assume both are the same value, so copy one of them into dest
      out[3] = alpha2;
    }
  } else {
#pragma unroll
    for (int c = 0; c < max_channel; c++) {
      out[c] = static_cast<T>(m * static_cast<F_T>(p1[c]) + mm1 * static_cast<F_T>(p2[c]));
    }
  }
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(blendImage + idx, out);
  } else {
    store_pixel_as(blended, b, x, y, out);
  }
}

// -----------------------------------------------------------------------------
// Fused Laplacian + blend.
//
// Same result as BatchedComputeLaplacianKernel on each image followed by BatchedBlendKernel,
// without materializing the two Laplacian pyramids: each image's Laplacian pixel is produced in
// registers by the shared compute_laplacian_pixel() and consumed immediately. That removes two
// full-size writes and two full-size reads per pyramid level, which is the dominant cost of this
// path. The blend below follows BatchedBlendKernel branch for branch, apart from the sign of a
// zero where one image has all the weight; see blend_laplacian_pixel() for why that is left as
// it comes.
//
// `blended` is not __restrict__: in compact mode it aliases gaussHigh1. Both Laplacians are
// computed before anything is written, which is what makes the aliasing safe - the same property
// BatchedBlendKernel already relied on.
//
// One blended Laplacian pixel, under mask weight `m` for image 1. Factored out so the fused
// Laplacian+blend+reconstruct kernel below consumes the identical value from the identical
// expression.
//
// The images come as callables, because a kernel reads them one of two ways: from flat buffers,
// as blend_laplacian_pixel() below does, or through the cameras' remap maps. `alpha1()` and
// `alpha2()` are each image's own alpha at the pixel, asked for only at four channels;
// `laplacian1()` and `laplacian2()` build its Laplacian pixel on demand. Only the ones the blend
// actually weights are built, which saves the four low-resolution taps and the bilinear upsample
// for the other.
template <
    typename T,
    typename F_T,
    int CHANNELS,
    typename Alpha1,
    typename Laplacian1,
    typename Alpha2,
    typename Laplacian2>
__device__ __forceinline__ Pixel<T, CHANNELS> blend_laplacian_pixels(
    const F_T m,
    const Alpha1& alpha1_of,
    const Laplacian1& laplacian1,
    const Alpha2& alpha2_of,
    const Laplacian2& laplacian2) {
  constexpr int channels = CHANNELS;
  auto zero_pixel = []() {
    Pixel<T, CHANNELS> z;
#pragma unroll
    for (int c = 0; c < CHANNELS; c++)
      z[c] = T(0);
    return z;
  };

  constexpr const F_T F_ONE = static_cast<F_T>(1.0);
  const F_T mm1 = F_ONE - m;
  constexpr int max_channel = channels < 3 ? channels : 3;

  // One image with all the weight, and able to supply the pixel: the result is that image's
  // Laplacian carrying its alpha, and the other image is not touched at all - not its alpha, not
  // its low-resolution taps. A seam mask is one-hot over most of a canvas, so this is most pixels.
  // The Laplacian copies alpha straight through, so the validity test reads the Gaussian alpha
  // and does not need the Laplacian built first. A transparent weighted image falls through and
  // hands the pixel to the other one.
  //
  // BatchedBlendKernel answers the same case with sole_term(), which differs from this in one
  // value: it returns a -0.0 as +0.0. A half Laplacian can round to -0.0, so that case is real,
  // but nothing downstream can see it. The pixel goes into reconstruct_pixel(), which adds it to
  // an upsample that is never -0.0 and so returns the same bits for either zero; only the
  // diagnostic pyramid dump stores a blended Laplacian without reconstructing it. Normalizing
  // the zero here would cost three conversions each way per pixel in the widest kernel of the
  // blend for nothing, so the Laplacian is returned as it comes.
  //
  // With alpha, the result carries the weighted image's alpha where the both-valid branch below
  // writes image 2's. Those are the same value wherever both are valid, by the caller's
  // contract that a valid alpha is 255. See BatchedBlendKernel.
  if (m == F_T(0)) {
    bool valid = true;
    if constexpr (channels == 4) {
      valid = !is_zero(alpha2_of());
    }
    if (valid) {
      return laplacian2();
    }
  } else if (mm1 == F_T(0)) {
    bool valid = true;
    if constexpr (channels == 4) {
      valid = !is_zero(alpha1_of());
    }
    if (valid) {
      return laplacian1();
    }
  }

  // From here on both weights are non-zero, or the weighted image is transparent.
  Pixel<T, CHANNELS> out;
  if constexpr (channels == 4) {
    const T alpha1 = alpha1_of();
    const T alpha2 = alpha2_of();
    if (is_zero(alpha1)) {
      const Pixel<T, CHANNELS> p2 = laplacian2();
#pragma unroll
      for (int c = 0; c < channels; c++) {
        out[c] = static_cast<T>(static_cast<F_T>(p2[c]));
      }
    } else if (is_zero(alpha2)) {
      const Pixel<T, CHANNELS> p1 = laplacian1();
#pragma unroll
      for (int c = 0; c < channels; c++) {
        out[c] = static_cast<T>(static_cast<F_T>(p1[c]));
      }
    } else {
      // Neither guard can fail: a weight of zero either returned above or took one of the two
      // branches before this one. They stay for the code they make ptxas generate. Without them
      // it builds the two Laplacians interleaved, and the fused reconstruction kernel goes from
      // 40 registers to 47 at half4 and from 48 to 52 at float4 - one or two fewer resident
      // blocks per SM, and 12% and 5% more time in that kernel on a Jetson Orin.
      const Pixel<T, CHANNELS> p1 = (m != F_T(0)) ? laplacian1() : zero_pixel();
      const Pixel<T, CHANNELS> p2 = (mm1 != F_T(0)) ? laplacian2() : zero_pixel();
#pragma unroll
      for (int c = 0; c < max_channel; c++) {
        out[c] = static_cast<T>(m * static_cast<F_T>(p1[c]) + mm1 * static_cast<F_T>(p2[c]));
      }
      // Both alphas not zero, we assume both are the same value, so copy one of them into dest
      out[3] = alpha2;
    }
  } else {
    const Pixel<T, CHANNELS> p1 = laplacian1();
    const Pixel<T, CHANNELS> p2 = laplacian2();
#pragma unroll
    for (int c = 0; c < max_channel; c++) {
      out[c] = static_cast<T>(m * static_cast<F_T>(p1[c]) + mm1 * static_cast<F_T>(p2[c]));
    }
  }
  return out;
}

// blend_laplacian_pixels() of two images in flat buffers. All pointers are already advanced to
// this thread's batch slice.
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> blend_laplacian_pixel(
    const T* high1,
    const T* low1,
    const T* high2,
    const T* low2,
    const T* mask,
    int highWidth,
    int lowWidth,
    int lowHeight,
    int x,
    int y) {
  const int idx = (y * highWidth + x) * CHANNELS;
  return blend_laplacian_pixels<T, F_T, CHANNELS>(
      static_cast<F_T>(mask[y * highWidth + x]),
      [&]() { return high1[idx + 3]; },
      [&]() { return compute_laplacian_pixel<T, F_T, CHANNELS>(high1, highWidth, low1, lowWidth, lowHeight, x, y); },
      [&]() { return high2[idx + 3]; },
      [&]() { return compute_laplacian_pixel<T, F_T, CHANNELS>(high2, highWidth, low2, lowWidth, lowHeight, x, y); });
}

template <typename T, typename F_T, int CHANNELS>
__global__ void FusedBatchedLaplacianBlendKernel(
    const T* gaussHigh1,
    const T* __restrict__ gaussLow1,
    const T* gaussHigh2,
    const T* __restrict__ gaussLow2,
    const T* __restrict__ mask,
    T* blended,
    int highWidth,
    int highHeight,
    int lowWidth,
    int lowHeight,
    int batchSize) {
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highWidth || y >= highHeight)
    return;

  const int highImageSize = highWidth * highHeight * channels;
  const int lowImageSize = lowWidth * lowHeight * channels;
  const int idx = (y * highWidth + x) * channels;

  const Pixel<T, CHANNELS> out = blend_laplacian_pixel<T, F_T, CHANNELS>(
      gaussHigh1 + b * highImageSize,
      gaussLow1 + b * lowImageSize,
      gaussHigh2 + b * highImageSize,
      gaussLow2 + b * lowImageSize,
      mask,
      highWidth,
      lowWidth,
      lowHeight,
      x,
      y);
  store_pixel<T, CHANNELS>(blended + b * highImageSize + idx, out);
}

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
  //
  // gx = x / 2.0f is exact in IEEE-754 binary32 for every image size this code can handle
  // (x < 2^24), so floorf(gx) == (x >> 1) and gx - gxi == (x - 2 * gxi) * 0.5f, both exactly.
  // Computing the sample indices in integer arithmetic removes two floorf() calls and two
  // F2I/I2F round trips per thread without changing a single result bit. The clamp against
  // low{Width,Height} is preserved: with the pyramid invariant lowWidth == (highWidth + 1) / 2
  // it never fires, but it keeps a mismatched caller in bounds exactly as before.
  const int gxi = max(0, min(x >> 1, lowWidth - 1));
  const int gyi = max(0, min(y >> 1, lowHeight - 1));
  const int gxi1 = min(gxi + 1, lowWidth - 1);
  const int gyi1 = min(gyi + 1, lowHeight - 1);

  const F_T dx = static_cast<F_T>(x - 2 * gxi) * static_cast<F_T>(0.5f);
  const F_T dy = static_cast<F_T>(y - 2 * gyi) * static_cast<F_T>(0.5f);

  // Everything below is loop-invariant across the channel loop: the four neighbour base
  // offsets, the four bilinear weights, and - for RGBA - the four alpha predicates. They were
  // written inside the loop, so the source implied re-reading each alpha once per channel.
  //
  // Measured, don't assume: nvcc -O2 already hoisted those four loads on its own, so this saves
  // no global traffic (`smsp__inst_executed_op_global_ld.sum` is unchanged, 20 LDG per RGBA
  // pixel before and after). What it does buy is ~1 instruction/thread and, for the
  // T = unsigned char instantiation, 54 -> 40 registers (66.7% -> 100% theoretical occupancy).
  // Mostly this now says plainly what the code actually depends on. Accumulation order is
  // unchanged, so the result bits are unchanged.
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
    // Spelled `!(a == 0)` rather than `a != 0`: it is the original skip predicate negated
    // verbatim, so it is bit-identical for every value and every F_T by construction, with no
    // appeal to how the comparison operators happen to be defined.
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
// Batched reconstruction kernel for images.
// Standalone reconstruction level. A standard workspace never launches this: it folds the blend
// into the reconstruction instead, see FusedBatchedLaplacianBlendReconstructKernel. What is left
// is the non-context API, which materializes every pyramid, and a compact workspace, where the
// reconstruction aliases the Gaussian scratch and the fused kernel's read order would not hold.
// Reconstruction is performed per channel via bilinear upsampling and addition of the blended Laplacian.
// OUT is as for BatchedBlendKernel: a flat buffer, or the caller's canvas at level 0.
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
  // lap may equal reconstruction in destructive scratch mode.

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

  // `lap` may alias `reconstruction` in destructive scratch mode, so read it before writing.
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
// Same result as FusedBatchedLaplacianBlendKernel followed by BatchedReconstructKernel, without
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
// No SM 12.0 __launch_bounds__, unlike BatchedReconstructKernel above. Doing the Laplacian and
// the blend here too costs registers: 49 at <float, float, 4> against that kernel's 38. Asking
// ptxas for twelve resident 128-thread blocks anyway brings it to 40, but its stack frame goes
// from 8 bytes to 32 and it spills 16 bytes each way, which BatchedReconstructKernel does not.
// Compact workspaces still take the bounded kernel, since they keep the two-pass route.
//
// No CUPANO_ORIN_LAUNCH_BOUNDS either, unlike the three- and N-camera kernels of this name. It
// was timed with one on an Orin, three levels at 3072x1024: a frame went from 2.95 to 2.90 ms at
// <float, float, 4>, did not move at <__half, float, 4>, and went from 1.57 to 1.61 ms at
// <__half, float, 3>, an instantiation that fits in 40 registers already and that the bound only
// made ptxas compile differently. FusedBatchedLaplacianBlendReconstructRemappedKernel below,
// which fetches the frame pixels itself, does carry one: timed with it on its own, a frame gains
// 3.2 to 9.4% at four channels and does not move at half3, where this kernel's half3 lost.
//
// OUT is as for BatchedBlendKernel: a flat buffer, or the caller's canvas at level 0.
template <typename T, typename F_T, int CHANNELS, typename OUT = T*>
__global__ void FusedBatchedLaplacianBlendReconstructKernel(
    const T* gaussHigh1,
    const T* __restrict__ gaussLow1,
    const T* gaussHigh2,
    const T* __restrict__ gaussLow2,
    const T* __restrict__ mask,
    const T* __restrict__ reconLow,
    OUT reconstruction,
    int highWidth,
    int highHeight,
    int lowWidth,
    int lowHeight,
    int batchSize) {
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highWidth || y >= highHeight)
    return;

  const int highImageSize = highWidth * highHeight * channels;
  const int lowImageSize = lowWidth * lowHeight * channels;
  const int idx = (y * highWidth + x) * channels;

  const Pixel<T, CHANNELS> pLap = blend_laplacian_pixel<T, F_T, CHANNELS>(
      gaussHigh1 + b * highImageSize,
      gaussLow1 + b * lowImageSize,
      gaussHigh2 + b * highImageSize,
      gaussLow2 + b * lowImageSize,
      mask,
      highWidth,
      lowWidth,
      lowHeight,
      x,
      y);
  const Pixel<T, CHANNELS> out =
      reconstruct_pixel<T, F_T, CHANNELS>(reconLow + b * lowImageSize, lowWidth, lowHeight, x, y, pLap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(reconstruction + b * highImageSize + idx, out);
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
      printf("FusedBatchedLaplacianBlendReconstructKernel(): Strange alpha %f\n", static_cast<float>(alpha));
    }
  }
#endif
}

#ifdef EXTRA_ALPHA_CHECKS
// -----------------------------------------------------------------------------
// The first pyramid level over cameras that are remapped as they are read.
//
// A Laplacian of more than one level reads each full-resolution remapped image twice: the
// downsample averages its 2x2 blocks into level 1, and the kernel that produces level 0 reads one
// pixel of it. Neither needs the image in a buffer. FusedBatchedDownsampleRemappedKernel gathers
// the blocks through the maps, and the kernels below gather the pixel, so the two remap passes
// and both full-resolution buffers go. Every level above 1 is built, and every level above 0
// blended, as before.
//
// blend_laplacian_pixel() for that level. Where the lone-tap table (kNoLoneTap, cudaTypes.h) has
// a tap, the mask gives one camera all the weight and the tap says where in its frame the maps
// put the pixel: this reads the tap and that pixel, and neither the weight nor the maps. The
// result is that camera's Laplacian, which is what blend_laplacian_pixels() returns for a camera
// with all the weight that can supply the pixel. Level 0 of a seam mask is one-hot, so that is
// every pixel a camera covers. Anything else - no tap, a tap that points outside the frame, a
// transparent pixel, which has to be handed on - gathers both cameras through their maps and
// goes by the mask, as the flat kernels do from their buffers. `low1` and `low2` are already
// advanced to this thread's batch slice.
template <typename T, typename F_T, int CHANNELS, typename T_in>
__device__ __forceinline__ Pixel<T, CHANNELS> blend_laplacian_pixel_remapped(
    const RemapSource<T_in>& image1,
    const T* low1,
    const RemapSource<T_in>& image2,
    const T* low2,
    const T* mask,
    const int* loneTaps,
    int highWidth,
    int lowWidth,
    int lowHeight,
    int b,
    int x,
    int y) {
  const int tap = loneTaps[y * highWidth + x];
  if (tap >= 0) {
    // No frames unless the tap names one of the two, and then lone_tap_pixel() reads nothing.
    CudaSurface<T_in> frames{};
    const T* low = nullptr;
    if (lone_tap_camera(tap) == 0) {
      frames = image1.src;
      low = low1;
    } else if (lone_tap_camera(tap) == 1) {
      frames = image2.src;
      low = low2;
    }
    Pixel<T, CHANNELS> p;
    if (lone_tap_pixel<T, CHANNELS>(frames, tap, b, p)) {
      bool valid = true;
      if constexpr (CHANNELS == 4) {
        valid = !is_zero(p[3]);
      }
      if (valid) {
        return laplacian_pixel_from<T, F_T, CHANNELS>([&]() { return p; }, low, lowWidth, lowHeight, x, y);
      }
    }
  }

  const Pixel<T, CHANNELS> p1 = remapped_pixel<T, CHANNELS>(image1, b, x, y);
  const Pixel<T, CHANNELS> p2 = remapped_pixel<T, CHANNELS>(image2, b, x, y);
  // The alphas are asked for only at four channels, where they are the last one.
  return blend_laplacian_pixels<T, F_T, CHANNELS>(
      static_cast<F_T>(mask[y * highWidth + x]),
      [&]() { return p1[CHANNELS - 1]; },
      [&]() { return laplacian_pixel_from<T, F_T, CHANNELS>([&]() { return p1; }, low1, lowWidth, lowHeight, x, y); },
      [&]() { return p2[CHANNELS - 1]; },
      [&]() { return laplacian_pixel_from<T, F_T, CHANNELS>([&]() { return p2; }, low2, lowWidth, lowHeight, x, y); });
}

// FusedBatchedLaplacianBlendKernel for level 0 of two cameras that are remapped as they are read.
// A compact workspace runs it: `blended` is the one full-resolution buffer that route still has.
//
// CUPANO_ORIN_LAUNCH_BOUNDS: left alone this kernel takes 48 registers at float4 from uchar4, 44
// from float4 and 42 at half4 from half4, which gives an Orin SM ten resident blocks of the twelve
// it has room for. Held to 40 it spills at float4 from uchar4 only - a frame of 8 bytes - and a
// compact frame of three levels goes from 1.831 to 1.798 ms at float4 from uchar4 and from 1.470
// to 1.425 ms at half4, on an Orin at 3072x1024. With 8K inputs and eleven levels it goes from
// 31.40 to 29.85 and from 24.95 to 23.36 ms. half4 from Rgb10A2 and the three-channel
// instantiations take 40 already; their code changes under the bound all the same, and half4 from
// Rgb10A2 and half3 come out 1.284 to 1.288 and 1.199 to 1.204 ms: 0.2 to 0.6% and up to 0.5%
// slower across the layouts timed, where two builds with the same N-camera code, timed at N = 2
// in a standard workspace, were up to 0.3% apart. float4 from float4 and float3 were not timed.
template <typename T, typename F_T, int CHANNELS, typename T_in>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendRemappedKernel(
    const RemapSource<T_in> image1,
    const T* __restrict__ gaussLow1,
    const RemapSource<T_in> image2,
    const T* __restrict__ gaussLow2,
    const T* __restrict__ mask,
    const int* __restrict__ loneTaps,
    T* __restrict__ blended,
    int highWidth,
    int highHeight,
    int lowWidth,
    int lowHeight,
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

  const Pixel<T, CHANNELS> out = blend_laplacian_pixel_remapped<T, F_T, CHANNELS>(
      image1,
      gaussLow1 + b * lowImageSize,
      image2,
      gaussLow2 + b * lowImageSize,
      mask,
      loneTaps,
      highWidth,
      lowWidth,
      lowHeight,
      b,
      x,
      y);
  store_pixel<T, CHANNELS>(blended + b * highImageSize + (y * highWidth + x) * CHANNELS, out);
}

// FusedBatchedLaplacianBlendReconstructKernel for level 0 of two cameras that are remapped as
// they are read: the kernel that writes the panorama, from a tap, a frame pixel and the two
// half-resolution levels under it. OUT is as for BatchedBlendKernel.
//
// CUPANO_ORIN_LAUNCH_BOUNDS: left alone this kernel takes 53 registers at float4 from uchar4 (47
// where it writes a uchar4 canvas), 51 from float4, 44 at half4 from half4 and 42 from Rgb10A2,
// which gives an Orin SM nine or ten resident blocks of the twelve it has room for. Held to 40 it
// keeps the frame of 8 bytes it had, except at float4 from float4, where it spills 8 more, and a
// frame of three levels goes from 1.345 to 1.285 ms at float4 on a uchar4 canvas, from 1.258 to
// 1.195 ms at half4 and from 1.103 to 1.065 ms at half4 from Rgb10A2, on an Orin at 3072x1024.
// With 8K inputs and eleven levels it goes from 23.38 to 21.18, from 20.94 to 19.05 and from
// 18.09 to 17.31 ms. The three-channel instantiations fit already, and half3 does not move: 0.934
// to 0.931 ms. float4 from float4, float3 and the instantiations that stage a uchar4 pipeline's
// result in a float or half buffer were not timed.
template <typename T, typename F_T, int CHANNELS, typename OUT, typename T_in>
__global__ CUPANO_ORIN_LAUNCH_BOUNDS void FusedBatchedLaplacianBlendReconstructRemappedKernel(
    const RemapSource<T_in> image1,
    const T* __restrict__ gaussLow1,
    const RemapSource<T_in> image2,
    const T* __restrict__ gaussLow2,
    const T* __restrict__ mask,
    const int* __restrict__ loneTaps,
    const T* __restrict__ reconLow,
    OUT reconstruction,
    int highWidth,
    int highHeight,
    int lowWidth,
    int lowHeight,
    int batchSize) {
  constexpr int channels = CHANNELS;
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= highWidth || y >= highHeight)
    return;

  const int highImageSize = highWidth * highHeight * channels;
  const int lowImageSize = lowWidth * lowHeight * channels;
  const int idx = (y * highWidth + x) * channels;

  const Pixel<T, CHANNELS> pLap = blend_laplacian_pixel_remapped<T, F_T, CHANNELS>(
      image1,
      gaussLow1 + b * lowImageSize,
      image2,
      gaussLow2 + b * lowImageSize,
      mask,
      loneTaps,
      highWidth,
      lowWidth,
      lowHeight,
      b,
      x,
      y);
  const Pixel<T, CHANNELS> out =
      reconstruct_pixel<T, F_T, CHANNELS>(reconLow + b * lowImageSize, lowWidth, lowHeight, x, y, pLap);
  if constexpr (IsFlatOutput<OUT>::value) {
    store_pixel<T, CHANNELS>(reconstruction + b * highImageSize + idx, out);
  } else {
    store_pixel_as(reconstruction, b, x, y, out);
  }

#ifdef PRINT_STRANGE_ALPHAS
  // The check FusedBatchedLaplacianBlendReconstructKernel makes.
  if constexpr (channels == 4) {
    const F_T alpha = static_cast<F_T>(pLap[3]);
    if (alpha != F_T(0) && alpha != F_T(255)) {
      printf("FusedBatchedLaplacianBlendReconstructRemappedKernel(): Strange alpha %f\n", static_cast<float>(alpha));
    }
  }
#endif
}

// Launches of those kernels and of the gathered downsample, for laplacian_blend_with_context().
// The context's level buffers are the destinations, as they are for the flat kernels.
template <typename T, typename F_T, int CHANNELS, typename T_in>
static cudaError_t launch_downsample_remapped(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const CudaBatchLaplacianBlendContext<T>& context,
    cudaStream_t stream) {
  const dim3 block(32, 4, 1);
  const dim3 grid(
      (context.widths[1] + block.x - 1) / block.x, (context.heights[1] + block.y - 1) / block.y, context.batchSize);
  FusedBatchedDownsampleRemappedKernel<T, F_T, CHANNELS, T_in><<<grid, block, 0, stream>>>(
      image1,
      image2,
      context.widths[0],
      context.heights[0],
      context.d_gauss1[1],
      context.d_gauss2[1],
      context.widths[1],
      context.heights[1],
      context.batchSize,
      context.levelExtents[0][1],
      context.levelExtents[1][1]);
  return cudaGetLastError();
}

template <typename T, typename F_T, int CHANNELS, typename T_in>
static cudaError_t launch_laplacian_blend_remapped(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const int* d_loneTaps,
    const CudaBatchLaplacianBlendContext<T>& context,
    cudaStream_t stream) {
  const dim3 block(32, 4, 1);
  const dim3 grid(
      (context.widths[0] + block.x - 1) / block.x, (context.heights[0] + block.y - 1) / block.y, context.batchSize);
  FusedBatchedLaplacianBlendRemappedKernel<T, F_T, CHANNELS, T_in><<<grid, block, 0, stream>>>(
      image1,
      context.d_gauss1[1],
      image2,
      context.d_gauss2[1],
      context.d_maskPyr[0],
      d_loneTaps,
      context.d_blend[0],
      context.widths[0],
      context.heights[0],
      context.widths[1],
      context.heights[1],
      context.batchSize);
  return cudaGetLastError();
}

template <typename T, typename F_T, int CHANNELS, typename OUT, typename T_in>
static cudaError_t launch_laplacian_blend_reconstruct_remapped(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const int* d_loneTaps,
    const T* d_reconstructLow,
    OUT d_output,
    const CudaBatchLaplacianBlendContext<T>& context,
    cudaStream_t stream) {
  const dim3 block(32, 4, 1);
  const dim3 grid(
      (context.widths[0] + block.x - 1) / block.x, (context.heights[0] + block.y - 1) / block.y, context.batchSize);
  FusedBatchedLaplacianBlendReconstructRemappedKernel<T, F_T, CHANNELS, OUT, T_in><<<grid, block, 0, stream>>>(
      image1,
      context.d_gauss1[1],
      image2,
      context.d_gauss2[1],
      context.d_maskPyr[0],
      d_loneTaps,
      d_reconstructLow,
      d_output,
      context.widths[0],
      context.heights[0],
      context.widths[1],
      context.heights[1],
      context.batchSize);
  return cudaGetLastError();
}
#else
// The kernels that gather their cameras are built on the alpha-aware pixel functions only.
template <typename T, typename F_T, int CHANNELS, typename T_in, typename... Args>
static cudaError_t launch_downsample_remapped(Args&&...) {
  return cudaErrorNotSupported;
}
template <typename T, typename F_T, int CHANNELS, typename T_in, typename... Args>
static cudaError_t launch_laplacian_blend_remapped(Args&&...) {
  return cudaErrorNotSupported;
}
template <typename T, typename F_T, int CHANNELS, typename OUT, typename T_in, typename... Args>
static cudaError_t launch_laplacian_blend_reconstruct_remapped(Args&&...) {
  return cudaErrorNotSupported;
}
#endif // EXTRA_ALPHA_CHECKS

// =============================================================================
// The pyramid kernels take the channel count as a template parameter, so the runtime value has to
// be turned back into one exactly once per launch. Every host function below validates
// `channels` in [1, 4] before its first launch, so the default arm is unreachable.
#define DISPATCH_CHANNELS(channels_, LAUNCH_) \
  switch (channels_) {                        \
    case 1:                                   \
      LAUNCH_(1);                             \
      break;                                  \
    case 2:                                   \
      LAUNCH_(2);                             \
      break;                                  \
    case 3:                                   \
      LAUNCH_(3);                             \
      break;                                  \
    default:                                  \
      LAUNCH_(4);                             \
      break;                                  \
  }

// The same for a kernel templated on its output as well. A flat buffer takes any channel count; a
// canvas takes three or four, the counts store_pixel_as() has a pixel type for, and the host
// functions that write one check for that before they launch anything.
#define DISPATCH_CHANNELS_FOR_OUTPUT(OUT_, channels_, LAUNCH_) \
  do {                                                         \
    if constexpr (IsFlatOutput<OUT_>::value) {                 \
      DISPATCH_CHANNELS(channels_, LAUNCH_);                   \
    } else if ((channels_) == 3) {                             \
      LAUNCH_(3);                                              \
    } else {                                                   \
      LAUNCH_(4);                                              \
    }                                                          \
  } while (0)

// =============================================================================
// Templated Host Functions: Batched Laplacian Blending
// The image size is computed as imageWidth * imageHeight * channels.
template <typename T, typename F_T>
cudaError_t cudaBatchedLaplacianBlend(
    const T* h_image1,
    const T* h_image2,
    const T* h_mask,
    T* h_output,
    int imageWidth,
    int imageHeight,
    int channels, // New parameter: 3 for RGB or 4 for RGBA.
    int numLevels,
    int batchSize,
    cudaStream_t stream) {
  if (channels < 1 || channels > 4)
    return cudaErrorInvalidValue;
  size_t imageSize = imageWidth * imageHeight * channels * sizeof(T);
  size_t maskSize = imageWidth * imageHeight * sizeof(T);

  // Allocate device memory for level-0 Gaussian pyramid images.
  std::vector<T*> d_gauss1(numLevels);
  std::vector<T*> d_gauss2(numLevels);
  std::vector<T*> d_maskPyr(numLevels);
  std::vector<T*> d_lap1(numLevels);
  std::vector<T*> d_lap2(numLevels);
  std::vector<T*> d_blend(numLevels);

  std::vector<int> widths(numLevels), heights(numLevels);
  widths[0] = imageWidth;
  heights[0] = imageHeight;
  for (int i = 1; i < numLevels; i++) {
    widths[i] = (widths[i - 1] + 1) / 2;
    heights[i] = (heights[i - 1] + 1) / 2;
  }

  // Allocate level 0 arrays and copy input data from host to device.
  size_t sizeRGB0 = widths[0] * heights[0] * channels * batchSize * sizeof(T);
  size_t sizeMask0 = widths[0] * heights[0] * sizeof(T);
  cudaMallocAsync((void**)&d_gauss1[0], sizeRGB0, stream);
  cudaMallocAsync((void**)&d_gauss2[0], sizeRGB0, stream);
  cudaMallocAsync((void**)&d_maskPyr[0], sizeMask0, stream);
  cudaMemcpyAsync(d_gauss1[0], h_image1, imageSize * batchSize, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_gauss2[0], h_image2, imageSize * batchSize, cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_maskPyr[0], h_mask, maskSize, cudaMemcpyHostToDevice, stream);

  // Allocate device memory for higher pyramid levels.
  for (int level = 1; level < numLevels; level++) {
    size_t sizeRGB = widths[level] * heights[level] * channels * batchSize * sizeof(T);
    size_t sizeMask = widths[level] * heights[level] * sizeof(T);
    cudaMallocAsync((void**)&d_gauss1[level], sizeRGB, stream);
    cudaMallocAsync((void**)&d_gauss2[level], sizeRGB, stream);
    cudaMallocAsync((void**)&d_maskPyr[level], sizeMask, stream);
  }

  dim3 block(32, 4, 1);

  // 1. Build Gaussian pyramids.
  for (int level = 0; level < numLevels - 1; level++) {
    dim3 gridRGB((widths[level + 1] + block.x - 1) / block.x, (heights[level + 1] + block.y - 1) / block.y, batchSize);
    // These buffers are fresh from the allocator, so every pixel of a level has to be written.
    const ImageExtent whole{0, 0, widths[level + 1], heights[level + 1]};
#define LAUNCH_DOWNSAMPLE(C)                                              \
  FusedBatchedDownsampleKernel<T, F_T, C><<<gridRGB, block, 0, stream>>>( \
      d_gauss1[level],                                                    \
      d_gauss2[level],                                                    \
      widths[level],                                                      \
      heights[level],                                                     \
      d_gauss1[level + 1],                                                \
      d_gauss2[level + 1],                                                \
      widths[level + 1],                                                  \
      heights[level + 1],                                                 \
      batchSize,                                                          \
      whole,                                                              \
      whole)
    DISPATCH_CHANNELS(channels, LAUNCH_DOWNSAMPLE);
#undef LAUNCH_DOWNSAMPLE
    {
      dim3 gridMask((widths[level + 1] + block.x - 1) / block.x, (heights[level + 1] + block.y - 1) / block.y, 1);
      BatchedDownsampleKernelMask<T><<<gridMask, block, 0, stream>>>(
          d_maskPyr[level], widths[level], heights[level], d_maskPyr[level + 1], widths[level + 1], heights[level + 1]);
    }
  }

  // 2. Build Laplacian pyramids.
  for (int level = 0; level < numLevels; level++) {
    size_t sizeRGB = widths[level] * heights[level] * channels * batchSize * sizeof(T);
    cudaMallocAsync((void**)&d_lap1[level], sizeRGB, stream);
    cudaMallocAsync((void**)&d_lap2[level], sizeRGB, stream);
  }
  for (int level = 0; level < numLevels - 1; level++) {
    dim3 grid((widths[level] + block.x - 1) / block.x, (heights[level] + block.y - 1) / block.y, batchSize);
#define LAUNCH_LAPLACIAN(C)                                             \
  BatchedComputeLaplacianKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      d_gauss1[level],                                                  \
      widths[level],                                                    \
      heights[level],                                                   \
      d_gauss1[level + 1],                                              \
      widths[level + 1],                                                \
      heights[level + 1],                                               \
      d_lap1[level],                                                    \
      batchSize);                                                       \
  BatchedComputeLaplacianKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      d_gauss2[level],                                                  \
      widths[level],                                                    \
      heights[level],                                                   \
      d_gauss2[level + 1],                                              \
      widths[level + 1],                                                \
      heights[level + 1],                                               \
      d_lap2[level],                                                    \
      batchSize)
    DISPATCH_CHANNELS(channels, LAUNCH_LAPLACIAN);
#undef LAUNCH_LAPLACIAN
  }
  int last = numLevels - 1;
  {
    size_t lastSize = widths[last] * heights[last] * channels * batchSize * sizeof(T);
    cudaMemcpyAsync(d_lap1[last], d_gauss1[last], lastSize, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_lap2[last], d_gauss2[last], lastSize, cudaMemcpyDeviceToDevice, stream);
  }

  // 3. Blend the Laplacian pyramids using the shared mask.
  for (int level = 0; level < numLevels; level++) {
    size_t sizeRGB = widths[level] * heights[level] * channels * batchSize * sizeof(T);
    cudaMallocAsync((void**)&d_blend[level], sizeRGB, stream);
    dim3 grid((widths[level] + block.x - 1) / block.x, (heights[level] + block.y - 1) / block.y, batchSize);
#define LAUNCH_BLEND(C)                                      \
  BatchedBlendKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      d_lap1[level], d_lap2[level], d_maskPyr[level], d_blend[level], widths[level], heights[level], batchSize)
    DISPATCH_CHANNELS(channels, LAUNCH_BLEND);
#undef LAUNCH_BLEND
  }

  // 4. Reconstruct the final blended image.
  T* d_reconstruct = nullptr;
  cudaMallocAsync((void**)&d_reconstruct, widths[last] * heights[last] * channels * batchSize * sizeof(T), stream);
  cudaMemcpyAsync(
      d_reconstruct,
      d_blend[last],
      widths[last] * heights[last] * channels * batchSize * sizeof(T),
      cudaMemcpyDeviceToDevice,
      stream);
  for (int level = numLevels - 2; level >= 0; level--) {
    T* d_temp = nullptr;
    size_t highSize = widths[level] * heights[level] * channels * batchSize * sizeof(T);
    cudaMallocAsync((void**)&d_temp, highSize, stream);
    dim3 grid((widths[level] + block.x - 1) / block.x, (heights[level] + block.y - 1) / block.y, batchSize);
#define LAUNCH_RECONSTRUCT(C)                                      \
  BatchedReconstructKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      d_reconstruct,                                               \
      widths[level + 1],                                           \
      heights[level + 1],                                          \
      d_blend[level],                                              \
      widths[level],                                               \
      heights[level],                                              \
      d_temp,                                                      \
      batchSize)
    DISPATCH_CHANNELS(channels, LAUNCH_RECONSTRUCT);
#undef LAUNCH_RECONSTRUCT
    cudaFreeAsync(d_reconstruct, stream);
    d_reconstruct = d_temp;
  }
  cudaMemcpyAsync(h_output, d_reconstruct, imageSize * batchSize, cudaMemcpyDeviceToHost, stream);
  cudaFreeAsync(d_reconstruct, stream);

  // Cleanup allocated device memory.
  for (int level = 0; level < numLevels; level++) {
    cudaFreeAsync(d_gauss1[level], stream);
    cudaFreeAsync(d_gauss2[level], stream);
    cudaFreeAsync(d_maskPyr[level], stream);
    cudaFreeAsync(d_lap1[level], stream);
    cudaFreeAsync(d_lap2[level], stream);
    cudaFreeAsync(d_blend[level], stream);
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// Templated version with context, now accepting the extra "channels" parameter.
// cudaBatchedLaplacianBlendWithContext() and cudaBatchedLaplacianBlendToCanvas(): OUT is `T*` for
// the one and a CudaSurface for the other. Only the kernel that produces level 0 sees the
// difference; every level above it is a flat buffer either way.
//
// IN is how the two images come. `const T*` is flat buffers, which are level 0 of the Gaussian
// pyramids. RemapSource<T_in> is cameras that are remapped as they are read, for
// cudaBatchedLaplacianBlendRemapped() and ...ToCanvas(), with GATHER_CHANNELS the channel count
// of their compute type. Those have no level-0 buffer: the downsample that builds level 1 and
// the kernel that produces level 0 gather their pixels through the maps, the latter by way of
// `d_loneTaps` where the table has a tap. Every level above 1 is built, and every level above 0
// blended, as before. A compact workspace still blends level 0 into a full-resolution buffer
// before it reconstructs, and `d_scratch` is that buffer; nothing else reads either argument.
template <typename T, typename F_T, typename OUT, typename IN = const T*, int GATHER_CHANNELS = 0>
static cudaError_t laplacian_blend_with_context(
    const typename NotDeduced<IN>::type& image1,
    const typename NotDeduced<IN>::type& image2,
    T* d_scratch,
    const int* d_loneTaps,
    const T* d_mask,
    OUT d_output,
    CudaBatchLaplacianBlendContext<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  constexpr bool kGathers = !IsFlatInput<IN>::value;
  if (channels < 1 || channels > 4)
    return cudaErrorInvalidValue;
  // The levels are sized for the channel count they were asked for with, ahead of the first blend
  // or by it. A blend at another count would write past the end of every one of them, or read the
  // wrong scalars out of them.
  if (context.allocatedChannels && context.allocatedChannels != channels)
    return cudaErrorInvalidValue;
  // The buffer a compact workspace blends level 0 into, when the cameras bring none. One level is
  // a single pass that blends into the output: it reads no scratch, and latches none.
  T* const level0Scratch = kGathers && context.reuseInputs && context.numLevels > 1 ? d_scratch : nullptr;
  if constexpr (kGathers) {
    if (channels != GATHER_CHANNELS || !remap_source_is_valid(image1) || !remap_source_is_valid(image2) || !d_loneTaps)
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

  // size_t imageSize = context.imageWidth * context.imageHeight * channels * sizeof(T);

  // Initialization: set up pyramid dimensions and allocate device memory using channels.
  if (!context.initialized) {
    // The level sizes, and whichever of the levels' buffers no call before this one was given.
    CUDA_CHECK(context.allocateLevels(channels, stream));
    // A compact workspace blends and reconstructs in place over image 1's levels, so those are
    // rebuilt whole whatever the caller knows about the image. Image 2's only ever hold its
    // Gaussian, in either workspace.
    const ImageExtent whole{0, 0, context.imageWidth, context.imageHeight};
    for (size_t i = 0; i < context.levelExtents.size(); i++) {
      std::vector<ImageExtent>& extents = context.levelExtents[i];
      extents.resize(context.numLevels);
      const bool scratch = context.reuseInputs && i == 0;
      extents[0] = scratch ? whole : clip_extent(context.imageExtents[i], context.imageWidth, context.imageHeight);
      for (int level = 1; level < context.numLevels; level++) {
        extents[level] = halve_extent(extents[level - 1]);
      }
    }
    for (int level = 0; level < context.numLevels; level++) {
      size_t sizeRGB = context.widths[level] * context.heights[level] * channels * context.batchSize * sizeof(T);
      assert(sizeRGB);
      if (level > 0) {
        // The downsample only ever writes inside levelExtents, and this is the zero it leaves
        // the rest holding. Once, here: nothing else writes a Gaussian level, apart from a
        // compact workspace's blend over image 1's, which are built whole for that reason.
        if (!context.reuseInputs)
          CUDA_CHECK(cudaMemsetAsync(context.d_gauss1[level], 0, sizeRGB, stream));
        CUDA_CHECK(cudaMemsetAsync(context.d_gauss2[level], 0, sizeRGB, stream));
      } else {
        context.d_maskPyr[0] = const_cast<T*>(d_mask);
        if constexpr (kGathers) {
          // No level-0 images. A compact workspace blends level 0 into d_gauss1[0] all the same.
          context.d_gauss1[0] = level0Scratch;
          context.d_gauss2[0] = nullptr;
        } else {
          context.d_gauss1[0] = const_cast<T*>(image1);
          context.d_gauss2[0] = const_cast<T*>(image2);
        }
      }
      if (context.reuseInputs) {
        context.d_lap1[level] = context.d_gauss1[level];
        context.d_lap2[level] = context.d_gauss2[level];
        context.d_blend[level] = context.d_gauss1[level];
      }
    }
  }
  // An extent that has grown since it was latched would be blended against levels that are still
  // zero outside the old one.
  if (!extents_within_latched(context.imageExtents, context.levelExtents, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4, 1);

  // 0. Build the mask Gaussian pyramid once by default, or per call when caching is disabled.
  //
  // context.d_maskPyr[0] is latched to the caller's `d_mask` during initialization above and is
  // never rebound afterwards, and nothing here writes to it. Levels 1..N-1 are written only by
  // BatchedDownsampleKernelMask, below. When cacheMaskPyramid is true, every derived level is
  // byte-identical on every call and rebuilding it per frame would burn (numLevels - 1) kernel
  // launches plus a full read+write of the whole mask pyramid for no effect.
  //
  // Caller contract: when caching is enabled, the mask *contents* must stay fixed for the lifetime
  // of `context`. Level 0 is still the caller's own buffer and whichever blend kernel runs at that
  // level reads it live every frame, so changing it while reusing cached derived levels would mix
  // generations. Pass cacheMaskPyramid=false to rebuild those levels after an in-place update.
  // The buffer must stay allocated for the life of the context. The mask *pointer* was already
  // latched before this change (`d_mask` is only consulted when !context.initialized), so passing
  // a different pointer is silently ignored; the assert below at least makes it loud.
  //
  // Calls sharing a context must be serialized against each other, not merely against the
  // initializing call: every pyramid buffer above level 0, other than the mask, is per-call
  // scratch that each call overwrites. Issuing them all on one stream satisfies this, and was
  // already required before this change. With caching enabled, the initializing call issues a
  // different kernel sequence from every later one, so a future cudaStreamBeginCapture() around
  // this function has to capture a steady-state call rather than the first one.
  if (!context.initialized || !cacheMaskPyramid) {
    for (int level = 0; level < context.numLevels - 1; level++) {
      dim3 gridMask(
          (context.widths[level + 1] + block.x - 1) / block.x, (context.heights[level + 1] + block.y - 1) / block.y, 1);
      BatchedDownsampleKernelMask<T><<<gridMask, block, 0, stream>>>(
          context.d_maskPyr[level],
          context.widths[level],
          context.heights[level],
          context.d_maskPyr[level + 1],
          context.widths[level + 1],
          context.heights[level + 1]);
      CUDA_CHECK(cudaGetLastError());
    }
  }
  if (context.initialized) {
    // All three level-0 pointers were latched at init and the arguments are ignored from here
    // on, so passing different ones is a silent no-op. That predates this change - assert so it
    // is at least loud in debug. Note this cannot detect an in-place mutation of the latched mask
    // contents; callers that do so must disable caching for that call.
    assert(context.d_maskPyr[0] == d_mask);
    if constexpr (kGathers) {
      assert(context.d_gauss1[0] == level0Scratch);
    } else {
      assert(context.d_gauss1[0] == image1);
      assert(context.d_gauss2[0] == image2);
    }
  }

  // 1. Build Gaussian pyramids. Level 1 of cameras that are remapped as they are read comes
  // straight from their frames.
  for (int level = 0; level < context.numLevels - 1; level++) {
    if constexpr (kGathers) {
      if (level == 0) {
        using T_in = typename RemapPixelOf<IN>::type;
        CUDA_CHECK((launch_downsample_remapped<T, F_T, GATHER_CHANNELS, T_in>(image1, image2, context, stream)));
        continue;
      }
    }
    dim3 grid(
        (context.widths[level + 1] + block.x - 1) / block.x,
        (context.heights[level + 1] + block.y - 1) / block.y,
        context.batchSize);
#define LAUNCH_DOWNSAMPLE(C)                                           \
  FusedBatchedDownsampleKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      context.d_gauss1[level],                                         \
      context.d_gauss2[level],                                         \
      context.widths[level],                                           \
      context.heights[level],                                          \
      context.d_gauss1[level + 1],                                     \
      context.d_gauss2[level + 1],                                     \
      context.widths[level + 1],                                       \
      context.heights[level + 1],                                      \
      context.batchSize,                                               \
      context.levelExtents[0][level + 1],                              \
      context.levelExtents[1][level + 1])
    DISPATCH_CHANNELS(channels, LAUNCH_DOWNSAMPLE);
#undef LAUNCH_DOWNSAMPLE
    CUDA_CHECK(cudaGetLastError());
  }

  const int last = context.numLevels - 1;

  // 2. Fused Laplacian + blend for levels [0, last). The Laplacian pyramids are never
  // materialized; see FusedBatchedLaplacianBlendKernel. Ascending level order is required (and
  // was already required by the split kernels in compact mode): level L reads Gaussian level
  // L+1 as its upsample taps, and in compact mode level L+1's own output aliases that buffer.
  //
  // A standard workspace skips this loop entirely and folds the blend into the reconstruction
  // instead; see step 4. Only a compact workspace runs it, because there the reconstruction
  // aliases d_gauss1 and the bottom-up order would overwrite the upsample taps.
  for (int level = 0; context.reuseInputs && level < last; level++) {
    if constexpr (kGathers) {
      if (level == 0) {
        using T_in = typename RemapPixelOf<IN>::type;
        CUDA_CHECK((launch_laplacian_blend_remapped<T, F_T, GATHER_CHANNELS, T_in>(
            image1, image2, d_loneTaps, context, stream)));
        continue;
      }
    }
    dim3 grid(
        (context.widths[level] + block.x - 1) / block.x,
        (context.heights[level] + block.y - 1) / block.y,
        context.batchSize);
#define LAUNCH_FUSED_LAPLACIAN_BLEND(C)                                    \
  FusedBatchedLaplacianBlendKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      context.d_gauss1[level],                                             \
      context.d_gauss1[level + 1],                                         \
      context.d_gauss2[level],                                             \
      context.d_gauss2[level + 1],                                         \
      context.d_maskPyr[level],                                            \
      context.d_blend[level],                                              \
      context.widths[level],                                               \
      context.heights[level],                                              \
      context.widths[level + 1],                                           \
      context.heights[level + 1],                                          \
      context.batchSize)
    DISPATCH_CHANNELS(channels, LAUNCH_FUSED_LAPLACIAN_BLEND);
#undef LAUNCH_FUSED_LAPLACIAN_BLEND
    CUDA_CHECK(cudaGetLastError());
  }

  // 3. Last level: its Laplacian is the Gaussian itself, so the plain blend reads the Gaussian
  // directly and the two level-`last` device-to-device copies are gone. This must be issued after
  // the fused loop: in compact mode it writes d_gauss1[last], which the level == last - 1 fused
  // launch reads as its upsample taps.
  //
  // The result is the reconstruction of this level, so step 4 reads it where the blend put it.
  // With a single level there is nothing to reconstruct and the blend writes the output.
  {
    dim3 grid(
        (context.widths[last] + block.x - 1) / block.x,
        (context.heights[last] + block.y - 1) / block.y,
        context.batchSize);
#define LAUNCH_BLEND(C, OUT_, output_)                             \
  BatchedBlendKernel<T, F_T, C, OUT_><<<grid, block, 0, stream>>>( \
      context.d_gauss1[last],                                      \
      context.d_gauss2[last],                                      \
      context.d_maskPyr[last],                                     \
      output_,                                                     \
      context.widths[last],                                        \
      context.heights[last],                                       \
      context.batchSize)
    if (last == 0) {
      if constexpr (kGathers) {
        // One level is the single-pass blend; see cudaBatchedAlphaBlendRemapped().
        BatchedBlendKernel<T, F_T, GATHER_CHANNELS, OUT, IN><<<grid, block, 0, stream>>>(
            image1,
            image2,
            context.d_maskPyr[0],
            d_output,
            context.widths[0],
            context.heights[0],
            context.batchSize,
            d_loneTaps);
      } else {
#define LAUNCH_ONLY_LEVEL(C) LAUNCH_BLEND(C, OUT, d_output)
        DISPATCH_CHANNELS_FOR_OUTPUT(OUT, channels, LAUNCH_ONLY_LEVEL);
#undef LAUNCH_ONLY_LEVEL
      }
    } else {
#define LAUNCH_COARSEST_LEVEL(C) LAUNCH_BLEND(C, T*, context.d_blend[last])
      DISPATCH_CHANNELS(channels, LAUNCH_COARSEST_LEVEL);
#undef LAUNCH_COARSEST_LEVEL
    }
#undef LAUNCH_BLEND
    CUDA_CHECK(cudaGetLastError());
  }

  // 4. Reconstruct the final image, down to level 1 in the context's own buffers and from there
  // into the output.
  T* d_reconstruct = last == 0 ? nullptr : context.d_blend[last];
  if (!context.initialized && last > 0) {
    // With one level the blend wrote the output, which is the caller's to free or to swap for
    // another next call, so it is not recorded: d_resonstruct[0] stays null here as it does at
    // every other depth.
    assert(!context.d_resonstruct[last]);
    context.d_resonstruct[last] = d_reconstruct;
  }
  for (int level = context.numLevels - 2; level >= 0; level--) {
    T* d_temp = nullptr;
    if (level > 0) {
      // A standard workspace has a buffer for this level already; see allocateLevels().
      if (!context.initialized && context.reuseInputs) {
        assert(!context.d_resonstruct[level]);
        context.d_resonstruct[level] = context.d_blend[level];
      }
      d_temp = context.d_resonstruct[level];
    }
    dim3 grid(
        (context.widths[level] + block.x - 1) / block.x,
        (context.heights[level] + block.y - 1) / block.y,
        context.batchSize);
#define LAUNCH_RECONSTRUCT(C, OUT_, output_)                             \
  BatchedReconstructKernel<T, F_T, C, OUT_><<<grid, block, 0, stream>>>( \
      d_reconstruct,                                                     \
      context.widths[level + 1],                                         \
      context.heights[level + 1],                                        \
      context.d_blend[level],                                            \
      context.widths[level],                                             \
      context.heights[level],                                            \
      output_,                                                           \
      context.batchSize)
#define LAUNCH_FUSED_RECONSTRUCT(C, OUT_, output_)                                          \
  FusedBatchedLaplacianBlendReconstructKernel<T, F_T, C, OUT_><<<grid, block, 0, stream>>>( \
      context.d_gauss1[level],                                                              \
      context.d_gauss1[level + 1],                                                          \
      context.d_gauss2[level],                                                              \
      context.d_gauss2[level + 1],                                                          \
      context.d_maskPyr[level],                                                             \
      d_reconstruct,                                                                        \
      output_,                                                                              \
      context.widths[level],                                                                \
      context.heights[level],                                                               \
      context.widths[level + 1],                                                            \
      context.heights[level + 1],                                                           \
      context.batchSize)
#define LAUNCH_LEVEL(C)                      \
  if (context.reuseInputs) {                 \
    LAUNCH_RECONSTRUCT(C, T*, d_temp);       \
  } else {                                   \
    LAUNCH_FUSED_RECONSTRUCT(C, T*, d_temp); \
  }
#define LAUNCH_LEVEL_0(C)                       \
  if (context.reuseInputs) {                    \
    LAUNCH_RECONSTRUCT(C, OUT, d_output);       \
  } else {                                      \
    LAUNCH_FUSED_RECONSTRUCT(C, OUT, d_output); \
  }
#define LAUNCH_COMPACT_LEVEL_0(C) LAUNCH_RECONSTRUCT(C, OUT, d_output)
    if (level > 0) {
      DISPATCH_CHANNELS(channels, LAUNCH_LEVEL);
    } else if constexpr (kGathers) {
      // A compact workspace has level 0 blended in d_blend[0] by now, whichever way it was read.
      if (context.reuseInputs) {
        DISPATCH_CHANNELS_FOR_OUTPUT(OUT, channels, LAUNCH_COMPACT_LEVEL_0);
      } else {
        using T_in = typename RemapPixelOf<IN>::type;
        CUDA_CHECK((launch_laplacian_blend_reconstruct_remapped<T, F_T, GATHER_CHANNELS, OUT, T_in>(
            image1, image2, d_loneTaps, d_reconstruct, d_output, context, stream)));
      }
    } else {
      DISPATCH_CHANNELS_FOR_OUTPUT(OUT, channels, LAUNCH_LEVEL_0);
    }
#undef LAUNCH_COMPACT_LEVEL_0
#undef LAUNCH_LEVEL_0
#undef LAUNCH_LEVEL
#undef LAUNCH_FUSED_RECONSTRUCT
#undef LAUNCH_RECONSTRUCT
    CUDA_CHECK(cudaGetLastError());
    d_reconstruct = d_temp;
  }
  context.initialized = true;

  return cudaSuccess;
}

template <typename T, typename F_T>
cudaError_t cudaBatchedLaplacianBlendWithContext(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    T* d_output,
    CudaBatchLaplacianBlendContext<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  // The last kernel stores through this pointer, and a store that faults on the device comes
  // back, if at all, from some later call.
  if (!d_output)
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context<T, F_T, T*>(
      d_image1, d_image2, nullptr, nullptr, d_mask, d_output, context, channels, stream, cacheMaskPyramid);
}

template <typename T, typename T_out, typename F_T>
cudaError_t cudaBatchedLaplacianBlendToCanvas(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  if (channels != 3 && channels != 4)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context<T, F_T, CudaSurface<T_out>>(
      d_image1, d_image2, nullptr, nullptr, d_mask, canvas, context, channels, stream, cacheMaskPyramid);
}

// -----------------------------------------------------------------------------
// The Laplacian blend over cameras that are remapped as they are read; see
// laplacian_blend_with_context().
// -----------------------------------------------------------------------------
template <typename T_in, typename T_compute, typename F_T>
cudaError_t cudaBatchedLaplacianBlendRemapped(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    BaseScalar_t<T_compute>* d_output,
    CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!d_mask || !d_output)
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context<T, F_T, T*, RemapSource<T_in>, kChannels>(
      image1, image2, d_scratch, d_loneTaps, d_mask, d_output, context, kChannels, stream, cacheMaskPyramid);
}

template <typename T_in, typename T_compute, typename T_out, typename F_T>
cudaError_t cudaBatchedLaplacianBlendRemappedToCanvas(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream,
    bool cacheMaskPyramid) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!d_mask)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, context.imageWidth, context.imageHeight))
    return cudaErrorInvalidValue;
  return laplacian_blend_with_context<T, F_T, CudaSurface<T_out>, RemapSource<T_in>, kChannels>(
      image1, image2, d_scratch, d_loneTaps, d_mask, canvas, context, kChannels, stream, cacheMaskPyramid);
}

#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED(T_in, T_compute)                     \
  template cudaError_t cudaBatchedLaplacianBlendRemapped<T_in, T_compute, float>( \
      const RemapSource<T_in>&,                                                   \
      const RemapSource<T_in>&,                                                   \
      const BaseScalar_t<T_compute>*,                                             \
      const int*,                                                                 \
      BaseScalar_t<T_compute>*,                                                   \
      BaseScalar_t<T_compute>*,                                                   \
      CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>&,                   \
      cudaStream_t,                                                               \
      bool);
#define INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS(T_in, T_compute)                           \
  template cudaError_t cudaBatchedLaplacianBlendRemappedToCanvas<T_in, T_compute, uchar4, float>( \
      const RemapSource<T_in>&,                                                                   \
      const RemapSource<T_in>&,                                                                   \
      const BaseScalar_t<T_compute>*,                                                             \
      const int*,                                                                                 \
      BaseScalar_t<T_compute>*,                                                                   \
      const CudaSurface<uchar4>&,                                                                 \
      CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>&,                                   \
      cudaStream_t,                                                                               \
      bool);

CUPANO_REMAPPED_ALPHA_PAIRS(INSTANTIATE_LAPLACIAN_BLEND_REMAPPED)
CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS(INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS)

#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED_TO_CANVAS
#undef INSTANTIATE_LAPLACIAN_BLEND_REMAPPED

//------------------------------------------------------------------------------
// Diagnostic helper: rebuild the Laplacian pyramids that the fused per-frame path never writes.
template <typename T, typename F_T>
cudaError_t cudaMaterializeLaplacianPyramids(
    CudaBatchLaplacianBlendContext<T>& context,
    int channels,
    cudaStream_t stream) {
  if (channels < 1 || channels > 4)
    return cudaErrorInvalidValue;
  if (!context.initialized || context.reuseInputs)
    return cudaErrorInvalidValue;
  // The Gaussian levels this reads are sized for the count the context blended at, and so are the
  // buffers it allocates once and keeps.
  if (context.allocatedChannels != channels)
    return cudaErrorInvalidValue;
  // A context whose cameras are remapped as they are read has no level-0 images to take a
  // Laplacian of.
  if (!context.d_gauss1[0] || !context.d_gauss2[0])
    return cudaErrorInvalidValue;

  // This allocates context-owned buffers and launches kernels on the caller's stream, so the
  // context's completion event has to cover them: the destructor orders its frees on that event,
  // and the caller is allowed to destroy its stream first. Every other entry point that touches
  // the context does the same.
  CUDA_CHECK(context.completion.initialize());
  hm::gpu::CudaStreamFence::RecordOnExit record_completion(context.completion, stream);

  // The per-frame path writes none of these, so a standard workspace does not allocate them.
  // They belong to the context once made, and are freed with it.
  for (int level = 0; level < context.numLevels; level++) {
    const size_t sizeRGB =
        static_cast<size_t>(context.widths[level]) * context.heights[level] * channels * context.batchSize * sizeof(T);
    for (T** buffer : {&context.d_lap1[level], &context.d_lap2[level], &context.d_blend[level]}) {
      if (*buffer)
        continue;
      CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(buffer), sizeRGB, stream));
      context.allocation_size += sizeRGB;
    }
  }

  dim3 block(32, 4, 1);
  for (int level = 0; level < context.numLevels - 1; level++) {
    dim3 grid(
        (context.widths[level] + block.x - 1) / block.x,
        (context.heights[level] + block.y - 1) / block.y,
        context.batchSize);
#define LAUNCH_LAPLACIAN(C)                                             \
  BatchedComputeLaplacianKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      context.d_gauss1[level],                                          \
      context.widths[level],                                            \
      context.heights[level],                                           \
      context.d_gauss1[level + 1],                                      \
      context.widths[level + 1],                                        \
      context.heights[level + 1],                                       \
      context.d_lap1[level],                                            \
      context.batchSize);                                               \
  BatchedComputeLaplacianKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      context.d_gauss2[level],                                          \
      context.widths[level],                                            \
      context.heights[level],                                           \
      context.d_gauss2[level + 1],                                      \
      context.widths[level + 1],                                        \
      context.heights[level + 1],                                       \
      context.d_lap2[level],                                            \
      context.batchSize)
    DISPATCH_CHANNELS(channels, LAUNCH_LAPLACIAN);
#undef LAUNCH_LAPLACIAN
    CUDA_CHECK(cudaGetLastError());
  }

  // The deepest level has no finer Gaussian above it: its Laplacian is the Gaussian itself.
  const int last = context.numLevels - 1;
  const size_t lastBytes =
      static_cast<size_t>(context.widths[last]) * context.heights[last] * channels * context.batchSize * sizeof(T);
  CUDA_CHECK(
      cudaMemcpyAsync(context.d_lap1[last], context.d_gauss1[last], lastBytes, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(
      cudaMemcpyAsync(context.d_lap2[last], context.d_gauss2[last], lastBytes, cudaMemcpyDeviceToDevice, stream));

  // The blended Laplacian pyramid is not written either: the per-frame path folds it into the
  // reconstruction. Rebuild levels [0, last) with the same kernel the unfused path used. Level
  // `last` is still written per frame, unless it is the only one: that blend goes straight to
  // the caller's output, so it is redone below.
  for (int level = 0; level < last; level++) {
    dim3 grid(
        (context.widths[level] + block.x - 1) / block.x,
        (context.heights[level] + block.y - 1) / block.y,
        context.batchSize);
#define LAUNCH_MATERIALIZE_BLEND(C)                                        \
  FusedBatchedLaplacianBlendKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      context.d_gauss1[level],                                             \
      context.d_gauss1[level + 1],                                         \
      context.d_gauss2[level],                                             \
      context.d_gauss2[level + 1],                                         \
      context.d_maskPyr[level],                                            \
      context.d_blend[level],                                              \
      context.widths[level],                                               \
      context.heights[level],                                              \
      context.widths[level + 1],                                           \
      context.heights[level + 1],                                          \
      context.batchSize)
    DISPATCH_CHANNELS(channels, LAUNCH_MATERIALIZE_BLEND);
#undef LAUNCH_MATERIALIZE_BLEND
    CUDA_CHECK(cudaGetLastError());
  }
  if (last == 0) {
    dim3 grid(
        (context.widths[0] + block.x - 1) / block.x, (context.heights[0] + block.y - 1) / block.y, context.batchSize);
#define LAUNCH_MATERIALIZE_ONLY_LEVEL(C)                     \
  BatchedBlendKernel<T, F_T, C><<<grid, block, 0, stream>>>( \
      context.d_gauss1[0],                                   \
      context.d_gauss2[0],                                   \
      context.d_maskPyr[0],                                  \
      context.d_blend[0],                                    \
      context.widths[0],                                     \
      context.heights[0],                                    \
      context.batchSize)
    DISPATCH_CHANNELS(channels, LAUNCH_MATERIALIZE_ONLY_LEVEL);
#undef LAUNCH_MATERIALIZE_ONLY_LEVEL
    CUDA_CHECK(cudaGetLastError());
  }
  return cudaSuccess;
}

#define INSTANTIATE_CUDA_MATERIALIZE_LAPLACIAN_PYRAMIDS(T)         \
  template cudaError_t cudaMaterializeLaplacianPyramids<T, float>( \
      CudaBatchLaplacianBlendContext<T>& context, int channels, cudaStream_t stream);

INSTANTIATE_CUDA_MATERIALIZE_LAPLACIAN_PYRAMIDS(half)
INSTANTIATE_CUDA_MATERIALIZE_LAPLACIAN_PYRAMIDS(float)
INSTANTIATE_CUDA_MATERIALIZE_LAPLACIAN_PYRAMIDS(unsigned char)

#undef INSTANTIATE_CUDA_MATERIALIZE_LAPLACIAN_PYRAMIDS

//------------------------------------------------------------------------------
// Explicit template instantiations for supported data types.
// The macros are updated to include the extra "channels" parameter.

#define INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND(T)         \
  template cudaError_t cudaBatchedLaplacianBlend<T, float>( \
      const T* h_image1,                                    \
      const T* h_image2,                                    \
      const T* h_mask,                                      \
      T* h_output,                                          \
      int imageWidth,                                       \
      int imageHeight,                                      \
      int channels,                                         \
      int numLevels,                                        \
      int batchSize,                                        \
      cudaStream_t stream);

#define INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_WITH_CONTEXT(T)       \
  template cudaError_t cudaBatchedLaplacianBlendWithContext<T, float>( \
      const T* d_image1,                                               \
      const T* d_image2,                                               \
      const T* d_mask,                                                 \
      T* d_output,                                                     \
      CudaBatchLaplacianBlendContext<T>& context,                      \
      int channels,                                                    \
      cudaStream_t stream,                                             \
      bool cacheMaskPyramid);

INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND(half)
INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND(float)
INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND(unsigned char)
// INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND(__half)
// INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND(__nv_bfloat16)

INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_WITH_CONTEXT(half)
INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_WITH_CONTEXT(float)
INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_WITH_CONTEXT(unsigned char)

#define INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS(T, T_out)       \
  template cudaError_t cudaBatchedLaplacianBlendToCanvas<T, T_out, float>( \
      const T* d_image1,                                                   \
      const T* d_image2,                                                   \
      const T* d_mask,                                                     \
      const CudaSurface<T_out>& canvas,                                    \
      CudaBatchLaplacianBlendContext<T>& context,                          \
      int channels,                                                        \
      cudaStream_t stream,                                                 \
      bool cacheMaskPyramid);

INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS(half, uchar4)
INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS(float, uchar4)

#undef INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_TO_CANVAS
// INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_WITH_CONTEXT(__half)
// INSTANTIATE_CUDA_BATCHED_LAPLACIAN_BLEND_WITH_CONTEXT(__nv_bfloat16)

// -----------------------------------------------------------------------------
// Single-pass alpha composite: level 0 of the Laplacian blend, without the pyramid.
// -----------------------------------------------------------------------------
template <typename T, typename F_T>
cudaError_t cudaBatchedAlphaBlend(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    T* d_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int batchSize,
    cudaStream_t stream) {
  if (!d_image1 || !d_image2 || !d_mask || !d_output)
    return cudaErrorInvalidValue;
  if (imageWidth <= 0 || imageHeight <= 0 || batchSize <= 0 || channels < 1 || channels > 4)
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
#define LAUNCH_ALPHA_BLEND(C)   \
  BatchedBlendKernel<T, F_T, C> \
      <<<grid, block, 0, stream>>>(d_image1, d_image2, d_mask, d_output, imageWidth, imageHeight, batchSize)
  DISPATCH_CHANNELS(channels, LAUNCH_ALPHA_BLEND);
#undef LAUNCH_ALPHA_BLEND
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND(T)         \
  template cudaError_t cudaBatchedAlphaBlend<T, float>( \
      const T* d_image1,                                \
      const T* d_image2,                                \
      const T* d_mask,                                  \
      T* d_output,                                      \
      int imageWidth,                                   \
      int imageHeight,                                  \
      int channels,                                     \
      int batchSize,                                    \
      cudaStream_t stream);

INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND(half)
INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND(float)
INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND(unsigned char)

#undef INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND

template <typename T, typename T_out, typename F_T>
cudaError_t cudaBatchedAlphaBlendToCanvas(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int channels,
    int batchSize,
    cudaStream_t stream) {
  if (!d_image1 || !d_image2 || !d_mask)
    return cudaErrorInvalidValue;
  if (batchSize <= 0 || (channels != 3 && channels != 4))
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, imageWidth, imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
#define LAUNCH_ALPHA_BLEND(C)                       \
  BatchedBlendKernel<T, F_T, C, CudaSurface<T_out>> \
      <<<grid, block, 0, stream>>>(d_image1, d_image2, d_mask, canvas, imageWidth, imageHeight, batchSize)
  DISPATCH_CHANNELS_FOR_OUTPUT(CudaSurface<T_out>, channels, LAUNCH_ALPHA_BLEND);
#undef LAUNCH_ALPHA_BLEND
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS(T, T_out)       \
  template cudaError_t cudaBatchedAlphaBlendToCanvas<T, T_out, float>( \
      const T* d_image1,                                               \
      const T* d_image2,                                               \
      const T* d_mask,                                                 \
      const CudaSurface<T_out>& canvas,                                \
      int imageWidth,                                                  \
      int imageHeight,                                                 \
      int channels,                                                    \
      int batchSize,                                                   \
      cudaStream_t stream);

INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS(half, uchar4)
INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS(float, uchar4)

#undef INSTANTIATE_CUDA_BATCHED_ALPHA_BLEND_TO_CANVAS

// -----------------------------------------------------------------------------
// The alpha composite over cameras that are remapped as they are read; see remapped_pixel().
// -----------------------------------------------------------------------------
template <typename T_in, typename T_compute, typename F_T>
cudaError_t cudaBatchedAlphaBlendRemapped(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_output,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!remap_source_is_valid(image1) || !remap_source_is_valid(image2) || !d_mask || !d_loneTaps || !d_output)
    return cudaErrorInvalidValue;
  if (imageWidth <= 0 || imageHeight <= 0 || batchSize <= 0)
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernel<T, F_T, kChannels, T*, RemapSource<T_in>>
      <<<grid, block, 0, stream>>>(image1, image2, d_mask, d_output, imageWidth, imageHeight, batchSize, d_loneTaps);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

template <typename T_in, typename T_compute, typename T_out, typename F_T>
cudaError_t cudaBatchedAlphaBlendRemappedToCanvas(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream) {
  using T = BaseScalar_t<T_compute>;
  constexpr int kChannels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  if (!remap_source_is_valid(image1) || !remap_source_is_valid(image2) || !d_mask || !d_loneTaps || batchSize <= 0)
    return cudaErrorInvalidValue;
  if (!canvas_fits(canvas, imageWidth, imageHeight))
    return cudaErrorInvalidValue;

  dim3 block(32, 4);
  dim3 grid((imageWidth + block.x - 1) / block.x, (imageHeight + block.y - 1) / block.y, batchSize);
  BatchedBlendKernel<T, F_T, kChannels, CudaSurface<T_out>, RemapSource<T_in>>
      <<<grid, block, 0, stream>>>(image1, image2, d_mask, canvas, imageWidth, imageHeight, batchSize, d_loneTaps);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

#define INSTANTIATE_ALPHA_BLEND_REMAPPED(T_in, T_compute)                     \
  template cudaError_t cudaBatchedAlphaBlendRemapped<T_in, T_compute, float>( \
      const RemapSource<T_in>&,                                               \
      const RemapSource<T_in>&,                                               \
      const BaseScalar_t<T_compute>*,                                         \
      const int*,                                                             \
      BaseScalar_t<T_compute>*,                                               \
      int,                                                                    \
      int,                                                                    \
      int,                                                                    \
      cudaStream_t);
#define INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS(T_in, T_compute)                           \
  template cudaError_t cudaBatchedAlphaBlendRemappedToCanvas<T_in, T_compute, uchar4, float>( \
      const RemapSource<T_in>&,                                                               \
      const RemapSource<T_in>&,                                                               \
      const BaseScalar_t<T_compute>*,                                                         \
      const int*,                                                                             \
      const CudaSurface<uchar4>&,                                                             \
      int,                                                                                    \
      int,                                                                                    \
      int,                                                                                    \
      cudaStream_t);

CUPANO_REMAPPED_ALPHA_PAIRS(INSTANTIATE_ALPHA_BLEND_REMAPPED)
CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS(INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS)

#undef INSTANTIATE_ALPHA_BLEND_REMAPPED_TO_CANVAS
#undef INSTANTIATE_ALPHA_BLEND_REMAPPED
