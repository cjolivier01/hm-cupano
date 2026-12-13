// cudaBlendN.h
#pragma once

#include <cupano/gpu/cudaStreamFence.h>

#include <cupano/gpu/gpu_runtime.h>
#include <array>
#include <cassert>
#include <vector>

/**
 * @brief Context for batched Laplacian blending of N_IMAGES inputs.
 *
 * Retains three device-pointer arrays, allocated on the first processing stream,
 * so subsequent calls need no malloc/free of pointer lists.
 */
template <typename T, int N_IMAGES>
struct CudaBatchLaplacianBlendContextN {
  static_assert(N_IMAGES >= 1 && N_IMAGES <= 256, "N_IMAGES must be in [1..256]");

  int numLevels;
  const int imageWidth;
  const int imageHeight;
  const int batchSize;
  // Destructive scratch mode: writable inputs must be refilled before every call.
  const bool reuseInputs;
  hm::gpu::CudaStreamFence completion;
  size_t allocation_size{0};

  // Pyramid dimensions per level
  std::vector<int> widths;
  std::vector<int> heights;

  // Gaussian pyramids for N_IMAGES inputs
  std::array<std::vector<T*>, N_IMAGES> d_gauss;
  // Mask pyramid: [H x W x N_IMAGES]
  std::vector<T*> d_maskPyr;
  // Laplacian pyramids for N_IMAGES inputs, plus their blend.
  //
  // The per-frame path fuses the Laplacian into the blend and the blend into the reconstruction,
  // so in a standard workspace these are allocated and written only where something still reads
  // them: d_blend[numLevels - 1], the coarsest level, which is the reconstruction's seed. Every
  // other entry stays null - there is no N-image counterpart to
  // cudaMaterializeLaplacianPyramids() to fill them on demand. A compact workspace aliases all of
  // them onto the Gaussian scratch instead; see reuseInputs.
  std::array<std::vector<T*>, N_IMAGES> d_lap;
  std::vector<T*> d_blend;
  // Reconstruction scratch buffers (levels > 0); level 0 uses caller output pointer
  std::vector<T*> d_reconstruct;

  bool initialized{false};

  // Host-side pointer lists (length = N_IMAGES)
  std::array<const T*, N_IMAGES> h_ptrsA{};
  std::array<const T*, N_IMAGES> h_ptrsB{};
  std::array<T*, N_IMAGES> h_ptrsC{};

  // Device-side pointer lists (length = N_IMAGES), refilled per level from the host lists above.
  // The fused kernels produce the Laplacian and the blend in registers and write a single
  // destination, so neither has a per-image output table any more.
  const T** d_ptrsA{nullptr}; // downsample IN / Gaussian HIGH / the blend's N contributors
  const T** d_ptrsB{nullptr}; // Gaussian LOW
  T** d_ptrsC{nullptr}; // downsample OUT

  CudaBatchLaplacianBlendContextN(int w, int h, int levels, int batch, bool reuse_inputs = false)
      : numLevels(levels),
        imageWidth(w),
        imageHeight(h),
        batchSize(batch),
        reuseInputs(reuse_inputs),
        widths(levels),
        heights(levels),
        d_gauss(),
        d_maskPyr(levels, nullptr),
        d_lap(),
        d_blend(levels, nullptr),
        d_reconstruct(levels, nullptr) {
    for (int i = 0; i < N_IMAGES; ++i) {
      d_gauss[i].assign(levels, nullptr);
      d_lap[i].assign(levels, nullptr);
    }
  }

  static void maybeCudaFree(void* p) {
    if (p)
      cudaFreeAsync(p, 0);
  }

  ~CudaBatchLaplacianBlendContextN() {
    completion.order_cleanup();
    // free pyramids & masks as before...
    for (int lvl = 0; lvl < numLevels; ++lvl) {
      for (int i = 0; i < N_IMAGES; ++i) {
        if (!reuseInputs)
          maybeCudaFree(d_lap[i][lvl]);
      }
      if (!reuseInputs)
        maybeCudaFree(d_blend[lvl]);
      if (lvl > 0) {
        for (int i = 0; i < N_IMAGES; ++i) {
          maybeCudaFree(d_gauss[i][lvl]);
        }
        maybeCudaFree(d_maskPyr[lvl]);
        if (!reuseInputs)
          maybeCudaFree(d_reconstruct[lvl]);
      }
    }
    // free our pointer‐lists
    maybeCudaFree(const_cast<T**>(d_ptrsA));
    maybeCudaFree(const_cast<T**>(d_ptrsB));
    maybeCudaFree(d_ptrsC);
  }
};
// -----------------------------------------------------------------------------
// Kernel declarations
// -----------------------------------------------------------------------------
#if 0
template <typename T, typename F_T = float, int N_IMAGES, int CHANNELS>
__global__ void FusedBatchedDownsampleKernelN(
    const T* const* inputs,
    int inW,
    int inH,
    T* const* outputs,
    int outW,
    int outH,
    int batchSize);

template <typename T, typename F_T = float, int N_IMAGES, int CHANNELS>
__global__ void BatchedComputeLaplacianKernelN(
    const T* const* highImgs,
    int highW,
    int highH,
    const T* const* lowImgs,
    int lowW,
    int lowH,
    T* const* lapImgs,
    int batchSize);

template <typename T, typename F_T = float, int N_IMAGES, int CHANNELS>
__global__ void BatchedBlendKernelN(
    const T* const* lapImgs,
    const T* mask, // H×W×N_IMAGES
    T* out, // batch×H×W×CHANNELS
    int width,
    int height,
    int batchSize);

template <typename T, typename F_T = float, int N_IMAGES, int CHANNELS>
__global__ void BatchedReconstructKernelN(
    const T* const* lowImgs,
    int lowW,
    int lowH,
    T* const* lapImgs,
    int highW,
    int highH,
    T* out,
    int batchSize);
#endif
// -----------------------------------------------------------------------------
// Host API declarations
// -----------------------------------------------------------------------------

/**
 * @brief Batched Laplacian blend N_IMAGES inputs (alloc+free internally).
 *
 * @param h_imagePtrs Host pointers to each input batch image array.
 *                    Each pointer refers to batch×H×W×CHANNELS elements.
 * @param h_mask      Host pointer to mask array H×W×N_IMAGES.
 * @param h_output    Host pointer to output array batch×H×W×CHANNELS.
 * @param imageWidth  Width of full-res images.
 * @param imageHeight Height of full-res images.
 * @param maxLevels   Number of pyramid levels. Fewer are built on a small image: the pyramid stops
 *                    before a level under 2 pixels on a side, where
 *                    cudaBatchedLaplacianBlendWithContextN() builds that level and stops after it.
 * @param batchSize   Number of images per batch.
 * @param stream      CUDA stream to use.
 */
template <typename T, typename F_T = float, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedLaplacianBlendN(
    const std::vector<const T*>& h_imagePtrs,
    const T* h_mask,
    T* h_output,
    int imageWidth,
    int imageHeight,
    int maxLevels,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief Batched Laplacian blend using a pre-allocated context.
 *
 * @param d_imagePtrs Device pointers to each input batch image array.
 * @param d_mask      Device pointer to mask array H×W×N_IMAGES.
 * @param d_output    Device pointer for output array batch×H×W×CHANNELS.
 * @param context     Pre-initialized CudaBatchLaplacianBlendContextN.
 * @param stream      CUDA stream to use.
 * @param cacheMaskPyramid Whether to reuse derived mask levels while the mask pointer is unchanged.
 *                         Defaults to false to preserve the API's per-call mask update behavior.
 *                         Pass false after mutating a mask allocation in place.
 */
template <typename T, typename F_T = float, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedLaplacianBlendWithContextN(
    const std::vector<const T*>& d_imagePtrs,
    const T* d_mask,
    T* d_output,
    CudaBatchLaplacianBlendContextN<T, N_IMAGES>& context,
    cudaStream_t stream = 0,
    bool cacheMaskPyramid = false);

/**
 * @brief Single-pass weighted alpha composite of N_IMAGES inputs.
 *
 * This is the level-0 blend of the Laplacian path run once at full resolution: the same kernel, the
 * same mask layout, and the same alpha-validity semantics, with no pyramid, no context and no
 * device allocation. With a feathered mask it produces a crossfade confined to the seam; with a
 * one-hot mask it reproduces the hard seam.
 *
 * @param d_imagePtrs Device array of N_IMAGES device pointers, each to batch*H*W*CHANNELS elements.
 *                    Owned by the caller, who must keep it populated; nothing is copied per call.
 * @param d_mask      Device pointer to per-camera weights, [H x W x N_IMAGES], not batched. Weights
 *                    need not be normalized for this kernel, which normalizes per pixel. The
 *                    Vulkan backend behind the same declaration normalizes only at
 *                    `CHANNELS == 4`, so a caller that may run on it with three channels should
 *                    normalize on the host, as the alpha feather does.
 * @param d_output    Device pointer to batch*H*W*CHANNELS elements. May alias one of the inputs:
 *                    each thread reads every pixel it needs before it writes.
 * @param stream      CUDA stream to use.
 */
template <typename T, typename F_T = float, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedAlphaBlendN(
    const T* const* d_imagePtrs,
    const T* d_mask,
    T* d_output,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream = 0);
