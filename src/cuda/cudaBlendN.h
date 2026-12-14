// cudaBlendN.h
#pragma once

#include <cupano/gpu/cudaStreamFence.h>

#include "cupano/cuda/cudaTypes.h"

#include <cupano/gpu/gpu_runtime.h>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

/**
 * @brief Context for batched Laplacian blending of N_IMAGES inputs.
 *
 * Retains one table of device pointers, allocated with the levels (allocateLevels()) and filled
 * on the first processing stream. Later calls allocate nothing, and upload only the table's
 * level-0 row, and that only when the caller passes different images; see d_levelPtrs.
 */
template <typename T, int N_IMAGES>
struct CudaBatchLaplacianBlendContextN {
  static_assert(N_IMAGES >= 1 && N_IMAGES <= 256, "N_IMAGES must be in [1..256]");

  int numLevels;
  const int imageWidth;
  const int imageHeight;
  const int batchSize;
  // Destructive scratch mode: writable inputs must be refilled before every call.
  //
  // What it writes is the first image: the blend and the reconstruction run in place over that
  // image and its pyramid. The other images are only read, and their levels are written by the
  // downsample alone, each call, inside each image's extent. The stitcher counts on the first of
  // those to leave their scratch uncleared between frames.
  //
  // With one level there is no pyramid to run over and not even the first image is written: the
  // blend reads the images and writes the output. The stitcher counts on that too, and leaves
  // the first image's scratch uncleared after a one-level blend that wrote the canvas.
  const bool reuseInputs;
  // Where each image can be non-zero at full resolution, one entry per image.
  //
  // A caller that knows an image is zero outside a rectangle - every channel, alpha included, on
  // every call - can say so here before the first blend, and the Gaussian pyramid is then built
  // only inside it. Past the rectangle a level would average zeros to zero; the first blend
  // clears the level buffers once and nothing else writes them, so the result is the same
  // without the work.
  // Defaults to the whole image. Latched by the first blend; an entry made larger after that
  // fails the blend with cudaErrorInvalidValue, and one made smaller changes nothing. With
  // reuseInputs set, the first image is built whole all the same: the blend runs in place over
  // its levels, so they do not stay zero.
  std::array<ImageExtent, N_IMAGES> imageExtents;
  // imageExtents carried down the pyramid, one per level; filled in by the first blend.
  std::array<std::vector<ImageExtent>, N_IMAGES> levelExtents;
  hm::gpu::CudaStreamFence completion;
  size_t allocation_size{0};
  // Channels the level buffers are sized for; 0 before allocateLevels().
  int allocatedChannels{0};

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
  // them: d_blend[numLevels - 1], the coarsest level, which is also that level's reconstruction
  // and is read as such where it lies - d_reconstruct[numLevels - 1] is the same buffer. A
  // one-level context has no such level: its blend is the output. Every other entry stays null -
  // there is no N-image counterpart to cudaMaterializeLaplacianPyramids() to fill them on
  // demand. A compact workspace aliases all of them onto the Gaussian scratch instead; see
  // reuseInputs.
  std::array<std::vector<T*>, N_IMAGES> d_lap;
  std::vector<T*> d_blend;
  // Reconstruction scratch buffers for the levels above 0. Level 0 is reconstructed straight
  // into the output each call is passed; that pointer is not kept, and entry 0 stays null.
  std::vector<T*> d_reconstruct;

  bool initialized{false};

  // Every level's image pointers, level after level: entries [lvl * N_IMAGES, (lvl + 1) * N_IMAGES)
  // are d_gauss[0..N_IMAGES)[lvl]. A kernel is handed the row of each level it reads or writes.
  // The rows above level 0 never change once the pyramids are allocated, so the device copy is
  // uploaded by the first call and after that only when the caller passes different images.
  std::vector<T*> h_levelPtrs;
  T** d_levelPtrs{nullptr};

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
      imageExtents[i] = ImageExtent{0, 0, w, h};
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
        // The coarsest level is reconstructed where it was blended, in d_blend.
        if (!reuseInputs && d_reconstruct[lvl] != d_blend[lvl])
          maybeCudaFree(d_reconstruct[lvl]);
      }
    }
    // free our pointer table
    maybeCudaFree(d_levelPtrs);
  }

  /**
   * @brief numLevels as allocateLevels() leaves it: lowered to what the image has room for. A
   *        level is halved only while both its sides are at least two pixels.
   *
   * A first blend that was not asked for its levels ahead reads this before it allocates them. A
   * count the image lowers to one is a single pass, which reads no scratch buffer.
   */
  int levelsThatFit() const {
    constexpr int kSmallestAllowableSide = 2;
    int width = imageWidth, height = imageHeight;
    for (int lvl = 1; lvl < numLevels; ++lvl) {
      if (width < kSmallestAllowableSide || height < kSmallestAllowableSide)
        return lvl;
      width = (width + 1) / 2;
      height = (height + 1) / 2;
    }
    return numLevels;
  }

  /**
   * @brief Sets the level sizes and asks the device for every buffer the blends keep that is not
   *        there yet, the table of level pointers included, for images of `channels` channels.
   *        Everything said of CudaBatchLaplacianBlendContext::allocateLevels() holds here.
   *
   * As the first blend does, this lowers numLevels to what the image has room for.
   */
  cudaError_t allocateLevels(int channels, cudaStream_t stream = nullptr) {
    if (channels < 1 || channels > 4 || numLevels < 1 || (allocatedChannels && allocatedChannels != channels))
      return cudaErrorInvalidValue;
    cudaError_t status = completion.initialize();
    if (status != cudaSuccess)
      return status;
    hm::gpu::CudaStreamFence::RecordOnExit record_completion(completion, stream);
    allocatedChannels = channels;
    const int fit = levelsThatFit();
    if (fit < numLevels) {
      std::fprintf(stderr, "Adjusting max levels from %d to %d\n", numLevels, fit);
      numLevels = fit;
    }
    widths[0] = imageWidth;
    heights[0] = imageHeight;
    for (int lvl = 1; lvl < numLevels; ++lvl) {
      widths[lvl] = (widths[lvl - 1] + 1) / 2;
      heights[lvl] = (heights[lvl - 1] + 1) / 2;
    }
    widths.resize(numLevels);
    heights.resize(numLevels);
    // allocation_size is the levels'; the pointer table has never been counted in it.
    const auto allocate = [&](auto*& buffer, size_t bytes, bool counted = true) {
      if (buffer || status != cudaSuccess)
        return;
      status = cudaMallocAsync(reinterpret_cast<void**>(&buffer), bytes, stream);
      if (status != cudaSuccess)
        buffer = nullptr;
      else if (counted)
        allocation_size += bytes;
    };
    const int last = numLevels - 1;
    for (int lvl = 1; lvl <= last; ++lvl) {
      const size_t pixels = static_cast<size_t>(widths[lvl]) * heights[lvl];
      const size_t sizeImg = pixels * channels * batchSize * sizeof(T);
      // Only the deepest blended level. A standard workspace builds each image's Laplacian in
      // registers and folds every finer blended level into the reconstruction, so d_lap and the
      // finer d_blend levels are written by nothing: N + 1 pyramids that used to be allocated
      // and left untouched, which at N == 6 is better than nine full-resolution frames. With a
      // single level even the deepest one is the output.
      if (!reuseInputs && lvl == last)
        allocate(d_blend[lvl], sizeImg);
      allocate(d_maskPyr[lvl], pixels * N_IMAGES * sizeof(T));
      for (int i = 0; i < N_IMAGES; ++i)
        allocate(d_gauss[i][lvl], sizeImg);
      // A standard workspace reconstructs every level but the coarsest, which stays where it was
      // blended, into a buffer of its own. A compact one reconstructs over the first image's.
      if (!reuseInputs && lvl < last)
        allocate(d_reconstruct[lvl], sizeImg);
    }
    allocate(d_levelPtrs, static_cast<size_t>(numLevels) * N_IMAGES * sizeof(T*), /*counted=*/false);
    return status;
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
 * @param d_output    Device pointer for output array batch×H×W×CHANNELS. A null one is refused
 *                    with cudaErrorInvalidValue, by the Vulkan mirror as well.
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
 * @brief cudaBatchedLaplacianBlendWithContextN() with the result written to a canvas of another
 *        pixel type.
 *
 * The blend's last kernel converts each finished pixel and stores it in @p canvas, where the
 * other entry point stores it in a flat buffer of `T` that the caller then converts in a pass of
 * its own. The conversion is perform_cast<T_out>, the one copy_roi_batched() makes, applied to the
 * same value, so @p canvas ends up byte for byte as that copy would leave it.
 *
 * Everything said of cudaBatchedLaplacianBlendWithContextN() holds, and the two can be called on
 * the same @p context in any order. Instantiated for `T` in {float, __half}, `T_out = uchar4`,
 * N_IMAGES in [2, 8] and CHANNELS in {3, 4}.
 *
 * @param canvas One image per batch entry, `context.imageWidth` by `context.imageHeight`
 *        exactly; rows may be padded. Not an alias of any input.
 */
template <typename T, typename T_out, typename F_T = float, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedLaplacianBlendToCanvasN(
    const std::vector<const T*>& d_imagePtrs,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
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

/**
 * @brief cudaBatchedAlphaBlendN() with the result written to a canvas of another pixel type; see
 *        cudaBatchedLaplacianBlendToCanvasN().
 *
 * @param canvas One image per batch entry, @p imageWidth by @p imageHeight exactly; rows may be
 *        padded. Not an alias of any input.
 */
template <typename T, typename T_out, typename F_T = float, int N_IMAGES, int CHANNELS>
cudaError_t cudaBatchedAlphaBlendToCanvasN(
    const T* const* d_imagePtrs,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief The lone-camera map (kNoLoneCamera, cudaTypes.h) of an N-camera blend mask.
 *
 * The one camera with a weight other than zero, where there is one and its weight is above zero,
 * which is BatchedBlendKernelN's own test for a camera with all the weight; kNoLoneCamera
 * elsewhere.
 *
 * @param weights `cameras` weights a pixel as the device holds them, widened to float: for a half
 *                mask the halves, not the floats they were rounded from.
 * @param pixels  How many pixels.
 * @param cameras How many cameras, at most 254.
 */
inline std::vector<unsigned char> cudaLoneCameraMapN(const float* weights, size_t pixels, int cameras) {
  std::vector<unsigned char> map(pixels, kNoLoneCamera);
  for (size_t i = 0; i < pixels; ++i) {
    int only = -1;
    int contributors = 0;
    float only_weight = 0.0f;
    for (int c = 0; c < cameras; ++c) {
      const float w = weights[i * cameras + c];
      if (w != 0.0f) {
        only = c;
        only_weight = w;
        ++contributors;
      }
    }
    if (contributors == 1 && only_weight > 0.0f) {
      map[i] = static_cast<unsigned char>(only);
    }
  }
  return map;
}

/**
 * @brief cudaBatchedAlphaBlendN() over N cameras that are remapped as they are read; see
 *        cudaBatchedAlphaBlendRemapped(). N_IMAGES in [2..8].
 *
 * @param images   The cameras, by value: nothing has to outlive the call but what they point to.
 * @param d_mask   N_IMAGES weights per canvas pixel, [H x W x N_IMAGES], not batched.
 * @param d_loneTaps cudaLoneTaps() of cudaLoneCameraMapN() of that mask and of these cameras'
 *                 maps, [H x W], on the device.
 * @param d_output batch*H*W*channels scalars of @p T_compute.
 */
template <typename T_in, typename T_compute, int N_IMAGES, typename F_T = float>
cudaError_t cudaBatchedAlphaBlendRemappedN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_output,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedAlphaBlendRemappedN() with the result written to a canvas of another pixel
 *        type; see cudaBatchedAlphaBlendToCanvasN().
 */
template <typename T_in, typename T_compute, typename T_out, int N_IMAGES, typename F_T = float>
cudaError_t cudaBatchedAlphaBlendRemappedToCanvasN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedLaplacianBlendWithContextN() over N cameras that are remapped as they are
 *        read; the N-image cudaBatchedLaplacianBlendRemapped(). N_IMAGES in [2..8].
 *
 * The result is the one a remap of each camera into a buffer of its own, clear outside the
 * camera's remap grid, followed by cudaBatchedLaplacianBlendWithContextN() would give - the same
 * bits - without the remap passes. Level 1 of each Gaussian pyramid is averaged straight from the
 * camera's frames, through its maps, and the kernel that produces level 0 takes its
 * full-resolution pixel from the frame the lone-tap table names.
 *
 * An N-image context binds level 0 on every call, so one context can serve this and the flat
 * entry points in any order.
 *
 * Compiled for the pixel types in CUPANO_REMAPPED_ALPHA_PAIRS (cudaUtils.cuh).
 *
 * @param images    The cameras, by value: nothing has to outlive the call but what they point to.
 * @param d_mask    N_IMAGES weights per canvas pixel, [H x W x N_IMAGES], not batched.
 * @param d_loneTaps cudaLoneTaps() of cudaLoneCameraMapN() of that mask and of these cameras'
 *                  maps, [H x W], on the device.
 * @param d_scratch batch*H*W*channels scalars a compact context (reuseInputs) of more than one
 *                  level blends level 0 into before it reconstructs. It may be @p d_output and is
 *                  none of the cameras' frames. No other context reads it, and it may be null
 *                  there.
 * @param d_output  batch*H*W*channels scalars of @p T_compute.
 */
template <typename T_in, typename T_compute, int N_IMAGES, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendRemappedN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    BaseScalar_t<T_compute>* d_output,
    CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, N_IMAGES>& context,
    cudaStream_t stream = 0,
    bool cacheMaskPyramid = false);

/**
 * @brief cudaBatchedLaplacianBlendRemappedN() with the result written to a canvas of another
 *        pixel type; see cudaBatchedLaplacianBlendToCanvasN(). Compiled for the pixel types in
 *        CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS.
 */
template <typename T_in, typename T_compute, typename T_out, int N_IMAGES, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendRemappedToCanvasN(
    const RemapSources<T_in, N_IMAGES>& images,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, N_IMAGES>& context,
    cudaStream_t stream = 0,
    bool cacheMaskPyramid = false);
