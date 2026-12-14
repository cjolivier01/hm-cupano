/**
 * @file cudaBlend.h
 * @brief CUDA-accelerated batched Laplacian blending.
 *
 * This header defines the types, host functions, and templated CUDA kernels for
 * performing batched Laplacian blending on images. The blending process builds
 * Gaussian and Laplacian pyramids for two input image sets and a single shared mask,
 * blends the Laplacian pyramids, and then reconstructs the final blended images.
 *
 * The implementation supports different image data types (e.g. float, unsigned char,
 * __half, __nv_bfloat16) and uses CUDA streams for asynchronous execution.
 */

#pragma once

#include <cupano/gpu/cudaStreamFence.h>

#include "src/pano/cudaMat.h"
#include "src/utils/showImage.h"

#include <cupano/gpu/gpu_runtime.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

/**
 * @brief Context structure for batched Laplacian blending on images.
 *
 * This templated structure stores the parameters and device pointers required for
 * batched Laplacian blending. It maintains device memory for the Gaussian pyramid levels and
 * for the reconstruction results. The Laplacian pyramids and the finer blended levels are
 * produced in registers by the fused per-frame path and are not allocated at all in a standard
 * workspace; see d_lap1 below and cudaMaterializeLaplacianPyramids().
 *
 * Note that the level-0 device pointers (for the original full-resolution images and mask)
 * are expected to be managed externally (by the caller) and are not freed in the destructor.
 *
 * @tparam T The data type for the images (e.g. float, unsigned char, __half, __nv_bfloat16).
 */
template <typename T>
struct CudaBatchLaplacianBlendContext {
  /**
   * @brief Constructor.
   *
   * Initializes the context with the full-resolution image dimensions, the number of pyramid
   * levels, and the batch size. The vectors holding device pointers for each pyramid level
   * are pre-sized to the number of levels.
   *
   * @param image_width Width of the full-resolution image.
   * @param image_height Height of the full-resolution image.
   * @param num_levels Number of pyramid levels to build.
   * @param batch_size Number of images in the batch.
   */
  CudaBatchLaplacianBlendContext(
      int image_width,
      int image_height,
      int num_levels,
      int batch_size,
      bool reuse_inputs = false)
      : numLevels(num_levels),
        imageWidth(image_width),
        imageHeight(image_height),
        batchSize(batch_size),
        reuseInputs(reuse_inputs),
        imageExtents{ImageExtent{0, 0, image_width, image_height}, ImageExtent{0, 0, image_width, image_height}},
        widths(num_levels),
        heights(num_levels),
        d_gauss1(num_levels, nullptr),
        d_gauss2(num_levels, nullptr),
        d_maskPyr(num_levels, nullptr),
        d_lap1(num_levels, nullptr),
        d_lap2(num_levels, nullptr),
        d_blend(num_levels, nullptr),
        d_resonstruct(num_levels, nullptr) {}

  /**
   * @brief Helper function to free a CUDA pointer if it is non-null.
   *
   * This function wraps cudaFreeAsync in a null-check.
   *
   * @param p Device pointer to free.
   */
  static void maybeCudaFree(void* p) {
    if (p) {
      cudaFreeAsync(p, 0);
    }
  }

  /**
   * @brief Destructor.
   *
   * Frees all allocated device memory for the pyramid levels (except level 0, which is assumed
   * to be managed by user code). It iterates over each pyramid level and releases memory for the
   * Laplacian, blend, and reconstruction buffers. For levels greater than zero, the Gaussian and
   * mask pyramid arrays are also freed.
   */
  ~CudaBatchLaplacianBlendContext() {
    completion.order_cleanup();
    for (int level = 0; level < numLevels; level++) {
      if (!reuseInputs) {
        maybeCudaFree(d_lap1[level]);
        maybeCudaFree(d_lap2[level]);
        maybeCudaFree(d_blend[level]);
      }
      if (level) {
        // Level 0 pointers are owned by user code (latched from the initializing call's arguments)
        maybeCudaFree(d_gauss1[level]);
        maybeCudaFree(d_gauss2[level]);
        maybeCudaFree(d_maskPyr[level]);
        // The coarsest level is reconstructed where it was blended, in d_blend.
        if (!reuseInputs && d_resonstruct[level] != d_blend[level])
          maybeCudaFree(d_resonstruct[level]);
      }
    }
  }

  /**
   * @brief Sets the level sizes and asks the device for every buffer the blends keep that is not
   *        there yet, for images of `channels` channels.
   *
   * The first blend does this. A caller with something else to ask the device for, which it could
   * go without, does it before that: a stitcher asks for its pyramid and then for its tap table,
   * so that a device with room for one of the two refuses the table. Left to the first frame, the
   * levels would be refused after the table had been given.
   *
   * A buffer that is there is left alone, so the first blend after this asks for nothing, one
   * after a call that was refused part of the way asks for the rest, and the total is what the
   * first blend alone allocates. Nothing is written to. Level 0, the aliases of a compact
   * workspace and `initialized` are still the first blend's to set, and that blend can be of
   * either kind.
   *
   * @param channels What the blends will be given. The buffers are sized for it, so any other
   *                 count, here or in the first blend, is cudaErrorInvalidValue from then on.
   * @param stream   The stream the allocations are ordered on. A first blend on another stream
   *                 has to be ordered behind this call, as any two calls on a context are.
   * @return cudaSuccess, or what the device said to the first request it refused.
   */
  cudaError_t allocateLevels(int channels, cudaStream_t stream = nullptr) {
    if (channels < 1 || channels > 4 || numLevels < 1 || (allocatedChannels && allocatedChannels != channels))
      return cudaErrorInvalidValue;
    cudaError_t status = completion.initialize();
    if (status != cudaSuccess)
      return status;
    hm::gpu::CudaStreamFence::RecordOnExit record_completion(completion, stream);
    allocatedChannels = channels;
    widths[0] = imageWidth;
    heights[0] = imageHeight;
    for (int level = 1; level < numLevels; level++) {
      widths[level] = (widths[level - 1] + 1) / 2;
      heights[level] = (heights[level - 1] + 1) / 2;
      assert(widths[level] && heights[level]);
    }
    const auto allocate = [&](T*& buffer, size_t bytes) {
      if (buffer || status != cudaSuccess)
        return;
      status = cudaMallocAsync(reinterpret_cast<void**>(&buffer), bytes, stream);
      if (status == cudaSuccess)
        allocation_size += bytes;
      else
        buffer = nullptr;
    };
    const int last = numLevels - 1;
    for (int level = 1; level <= last; level++) {
      const size_t pixels = static_cast<size_t>(widths[level]) * heights[level];
      const size_t sizeRGB = pixels * channels * batchSize * sizeof(T);
      // A standard workspace no longer materializes the Laplacian pyramids, and it only writes
      // the deepest blended level, so those buffers are not allocated: three pyramids' worth,
      // about four full-resolution frames. cudaMaterializeLaplacianPyramids() allocates what it
      // needs when a diagnostic asks for them. With a single level even that one is the output.
      if (!reuseInputs && level == last)
        allocate(d_blend[level], sizeRGB);
      allocate(d_maskPyr[level], pixels * sizeof(T));
      allocate(d_gauss1[level], sizeRGB);
      allocate(d_gauss2[level], sizeRGB);
      // A standard workspace reconstructs every level but the coarsest, which stays where it was
      // blended, into a buffer of its own. A compact one reconstructs over image 1's levels.
      if (!reuseInputs && level < last)
        allocate(d_resonstruct[level], sizeRGB);
    }
    return status;
  }

  const int numLevels; ///< Number of pyramid levels.
  const int imageWidth; ///< Width of the full-resolution image.
  const int imageHeight; ///< Height of the full-resolution image.
  const int batchSize; ///< Number of images in the batch.
  // Opt-in destructive scratch mode: image inputs must be writable and refilled before every call.
  // Gaussian, Laplacian, blend, and reconstruction values are not retained for diagnostics.
  //
  // What it writes is image 1: the blend and the reconstruction run in place over that image and
  // its pyramid. Image 2 is only read, and its levels are written by the downsample alone, each
  // call, inside the image's extent. The stitcher counts on the first of those to leave image
  // 2's scratch uncleared between frames.
  //
  // With one level there is no pyramid to run over and not even image 1 is written: the blend
  // reads both images and writes the output. The stitcher counts on that too, and leaves image
  // 1's scratch uncleared after a one-level blend that wrote the canvas.
  const bool reuseInputs;
  /// Where each image can be non-zero at full resolution: [0] for image 1, [1] for image 2.
  ///
  /// A caller that knows an image is zero outside a rectangle - every channel, alpha included, on
  /// every call - can say so here before the first blend, and the Gaussian pyramid is then built
  /// only inside it. Past the rectangle a level would average zeros to zero; the first blend
  /// clears the level buffers once and nothing else writes them, so the result is the same
  /// without the work.
  /// Defaults to the whole image. Latched by the first blend, like the level-0 pointers; an
  /// entry made larger after that fails the blend with cudaErrorInvalidValue, and one made
  /// smaller changes nothing. With reuseInputs set, image 1 is built whole all the same: the
  /// blend runs in place over its levels, so they do not stay zero.
  std::array<ImageExtent, 2> imageExtents;
  /// imageExtents carried down the pyramid, one per level; filled in by the first blend.
  std::array<std::vector<ImageExtent>, 2> levelExtents;
  hm::gpu::CudaStreamFence completion;
  size_t allocation_size{0}; ///< Total allocated device memory size (in bytes).
  int allocatedChannels{0}; ///< Channels the level buffers are sized for; 0 before allocateLevels().

  std::vector<int> widths; ///< Width of images at each pyramid level.
  std::vector<int> heights; ///< Height of images at each pyramid level.
  std::vector<T*> d_gauss1; ///< Device pointers for the Gaussian pyramid (first image set).
  std::vector<T*> d_gauss2; ///< Device pointers for the Gaussian pyramid (second image set).
  std::vector<T*> d_maskPyr; ///< Device pointers for the downsampled shared mask.
  /// Device pointers for the Laplacian pyramids and the blended Laplacian pyramid.
  ///
  /// The per-frame path fuses the Laplacian into the blend and the blend into the reconstruction,
  /// so in a standard workspace these are allocated and written only where something still reads
  /// them: d_blend[numLevels - 1], the coarsest level, which is also that level's reconstruction
  /// and is read as such where it lies - d_resonstruct[numLevels - 1] is the same buffer. A
  /// one-level context has no such level: its blend is the output. Every other entry stays null
  /// until cudaMaterializeLaplacianPyramids() fills it on demand. A compact workspace aliases all
  /// of them onto the Gaussian scratch instead; see reuseInputs.
  std::vector<T*> d_lap1; ///< First image set.
  std::vector<T*> d_lap2; ///< Second image set.
  std::vector<T*> d_blend; ///< Blend of the two.
  /// Device pointers for temporary reconstruction buffers. Level 0 is the caller's output, which
  /// is not kept, so [0] stays null.
  std::vector<T*> d_resonstruct;
  bool initialized{false}; ///< Flag indicating whether the context has been initialized.

  // Must link to utils for this
  inline void displayPyramids(int channels, float scale, bool wait) const;

  void show_image(
      const std::string& label,
      const std::vector<T*>& vec_d_ptrs,
      int level,
      int channels,
      bool wait,
      float scale = 0.0f,
      bool squish = false);
  void show_image(
      const std::string& label,
      const T* vec_d_ptrs,
      int level,
      int channels,
      bool wait,
      float scale = 0.0f,
      bool squish = false);

  cv::Mat download(const std::vector<T*>& vec_d_ptrs, int level, int channels) const;
};

template <typename T>
cv::Mat CudaBatchLaplacianBlendContext<T>::download(const std::vector<T*>& vec_d_ptrs, int level, int channels) const {
  T* d_ptr = vec_d_ptrs.at(level);
  // A standard workspace leaves most of the Laplacian and blend levels unallocated; see d_lap1.
  if (!d_ptr)
    return {};
  if (channels == 3) {
    assert(sizeof(T) * channels == sizeof(float3));
    hm::CudaMat<float3> mat((float3*)d_ptr, 1, widths.at(level), heights.at(level));
    return mat.download();
  } else {
    assert(sizeof(T) * channels == sizeof(float4));
    hm::CudaMat<float4> mat((float4*)d_ptr, 1, widths.at(level), heights.at(level));
    return mat.download();
  }
}

template <typename T>
inline void CudaBatchLaplacianBlendContext<T>::show_image(
    const std::string& label,
    const T* d_ptr,
    int level,
    int channels,
    bool wait,
    float scale,
    bool squish) {
  // A standard workspace leaves most of the Laplacian and blend levels unallocated; see d_lap1.
  if (!d_ptr)
    return;
  if (channels == 3) {
    assert(sizeof(T) * channels == sizeof(float3));
    hm::CudaMat<float3> mat((float3*)d_ptr, 1, widths.at(level), heights.at(level));
    hm::utils::show_image(label, mat.download(), wait, scale, squish);
  } else {
    assert(sizeof(T) * channels == sizeof(float4));
    hm::CudaMat<float4> mat((float4*)d_ptr, 1, widths.at(level), heights.at(level));
    hm::utils::show_image(label, mat.download(), wait, scale, squish);
  }
}

template <typename T>
inline void CudaBatchLaplacianBlendContext<T>::show_image(
    const std::string& label,
    const std::vector<T*>& vec_d_ptrs,
    int level,
    int channels,
    bool wait,
    float scale,
    bool squish) {
  show_image(label, vec_d_ptrs.at(level), level, channels, wait, scale, squish);
}

/**
 * @brief Performs batched Laplacian blending on images.
 *
 * This host function copies the input full-resolution images and shared mask from host to device,
 * builds Gaussian and Laplacian pyramids for both image sets, blends the Laplacian pyramids using
 * the shared mask, reconstructs the final blended images, and copies the result back to host memory.
 *
 * @tparam T The image data type.
 * @param h_image1 Host pointer to the first set of full-resolution images (batched layout).
 * @param h_image2 Host pointer to the second set of full-resolution images (batched layout).
 * @param h_mask Host pointer to the full-resolution shared mask (single-channel).
 * @param h_output Host pointer to where the final blended images will be copied.
 * @param imageWidth Width of each full-resolution image.
 * @param imageHeight Height of each full-resolution image.
 * @param numLevels Number of pyramid levels.
 * @param batchSize Number of images in the batch.
 * @param stream CUDA stream to use for all kernel launches and memory copies (default is 0).
 * @return cudaError_t CUDA error code.
 */
template <typename T, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlend(
    const T* h_image1,
    const T* h_image2,
    const T* h_mask,
    T* h_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int numLevels,
    int batchSize,
    cudaStream_t stream);

/**
 * @brief Performs batched Laplacian blending using a preallocated context.
 *
 * This host function leverages a preallocated CudaBatchLaplacianBlendContext to store intermediate
 * pyramid arrays and parameters. It builds a Gaussian pyramid for each of the two image sets, then
 * their Laplacian pyramids, blends those using the mask's Gaussian pyramid, and reconstructs the
 * final blended image directly into device memory. By default, the mask's Gaussian pyramid is built
 * once (see below), not per call.
 *
 * @p d_image1, @p d_image2 and @p d_mask are all latched as pyramid level 0 on the first call (the
 * one that initializes @p context); on later calls the arguments are ignored and the latched
 * pointers are used instead. @p d_output is not: every call writes the buffer it is given, and
 * the context keeps no record of it. A debug build asserts if @p d_image1, @p d_image2 or
 * @p d_mask changes. Note the assert only catches a changed *pointer* - changed buffer *contents*
 * are not detected.
 *
 * @p channels is latched too: every buffer in @p context is sized from the value the levels were
 * asked for with, by allocateLevels() or by the initializing call, and a call with another value
 * returns cudaErrorInvalidValue.
 *
 * By default, the mask is additionally treated as constant: its Gaussian pyramid is built exactly
 * once, on the initializing call, instead of on every call. Level 0 is still the caller's own buffer
 * and is read on every call, so @p d_mask must stay allocated for the lifetime of @p context. When
 * @p cacheMaskPyramid is true, its contents must not change; callers that update the contents in
 * place must pass false so the derived levels are rebuilt. Callers that need a different mask
 * pointer must use a fresh context.
 *
 * Calls sharing a @p context must be serialized against each other, not merely against the
 * initializing call: every buffer in @p context other than the mask pyramid and the latched
 * level-0 inputs is per-call scratch that each call overwrites. Issuing all calls on the same
 * @p stream satisfies this.
 *
 * When mask-pyramid caching is enabled, only the initializing call builds it, so that call issues a
 * different kernel sequence from every later one. Any future use of cudaStreamBeginCapture() around
 * this function must therefore capture a steady-state call, not the first one.
 *
 * @tparam T The image data type.
 * @param d_image1 Device pointer to the first set of full-resolution images. Latched on the
 *        initializing call; the argument is ignored on later calls.
 * @param d_image2 Device pointer to the second set of full-resolution images. Latched on the
 *        initializing call; the argument is ignored on later calls.
 * @param d_mask Device pointer to the shared mask. Latched on the initializing call and read by
 *        every call thereafter; must stay allocated while @p context is alive.
 * @param d_output Device pointer where the final blended images will be stored. A null one is
 *        refused: with cudaErrorInvalidValue by the CUDA and HIP sources, with
 *        cudaErrorInvalidDevicePointer by the Vulkan mirror.
 * @param context Reference to a CudaBatchLaplacianBlendContext that holds preallocated buffers and blending parameters.
 * @param channels 3 for RGB or 4 for RGBA. Must be the same on every call sharing a @p context.
 * @param stream CUDA stream to use for all kernel launches and memory copies (default is 0).
 * @param cacheMaskPyramid Whether to reuse the derived mask levels after the initializing call.
 *        Pass false when changing the contents of the latched mask allocation between calls.
 * @return cudaError_t CUDA error code.
 */
template <typename T, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendWithContext(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    T* d_output,
    CudaBatchLaplacianBlendContext<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid = true);

/**
 * @brief cudaBatchedLaplacianBlendWithContext() with the result written to a canvas of another
 *        pixel type.
 *
 * The blend's last kernel converts each finished pixel and stores it in @p canvas, where the
 * other entry point stores it in a flat buffer of `T` that the caller then converts in a pass of
 * its own. The conversion is perform_cast<T_out>, the one copy_roi_batched() makes, applied to the
 * same value, so @p canvas ends up byte for byte as that copy would leave it.
 *
 * Everything said of cudaBatchedLaplacianBlendWithContext() holds, and the two can be called on
 * the same @p context in any order. Instantiated for `T` in {float, __half} and `T_out = uchar4`.
 *
 * @param canvas One image per batch entry, `context.imageWidth` by `context.imageHeight`
 *        exactly; rows may be padded. Not an alias of either input.
 * @param channels 3 or 4.
 */
template <typename T, typename T_out, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendToCanvas(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid = true);

/**
 * @brief Recompute the per-image Laplacian pyramids into `context.d_lap1` / `context.d_lap2`.
 *
 * `cudaBatchedLaplacianBlendWithContext` fuses the Laplacian into the blend and never materializes
 * these pyramids, so they hold nothing meaningful after a normal call. Diagnostic dumps call this
 * first. The Laplacian is a pure function of the Gaussian pyramid, which the fused path still
 * builds, so `d_lap1` and `d_lap2` reproduce what the unfused path used to leave behind — with
 * one exception. A caller that passes the same buffer as `d_image1` and `d_output` has overwritten
 * `context.d_gauss1[0]`, which aliases it, with the reconstructed result; `d_lap1[0]` and
 * `d_blend[0]` are then rebuilt from that result rather than from image 1. `CudaStitchPano`
 * aliases the two unless the canvas could take the blend directly, so its dump carries the
 * caveat at level 0 and nowhere else.
 *
 * `d_blend[0 .. numLevels - 2]` is rebuilt with the fused Laplacian+blend kernel. Where one image
 * has all the weight it returns that image's Laplacian as it stands; BatchedBlendKernel, which the
 * unfused path ran over the two Laplacians, returns sole_term() of it. The two agree except in the
 * sign of a zero.
 *
 * A one-level context has no such level, and its only blend went to the caller's output without
 * touching `d_blend[0]`. That level is blended again here, by the kernel that wrote the output
 * and from the same images and mask, so it is the output byte for byte - unless the output was
 * image 1, as above, or a canvas. cudaBatchedLaplacianBlendToCanvas() stores each pixel
 * converted, and `d_blend[0]` is then the pixel the canvas's value was cast from.
 *
 * Requires an initialized, non-`reuseInputs` context: with reused scratch the Laplacian buffers
 * alias the Gaussian pyramid and cannot hold both. `channels` has to be the count the context
 * blended at, which its levels are sized for. The buffers it allocates belong to the
 * context and live until the context is destroyed, so a single call permanently gives back the
 * memory a standard workspace saves by not allocating them.
 */
template <typename T, typename F_T = float>
cudaError_t cudaMaterializeLaplacianPyramids(
    CudaBatchLaplacianBlendContext<T>& context,
    int channels,
    cudaStream_t stream);

/**
 * @brief Single-pass weighted alpha composite of two images.
 *
 * Level 0 of the Laplacian blend run once at full resolution: same kernel, same mask convention
 * (`out = m*image1 + (1-m)*image2`) and the same alpha-validity semantics, no pyramid, no context,
 * no device allocation. At `CHANNELS == 4` a zero-alpha contributor is substituted wholesale
 * rather than blended, so that identity holds only where both alphas are non-zero. A feathered mask
 * produces a crossfade confined to the seam; a binary mask reproduces the hard seam.
 *
 * @param d_mask   Single-channel weight of image 1, [H x W], not batched.
 * @param d_output May alias either input: each thread reads every pixel it needs before it writes.
 */
template <typename T, typename F_T = float>
cudaError_t cudaBatchedAlphaBlend(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    T* d_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedAlphaBlend() with the result written to a canvas of another pixel type; see
 *        cudaBatchedLaplacianBlendToCanvas().
 *
 * @param canvas One image per batch entry, @p imageWidth by @p imageHeight exactly; rows may be
 *        padded. Not an alias of either input.
 * @param channels 3 or 4.
 */
template <typename T, typename T_out, typename F_T = float>
cudaError_t cudaBatchedAlphaBlendToCanvas(
    const T* d_image1,
    const T* d_image2,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int channels,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief The lone-camera map (kNoLoneCamera, cudaTypes.h) of a two-camera blend mask.
 *
 * 0 where camera 1 has all the weight, 1 where camera 2 has, kNoLoneCamera elsewhere, by
 * BatchedBlendKernel's own test for it: `m == 0` and `1 - m == 0`, in float.
 *
 * @param weights Camera 1's weight at each pixel as the device holds it, widened to float: for a
 *                half mask the halves, not the floats they were rounded from.
 * @param pixels  How many.
 */
inline std::vector<unsigned char> cudaLoneCameraMap(const float* weights, size_t pixels) {
  std::vector<unsigned char> map(pixels, kNoLoneCamera);
  for (size_t i = 0; i < pixels; ++i) {
    const float m = weights[i];
    if (m == 0.0f) {
      map[i] = 1;
    } else if (1.0f - m == 0.0f) {
      map[i] = 0;
    }
  }
  return map;
}

/**
 * @brief cudaBatchedAlphaBlend() over two cameras that are remapped as they are read.
 *
 * The result is the one batched_remap_kernel_ex_offset(), called with a zero default pixel and
 * with no_unmapped_write off, into two buffers, each clear outside its camera's remap grid,
 * followed by cudaBatchedAlphaBlend() would give - the same bits - in one pass over the canvas
 * and without the buffers. Where the mask gives one camera all the weight, the lone-tap table
 * says which and where in its frame, and that pixel is all that is read.
 *
 * Compiled for the pixel types in CUPANO_REMAPPED_ALPHA_PAIRS (cudaUtils.cuh).
 *
 * @param image1,image2 The cameras; see RemapSource.
 * @param d_mask   Weight of image 1 at each canvas pixel, [H x W], not batched.
 * @param d_loneTaps cudaLoneTaps() of cudaLoneCameraMap() of that mask and of these cameras'
 *                 maps, [H x W], on the device. A table built from another mask or other maps
 *                 gives another image.
 * @param d_output batch*H*W*channels scalars of @p T_compute.
 */
template <typename T_in, typename T_compute, typename F_T = float>
cudaError_t cudaBatchedAlphaBlendRemapped(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_output,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedAlphaBlendRemapped() with the result written to a canvas of another pixel
 *        type; see cudaBatchedAlphaBlendToCanvas(). Compiled for the pixel types in
 *        CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS.
 */
template <typename T_in, typename T_compute, typename T_out, typename F_T = float>
cudaError_t cudaBatchedAlphaBlendRemappedToCanvas(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    const CudaSurface<T_out>& canvas,
    int imageWidth,
    int imageHeight,
    int batchSize,
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedLaplacianBlendWithContext() over two cameras that are remapped as they are
 *        read.
 *
 * The result is the one batched_remap_kernel_ex_offset() into two buffers, each clear outside its
 * camera's remap grid, followed by cudaBatchedLaplacianBlendWithContext() would give - the same
 * bits - without the remap passes. Level 1 of each Gaussian pyramid is averaged straight from the
 * camera's frames, through its maps, and the kernel that produces level 0 takes its
 * full-resolution pixel from the frame the lone-tap table names. Every level above 1 is built,
 * and every level above 0 blended, as before.
 *
 * A context serves either this or the flat entry points, not both: the first call latches which,
 * and the other kind then returns cudaErrorInvalidValue. cudaMaterializeLaplacianPyramids() refuses
 * a context that was used here, because it has no level-0 images to rebuild from.
 *
 * Compiled for the pixel types in CUPANO_REMAPPED_ALPHA_PAIRS (cudaUtils.cuh).
 *
 * @param image1,image2 The cameras; see RemapSource.
 * @param d_mask    Weight of image 1 at each canvas pixel, [H x W], not batched. Latched by the
 *                  first call, as for the flat entry point.
 * @param d_loneTaps cudaLoneTaps() of cudaLoneCameraMap() of that mask and of these cameras'
 *                  maps, [H x W], on the device. A table built from another mask or other maps
 *                  gives another image.
 * @param d_scratch batch*H*W*channels scalars a compact context (reuseInputs) of more than one
 *                  level blends level 0 into before it reconstructs, latched by the first call.
 *                  It may be @p d_output and is none of the cameras' frames. No other context
 *                  reads it, and it may be null there.
 * @param d_output  batch*H*W*channels scalars of @p T_compute.
 */
template <typename T_in, typename T_compute, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendRemapped(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    BaseScalar_t<T_compute>* d_output,
    CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream = 0,
    bool cacheMaskPyramid = true);

/**
 * @brief cudaBatchedLaplacianBlendRemapped() with the result written to a canvas of another pixel
 *        type; see cudaBatchedLaplacianBlendToCanvas(). Compiled for the pixel types in
 *        CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS.
 */
template <typename T_in, typename T_compute, typename T_out, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendRemappedToCanvas(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream = 0,
    bool cacheMaskPyramid = true);
