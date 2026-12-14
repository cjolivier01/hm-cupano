// cudaBlend3.h
#pragma once

#include <cupano/gpu/cudaStreamFence.h>

/**
 * @file cudaBlend3.h
 * @brief CUDA-accelerated batched Laplacian blending for **three** images.
 *
 * This header defines the types, host functions, and templated CUDA kernels for
 * performing batched Laplacian blending on **three** input image sets using a single
 * 3-channel mask. The blending process builds Gaussian and Laplacian pyramids for
 * three input image sets and a shared mask (with three channels), blends the
 * Laplacian pyramids via per-pixel weights (m₁,m₂,m₃), and then reconstructs the
 * final blended images.
 *
 * The implementation supports different image data types (e.g. float, unsigned char,
 * __half, __nv_bfloat16) and uses CUDA streams for asynchronous execution.
 */

#include "src/pano/cudaMat.h"
#include "src/utils/showImage.h"

#include <cupano/gpu/gpu_runtime.h>

#include <opencv2/opencv.hpp>

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

/**
 * @brief Context structure for batched Laplacian blending on **three** images.
 *
 * This templated structure stores the parameters and device pointers required for
 * batched Laplacian blending of three image sets. It maintains device memory for the Gaussian
 * pyramid levels and for the reconstruction results. The Laplacian pyramids and the finer
 * blended levels are produced in registers by the fused per-frame path and are not allocated at
 * all in a standard workspace; see d_lap1 below.
 *
 * Note that the level-0 device pointers (for the original full-resolution images
 * and 3-channel mask) are expected to be managed externally (by the caller) and
 * are not freed in the destructor.
 *
 * @tparam T The data type for the images (e.g. float, unsigned char, __half, __nv_bfloat16).
 */
template <typename T>
struct CudaBatchLaplacianBlendContext3 {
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
  CudaBatchLaplacianBlendContext3(
      int image_width,
      int image_height,
      int max_levels,
      int batch_size,
      bool reuse_inputs = false)
      : numLevels(max_levels),
        imageWidth(image_width),
        imageHeight(image_height),
        batchSize(batch_size),
        reuseInputs(reuse_inputs),
        imageExtents{
            ImageExtent{0, 0, image_width, image_height},
            ImageExtent{0, 0, image_width, image_height},
            ImageExtent{0, 0, image_width, image_height}},
        widths(max_levels),
        heights(max_levels),
        d_gauss1(max_levels, nullptr),
        d_gauss2(max_levels, nullptr),
        d_gauss3(max_levels, nullptr),
        d_maskPyr(max_levels, nullptr),
        d_lap1(max_levels, nullptr),
        d_lap2(max_levels, nullptr),
        d_lap3(max_levels, nullptr),
        d_blend(max_levels, nullptr),
        d_reconstruct(max_levels, nullptr) {}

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
   * Laplacian, blend, and reconstruction buffers. For levels > 0, the Gaussian and mask pyramid
   * arrays are also freed.
   */
  ~CudaBatchLaplacianBlendContext3() {
    completion.order_cleanup();
    for (int level = 0; level < numLevels; level++) {
      if (!reuseInputs) {
        maybeCudaFree(d_lap1[level]);
        maybeCudaFree(d_lap2[level]);
        maybeCudaFree(d_lap3[level]);
        maybeCudaFree(d_blend[level]);
      }
      if (level) {
        // Level 0 pointers are owned by user code (passed into the function each time)
        maybeCudaFree(d_gauss1[level]);
        maybeCudaFree(d_gauss2[level]);
        maybeCudaFree(d_gauss3[level]);
        maybeCudaFree(d_maskPyr[level]);
        // The reference blender reconstructs the coarsest level where it was blended, in d_blend.
        if (!reuseInputs && d_reconstruct[level] != d_blend[level])
          maybeCudaFree(d_reconstruct[level]);
      }
    }
  }

  /**
   * @brief numLevels as allocateLevels() leaves it: lowered to what the image has room for. A
   *        level is halved only while both its sides are at least two pixels.
   *
   * A first blend that was not asked for its levels ahead reads this before it allocates them. A
   * count the image lowers to one is a single pass, which reads no scratch buffer and latches
   * none.
   */
  int levelsThatFit() const {
    // We can only go down so small
    constexpr int kSmallestAllowableSide = 2; // maybe useful for unit tests only
    int width = imageWidth, height = imageHeight;
    for (int level = 1; level < numLevels; level++) {
      if (width < kSmallestAllowableSide || height < kSmallestAllowableSide)
        return level;
      width = (width + 1) / 2;
      height = (height + 1) / 2;
    }
    return numLevels;
  }

  /**
   * @brief Sets the level sizes and asks the device for every buffer the reference blends keep
   *        that is not there yet, for images of `channels` channels. Everything said of
   *        CudaBatchLaplacianBlendContext::allocateLevels() holds here.
   *
   * As the first blend does, this lowers numLevels to what the image has room for.
   * cudaBatchedLaplacianBlendOptimized3() keeps another set of buffers and would allocate its own
   * over these, so it refuses a context this has run on until a reference blend has initialized
   * it.
   */
  cudaError_t allocateLevels(int channels, cudaStream_t stream = nullptr) {
    // The pyramid launches are templated on 3 or 4 channels only.
    if (channels < 3 || channels > 4 || numLevels < 1 || (allocatedChannels && allocatedChannels != channels))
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
    for (int level = 1; level < numLevels; level++) {
      widths[level] = (widths[level - 1] + 1) / 2;
      heights[level] = (heights[level - 1] + 1) / 2;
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
      const size_t sizeImg = pixels * channels * batchSize * sizeof(T);
      // The deepest blended level. A standard workspace produces each image's Laplacian in
      // registers and folds every finer blended level into the reconstruction, so d_lap1/2/3
      // and the finer d_blend levels are written by nothing: four pyramids, better than five
      // full-resolution frames, that used to be allocated and left untouched. With a single level
      // even the deepest one is the output.
      if (!reuseInputs && level == last)
        allocate(d_blend[level], sizeImg);
      allocate(d_maskPyr[level], pixels * 3 * sizeof(T));
      allocate(d_gauss1[level], sizeImg);
      allocate(d_gauss2[level], sizeImg);
      allocate(d_gauss3[level], sizeImg);
      // A standard workspace reconstructs every level but the coarsest, which stays where it was
      // blended, into a buffer of its own. A compact one reconstructs over image 1's levels.
      if (!reuseInputs && level < last)
        allocate(d_reconstruct[level], sizeImg);
    }
    return status;
  }

  int numLevels; ///< Number of pyramid levels.
  const int imageWidth; ///< Width of the full-resolution image.
  const int imageHeight; ///< Height of the full-resolution image.
  const int batchSize; ///< Number of images in the batch.
  // Destructive scratch mode: writable inputs must be refilled before every call.
  //
  // What it writes is image 1: the blend and the reconstruction run in place over that image and
  // its pyramid. Images 2 and 3 are only read, and their levels are written by the downsample
  // alone, each call, inside each image's extent. The stitcher counts on the first of those to
  // leave their scratch uncleared between frames.
  //
  // With one level there is no pyramid to run over and not even image 1 is written: the blend
  // reads the images and writes the output. The stitcher counts on that too, and leaves image
  // 1's scratch uncleared after a one-level blend that wrote the canvas.
  const bool reuseInputs;
  /// Where each image can be non-zero at full resolution, one entry per image.
  ///
  /// A caller that knows an image is zero outside a rectangle - every channel, alpha included, on
  /// every call - can say so here before the first blend, and the Gaussian pyramid is then built
  /// only inside it. Past the rectangle a level would average zeros to zero; the first blend
  /// clears the level buffers once and the reference blender writes them nowhere else, so the
  /// result is the same without the work. Defaults to the whole image. Latched by the first
  /// cudaBatchedLaplacianBlendWithContext3(); an entry made larger after that fails the blend
  /// with cudaErrorInvalidValue, and one made smaller changes nothing. With reuseInputs set,
  /// image 1 is built whole all the same: the blend runs in place over its levels, so they do
  /// not stay zero.
  /// cudaBatchedLaplacianBlendOptimized3() ignores the extents and writes every level whole; a
  /// context it has run on builds whole levels from then on.
  std::array<ImageExtent, 3> imageExtents;
  /// imageExtents carried down the pyramid, one per level; filled in by the first blend.
  std::array<std::vector<ImageExtent>, 3> levelExtents;
  hm::gpu::CudaStreamFence completion;
  size_t allocation_size{0}; ///< Total allocated device memory size (in bytes).
  /// Channels the level buffers are sized for; 0 until allocateLevels() or
  /// cudaBatchedLaplacianBlendOptimized3() has sized them. The optimized blender sets it together
  /// with `initialized`, so non-zero without `initialized` means levels asked for ahead.
  int allocatedChannels{0};

  std::vector<int> widths; ///< Width of images at each pyramid level.
  std::vector<int> heights; ///< Height of images at each pyramid level.

  // Gaussian pyramids for three image sets:
  std::vector<T*> d_gauss1; ///< Device pointers for Gaussian pyramid (image set 1).
  std::vector<T*> d_gauss2; ///< Device pointers for Gaussian pyramid (image set 2).
  std::vector<T*> d_gauss3; ///< Device pointers for Gaussian pyramid (image set 3).

  std::vector<T*> d_maskPyr; ///< Device pointers for the downsampled 3-channel shared mask.

  // Laplacian pyramids for three image sets, plus their blend.
  //
  // The per-frame path fuses the Laplacian into the blend and the blend into the reconstruction,
  // so in a standard workspace these are allocated and written only where something still reads
  // them: d_blend[numLevels - 1], the coarsest level, which is also that level's reconstruction
  // and is read as such where it lies - d_reconstruct[numLevels - 1] is the same buffer. A
  // one-level context has no such level: its blend is the output. Every other entry stays null -
  // there is no three-image counterpart to cudaMaterializeLaplacianPyramids() to fill them on
  // demand. A compact workspace aliases all of them onto the Gaussian scratch instead; see
  // reuseInputs. (cudaBatchedLaplacianBlendOptimized3() still fills every level, and gives the
  // coarsest reconstruction a buffer of its own on a context it initialized.)
  std::vector<T*> d_lap1; ///< Image 1.
  std::vector<T*> d_lap2; ///< Image 2.
  std::vector<T*> d_lap3; ///< Image 3.

  std::vector<T*> d_blend; ///< Blend of the three.
  std::vector<T*> d_reconstruct; ///< Device pointers for temporary reconstruction buffers.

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
cv::Mat CudaBatchLaplacianBlendContext3<T>::download(const std::vector<T*>& vec_d_ptrs, int level, int channels) const {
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
inline void CudaBatchLaplacianBlendContext3<T>::show_image(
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
inline void CudaBatchLaplacianBlendContext3<T>::show_image(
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
 * @brief Performs batched Laplacian blending on **three** images.
 *
 * This host function copies the input full-resolution images and shared 3-channel mask
 * from host to device, builds Gaussian and Laplacian pyramids for all three image sets,
 * blends the Laplacian pyramids using the 3-channel mask, reconstructs the final blended
 * images, and copies the result back to host memory.
 *
 * @tparam T The image data type.
 * @tparam F_T The floating-point type used for intermediate computations (default = float).
 * @param h_image1 Host pointer to the first set of full-resolution images (batched layout).
 * @param h_image2 Host pointer to the second set of full-resolution images (batched layout).
 * @param h_image3 Host pointer to the third set of full-resolution images (batched layout).
 * @param h_mask   Host pointer to the full-resolution **3-channel** shared mask.
 *                 Layout: [H × W × 3], where each pixel has (m₁,m₂,m₃).
 * @param h_output Host pointer to where the final blended images will be copied.
 * @param imageWidth Width of each full-resolution image.
 * @param imageHeight Height of each full-resolution image.
 * @param channels Number of image channels: 3 for RGB or 4 for RGBA. Anything else returns
 *                 cudaErrorInvalidValue - the pyramid kernels are only instantiated for those two.
 * @param maxLevels Number of pyramid levels.
 * @param batchSize Number of images in the batch.
 * @param stream CUDA stream to use for all kernel launches and memory copies (default is 0).
 * @return cudaError_t CUDA error code.
 */
template <typename T, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlend3(
    const T* h_image1,
    const T* h_image2,
    const T* h_image3,
    const T* h_mask,
    T* h_output,
    int imageWidth,
    int imageHeight,
    int channels,
    int maxLevels,
    int batchSize,
    cudaStream_t stream);

/**
 * @brief Performs batched Laplacian blending using a preallocated context for **three** images.
 *
 * This host function leverages a preallocated CudaBatchLaplacianBlendContext3 to store intermediate
 * pyramid arrays and parameters. It builds Gaussian and Laplacian pyramids for the three image sets
 * and the 3-channel mask, blends the Laplacian pyramids, and reconstructs the final blended image
 * directly into device memory.
 *
 * @tparam T The image data type.
 * @tparam F_T The floating-point type used for intermediate computations (default = float).
 * @param d_image1 Device pointer to the first set of full-resolution images.
 * @param d_image2 Device pointer to the second set of full-resolution images.
 * @param d_image3 Device pointer to the third set of full-resolution images.
 * @param d_mask   Device pointer to the shared **3-channel** mask.
 * @param d_output Device pointer where the final blended images will be stored. A null one is
 *        refused: with cudaErrorInvalidValue by the CUDA and HIP sources, with
 *        cudaErrorInvalidDevicePointer by the Vulkan mirror.
 * @param context  Reference to a CudaBatchLaplacianBlendContext3 that holds preallocated buffers and blending
 * parameters.
 * @param channels Number of image channels: 3 for RGB or 4 for RGBA. Anything else returns
 *                 cudaErrorInvalidValue - the pyramid kernels are only instantiated for those two.
 * @param stream   CUDA stream to use for all kernel launches and memory copies (default is 0).
 * @param cacheMaskPyramid Whether to reuse the derived mask levels after the initializing call.
 *        Pass false when changing the contents of the latched mask allocation between calls.
 * @return cudaError_t CUDA error code.
 */
template <typename T, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendWithContext3(
    const T* d_image1,
    const T* d_image2,
    const T* d_image3,
    const T* d_mask,
    T* d_output,
    CudaBatchLaplacianBlendContext3<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid = true);

/**
 * @brief cudaBatchedLaplacianBlendWithContext3() with the result written to a canvas of another
 *        pixel type.
 *
 * The blend's last kernel converts each finished pixel and stores it in @p canvas, where the
 * other entry point stores it in a flat buffer of `T` that the caller then converts in a pass of
 * its own. The conversion is perform_cast<T_out>, the one copy_roi_batched() makes, applied to the
 * same value, so @p canvas ends up byte for byte as that copy would leave it.
 *
 * Everything said of cudaBatchedLaplacianBlendWithContext3() holds, and the two can be called on
 * the same @p context in any order. Instantiated for `T` in {float, __half} and `T_out = uchar4`.
 *
 * @param canvas One image per batch entry, `context.imageWidth` by `context.imageHeight`
 *        exactly; rows may be padded. Not an alias of any input.
 * @param channels 3 or 4.
 */
template <typename T, typename T_out, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendToCanvas3(
    const T* d_image1,
    const T* d_image2,
    const T* d_image3,
    const T* d_mask,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext3<T>& context,
    int channels,
    cudaStream_t stream,
    bool cacheMaskPyramid = true);

template <typename T, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendOptimized3(
    const T* d_image1,
    const T* d_image2,
    const T* d_image3,
    const T* d_mask,
    T* d_output,
    CudaBatchLaplacianBlendContext3<T>& context,
    int channels,
    cudaStream_t stream);

/**
 * @brief Single-pass weighted alpha composite of three images.
 *
 * Level 0 of the Laplacian blend run once at full resolution: same kernel, same [H x W x 3] mask
 * layout, no pyramid, no context, no device allocation.
 *
 * @param d_output May alias any input: each thread reads every pixel it needs before it writes.
 */
template <typename T, typename F_T = float>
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
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedAlphaBlend3() with the result written to a canvas of another pixel type; see
 *        cudaBatchedLaplacianBlendToCanvas3().
 *
 * @param canvas One image per batch entry, @p imageWidth by @p imageHeight exactly; rows may be
 *        padded. Not an alias of any input.
 * @param channels 3 or 4.
 */
template <typename T, typename T_out, typename F_T = float>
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
    cudaStream_t stream = 0);

/**
 * @brief The lone-camera map (kNoLoneCamera, cudaTypes.h) of a three-camera blend mask.
 *
 * The camera whose weight is exactly 1 where the other two are exactly 0, which is
 * BatchedBlendKernel3's own test for a camera with all the weight; kNoLoneCamera elsewhere.
 *
 * @param weights Three weights a pixel as the device holds them, widened to float: for a half
 *                mask the halves, not the floats they were rounded from.
 * @param pixels  How many pixels.
 */
inline std::vector<unsigned char> cudaLoneCameraMap3(const float* weights, size_t pixels) {
  std::vector<unsigned char> map(pixels, kNoLoneCamera);
  for (size_t i = 0; i < pixels; ++i) {
    const float m1 = weights[3 * i], m2 = weights[3 * i + 1], m3 = weights[3 * i + 2];
    if (m1 == 1.0f && m2 == 0.0f && m3 == 0.0f) {
      map[i] = 0;
    } else if (m1 == 0.0f && m2 == 1.0f && m3 == 0.0f) {
      map[i] = 1;
    } else if (m1 == 0.0f && m2 == 0.0f && m3 == 1.0f) {
      map[i] = 2;
    }
  }
  return map;
}

/**
 * @brief cudaBatchedAlphaBlend3() over three cameras that are remapped as they are read; see
 *        cudaBatchedAlphaBlendRemapped().
 *
 * @param d_mask   Three weights per canvas pixel, [H x W x 3], not batched.
 * @param d_loneTaps cudaLoneTaps() of cudaLoneCameraMap3() of that mask and of these cameras'
 *                 maps, [H x W], on the device.
 * @param d_output batch*H*W*channels scalars of @p T_compute.
 */
template <typename T_in, typename T_compute, typename F_T = float>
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
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedAlphaBlendRemapped3() with the result written to a canvas of another pixel
 *        type; see cudaBatchedAlphaBlendToCanvas3().
 */
template <typename T_in, typename T_compute, typename T_out, typename F_T = float>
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
    cudaStream_t stream = 0);

/**
 * @brief cudaBatchedLaplacianBlendWithContext3() over three cameras that are remapped as they are
 *        read; the three-image cudaBatchedLaplacianBlendRemapped().
 *
 * The result is the one a remap of each camera into a buffer of its own, clear outside the
 * camera's remap grid, followed by cudaBatchedLaplacianBlendWithContext3() would give - the same
 * bits - without the remap passes. Level 1 of each Gaussian pyramid is averaged straight from the
 * camera's frames, through its maps, and the kernel that produces level 0 takes its
 * full-resolution pixel from the frame the lone-tap table names.
 *
 * A context serves either this or the flat entry points, not both: the first call latches which,
 * and the other kind then returns cudaErrorInvalidValue. cudaBatchedLaplacianBlendOptimized3() is
 * of the other kind.
 *
 * Compiled for the pixel types in CUPANO_REMAPPED_ALPHA_PAIRS (cudaUtils.cuh).
 *
 * @param d_mask    Three weights per canvas pixel, [H x W x 3], not batched. Latched by the first
 *                  call, as for the flat entry point.
 * @param d_loneTaps cudaLoneTaps() of cudaLoneCameraMap3() of that mask and of these cameras'
 *                  maps, [H x W], on the device.
 * @param d_scratch batch*H*W*channels scalars a compact context (reuseInputs) of more than one
 *                  level blends level 0 into before it reconstructs, latched by the first call.
 *                  It may be @p d_output and is none of the cameras' frames. No other context
 *                  reads it, and it may be null there.
 * @param d_output  batch*H*W*channels scalars of @p T_compute.
 */
template <typename T_in, typename T_compute, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendRemapped3(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const RemapSource<T_in>& image3,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    BaseScalar_t<T_compute>* d_output,
    CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream = 0,
    bool cacheMaskPyramid = true);

/**
 * @brief cudaBatchedLaplacianBlendRemapped3() with the result written to a canvas of another
 *        pixel type; see cudaBatchedLaplacianBlendToCanvas3(). Compiled for the pixel types in
 *        CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS.
 */
template <typename T_in, typename T_compute, typename T_out, typename F_T = float>
cudaError_t cudaBatchedLaplacianBlendRemappedToCanvas3(
    const RemapSource<T_in>& image1,
    const RemapSource<T_in>& image2,
    const RemapSource<T_in>& image3,
    const BaseScalar_t<T_compute>* d_mask,
    const int* d_loneTaps,
    BaseScalar_t<T_compute>* d_scratch,
    const CudaSurface<T_out>& canvas,
    CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>& context,
    cudaStream_t stream = 0,
    bool cacheMaskPyramid = true);
