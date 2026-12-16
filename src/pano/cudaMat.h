#pragma once

#include <cupano/gpu/gpu_runtime.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <optional>
#include <vector>

#include "cupano/cuda/cudaTypes.h"

#ifdef WITH_JETSON_UTILS
#include "imageFormat.h" // Assumed to define the jetson‑utils imageFormat enum (e.g. IMAGE_BGR8, etc.)
#endif

namespace hm {
/**
 * @file cudaMat.h
 * @brief Utilities for converting between OpenCV cv::Mat, jetson‑utils image formats,
 *        and CUDA pixel types, plus a helper class for managing device memory.
 *
 * This header provides:
 *  - Functions to convert between cv::Mat and jetson‑utils imageFormat.
 *  - Functions to convert between cv::Mat and custom CUDA pixel types.
 *  - Template specializations to map CUDA pixel type enum values to actual CUDA types.
 *  - A template class CudaMat to allocate and manage device memory for one or more images.
 *  - A helper function to return the element size (in bytes) of a given CUDA pixel type.
 */

/*----------------------------------------------------------------------------
  Non‑template function declarations (implemented in cudaMat.cpp)
-----------------------------------------------------------------------------*/
#ifdef WITH_JETSON_UTILS
/**
 * @brief Converts an OpenCV cv::Mat to the corresponding jetson‑utils imageFormat.
 *
 * Inspects the cv::Mat’s depth and channel count to determine the format.
 *
 * @param mat The input cv::Mat.
 * @return The corresponding jetson‑utils imageFormat.
 */
imageFormat cvMatToImageFormat(const cv::Mat& mat);

/**
 * @brief Converts a jetson‑utils imageFormat to an OpenCV type constant.
 *
 * Maps formats (e.g. IMAGE_BGR8) to their corresponding OpenCV type (e.g. CV_8UC3).
 *
 * @param fmt The jetson‑utils image format.
 * @return The corresponding OpenCV type constant, or -1 if unknown.
 */
int imageFormatToCvType(imageFormat fmt);
#endif // WITH_JETSON_UTILS

/**
 * @brief Enumeration of CUDA pixel types.
 *
 * This enum defines common CUDA pixel types—including support for 8‑bit,
 * 32‑bit, 16‑bit float (half), 16‑bit unsigned short, and bfloat16 types.
 */
enum CudaPixelType {
  CUDA_PIXEL_UNKNOWN = -1, ///< Unknown pixel type.
  CUDA_PIXEL_UCHAR1, ///< 8-bit, 1 channel (unsigned char).
  CUDA_PIXEL_UCHAR3, ///< 8-bit, 3 channels (uchar3).
  CUDA_PIXEL_UCHAR4, ///< 8-bit, 4 channels (uchar4).
  CUDA_PIXEL_USHORT1, ///< 16-bit unsigned, 1 channel (unsigned short).
  CUDA_PIXEL_USHORT3, ///< 16-bit unsigned, 3 channels (ushort3).
  CUDA_PIXEL_USHORT4, ///< 16-bit unsigned, 4 channels (ushort4).
  CUDA_PIXEL_INT1, ///< 32-bit int, 1 channel (int).
  CUDA_PIXEL_INT3, ///< 32-bit int, 3 channels (int3).
  CUDA_PIXEL_INT4, ///< 32-bit int, 4 channels (int4).
  CUDA_PIXEL_FLOAT1, ///< 32-bit float, 1 channel (float).
  CUDA_PIXEL_FLOAT3, ///< 32-bit float, 3 channels (float3).
  CUDA_PIXEL_FLOAT4, ///< 32-bit float, 4 channels (float4).
  CUDA_PIXEL_HALF1, ///< 16-bit float (half), 1 channel (__half).
  CUDA_PIXEL_HALF3, ///< 16-bit float (half), 3 channels (half3).
  CUDA_PIXEL_HALF4, ///< 16-bit float (half), 4 channels (custom half4).
// BF16 pixel types are only available when the backend supports BF16.
#if GPU_HAS_BF16
  CUDA_PIXEL_BF16_1, ///< 16-bit bfloat, 1 channel (gpu_bfloat16).
  CUDA_PIXEL_BF16_3, ///< 16-bit bfloat, 3 channels (bfloat16_3).
  CUDA_PIXEL_BF16_4, ///< 16-bit bfloat, 4 channels (bfloat16_4).
#endif
  CUDA_PIXEL_RGB10A2, ///< Packed 10-bit RGB; alpha is ignored by remapping.
};

/**
 * @brief Converts an OpenCV cv::Mat to a CudaPixelType.
 *
 * Determines the CUDA pixel type based on the cv::Mat’s depth and channel count.
 * For example, CV_8UC3 is mapped to CUDA_PIXEL_UCHAR3. If the cv::Mat
 * has a depth corresponding to 16-bit floating point (CV_16F) then it is mapped to a half type,
 * and if it is CV_16U then it is mapped to a USHORT type.
 *
 * @param mat The input cv::Mat.
 * @return The corresponding CudaPixelType.
 */
CudaPixelType cvMatToCudaPixelType(const cv::Mat& mat);

/**
 * @brief Converts a CudaPixelType to an OpenCV type constant.
 *
 * Maps a CUDA pixel type (e.g. CUDA_PIXEL_UCHAR3) to its corresponding OpenCV type (e.g. CV_8UC3).
 *
 * @param fmt The CUDA pixel type.
 * @return The corresponding OpenCV type constant, or -1 if unknown.
 */
int cudaPixelTypeToCvType(CudaPixelType fmt);

/**
 * @brief Returns the element size in bytes for a given CUDA pixel type.
 *
 * For example, CUDA_PIXEL_UCHAR3 returns 3 bytes; CUDA_PIXEL_HALF4 returns 8 bytes.
 *
 * @param fmt The CUDA pixel type.
 * @return The size in bytes for one element, or 0 if unknown.
 */
size_t cudaPixelElementSize(CudaPixelType fmt);

/*----------------------------------------------------------------------------
  Template Specializations: Mapping from a CudaPixelType enumerator to the corresponding CUDA type.
-----------------------------------------------------------------------------*/

/**
 * @brief Template mapping from a CudaPixelType enumeration to the corresponding CUDA type.
 *
 * Specializations define a nested alias `type` corresponding to the actual CUDA vector or scalar type.
 *
 * @tparam T The enumerator from CudaPixelType.
 */
template <CudaPixelType T>
struct CudaPixelTypeToCudaType; // Primary template declaration (no definition).

// Specializations:
template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_RGB10A2> {
  using type = Rgb10A2;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_UCHAR1> {
  using type = unsigned char;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_UCHAR3> {
  using type = uchar3;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_UCHAR4> {
  using type = uchar4;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_USHORT1> {
  using type = unsigned short;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_USHORT3> {
  using type = ushort3;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_USHORT4> {
  using type = ushort4;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_INT1> {
  using type = int;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_INT3> {
  using type = int3;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_INT4> {
  using type = int4;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_FLOAT1> {
  using type = float;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_FLOAT3> {
  using type = float3;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_FLOAT4> {
  using type = float4;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_HALF1> {
  using type = __half;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_HALF3> {
  using type = half3;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_HALF4> {
  using type = half4; // Our custom half4.
};

#if GPU_HAS_BF16
template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_BF16_1> {
  using type = gpu_bfloat16;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_BF16_3> {
  using type = bfloat16_3;
};

template <>
struct CudaPixelTypeToCudaType<CUDA_PIXEL_BF16_4> {
  using type = bfloat16_4;
};
#endif

//
// Primary template declaration – no definition is provided.
//
template <typename T>
struct CudaTypeToPixelType;
template <>
struct CudaTypeToPixelType<Rgb10A2> {
  static constexpr CudaPixelType value = CUDA_PIXEL_RGB10A2;
};

// --- 1-channel types ---
template <>
struct CudaTypeToPixelType<unsigned char> {
  static constexpr CudaPixelType value = CUDA_PIXEL_UCHAR1;
};

template <>
struct CudaTypeToPixelType<uchar1> {
  static constexpr CudaPixelType value = CUDA_PIXEL_UCHAR1;
};

template <>
struct CudaTypeToPixelType<unsigned short> {
  static constexpr CudaPixelType value = CUDA_PIXEL_USHORT1;
};

template <>
struct CudaTypeToPixelType<int> {
  static constexpr CudaPixelType value = CUDA_PIXEL_INT1;
};

template <>
struct CudaTypeToPixelType<float> {
  static constexpr CudaPixelType value = CUDA_PIXEL_FLOAT1;
};

template <>
struct CudaTypeToPixelType<__half> {
  static constexpr CudaPixelType value = CUDA_PIXEL_HALF1;
};

#if GPU_HAS_BF16
template <>
struct CudaTypeToPixelType<gpu_bfloat16> {
  static constexpr CudaPixelType value = CUDA_PIXEL_BF16_1;
};
#endif

// --- 3-channel types ---
template <>
struct CudaTypeToPixelType<uchar3> {
  static constexpr CudaPixelType value = CUDA_PIXEL_UCHAR3;
};

template <>
struct CudaTypeToPixelType<ushort3> {
  static constexpr CudaPixelType value = CUDA_PIXEL_USHORT3;
};

template <>
struct CudaTypeToPixelType<int3> {
  static constexpr CudaPixelType value = CUDA_PIXEL_INT3;
};

template <>
struct CudaTypeToPixelType<float3> {
  static constexpr CudaPixelType value = CUDA_PIXEL_FLOAT3;
};

template <>
struct CudaTypeToPixelType<half3> {
  static constexpr CudaPixelType value = CUDA_PIXEL_HALF3;
};

#if GPU_HAS_BF16
template <>
struct CudaTypeToPixelType<bfloat16_3> {
  static constexpr CudaPixelType value = CUDA_PIXEL_BF16_3;
};
#endif
// --- 4-channel types ---
template <>
struct CudaTypeToPixelType<uchar4> {
  static constexpr CudaPixelType value = CUDA_PIXEL_UCHAR4;
};

template <>
struct CudaTypeToPixelType<ushort4> {
  static constexpr CudaPixelType value = CUDA_PIXEL_USHORT4;
};

template <>
struct CudaTypeToPixelType<int4> {
  static constexpr CudaPixelType value = CUDA_PIXEL_INT4;
};

template <>
struct CudaTypeToPixelType<float4> {
  static constexpr CudaPixelType value = CUDA_PIXEL_FLOAT4;
};

template <>
struct CudaTypeToPixelType<half4> {
  static constexpr CudaPixelType value = CUDA_PIXEL_HALF4;
};

#if (CUDART_VERSION >= 11000)
template <>
struct CudaTypeToPixelType<bfloat16_4> {
  static constexpr CudaPixelType value = CUDA_PIXEL_BF16_4;
};
#endif

/*----------------------------------------------------------------------------
  Template Class: CudaMat
-----------------------------------------------------------------------------*/

struct SurfaceInfo {
  int width{0};
  int height{0};
  int pitch{0};
  mutable void* data_ptr{nullptr};
};

/**
 * @brief Templated class to manage CUDA device memory for one or more images.
 *
 * CudaMat allocates device memory for an image (or a batch of images) and provides functionality
 * to download the device memory back to a cv::Mat.
 *
 * The internal image type is now stored as a CudaPixelType.
 *
 * @tparam T The CUDA pixel type stored in device memory (default is float3).
 */
template <typename T>
class CudaMat {
 public:
  // No stream (nullopt): synchronous allocation/free, preserving existing callers.
  // Explicit stream, including cudaStream_t{}: stream-ordered allocation/free.
  // Keep that stream alive until destruction and order all other-stream accesses
  // before destruction. CPU-image constructors and download() remain blocking.
  using element_type = T;
  using base_element_type = BaseScalar_t<T>;

  // Delete copy and move constructors.
  CudaMat(const CudaMat&) = delete;
  CudaMat(CudaMat&&) = delete;

  /**
   * @brief Constructs a CudaMat from a single cv::Mat.
   *
   * Allocates device memory for the image and (optionally) copies the cv::Mat data to the device.
   *
   * @param mat The input cv::Mat.
   * @param copy If true, the data is copied to device memory.
   */
  CudaMat(const cv::Mat& mat, bool copy = true, std::optional<cudaStream_t> stream = std::nullopt);

  /**
   * @brief Constructs a CudaMat from a batch of cv::Mat images.
   *
   * Allocates device memory for all images in the batch and (optionally) copies the data.
   *
   * @param mat_batch A vector of cv::Mat images.
   * @param copy If true, the data is copied to device memory.
   */
  CudaMat(const std::vector<cv::Mat>& mat_batch, bool copy = true, std::optional<cudaStream_t> stream = std::nullopt);

  /**
   * @brief Constructs a CudaMat with explicit dimensions and pixel type.
   *
   * Allocates device memory for a batch of images with dimensions B×W×H.
   * The provided channel count C must match the expected channel count for the given pixel type.
   *
   * @param B Batch size.
   * @param W Image width.
   * @param H Image height.
   * @param C Number of channels.
   * @param type The CUDA pixel type.
   */
  CudaMat(int B, int W, int H, int C, CudaPixelType type, std::optional<cudaStream_t> stream = std::nullopt);

  CudaMat(int B, int W, int H, int C = 1, std::optional<cudaStream_t> stream = std::nullopt);

  CudaMat(T* dataptr, int B, int W, int H, int C = 1, std::optional<cudaStream_t> stream = std::nullopt);

  CudaMat(const SurfaceInfo& surface_info, int B, std::optional<cudaStream_t> stream = std::nullopt);

  /**
   * @brief Destructor.
   *
   * Frees the allocated device memory.
   */
  ~CudaMat();

  /**
   * @brief Check whether the CudaMat is a valid surface
   *
   * @returns true if this surface is value (has memory allocated)
   */
  constexpr bool is_valid() const {
    return d_data_ != nullptr;
  }

  /**
   * @brief Downloads an image from device memory to a cv::Mat.
   *
   * For batched images, the parameter `batch_item` specifies which image to download.
   *
   * @param batch_item The index of the image to download (default is 0).
   * @return A cv::Mat containing the downloaded image.
   */
  cv::Mat download(int batch_item = 0) const;

  cudaError_t upload(const cv::Mat& cpu_mat, int batch_item = 0) {
    return upload(cpu_mat, batch_item, stream_.value_or(cudaStream_t{}));
  }
  cudaError_t upload(const cv::Mat& cpu_mat, int batch_item, cudaStream_t stream);

  /**
   * @brief Zeroes every pixel outside `keep`, on every image of the batch.
   *
   * For scratch whose `keep` rectangle is about to be overwritten end to end: the buffer ends up
   * as a whole-buffer clear followed by that write would leave it, without first clearing what
   * the write covers. `keep` is in image coordinates and is clipped to the image; a rectangle
   * that misses the image altogether clears all of it. On ROCm the kept rectangle is cleared with
   * the rest, in one fill, until the rectangle fills have been timed there.
   */
  cudaError_t clear_outside(const cv::Rect& keep, cudaStream_t stream);

  /// @brief Returns a pointer to the device memory.
  T* data();
  /// @brief Returns a const pointer to the device memory.
  const T* data() const;
  /// @brief Returns the image width (number of columns).
  constexpr int width() const;
  /// @brief Returns the image height (number of rows).
  constexpr int height() const;
  /// @brief Returns the OpenCV type of the image (converted from CudaPixelType).
  constexpr int type() const;
  /// @brief Returns the number of images in the batch.
  constexpr int batch_size() const;

  bool owns_memory() const {
    return owns_;
  }

  constexpr int channels() const {
    return sizeof(T) / sizeof(BaseScalar_t<T>);
  }

  constexpr int pitch() const {
    return pitch_ ? pitch_ : sizeof(T) * width();
  }

  constexpr size_t size() const {
    return pitch() * height() * batch_size();
  }

  CudaSurface<T> surface() const {
    return CudaSurface<T>{
        .d_ptr = d_data_,
        .width = static_cast<uint32_t>(cols_),
        .height = static_cast<uint32_t>(rows_),
        .pitch = static_cast<uint32_t>(pitch()),
    };
  }

  operator CudaSurface<T>() const {
    return surface();
  }

  CudaPixelType cuda_pixel_type() const {
    return type_;
  }

  /**
   * @brief Returns a pointer to the raw underlying data.
   *
   * This returns a pointer of type BaseScalar_t<T>* which points to the underlying
   * base scalar data. For example, if T is float3, this returns a pointer of type float*.
   *
   * @return A pointer to the raw base scalar data.
   */
  BaseScalar_t<T>* data_raw();

  /**
   * @brief Returns a const pointer to the raw underlying data.
   *
   * @return A const pointer to the raw base scalar data.
   */
  const BaseScalar_t<T>* data_raw() const;

 private:
  cudaError_t allocate(size_t bytes) {
    return stream_ ? cudaMallocAsync(&d_data_, bytes, *stream_) : hm::gpu::allocate_device_ready(&d_data_, bytes);
  }

  std::optional<cudaStream_t> stream_;
  T* d_data_{nullptr}; ///< Pointer to device memory.
  int rows_{0}, cols_{0}; ///< Image dimensions.
  int pitch_{0};
  CudaPixelType type_{CUDA_PIXEL_UNKNOWN}; ///< CUDA pixel type for the image.
  int batch_size_{0}; ///< Number of images in the batch.
  bool owns_{true};
};

// Gathered compact blends keep only the first full-resolution scratch image.
// A diagnostic or a fallback that remaps first restores its other images here.
// Newly allocated memory needs the same outside-footprint clear as the first frame.
template <typename T>
cudaError_t ensure_remap_scratch(std::unique_ptr<CudaMat<T>>& buffer, const CudaMat<T>& layout, bool& needs_clear) {
  if (buffer && buffer->is_valid())
    return cudaSuccess;
  auto replacement = std::make_unique<CudaMat<T>>(layout.batch_size(), layout.width(), layout.height());
  if (!replacement->is_valid())
    return cudaErrorMemoryAllocation;
  buffer = std::move(replacement);
  needs_clear = true;
  return cudaSuccess;
}

/**
 * @brief Whether a kernel that addresses `workspace` as one flat array of pixels can address
 *        `canvas` the same way: the same pixel type, the same width, height and batch size, and
 *        no padding between the canvas's rows.
 *
 * A soft blend writes its result that way. A canvas that passes can be handed to it directly,
 * which saves copying the result over from the workspace.
 */
template <typename T_canvas, typename T_workspace>
bool is_flat_like(const CudaMat<T_canvas>& canvas, const CudaMat<T_workspace>& workspace) {
  if constexpr (std::is_same_v<T_canvas, T_workspace>) {
    return canvas.width() == workspace.width() && canvas.height() == workspace.height() &&
        canvas.batch_size() == workspace.batch_size() &&
        canvas.pitch() == static_cast<int>(sizeof(T_canvas)) * canvas.width();
  } else {
    return false;
  }
}

/**
 * @brief Whether a soft blend computed in `T_workspace` can store its result in a canvas of
 *        `T_canvas` itself, converting each pixel as it stores it: the `...ToCanvas` blend entry
 *        points.
 *
 * Those are compiled from the CUDA sources, for an 8-bit RGBA canvas and the floating-point
 * compute types. Anywhere else the blend writes the workspace and the result is converted by a
 * copy of its own.
 *
 * half4 is here on the strength of the blend kernels, which are built for it and which
 * cudaBlend_test runs. No stitcher reaches them yet: with 8-bit inputs none links over half4
 * compute, because the remap kernels read uchar4 into float3, float4, half3 and uchar4 only.
 */
template <typename T_canvas, typename T_workspace>
inline constexpr bool kBlendConvertsTo =
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
    std::is_same_v<T_canvas, uchar4> &&
    (std::is_same_v<T_workspace, float3> || std::is_same_v<T_workspace, float4> || std::is_same_v<T_workspace, half3> ||
     std::is_same_v<T_workspace, half4>);
#else
    false;
#endif

/**
 * @brief Whether a soft blend can read `T_input` cameras through their remap maps, and so do
 *        without remapping them into `T_workspace` buffers first: the `...Remapped` entry points
 *        of the alpha blend and of the Laplacian (`cudaBatchedAlphaBlendRemapped{,3,N}`,
 *        `cudaBatchedLaplacianBlendRemapped{,3,N}` and their `...ToCanvas` forms).
 *
 * Both families are compiled from the CUDA sources for the pairs in CUPANO_REMAPPED_ALPHA_PAIRS
 * (cudaUtils.cuh), which this has to match. Any other pair, and any other backend, remaps into
 * the workspace and blends that.
 */
template <typename T_input, typename T_workspace>
inline constexpr bool kAlphaBlendRemaps =
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
    (std::is_same_v<T_input, uchar4> &&
     (std::is_same_v<T_workspace, float3> || std::is_same_v<T_workspace, float4> ||
      std::is_same_v<T_workspace, half3>)) ||
    (std::is_same_v<T_input, float4> && std::is_same_v<T_workspace, float4>) ||
    (std::is_same_v<T_input, half4> && std::is_same_v<T_workspace, half4>) ||
    (std::is_same_v<T_input, Rgb10A2> && std::is_same_v<T_workspace, half4>);
#else
    false;
#endif

/**
 * @brief Whether a <T_pipeline, T_compute> stitcher has any input it could blend that way: frames
 *        of the pipeline's own pixel type, or packed RGB10 where the pipeline is half4. A
 *        stitcher that has none builds no lone-tap table, which nothing would read.
 */
template <typename T_pipeline, typename T_compute>
inline constexpr bool kStitcherAlphaBlendRemaps = kAlphaBlendRemaps<T_pipeline, T_compute> ||
    (std::is_same_v<T_pipeline, half4> && kAlphaBlendRemaps<Rgb10A2, T_compute>);

namespace detail {
/// Uploads a table of `width` x `height` taps, or returns null when the device will not take it.
/// The allocation and the copy are checked here, and the CUDA runtime's record of a failure is
/// cleared: a CudaMat built from a cv::Mat looks at neither result, and an error nobody has read
/// stays with the thread until the next cudaGetLastError(). That would be the first frame's
/// remap, which would report it as its own. Where an error was already pending, which is some
/// earlier call's, nothing is cleared and the thread still has one to report; the runtime keeps
/// only the latest, so its code may by then be this upload's. The stitchers' constructors ask for
/// their scratch buffers and remap maps before the table and look at none of those results.
inline std::unique_ptr<CudaMat<int>> upload_tap_table(const int* taps, int width, int height) {
  const bool clean = cudaPeekAtLastError() == cudaSuccess;
  // Preserve the pending HIP error and leave room for any deferred pyramid levels.
  if (GPU_BACKEND_HIP && !clean)
    return nullptr;
  const cv::Mat host(height, width, CV_32S, const_cast<int*>(taps));
  auto table = std::make_unique<CudaMat<int>>(host, /*copy=*/false);
  if (table->is_valid() &&
      cudaMemcpy(table->data(), taps, host.total() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
      cudaStreamSynchronize(cudaStream_t{}) == cudaSuccess)
    return table;
  if (clean)
    (void)cudaGetLastError();
  return nullptr;
}

/// Uploads cudaLoneTaps() of a lone-camera map, one entry a pixel of a canvas this size, over
/// cameras with these remap maps. Null as upload_lone_taps() is.
inline std::unique_ptr<CudaMat<int>> upload_taps(
    const std::vector<unsigned char>& lone_camera,
    int width,
    int height,
    const std::vector<cv::Mat>& remap_x,
    const std::vector<cv::Mat>& remap_y,
    const std::vector<cv::Point>& positions) {
  if (remap_x.size() != remap_y.size() || remap_x.size() != positions.size())
    return nullptr;
  std::vector<HostRemapMaps> cameras;
  for (size_t i = 0; i < remap_x.size(); ++i) {
    const cv::Mat& x = remap_x[i];
    const cv::Mat& y = remap_y[i];
    if (x.type() != CV_16U || y.type() != CV_16U || x.size() != y.size() || !x.isContinuous() || !y.isContinuous())
      return nullptr;
    cameras.push_back(
        HostRemapMaps{
            x.ptr<unsigned short>(), y.ptr<unsigned short>(), positions[i].x, positions[i].y, x.cols, x.rows});
  }
  const std::vector<int> taps =
      cudaLoneTaps(lone_camera.data(), width, height, cameras.data(), static_cast<int>(cameras.size()));
  return upload_tap_table(taps.data(), width, height);
}
} // namespace detail

/// Says, unless `quiet`, that a stitcher goes without a tap table it would have used, and why. Its
/// frames then take the route that needs none, and nothing else would say why. `size` is the
/// table's, which is that of the seam image it is built over. With `fits` the stitcher asked for
/// the table and got none: the device did not give it, or the maps are not ones a table is built
/// from. That route is slower and writes the same bytes. Without it the stitcher did not ask,
/// because its seam map is not the canvas's size (hard_seam_taps_would_fit()); `size` is then
/// that seam map's. Slower is not all there is to say of the route then, so the line says how it
/// reads the map: by the canvas's width and height. A map of another width is read sheared, and
/// one of the canvas's width that is higher is read cut. One with fewer entries than the canvas,
/// which only the three-camera stitcher keeps, is read past its end. All of it is as it was
/// before there were tables.
inline void note_missing_tap_table(
    const char* stitcher,
    const char* table,
    cv::Size size,
    bool quiet,
    bool fits = true) {
  if (!quiet)
    std::cout << stitcher << ": no " << table << " table (" << size.width << "x" << size.height << ", "
              << static_cast<size_t>(size.area()) * sizeof(int) << " bytes): "
              << (fits ? "the device did not give it, or this stitcher's maps cannot give one; frames take the "
                         "slower route that needs none"
                       : "the seam map is that size and the canvas is not, so no canvas of this stitcher's would "
                         "read it; frames take the older route, which reads the seam map by the canvas's width "
                         "and height")
              << std::endl;
}

/**
 * @brief Asks the device, at construction, for the levels of a stitcher's Laplacian pyramid
 *        (allocateLevels() of its blend context), which its first frame would otherwise ask for.
 *
 * The stitchers do this before they ask for a tap table. A table given at construction and a
 * level refused at the first frame would stop a device that has room for the pyramid and not for
 * both; refused the table instead, the same device stitches by the route that needs none. Nothing
 * a frame computes changes, nor what a stitcher has allocated once it has blended a frame. A
 * canvas process() allocates for a caller that hands it none is still asked for after the tables,
 * on every call.
 *
 * The levels are asked for in the default stream's order and the frames use them on a stream of
 * the caller's, so this then waits for the default stream. That is the dependency two calls on a
 * blend context owe each other when they change streams (CudaStreamFence): a context frees its
 * levels in the default stream's order, behind its last blend, and memory freed there can be
 * handed out again at once.
 *
 * A refusal is not reported by the constructor, any more than a scratch buffer's is: the first
 * frame asks again for whatever is missing and returns the error. The CUDA runtime's record of
 * it is cleared as detail::upload_tap_table() clears its own, so that the first frame's remap
 * does not report it. A blend of one level keeps no level buffers and is asked all the same: the
 * N-camera context keeps a table of level pointers at any depth, a few bytes that would otherwise
 * be asked for after the tap tables. A backend that blends at full resolution keeps nothing.
 *
 * @param context  One of CudaBatchLaplacianBlendContext, ...3 and ...N.
 * @param channels What the stitcher's blends are given.
 */
template <typename BlendContext>
inline void allocate_levels_ahead(BlendContext& context, int channels) {
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
  // HIP 6 records even a successful synchronization as the last result. Defer this
  // optional allocation to the first frame if a caller still has an error to read.
  const bool clean = cudaPeekAtLastError() == cudaSuccess;
  if (GPU_BACKEND_HIP && !clean)
    return;
  const cudaError_t asked = context.allocateLevels(channels);
  // Whatever the default stream was still waiting for is over before a frame touches a level.
  const cudaError_t ordered = cudaStreamSynchronize(nullptr);
  if (asked != cudaSuccess && ordered == cudaSuccess && clean)
    (void)cudaGetLastError();
#else
  (void)context;
  (void)channels;
#endif
}

/**
 * @brief Uploads the lone-tap table (kNoLoneTap, cudaTypes.h) of a soft-seam mask over cameras
 *        with these remap maps.
 *
 * @param device_mask  The mask as it is uploaded, in the scalar depth the blend kernels read.
 * @param lone_cameras One of cudaLoneCameraMap(), ...3() and ...N(), as (weights, pixels).
 * @param remap_x,remap_y Each camera's maps as they are uploaded, in the order the blend takes the
 *                     cameras: CV_16U, a camera's two the same size, and each one run of rows,
 *                     which is how the uploader copies them.
 * @param positions    Where each camera's remap grid sits on the canvas the mask covers.
 * @return The table, or null where there is none to be had: maps that are not as above, or a
 *         table the device would not allocate or take. A stitcher without a table remaps each
 *         camera into its buffer first, which needs none. The device's refusal is not thrown,
 *         and where no CUDA error was pending before it, it leaves none for a later call to find
 *         (detail::upload_tap_table()); the stitchers say that they go without
 *         (note_missing_tap_table()). They ask for the table after the scratch buffers and remap
 *         maps they allocate at construction, whose results they do not check, and after the
 *         levels of a pyramid (allocate_levels_ahead()), so that a device with room for all but
 *         the table refuses the table and not a scratch buffer, a map or a level. The host arrays
 *         the table is built in are allocated as any other, and a host out of memory throws.
 */
template <typename LoneCameras>
inline std::unique_ptr<CudaMat<int>> upload_lone_taps(
    const cv::Mat& device_mask,
    LoneCameras&& lone_cameras,
    const std::vector<cv::Mat>& remap_x,
    const std::vector<cv::Mat>& remap_y,
    const std::vector<cv::Point>& positions) {
  // Widening is exact, so these are the values a kernel sees when it casts a weight to float.
  cv::Mat weights;
  device_mask.convertTo(weights, CV_32F);
  const std::vector<unsigned char> lone = lone_cameras(weights.ptr<float>(), weights.total());
  const int width = weights.cols;
  const int height = weights.rows;
  // Four bytes a mask channel and pixel on the host, not needed while the table is built.
  weights.release();
  return detail::upload_taps(lone, width, height, remap_x, remap_y, positions);
}

/**
 * @brief Whether a hard seam from `T_input` frames into a `T_output` canvas can read a lone-tap
 *        table in place of the seam map and the remap maps: batched_remap_hard_seam_taps().
 *
 * That is compiled from the CUDA sources for the types in INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS
 * (cudaRemap.cu), which this has to match. Any other backend reads the seam map and the maps.
 */
template <typename T_input, typename T_output>
inline constexpr bool kHardSeamTaps =
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
    (std::is_same_v<T_input, T_output> &&
     (std::is_same_v<T_input, uchar3> || std::is_same_v<T_input, uchar4> || std::is_same_v<T_input, float3> ||
      std::is_same_v<T_input, float4> || std::is_same_v<T_input, half4> || std::is_same_v<T_input, float1> ||
      std::is_same_v<T_input, uchar1> || std::is_same_v<T_input, __half>)) ||
    (std::is_same_v<T_input, Rgb10A2> && std::is_same_v<T_output, half4>);
#else
    false;
#endif

/**
 * @brief Whether any frames a stitcher that writes `T_output` canvases is handed can take that
 *        route: frames of the canvas's own pixel type, or packed Rgb10A2. A stitcher builds the
 *        table only then; any other would upload four bytes a canvas pixel and never read them.
 */
template <typename T_output>
inline constexpr bool kHardSeamTapsInto = kHardSeamTaps<T_output, T_output> || kHardSeamTaps<Rgb10A2, T_output>;

/**
 * @brief Uploads the lone-tap table of a hard-seam map over cameras with these remap maps, for
 *        batched_remap_hard_seam_taps().
 *
 * @param labels        The seam map as it is uploaded: CV_8U, one label per canvas pixel, in one
 *                      run of rows, which is how the uploader copies it.
 * @param camera_labels The label each camera owns, in the order the remap takes the cameras. A
 *                      pixel with any other label belongs to no camera.
 * @param remap_x,remap_y,positions As for upload_lone_taps().
 * @return The table, the size of the seam map, or null where there is none to be had: a number of
 *         cameras that kernel does not take (fewer than two, or more than a tap can number), a
 *         seam map that is not as above, or whatever leaves upload_lone_taps() without one, a
 *         table the device will not take included. A stitcher without a table renders the seam
 *         from the seam map and the remap maps, and says that it goes without where it has a
 *         number of cameras that kernel takes (note_missing_tap_table()). As there, the device's
 *         refusal is not thrown and, where no CUDA error was pending before it, leaves none for
 *         a later call to find (detail::upload_tap_table()); the stitchers ask for this table
 *         after everything else they allocate at construction, so that a device with room for
 *         all of that but the table refuses the table and not a scratch buffer or a map; and a
 *         host out of memory throws.
 *         The order covers the constructor only. On the frame route
 *         a canvas process() allocates for a caller that hands it none is asked for after the
 *         table, and so is what the two-camera stitcher's pyramid dump allocates. The stitchers
 *         ask for no table over a seam map that is not their canvas's size
 *         (hard_seam_taps_would_fit()).
 */
inline std::unique_ptr<CudaMat<int>> upload_hard_seam_taps(
    const cv::Mat& labels,
    const std::vector<unsigned char>& camera_labels,
    const std::vector<cv::Mat>& remap_x,
    const std::vector<cv::Mat>& remap_y,
    const std::vector<cv::Point>& positions) {
  if (labels.type() != CV_8U || !labels.isContinuous() || camera_labels.size() != remap_x.size() ||
      camera_labels.size() < 2 || camera_labels.size() > static_cast<size_t>(kLoneTapCameraLimit))
    return nullptr;
  // The first camera that owns a label has it, as in the kernels this stands in for.
  unsigned char camera_of_label[256];
  std::fill(std::begin(camera_of_label), std::end(camera_of_label), kNoLoneCamera);
  for (size_t camera = camera_labels.size(); camera-- > 0;)
    camera_of_label[camera_labels[camera]] = static_cast<unsigned char>(camera);
  std::vector<unsigned char> lone(labels.total());
  for (int y = 0; y < labels.rows; ++y) {
    const unsigned char* row = labels.ptr<unsigned char>(y);
    for (int x = 0; x < labels.cols; ++x)
      lone[static_cast<size_t>(y) * labels.cols + x] = camera_of_label[row[x]];
  }
  return detail::upload_taps(lone, labels.cols, labels.rows, remap_x, remap_y, positions);
}

/**
 * @brief Whether a hard seam can be rendered into `canvas` from this lone-tap table: there is a
 *        table, and the canvas is its width and height.
 *
 * batched_remap_hard_seam_taps() finds a canvas pixel's tap at `y * canvas width + x`, in a table
 * that is the size of the stitcher's seam map. On a canvas of another width it would read other
 * pixels' taps, and on one with more pixels it would read past the table. Such a canvas is
 * rendered from the seam map and the remap maps, as it was before there were tables. The canvas's
 * rows may be padded: the kernel addresses it a pixel at a time.
 */
template <typename T_canvas>
inline bool hard_seam_taps_fit(const CudaMat<int>* taps, const CudaMat<T_canvas>& canvas) {
  return taps != nullptr && taps->width() == canvas.width() && taps->height() == canvas.height();
}

/**
 * @brief Whether the table of this seam map would fit a stitcher's own canvas: the map is the
 *        panorama's width and height.
 *
 * A table is the size of the seam map it is built from. One of another size fits no canvas the
 * stitcher allocates (hard_seam_taps_fit()), so every such frame would go by the seam map with
 * four bytes a seam-map pixel on the device unread. The stitchers build no table then and say so
 * (note_missing_tap_table()). The three-camera stitcher uploads its seam map as it is handed, of
 * whatever size. The other two stretch a smaller one to the canvas first and, in a build without
 * assertions, keep a larger one.
 */
inline bool hard_seam_taps_would_fit(const cv::Mat& labels, int canvas_width, int canvas_height) {
  return labels.cols == canvas_width && labels.rows == canvas_height;
}

/**
 * @brief Whether such a blend over `workspace` can write `canvas`: a pixel type it converts to,
 *        and the same width, height and batch size.
 *
 * The canvas's rows may be padded, which is_flat_like() cannot allow: this blend addresses the
 * canvas a pixel at a time, as the copy it replaces does.
 */
template <typename T_canvas, typename T_workspace>
bool blend_converts_to(const CudaMat<T_canvas>& canvas, const CudaMat<T_workspace>& workspace) {
  if constexpr (kBlendConvertsTo<T_canvas, T_workspace>) {
    return canvas.width() == workspace.width() && canvas.height() == workspace.height() &&
        canvas.batch_size() == workspace.batch_size();
  } else {
    return false;
  }
}
} // namespace hm

// Include inline implementations for template methods.
#include "cudaMat.inl"
