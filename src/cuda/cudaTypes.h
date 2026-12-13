#pragma once

#include <cupano/gpu/gpu_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

/*----------------------------------------------------------------------------
  Additional vector types for half (float16), USHORT, and bfloat16.

  CUDA provides __half and __half4 in cuda_fp16.h, but we want to use our own custom half4.
  CUDA’s built-in vector types (e.g. uchar3) are available for USHORT as well.
-----------------------------------------------------------------------------*/

#ifndef HALF3_DEFINED
#define HALF3_DEFINED
/**
 * @brief 3-element vector of __half values.
 */
struct half3 {
  __half x, y, z;
};
#endif

#ifndef HALF4_DEFINED
#define HALF4_DEFINED
/**
 * @brief Custom 4-element vector of __half values.
 *
 * This struct is defined to replace CUDA’s __half4.
 */
struct half4 {
  __half x, y, z, w;
};
#endif

// Packed NVIDIA RGB10A2: R occupies bits 0..9, G 10..19, B 20..29.
// Source alpha is ignored: panorama alpha represents mapping validity.
struct Rgb10A2 {
  uint32_t value;
};
static_assert(sizeof(Rgb10A2) == 4, "RGB10A2 must remain packed");

// USHORT types are typically provided by CUDA as "ushort3", "ushort4" etc.
// If not available, you could define your own similar to half3/half4.
#if GPU_HAS_BF16
#ifndef BF16_3_DEFINED
#define BF16_3_DEFINED
/**
 * @brief 3-element vector of gpu_bfloat16 values.
 */
struct bfloat16_3 {
  gpu_bfloat16 x, y, z;
};
#endif

#ifndef BF16_4_DEFINED
#define BF16_4_DEFINED
/**
 * @brief 4-element vector of gpu_bfloat16 values.
 */
struct bfloat16_4 {
  gpu_bfloat16 x, y, z, w;
};
#endif
#endif

//------------------------------------------------------------------------------
// Trait templates to convert a pointer to a CUDA vector type into a pointer
// to its base scalar type.
//------------------------------------------------------------------------------

/**
 * @brief Primary template for BaseScalar.
 *
 * This template should be specialized for each CUDA vector or scalar type.
 */
template <typename T>
struct BaseScalar; // no definition for the primary template

template <>
struct BaseScalar<Rgb10A2> {
  using type = uint32_t;
};

// --- 1-channel types ---
template <>
struct BaseScalar<unsigned char> {
  using type = unsigned char;
};

template <>
struct BaseScalar<uchar1> {
  using type = unsigned char;
};

template <>
struct BaseScalar<unsigned short> {
  using type = unsigned short;
};

template <>
struct BaseScalar<int> {
  using type = int;
};

template <>
struct BaseScalar<float> {
  using type = float;
};

template <>
struct BaseScalar<float1> {
  using type = float;
};

template <>
struct BaseScalar<__half> {
  using type = __half;
};

#if GPU_HAS_BF16
template <>
struct BaseScalar<gpu_bfloat16> {
  using type = gpu_bfloat16;
};
#endif
// --- 3-channel types ---
template <>
struct BaseScalar<uchar3> {
  using type = unsigned char;
};

template <>
struct BaseScalar<ushort3> {
  using type = unsigned short;
};

template <>
struct BaseScalar<int3> {
  using type = int;
};

template <>
struct BaseScalar<float3> {
  using type = float;
};

template <>
struct BaseScalar<half3> {
  using type = __half;
};

#if GPU_HAS_BF16
template <>
struct BaseScalar<bfloat16_3> {
  using type = gpu_bfloat16;
};
#endif

// --- 4-channel types ---
template <>
struct BaseScalar<uchar4> {
  using type = unsigned char;
};

template <>
struct BaseScalar<ushort4> {
  using type = unsigned short;
};

template <>
struct BaseScalar<int4> {
  using type = int;
};

template <>
struct BaseScalar<float4> {
  using type = float;
};

template <>
struct BaseScalar<half4> {
  using type = __half;
};

#if GPU_HAS_BF16
template <>
struct BaseScalar<bfloat16_4> {
  using type = gpu_bfloat16;
};
#endif

/**
 * @brief Helper alias to obtain the base scalar type.
 *
 * For example, BaseScalar_t<float3> is float, and BaseScalar_t<half4> is __half.
 */
template <typename T>
using BaseScalar_t = typename BaseScalar<T>::type;

/**
 * @brief Struct about the CUDA surface that is simple and small enough
 *        to be passed efficiently by value to a CUDA kernel
 *
 * @tparam T
 */
template <typename T>
struct CudaSurface final {
  T* __restrict__ d_ptr;
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t pitch;
};

// Utility functions for dealing with pitch advances
template <typename T>
inline __device__ T* advance_bytes(T* current, ptrdiff_t diff) {
  return reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(current) + diff);
}

template <typename T>
inline __device__ const T* advance_bytes(const T* current, ptrdiff_t diff) {
  return reinterpret_cast<const T*>(reinterpret_cast<const unsigned char*>(current) + diff);
}

template <typename T>
inline __device__ T* surface_ptr(CudaSurface<T>& surf, int batch_nr, int xpos, int ypos) {
  size_t batch_offset = 0;
  if (batch_nr != 0) {
    batch_offset = batch_nr * surf.pitch * surf.height;
  }
  return advance_bytes(surf.d_ptr, batch_offset + ypos * surf.pitch) + xpos;
}

template <typename T>
inline __device__ const T* surface_ptr(const CudaSurface<T>& surf, int batch_nr, int xpos, int ypos) {
  size_t batch_offset = 0;
  if (batch_nr != 0) {
    batch_offset = batch_nr * surf.pitch * surf.height;
  }
  return advance_bytes(surf.d_ptr, batch_offset + ypos * surf.pitch) + xpos;
}

template <typename T>
inline size_t total_size(const CudaSurface<T>& surface, int batch_size = 1) {
  return surface.pitch * surface.height * batch_size;
}

/**
 * @brief A camera as a soft-seam remap reads it: its frames, its maps, and where its remap grid
 *        sits on the canvas. Small enough to pass to a kernel by value.
 *
 * `outsideAlpha` is the alpha a four-channel pixel gets where its map entry points outside the
 * frame without being the unmapped marker: 255 from batched_remap_kernel_ex_offset(), 0 from the
 * three-camera fused remap. An unmapped pixel is transparent either way, and so is every pixel
 * outside the grid.
 */
template <typename T>
struct RemapSource final {
  CudaSurface<T> src;
  const unsigned short* mapX;
  const unsigned short* mapY;
  int offsetX;
  int offsetY;
  int remapW;
  int remapH;
  int outsideAlpha;
};

/// N cameras for an N-camera kernel, by value: no table to upload, and none to keep alive.
template <typename T, int N_IMAGES>
struct RemapSources final {
  RemapSource<T> image[N_IMAGES];
};

/**
 * @brief What a lone-camera map holds where no one camera has all of a pixel's weight.
 *
 * A lone-camera map is a byte for each pixel of a blend mask: the camera that has all the weight
 * there, counted from zero, or this. A seam mask gives one camera all the weight over most of a
 * canvas - everywhere outside the seam bands. cudaLoneCameraMap(), ...3() and ...N() build the
 * map with the test the blend kernel applies to the weights themselves, so it says nothing the
 * mask does not. It stays on the host: what a kernel reads is the lone-tap table made from it.
 */
constexpr unsigned char kNoLoneCamera = 255;

/**
 * @brief What a lone-tap table holds where a blend has to work the pixel out for itself.
 *
 * A lone tap is one int for a canvas pixel that a single camera has all the weight of: which
 * camera, and the position in its frame that its remap maps give for that pixel. Neither changes
 * from frame to frame, so cudaLoneTaps() looks both up once. A blend over cameras that are
 * remapped as they are read (RemapSource) then reads the tap and the frame pixel it names, where
 * it would have read the weights to find the camera, the camera's two map entries to find the
 * position, and the pixel last, each read waiting on the one before.
 *
 * The table says nothing the mask and the maps do not, and a kernel takes a tap only for what it
 * can check: it compares the position with the frame it is handed and, where the position is
 * outside or there is no tap, goes by the mask and the maps as it would without the table.
 *
 * That is a blend. The table has a second reader, which has nothing to fall back on:
 * batched_remap_hard_seam_taps() (cudaRemap.h) renders a hard seam from the table of a seam map
 * and is handed neither that map nor the remap maps, so no tap, or a tap outside the frame, is
 * the default pixel there and final. Such a table has to hold a tap wherever the kernels that go
 * by the seam map would copy a frame pixel. It does for frames no wider or higher than
 * kLoneTapCoordLimit, which hard_seam_taps_cover() checks before every launch.
 *
 * Bits 0-13 hold the frame column, bits 14-27 the row, bits 28-30 the camera, and bit 31 is
 * clear; kNoLoneTap is negative.
 */
constexpr int kNoLoneTap = -1;
constexpr int kLoneTapCoordBits = 14;
constexpr int kLoneTapCoordLimit = 1 << kLoneTapCoordBits;
constexpr int kLoneTapCameraLimit = 8;

inline __host__ __device__ int lone_tap(int camera, int srcX, int srcY) {
  return (camera << (2 * kLoneTapCoordBits)) | (srcY << kLoneTapCoordBits) | srcX;
}
inline __host__ __device__ int lone_tap_camera(int tap) {
  return tap >> (2 * kLoneTapCoordBits);
}
inline __host__ __device__ int lone_tap_x(int tap) {
  return tap & (kLoneTapCoordLimit - 1);
}
inline __host__ __device__ int lone_tap_y(int tap) {
  return (tap >> kLoneTapCoordBits) & (kLoneTapCoordLimit - 1);
}

/// A camera's remap maps as the host holds them, and where its remap grid sits on the canvas.
struct HostRemapMaps final {
  const unsigned short* mapX;
  const unsigned short* mapY;
  int offsetX;
  int offsetY;
  int remapW;
  int remapH;
};

/**
 * @brief The lone-tap table (kNoLoneTap) of a blend mask over cameras that are remapped as they
 *        are read.
 *
 * A pixel gets a tap where the lone-camera map names a camera, the pixel is on that camera's
 * remap grid, and the map entry there is a position the tap has the bits for. Everything else is
 * kNoLoneTap, the unmapped marker included: those are the pixels a blend works out from the mask,
 * and the pixels a hard seam rendered from the table leaves the default (kNoLoneTap).
 *
 * @param loneCamera cudaLoneCameraMap(), ...3() or ...N() of the mask, [height x width].
 * @param cameras    The maps the blend's RemapSources will carry, in the same order.
 * @param numCameras How many, at most kLoneTapCameraLimit.
 */
inline std::vector<int> cudaLoneTaps(
    const unsigned char* loneCamera,
    int width,
    int height,
    const HostRemapMaps* cameras,
    int numCameras) {
  std::vector<int> taps(static_cast<size_t>(width) * height, kNoLoneTap);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const size_t pixel = static_cast<size_t>(y) * width + x;
      const int camera = loneCamera[pixel];
      if (camera >= numCameras || camera >= kLoneTapCameraLimit)
        continue;
      const HostRemapMaps& maps = cameras[camera];
      const int rx = x - maps.offsetX;
      const int ry = y - maps.offsetY;
      if (rx < 0 || ry < 0 || rx >= maps.remapW || ry >= maps.remapH)
        continue;
      const size_t entry = static_cast<size_t>(ry) * maps.remapW + rx;
      const int srcX = maps.mapX[entry];
      const int srcY = maps.mapY[entry];
      if (srcX < kLoneTapCoordLimit && srcY < kLoneTapCoordLimit)
        taps[pixel] = lone_tap(camera, srcX, srcY);
    }
  }
  return taps;
}

/**
 * @brief The part of an image, or of one of its pyramid levels, that can hold anything but zero:
 *        the half-open rectangle [x0, x1) x [y0, y1).
 *
 * Small enough to be passed to a kernel by value.
 */
struct ImageExtent {
  int x0, y0, x1, y1;
};

inline __host__ __device__ bool extent_contains(const ImageExtent& extent, int x, int y) {
  return x >= extent.x0 && x < extent.x1 && y >= extent.y0 && y < extent.y1;
}

/// The extent of anything with x, y, width and height, such as a cv::Rect.
template <typename Rect>
inline ImageExtent extent_of(const Rect& rect) {
  return ImageExtent{rect.x, rect.y, rect.x + rect.width, rect.y + rect.height};
}

/// `extent` clipped to a width x height image; an extent that misses the image comes back empty.
inline ImageExtent clip_extent(const ImageExtent& extent, int width, int height) {
  const ImageExtent clipped{
      extent.x0 > 0 ? extent.x0 : 0,
      extent.y0 > 0 ? extent.y0 : 0,
      extent.x1 < width ? extent.x1 : width,
      extent.y1 < height ? extent.y1 : height};
  return (clipped.x0 < clipped.x1 && clipped.y0 < clipped.y1) ? clipped : ImageExtent{0, 0, 0, 0};
}

/// Whether a clipped `inner` lies inside `outer`; an empty one lies inside anything.
inline bool extent_within(const ImageExtent& inner, const ImageExtent& outer) {
  return inner.x0 >= inner.x1 || inner.y0 >= inner.y1 ||
      (inner.x0 >= outer.x0 && inner.y0 >= outer.y0 && inner.x1 <= outer.x1 && inner.y1 <= outer.y1);
}

/**
 * @brief Whether every image still lies inside the extent its pyramid was first built for.
 *
 * A blend context zeroes its levels once and from then on builds them inside `levelExtents`,
 * which the first blend derives from `imageExtents`. That stays right for an image that is zero
 * outside the level-0 extent, so a caller may shrink an entry of `imageExtents` afterwards, which
 * changes nothing, but not grow one: the levels would stay zero where the image no longer is.
 */
template <typename ImageExtents, typename LevelExtents>
inline bool extents_within_latched(
    const ImageExtents& imageExtents,
    const LevelExtents& levelExtents,
    int width,
    int height) {
  for (size_t i = 0; i < imageExtents.size(); i++) {
    if (!extent_within(clip_extent(imageExtents[i], width, height), levelExtents[i][0]))
      return false;
  }
  return true;
}

/**
 * @brief The extent one pyramid level down from a clipped `extent`.
 *
 * A level is built by averaging 2x2 blocks, and a block of zeros averages to zero, so a pixel of
 * the next level can be non-zero only where its block touches the extent: columns
 * [x0 / 2, (x1 + 1) / 2), and rows likewise. That never reaches past the next level's own size,
 * which is the source's halved and rounded up.
 */
inline ImageExtent halve_extent(const ImageExtent& extent) {
  return ImageExtent{extent.x0 / 2, extent.y0 / 2, (extent.x1 + 1) / 2, (extent.y1 + 1) / 2};
}
