#include <cupano/gpu/gpu_runtime.h>
#include <device_launch_parameters.h>
#include "cudaRemap.h" // Assumed to declare these host functions

#include "cudaUtils.cuh"

#include <cassert>
#include <limits>

using namespace hm::cupano::cuda;
namespace {

constexpr unsigned short kUnmappedPositionValue = std::numeric_limits<unsigned short>::max();

//------------------------------------------------------------------------------
// Templated Batched Remap Kernel EX (unchanged)
//------------------------------------------------------------------------------
template <typename T_in, typename T_out>
__global__ void BatchedRemapKernelEx(
    const T_in* src,
    int srcW,
    int srcH,
    T_out* dest,
    int destW,
    int destH,
    const unsigned short* mapX,
    const unsigned short* mapY,
    T_in deflt,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= destW || y >= destH)
    return;

  int srcImageSize = srcW * srcH;
  int destImageSize = destW * destH;

  T_out* destImage = dest + b * destImageSize;

  const int destIdx = y * destW + x;
  const int srcX = static_cast<int>(mapX[destIdx]);
  const int srcY = static_cast<int>(mapY[destIdx]);

  if (srcX < srcW && srcY < srcH) {
    const T_in* srcImage = src + b * srcImageSize;
    int srcIdx = srcY * srcW + srcX;
    destImage[destIdx] = perform_cast<T_out>(srcImage[srcIdx]);
  } else {
    destImage[destIdx] = remap_default<T_out>(deflt);
  }
}

//------------------------------------------------------------------------------
// NEW: Templated Batched Remap Kernel EX with Offset (Single-channel)
//------------------------------------------------------------------------------
template <typename T_in, typename T_out>
__global__ void BatchedRemapKernelExOffset(
    const CudaSurface<T_in> src,
    CudaSurface<T_out> dest,
    const unsigned short* mapX, // mapping arrays of size (remapW x remapH)
    const unsigned short* mapY,
    T_in deflt,
    int batchSize,
    int remapW,
    int remapH,
    int offsetX,
    int offsetY,
    bool no_unmapped_write) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  // Coordinates within the remap region.
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= remapW || y >= remapH)
    return;

  int destX = offsetX + x;
  int destY = offsetY + y;
  if (destX < 0 || destX >= dest.width || destY < 0 || destY >= dest.height)
    return;

  int destImageSizeBytes = dest.height * dest.pitch;

  T_out* destImage = advance_bytes(dest.d_ptr, b * destImageSizeBytes);
  T_out* dest_pos = advance_bytes(destImage, destY * dest.pitch) + destX;

  int mapIdx = y * remapW + x;

  int srcX = static_cast<int>(mapX[mapIdx]);
  int srcY = static_cast<int>(mapY[mapIdx]);

  if constexpr (sizeof(T_out) / sizeof(BaseScalar_t<T_out>) == 4) {
    if (no_unmapped_write && srcX == kUnmappedPositionValue) {
      // Don't write anything for alpha 0
      return;
    }
  }

  if (srcX < src.width && srcY < src.height) {
    int srcImageSizeBytes = src.height * src.pitch;
    const T_in* srcImage = advance_bytes(src.d_ptr, b * srcImageSizeBytes);
    const T_in* src_pos = advance_bytes(srcImage, srcY * src.pitch) + srcX;
    *dest_pos = perform_cast<T_out>(*src_pos);
  } else {
    if (!no_unmapped_write || srcX != kUnmappedPositionValue) {
      *dest_pos = remap_default<T_out>(deflt);
      if constexpr (sizeof(T_out) / sizeof(BaseScalar_t<T_out>) == 4) {
        // Has an alpha channel, so clear it
        if (srcX == kUnmappedPositionValue) {
          dest_pos->w = 0;
        } else {
          dest_pos->w = BaseScalar_t<T_out>(255);
        }
      }
    }
  }
}

//------------------------------------------------------------------------------
// NEW: Templated Batched Remap Kernel EX with Offset over a ROI in remap coords
//------------------------------------------------------------------------------
template <typename T_in, typename T_out>
__global__ void BatchedRemapKernelExOffsetROI(
    const CudaSurface<T_in> src,
    CudaSurface<T_out> dest,
    const unsigned short* mapX, // mapping arrays of size (remapW x remapH)
    const unsigned short* mapY,
    T_in deflt,
    int batchSize,
    int remapW,
    int remapH,
    int offsetX,
    int offsetY,
    int roiX,
    int roiY,
    int roiW,
    int roiH,
    bool no_unmapped_write) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  // Coordinates within the ROI region.
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= roiW || y >= roiH)
    return;

  const int mapXpos = roiX + x;
  const int mapYpos = roiY + y;
  if (mapXpos < 0 || mapXpos >= remapW || mapYpos < 0 || mapYpos >= remapH)
    return;

  const int destX = offsetX + mapXpos;
  const int destY = offsetY + mapYpos;
  if (destX < 0 || destX >= dest.width || destY < 0 || destY >= dest.height)
    return;

  int destImageSizeBytes = dest.height * dest.pitch;

  T_out* destImage = advance_bytes(dest.d_ptr, b * destImageSizeBytes);
  T_out* dest_pos = advance_bytes(destImage, destY * dest.pitch) + destX;

  int mapIdx = mapYpos * remapW + mapXpos;
  int srcX = static_cast<int>(mapX[mapIdx]);
  int srcY = static_cast<int>(mapY[mapIdx]);

  if constexpr (sizeof(T_out) / sizeof(BaseScalar_t<T_out>) == 4) {
    if (no_unmapped_write && srcX == kUnmappedPositionValue) {
      // Don't write anything for alpha 0.
      return;
    }
  }

  if (srcX < src.width && srcY < src.height) {
    int srcImageSizeBytes = src.height * src.pitch;
    const T_in* srcImage = advance_bytes(src.d_ptr, b * srcImageSizeBytes);
    const T_in* src_pos = advance_bytes(srcImage, srcY * src.pitch) + srcX;
    *dest_pos = perform_cast<T_out>(*src_pos);
  } else {
    if (!no_unmapped_write || srcX != kUnmappedPositionValue) {
      *dest_pos = remap_default<T_out>(deflt);
      if constexpr (sizeof(T_out) / sizeof(BaseScalar_t<T_out>) == 4) {
        if (srcX == kUnmappedPositionValue) {
          dest_pos->w = 0;
        } else {
          dest_pos->w = BaseScalar_t<T_out>(255);
        }
      }
    }
  }
}

//------------------------------------------------------------------------------
// NEW: Templated Batched Remap Kernel EX with Offset (Single-channel)
//------------------------------------------------------------------------------
template <typename T_in, typename T_out>
__global__ void BatchedRemapKernelExOffsetWithDestMap(
    const CudaSurface<T_in> src,
    CudaSurface<T_out> dest,
    const unsigned short* mapX, // mapping arrays of size (remapW x remapH)
    const unsigned short* mapY,
    T_in deflt,
    int this_image_index,
    const unsigned char* dest_image_map,
    int batchSize,
    int remapW,
    int remapH,
    int offsetX,
    int offsetY) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  // Coordinates within the remap region.
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= remapW || y >= remapH)
    return;

  int destX = offsetX + x;
  int destY = offsetY + y;
  if (destX < 0 || destX >= dest.width || destY < 0 || destY >= dest.height)
    return;

  // No pitch on the mask right now
  int checkIdx = destY * dest.width + destX;
  if (dest_image_map[checkIdx] == this_image_index) {
    int mapIdx = y * remapW + x;
    int srcX = static_cast<int>(mapX[mapIdx]);
    int srcY = static_cast<int>(mapY[mapIdx]);

    if (srcX < src.width && srcY < src.height) {
      const T_in* src_pos = surface_ptr(src, b, srcX, srcY);
      *surface_ptr(dest, b, destX, destY) = perform_cast<T_out>(*src_pos);
    } else {
      *surface_ptr(dest, b, destX, destY) = remap_default<T_out>(deflt);
    }
  }
}

//------------------------------------------------------------------------------
// Fused hard-seam remap for two images (select per-pixel input by dest map)
//------------------------------------------------------------------------------

// Gathers one pixel from `source`, leaving `out_pixel` alone when the pixel falls outside the
// camera's remap grid or maps outside its frame. Taking the address of a kernel parameter (a
// pointer or reference to the winning HardSeamSource) would force both parameter structs out of
// parameter space into local memory, so the caller branches and passes each one directly instead.
template <typename T, typename T_out>
__device__ __forceinline__ void gather_hard_seam_pixel(
    const HardSeamSource<T>& source,
    int b,
    int x,
    int y,
    T_out& out_pixel) {
  const int rx = x - source.offsetX;
  const int ry = y - source.offsetY;
  if (rx < 0 || ry < 0 || rx >= source.remapW || ry >= source.remapH)
    return;
  const int mapIdx = ry * source.remapW + rx;
  const int srcX = static_cast<int>(source.mapX[mapIdx]);
  const int srcY = static_cast<int>(source.mapY[mapIdx]);
  if (srcX < static_cast<int>(source.src.width) && srcY < static_cast<int>(source.src.height)) {
    out_pixel = perform_cast<T_out>(*surface_ptr(source.src, b, srcX, srcY));
  }
}

template <typename T, typename T_out>
__global__ void BatchedRemapHardSeamKernel2(
    const HardSeamSource<T> image0,
    const HardSeamSource<T> image1,
    T deflt,
    const unsigned char* __restrict__ dest_image_map,
    CudaSurface<T_out> dest,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= static_cast<int>(dest.width) || y >= static_cast<int>(dest.height))
    return;

  // Every destination pixel is written. The per-camera launches this replaces skipped the pixels
  // they did not own, leaving those to a separate full-canvas clear; writing the default here
  // produces the same value and retires the clear.
  T_out out_pixel = remap_default<T_out>(deflt);

  const unsigned char label = dest_image_map[y * static_cast<int>(dest.width) + x];
  if (label == image0.label) {
    gather_hard_seam_pixel(image0, b, x, y, out_pixel);
  } else if (label == image1.label) {
    gather_hard_seam_pixel(image1, b, x, y, out_pixel);
  }
  *surface_ptr(dest, b, x, y) = out_pixel;
}

//------------------------------------------------------------------------------
// NEW: Fused hard-seam remap for N images (select per-pixel input by dest map)
//------------------------------------------------------------------------------
template <typename T, typename T_out>
__global__ void BatchedRemapHardSeamKernelN(
    const CudaSurface<T>* inputs, // length n_images
    const unsigned short* const* mapX_ptrs, // length n_images
    const unsigned short* const* mapY_ptrs, // length n_images
    const int2* offsets, // length n_images
    const int2* sizes, // length n_images (w,h)
    int n_images,
    const unsigned char* dest_image_map, // [H×W] indexed [0..n_images-1]
    CudaSurface<T_out> dest,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= static_cast<int>(dest.width) || y >= static_cast<int>(dest.height))
    return;

  // Every destination pixel is written, including the ones with no valid source. Those used to
  // be left alone for a separate full-canvas cudaMemsetAsync to have blacked out beforehand;
  // writing the black here costs nothing (the store happens either way) and removes a whole
  // canvas-sized write pass from every frame. Callers must not assume the destination is
  // preserved where a pixel has no source.
  T_out out_pixel = T_out{};

  const int maskIdx = y * static_cast<int>(dest.width) + x;
  const int imageIndex = static_cast<int>(dest_image_map[maskIdx]);
  if (imageIndex >= 0 && imageIndex < n_images) {
    const int2 off = offsets[imageIndex];
    const int2 sz = sizes[imageIndex];
    const int rx = x - off.x;
    const int ry = y - off.y;
    if (rx >= 0 && ry >= 0 && rx < sz.x && ry < sz.y) {
      const int mapIdx = ry * sz.x + rx;
      const int srcX = static_cast<int>(mapX_ptrs[imageIndex][mapIdx]);
      const int srcY = static_cast<int>(mapY_ptrs[imageIndex][mapIdx]);
      const CudaSurface<T> src = inputs[imageIndex];
      if (srcX != kUnmappedPositionValue && srcX < static_cast<int>(src.width) && srcY < static_cast<int>(src.height)) {
        out_pixel = perform_cast<T_out>(*surface_ptr(src, b, srcX, srcY));
      }
    }
  }
  *surface_ptr(dest, b, x, y) = out_pixel;
}

//------------------------------------------------------------------------------
// Fused hard-seam remap through a lone-tap table (kNoLoneTap, cudaTypes.h)
//------------------------------------------------------------------------------

// N cameras' frames, by value: no table to upload each frame, and none to keep alive.
template <typename T, int N_IMAGES>
struct HardSeamFrames {
  CudaSurface<T> image[N_IMAGES];
};

// The tap says which camera owns the pixel and where in its frame the maps put it, so this reads
// the tap and that pixel and neither the seam map nor the remap maps. No tap is a pixel no camera
// owns, or one its owner does not map; a tap outside the frame is a map entry outside the frame.
// Both get the default, as they do from the kernels above.
//
// The frames stay in parameter space: they are only ever indexed by the counter of a loop the
// compiler unrolls, and the one the tap names is taken with pick_surface(), which says why.
template <typename T, typename T_out, int N_IMAGES>
__global__ void BatchedRemapHardSeamTapsKernel(
    const HardSeamFrames<T, N_IMAGES> frames,
    T deflt,
    const int* __restrict__ taps,
    CudaSurface<T_out> dest,
    int batchSize) {
  int b = blockIdx.z;
  if (b >= batchSize)
    return;

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= static_cast<int>(dest.width) || y >= static_cast<int>(dest.height))
    return;

  T_out out_pixel = remap_default<T_out>(deflt);

  const int tap = taps[y * static_cast<int>(dest.width) + x];
  if (tap >= 0) {
    // src stays empty when the tap names none of these cameras. Its width and height are then
    // zero, so nothing is read.
    const int camera = lone_tap_camera(tap);
    CudaSurface<T> src{};
#pragma unroll
    for (int i = 0; i < N_IMAGES; ++i) {
      src = pick_surface(i == camera, frames.image[i], src);
    }
    const int srcX = lone_tap_x(tap);
    const int srcY = lone_tap_y(tap);
    if (srcX < static_cast<int>(src.width) && srcY < static_cast<int>(src.height)) {
      out_pixel = perform_cast<T_out>(*surface_ptr(src, b, srcX, srcY));
    }
  }
  *surface_ptr(dest, b, x, y) = out_pixel;
}

template <typename T, typename T_out, int N_IMAGES>
cudaError_t launch_hard_seam_taps(
    const CudaSurface<T>* frames,
    T deflt,
    const int* d_taps,
    CudaSurface<T_out> dest,
    int batchSize,
    cudaStream_t stream) {
  HardSeamFrames<T, N_IMAGES> by_value{};
  for (int i = 0; i < N_IMAGES; ++i)
    by_value.image[i] = frames[i];
  dim3 blockDim(32, 8, 1);
  dim3 gridDim(
      (static_cast<int>(dest.width) + blockDim.x - 1) / blockDim.x,
      (static_cast<int>(dest.height) + blockDim.y - 1) / blockDim.y,
      batchSize);
  BatchedRemapHardSeamTapsKernel<T, T_out, N_IMAGES>
      <<<gridDim, blockDim, 0, stream>>>(by_value, deflt, d_taps, dest, batchSize);
  return cudaGetLastError();
}

} // anonymous namespace

//------------------------------------------------------------------------------
// Host Function: Batched Remap EX (unchanged)
//------------------------------------------------------------------------------
template <typename T_in, typename T_out>
cudaError_t batched_remap_kernel_ex(
    const T_in* d_src,
    int srcW,
    int srcH,
    T_out* d_dest,
    int destW,
    int destH,
    const unsigned short* d_mapX,
    const unsigned short* d_mapY,
    T_in deflt,
    int batchSize,
    cudaStream_t stream) {
  dim3 blockDim(32, 8, 1);
  dim3 gridDim((destW + blockDim.x - 1) / blockDim.x, (destH + blockDim.y - 1) / blockDim.y, batchSize);
  BatchedRemapKernelEx<T_in, T_out>
      <<<gridDim, blockDim, 0, stream>>>(d_src, srcW, srcH, d_dest, destW, destH, d_mapX, d_mapY, deflt, batchSize);
  return cudaGetLastError();
}

//------------------------------------------------------------------------------
// Host Function: Batched Remap EX with Offset (Single-channel)
//------------------------------------------------------------------------------

template <typename T_in, typename T_out>
cudaError_t batched_remap_kernel_ex_offset(
    const CudaSurface<T_in>& src,
    const CudaSurface<T_out>& dest,
    const unsigned short* d_mapX,
    const unsigned short* d_mapY,
    T_in deflt,
    int batchSize,
    int remapW,
    int remapH,
    int offsetX,
    int offsetY,
    bool no_unmapped_write,
    cudaStream_t stream) {
  dim3 blockDim(32, 8, 1);
  dim3 gridDim((remapW + blockDim.x - 1) / blockDim.x, (remapH + blockDim.y - 1) / blockDim.y, batchSize);
  BatchedRemapKernelExOffset<T_in, T_out><<<gridDim, blockDim, 0, stream>>>(
      src, dest, d_mapX, d_mapY, deflt, batchSize, remapW, remapH, offsetX, offsetY, no_unmapped_write);
  return cudaGetLastError();
}

template <typename T_in, typename T_out>
cudaError_t batched_remap_kernel_ex_offset_roi(
    const CudaSurface<T_in>& src,
    const CudaSurface<T_out>& dest,
    const unsigned short* d_mapX,
    const unsigned short* d_mapY,
    T_in deflt,
    int batchSize,
    int remapW,
    int remapH,
    int offsetX,
    int offsetY,
    int roiX,
    int roiY,
    int roiW,
    int roiH,
    bool no_unmapped_write,
    cudaStream_t stream) {
  if (roiW <= 0 || roiH <= 0)
    return cudaSuccess;
  if (roiX < 0 || roiY < 0 || roiW < 0 || roiH < 0)
    return cudaErrorInvalidValue;
  if (roiX + roiW > remapW || roiY + roiH > remapH)
    return cudaErrorInvalidValue;

  dim3 blockDim(32, 8, 1);
  dim3 gridDim((roiW + blockDim.x - 1) / blockDim.x, (roiH + blockDim.y - 1) / blockDim.y, batchSize);
  BatchedRemapKernelExOffsetROI<T_in, T_out><<<gridDim, blockDim, 0, stream>>>(
      src,
      dest,
      d_mapX,
      d_mapY,
      deflt,
      batchSize,
      remapW,
      remapH,
      offsetX,
      offsetY,
      roiX,
      roiY,
      roiW,
      roiH,
      no_unmapped_write);
  return cudaGetLastError();
}

//------------------------------------------------------------------------------
// NEW: Host Function: Batched Remap EX with Offset (Single-channel)
//------------------------------------------------------------------------------
template <typename T_in, typename T_out>
cudaError_t batched_remap_kernel_ex_offset_with_dest_map(
    const CudaSurface<T_in>& src,
    const CudaSurface<T_out>& dest,
    const unsigned short* d_mapX,
    const unsigned short* d_mapY,
    T_in deflt,
    int this_image_index,
    const unsigned char* dest_image_map,
    int batchSize,
    int remapW,
    int remapH,
    int offsetX,
    int offsetY,
    cudaStream_t stream) {
  dim3 blockDim(32, 8, 1);
  dim3 gridDim((remapW + blockDim.x - 1) / blockDim.x, (remapH + blockDim.y - 1) / blockDim.y, batchSize);
  BatchedRemapKernelExOffsetWithDestMap<T_in, T_out><<<gridDim, blockDim, 0, stream>>>(
      src, dest, d_mapX, d_mapY, deflt, this_image_index, dest_image_map, batchSize, remapW, remapH, offsetX, offsetY);
  return cudaGetLastError();
}

template <typename T, typename T_out>
cudaError_t batched_remap_hard_seam_kernel_2(
    const HardSeamSource<T>& image0,
    const HardSeamSource<T>& image1,
    T deflt,
    const unsigned char* dest_image_map,
    CudaSurface<T_out> dest,
    int batchSize,
    cudaStream_t stream) {
  dim3 blockDim(32, 8, 1);
  dim3 gridDim(
      (static_cast<int>(dest.width) + blockDim.x - 1) / blockDim.x,
      (static_cast<int>(dest.height) + blockDim.y - 1) / blockDim.y,
      batchSize);
  BatchedRemapHardSeamKernel2<T, T_out>
      <<<gridDim, blockDim, 0, stream>>>(image0, image1, deflt, dest_image_map, dest, batchSize);
  return cudaGetLastError();
}

template <typename T, typename T_out>
cudaError_t batched_remap_hard_seam_kernel_n(
    const CudaSurface<T>* d_inputs,
    const unsigned short* const* d_mapX_ptrs,
    const unsigned short* const* d_mapY_ptrs,
    const int2* d_offsets,
    const int2* d_sizes,
    int n_images,
    const unsigned char* dest_image_map,
    CudaSurface<T_out> dest,
    int batchSize,
    cudaStream_t stream) {
  dim3 blockDim(32, 8, 1);
  dim3 gridDim(
      (static_cast<int>(dest.width) + blockDim.x - 1) / blockDim.x,
      (static_cast<int>(dest.height) + blockDim.y - 1) / blockDim.y,
      batchSize);
  BatchedRemapHardSeamKernelN<T, T_out><<<gridDim, blockDim, 0, stream>>>(
      d_inputs, d_mapX_ptrs, d_mapY_ptrs, d_offsets, d_sizes, n_images, dest_image_map, dest, batchSize);
  return cudaGetLastError();
}

template <typename T, typename T_out>
cudaError_t batched_remap_hard_seam_taps(
    const CudaSurface<T>* frames,
    int n_images,
    T deflt,
    const int* d_taps,
    CudaSurface<T_out> dest,
    int batchSize,
    cudaStream_t stream) {
  if (!frames || !d_taps || !hard_seam_taps_cover(frames, n_images))
    return cudaErrorInvalidValue;
  switch (n_images) {
    case 2:
      return launch_hard_seam_taps<T, T_out, 2>(frames, deflt, d_taps, dest, batchSize, stream);
    case 3:
      return launch_hard_seam_taps<T, T_out, 3>(frames, deflt, d_taps, dest, batchSize, stream);
    case 4:
      return launch_hard_seam_taps<T, T_out, 4>(frames, deflt, d_taps, dest, batchSize, stream);
    case 5:
      return launch_hard_seam_taps<T, T_out, 5>(frames, deflt, d_taps, dest, batchSize, stream);
    case 6:
      return launch_hard_seam_taps<T, T_out, 6>(frames, deflt, d_taps, dest, batchSize, stream);
    case 7:
      return launch_hard_seam_taps<T, T_out, 7>(frames, deflt, d_taps, dest, batchSize, stream);
    case 8:
      return launch_hard_seam_taps<T, T_out, 8>(frames, deflt, d_taps, dest, batchSize, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

// Macro for instantiating batched_remap_kernel_ex_offset<T_in, T_out>
#define INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(T_in, T_out)     \
  template cudaError_t batched_remap_kernel_ex_offset<T_in, T_out>( \
      const CudaSurface<T_in>& src,                                 \
      const CudaSurface<T_out>& dest,                               \
      const unsigned short* d_mapX,                                 \
      const unsigned short* d_mapY,                                 \
      T_in deflt,                                                   \
      int batchSize,                                                \
      int remapW,                                                   \
      int remapH,                                                   \
      int offsetX,                                                  \
      int offsetY,                                                  \
      bool no_unmapped_write,                                       \
      cudaStream_t stream);

#define INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(T_in, T_out)     \
  template cudaError_t batched_remap_kernel_ex_offset_roi<T_in, T_out>( \
      const CudaSurface<T_in>& src,                                     \
      const CudaSurface<T_out>& dest,                                   \
      const unsigned short* d_mapX,                                     \
      const unsigned short* d_mapY,                                     \
      T_in deflt,                                                       \
      int batchSize,                                                    \
      int remapW,                                                       \
      int remapH,                                                       \
      int offsetX,                                                      \
      int offsetY,                                                      \
      int roiX,                                                         \
      int roiY,                                                         \
      int roiW,                                                         \
      int roiH,                                                         \
      bool no_unmapped_write,                                           \
      cudaStream_t stream);

// Macro for instantiating batched_remap_kernel_ex<T_in, T_out>
#define INSTANTIATE_BATCHED_REMAP_KERNEL_EX(T_in, T_out)     \
  template cudaError_t batched_remap_kernel_ex<T_in, T_out>( \
      const T_in* d_src,                                     \
      int srcW,                                              \
      int srcH,                                              \
      T_out* d_dest,                                         \
      int destW,                                             \
      int destH,                                             \
      const unsigned short* d_mapX,                          \
      const unsigned short* d_mapY,                          \
      T_in deflt,                                            \
      int batchSize,                                         \
      cudaStream_t stream);

// Macro for instantiating batched_remap_kernel_ex_offset_with_dest_map<T_in, T_out>
#define INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(T_in, T_out)     \
  template cudaError_t batched_remap_kernel_ex_offset_with_dest_map<T_in, T_out>( \
      const CudaSurface<T_in>& src,                                               \
      const CudaSurface<T_out>& dest,                                             \
      const unsigned short* d_mapX,                                               \
      const unsigned short* d_mapY,                                               \
      T_in deflt,                                                                 \
      int this_image_index,                                                       \
      const unsigned char* dest_image_map,                                        \
      int batchSize,                                                              \
      int remapW,                                                                 \
      int remapH,                                                                 \
      int offsetX,                                                                \
      int offsetY,                                                                \
      cudaStream_t stream);

// For batched_remap_kernel_ex_offset
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(float3, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar3, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar3, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar3, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar3, uchar3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(float1, float1)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(float3, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(float3, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(float4, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(float4, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar4, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar4, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar4, half3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(half4, half3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(half4, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(uchar4, uchar4)
// INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(__half, __half)

INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(float3, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar3, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar3, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar3, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar3, uchar3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(float1, float1)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(float3, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(float3, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(float4, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(float4, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar4, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar4, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar4, half3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(half4, half3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(half4, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(uchar4, uchar4)

// For batched_remap_kernel_ex
INSTANTIATE_BATCHED_REMAP_KERNEL_EX(float3, float3)

// Instantiate for float input and float output:
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(float1, float1)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(float3, float3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(uchar1, uchar1)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(uchar3, uchar3)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(float4, float4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(uchar4, uchar4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(half4, half4)

// Instantiate for __half input and __half output:
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(__half, __half)

#define INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(T)         \
  template cudaError_t batched_remap_hard_seam_kernel_2( \
      const HardSeamSource<T>&, const HardSeamSource<T>&, T, const unsigned char*, CudaSurface<T>, int, cudaStream_t);

INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(uchar3)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(uchar4)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(float3)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(float4)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(half4)
// The two-camera hard seam used to run one batched_remap_kernel_ex_offset_with_dest_map per
// camera, so every type that has an instantiation there needs one here too.
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(float1)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(uchar1)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_2(__half)

#define INSTANTIATE_BATCHED_REMAP_HARD_SEAM_N(T)         \
  template cudaError_t batched_remap_hard_seam_kernel_n( \
      const CudaSurface<T>*,                             \
      const unsigned short* const*,                      \
      const unsigned short* const*,                      \
      const int2*,                                       \
      const int2*,                                       \
      int,                                               \
      const unsigned char*,                              \
      CudaSurface<T>,                                    \
      int,                                               \
      cudaStream_t);

INSTANTIATE_BATCHED_REMAP_HARD_SEAM_N(uchar3)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_N(uchar4)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_N(float3)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_N(float4)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_N(half4)

// Every type either hard-seam kernel above is compiled for; see kHardSeamTaps (cudaMat.h).
#define INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(T, T_out)     \
  template cudaError_t batched_remap_hard_seam_taps<T, T_out>( \
      const CudaSurface<T>*, int, T, const int*, CudaSurface<T_out>, int, cudaStream_t);

INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(uchar3, uchar3)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(uchar4, uchar4)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(float3, float3)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(float4, float4)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(half4, half4)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(float1, float1)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(uchar1, uchar1)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(__half, __half)
INSTANTIATE_BATCHED_REMAP_HARD_SEAM_TAPS(Rgb10A2, half4)

INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET(Rgb10A2, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_ROI(Rgb10A2, half4)
INSTANTIATE_BATCHED_REMAP_KERNEL_EX_OFFSET_WITH_DEST_MAP(Rgb10A2, half4)
template cudaError_t batched_remap_hard_seam_kernel_2<Rgb10A2, half4>(
    const HardSeamSource<Rgb10A2>&,
    const HardSeamSource<Rgb10A2>&,
    Rgb10A2,
    const unsigned char*,
    CudaSurface<half4>,
    int,
    cudaStream_t);
template cudaError_t batched_remap_hard_seam_kernel_n<Rgb10A2, half4>(
    const CudaSurface<Rgb10A2>*,
    const unsigned short* const*,
    const unsigned short* const*,
    const int2*,
    const int2*,
    int,
    const unsigned char*,
    CudaSurface<half4>,
    int,
    cudaStream_t);
