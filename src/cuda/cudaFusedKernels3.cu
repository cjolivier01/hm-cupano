#include "pthread_clock_compat.h"

#include <cupano/gpu/gpu_runtime.h>
#include <device_launch_parameters.h>
#include <cassert>
#include <limits>
#include "cudaFusedKernels3.h"
#include "cudaUtils.cuh"
#include "cupano/pano/canvasManager3.h"

namespace hm {
namespace pano {
namespace cuda {

using hm::cupano::cuda::perform_cast;

namespace {

constexpr unsigned short kUnmappedPositionValue = std::numeric_limits<unsigned short>::max();

/**
 * Fused kernel that remaps all three images directly to their full buffers
 * Eliminates intermediate canvas operations for soft seam mode
 *
 * Each buffer is written at every pixel of its camera's remap grid: the remapped source where
 * the map has one, zero where it does not. Those used to be left alone for a full-buffer clear to
 * have zeroed beforehand; storing the zero here lets the caller clear only what lies outside the
 * grid, which is all this kernel leaves untouched.
 */
template <typename T_pipeline, typename T_compute>
__global__ void FusedRemapToFullKernel3(
    // Input surfaces
    CudaSurface<T_pipeline> inputImage0,
    CudaSurface<T_pipeline> inputImage1,
    CudaSurface<T_pipeline> inputImage2,
    // Remap coordinates
    const uint16_t* remap_0_x,
    const uint16_t* remap_0_y,
    const uint16_t* remap_1_x,
    const uint16_t* remap_1_y,
    const uint16_t* remap_2_x,
    const uint16_t* remap_2_y,
    // Remap dimensions
    int remap0_w,
    int remap0_h,
    int remap1_w,
    int remap1_h,
    int remap2_w,
    int remap2_h,
    // Output full buffers
    CudaSurface<T_compute> cudaFull0,
    CudaSurface<T_compute> cudaFull1,
    CudaSurface<T_compute> cudaFull2,
    // Canvas positions
    int canvas0_x,
    int canvas0_y,
    int canvas1_x,
    int canvas1_y,
    int canvas2_x,
    int canvas2_y,
    int output_origin_x,
    int output_origin_y) {
  int b = blockIdx.z;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < 0 || y < 0 || x >= cudaFull0.width || y >= cudaFull0.height)
    return;

  const int global_x = x + output_origin_x;
  const int global_y = y + output_origin_y;

  // Process image 0
  if (global_x >= canvas0_x && global_x < canvas0_x + remap0_w && global_y >= canvas0_y &&
      global_y < canvas0_y + remap0_h) {
    int remap_x = global_x - canvas0_x;
    int remap_y = global_y - canvas0_y;

    if (remap_x >= 0 && remap_x < remap0_w && remap_y >= 0 && remap_y < remap0_h) {
      int mapIdx = remap_y * remap0_w + remap_x;
      int srcX = remap_0_x[mapIdx];
      int srcY = remap_0_y[mapIdx];

      if (srcX != kUnmappedPositionValue && srcX < inputImage0.width && srcY < inputImage0.height) {
        T_pipeline* src_ptr = surface_ptr(inputImage0, b, srcX, srcY);
        T_compute out_pixel = perform_cast<T_compute>(*src_ptr);

        *surface_ptr(cudaFull0, b, x, y) = out_pixel;
      } else {
        *surface_ptr(cudaFull0, b, x, y) = T_compute{};
      }
    }
  }

  // Process image 1
  if (global_x >= canvas1_x && global_x < canvas1_x + remap1_w && global_y >= canvas1_y &&
      global_y < canvas1_y + remap1_h) {
    int remap_x = global_x - canvas1_x;
    int remap_y = global_y - canvas1_y;

    if (remap_x >= 0 && remap_x < remap1_w && remap_y >= 0 && remap_y < remap1_h) {
      int mapIdx = remap_y * remap1_w + remap_x;
      int srcX = remap_1_x[mapIdx];
      int srcY = remap_1_y[mapIdx];

      if (srcX != kUnmappedPositionValue && srcX < inputImage1.width && srcY < inputImage1.height) {
        T_pipeline* src_ptr = surface_ptr(inputImage1, b, srcX, srcY);
        T_compute out_pixel = perform_cast<T_compute>(*src_ptr);

        *surface_ptr(cudaFull1, b, x, y) = out_pixel;
      } else {
        *surface_ptr(cudaFull1, b, x, y) = T_compute{};
      }
    }
  }

  // Process image 2
  if (global_x >= canvas2_x && global_x < canvas2_x + remap2_w && global_y >= canvas2_y &&
      global_y < canvas2_y + remap2_h) {
    int remap_x = global_x - canvas2_x;
    int remap_y = global_y - canvas2_y;

    if (remap_x >= 0 && remap_x < remap2_w && remap_y >= 0 && remap_y < remap2_h) { // NOT NEEDED?
      int mapIdx = remap_y * remap2_w + remap_x;
      int srcX = remap_2_x[mapIdx];
      int srcY = remap_2_y[mapIdx];

      if (srcX != kUnmappedPositionValue && srcX < inputImage2.width && srcY < inputImage2.height) {
        T_pipeline* src_ptr = surface_ptr(inputImage2, b, srcX, srcY);
        T_compute out_pixel = perform_cast<T_compute>(*src_ptr);

        *surface_ptr(cudaFull2, b, x, y) = out_pixel;
      } else {
        *surface_ptr(cudaFull2, b, x, y) = T_compute{};
      }
    }
  }
}

/**
 * Fused kernel for hard seam - processes all three images based on mask
 */
template <typename T_pipeline, typename T_output>
__global__ void FusedRemapHardSeam3(
    // Input surfaces
    CudaSurface<T_pipeline> inputImage0,
    CudaSurface<T_pipeline> inputImage1,
    CudaSurface<T_pipeline> inputImage2,
    // Remap coordinates
    const uint16_t* remap_0_x,
    const uint16_t* remap_0_y,
    const uint16_t* remap_1_x,
    const uint16_t* remap_1_y,
    const uint16_t* remap_2_x,
    const uint16_t* remap_2_y,
    // Remap dimensions
    int remap0_w,
    int remap0_h,
    int remap1_w,
    int remap1_h,
    int remap2_w,
    int remap2_h,
    // Hard seam mask
    const unsigned char* hardSeamMask,
    // Output canvas
    CudaSurface<T_output> canvas,
    // Canvas positions
    int canvas0_x,
    int canvas0_y,
    int canvas1_x,
    int canvas1_y,
    int canvas2_x,
    int canvas2_y) {
  int b = blockIdx.z;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= canvas.width || y >= canvas.height)
    return;

  // Check which image should contribute to this pixel
  int maskIdx = y * canvas.width + x;
  unsigned char imageIndex = hardSeamMask[maskIdx];

  T_pipeline pixel_value;
  bool pixel_set = false;

  // Process based on which image owns this pixel
  if (imageIndex == 0) {
    int remap_x = x - canvas0_x;
    int remap_y = y - canvas0_y;

    if (remap_x >= 0 && remap_x < remap0_w && remap_y >= 0 && remap_y < remap0_h) {
      int mapIdx = remap_y * remap0_w + remap_x;
      int srcX = remap_0_x[mapIdx];
      int srcY = remap_0_y[mapIdx];

      if (srcX != kUnmappedPositionValue && srcX < inputImage0.width && srcY < inputImage0.height) {
        pixel_value = *surface_ptr(inputImage0, b, srcX, srcY);
        pixel_set = true;
      }
    }
  } else if (imageIndex == 1) {
    int remap_x = x - canvas1_x;
    int remap_y = y - canvas1_y;

    if (remap_x >= 0 && remap_x < remap1_w && remap_y >= 0 && remap_y < remap1_h) {
      int mapIdx = remap_y * remap1_w + remap_x;
      int srcX = remap_1_x[mapIdx];
      int srcY = remap_1_y[mapIdx];

      if (srcX != kUnmappedPositionValue && srcX < inputImage1.width && srcY < inputImage1.height) {
        pixel_value = *surface_ptr(inputImage1, b, srcX, srcY);
        pixel_set = true;
      }
    }
  } else if (imageIndex == 2) {
    int remap_x = x - canvas2_x;
    int remap_y = y - canvas2_y;

    if (remap_x >= 0 && remap_x < remap2_w && remap_y >= 0 && remap_y < remap2_h) {
      int mapIdx = remap_y * remap2_w + remap_x;
      int srcX = remap_2_x[mapIdx];
      int srcY = remap_2_y[mapIdx];

      if (srcX != kUnmappedPositionValue && srcX < inputImage2.width && srcY < inputImage2.height) {
        pixel_value = *surface_ptr(inputImage2, b, srcX, srcY);
        pixel_set = true;
      }
    }
  }

  // Every canvas pixel is written, including the ones with no valid source. Those used to be
  // left alone for a separate full-canvas cudaMemsetAsync to have blacked out beforehand;
  // writing the black here costs nothing (the store happens either way) and removes a whole
  // canvas-sized write pass from every frame. Callers must not assume the canvas is preserved
  // where a pixel has no source.
  *surface_ptr(canvas, b, x, y) = pixel_set ? perform_cast<T_output>(pixel_value) : T_output{};
}

} // anonymous namespace

// Host function implementations

template <typename T_pipeline, typename T_compute>
CudaStatus launchFusedRemapToFullKernel3(
    const CudaMat<T_pipeline>& inputImage0,
    const CudaMat<T_pipeline>& inputImage1,
    const CudaMat<T_pipeline>& inputImage2,
    const CudaMat<uint16_t>& remap_0_x,
    const CudaMat<uint16_t>& remap_0_y,
    const CudaMat<uint16_t>& remap_1_x,
    const CudaMat<uint16_t>& remap_1_y,
    const CudaMat<uint16_t>& remap_2_x,
    const CudaMat<uint16_t>& remap_2_y,
    CudaMat<T_compute>& cudaFull0,
    CudaMat<T_compute>& cudaFull1,
    CudaMat<T_compute>& cudaFull2,
    int output_origin_x,
    int output_origin_y,
    const CanvasManager3& canvas_manager,
    cudaStream_t stream) {
  dim3 block(32, 8);
  dim3 grid(
      (cudaFull0.width() + block.x - 1) / block.x,
      (cudaFull0.height() + block.y - 1) / block.y,
      inputImage0.batch_size());

  const auto& canvas_positions = canvas_manager.canvas_positions();

  FusedRemapToFullKernel3<T_pipeline, T_compute><<<grid, block, 0, stream>>>(
      inputImage0.surface(),
      inputImage1.surface(),
      inputImage2.surface(),
      remap_0_x.data(),
      remap_0_y.data(),
      remap_1_x.data(),
      remap_1_y.data(),
      remap_2_x.data(),
      remap_2_y.data(),
      remap_0_x.width(),
      remap_0_x.height(),
      remap_1_x.width(),
      remap_1_x.height(),
      remap_2_x.width(),
      remap_2_x.height(),
      cudaFull0.surface(),
      cudaFull1.surface(),
      cudaFull2.surface(),
      canvas_positions[0].x,
      canvas_positions[0].y,
      canvas_positions[1].x,
      canvas_positions[1].y,
      canvas_positions[2].x,
      canvas_positions[2].y,
      output_origin_x,
      output_origin_y);

  return CudaStatus(cudaGetLastError());
}

template <typename T_pipeline, typename T_output>
CudaStatus launchFusedRemapHardSeam3(
    const CudaMat<T_pipeline>& inputImage0,
    const CudaMat<T_pipeline>& inputImage1,
    const CudaMat<T_pipeline>& inputImage2,
    const CudaMat<uint16_t>& remap_0_x,
    const CudaMat<uint16_t>& remap_0_y,
    const CudaMat<uint16_t>& remap_1_x,
    const CudaMat<uint16_t>& remap_1_y,
    const CudaMat<uint16_t>& remap_2_x,
    const CudaMat<uint16_t>& remap_2_y,
    const CudaMat<unsigned char>& hardSeamMask,
    CudaMat<T_output>& canvas,
    const CanvasManager3& canvas_manager,
    cudaStream_t stream) {
  dim3 block(32, 8);
  dim3 grid(
      (canvas.width() + block.x - 1) / block.x, (canvas.height() + block.y - 1) / block.y, inputImage0.batch_size());

  FusedRemapHardSeam3<T_pipeline, T_output><<<grid, block, 0, stream>>>(
      inputImage0.surface(),
      inputImage1.surface(),
      inputImage2.surface(),
      remap_0_x.data(),
      remap_0_y.data(),
      remap_1_x.data(),
      remap_1_y.data(),
      remap_2_x.data(),
      remap_2_y.data(),
      remap_0_x.width(),
      remap_0_x.height(),
      remap_1_x.width(),
      remap_1_x.height(),
      remap_2_x.width(),
      remap_2_x.height(),
      hardSeamMask.data(),
      canvas.surface(),
      canvas_manager.canvas_positions()[0].x,
      canvas_manager.canvas_positions()[0].y,
      canvas_manager.canvas_positions()[1].x,
      canvas_manager.canvas_positions()[1].y,
      canvas_manager.canvas_positions()[2].x,
      canvas_manager.canvas_positions()[2].y);

  return CudaStatus(cudaGetLastError());
}

// Explicit template instantiations
#define INSTANTIATE_FUSED_KERNELS(T_pipeline, T_compute)                    \
  template CudaStatus launchFusedRemapToFullKernel3<T_pipeline, T_compute>( \
      const CudaMat<T_pipeline>&,                                           \
      const CudaMat<T_pipeline>&,                                           \
      const CudaMat<T_pipeline>&,                                           \
      const CudaMat<uint16_t>&,                                             \
      const CudaMat<uint16_t>&,                                             \
      const CudaMat<uint16_t>&,                                             \
      const CudaMat<uint16_t>&,                                             \
      const CudaMat<uint16_t>&,                                             \
      const CudaMat<uint16_t>&,                                             \
      CudaMat<T_compute>&,                                                  \
      CudaMat<T_compute>&,                                                  \
      CudaMat<T_compute>&,                                                  \
      int,                                                                  \
      int,                                                                  \
      const CanvasManager3&,                                                \
      cudaStream_t);

#define INSTANTIATE_CANVAS_KERNELS(T_pipeline)               \
  template CudaStatus launchFusedRemapHardSeam3<T_pipeline>( \
      const CudaMat<T_pipeline>&,                            \
      const CudaMat<T_pipeline>&,                            \
      const CudaMat<T_pipeline>&,                            \
      const CudaMat<uint16_t>&,                              \
      const CudaMat<uint16_t>&,                              \
      const CudaMat<uint16_t>&,                              \
      const CudaMat<uint16_t>&,                              \
      const CudaMat<uint16_t>&,                              \
      const CudaMat<uint16_t>&,                              \
      const CudaMat<unsigned char>&,                         \
      CudaMat<T_pipeline>&,                                  \
      const CanvasManager3&,                                 \
      cudaStream_t);

// Common instantiations
INSTANTIATE_FUSED_KERNELS(uchar3, float3)
INSTANTIATE_FUSED_KERNELS(uchar3, float4)
INSTANTIATE_FUSED_KERNELS(uchar4, float4)
// The two-camera stitcher has carried <uchar4, half3> since the remap kernels were instantiated
// for it; the three-camera one never got the fused half of the pair, so naming that combination
// linked everywhere except here. Keep the three camera counts offering the same set.
INSTANTIATE_FUSED_KERNELS(uchar4, half3)
INSTANTIATE_FUSED_KERNELS(float3, float3)
INSTANTIATE_FUSED_KERNELS(float4, float4)
INSTANTIATE_FUSED_KERNELS(half4, half4)
INSTANTIATE_FUSED_KERNELS(Rgb10A2, half4)

INSTANTIATE_CANVAS_KERNELS(uchar3)
INSTANTIATE_CANVAS_KERNELS(uchar4)
INSTANTIATE_CANVAS_KERNELS(float3)
INSTANTIATE_CANVAS_KERNELS(float4)
INSTANTIATE_CANVAS_KERNELS(half4)
template CudaStatus launchFusedRemapHardSeam3<Rgb10A2, half4>(
    const CudaMat<Rgb10A2>&,
    const CudaMat<Rgb10A2>&,
    const CudaMat<Rgb10A2>&,
    const CudaMat<uint16_t>&,
    const CudaMat<uint16_t>&,
    const CudaMat<uint16_t>&,
    const CudaMat<uint16_t>&,
    const CudaMat<uint16_t>&,
    const CudaMat<uint16_t>&,
    const CudaMat<unsigned char>&,
    CudaMat<half4>&,
    const CanvasManager3&,
    cudaStream_t);

} // namespace cuda
} // namespace pano
} // namespace hm
