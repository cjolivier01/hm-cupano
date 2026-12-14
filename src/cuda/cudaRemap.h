#pragma once

#include "src/cuda/cudaTypes.h"

#include <cupano/gpu/gpu_runtime.h>

/**
 * @brief Batched remap host function.
 *
 * Launches the BatchedRemapKernel to process a batch of images using mapping arrays.
 *
 * @param d_src Device pointer to the batch of source images.
 * @param srcW Width of each source image.
 * @param srcH Height of each source image.
 * @param d_dest Device pointer to the batch of destination images.
 * @param destW Width of each destination image.
 * @param destH Height of each destination image.
 * @param d_mapX Device pointer to the batch of mapping arrays for X coordinates.
 * @param d_mapY Device pointer to the batch of mapping arrays for Y coordinates.
 * @param defR Default red component.
 * @param defG Default green component.
 * @param defB Default blue component.
 * @param batchSize Number of images in the batch.
 * @param stream CUDA stream to use for the kernel launch (default is 0).
 * @return cudaError_t The status returned by cudaGetLastError.
 */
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
    T_in dflt,
    int batchSize,
    cudaStream_t stream);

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
    cudaStream_t stream);

/**
 * @brief Batched remap for a rectangular ROI inside the remap map.
 *
 * This is equivalent to `batched_remap_kernel_ex_offset()`, but only processes a
 * sub-rectangle `[roiX, roiY, roiW, roiH]` in the remap map (and thus only writes
 * the corresponding region in `dest`).
 *
 * ROI coordinates are expressed in the remap-map coordinate system (i.e. local
 * to the remapped image). The `offsetX/offsetY` apply to the full remap map, and
 * destination coordinates are computed as:
 *   `destX = offsetX + (roiX + x)`
 *   `destY = offsetY + (roiY + y)`
 *
 * @tparam T_in  Input pixel type (source surface).
 * @tparam T_out Output pixel type (destination surface).
 */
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
    cudaStream_t stream);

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
    cudaStream_t stream);

/**
 * @brief One camera's contribution to a fused hard-seam remap.
 *
 * `label` is the value this camera owns in the destination seam map; `offsetX`/`offsetY` place its
 * remap grid on the destination canvas, and `remapW`/`remapH` are that grid's dimensions.
 */
template <typename T>
struct HardSeamSource {
  CudaSurface<T> src;
  const unsigned short* mapX;
  const unsigned short* mapY;
  int offsetX;
  int offsetY;
  int remapW;
  int remapH;
  unsigned char label;
};

/**
 * @brief Fused hard-seam remap for two images.
 *
 * One launch over the whole destination instead of one per camera over that camera's remap grid,
 * which is both fewer destination pixels in total and a single pass. Every destination pixel is
 * written: `deflt` where the owning camera's sample is unmapped or out of range, and where no
 * camera owns the pixel at all. Callers must not pre-clear the destination and must not assume it
 * is preserved anywhere. The per-camera launches this replaces left unowned pixels to a separate
 * clear, so a caller that wants those black must pass a zero `deflt`.
 */
template <typename T, typename T_out = T>
cudaError_t batched_remap_hard_seam_kernel_2(
    const HardSeamSource<T>& image0,
    const HardSeamSource<T>& image1,
    T deflt,
    const unsigned char* dest_image_map,
    CudaSurface<T_out> dest,
    int batchSize,
    cudaStream_t stream);

/**
 * @brief Whether a lone-tap table can stand in for the seam map and the remap maps of a hard seam
 *        over these frames: there are 2 to kLoneTapCameraLimit of them, none wider or higher
 *        than kLoneTapCoordLimit.
 *
 * A map entry the table has no bits for is then outside every frame, which is what the table
 * takes it to be.
 */
template <typename T>
inline bool hard_seam_taps_cover(const CudaSurface<T>* frames, int n_images) {
  if (n_images < 2 || n_images > kLoneTapCameraLimit)
    return false;
  for (int i = 0; i < n_images; ++i) {
    if (frames[i].width > static_cast<unsigned>(kLoneTapCoordLimit) ||
        frames[i].height > static_cast<unsigned>(kLoneTapCoordLimit))
      return false;
  }
  return true;
}

/**
 * @brief The fused hard-seam remap with the seam map and the remap maps looked up beforehand.
 *
 * Which camera owns a canvas pixel, and which frame position that camera's maps give for it,
 * never change from frame to frame. `d_taps` is cudaLoneTaps() of the seam map, turned into a
 * lone-camera map, and the cameras' maps: one int per canvas pixel that names the camera and the
 * frame position, or kNoLoneTap. The kernel reads the tap and then the frame pixel, where
 * batched_remap_hard_seam_kernel_2(), ...n() and the three-camera fused hard seam read the seam
 * map, then two map entries, then the pixel, each load waiting on the one before.
 *
 * Every destination pixel is written, and with what those kernels write: the frame pixel where a
 * tap names one inside the frame it is handed, and remap_default<T_out>(@p deflt) everywhere
 * else, which is @p deflt itself where the frames are the canvas's type and transparent zero for
 * packed frames. A caller that wants the three- and N-camera kernels' black passes a zero
 * @p deflt.
 *
 * Compiled from the CUDA sources for the pixel types those kernels are.
 *
 * @param frames   The cameras' frames, in the order the tap table numbers the cameras. Host
 *                 memory; they go to the kernel by value.
 * @param n_images How many. The frames have to satisfy hard_seam_taps_cover(), or this returns
 *                 cudaErrorInvalidValue.
 * @param d_taps   [dest.height x dest.width], on the device. The kernel finds a pixel's tap at
 *                 `y * dest.width + x` and is not told the table's size: a caller whose table
 *                 was built for another canvas must not come here (hard_seam_taps_fit(),
 *                 cudaMat.h).
 */
template <typename T, typename T_out = T>
cudaError_t batched_remap_hard_seam_taps(
    const CudaSurface<T>* frames,
    int n_images,
    T deflt,
    const int* d_taps,
    CudaSurface<T_out> dest,
    int batchSize,
    cudaStream_t stream);

/**
 * @brief Fused hard-seam remap for N images.
 *
 * For each output pixel, selects the contributing image from `dest_image_map`, then applies that image's
 * remap to sample from the corresponding input surface. Every destination pixel is written, black
 * where the owning image has no valid source, so callers must not pre-clear the destination and
 * must not assume it is preserved anywhere.
 *
 * All pointer arrays (`d_inputs`, `d_mapX_ptrs`, `d_mapY_ptrs`, `d_offsets`, `d_sizes`) must live in
 * device memory and have length `n_images`.
 */
template <typename T, typename T_out = T>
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
    cudaStream_t stream);
