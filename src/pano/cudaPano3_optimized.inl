#pragma once
#include <csignal>
#include "cupano/cuda/cudaFusedKernels3.h"
#include "cupano/cuda/cudaMakeFull.h"
#include "cupano/cuda/cudaRemap.h"
#include "cupano/cuda/cudaTypes.h"
#include "cupano/pano/cudaPano3.h"
#include "cupano/utils/cudaBlendShow.h"
#include "cupano/utils/showImage.h"

namespace hm {
namespace pano {
namespace cuda {

/**
 * Optimized process_impl using fused kernels for THREE images
 * This implementation significantly reduces kernel launches and memory bandwidth
 */
template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano3<T_pipeline, T_compute>::process_impl_optimized(
    const CudaMat<T_input>& inputImage0,
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    StitchingContext3<T_pipeline, T_compute>& stitch_context,
    const CanvasManager& canvas_manager,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas) {
  assert(canvas);
  assert(inputImage0.batch_size() == stitch_context.batch_size());
  assert(inputImage1.batch_size() == stitch_context.batch_size());
  assert(inputImage2.batch_size() == stitch_context.batch_size());
  assert(canvas->batch_size() == stitch_context.batch_size());

  const std::array<const CudaMat<T_input>*, 3> inputs = {&inputImage0, &inputImage1, &inputImage2};
  const auto render_hard_seam = [&]() -> CudaStatus {
    if (detail3::hard_seam_reads_taps<T_pipeline, T_compute, T_input>(stitch_context, inputs, *canvas))
      return detail3::render_hard_seam_from_taps(stitch_context, inputs, *canvas, stream);
    return launchFusedRemapHardSeam3(
        inputImage0,
        inputImage1,
        inputImage2,
        *stitch_context.remap_0_x,
        *stitch_context.remap_0_y,
        *stitch_context.remap_1_x,
        *stitch_context.remap_1_y,
        *stitch_context.remap_2_x,
        *stitch_context.remap_2_y,
        *stitch_context.cudaBlendHardSeam,
        *canvas,
        canvas_manager,
        stream);
  };

  if (stitch_context.is_hard_seam()) {
    CUDA_RETURN_IF_ERROR(render_hard_seam());
    return std::move(canvas);
  }

  // The fused remap leaves a pixel that maps outside its frame transparent, which is the one
  // thing it does differently from the reference remap; see RemapSource.
  if (detail3::alpha_blend_remaps<T_pipeline, T_compute, T_input>(stitch_context)) {
    CUDA_RETURN_IF_ERROR(
        detail3::blend_alpha_remapped(stitch_context, canvas_manager, inputs, /*outside_alpha=*/0, *canvas, stream));
    return std::move(canvas);
  }

  // The fused remap below stores to every pixel of each camera's remap grid, so a buffer only has
  // to be cleared outside it. cudaFull0 doubles as the blend destination: a frame that blended
  // into it rewrote it end to end, and the next one has to clear it. The other two are only ever
  // written by their own remap, in a compact workspace too; see scratch_needs_clear.
  CUDA_RETURN_IF_ERROR(
      ensure_remap_scratch(stitch_context.cudaFull1, *stitch_context.cudaFull0, stitch_context.scratch_needs_clear));
  CUDA_RETURN_IF_ERROR(
      ensure_remap_scratch(stitch_context.cudaFull2, *stitch_context.cudaFull0, stitch_context.scratch_needs_clear));
  const std::array<CudaMat<T_compute>*, 3> full = {
      stitch_context.cudaFull0.get(), stitch_context.cudaFull1.get(), stitch_context.cudaFull2.get()};
  const std::array<const CudaMat<uint16_t>*, 3> remap_x = {
      stitch_context.remap_0_x.get(), stitch_context.remap_1_x.get(), stitch_context.remap_2_x.get()};
  for (size_t i = 0; i < full.size(); ++i) {
    if (stitch_context.scratch_needs_clear || (i == 0 && stitch_context.blend_wrote_scratch)) {
      const cv::Rect footprint(
          canvas_manager.canvas_positions()[i], cv::Size(remap_x[i]->width(), remap_x[i]->height()));
      CUDA_RETURN_IF_ERROR(full[i]->clear_outside(footprint, stream));
    }
  }
  stitch_context.scratch_needs_clear = false;
  CUDA_RETURN_IF_ERROR(launchFusedRemapToFullKernel3(
      inputImage0,
      inputImage1,
      inputImage2,
      *stitch_context.remap_0_x,
      *stitch_context.remap_0_y,
      *stitch_context.remap_1_x,
      *stitch_context.remap_1_y,
      *stitch_context.remap_2_x,
      *stitch_context.remap_2_y,
      *stitch_context.cudaFull0,
      *stitch_context.cudaFull1,
      *stitch_context.cudaFull2,
      0,
      0,
      canvas_manager,
      stream));

  CudaMat<T_compute>& blended = *stitch_context.cudaFull0;
  const CudaStatusOr<bool> blended_to_canvas = detail3::blend_soft(stitch_context, canvas_manager, *canvas, stream);
  CUDA_RETURN_IF_ERROR(blended_to_canvas.status());
  if (blended_to_canvas.ValueOrDie())
    return std::move(canvas);
  const CudaStatus copy_status = copy_roi_batched<T_compute, T_pipeline>(
      blended.surface(),
      blended.width(),
      blended.height(),
      0,
      0,
      canvas->surface(),
      0,
      0,
      stitch_context.batch_size(),
      stream);
  CUDA_RETURN_IF_ERROR(copy_status);
  return std::move(canvas);
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano3<T_pipeline, T_compute>::
    process_impl_optimized_current(
        const CudaMat<T_input>& inputImage0,
        const CudaMat<T_input>& inputImage1,
        const CudaMat<T_input>& inputImage2,
        cudaStream_t stream,
        std::unique_ptr<CudaMat<T_pipeline>>&& canvas) {
  return process_impl_optimized(
      inputImage0, inputImage1, inputImage2, *stitch_context_, *canvas_manager_, stream, std::move(canvas));
}

/**
 * Updated process method to use optimized implementation
 */
template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano3<T_pipeline, T_compute>::process_optimized(
    const CudaMat<T_input>& inputImage0,
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas) {
  CUDA_RETURN_IF_ERROR(status_);

  // Use optimized implementation by default
  auto result = process_impl_optimized_current(inputImage0, inputImage1, inputImage2, stream, std::move(canvas));

  if (!result.ok()) {
    status_.Update(result.status());
  }

  return result;
}

} // namespace cuda
} // namespace pano
} // namespace hm
