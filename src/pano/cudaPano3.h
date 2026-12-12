#pragma once
#include <array>
#include <memory>
#include "cupano/cuda/cudaBlend3.h"
#include "cupano/cuda/cudaStatus.h"
#include "cupano/pano/blendMode.h"
#include "cupano/pano/blendRoi.h"
#include "cupano/pano/canvasManager3.h"
#include "cupano/pano/controlMasks3.h"
#include "cupano/pano/cudaMat.h"

namespace hm {
namespace pano {
namespace cuda {

/* clang-format off */
/**
 *   _____ *   *  *        *     *              *____             * 
 * |  ___| | (_)| |      | |   (_)            / ____|           | |
 * | |__ _   _ ___| |_ ___| |__  _ _ __   __ _| |     ___  _ __ | |_ _____  _| |_
 * |  __| | | / __| __/ __| '_ \| | '_ \ / _` | |    / _ \| '_ \| __/ _ \ \/ / __|
 * | |  | |_| \__ \ || (__| | | | | | | | (_| | |___| (_) | | | | ||  __/>  <| |_
 * |_|   \__,_|___/\__\___|_| |_|_|_| |_|\__, |\_____\___/|_| |_|\__\___/_/\_\\__|
 *                                        __/ |
 *                                       |___/
 *
 * OPTIMIZED VERSION with fused kernels for THREE-IMAGE blending
 */
/* clang-format on */

template <typename T_pipeline, typename T_compute>
struct StitchingContext3 {
  StitchingContext3(int batch_size, BlendSettings blend, bool compact_workspace)
      : compact_workspace(compact_workspace), blend_(blend), batch_size_(batch_size) {}

  // Read here rather than from laplacian_blend_context->reuseInputs so the managed output path
  // stays valid in alpha mode, which builds no Laplacian context at all. On the context rather
  // than the stitcher only for symmetry with the other blend state; CudaStitchPanoN keeps the
  // same flag as a plain member.
  bool compact_workspace{false};

  // Static remap buffers for the three inputs:
  std::unique_ptr<CudaMat<uint16_t>> remap_0_x;
  std::unique_ptr<CudaMat<uint16_t>> remap_0_y;
  std::unique_ptr<CudaMat<uint16_t>> remap_1_x;
  std::unique_ptr<CudaMat<uint16_t>> remap_1_y;
  std::unique_ptr<CudaMat<uint16_t>> remap_2_x;
  std::unique_ptr<CudaMat<uint16_t>> remap_2_y;

  // Three "full"-images for blending (scratch space):
  std::unique_ptr<CudaMat<T_compute>> cudaFull0;
  std::unique_ptr<CudaMat<T_compute>> cudaFull1;
  std::unique_ptr<CudaMat<T_compute>> cudaFull2;

  // Per-frame clearing of the remap scratch is only needed for buffers something else writes.
  // The remap covers each camera's projected footprint, which the control maps fix for the life
  // of the stitcher, so pixels outside it keep whatever the first clear left there. The blend
  // destination is the exception - it is overwritten end to end every frame - and a compact
  // workspace aliases the pyramid scratch onto all of them, so there nothing can be hoisted.
  bool scratch_needs_clear{true};

  // `fused` is a per-call argument, and the two soft-seam remap routes do not write the same
  // pixels: FusedRemapToFullKernel3 leaves the ones with no valid source alone where the
  // reference route fills them with a default. (The hard-seam kernel on either route does write
  // every canvas pixel; this is only about the scratch the soft seam remaps into.) Hoisting the
  // clear is only sound while the written footprint stays the same, so switching routes has to
  // clear once more. -1 until the first frame picks a route.
  //
  // That is the CUDA kernel. The CPU/Vulkan mirror of the fused route writes a default for an
  // unsourceable pixel the way the reference route does, so there the two footprints already
  // agree and the extra clear is redundant rather than needed. Re-arming on both backends keeps
  // one rule.
  int last_remap_route{-1};

  // Soft-seam: 3-channel mask; or if hard seam, single-channel:
  std::unique_ptr<CudaMat<T_compute>> cudaBlendSoftSeam;
  std::unique_ptr<CudaMat<unsigned char>> cudaBlendHardSeam;

  // 3-image Laplacian-blend context (for soft-seam case):
  std::unique_ptr<CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>> laplacian_blend_context;

  // Effective ROI metadata is kept with the scratch buffers so protected compatibility helpers
  // preserve the same minimized semantics as the public process path.
  bool minimizes_blend{false};
  cv::Rect blend_roi_canvas{};
  cv::Rect write_roi_canvas{};
  std::array<blend_roi::RemapRoi, 3> remap_rois{};

  constexpr int batch_size() const {
    return batch_size_;
  }
  constexpr bool is_hard_seam() const {
    return blend_.is_hard_seam();
  }
  constexpr const BlendSettings& blend() const {
    return blend_;
  }

 private:
  BlendSettings blend_;
  int batch_size_;
};

template <typename T_pipeline, typename T_compute>
class CudaStitchPano3 {
 public:
  using pipeline_type = T_pipeline;
  using compute_type = T_compute;

  // `blend` accepts a bare pyramid level count, preserving the historical convention in which 0
  // means a hard seam. Use BlendSettings::Alpha(fraction) to select the feathered crossfade.
  CudaStitchPano3(
      int batch_size,
      BlendSettings blend,
      const ControlMasks3& control_masks,
      bool quiet = false,
      int max_output_width = 0,
      bool minimize_blend = true,
      bool compact_workspace = false);

  int canvas_width() const {
    return canvas_manager_->canvas_width();
  }
  int canvas_height() const {
    return canvas_manager_->canvas_height();
  }
  int batch_size() const {
    return stitch_context_->batch_size();
  }
  const CudaStatus status() const {
    return status_;
  }
  bool minimizes_blend() const {
    return minimize_blend_ && blend_roi_canvas_.area() > 0 && write_roi_canvas_.area() > 0;
  }
  const cv::Rect& blend_roi_canvas() const {
    return blend_roi_canvas_;
  }
  const cv::Rect& write_roi_canvas() const {
    return write_roi_canvas_;
  }
  BlendMode blend_mode() const {
    return blend_.mode;
  }
  // Widest crossfade any seam pixel got, in canvas pixels. Not the width used everywhere and
  // not an upper bound on the field: away from a pinched seam the local radius can exceed it,
  // which is why the blend ROI pads from the requested width instead. Zero unless alpha mode.
  float feather_radius_px() const {
    return feather_radius_px_;
  }

  /**
   * @brief Process/​stitch three images into the provided canvas.
   *        inputImage0, inputImage1, inputImage2 must each have
   *        the same batch size.
   * @param inputImage0   “CudaMat” for image #0
   * @param inputImage1   “CudaMat” for image #1
   * @param inputImage2   “CudaMat” for image #2
   * @param stream        CUDA stream (0 = default)
   * @param canvas        preallocated “CudaMat” for the full panorama canvas
   *
   * First remaps each input into the canvas via their remappers, then copies
   * any “overlapping” region(s) into cudaFull0, cudaFull1, cudaFull2.  If
   * soft‐seam, calls `cudaBatchedLaplacianBlendWithContext3(...)` on those
   * three “full” images + 3‐channel mask.  If hard‐seam, it instead calls
   * a conditional “dest_map” remap.  Finally returns the updated canvas.
   */
  // A null canvas requests managed output. With compact_workspace or borrow_workspace_output, equal pixel types,
  // and full-canvas soft blending, this is a non-owning view of internal scratch. It remains valid only
  // until the next process call or stitcher destruction. Consume it on the same stream before reuse.
  // Supplied canvases take precedence; other managed-output cases return owned storage.
  // Rgb10A2 inputs fuse unpacking into remapping and require half4 pipeline/compute types.
  // All inputs must remain alive until work on stream completes; calls sharing a stitcher are serialized.
  template <typename T_input = T_pipeline>
  CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process(
      const CudaMat<T_input>& inputImage0,
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas,
      bool fused = true,
      bool borrow_workspace_output = false);

  /**
   * @brief Process/​stitch three images into the provided canvas.
   *        inputImage0, inputImage1, inputImage2 must each have
   *        the same batch size.
   * @param inputImage0   “CudaMat” for image #0
   * @param inputImage1   “CudaMat” for image #1
   * @param inputImage2   “CudaMat” for image #2
   * @param stream        CUDA stream (0 = default)
   * @param canvas        preallocated “CudaMat” for the full panorama canvas
   *
   * First remaps each input into the canvas via their remappers, then copies
   * any “overlapping” region(s) into cudaFull0, cudaFull1, cudaFull2.  If
   * soft‐seam, calls `cudaBatchedLaplacianBlendWithContext3(...)` on those
   * three “full” images + 3‐channel mask.  If hard‐seam, it instead calls
   * a conditional “dest_map” remap.  Finally returns the updated canvas.
   */
  template <typename T_input>
  CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process_optimized(
      const CudaMat<T_input>& inputImage0,
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas);

 protected:
  // Original process_impl for compatibility
  template <typename T_input>
  static CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process_impl(
      const CudaMat<T_input>& inputImage0,
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      StitchingContext3<T_pipeline, T_compute>& stitch_context,
      const CanvasManager3& canvas_manager,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas);

  template <typename T_input>
  CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process_impl_current(
      const CudaMat<T_input>& inputImage0,
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas);

  // Optimized process_impl with fused kernels
  template <typename T_input>
  static CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process_impl_optimized(
      const CudaMat<T_input>& inputImage0,
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      StitchingContext3<T_pipeline, T_compute>& stitch_context,
      const CanvasManager3& canvas_manager,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas);

  template <typename T_input>
  CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process_impl_optimized_current(
      const CudaMat<T_input>& inputImage0,
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas);

  // Re-arms the hoisted remap-scratch clear when the route changes; see
  // StitchingContext3::last_remap_route. Called from the two per-route funnels rather than from
  // process(), because process_optimized() is public and reaches the fused route without it.
  void latch_remap_route(bool fused) {
    const int route = fused ? 1 : 0;
    if (stitch_context_->last_remap_route != route) {
      stitch_context_->last_remap_route = route;
      stitch_context_->scratch_needs_clear = true;
    }
  }

 private:
  // Legacy remap functions (kept for compatibility)
  template <typename T_input>
  static CudaStatus remap_to_surface_for_blending(
      const CudaMat<T_input>& inputImage,
      const CudaMat<uint16_t>& map_x,
      const CudaMat<uint16_t>& map_y,
      CudaMat<T_compute>& dest_canvas,
      int dest_canvas_x,
      int dest_canvas_y,
      int batch_size,
      cudaStream_t stream);

  template <typename T_input>
  static CudaStatus remap_to_surface_for_hard_seam(
      const CudaMat<T_input>& inputImage,
      const CudaMat<uint16_t>& map_x,
      const CudaMat<uint16_t>& map_y,
      uint8_t canvas_position_image_index,
      const CudaMat<unsigned char>& canvas_position_image_index_map,
      CudaMat<T_pipeline>& dest_canvas,
      int dest_canvas_x,
      int dest_canvas_y,
      int batch_size,
      cudaStream_t stream);

  cv::Mat make_n_channel_seam_image(const cv::Mat& seam_image, int n_channels);

  std::unique_ptr<StitchingContext3<T_pipeline, T_compute>> stitch_context_;
  std::unique_ptr<CanvasManager3> canvas_manager_;
  BlendSettings blend_{0};
  float feather_radius_px_{0.0f};
  bool minimize_blend_{false};
  cv::Rect blend_roi_canvas_{};
  cv::Rect write_roi_canvas_{};
  std::array<blend_roi::RemapRoi, 3> remap_rois_{};
  CudaStatus status_;
};

} // namespace cuda

} // namespace pano
} // namespace hm

#include "cudaPano3.inl"
#include "cudaPano3_optimized.inl"
