#pragma once

#include "cupano/cuda/cudaBlend.h"
#include "cupano/cuda/cudaStatus.h"
#include "cupano/pano/blendMode.h"
#include "cupano/pano/blendRoi.h"
#include "cupano/pano/canvasManager.h"
#include "cupano/pano/controlMasks.h"
#include "cupano/pano/cudaMat.h"

#include <array>
#include <memory>
#include <optional>
#include <string>

namespace hm {
namespace pano {
namespace cuda {

/**
 *   _____ _   _  _        _     _              _____             _               _
 *  / ____| | (_)| |      | |   (_)            / ____|           | |             | |
 * | (___ | |_ _ | |_  ___| |__  _ _ __   __ _| |      ___  _ __ | |_  ___ __  __| |_
 *  \___ \| __| || __|/ __| '_ \| | '_ \ / _` | |     / _ \| '_ \| __|/ _ \\ \/ /| __|
 *  ____) | |_| || |_| (__| | | | | | | | (_| | |____| (_) | | | | |_|  __/ >  < | |_
 * |_____/ \__|_| \__|\___|_| |_|_|_| |_|\__, |\_____|\___/|_| |_|\__|\___|/_/\_\ \__|
 *                                        __/ |
 *                                       |___/
 */
template <typename T_pipeline, typename T_compute>
struct StitchingContext {
  StitchingContext(int batch_size, BlendSettings blend, bool compact_workspace)
      : compact_workspace(compact_workspace), blend_(blend), batch_size_(batch_size) {}

  // Read here rather than from laplacian_blend_context->reuseInputs so the managed output path
  // stays valid in alpha mode, which builds no Laplacian context at all. On the context rather
  // than the stitcher only for symmetry with the other blend state; CudaStitchPanoN keeps the
  // same flag as a plain member.
  bool compact_workspace{false};
  // Static buffers
  std::unique_ptr<CudaMat<uint16_t>> remap_1_x;
  std::unique_ptr<CudaMat<uint16_t>> remap_1_y;
  std::unique_ptr<CudaMat<uint16_t>> remap_2_x;
  std::unique_ptr<CudaMat<uint16_t>> remap_2_y;

  std::unique_ptr<CudaMat<T_compute>> cudaBlendSoftSeam;
  std::unique_ptr<CudaMat<unsigned char>> cudaBlendHardSeam;
  // The hard-seam map's lone-tap table (kNoLoneTap, cudaTypes.h), built from the map, last in the
  // constructor: which camera owns each canvas pixel and where in its frame its remap maps put
  // the pixel. The hard seam reads it in place of the map and the remap maps. Null where there is
  // none to read (kHardSeamTapsInto, upload_hard_seam_taps(), hard_seam_taps_would_fit()): the
  // hard seam then goes by the map and the maps, as it does into a canvas that is not the table's
  // size (hard_seam_taps_fit()).
  std::unique_ptr<CudaMat<int>> cudaHardSeamTaps;
  // The soft-seam mask's lone-tap table (kNoLoneTap, cudaTypes.h). Built when the blend is a
  // single pass over the whole canvas, which is the blend that can read the cameras through
  // their remap maps, for the pixel types it can read them in (kStitcherAlphaBlendRemaps), and
  // null otherwise.
  std::unique_ptr<CudaMat<int>> cudaBlendLoneTaps;

  // Scratch buffers
  std::unique_ptr<CudaMat<T_compute>> cudaFull1;
  std::unique_ptr<CudaMat<T_compute>> cudaFull2;

  // Per-frame clearing of the remap scratch is only needed for buffers something else writes.
  // The remap covers each camera's projected footprint, which the control maps fix for the life
  // of the stitcher, so pixels outside it keep whatever the first clear left there.
  bool scratch_needs_clear{true};
  // cudaFull1 is the one buffer something else does write, end to end: the blend, when its
  // result goes there rather than straight to the canvas (see is_flat_like() and
  // blend_converts_to()), and a compact workspace's Laplacian blend of more than one level in
  // any case, which runs in place over image 1's pyramid. A frame that remaps assigns the flag,
  // and then the next frame that remaps has to clear the buffer. A frame that reads the cameras
  // through their maps remaps nothing and clears nothing: it sets the flag when it blends into
  // the buffer and otherwise leaves it as it found it, so the flag stays set until a frame
  // remaps. cudaFull2 is only read.
  bool blend_wrote_scratch{false};

  // Laplacian Blend Scratch context
  std::unique_ptr<CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>> laplacian_blend_context;
  // The dump that takes frames remaps them into cudaFull1 and cudaFull2 and blends them in a
  // context of its own, so afterwards level 0 of the pyramid is its frames and every other level,
  // which is in the context above, the last processed frame's. Set from then until a frame is
  // remapped again; the dump that takes no frames refuses in between.
  bool scratch_holds_dumped_frames{false};

  // Effective ROI metadata is kept with the scratch buffers so protected compatibility helpers
  // preserve the same minimized semantics as the public process path.
  bool minimizes_blend{false};
  cv::Rect blend_roi_canvas{};
  cv::Rect write_roi_canvas{};
  std::array<blend_roi::RemapRoi, 2> remap_rois{};

  int batch_size() const {
    return batch_size_;
  }
  bool is_hard_seam() const {
    return blend_.is_hard_seam();
  }
  const BlendSettings& blend() const {
    return blend_;
  }

 private:
  BlendSettings blend_;
  int batch_size_;
};

/**
 *   _____           _        _____ _   _  _        _     _____
 *  / ____|         | |      / ____| | (_)| |      | |   |  __ \
 * | |     _   _  __| | __ _| (___ | |_ _ | |_  ___| |__ | |__) |__ _ _ __   ___
 * | |    | | | |/ _` |/ _` |\___ \| __| || __|/ __| '_ \|  ___// _` | '_ \ / _ \
 * | |____| |_| | (_| | (_| |____) | |_| || |_| (__| | | | |   | (_| | | | | (_) |
 *  \_____|\__,_|\__,_|\__,_|_____/ \__|_| \__|\___|_| |_|_|    \__,_|_| |_|\___/
 *
 *
 */
template <typename T_pipeline, typename T_compute>
class CudaStitchPano {
 public:
  // `blend` accepts a bare pyramid level count, preserving the historical convention in which 0
  // means a hard seam. Use BlendSettings::Alpha(fraction) to select the feathered crossfade.
  CudaStitchPano(
      int batch_size,
      BlendSettings blend,
      const ControlMasks& control_masks,
      bool quiet = false,
      bool minimize_blend = true,
      [[maybe_unused]] int max_output_width = 0,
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

  // A null canvas requests managed output. With compact_workspace or borrow_workspace_output, equal pixel types,
  // and full-canvas soft blending, this is a non-owning view of internal scratch. It remains valid only
  // until the next process call or stitcher destruction. Consume it on the same stream before reuse.
  // The dump_soft_blend_pyramid() that takes frames counts as a process call: it remaps them into that scratch.
  // Supplied canvases take precedence; other managed-output cases return owned storage.
  // Rgb10A2 inputs fuse unpacking into remapping and require half4 pipeline/compute types.
  // All inputs must remain alive until work on stream completes; calls sharing a stitcher are serialized.
  template <typename T_input = T_pipeline>
  CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process(
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas,
      bool borrow_workspace_output = false);

  /// Writes every pyramid level of the soft blend to @p directory, from what the last frame left
  /// in the workspace.
  ///
  /// `const` in the sense that it does not change what the next frame produces, not in the sense
  /// that it leaves the workspace alone: the per-frame path never materializes the Laplacian
  /// pyramids, so this rebuilds them into the context's own buffers (allocating them on first
  /// use) before dumping. Serialize it against processing, like the rest of the debug hooks.
  ///
  /// A blend that reads the cameras through their remap maps leaves no remapped frames behind,
  /// so there is no full-resolution level to build the rest from, and this returns an error
  /// that says so. The overload that takes the frames works on either kind of stitcher. That
  /// overload leaves its own frames in the remap buffers, so this one also refuses after it,
  /// until another frame has been remapped.
  CudaStatus dump_soft_blend_pyramid(const std::string& directory, cudaStream_t stream) const;

  /// Writes every pyramid level of the soft blend of these frames to @p directory.
  ///
  /// Works on any Laplacian stitcher with a standard workspace. The frames are remapped into the
  /// scratch buffers and blended from there, as a stitcher without a lone-tap table blends every
  /// frame, in a blend context made for the dump and freed before this returns. The stitcher's
  /// own context is not touched: the dump leaves the workspace the size it was, and the next
  /// frame comes out as it would have.
  ///
  /// For what the scratch buffers hold, though, this is a process call. An output borrowed from
  /// the workspace is one of those buffers and holds the dump's first frame afterwards, not the
  /// panorama: consume it before dumping. And the dump that takes no frames refuses afterwards,
  /// until another frame has been remapped. A failure does not change status(). Serialize it
  /// against processing, like the rest of the debug hooks.
  template <typename T_input = T_pipeline>
  CudaStatus dump_soft_blend_pyramid(
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      const std::string& directory,
      cudaStream_t stream);

 protected:
  template <typename T_input>
  static CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process_impl(
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      StitchingContext<T_pipeline, T_compute>& stitch_context,
      const CanvasManager& canvas_manager,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas);

  template <typename T_input>
  CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process_impl_current(
      const CudaMat<T_input>& inputImage1,
      const CudaMat<T_input>& inputImage2,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas);

  std::unique_ptr<StitchingContext<T_pipeline, T_compute>> stitch_context_;
  std::unique_ptr<CanvasManager> canvas_manager_;
  BlendSettings blend_{0};
  float feather_radius_px_{0.0f};
  bool minimize_blend_{false};
  cv::Rect blend_roi_canvas_{};
  cv::Rect write_roi_canvas_{};
  std::array<blend_roi::RemapRoi, 2> remap_rois_{};
  CudaStatus status_;
};

} // namespace cuda

} // namespace pano
} // namespace hm

#include "cudaPano.inl"
