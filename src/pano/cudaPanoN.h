#pragma once

#include <cupano/gpu/gpu_runtime.h>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

#include "cupano/cuda/cudaBlendN.h"
#include "cupano/cuda/cudaRemap.h"
#include "cupano/cuda/cudaStatus.h"
#include "cupano/pano/blendMode.h"
#include "cupano/pano/blendRoi.h"
#include "cupano/pano/canvasManagerN.h"
#include "cupano/pano/controlMasksN.h"
#include "cupano/pano/cudaMat.h"

namespace hm {
namespace pano {
namespace cuda {

template <typename T>
struct CudaFreeDeleter {
  void operator()(T* ptr) const noexcept {
    if (ptr)
      hm::gpu::free_device_ready(ptr);
  }
};

template <typename T_pipeline, typename T_compute>
struct StitchingContextN {
  StitchingContextN(int batch_size, bool is_hard) : batch_size_(batch_size), is_hard_seam_(is_hard) {}

  // N remap buffers (x,y for each image) allocated in constructor
  std::vector<std::unique_ptr<CudaMat<uint16_t>>> remap_x;
  std::vector<std::unique_ptr<CudaMat<uint16_t>>> remap_y;

  // Soft seam: N compute buffers and N-channel mask
  std::vector<std::unique_ptr<CudaMat<T_compute>>> cudaFull; // size N

  // Per-frame clearing of the remap scratch is only needed for buffers something else writes.
  // The remap covers each camera's projected footprint, which the control maps fix for the life
  // of the stitcher, so pixels outside it keep whatever the first clear left there.
  bool scratch_needs_clear{true};
  // cudaFull[0] is the one buffer something else can write, end to end, and only in a compact
  // workspace: the blend, when its result goes to cudaBlendOut - which is cudaFull[0] there -
  // rather than straight to the canvas, and a Laplacian blend of more than one level in any
  // case, which runs in place over image 0's pyramid. A frame that remaps assigns the flag, and
  // then the next frame that remaps has to clear the buffer. A frame that reads the cameras
  // through their maps remaps nothing and clears nothing: it sets the flag when it blends into
  // the buffer and otherwise leaves it as it found it, so the flag stays set until a frame
  // remaps. The other buffers are only read.
  bool blend_wrote_scratch{false};
  // Cached raw pointers to cudaFull buffers for blending (length N).
  std::vector<const BaseScalar_t<T_compute>*> cudaFull_raw;
  // Soft seam output; compact mode borrows the first remapped input after its last use.
  std::unique_ptr<CudaMat<T_compute>> cudaBlendOut;
  // Soft seam mask: [H x W x N] base scalars (not batched)
  std::unique_ptr<BaseScalar_t<T_compute>, CudaFreeDeleter<BaseScalar_t<T_compute>>> cudaBlendSoftSeam;
  // That mask's lone-tap table (kNoLoneTap, cudaTypes.h). Built when the blend runs over the
  // whole canvas, which is the blend that can read the cameras through their remap maps, for the
  // pixel types it can read them in (kStitcherAlphaBlendRemaps), and null otherwise.
  std::unique_ptr<CudaMat<int>> cudaBlendLoneTaps;

  using BlendContextVariant = std::variant<
      std::monostate,
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 2>,
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 3>,
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 4>,
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 5>,
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 6>,
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 7>,
      CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 8>>;
  BlendContextVariant laplacian_blend_context;

  // Alpha mode: device array of the N cudaFull pointers. Uploaded at construction
  // and after restoring released remap images; ordinary frames upload nothing.
  std::unique_ptr<const BaseScalar_t<T_compute>*, CudaFreeDeleter<const BaseScalar_t<T_compute>*>> d_blend_inputs;
  bool blend_inputs_need_upload{false};

  // Hard seam: single-channel index map for writing
  std::unique_ptr<CudaMat<unsigned char>> cudaBlendHardSeam; // indices [0..N-1]
  // That map's lone-tap table (kNoLoneTap, cudaTypes.h), built from it, last in the constructor:
  // which camera owns each canvas pixel and where in its frame its remap maps put the pixel. The
  // hard seam reads it in place of the map and the remap maps. Null where there is none to read
  // (kHardSeamTapsInto, upload_hard_seam_taps(), hard_seam_taps_would_fit()): the hard seam then
  // goes by the map and the maps, as it does into a canvas that is not the table's size
  // (hard_seam_taps_fit()).
  std::unique_ptr<CudaMat<int>> cudaHardSeamTaps;

  // Hard seam fused-kernel metadata (device-resident, length N).
  std::unique_ptr<CudaSurface<T_pipeline>, CudaFreeDeleter<CudaSurface<T_pipeline>>> d_input_surfaces;
  std::unique_ptr<const uint16_t*, CudaFreeDeleter<const uint16_t*>> d_remap_x_ptrs;
  std::unique_ptr<const uint16_t*, CudaFreeDeleter<const uint16_t*>> d_remap_y_ptrs;
  std::unique_ptr<int2, CudaFreeDeleter<int2>> d_offsets;
  std::unique_ptr<int2, CudaFreeDeleter<int2>> d_remap_sizes;

  int n_images{0};

  int batch_size() const {
    return batch_size_;
  }
  bool is_hard_seam() const {
    return is_hard_seam_;
  }

 private:
  int batch_size_;
  bool is_hard_seam_;
};

// Generic N-image stitcher using cudaBlendN kernels; dispatches by N up to a small max.
template <typename T_pipeline, typename T_compute>
class CudaStitchPanoN {
 public:
  // `blend` accepts a bare pyramid level count, preserving the historical convention in which 0
  // means a hard seam. Use BlendSettings::Alpha(fraction) to select the feathered crossfade.
  CudaStitchPanoN(
      int batch_size,
      BlendSettings blend,
      const ControlMasksN& control_masks,
      bool minimize_blend,
      bool quiet,
      int max_output_width = 0,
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

  // Inputs are pointers to N CudaMat<T_pipeline> with same batch.
  // A null canvas requests managed output. With compact_workspace or borrow_workspace_output, equal pixel types,
  // and full-canvas soft blending, this is a non-owning view of internal scratch. It remains valid only
  // until the next process call or stitcher destruction. Consume it on the same stream before reuse.
  // Supplied canvases take precedence; other managed-output cases return owned storage.
  // Rgb10A2 inputs fuse unpacking into remapping and require half4 pipeline/compute types.
  // All inputs must remain alive until work on stream completes; calls sharing a stitcher are serialized.
  template <typename T_input = T_pipeline>
  CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> process(
      const std::vector<const CudaMat<T_input>*>& inputs,
      cudaStream_t stream,
      std::unique_ptr<CudaMat<T_pipeline>>&& canvas,
      bool borrow_workspace_output = false);

 private:
  // Internal helpers
  template <typename T_input>
  CudaStatus remap_soft(
      const CudaMat<T_input>& input,
      const CudaMat<uint16_t>& map_x,
      const CudaMat<uint16_t>& map_y,
      CudaMat<T_compute>& dest_canvas,
      int dest_x,
      int dest_y,
      int batch_size,
      cudaStream_t stream);

  // Dispatch to cudaBlendN for channels=3 or 4, N in [2..8].
  // `blend_origin` is where the blend buffers sit on the canvas: the blend ROI's corner when the
  // blend is minimized, the canvas's own otherwise. `out` is where the result goes: cudaBlendOut,
  // or a canvas laid out the same way. With `canvas` it goes there instead, converted, and `out`
  // receives no result; the caller has checked blend_converts_to(). That does not leave `out`
  // alone in a compact workspace, where it is cudaFull[0]: a Laplacian blend of more than one
  // level runs in place over that buffer wherever its result goes.
  CudaStatus blend_soft_dispatch(
      cudaStream_t stream,
      const cv::Point& blend_origin,
      BaseScalar_t<T_compute>* out,
      CudaMat<T_pipeline>* canvas = nullptr);

  // The soft blend over the whole canvas with each camera read through its remap maps instead of
  // remapped first, and no remap buffer written or read. Alpha, and a Laplacian of one level, are
  // one kernel; a Laplacian of more levels averages level 1 of its pyramids straight from the
  // frames and takes level 0 from them a pixel at a time. cudaBlendOut serves as the result's
  // staging buffer when the canvas cannot take it directly, and a compact Laplacian blends level
  // 0 into it. For the pixel types kAlphaBlendRemaps names, and N cameras exactly.
  template <typename T_input, int N>
  CudaStatus blend_alpha_remapped(
      const std::vector<const CudaMat<T_input>*>& inputs,
      CudaMat<T_pipeline>& canvas,
      cudaStream_t stream);

 protected:
  // Protected as in CudaStitchPano, so that a test can read the workspace's state through a
  // subclass.
  std::unique_ptr<StitchingContextN<T_pipeline, T_compute>> stitch_context_;
  std::unique_ptr<CanvasManagerN> canvas_manager_;
  BlendSettings blend_{0};
  float feather_radius_px_{0.0f};
  bool compact_workspace_{false};
  bool minimize_blend_{false};
  cv::Rect blend_roi_canvas_{};
  cv::Rect write_roi_canvas_{};
  std::vector<blend_roi::RemapRoi> remap_rois_;
  CudaStatus status_;
};

} // namespace cuda
} // namespace pano
} // namespace hm

#include "cudaPanoN.inl"
