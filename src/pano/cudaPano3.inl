#pragma once

#include <opencv2/core/hal/interface.h>
#include <opencv2/imgproc.hpp>
#include "cupano/cuda/cudaMakeFull.h"
#include "cupano/cuda/cudaRemap.h"
#include "cupano/cuda/cudaTypes.h"
#include "cupano/pano/cudaPano3.h"
#include "cupano/pano/featherMask.h"
#include "cupano/utils/cudaBlendShow.h"
#include "cupano/utils/showImage.h" /*NOLINT*/

#include <csignal>
#include <optional>
#include <type_traits>

namespace hm {
namespace pano {
namespace cuda {

namespace detail3 {

// Single blend dispatch shared by the reference and fused three-image paths, so the two cannot
// drift apart on blend mode. Alpha runs the same kernel as level 0 of the pyramid, with no context.
//
// The blend writes over image 0 in cudaFull0, and the caller then copies the result to the
// canvas - unless the canvas can take it as it comes, in which case the blend writes the canvas
// and there is nothing to copy. A canvas borrowed from the workspace is cudaFull0 to begin with.
//
// An 8-bit canvas over floating-point compute can take it too when it is the size of the
// workspace: the blend's last kernel then converts each pixel as it stores it, which is all the
// copy would have done; see blend_converts_to().
//
// A minimized blend never writes the canvas. Its workspace is the blend ROI, and a canvas of just
// that size is one it could address, but the canvas holds the hard-seam baseline by now and
// takes only the write ROI from the blend.
// Returns whether the canvas now holds the result.
template <typename T_pipeline, typename T_compute>
CudaStatusOr<bool> blend_soft(
    StitchingContext3<T_pipeline, T_compute>& stitch_context,
    const CanvasManager3& canvas_manager,
    CudaMat<T_pipeline>& canvas,
    cudaStream_t stream) {
  CudaMat<T_compute>& blended = *stitch_context.cudaFull0;
  const bool blend_to_canvas = !stitch_context.minimizes_blend && is_flat_like(canvas, blended);
  const bool convert_to_canvas = !stitch_context.minimizes_blend && blend_converts_to(canvas, blended);
  BaseScalar_t<T_compute>* blend_out = blended.data_raw();
  if constexpr (std::is_same_v<T_pipeline, T_compute>) {
    if (blend_to_canvas)
      blend_out = canvas.data_raw();
  }
  // A compact Laplacian blend also runs in place over cudaFull0 and its pyramid, wherever its
  // result goes. With one level there is no pyramid: the blend reads cudaFull0 and writes the
  // output, and that is all.
  stitch_context.blend_wrote_scratch = (!convert_to_canvas && blend_out == blended.data_raw()) ||
      (stitch_context.compact_workspace && stitch_context.blend().is_pyramid());
  // A borrowed canvas is a view of cudaFull0's memory, which the blend has just written. It is
  // returned as it is: there is nothing to copy. The view has the canvas's shape and cudaFull0
  // the seam image's, which nothing holds to the canvas's size. With a seam image of another
  // width - or of another height, in a batch - the view does not find the rows where the blend
  // put them, and copying cudaFull0 onto itself would not mend that.
  const bool canvas_holds_result = blend_to_canvas || static_cast<const void*>(canvas.data_raw()) == blended.data_raw();
  if (stitch_context.blend().mode == BlendMode::kAlpha) {
    if (convert_to_canvas) {
      if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {
        CUDA_RETURN_IF_ERROR((cudaBatchedAlphaBlendToCanvas3<BaseScalar_t<T_compute>, T_pipeline>(
            stitch_context.cudaFull0->data_raw(),
            stitch_context.cudaFull1->data_raw(),
            stitch_context.cudaFull2->data_raw(),
            stitch_context.cudaBlendSoftSeam->data_raw(),
            canvas.surface(),
            stitch_context.cudaFull0->width(),
            stitch_context.cudaFull0->height(),
            stitch_context.cudaFull0->channels(),
            stitch_context.batch_size(),
            stream)));
      }
      return true;
    }
    CUDA_RETURN_IF_ERROR(
        cudaBatchedAlphaBlend3<BaseScalar_t<T_compute>>(
            stitch_context.cudaFull0->data_raw(),
            stitch_context.cudaFull1->data_raw(),
            stitch_context.cudaFull2->data_raw(),
            stitch_context.cudaBlendSoftSeam->data_raw(),
            blend_out,
            stitch_context.cudaFull0->width(),
            stitch_context.cudaFull0->height(),
            stitch_context.cudaFull0->channels(),
            stitch_context.batch_size(),
            stream));
    return canvas_holds_result;
  }
  auto& blend_context = *stitch_context.laplacian_blend_context;
  if (!blend_context.initialized) {
    // Either remap route writes only inside a camera's grid and the rest of the buffer is kept
    // clear, so the pyramid has nothing to build out there; see imageExtents. The grid is the
    // rectangle remap_to_surface_for_blending() launches over and the clear before it leaves
    // alone: the x map's width and the y map's height. The fused remap and a minimized blend's
    // take both from the x map, which is the same size.
    const cv::Point origin = stitch_context.minimizes_blend ? stitch_context.blend_roi_canvas.tl() : cv::Point(0, 0);
    const std::array<const CudaMat<uint16_t>*, 3> remap_x = {
        stitch_context.remap_0_x.get(), stitch_context.remap_1_x.get(), stitch_context.remap_2_x.get()};
    const std::array<const CudaMat<uint16_t>*, 3> remap_y = {
        stitch_context.remap_0_y.get(), stitch_context.remap_1_y.get(), stitch_context.remap_2_y.get()};
    for (size_t i = 0; i < remap_x.size(); ++i) {
      blend_context.imageExtents[i] = extent_of(
          cv::Rect(canvas_manager.canvas_positions()[i] - origin, cv::Size(remap_x[i]->width(), remap_y[i]->height())));
    }
  }
  if (convert_to_canvas) {
    if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {
      CUDA_RETURN_IF_ERROR((cudaBatchedLaplacianBlendToCanvas3<BaseScalar_t<T_compute>, T_pipeline>(
          stitch_context.cudaFull0->data_raw(),
          stitch_context.cudaFull1->data_raw(),
          stitch_context.cudaFull2->data_raw(),
          stitch_context.cudaBlendSoftSeam->data_raw(),
          canvas.surface(),
          blend_context,
          stitch_context.cudaFull0->channels(),
          stream)));
    }
    return true;
  }
  CUDA_RETURN_IF_ERROR(cudaBatchedLaplacianBlendWithContext3(
      stitch_context.cudaFull0->data_raw(),
      stitch_context.cudaFull1->data_raw(),
      stitch_context.cudaFull2->data_raw(),
      stitch_context.cudaBlendSoftSeam->data_raw(),
      blend_out,
      blend_context,
      stitch_context.cudaFull0->channels(),
      stream));
  return canvas_holds_result;
}

// Which camera owns a canvas pixel under a hard seam, and where that camera's maps put the pixel,
// are the same every frame, so the seam map's lone-tap table holds both and the remap reads a tap
// and a frame pixel where it would read the seam map, two map entries and the pixel. Whether
// this stitcher has the table, the canvas is the table's size and these frames are ones a tap
// can address; otherwise the seam is rendered from the map and the maps. Shared by the reference
// and fused three-image paths.
template <typename T_pipeline, typename T_compute, typename T_input>
bool hard_seam_reads_taps(
    const StitchingContext3<T_pipeline, T_compute>& stitch_context,
    const std::array<const CudaMat<T_input>*, 3>& inputs,
    const CudaMat<T_pipeline>& canvas) {
  if constexpr (kHardSeamTaps<T_input, T_pipeline>) {
    const std::array<CudaSurface<T_input>, 3> frames = {
        inputs[0]->surface(), inputs[1]->surface(), inputs[2]->surface()};
    return hard_seam_taps_fit(stitch_context.cudaHardSeamTaps.get(), canvas) && hard_seam_taps_cover(frames.data(), 3);
  } else {
    return false;
  }
}

// Writes every canvas pixel, black where no camera owns it or its owner has no source for it.
template <typename T_pipeline, typename T_compute, typename T_input>
CudaStatus render_hard_seam_from_taps(
    const StitchingContext3<T_pipeline, T_compute>& stitch_context,
    const std::array<const CudaMat<T_input>*, 3>& inputs,
    CudaMat<T_pipeline>& canvas,
    cudaStream_t stream) {
  if constexpr (kHardSeamTaps<T_input, T_pipeline>) {
    const std::array<CudaSurface<T_input>, 3> frames = {
        inputs[0]->surface(), inputs[1]->surface(), inputs[2]->surface()};
    return CudaStatus(
        batched_remap_hard_seam_taps<T_input, T_pipeline>(
            frames.data(),
            3,
            T_input{},
            stitch_context.cudaHardSeamTaps->data(),
            canvas.surface(),
            stitch_context.batch_size(),
            stream));
  } else {
    return CudaStatus(cudaErrorNotSupported, "This hard seam does not read a tap table for these pixel types");
  }
}

// A blend over the whole canvas can read each camera through its remap maps instead of remapping
// it first, and then no remap buffer is written or read. Alpha, and a Laplacian of one level, are
// one kernel that reads a single camera at every pixel outside the seam bands. A Laplacian of
// more levels averages level 1 of its pyramids straight from the frames and takes level 0 from
// them a pixel at a time. The lone-tap table is built for exactly those blends. Shared by the
// reference and fused three-image paths.
template <typename T_pipeline, typename T_compute, typename T_input>
bool alpha_blend_remaps(const StitchingContext3<T_pipeline, T_compute>& stitch_context) {
  return kAlphaBlendRemaps<T_input, T_compute> && stitch_context.cudaBlendLoneTaps != nullptr;
}

// `outside_alpha` is what tells the two remaps apart; see RemapSource. cudaFull0 serves as the
// result's staging buffer when the canvas cannot take it directly, and as the buffer a compact
// Laplacian blends level 0 into; either way the blend wrote it.
template <typename T_pipeline, typename T_compute, typename T_input>
CudaStatus blend_alpha_remapped(
    StitchingContext3<T_pipeline, T_compute>& stitch_context,
    const CanvasManager3& canvas_manager,
    const std::array<const CudaMat<T_input>*, 3>& inputs,
    int outside_alpha,
    CudaMat<T_pipeline>& canvas,
    cudaStream_t stream) {
  if constexpr (kAlphaBlendRemaps<T_input, T_compute>) {
    const std::array<const CudaMat<uint16_t>*, 3> remap_x = {
        stitch_context.remap_0_x.get(), stitch_context.remap_1_x.get(), stitch_context.remap_2_x.get()};
    const std::array<const CudaMat<uint16_t>*, 3> remap_y = {
        stitch_context.remap_0_y.get(), stitch_context.remap_1_y.get(), stitch_context.remap_2_y.get()};
    std::array<RemapSource<T_input>, 3> sources{};
    for (size_t i = 0; i < inputs.size(); ++i) {
      sources[i].src = inputs[i]->surface();
      sources[i].mapX = remap_x[i]->data();
      sources[i].mapY = remap_y[i]->data();
      sources[i].offsetX = canvas_manager.canvas_positions()[i].x;
      sources[i].offsetY = canvas_manager.canvas_positions()[i].y;
      sources[i].remapW = remap_x[i]->width();
      sources[i].remapH = remap_x[i]->height();
      sources[i].outsideAlpha = outside_alpha;
    }
    const bool pyramid = stitch_context.blend().is_pyramid();
    if (pyramid && !stitch_context.laplacian_blend_context->initialized) {
      // A camera is zero outside its remap grid, so its pyramid has nothing to build there.
      for (size_t i = 0; i < inputs.size(); ++i) {
        stitch_context.laplacian_blend_context->imageExtents[i] = extent_of(
            cv::Rect(canvas_manager.canvas_positions()[i], cv::Size(remap_x[i]->width(), remap_x[i]->height())));
      }
    }
    CudaMat<T_compute>& blended = *stitch_context.cudaFull0;
    const bool compact_pyramid = pyramid && stitch_context.compact_workspace;
    if (blend_converts_to(canvas, blended)) {
      if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {
        if (pyramid) {
          if (compact_pyramid)
            stitch_context.blend_wrote_scratch = true;
          CUDA_RETURN_IF_ERROR((cudaBatchedLaplacianBlendRemappedToCanvas3<T_input, T_compute, T_pipeline>(
              sources[0],
              sources[1],
              sources[2],
              stitch_context.cudaBlendSoftSeam->data_raw(),
              stitch_context.cudaBlendLoneTaps->data(),
              blended.data_raw(),
              canvas.surface(),
              *stitch_context.laplacian_blend_context,
              stream)));
          return CudaStatus::OkStatus();
        }
        CUDA_RETURN_IF_ERROR((cudaBatchedAlphaBlendRemappedToCanvas3<T_input, T_compute, T_pipeline>(
            sources[0],
            sources[1],
            sources[2],
            stitch_context.cudaBlendSoftSeam->data_raw(),
            stitch_context.cudaBlendLoneTaps->data(),
            canvas.surface(),
            blended.width(),
            blended.height(),
            stitch_context.batch_size(),
            stream)));
      }
      return CudaStatus::OkStatus();
    }
    BaseScalar_t<T_compute>* blend_out = blended.data_raw();
    bool canvas_is_output = false;
    if constexpr (std::is_same_v<T_pipeline, T_compute>) {
      if (is_flat_like(canvas, blended)) {
        blend_out = canvas.data_raw();
        canvas_is_output = true;
      }
    }
    if (blend_out == blended.data_raw() || compact_pyramid)
      stitch_context.blend_wrote_scratch = true;
    if (pyramid) {
      CUDA_RETURN_IF_ERROR((cudaBatchedLaplacianBlendRemapped3<T_input, T_compute>(
          sources[0],
          sources[1],
          sources[2],
          stitch_context.cudaBlendSoftSeam->data_raw(),
          stitch_context.cudaBlendLoneTaps->data(),
          blended.data_raw(),
          blend_out,
          *stitch_context.laplacian_blend_context,
          stream)));
    } else {
      CUDA_RETURN_IF_ERROR((cudaBatchedAlphaBlendRemapped3<T_input, T_compute>(
          sources[0],
          sources[1],
          sources[2],
          stitch_context.cudaBlendSoftSeam->data_raw(),
          stitch_context.cudaBlendLoneTaps->data(),
          blend_out,
          blended.width(),
          blended.height(),
          stitch_context.batch_size(),
          stream)));
    }
    // A borrowed canvas is a view of cudaFull0's memory, which the blend has just written. It is
    // returned as it is, as on the route that remaps first: there is nothing to copy.
    if (canvas_is_output || static_cast<const void*>(canvas.data_raw()) == blended.data_raw())
      return CudaStatus::OkStatus();
    return copy_roi_batched<T_compute, T_pipeline>(
        blended.surface(),
        blended.width(),
        blended.height(),
        0,
        0,
        canvas.surface(),
        0,
        0,
        stitch_context.batch_size(),
        stream);
  } else {
    return CudaStatus(cudaErrorNotSupported, "This alpha blend does not remap these pixel types");
  }
}

} // namespace detail3

/**
 * Constructor (same pattern as the two-image version, but for three images).
 * - Loads three remap-x/y TIFFs from control_masks, plus a three-channel soft-seam mask, or a
 *   single-channel hard seam when `blend` is a hard seam.
 * - Builds a CanvasManager3 from three positions.
 * - Allocates cudaFull0, cudaFull1, cudaFull2 for a soft seam.
 */
template <typename T_pipeline, typename T_compute>
CudaStitchPano3<T_pipeline, T_compute>::CudaStitchPano3(
    int batch_size,
    BlendSettings blend,
    const ControlMasks3& control_masks,
    bool quiet,
    int max_output_width,
    bool minimize_blend,
    bool compact_workspace)
    : blend_(blend), minimize_blend_(minimize_blend && blend.is_soft()) {
  if (const std::string invalid = blend.Validate(); !invalid.empty()) {
    status_ = CudaStatus(cudaErrorInvalidValue, invalid);
    return;
  }
  if (blend.mode == BlendMode::kAlpha && std::is_integral_v<BaseScalar_t<T_compute>>) {
    status_ =
        CudaStatus(cudaErrorNotSupported, "Alpha blending requires floating-point compute to preserve feather weights");
    return;
  }
  if (!control_masks.is_valid()) {
    status_ = CudaStatus(cudaErrorFileNotFound, "Stitching masks (3‐image) were not able to be loaded");
    return;
  }
  std::optional<ControlMasks3> scaled_control_masks;
  if (max_output_width > 0 && control_masks.canvas_width() > static_cast<size_t>(max_output_width)) {
    scaled_control_masks = control_masks;
    if (!scaled_control_masks->scale_to_max_output_width(max_output_width)) {
      status_ = CudaStatus(cudaErrorInvalidValue, "max_output_width removes one or more 3-image seam classes");
      return;
    }
  }
  const ControlMasks3& masks = scaled_control_masks ? *scaled_control_masks : control_masks;

  // 1) Create stitch_context:
  stitch_context_ = std::make_unique<StitchingContext3<T_pipeline, T_compute>>(
      /*batch_size=*/batch_size,
      /*blend=*/blend,
      /*compact_workspace=*/compact_workspace);

  // 2) CanvasManager3:
  assert(masks.positions.size() == 3);
  const int canvas_w = static_cast<int>(masks.canvas_width());
  const int canvas_h = static_cast<int>(masks.canvas_height());

  if (!quiet) {
    std::cout << "Stitched (3‐image) canvas size: " << canvas_w << " x " << canvas_h << std::endl;
  }

  canvas_manager_ = std::make_unique<CanvasManager3>(
      CanvasInfo{
          .width = canvas_w,
          .height = canvas_h,
          .positions =
              {cv::Point(masks.positions[0].xpos, masks.positions[0].ypos),
               cv::Point(masks.positions[1].xpos, masks.positions[1].ypos),
               cv::Point(masks.positions[2].xpos, masks.positions[2].ypos)}},
      // ROI ownership lives in CudaStitchPano3; CanvasManager3's legacy pairwise crop is not used.
      /*minimize_blend=*/false,
      /*overlap_pad=*/blend_roi::scaled_overlap_padding(control_masks.canvas_width(), canvas_w));

  // Remapping image sizes:
  canvas_manager_->_remapper_0.width = masks.img0_col.cols;
  canvas_manager_->_remapper_0.height = masks.img0_col.rows;
  canvas_manager_->_remapper_1.width = masks.img1_col.cols;
  canvas_manager_->_remapper_1.height = masks.img1_col.rows;
  canvas_manager_->_remapper_2.width = masks.img2_col.cols;
  canvas_manager_->_remapper_2.height = masks.img2_col.rows;

  canvas_manager_->updateMinimizeBlend(masks.img0_col.size(), masks.img1_col.size(), masks.img2_col.size());

  // Load the indexed seam mask. The minimized soft path retains the full mask for its hard-seam
  // baseline and crops only the one-hot blend mask.
  cv::Mat seam_indexed = masks.whole_seam_mask_image;
  assert(seam_indexed.type() == CV_8UC1);

  // The remappers go to the device once the host has accepted the masks (the alpha field below can
  // still turn them down, and returns its status) and before the scratch buffers, as in the
  // two-camera stitcher, so that the lone-tap table is the last thing this constructor asks the
  // device for (upload_lone_taps()).
  const auto upload_remappers = [this, &masks]() {
    assert(masks.img0_col.type() == CV_16U);
    stitch_context_->remap_0_x = std::make_unique<CudaMat<uint16_t>>(masks.img0_col);
    stitch_context_->remap_0_y = std::make_unique<CudaMat<uint16_t>>(masks.img0_row);
    stitch_context_->remap_1_x = std::make_unique<CudaMat<uint16_t>>(masks.img1_col);
    stitch_context_->remap_1_y = std::make_unique<CudaMat<uint16_t>>(masks.img1_row);
    stitch_context_->remap_2_x = std::make_unique<CudaMat<uint16_t>>(masks.img2_col);
    stitch_context_->remap_2_y = std::make_unique<CudaMat<uint16_t>>(masks.img2_row);
  };

  if (!stitch_context_->is_hard_seam()) {
    cv::Mat seam_index_for_blend = seam_indexed;

    // Alpha mode resolves its weights on the full canvas before any ROI cropping: distance
    // transforms are non-local, so building them from a cropped seam would invent a boundary at the
    // crop edge. Resolving first also yields the radius the ROI padding below has to cover.
    cv::Mat feather_weights_full;
    float feather_roi_radius_px = 0.0f;
    cv::Mat seam_index_for_roi = seam_indexed;
    if (blend.mode == BlendMode::kAlpha) {
      const std::vector<cv::Point> all_positions(
          canvas_manager_->canvas_positions().begin(), canvas_manager_->canvas_positions().end());
      const std::vector<cv::Mat> all_remap_x = {masks.img0_col, masks.img1_col, masks.img2_col};
      const std::vector<cv::Mat> all_remap_y = {masks.img0_row, masks.img1_row, masks.img2_row};
      feather::Params feather_params;
      feather_params.fraction = blend.feather_fraction;
      feather::Result feathered =
          feather::build_weights(seam_indexed, all_remap_x, all_remap_y, all_positions, 3, feather_params);
      if (!feathered.error.empty()) {
        status_ = CudaStatus(cudaErrorInvalidValue, feathered.error);
        return;
      }
      feather_weights_full = std::move(feathered.weights);
      feather_radius_px_ = feathered.radius_px;
      feather_roi_radius_px = feathered.requested_radius_px;
      // A coverage hole inside an overlap moves a seam, so the ROI has to be derived from the
      // labels the field was actually built from, not from the ones handed in.
      if (!feathered.corrected_labels.empty())
        seam_index_for_roi = feathered.corrected_labels;
      if (!quiet && feathered.overlap_capped) {
        std::cout << "Alpha blend feather capped on " << (100.0f * feathered.capped_seam_fraction)
                  << "% of the seam (tightest " << feathered.min_seam_radius_px << " px, widest " << feather_radius_px_
                  << " px, requested " << feathered.requested_radius_px
                  << " px) to stay inside the contributing cameras' coverage" << std::endl;
      }
    }

    if (minimize_blend_) {
      // The crossfade spans radius/2 either side of the seam, so the write ROI must cover it.
      const int feather_pad =
          blend.mode == BlendMode::kAlpha ? static_cast<int>(std::ceil(feather_roi_radius_px / 2.0f)) + 1 : 0;
      const blend_roi::Regions regions = blend_roi::select_regions(
          seam_index_for_roi, blend.roi_levels(), std::max(canvas_manager_->overlap_padding(), feather_pad));
      write_roi_canvas_ = regions.write;
      blend_roi_canvas_ = regions.blend;
      const std::vector<cv::Point> positions(
          canvas_manager_->canvas_positions().begin(), canvas_manager_->canvas_positions().end());
      const std::vector<cv::Mat> remap_x = {masks.img0_col, masks.img1_col, masks.img2_col};
      const std::vector<cv::Mat> remap_y = {masks.img0_row, masks.img1_row, masks.img2_row};
      // Deliberately the original labels, not the corrected ones the field was built from: this
      // guards the hard baseline in cudaBlendHardSeam, which is built from the originals. A
      // corrected owner covers by construction, so checking those would only ever fail where no
      // camera covers at all, which disables the guard.
      if (minimizes_blend() &&
          !blend_roi::hard_baseline_covers_soft_owners_outside_write(
              seam_indexed, positions, remap_x, remap_y, write_roi_canvas_)) {
        write_roi_canvas_ = {};
        blend_roi_canvas_ = {};
      }
      if (minimizes_blend()) {
        stitch_context_->cudaBlendHardSeam = std::make_unique<CudaMat<unsigned char>>(seam_indexed);
        seam_index_for_blend = seam_indexed(blend_roi_canvas_);
        if (!feather_weights_full.empty()) {
          feather_weights_full = feather_weights_full(blend_roi_canvas_).clone();
        }
        const std::array<cv::Size, 3> remap_sizes = {
            masks.img0_col.size(), masks.img1_col.size(), masks.img2_col.size()};
        for (size_t i = 0; i < remap_rois_.size(); ++i) {
          remap_rois_[i] =
              blend_roi::remap_roi(canvas_manager_->canvas_positions()[i], remap_sizes[i], blend_roi_canvas_);
        }
        stitch_context_->minimizes_blend = true;
        stitch_context_->blend_roi_canvas = blend_roi_canvas_;
        stitch_context_->write_roi_canvas = write_roi_canvas_;
        stitch_context_->remap_rois = remap_rois_;
      }
    }

    upload_remappers();

#if GPU_HAS_BF16
    // Every other scalar has its own OpenCV depth, but cudaPixelTypeToCvType maps bf16 onto the
    // CV_16F codes (cudaMat.cpp), so a bf16 mask would be written as IEEE half and read as bf16.
    static_assert(
        !std::is_same_v<BaseScalar_t<T_compute>, gpu_bfloat16>,
        "bfloat16 has no distinct OpenCV depth; the soft-seam mask would be written as IEEE half");
#endif
    // Either a one-hot CV_8U partition or the CV_32F feathered field; both convert below.
    cv::Mat seam_color =
        feather_weights_full.empty() ? ControlMasks3::split_to_channels(seam_index_for_blend) : feather_weights_full;
    // Convert to T_compute type (float, etc.) but keep 3 channels
    seam_color.convertTo(seam_color, cudaPixelTypeToCvType(CudaTypeToPixelType<T_compute>::value));
    // Allocate cudaFull0/1/2 at the effective blend dimensions.
    stitch_context_->cudaFull0 = std::make_unique<CudaMat<T_compute>>(batch_size, seam_color.cols, seam_color.rows);
    stitch_context_->cudaFull1 = std::make_unique<CudaMat<T_compute>>(batch_size, seam_color.cols, seam_color.rows);
    stitch_context_->cudaFull2 = std::make_unique<CudaMat<T_compute>>(batch_size, seam_color.cols, seam_color.rows);

    stitch_context_->cudaBlendSoftSeam = std::make_unique<CudaMat<T_compute>>(seam_color);
    // Alpha mode is a single pass over level 0 and needs no pyramid context. A pyramid's levels
    // are asked for here and not at the first frame, so that they come before the tap tables
    // (allocate_levels_ahead()).
    if (blend.mode == BlendMode::kLaplacian) {
      stitch_context_->laplacian_blend_context =
          std::make_unique<CudaBatchLaplacianBlendContext3<BaseScalar_t<T_compute>>>(
              seam_color.cols,
              seam_color.rows,
              blend.num_levels,
              /*batch_size=*/batch_size,
              /*reuse_inputs=*/compact_workspace);
      allocate_levels_ahead(*stitch_context_->laplacian_blend_context, stitch_context_->cudaFull0->channels());
    }
    // Any blend over the whole canvas reads the cameras through their remap maps, and takes this
    // table with it. A minimized one remaps first. The table is the last thing this constructor
    // asks the device for (upload_lone_taps()), after the pyramid's levels above.
    if (kStitcherAlphaBlendRemaps<T_pipeline, T_compute> && !stitch_context_->minimizes_blend) {
      stitch_context_->cudaBlendLoneTaps = upload_lone_taps(
          seam_color,
          cudaLoneCameraMap3,
          {masks.img0_col, masks.img1_col, masks.img2_col},
          {masks.img0_row, masks.img1_row, masks.img2_row},
          canvas_manager_->canvas_positions());
      if (!stitch_context_->cudaBlendLoneTaps)
        note_missing_tap_table("CudaStitchPano3", "lone-tap", seam_color.size(), quiet);
      if (compact_workspace && stitch_context_->cudaBlendLoneTaps) {
        stitch_context_->cudaFull1.reset();
        stitch_context_->cudaFull2.reset();
      }
    }
  } else {
    upload_remappers();
    // Hard-seam: single channel
    stitch_context_->cudaBlendHardSeam = std::make_unique<CudaMat<unsigned char>>(seam_indexed);
  }

  // The hard-seam tap table, where this stitcher has a hard-seam map to render from and the map
  // is the canvas's size, which nothing holds this stitcher's seam map to
  // (hard_seam_taps_would_fit()): camera i owns the pixels labelled i. It is the last thing this
  // constructor asks the device for, after the seam map, the scratch buffers and mask of a blend
  // that minimizes and the remap maps, none of whose allocations is checked
  // (upload_hard_seam_taps()), and after the levels of that blend's pyramid
  // (allocate_levels_ahead()). That is the constructor's order: a canvas process() allocates for a
  // caller that hands it none is still asked for after the table. No stitcher gets this table and
  // the blend's: that one is for a blend of the whole canvas, this one for a hard seam or under a
  // blend that minimizes. In each of the three stitchers the blend's is asked for first all the
  // same.
  if constexpr (kHardSeamTapsInto<T_pipeline>) {
    if (stitch_context_->cudaBlendHardSeam) {
      const bool fits = hard_seam_taps_would_fit(seam_indexed, canvas_w, canvas_h);
      if (fits)
        stitch_context_->cudaHardSeamTaps = upload_hard_seam_taps(
            seam_indexed,
            {0, 1, 2},
            {masks.img0_col, masks.img1_col, masks.img2_col},
            {masks.img0_row, masks.img1_row, masks.img2_row},
            canvas_manager_->canvas_positions());
      if (!stitch_context_->cudaHardSeamTaps)
        note_missing_tap_table("CudaStitchPano3", "hard-seam tap", seam_indexed.size(), quiet, fits);
    }
  }
}

namespace tmp3 {
inline float3 neg(const float3& f) {
  return make_float3(-f.x, -f.y, -f.z);
}

template <typename T>
inline constexpr size_t num_channels() {
  static_assert(sizeof(T) / sizeof(BaseScalar_t<T>) != 1);
  return sizeof(T) / sizeof(BaseScalar_t<T>);
}

} // namespace tmp3

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatus CudaStitchPano3<T_pipeline, T_compute>::remap_to_surface_for_blending(
    const CudaMat<T_input>& inputImage,
    const CudaMat<uint16_t>& map_x,
    const CudaMat<uint16_t>& map_y,
    CudaMat<T_compute>& dest_canvas,
    int dest_canvas_x,
    int dest_canvas_y,
    int batch_size,
    cudaStream_t stream) {
  CudaStatus cuerr;
  const T_input default_pixel = T_input{};
  assert(map_x.width() == map_y.width() && map_x.height() == map_y.height());
  // SOFT-SEAM: remap image0 onto canvas
  cuerr = batched_remap_kernel_ex_offset(
      inputImage.surface(),
      dest_canvas.surface(),
      map_x.data(),
      map_y.data(),
      /*deflt=*/default_pixel,
      /*batchSize=*/batch_size,
      map_x.width(),
      map_y.height(),
      /*offsetX=*/dest_canvas_x,
      /*offsetY=*/dest_canvas_y,
      /*no_unmapped_write=*/false,
      stream);
  return cuerr;
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatus CudaStitchPano3<T_pipeline, T_compute>::remap_to_surface_for_hard_seam(
    const CudaMat<T_input>& inputImage,
    const CudaMat<uint16_t>& map_x,
    const CudaMat<uint16_t>& map_y,
    uint8_t canvas_position_image_index,
    const CudaMat<unsigned char>& canvas_position_image_index_map,
    CudaMat<T_pipeline>& dest_canvas,
    int dest_canvas_x,
    int dest_canvas_y,
    int batch_size,
    cudaStream_t stream) {
  CudaStatus cuerr;
  const T_input default_pixel = T_input{};
  assert(map_x.width() == map_y.width() && map_x.height() == map_y.height());

  cuerr = batched_remap_kernel_ex_offset_with_dest_map(
      inputImage.surface(),
      dest_canvas.surface(),
      map_x.data(),
      map_y.data(),
      /*deflt=*/default_pixel,
      /*this_image_index=*/canvas_position_image_index,
      canvas_position_image_index_map.data(),
      /*batchSize=*/batch_size,
      map_x.width(),
      map_x.height(),
      /*offsetX=*/dest_canvas_x,
      /*offsetY=*/dest_canvas_y,
      stream);

  return cuerr;
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano3<T_pipeline, T_compute>::process_impl(
    const CudaMat<T_input>& inputImage0,
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    StitchingContext3<T_pipeline, T_compute>& stitch_context,
    const CanvasManager3& canvas_manager,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas) {
  assert(canvas);
  assert(inputImage0.batch_size() == stitch_context.batch_size());
  assert(inputImage1.batch_size() == stitch_context.batch_size());
  assert(inputImage2.batch_size() == stitch_context.batch_size());
  assert(canvas->batch_size() == stitch_context.batch_size());

  const std::array<const CudaMat<T_input>*, 3> inputs = {&inputImage0, &inputImage1, &inputImage2};
  const std::array<const CudaMat<uint16_t>*, 3> remap_x = {
      stitch_context.remap_0_x.get(), stitch_context.remap_1_x.get(), stitch_context.remap_2_x.get()};
  const std::array<const CudaMat<uint16_t>*, 3> remap_y = {
      stitch_context.remap_0_y.get(), stitch_context.remap_1_y.get(), stitch_context.remap_2_y.get()};

  // The per-camera launches below write only the pixels each camera owns inside its remap grid,
  // so the canvas is cleared first: that is the black of a pixel no camera owns and of one whose
  // owner's grid does not reach it. The clear covers the whole buffer, the padding of padded rows
  // included. The tapped hard seam writes every pixel, needs no clear, and leaves the padding as
  // the caller handed it in, as the fused route and the other two stitchers always have.
  const bool hard_seam_taps =
      detail3::hard_seam_reads_taps<T_pipeline, T_compute, T_input>(stitch_context, inputs, *canvas);
  if ((stitch_context.is_hard_seam() || stitch_context.minimizes_blend) && !hard_seam_taps) {
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(canvas->data(), 0, canvas->size(), stream));
  }

  const auto render_hard_seam = [&]() -> CudaStatus {
    if (hard_seam_taps)
      return detail3::render_hard_seam_from_taps(stitch_context, inputs, *canvas, stream);
    for (size_t i = 0; i < inputs.size(); ++i) {
      CudaStatus status = remap_to_surface_for_hard_seam(
          *inputs[i],
          *remap_x[i],
          *remap_y[i],
          static_cast<uint8_t>(i),
          *stitch_context.cudaBlendHardSeam,
          *canvas,
          canvas_manager.canvas_positions()[i].x,
          canvas_manager.canvas_positions()[i].y,
          stitch_context.batch_size(),
          stream);
      if (!status.ok())
        return status;
    }
    return CudaStatus::OkStatus();
  };

  if (stitch_context.is_hard_seam()) {
    CUDA_RETURN_IF_ERROR(render_hard_seam());
    return std::move(canvas);
  }

  if (detail3::alpha_blend_remaps<T_pipeline, T_compute, T_input>(stitch_context)) {
    CUDA_RETURN_IF_ERROR(
        detail3::blend_alpha_remapped(stitch_context, canvas_manager, inputs, /*outside_alpha=*/255, *canvas, stream));
    return std::move(canvas);
  }

  CUDA_RETURN_IF_ERROR(
      ensure_remap_scratch(stitch_context.cudaFull1, *stitch_context.cudaFull0, stitch_context.scratch_needs_clear));
  CUDA_RETURN_IF_ERROR(
      ensure_remap_scratch(stitch_context.cudaFull2, *stitch_context.cudaFull0, stitch_context.scratch_needs_clear));
  const std::array<CudaMat<T_compute>*, 3> full = {
      stitch_context.cudaFull0.get(), stitch_context.cudaFull1.get(), stitch_context.cudaFull2.get()};
  // Each remap below stores to every pixel of its footprint, so a buffer only has to be cleared
  // outside it. cudaFull0 doubles as the blend destination: a frame that blended into it rewrote
  // it end to end, and the next one has to clear it. The other two are only ever written by
  // their own remap, in a compact workspace too; see scratch_needs_clear.
  const bool clear_all_scratch = stitch_context.scratch_needs_clear;
  const bool clear_blend_destination = stitch_context.blend_wrote_scratch;
  const auto clear_stale = [&](size_t i, const cv::Rect& footprint) -> cudaError_t {
    const bool stale = clear_all_scratch || (i == 0 && clear_blend_destination);
    return stale ? full[i]->clear_outside(footprint, stream) : cudaSuccess;
  };
  if (stitch_context.minimizes_blend) {
    CUDA_RETURN_IF_ERROR(render_hard_seam());
    const T_input default_pixel{};
    for (size_t i = 0; i < inputs.size(); ++i) {
      const blend_roi::RemapRoi& remap_roi = stitch_context.remap_rois[i];
      CUDA_RETURN_IF_ERROR(clear_stale(i, blend_roi::remap_footprint(remap_roi)));
      CUDA_RETURN_IF_ERROR(batched_remap_kernel_ex_offset_roi(
          inputs[i]->surface(),
          full[i]->surface(),
          remap_x[i]->data(),
          remap_y[i]->data(),
          default_pixel,
          stitch_context.batch_size(),
          remap_x[i]->width(),
          remap_x[i]->height(),
          remap_roi.offset_x,
          remap_roi.offset_y,
          remap_roi.roi.x,
          remap_roi.roi.y,
          remap_roi.roi.width,
          remap_roi.roi.height,
          /*no_unmapped_write=*/false,
          stream));
    }
  } else {
    for (size_t i = 0; i < inputs.size(); ++i) {
      // The rectangle remap_to_surface_for_blending() launches over: the x map's width and the y
      // map's height.
      const cv::Rect footprint(
          canvas_manager.canvas_positions()[i], cv::Size(remap_x[i]->width(), remap_y[i]->height()));
      CUDA_RETURN_IF_ERROR(clear_stale(i, footprint));
      CUDA_RETURN_IF_ERROR(remap_to_surface_for_blending(
          *inputs[i],
          *remap_x[i],
          *remap_y[i],
          *full[i],
          canvas_manager.canvas_positions()[i].x,
          canvas_manager.canvas_positions()[i].y,
          stitch_context.batch_size(),
          stream));
    }
  }
  stitch_context.scratch_needs_clear = false;

  CudaMat<T_compute>& blended = *stitch_context.cudaFull0;
  const CudaStatusOr<bool> blended_to_canvas = detail3::blend_soft(stitch_context, canvas_manager, *canvas, stream);
  CUDA_RETURN_IF_ERROR(blended_to_canvas.status());
  if (blended_to_canvas.ValueOrDie())
    return std::move(canvas);
  const cv::Rect write_roi = stitch_context.minimizes_blend
      ? stitch_context.write_roi_canvas
      : cv::Rect(0, 0, stitch_context.cudaFull0->width(), stitch_context.cudaFull0->height());
  const int src_x = stitch_context.minimizes_blend ? write_roi.x - stitch_context.blend_roi_canvas.x : 0;
  const int src_y = stitch_context.minimizes_blend ? write_roi.y - stitch_context.blend_roi_canvas.y : 0;
  const CudaStatus copy_status = copy_roi_batched<T_compute, T_pipeline>(
      blended.surface(),
      write_roi.width,
      write_roi.height,
      src_x,
      src_y,
      canvas->surface(),
      write_roi.x,
      write_roi.y,
      stitch_context.batch_size(),
      stream);
  CUDA_RETURN_IF_ERROR(copy_status);
  return std::move(canvas);
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano3<T_pipeline, T_compute>::process_impl_current(
    const CudaMat<T_input>& inputImage0,
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas) {
  return process_impl(
      inputImage0, inputImage1, inputImage2, *stitch_context_, *canvas_manager_, stream, std::move(canvas));
}

/**
 * Top‐level “process”:
 *  - Call process_impl(...)
 *  - Sync stream, update status if needed.
 */
template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano3<T_pipeline, T_compute>::process(
    const CudaMat<T_input>& inputImage0,
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas,
    bool fused,
    bool borrow_workspace_output) {
  static_assert(
      std::is_same_v<T_input, T_pipeline> ||
          (std::is_same_v<T_input, Rgb10A2> && std::is_same_v<T_pipeline, half4> && std::is_same_v<T_compute, half4>),
      "Packed RGB10A2 inputs require half4 pipeline and compute types");
  CUDA_RETURN_IF_ERROR(status_);
  if (!canvas) {
    if constexpr (std::is_same_v<T_pipeline, T_compute>) {
      if (!stitch_context_->is_hard_seam() && !stitch_context_->minimizes_blend &&
          (stitch_context_->compact_workspace || borrow_workspace_output)) {
        auto& scratch = *stitch_context_->cudaFull0;
        canvas = std::make_unique<CudaMat<T_pipeline>>(
            scratch.data(), batch_size(), canvas_width(), canvas_height(), 1, stream);
      }
    }
    if (!canvas)
      canvas = std::make_unique<CudaMat<T_pipeline>>(batch_size(), canvas_width(), canvas_height(), 1, stream);
    if (!canvas->is_valid())
      return CudaStatus(cudaErrorMemoryAllocation, "Could not allocate panorama output");
  }

  if (fused)
    return process_optimized(inputImage0, inputImage1, inputImage2, stream, std::move(canvas));

  CUDA_RETURN_IF_ERROR(status_);
  auto result = process_impl_current(inputImage0, inputImage1, inputImage2, stream, std::move(canvas));
  if (!result.ok()) {
    status_.Update(result.status());
  }
  return result;
}

// template <typename T_pipeline, typename T_compute>
// cv::Mat CudaStitchPano3<T_pipeline, T_compute>::make_n_channel_seam_image(const cv::Mat& seam_image, int n_channels)
// {
//   assert(seam_image.type() == CV_8UC1);
//   // 2) Find the maximum label N (so we know how many output channels to allocate):

//   // 3) Prepare a vector of single‐channel masks, one per label 0..N:
//   std::vector<cv::Mat> masks;
//   masks.reserve(n_channels);

//   for (int k = 0; k < n_channels; ++k) {
//     // (seam == k) produces a CV_8U mask with 255 where seam==k, else 0.
//     cv::Mat binMask = (seam_image == k);

//     // Convert from {0,255} → {0,1} by dividing by 255.
//     // (if you prefer CV_32F, use binMask.convertTo(binMask, CV_32F) / 255.f)
//     binMask /= 255;

//     // Now binMask is CV_8U with exactly 0 or 1.
//     masks.push_back(binMask);
//   }

//   // 4) Merge all single‐channel masks into one multi‐channel image:
//   //    This will create a CV_8UC(N+1) Mat of size same as `seam`.
//   cv::Mat oneHot;
//   cv::merge(masks, oneHot);

//   // oneHot.type() == CV_8UC{N+1}.  For example, if N=2, then CV_8UC3.
//   // At (y,x):
//   //   oneHot.at<Vec<uchar,3>>(y,x)[0] == 1 iff seam(y,x)==0
//   //   oneHot.at<Vec<uchar,3>>(y,x)[1] == 1 iff seam(y,x)==1
//   //   oneHot.at<Vec<uchar,3>>(y,x)[2] == 1 iff seam(y,x)==2
//   return oneHot;
// }

} // namespace cuda
} // namespace pano
} // namespace hm
