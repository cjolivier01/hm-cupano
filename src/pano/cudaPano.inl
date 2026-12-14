#pragma once

#include <opencv2/imgproc.hpp>
#include "cupano/cuda/cudaMakeFull.h"
#include "cupano/cuda/cudaRemap.h"
#include "cupano/cuda/cudaTypes.h"
#include "cupano/pano/cudaPano.h"
#include "cupano/pano/featherMask.h"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <type_traits>

namespace hm {
namespace pano {
namespace cuda {

namespace detail2 {
// The label each camera owns in the two-camera seam map: image 1's pixels are 1, image 2's are 0.
inline constexpr std::array<unsigned char, 2> kSeamLabels = {1, 0};
} // namespace detail2

template <typename T_pipeline, typename T_compute>
CudaStitchPano<T_pipeline, T_compute>::CudaStitchPano(
    int batch_size,
    BlendSettings blend,
    const ControlMasks& control_masks,
    bool quiet,
    bool minimize_blend,
    int max_output_width,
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
    status_ = CudaStatus(cudaErrorFileNotFound, "Stitching masks were not able to be loaded");
    return;
  }
  const size_t original_canvas_width = control_masks.canvas_width();
  std::optional<ControlMasks> scaled_control_masks;
  if (max_output_width > 0 && original_canvas_width > static_cast<size_t>(max_output_width)) {
    scaled_control_masks = control_masks;
    if (!scaled_control_masks->scale_to_max_output_width(max_output_width)) {
      status_ = CudaStatus(cudaErrorInvalidValue, "Stitching masks lost a seam class while applying max_output_width");
      return;
    }
  }
  const ControlMasks& masks = scaled_control_masks ? *scaled_control_masks : control_masks;
  stitch_context_ = std::make_unique<StitchingContext<T_pipeline, T_compute>>(
      /*batch_size=*/batch_size, /*blend=*/blend, /*compact_workspace=*/compact_workspace);
  assert(!masks.positions.empty());
  // Compute canvas size
  const int canvas_width = masks.canvas_width();
  const int canvas_height = masks.canvas_height();

  if (!quiet) {
    std::cout << "Stitched canvas size: " << canvas_width << " x " << canvas_height << std::endl;
  }
  //
  // CanvasManager
  //
  canvas_manager_ = std::make_unique<CanvasManager>(
      CanvasInfo{
          .width = canvas_width,
          .height = canvas_height,
          .positions =
              {cv::Point(masks.positions[0].xpos, masks.positions[0].ypos),
               cv::Point(masks.positions[1].xpos, masks.positions[1].ypos)}},
      /*minimize_blend=*/false,
      /*overlap_pad=*/blend_roi::scaled_overlap_padding(original_canvas_width, canvas_width));

  canvas_manager_->_remapper_1.width = masks.img1_col.cols;
  canvas_manager_->_remapper_1.height = masks.img1_col.rows;
  canvas_manager_->_remapper_2.width = masks.img2_col.cols;
  canvas_manager_->_remapper_2.height = masks.img2_col.rows;

  canvas_manager_->updateMinimizeBlend(masks.img1_col.size(), masks.img2_col.size());

  cv::Mat full_seam = canvas_manager_->convertMaskMat(masks.whole_seam_mask_image);
  assert(!full_seam.empty());
  full_seam = full_seam.clone();
  cv::Mat blend_seam = full_seam;

  // Two-image seam labels double as blend weights: label 1 owns image 1, label 0 owns image 2, and
  // the kernel computes m*image1 + (1-m)*image2. Order the feather inputs to match, so channel 1 is
  // image 1's weight.
  const std::vector<cv::Point> label_positions = {
      canvas_manager_->canvas_positions()[1], canvas_manager_->canvas_positions()[0]};
  const std::vector<cv::Mat> label_remap_x = {masks.img2_col, masks.img1_col};
  const std::vector<cv::Mat> label_remap_y = {masks.img2_row, masks.img1_row};

  // Alpha mode resolves its weights here, on the full canvas: distance transforms are non-local, so
  // building them from a cropped seam would invent a boundary at the crop edge. Resolving first
  // also yields the radius the ROI padding below has to cover.
  cv::Mat feather_weight_full;
  float feather_roi_radius_px = 0.0f;
  cv::Mat seam_index_for_roi = full_seam;
  if (blend.mode == BlendMode::kAlpha) {
    feather::Params feather_params;
    feather_params.fraction = blend.feather_fraction;
    feather::Result feathered =
        feather::build_weights(full_seam, label_remap_x, label_remap_y, label_positions, 2, feather_params);
    if (!feathered.error.empty()) {
      status_ = CudaStatus(cudaErrorInvalidValue, feathered.error);
      return;
    }
    cv::extractChannel(feathered.weights, feather_weight_full, 1);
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
    // The crossfade spans radius/2 either side of the seam, so the write ROI must cover it. Zero
    // outside alpha mode, so a Laplacian caller's ROI is byte for byte what it was.
    const int feather_pad =
        blend.mode == BlendMode::kAlpha ? static_cast<int>(std::ceil(feather_roi_radius_px / 2.0f)) + 1 : 0;
    const blend_roi::Regions regions = blend_roi::select_regions(
        seam_index_for_roi, blend.roi_levels(), std::max(canvas_manager_->overlap_padding(), feather_pad));
    write_roi_canvas_ = regions.write;
    blend_roi_canvas_ = regions.blend;

    // Deliberately the original labels, not the corrected ones the field was built from: this
    // guards the hard baseline in cudaBlendHardSeam, which is built from the originals. A
    // corrected owner covers by construction, so checking those would only ever fail where no
    // camera covers at all, which disables the guard.
    if (minimizes_blend() &&
        !blend_roi::hard_baseline_covers_soft_owners_outside_write(
            full_seam, label_positions, label_remap_x, label_remap_y, write_roi_canvas_)) {
      write_roi_canvas_ = {};
      blend_roi_canvas_ = {};
    }

    if (minimizes_blend()) {
      stitch_context_->cudaBlendHardSeam = std::make_unique<CudaMat<unsigned char>>(full_seam);
      blend_seam = full_seam(blend_roi_canvas_).clone();
      if (!feather_weight_full.empty()) {
        feather_weight_full = feather_weight_full(blend_roi_canvas_).clone();
      }
      remap_rois_[0] =
          blend_roi::remap_roi(canvas_manager_->canvas_positions()[0], masks.img1_col.size(), blend_roi_canvas_);
      remap_rois_[1] =
          blend_roi::remap_roi(canvas_manager_->canvas_positions()[1], masks.img2_col.size(), blend_roi_canvas_);
      stitch_context_->minimizes_blend = true;
      stitch_context_->blend_roi_canvas = blend_roi_canvas_;
      stitch_context_->write_roi_canvas = write_roi_canvas_;
      stitch_context_->remap_rois = remap_rois_;
    }
  }

  assert(masks.img1_col.type() == CV_16U);
  stitch_context_->remap_1_x = std::make_unique<CudaMat<uint16_t>>(masks.img1_col);
  stitch_context_->remap_1_y = std::make_unique<CudaMat<uint16_t>>(masks.img1_row);

  stitch_context_->remap_2_x = std::make_unique<CudaMat<uint16_t>>(masks.img2_col);
  stitch_context_->remap_2_y = std::make_unique<CudaMat<uint16_t>>(masks.img2_row);

  if (!stitch_context_->is_hard_seam()) {
#if GPU_HAS_BF16
    // Every other scalar has its own OpenCV depth, but cudaPixelTypeToCvType maps bf16 onto the
    // CV_16F codes (cudaMat.cpp), so a bf16 mask would be written as IEEE half and read as bf16.
    static_assert(
        !std::is_same_v<BaseScalar_t<T_compute>, gpu_bfloat16>,
        "bfloat16 has no distinct OpenCV depth; the soft-seam mask would be written as IEEE half");
#endif
    if (!feather_weight_full.empty()) {
      blend_seam = feather_weight_full;
    }
    blend_seam.convertTo(blend_seam, cudaPixelTypeToCvType(CudaTypeToPixelType<T_compute>::value));
    stitch_context_->cudaFull1 =
        std::make_unique<CudaMat<T_compute>>(stitch_context_->batch_size(), blend_seam.cols, blend_seam.rows);
    stitch_context_->cudaFull2 =
        std::make_unique<CudaMat<T_compute>>(stitch_context_->batch_size(), blend_seam.cols, blend_seam.rows);

    stitch_context_->cudaBlendSoftSeam = std::make_unique<CudaMat<T_compute>>(blend_seam);
    // Alpha mode is a single pass over level 0 and needs no pyramid context. A pyramid's levels
    // are asked for here and not at the first frame, so that they come before the tap tables
    // (allocate_levels_ahead()).
    if (blend.mode == BlendMode::kLaplacian) {
      stitch_context_->laplacian_blend_context =
          std::make_unique<CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>>(
              stitch_context_->cudaBlendSoftSeam->width(),
              stitch_context_->cudaBlendSoftSeam->height(),
              blend.num_levels,
              /*batch_size=*/stitch_context_->batch_size(),
              /*reuse_inputs=*/compact_workspace);
      allocate_levels_ahead(*stitch_context_->laplacian_blend_context, stitch_context_->cudaFull1->channels());
    }
    // Any blend over the whole canvas reads the cameras through their remap maps, and takes this
    // table with it. A minimized one remaps first. The table is the last thing this constructor
    // asks the device for (upload_lone_taps()), after the pyramid's levels above.
    if (kStitcherAlphaBlendRemaps<T_pipeline, T_compute> && !stitch_context_->minimizes_blend) {
      stitch_context_->cudaBlendLoneTaps = upload_lone_taps(
          blend_seam,
          cudaLoneCameraMap,
          {masks.img1_col, masks.img2_col},
          {masks.img1_row, masks.img2_row},
          canvas_manager_->canvas_positions());
      if (!stitch_context_->cudaBlendLoneTaps)
        note_missing_tap_table("CudaStitchPano", "lone-tap", blend_seam.size(), quiet);
      // The gathered blend reads camera frames directly. Keep its output scratch,
      // but release the second remap image before the rest of the pipeline starts.
      if (compact_workspace && stitch_context_->cudaBlendLoneTaps)
        stitch_context_->cudaFull2.reset();
    }
  } else {
    assert(full_seam.type() == CV_8U);
    stitch_context_->cudaBlendHardSeam = std::make_unique<CudaMat<unsigned char>>(full_seam);
  }

  // The hard-seam tap table, where this stitcher has a hard-seam map to render from and the map
  // is the canvas's size (hard_seam_taps_would_fit()). It is the last thing this constructor asks
  // the device for, after the seam map, the scratch buffers and mask of a blend that minimizes
  // and the remap maps, none of whose allocations is checked (upload_hard_seam_taps()), and after
  // the levels of that blend's pyramid (allocate_levels_ahead()). That is the constructor's
  // order: a canvas process() allocates for a caller that hands it none is still asked for after
  // the table, and so is what dump_soft_blend_pyramid() allocates: the pyramids it rebuilds and,
  // where it is handed frames, a canvas and a blend context of its own. No stitcher gets this
  // table and the blend's: that one is for a blend of the whole canvas, this one for a hard seam
  // or under a blend that minimizes. In each of the three stitchers the blend's is asked for
  // first all the same.
  if constexpr (kHardSeamTapsInto<T_pipeline>) {
    if (stitch_context_->cudaBlendHardSeam) {
      const bool fits = hard_seam_taps_would_fit(full_seam, canvas_width, canvas_height);
      if (fits)
        stitch_context_->cudaHardSeamTaps = upload_hard_seam_taps(
            full_seam,
            {detail2::kSeamLabels[0], detail2::kSeamLabels[1]},
            {masks.img1_col, masks.img2_col},
            {masks.img1_row, masks.img2_row},
            canvas_manager_->canvas_positions());
      if (!stitch_context_->cudaHardSeamTaps)
        note_missing_tap_table("CudaStitchPano", "hard-seam tap", full_seam.size(), quiet, fits);
    }
  }
}

namespace tmp {
template <typename T>
inline constexpr size_t num_channels() {
  static_assert(sizeof(T) / sizeof(BaseScalar_t<T>) != 1);
  return sizeof(T) / sizeof(BaseScalar_t<T>);
}

} // namespace tmp

namespace {

template <typename T_compute, typename T_scalar>
CudaStatus write_image_pyramid_level(
    const CudaBatchLaplacianBlendContext<T_scalar>& context,
    const std::vector<T_scalar*>& vec_d_ptrs,
    int level,
    const std::string& directory,
    const std::string& label) {
  if (!vec_d_ptrs.at(level)) {
    return CudaStatus::OkStatus();
  }
  const std::filesystem::path subdir = std::filesystem::path(directory) / label;
  std::error_code ec;
  std::filesystem::create_directories(subdir, ec);
  if (ec) {
    return CudaStatus(cudaErrorUnknown, "Unable to create directory " + subdir.string() + ": " + ec.message());
  }

  hm::CudaMat<T_compute> mat(
      reinterpret_cast<T_compute*>(vec_d_ptrs.at(level)),
      context.batchSize,
      context.widths.at(level),
      context.heights.at(level));
  for (int batch_item = 0; batch_item < context.batchSize; ++batch_item) {
    std::ostringstream filename;
    filename << "level_" << level << "_batch_" << batch_item << ".tiff";
    if (!cv::imwrite((subdir / filename.str()).string(), mat.download(batch_item))) {
      return CudaStatus(cudaErrorUnknown, "Unable to write " + (subdir / filename.str()).string());
    }
  }
  return CudaStatus::OkStatus();
}

template <typename T_scalar>
CudaStatus write_mask_pyramid_level(
    const CudaBatchLaplacianBlendContext<T_scalar>& context,
    const std::vector<T_scalar*>& vec_d_ptrs,
    int level,
    const std::string& directory,
    const std::string& label) {
  if (!vec_d_ptrs.at(level)) {
    return CudaStatus::OkStatus();
  }
  const std::filesystem::path subdir = std::filesystem::path(directory) / label;
  std::error_code ec;
  std::filesystem::create_directories(subdir, ec);
  if (ec) {
    return CudaStatus(cudaErrorUnknown, "Unable to create directory " + subdir.string() + ": " + ec.message());
  }

  hm::CudaMat<T_scalar> mat(vec_d_ptrs.at(level), 1, context.widths.at(level), context.heights.at(level));
  std::ostringstream filename;
  filename << "level_" << level << ".tiff";
  if (!cv::imwrite((subdir / filename.str()).string(), mat.download())) {
    return CudaStatus(cudaErrorUnknown, "Unable to write " + (subdir / filename.str()).string());
  }
  return CudaStatus::OkStatus();
}

} // namespace

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano<T_pipeline, T_compute>::process_impl(
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    StitchingContext<T_pipeline, T_compute>& stitch_context,
    const CanvasManager& canvas_manager,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas) {
  assert(canvas);
  assert(inputImage1.batch_size() == stitch_context.batch_size());
  assert(inputImage2.batch_size() == stitch_context.batch_size());
  assert(canvas->batch_size() == stitch_context.batch_size());

  const T_input default_pixel{};
  const std::array<const CudaMat<T_input>*, 2> inputs = {&inputImage1, &inputImage2};
  const std::array<const CudaMat<uint16_t>*, 2> remap_x = {
      stitch_context.remap_1_x.get(), stitch_context.remap_2_x.get()};
  const std::array<const CudaMat<uint16_t>*, 2> remap_y = {
      stitch_context.remap_1_y.get(), stitch_context.remap_2_y.get()};

  // No canvas clear: the fused hard-seam remap writes every canvas pixel, including the ones no
  // camera owns. Running it as one launch over the canvas rather than one per camera over that
  // camera's remap grid also visits fewer pixels in total, because the grids overlap.
  //
  // Which camera owns a pixel and where its maps put the pixel are the same every frame, so the
  // seam map's lone-tap table holds both, and the remap reads a tap and a frame pixel where it
  // would read the seam map, two map entries and the pixel. Frames too large for a tap to
  // address go by the seam map and the maps, and so does a canvas that is not the table's size.
  const auto render_hard_seam = [&]() -> CudaStatus {
    if constexpr (kHardSeamTaps<T_input, T_pipeline>) {
      const std::array<CudaSurface<T_input>, 2> frames = {inputs[0]->surface(), inputs[1]->surface()};
      if (hard_seam_taps_fit(stitch_context.cudaHardSeamTaps.get(), *canvas) &&
          hard_seam_taps_cover(frames.data(), 2)) {
        return CudaStatus(
            batched_remap_hard_seam_taps<T_input, T_pipeline>(
                frames.data(),
                2,
                default_pixel,
                stitch_context.cudaHardSeamTaps->data(),
                canvas->surface(),
                stitch_context.batch_size(),
                stream));
      }
    }
    std::array<HardSeamSource<T_input>, 2> sources{};
    for (size_t i = 0; i < inputs.size(); ++i) {
      sources[i].src = inputs[i]->surface();
      sources[i].mapX = remap_x[i]->data();
      sources[i].mapY = remap_y[i]->data();
      sources[i].offsetX = canvas_manager.canvas_positions()[i].x;
      sources[i].offsetY = canvas_manager.canvas_positions()[i].y;
      sources[i].remapW = remap_x[i]->width();
      sources[i].remapH = remap_x[i]->height();
      sources[i].label = detail2::kSeamLabels[i];
    }
    const cudaError_t cuerr = batched_remap_hard_seam_kernel_2<T_input, T_pipeline>(
        sources[0],
        sources[1],
        default_pixel,
        stitch_context.cudaBlendHardSeam->data(),
        canvas->surface(),
        stitch_context.batch_size(),
        stream);
    return CudaStatus(cuerr);
  };

  if (stitch_context.is_hard_seam()) {
    CUDA_RETURN_IF_ERROR(render_hard_seam());
    return std::move(canvas);
  }

  // A blend over the whole canvas reads each camera through its remap maps instead of remapping
  // it first, and neither remap buffer is written or read. Alpha, and a Laplacian of one level,
  // are then one kernel that reads a single camera at every pixel outside the seam band. A
  // Laplacian of more levels averages level 1 of its pyramids straight from the frames and takes
  // level 0 from them a pixel at a time. The lone-tap table is built for exactly those blends.
  // cudaFull1 serves as the result's staging buffer when the canvas cannot take it directly, and
  // as the buffer a compact Laplacian blends level 0 into; either way the blend wrote it.
  if constexpr (kAlphaBlendRemaps<T_input, T_compute>) {
    if (stitch_context.cudaBlendLoneTaps) {
      const bool pyramid = stitch_context.blend().is_pyramid();
      if (pyramid && !stitch_context.laplacian_blend_context->initialized) {
        // A camera is zero outside its remap grid, so its pyramid has nothing to build there.
        for (size_t i = 0; i < inputs.size(); ++i) {
          stitch_context.laplacian_blend_context->imageExtents[i] = extent_of(
              cv::Rect(canvas_manager.canvas_positions()[i], cv::Size(remap_x[i]->width(), remap_x[i]->height())));
        }
      }
      std::array<RemapSource<T_input>, 2> sources{};
      for (size_t i = 0; i < inputs.size(); ++i) {
        sources[i].src = inputs[i]->surface();
        sources[i].mapX = remap_x[i]->data();
        sources[i].mapY = remap_y[i]->data();
        sources[i].offsetX = canvas_manager.canvas_positions()[i].x;
        sources[i].offsetY = canvas_manager.canvas_positions()[i].y;
        sources[i].remapW = remap_x[i]->width();
        sources[i].remapH = remap_x[i]->height();
        sources[i].outsideAlpha = 255;
      }
      CudaMat<T_compute>& blended = *stitch_context.cudaFull1;
      const bool compact_pyramid = pyramid && stitch_context.compact_workspace;
      if (blend_converts_to(*canvas, blended)) {
        if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {
          if (pyramid) {
            if (compact_pyramid)
              stitch_context.blend_wrote_scratch = true;
            CUDA_RETURN_IF_ERROR((cudaBatchedLaplacianBlendRemappedToCanvas<T_input, T_compute, T_pipeline>(
                sources[0],
                sources[1],
                stitch_context.cudaBlendSoftSeam->data_raw(),
                stitch_context.cudaBlendLoneTaps->data(),
                blended.data_raw(),
                canvas->surface(),
                *stitch_context.laplacian_blend_context,
                stream)));
            return std::move(canvas);
          }
          CUDA_RETURN_IF_ERROR((cudaBatchedAlphaBlendRemappedToCanvas<T_input, T_compute, T_pipeline>(
              sources[0],
              sources[1],
              stitch_context.cudaBlendSoftSeam->data_raw(),
              stitch_context.cudaBlendLoneTaps->data(),
              canvas->surface(),
              blended.width(),
              blended.height(),
              stitch_context.batch_size(),
              stream)));
        }
        return std::move(canvas);
      }
      BaseScalar_t<T_compute>* blend_out = blended.data_raw();
      bool canvas_is_output = false;
      if constexpr (std::is_same_v<T_pipeline, T_compute>) {
        if (is_flat_like(*canvas, blended)) {
          blend_out = canvas->data_raw();
          canvas_is_output = true;
        }
      }
      if (blend_out == blended.data_raw() || compact_pyramid)
        stitch_context.blend_wrote_scratch = true;
      if (pyramid) {
        CUDA_RETURN_IF_ERROR((cudaBatchedLaplacianBlendRemapped<T_input, T_compute>(
            sources[0],
            sources[1],
            stitch_context.cudaBlendSoftSeam->data_raw(),
            stitch_context.cudaBlendLoneTaps->data(),
            blended.data_raw(),
            blend_out,
            *stitch_context.laplacian_blend_context,
            stream)));
      } else {
        CUDA_RETURN_IF_ERROR((cudaBatchedAlphaBlendRemapped<T_input, T_compute>(
            sources[0],
            sources[1],
            stitch_context.cudaBlendSoftSeam->data_raw(),
            stitch_context.cudaBlendLoneTaps->data(),
            blend_out,
            blended.width(),
            blended.height(),
            stitch_context.batch_size(),
            stream)));
      }
      // A borrowed canvas is a view of cudaFull1's memory, which the blend has just written. It is
      // returned as it is, as on the route that remaps first: there is nothing to copy.
      if (canvas_is_output || static_cast<const void*>(canvas->data_raw()) == blended.data_raw())
        return std::move(canvas);
      const CudaStatus copied = copy_roi_batched<T_compute, T_pipeline>(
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
      CUDA_RETURN_IF_ERROR(copied);
      return std::move(canvas);
    }
  }

  CUDA_RETURN_IF_ERROR(
      ensure_remap_scratch(stitch_context.cudaFull2, *stitch_context.cudaFull1, stitch_context.scratch_needs_clear));
  const std::array<CudaMat<T_compute>*, 2> full = {stitch_context.cudaFull1.get(), stitch_context.cudaFull2.get()};
  // Each remap below stores to every pixel of its footprint, so a buffer only has to be cleared
  // outside it. cudaFull1 doubles as the blend destination: a frame that blended into it rewrote
  // it end to end, and the next one has to clear it. cudaFull2 is only ever written by its own
  // remap, in a compact workspace too; see scratch_needs_clear.
  const bool clear_all_scratch = stitch_context.scratch_needs_clear;
  const bool clear_blend_destination = stitch_context.blend_wrote_scratch;
  const auto clear_stale = [&](size_t i, const cv::Rect& footprint) -> cudaError_t {
    const bool stale = clear_all_scratch || (i == 0 && clear_blend_destination);
    return stale ? full[i]->clear_outside(footprint, stream) : cudaSuccess;
  };
  if (stitch_context.minimizes_blend) {
    CUDA_RETURN_IF_ERROR(render_hard_seam());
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
      const cv::Rect footprint(
          canvas_manager.canvas_positions()[i], cv::Size(remap_x[i]->width(), remap_x[i]->height()));
      CUDA_RETURN_IF_ERROR(clear_stale(i, footprint));
      CUDA_RETURN_IF_ERROR(batched_remap_kernel_ex_offset(
          inputs[i]->surface(),
          full[i]->surface(),
          remap_x[i]->data(),
          remap_y[i]->data(),
          default_pixel,
          stitch_context.batch_size(),
          remap_x[i]->width(),
          remap_x[i]->height(),
          canvas_manager.canvas_positions()[i].x,
          canvas_manager.canvas_positions()[i].y,
          /*no_unmapped_write=*/false,
          stream));
    }
  }
  stitch_context.scratch_needs_clear = false;
  stitch_context.scratch_holds_dumped_frames = false;

  // The blend writes over image 1 in cudaFull1, and the result is then copied to the canvas -
  // unless the canvas can take it as it comes, in which case the blend writes the canvas and
  // there is nothing to copy. A canvas borrowed from the workspace is cudaFull1 to begin with.
  //
  // An 8-bit canvas over floating-point compute can take it too when it is the size of the
  // workspace: the blend's last kernel then converts each pixel as it stores it, which is all
  // the copy would have done; see blend_converts_to().
  //
  // A minimized blend never writes the canvas. Its workspace is the blend ROI, and a canvas of
  // just that size is one it could address, but the canvas holds the hard-seam baseline by now
  // and takes only the write ROI from the blend.
  CudaMat<T_compute>& blended = *stitch_context.cudaFull1;
  const bool blend_to_canvas = !stitch_context.minimizes_blend && is_flat_like(*canvas, blended);
  const bool convert_to_canvas = !stitch_context.minimizes_blend && blend_converts_to(*canvas, blended);
  BaseScalar_t<T_compute>* blend_out = blended.data_raw();
  if constexpr (std::is_same_v<T_pipeline, T_compute>) {
    if (blend_to_canvas)
      blend_out = canvas->data_raw();
  }
  // A compact Laplacian blend also runs in place over cudaFull1 and its pyramid, wherever its
  // result goes. With one level there is no pyramid: the blend reads cudaFull1 and writes the
  // output, and that is all.
  stitch_context.blend_wrote_scratch = (!convert_to_canvas && blend_out == blended.data_raw()) ||
      (stitch_context.compact_workspace && stitch_context.blend().is_pyramid());
  if (stitch_context.blend().mode == BlendMode::kAlpha) {
    if (convert_to_canvas) {
      if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {
        CUDA_RETURN_IF_ERROR((cudaBatchedAlphaBlendToCanvas<BaseScalar_t<T_compute>, T_pipeline>(
            stitch_context.cudaFull1->data_raw(),
            stitch_context.cudaFull2->data_raw(),
            stitch_context.cudaBlendSoftSeam->data_raw(),
            canvas->surface(),
            stitch_context.cudaFull1->width(),
            stitch_context.cudaFull1->height(),
            stitch_context.cudaFull2->channels(),
            stitch_context.batch_size(),
            stream)));
      }
      return std::move(canvas);
    }
    CUDA_RETURN_IF_ERROR(
        cudaBatchedAlphaBlend<BaseScalar_t<T_compute>>(
            stitch_context.cudaFull1->data_raw(),
            stitch_context.cudaFull2->data_raw(),
            stitch_context.cudaBlendSoftSeam->data_raw(),
            blend_out,
            stitch_context.cudaFull1->width(),
            stitch_context.cudaFull1->height(),
            stitch_context.cudaFull2->channels(),
            stitch_context.batch_size(),
            stream));
  } else {
    auto& blend_context = *stitch_context.laplacian_blend_context;
    if (!blend_context.initialized) {
      // A remap writes only inside its camera's grid and the rest of the buffer is kept clear, so
      // the pyramid has nothing to build out there; see imageExtents.
      const cv::Point origin = stitch_context.minimizes_blend ? stitch_context.blend_roi_canvas.tl() : cv::Point(0, 0);
      for (size_t i = 0; i < inputs.size(); ++i) {
        blend_context.imageExtents[i] = extent_of(
            cv::Rect(
                canvas_manager.canvas_positions()[i] - origin, cv::Size(remap_x[i]->width(), remap_x[i]->height())));
      }
    }
    if (convert_to_canvas) {
      if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {
        CUDA_RETURN_IF_ERROR((cudaBatchedLaplacianBlendToCanvas<BaseScalar_t<T_compute>, T_pipeline>(
            stitch_context.cudaFull1->data_raw(),
            stitch_context.cudaFull2->data_raw(),
            stitch_context.cudaBlendSoftSeam->data_raw(),
            canvas->surface(),
            blend_context,
            stitch_context.cudaFull2->channels(),
            stream)));
      }
      return std::move(canvas);
    }
    CUDA_RETURN_IF_ERROR(cudaBatchedLaplacianBlendWithContext(
        stitch_context.cudaFull1->data_raw(),
        stitch_context.cudaFull2->data_raw(),
        stitch_context.cudaBlendSoftSeam->data_raw(),
        blend_out,
        blend_context,
        stitch_context.cudaFull2->channels(),
        stream));
  }
  const cv::Rect write_roi = stitch_context.minimizes_blend
      ? stitch_context.write_roi_canvas
      : cv::Rect(0, 0, stitch_context.cudaFull1->width(), stitch_context.cudaFull1->height());
  const int src_x = stitch_context.minimizes_blend ? write_roi.x - stitch_context.blend_roi_canvas.x : 0;
  const int src_y = stitch_context.minimizes_blend ? write_roi.y - stitch_context.blend_roi_canvas.y : 0;
  // A borrowed canvas is a view of cudaFull1's memory, which the blend has just written. It is
  // returned as it is: there is nothing to copy.
  if (blend_to_canvas || static_cast<const void*>(canvas->data_raw()) == blended.data_raw())
    return std::move(canvas);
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
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano<T_pipeline, T_compute>::process_impl_current(
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas) {
  return process_impl(inputImage1, inputImage2, *stitch_context_, *canvas_manager_, stream, std::move(canvas));
}

namespace {

// Rebuilds the Laplacian pyramids of a context a frame went through and writes every level.
template <typename T_compute>
CudaStatus write_soft_blend_pyramid(
    CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>& context,
    const std::string& directory,
    cudaStream_t stream) {
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

  std::error_code ec;
  std::filesystem::create_directories(directory, ec);
  if (ec) {
    return CudaStatus(cudaErrorUnknown, "Unable to create directory " + directory + ": " + ec.message());
  }

  // The per-frame path fuses the Laplacian into the blend and never writes d_lap1/d_lap2, so
  // rebuild them from the Gaussian pyramid before dumping. Two caveats, both diagnostic-only:
  //
  //  - At level 0, d_gauss1[0] is cudaFull1, which the blend also used as its output unless it
  //    could write the canvas directly. lap1 and blend at level 0 are then rebuilt from the
  //    panorama, not from image 1.
  //  - The blend levels are rebuilt with FusedBatchedLaplacianBlendKernel. Where one image has
  //    all the weight it returns that image's Laplacian as it stands; BatchedBlendKernel, which
  //    the unfused path ran over the two Laplacians, returns sole_term() of it. So where that
  //    Laplacian is a negative zero the two differ in its sign. Nothing else differs.
  //
  // The Laplacian levels themselves run the same kernel on the same inputs as the unfused path.
  //
  // The buffers this allocates belong to the context and are freed with it, so a single dump
  // permanently gives back the memory the fusion reclaimed.
  CUDA_RETURN_IF_ERROR(cudaMaterializeLaplacianPyramids(context, tmp::num_channels<T_compute>(), stream));
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

  {
    std::ofstream metadata(std::filesystem::path(directory) / "metadata.txt");
    metadata << "num_levels=" << context.numLevels << "\n";
    metadata << "batch_size=" << context.batchSize << "\n";
    metadata << "channels=" << tmp::num_channels<T_compute>() << "\n";
    for (int level = 0; level < context.numLevels; ++level) {
      metadata << "level_" << level << "=" << context.widths.at(level) << "x" << context.heights.at(level) << "\n";
    }
  }

  for (int level = 0; level < context.numLevels; ++level) {
    CUDA_RETURN_IF_ERROR(write_image_pyramid_level<T_compute>(context, context.d_gauss1, level, directory, "gauss1"));
    CUDA_RETURN_IF_ERROR(write_image_pyramid_level<T_compute>(context, context.d_gauss2, level, directory, "gauss2"));
    CUDA_RETURN_IF_ERROR(write_mask_pyramid_level(context, context.d_maskPyr, level, directory, "mask"));
    CUDA_RETURN_IF_ERROR(write_image_pyramid_level<T_compute>(context, context.d_lap1, level, directory, "lap1"));
    CUDA_RETURN_IF_ERROR(write_image_pyramid_level<T_compute>(context, context.d_lap2, level, directory, "lap2"));
    CUDA_RETURN_IF_ERROR(write_image_pyramid_level<T_compute>(context, context.d_blend, level, directory, "blend"));
    CUDA_RETURN_IF_ERROR(
        write_image_pyramid_level<T_compute>(context, context.d_resonstruct, level, directory, "reconstruct"));
  }
  return CudaStatus::OkStatus();
}

} // namespace

template <typename T_pipeline, typename T_compute>
CudaStatus CudaStitchPano<T_pipeline, T_compute>::dump_soft_blend_pyramid(
    const std::string& directory,
    cudaStream_t stream) const {
  CUDA_RETURN_IF_ERROR(status_);
  if (!stitch_context_ || stitch_context_->is_hard_seam() || !stitch_context_->laplacian_blend_context) {
    return CudaStatus(cudaErrorInvalidValue, "Soft-blend pyramid is only available for Laplacian blending");
  }
  auto& context = *stitch_context_->laplacian_blend_context;
  if (context.reuseInputs)
    return CudaStatus(cudaErrorInvalidValue, "Intermediate pyramid dumps require non-reused scratch storage");
  // Level 0 of the pyramid is the pair of remapped frames. A blend that read the cameras through
  // their remap maps made neither, and nothing can be rebuilt without them.
  if (!context.initialized || !context.d_gauss1[0] || !context.d_gauss2[0]) {
    return CudaStatus(
        cudaErrorInvalidValue,
        "No pyramid to dump: no frame has been blended from remapped buffers, and a blend that reads the cameras "
        "through their remap maps never fills them. Pass the frames: dump_soft_blend_pyramid(image1, image2, "
        "directory, stream)");
  }
  // The dump that takes frames remapped its own over the last frame's, and blended them in a
  // context it has since freed: level 0 would be its frames and every other level the last
  // frame's.
  if (stitch_context_->scratch_holds_dumped_frames) {
    return CudaStatus(
        cudaErrorInvalidValue,
        "The remap buffers hold the frames of the last dump that was given frames, and the rest of the pyramid is "
        "the last processed frame's. Process a frame first, or pass the frames");
  }
  return write_soft_blend_pyramid<T_compute>(context, directory, stream);
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatus CudaStitchPano<T_pipeline, T_compute>::dump_soft_blend_pyramid(
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    const std::string& directory,
    cudaStream_t stream) {
  static_assert(
      std::is_same_v<T_input, T_pipeline> ||
          (std::is_same_v<T_input, Rgb10A2> && std::is_same_v<T_pipeline, half4> && std::is_same_v<T_compute, half4>),
      "Packed RGB10A2 inputs require half4 pipeline and compute types");
  CUDA_RETURN_IF_ERROR(status_);
  if (!stitch_context_ || stitch_context_->is_hard_seam() || !stitch_context_->laplacian_blend_context) {
    return CudaStatus(cudaErrorInvalidValue, "Soft-blend pyramid is only available for Laplacian blending");
  }
  StitchingContext<T_pipeline, T_compute>& stitch = *stitch_context_;
  if (stitch.laplacian_blend_context->reuseInputs)
    return CudaStatus(cudaErrorInvalidValue, "Intermediate pyramid dumps require non-reused scratch storage");

  // A canvas of the dump's own. Where the canvas can take the blend - the compute type, or
  // uchar4 over floating point - a full-canvas blend writes it directly, so cudaFull1 still holds
  // image 1 when the pyramid is rebuilt from it.
  auto canvas = std::make_unique<CudaMat<T_pipeline>>(batch_size(), canvas_width(), canvas_height(), 1, stream);
  if (!canvas->is_valid())
    return CudaStatus(cudaErrorMemoryAllocation, "Could not allocate panorama output");

  // Without its lone-tap table the stitcher remaps both frames and blends the buffers, which is
  // the route that leaves a whole pyramid behind. That frame gets a blend context of its own, the
  // shape of the stitcher's: a context is of the kind of the first frame it blends and allocates
  // its Laplacians on the first dump, and keeps both, and the stitcher's is to stay as it was.
  using BlendContext = CudaBatchLaplacianBlendContext<BaseScalar_t<T_compute>>;
  const BlendContext& own = *stitch.laplacian_blend_context;
  auto dump_context = std::make_unique<BlendContext>(own.imageWidth, own.imageHeight, own.numLevels, own.batchSize);

  // The stitcher's table and context while the dump has the stitcher, put back however this
  // returns, an exception out of the image writer included. Nothing the frame queued may still be
  // running when the dump's context goes, which is as this does.
  struct SetAside {
    StitchingContext<T_pipeline, T_compute>& stitch;
    cudaStream_t stream;
    std::unique_ptr<CudaMat<int>> lone_taps;
    std::unique_ptr<BlendContext> context;
    ~SetAside() {
      cudaStreamSynchronize(stream);
      stitch.laplacian_blend_context.swap(context);
      stitch.cudaBlendLoneTaps = std::move(lone_taps);
    }
  } set_aside{stitch, stream, std::move(stitch.cudaBlendLoneTaps), std::move(dump_context)};
  stitch.laplacian_blend_context.swap(set_aside.context);

  auto blended = process_impl_current(inputImage1, inputImage2, stream, std::move(canvas));
  // Its frames stay in the remap buffers, and the stitcher's own context never blended them.
  stitch.scratch_holds_dumped_frames = true;
  CUDA_RETURN_IF_ERROR(blended.status());
  return write_soft_blend_pyramid<T_compute>(*stitch.laplacian_blend_context, directory, stream);
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPano<T_pipeline, T_compute>::process(
    const CudaMat<T_input>& inputImage1,
    const CudaMat<T_input>& inputImage2,
    cudaStream_t stream,
    std::unique_ptr<CudaMat<T_pipeline>>&& canvas,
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
        // Borrowed output remains valid until the next process call or destruction of this stitcher.
        auto& scratch = *stitch_context_->cudaFull1;
        canvas = std::make_unique<CudaMat<T_pipeline>>(
            scratch.data(), batch_size(), canvas_width(), canvas_height(), 1, stream);
      }
    }
    if (!canvas)
      canvas = std::make_unique<CudaMat<T_pipeline>>(batch_size(), canvas_width(), canvas_height(), 1, stream);
    if (!canvas->is_valid())
      return CudaStatus(cudaErrorMemoryAllocation, "Could not allocate panorama output");
  }
  auto result = process_impl_current(inputImage1, inputImage2, stream, std::move(canvas));
  if (!result.ok()) {
    status_.Update(result.status());
  }
  return result;
}

} // namespace cuda
} // namespace pano
} // namespace hm
