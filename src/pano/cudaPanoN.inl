#pragma once

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <type_traits>

#include "cupano/cuda/cudaMakeFull.h"
#include "cupano/pano/blendRoi.h"
#include "cupano/pano/featherMask.h"

namespace hm {
namespace pano {
namespace cuda {

namespace detailN {
inline float3 neg(const float3& f) {
  return make_float3(-f.x, -f.y, -f.z);
}

template <typename T>
inline constexpr int num_channels_v = sizeof(T) / sizeof(BaseScalar_t<T>);

} // namespace detailN

template <typename T_pipeline, typename T_compute>
CudaStitchPanoN<T_pipeline, T_compute>::CudaStitchPanoN(
    int batch_size,
    BlendSettings blend,
    const ControlMasksN& control_masks,
    bool minimize_blend,
    bool quiet,
    int max_output_width,
    bool compact_workspace)
    : blend_(blend), compact_workspace_(compact_workspace), minimize_blend_(minimize_blend && blend.is_soft()) {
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
    status_ = CudaStatus(cudaErrorFileNotFound, "Stitching masks (N-image) could not be loaded");
    return;
  }

  std::optional<ControlMasksN> scaled_control_masks;
  if (max_output_width > 0 && control_masks.canvas_width() > static_cast<size_t>(max_output_width)) {
    scaled_control_masks = control_masks;
    if (!scaled_control_masks->scale_to_max_output_width(max_output_width)) {
      status_ = CudaStatus(cudaErrorInvalidValue, "max_output_width removes one or more N-image seam classes");
      return;
    }
  }
  const ControlMasksN& masks = scaled_control_masks ? *scaled_control_masks : control_masks;

  const int n = static_cast<int>(masks.img_col.size());
  stitch_context_ =
      std::make_unique<StitchingContextN<T_pipeline, T_compute>>(batch_size, /*is_hard=*/blend.is_hard_seam());
  stitch_context_->n_images = n;
  stitch_context_->remap_x.resize(n);
  stitch_context_->remap_y.resize(n);

  const int canvas_w = static_cast<int>(masks.canvas_width());
  const int canvas_h = static_cast<int>(masks.canvas_height());
  if (!quiet) {
    std::cout << "Stitched (N-image) canvas size: " << canvas_w << " x " << canvas_h << std::endl;
  }

  // Canvas manager with N positions
  std::vector<cv::Point> positions;
  positions.reserve(n);
  for (int i = 0; i < n; ++i)
    positions.emplace_back(masks.positions[i].xpos, masks.positions[i].ypos);
  canvas_manager_ = std::make_unique<CanvasManagerN>(
      CanvasInfo{.width = canvas_w, .height = canvas_h, .positions = positions},
      /*minimize_blend=*/minimize_blend_,
      /*overlap_pad=*/blend_roi::scaled_overlap_padding(control_masks.canvas_width(), canvas_w));
  for (int i = 0; i < n; ++i)
    canvas_manager_->set_remap_size(i, masks.img_col[i].size());

  cv::Mat seam_index_padded = canvas_manager_->convertMaskMat(masks.whole_seam_mask_indexed);
  assert(!seam_index_padded.empty());
  seam_index_padded = seam_index_padded.clone();
  cv::Mat seam_index_for_roi = seam_index_padded;

  // The mask a lone-tap table is to be built from, where this stitcher gets one. It is built at
  // the end of this constructor.
  cv::Mat lone_tap_mask;

  // Seam mask setup
  if (stitch_context_->is_hard_seam()) {
    stitch_context_->cudaBlendHardSeam = std::make_unique<CudaMat<unsigned char>>(seam_index_padded);
  } else {
    // Soft seam mask as base scalars [H x W x N], optionally cropped to the blend ROI.
    //
    // Alpha mode resolves its weights here, on the full padded canvas. Distance transforms are
    // non-local, so building them from a cropped seam would invent a boundary at the crop edge;
    // the field is cropped afterwards instead. Resolving first also yields the radius the ROI
    // padding below has to cover.
    cv::Mat feather_weights_full;
    float feather_roi_radius_px = 0.0f;
    if (blend.mode == BlendMode::kAlpha) {
      feather::Params feather_params;
      feather_params.fraction = blend.feather_fraction;
      feather::Result feathered =
          feather::build_weights(seam_index_padded, masks.img_col, masks.img_row, positions, n, feather_params);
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

    cv::Mat seam_index_for_blend = seam_index_padded;
    if (minimize_blend_) {
      // The crossfade spans radius/2 either side of the seam, so the write ROI must cover it.
      const int feather_pad =
          blend.mode == BlendMode::kAlpha ? static_cast<int>(std::ceil(feather_roi_radius_px / 2.0f)) + 1 : 0;
      // Sized from the corrected labels, which is independent of the guard below rather than
      // subsumed by it: the guard only inspects pixels *outside* the ROI, so a coverage hole that
      // starts just inside it passes, and the seam the correction moves to that hole's edge then
      // feathers outside a ROI derived from the labels handed in.
      const blend_roi::Regions regions = blend_roi::select_regions(
          seam_index_for_roi, blend.roi_levels(), std::max(canvas_manager_->overlap_padding(), feather_pad));
      write_roi_canvas_ = regions.write;
      blend_roi_canvas_ = regions.blend;
      // Deliberately the original labels, not the corrected ones the field was built from: this
      // guards the hard baseline in cudaBlendHardSeam, which is built from the originals. A
      // corrected owner covers by construction, so checking those would only ever fail where no
      // camera covers at all, which disables the guard.
      if (blend_roi_canvas_.area() > 0 &&
          !blend_roi::hard_baseline_covers_soft_owners_outside_write(
              seam_index_padded, positions, masks.img_col, masks.img_row, write_roi_canvas_)) {
        write_roi_canvas_ = {};
        blend_roi_canvas_ = {};
      }
      if (blend_roi_canvas_.width > 0 && blend_roi_canvas_.height > 0) {
        seam_index_for_blend = seam_index_padded(blend_roi_canvas_);
        if (!feather_weights_full.empty()) {
          feather_weights_full = feather_weights_full(blend_roi_canvas_).clone();
        }
      } else {
        // No seam boundaries detected; leave blend/write ROIs empty so downstream processing follows
        // its standard soft-seam remap+blend behavior rather than a special fast path.
        blend_roi_canvas_ = {};
        write_roi_canvas_ = {};
        remap_rois_.assign(n, {});
      }

      if (blend_roi_canvas_.width > 0 && blend_roi_canvas_.height > 0) {
        remap_rois_.resize(n);
        for (int i = 0; i < n; ++i) {
          remap_rois_[i] =
              blend_roi::remap_roi(canvas_manager_->canvas_positions()[i], masks.img_col[i].size(), blend_roi_canvas_);
        }
      }
      // The hard baseline is rendered only under a blend that did minimize; one that fell back to
      // the whole canvas never reads the seam map or its table.
      if (minimizes_blend())
        stitch_context_->cudaBlendHardSeam = std::make_unique<CudaMat<unsigned char>>(seam_index_padded);
    }

    // Either a one-hot CV_8U partition or the CV_32F feathered field; both convert below.
    cv::Mat seam_weights =
        feather_weights_full.empty() ? ControlMasksN::split_to_channels(seam_index_for_blend, n) : feather_weights_full;
    cv::Mat seam_color_f;
#if GPU_HAS_BF16
    // Unconditional despite sitting in the soft-seam branch: a static_assert fires whenever the
    // constructor is instantiated, so this also rejects bf16 hard-seam stitchers, which would
    // otherwise be fine. Nothing instantiates bf16 today.
    // Every other scalar has its own OpenCV depth, but cudaPixelTypeToCvType maps bf16 onto the
    // CV_16F codes (cudaMat.cpp), so a bf16 mask would be written as IEEE half and read as bf16.
    static_assert(
        !std::is_same_v<BaseScalar_t<T_compute>, gpu_bfloat16>,
        "bfloat16 has no distinct OpenCV depth; the soft-seam mask would be written as IEEE half");
#endif
    // The blend kernels read this buffer as BaseScalar_t<T_compute>, so the mask must carry that
    // scalar depth. Converting to a fixed CV_32F made half pipelines reinterpret float bit patterns
    // as pairs of __half. Mirrors cudaPano.inl and cudaPano3.inl; convertTo takes only the depth
    // from rtype and keeps the source's channel count.
    seam_weights.convertTo(seam_color_f, cudaPixelTypeToCvType(CudaTypeToPixelType<BaseScalar_t<T_compute>>::value));

    const int blend_w = (minimize_blend_ && blend_roi_canvas_.width > 0) ? blend_roi_canvas_.width : canvas_w;
    const int blend_h = (minimize_blend_ && blend_roi_canvas_.height > 0) ? blend_roi_canvas_.height : canvas_h;

    BaseScalar_t<T_compute>* d_mask = nullptr;
    const size_t mask_bytes = seam_color_f.total() * seam_color_f.elemSize();
    // Checked rather than asserted, because asserts are compiled out of optimized builds and each
    // of these mismatches corrupts the blend silently rather than faulting.
    //
    // The dimensions matter most. BatchedBlendKernelN indexes the mask with the blend buffers'
    // stride, so a seam mask larger than the canvas - which ControlMasksN never validates and
    // CanvasManagerN::convertMaskMat only pads, never crops - reads the right number of bytes at
    // the wrong stride and silently picks the wrong contributor.
    if (seam_color_f.cols != blend_w || seam_color_f.rows != blend_h || seam_color_f.channels() != n ||
        seam_color_f.elemSize1() != sizeof(BaseScalar_t<T_compute>)) {
      status_ = CudaStatus(
          cudaErrorInvalidValue,
          "Soft-seam mask shape or scalar type does not match the blend buffers (expected " + std::to_string(blend_w) +
              "x" + std::to_string(blend_h) + "x" + std::to_string(n) + " of " +
              std::to_string(sizeof(BaseScalar_t<T_compute>)) + "-byte scalars, got " +
              std::to_string(seam_color_f.cols) + "x" + std::to_string(seam_color_f.rows) + "x" +
              std::to_string(seam_color_f.channels()) + " of " + std::to_string(seam_color_f.elemSize1()) + ")");
      return;
    }
    auto cuerr = hm::gpu::allocate_device_ready(reinterpret_cast<void**>(&d_mask), mask_bytes);
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }
    stitch_context_->cudaBlendSoftSeam.reset(d_mask);
    cuerr = cudaMemcpy(d_mask, seam_color_f.data, mask_bytes, cudaMemcpyHostToDevice);
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }
    // Any blend over the whole canvas reads the cameras through their remap maps, and takes this
    // table with it. A minimized one remaps first; one that was asked to minimize and found no
    // region to (minimizes_blend()) runs over the whole canvas like any other.
    if (kStitcherAlphaBlendRemaps<T_pipeline, T_compute> && !minimizes_blend())
      lone_tap_mask = seam_color_f;

    stitch_context_->cudaFull.resize(n);
    stitch_context_->cudaFull_raw.resize(n);
    for (int i = 0; i < n; ++i) {
      stitch_context_->cudaFull[i] = std::make_unique<CudaMat<T_compute>>(batch_size, blend_w, blend_h);
      stitch_context_->cudaFull_raw[i] = stitch_context_->cudaFull[i]->data_raw();
    }
    if (compact_workspace) {
      stitch_context_->cudaBlendOut =
          std::make_unique<CudaMat<T_compute>>(stitch_context_->cudaFull[0]->data(), batch_size, blend_w, blend_h);
    } else {
      stitch_context_->cudaBlendOut = std::make_unique<CudaMat<T_compute>>(batch_size, blend_w, blend_h);
    }

    if (blend.mode == BlendMode::kAlpha) {
      if (n < 2 || n > 8) {
        status_ = CudaStatus(cudaErrorInvalidValue, "Unsupported N for blend (supported 2..8)");
        return;
      }
      // Alpha mode is a single pass over level 0, so it needs no pyramid context at all - only a
      // device array of the (fixed) remap destinations. Uploading it here keeps the per-frame blend
      // free of host-to-device traffic.
      const BaseScalar_t<T_compute>** d_inputs = nullptr;
      const size_t inputs_bytes = static_cast<size_t>(n) * sizeof(const BaseScalar_t<T_compute>*);
      auto inputs_err = hm::gpu::allocate_device_ready(reinterpret_cast<void**>(&d_inputs), inputs_bytes);
      if (inputs_err != cudaSuccess) {
        status_ = CudaStatus(inputs_err);
        return;
      }
      stitch_context_->d_blend_inputs.reset(d_inputs);
      inputs_err = cudaMemcpy(d_inputs, stitch_context_->cudaFull_raw.data(), inputs_bytes, cudaMemcpyHostToDevice);
      if (inputs_err != cudaSuccess) {
        status_ = CudaStatus(inputs_err);
        return;
      }
    } else {
      // Create the blending context for this N once. A pyramid's levels are asked for further
      // down, ahead of the first blend that would otherwise allocate them.
      switch (n) {
        case 2:
          stitch_context_->laplacian_blend_context
              .template emplace<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 2>>(
                  blend_w, blend_h, blend.num_levels, batch_size, compact_workspace);
          break;
        case 3:
          stitch_context_->laplacian_blend_context
              .template emplace<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 3>>(
                  blend_w, blend_h, blend.num_levels, batch_size, compact_workspace);
          break;
        case 4:
          stitch_context_->laplacian_blend_context
              .template emplace<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 4>>(
                  blend_w, blend_h, blend.num_levels, batch_size, compact_workspace);
          break;
        case 5:
          stitch_context_->laplacian_blend_context
              .template emplace<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 5>>(
                  blend_w, blend_h, blend.num_levels, batch_size, compact_workspace);
          break;
        case 6:
          stitch_context_->laplacian_blend_context
              .template emplace<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 6>>(
                  blend_w, blend_h, blend.num_levels, batch_size, compact_workspace);
          break;
        case 7:
          stitch_context_->laplacian_blend_context
              .template emplace<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 7>>(
                  blend_w, blend_h, blend.num_levels, batch_size, compact_workspace);
          break;
        case 8:
          stitch_context_->laplacian_blend_context
              .template emplace<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, 8>>(
                  blend_w, blend_h, blend.num_levels, batch_size, compact_workspace);
          break;
        default:
          status_ = CudaStatus(cudaErrorInvalidValue, "Unsupported N for blend (supported 2..8)");
          return;
      }
    }
  }

  // Load remappers to device
  for (int i = 0; i < n; ++i) {
    stitch_context_->remap_x[i] = std::make_unique<CudaMat<uint16_t>>(masks.img_col[i]);
    stitch_context_->remap_y[i] = std::make_unique<CudaMat<uint16_t>>(masks.img_row[i]);
  }

  // Device-resident metadata for the fused hard-seam kernel (used when num_levels == 0).
  {
    std::vector<const uint16_t*> h_remap_x_ptrs(n, nullptr);
    std::vector<const uint16_t*> h_remap_y_ptrs(n, nullptr);
    std::vector<int2> h_offsets(n);
    std::vector<int2> h_sizes(n);
    for (int i = 0; i < n; ++i) {
      h_remap_x_ptrs[i] = stitch_context_->remap_x[i]->data();
      h_remap_y_ptrs[i] = stitch_context_->remap_y[i]->data();
      const auto& pos = canvas_manager_->canvas_positions()[i];
      h_offsets[i] = int2{pos.x, pos.y};
      h_sizes[i] = int2{stitch_context_->remap_x[i]->width(), stitch_context_->remap_x[i]->height()};
    }

    CudaSurface<T_pipeline>* d_inputs = nullptr;
    auto cuerr = hm::gpu::allocate_device_ready(
        reinterpret_cast<void**>(&d_inputs), static_cast<size_t>(n) * sizeof(CudaSurface<T_pipeline>));
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }
    stitch_context_->d_input_surfaces.reset(d_inputs);

    const uint16_t** d_remap_x = nullptr;
    cuerr = hm::gpu::allocate_device_ready(
        reinterpret_cast<void**>(&d_remap_x), static_cast<size_t>(n) * sizeof(uint16_t*));
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }
    stitch_context_->d_remap_x_ptrs.reset(d_remap_x);
    cuerr = cudaMemcpy(
        stitch_context_->d_remap_x_ptrs.get(),
        h_remap_x_ptrs.data(),
        static_cast<size_t>(n) * sizeof(uint16_t*),
        cudaMemcpyHostToDevice);
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }

    const uint16_t** d_remap_y = nullptr;
    cuerr = hm::gpu::allocate_device_ready(
        reinterpret_cast<void**>(&d_remap_y), static_cast<size_t>(n) * sizeof(uint16_t*));
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }
    stitch_context_->d_remap_y_ptrs.reset(d_remap_y);
    cuerr = cudaMemcpy(
        stitch_context_->d_remap_y_ptrs.get(),
        h_remap_y_ptrs.data(),
        static_cast<size_t>(n) * sizeof(uint16_t*),
        cudaMemcpyHostToDevice);
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }

    int2* d_offsets = nullptr;
    cuerr = hm::gpu::allocate_device_ready(reinterpret_cast<void**>(&d_offsets), static_cast<size_t>(n) * sizeof(int2));
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }
    stitch_context_->d_offsets.reset(d_offsets);
    cuerr = cudaMemcpy(
        stitch_context_->d_offsets.get(),
        h_offsets.data(),
        static_cast<size_t>(n) * sizeof(int2),
        cudaMemcpyHostToDevice);
    if (cuerr != cudaSuccess) {
      status_ = CudaStatus(cuerr);
      return;
    }

    if (stitch_context_->is_hard_seam() || minimize_blend_) {
      int2* d_sizes = nullptr;
      cuerr = hm::gpu::allocate_device_ready(reinterpret_cast<void**>(&d_sizes), static_cast<size_t>(n) * sizeof(int2));
      if (cuerr != cudaSuccess) {
        status_ = CudaStatus(cuerr);
        return;
      }
      stitch_context_->d_remap_sizes.reset(d_sizes);
      cuerr = cudaMemcpy(
          stitch_context_->d_remap_sizes.get(),
          h_sizes.data(),
          static_cast<size_t>(n) * sizeof(int2),
          cudaMemcpyHostToDevice);
      if (cuerr != cudaSuccess) {
        status_ = CudaStatus(cuerr);
        return;
      }
    }
  }

  // A pyramid's levels are asked for here and not at the first frame, so that they come before
  // the tap tables (allocate_levels_ahead()).
  std::visit(
      [](auto& context) {
        if constexpr (!std::is_same_v<std::decay_t<decltype(context)>, std::monostate>)
          allocate_levels_ahead(context, detailN::num_channels_v<T_compute>);
      },
      stitch_context_->laplacian_blend_context);

  // The lone-tap table is the last thing this constructor asks the device for, after the scratch
  // buffers, the remap maps and a pyramid's levels (upload_lone_taps()).
  if (!lone_tap_mask.empty()) {
    stitch_context_->cudaBlendLoneTaps = upload_lone_taps(
        lone_tap_mask,
        [n](const float* weights, size_t pixels) { return cudaLoneCameraMapN(weights, pixels, n); },
        masks.img_col,
        masks.img_row,
        canvas_manager_->canvas_positions());
    if (!stitch_context_->cudaBlendLoneTaps)
      note_missing_tap_table("CudaStitchPanoN", "lone-tap", lone_tap_mask.size(), quiet);
    if (compact_workspace && stitch_context_->cudaBlendLoneTaps) {
      for (int i = 1; i < n; ++i) {
        stitch_context_->cudaFull[i].reset();
        stitch_context_->cudaFull_raw[i] = nullptr;
      }
    }
  }

  // The hard-seam tap table, where this stitcher has a hard-seam map to render from and the map
  // is the canvas's size (hard_seam_taps_would_fit()): camera i owns the pixels labelled i. It is
  // the last thing this constructor asks the device for, after the seam map, the scratch buffers
  // of a blend that minimizes and the remap maps, whose allocations are not checked, after that
  // blend's mask and the device arrays, whose allocations are (upload_hard_seam_taps()), and
  // after the levels of its pyramid (allocate_levels_ahead()). That is the constructor's order:
  // a canvas process() allocates for a caller that hands it none is still asked for after the
  // table. No stitcher gets this table and the blend's: that one is for a blend of the whole
  // canvas, this one for a hard seam or under a blend that minimizes. In each of the three
  // stitchers the blend's is asked for first all the same.
  if constexpr (kHardSeamTapsInto<T_pipeline>) {
    if (stitch_context_->cudaBlendHardSeam) {
      std::vector<unsigned char> camera_labels(n);
      std::iota(camera_labels.begin(), camera_labels.end(), static_cast<unsigned char>(0));
      const bool fits = hard_seam_taps_would_fit(seam_index_padded, canvas_w, canvas_h);
      if (fits)
        stitch_context_->cudaHardSeamTaps = upload_hard_seam_taps(
            seam_index_padded, camera_labels, masks.img_col, masks.img_row, canvas_manager_->canvas_positions());
      // A stitcher of one camera, or of more than a tap can number, has no table to go without.
      if (!stitch_context_->cudaHardSeamTaps && n >= 2 && n <= kLoneTapCameraLimit)
        note_missing_tap_table("CudaStitchPanoN", "hard-seam tap", seam_index_padded.size(), quiet, fits);
    }
  }
  // Metadata uploads must also be ready for a first frame on a nonblocking stream.
  status_ = CudaStatus(cudaStreamSynchronize(cudaStream_t{}));
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatus CudaStitchPanoN<T_pipeline, T_compute>::remap_soft(
    const CudaMat<T_input>& input,
    const CudaMat<uint16_t>& map_x,
    const CudaMat<uint16_t>& map_y,
    CudaMat<T_compute>& dest_canvas,
    int dest_x,
    int dest_y,
    int batch_size,
    cudaStream_t stream) {
  const T_input default_pixel = T_input{};
  return batched_remap_kernel_ex_offset(
      input.surface(),
      dest_canvas.surface(),
      map_x.data(),
      map_y.data(),
      default_pixel,
      batch_size,
      map_x.width(),
      map_y.height(),
      dest_x,
      dest_y,
      /*no_unmapped_write=*/false,
      stream);
}

template <typename T_pipeline, typename T_compute>
CudaStatus CudaStitchPanoN<T_pipeline, T_compute>::blend_soft_dispatch(
    cudaStream_t stream,
    const cv::Point& blend_origin,
    BaseScalar_t<T_compute>* out,
    CudaMat<T_pipeline>* canvas) {
  const int n = stitch_context_->n_images;
  const int C = detailN::num_channels_v<T_compute>;
  auto d_mask = stitch_context_->cudaBlendSoftSeam.get();
  const int blend_width = stitch_context_->cudaBlendOut->width();
  const int blend_height = stitch_context_->cudaBlendOut->height();

  // A remap writes only inside its camera's grid and the rest of the buffer is kept clear, so the
  // pyramid has nothing to build out there; see imageExtents. The grid is the rectangle
  // remap_soft() launches over and the clear before it leaves alone: the x map's width and the y
  // map's height. A minimized blend's remap takes both from the x map, which is the same size.
  auto set_image_extents = [&](auto& ctx) {
    if (ctx.initialized)
      return;
    for (int i = 0; i < stitch_context_->n_images; ++i) {
      const auto& mx = *stitch_context_->remap_x[i];
      const auto& my = *stitch_context_->remap_y[i];
      ctx.imageExtents[i] =
          extent_of(cv::Rect(canvas_manager_->canvas_positions()[i] - blend_origin, cv::Size(mx.width(), my.height())));
    }
  };

#define BLEND_N_CASE(NVAL, CH)                                                                                      \
  do {                                                                                                              \
    if (blend_.mode == BlendMode::kAlpha) {                                                                         \
      if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {                                                      \
        if (canvas) {                                                                                               \
          return CudaStatus(                                                                                        \
              cudaBatchedAlphaBlendToCanvasN<BaseScalar_t<T_compute>, T_pipeline, float, NVAL, CH>(                 \
                  stitch_context_->d_blend_inputs.get(),                                                            \
                  d_mask,                                                                                           \
                  canvas->surface(),                                                                                \
                  blend_width,                                                                                      \
                  blend_height,                                                                                     \
                  stitch_context_->batch_size(),                                                                    \
                  stream));                                                                                         \
        }                                                                                                           \
      }                                                                                                             \
      return CudaStatus(                                                                                            \
          cudaBatchedAlphaBlendN<BaseScalar_t<T_compute>, float, NVAL, CH>(                                         \
              stitch_context_->d_blend_inputs.get(),                                                                \
              d_mask,                                                                                               \
              out,                                                                                                  \
              blend_width,                                                                                          \
              blend_height,                                                                                         \
              stitch_context_->batch_size(),                                                                        \
              stream));                                                                                             \
    }                                                                                                               \
    auto& ctx = std::get<CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, NVAL>>(                           \
        stitch_context_->laplacian_blend_context);                                                                  \
    set_image_extents(ctx);                                                                                         \
    if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {                                                        \
      if (canvas) {                                                                                                 \
        return CudaStatus(                                                                                          \
            cudaBatchedLaplacianBlendToCanvasN<BaseScalar_t<T_compute>, T_pipeline, float, NVAL, CH>(               \
                stitch_context_->cudaFull_raw, d_mask, canvas->surface(), ctx, stream, /*cacheMaskPyramid=*/true)); \
      }                                                                                                             \
    }                                                                                                               \
    return CudaStatus(                                                                                              \
        cudaBatchedLaplacianBlendWithContextN<BaseScalar_t<T_compute>, float, NVAL, CH>(                            \
            stitch_context_->cudaFull_raw, d_mask, out, ctx, stream, /*cacheMaskPyramid=*/true));                   \
  } while (0)

  if (C == 3) {
    switch (n) {
      case 2:
        BLEND_N_CASE(2, 3);
      case 3:
        BLEND_N_CASE(3, 3);
      case 4:
        BLEND_N_CASE(4, 3);
      case 5:
        BLEND_N_CASE(5, 3);
      case 6:
        BLEND_N_CASE(6, 3);
      case 7:
        BLEND_N_CASE(7, 3);
      case 8:
        BLEND_N_CASE(8, 3);
      default:
        return CudaStatus(cudaErrorInvalidValue, "Unsupported N for blend (3ch): supported 2..8");
    }
  }
  if (C == 4) {
    switch (n) {
      case 2:
        BLEND_N_CASE(2, 4);
      case 3:
        BLEND_N_CASE(3, 4);
      case 4:
        BLEND_N_CASE(4, 4);
      case 5:
        BLEND_N_CASE(5, 4);
      case 6:
        BLEND_N_CASE(6, 4);
      case 7:
        BLEND_N_CASE(7, 4);
      case 8:
        BLEND_N_CASE(8, 4);
      default:
        return CudaStatus(cudaErrorInvalidValue, "Unsupported N for blend (4ch): supported 2..8");
    }
  }

  return CudaStatus(cudaErrorInvalidValue, "Unsupported pixel channels (expect 3 or 4)");
#undef BLEND_N_CASE
}

template <typename T_pipeline, typename T_compute>
template <typename T_input, int N>
CudaStatus CudaStitchPanoN<T_pipeline, T_compute>::blend_alpha_remapped(
    const std::vector<const CudaMat<T_input>*>& inputs,
    CudaMat<T_pipeline>& canvas,
    cudaStream_t stream) {
  if constexpr (kAlphaBlendRemaps<T_input, T_compute>) {
    RemapSources<T_input, N> sources{};
    for (int i = 0; i < N; ++i) {
      const auto& mx = *stitch_context_->remap_x[i];
      const auto& my = *stitch_context_->remap_y[i];
      sources.image[i].src = inputs[i]->surface();
      sources.image[i].mapX = mx.data();
      sources.image[i].mapY = my.data();
      sources.image[i].offsetX = canvas_manager_->canvas_positions()[i].x;
      sources.image[i].offsetY = canvas_manager_->canvas_positions()[i].y;
      sources.image[i].remapW = mx.width();
      sources.image[i].remapH = mx.height();
      sources.image[i].outsideAlpha = 255;
    }
    using BlendContext = CudaBatchLaplacianBlendContextN<BaseScalar_t<T_compute>, N>;
    const bool pyramid = blend_.is_pyramid();
    BlendContext* const context =
        pyramid ? std::get_if<BlendContext>(&stitch_context_->laplacian_blend_context) : nullptr;
    if (pyramid && !context)
      return CudaStatus(cudaErrorInvalidValue, "No Laplacian blend context for this many cameras");
    if (context && !context->initialized) {
      // A camera is zero outside its remap grid, so its pyramid has nothing to build there.
      for (int i = 0; i < N; ++i) {
        const auto& mx = *stitch_context_->remap_x[i];
        context->imageExtents[i] =
            extent_of(cv::Rect(canvas_manager_->canvas_positions()[i], cv::Size(mx.width(), mx.height())));
      }
    }
    CudaMat<T_compute>& blended = *stitch_context_->cudaBlendOut;
    // A compact Laplacian of more than one level blends level 0 into cudaBlendOut, which is
    // cudaFull[0] there, wherever its result goes.
    const bool compact_pyramid = pyramid && compact_workspace_;
    if (blend_converts_to(canvas, blended)) {
      if constexpr (kBlendConvertsTo<T_pipeline, T_compute>) {
        if (pyramid) {
          if (compact_pyramid)
            stitch_context_->blend_wrote_scratch = true;
          return CudaStatus(
              cudaBatchedLaplacianBlendRemappedToCanvasN<T_input, T_compute, T_pipeline, N>(
                  sources,
                  stitch_context_->cudaBlendSoftSeam.get(),
                  stitch_context_->cudaBlendLoneTaps->data(),
                  blended.data_raw(),
                  canvas.surface(),
                  *context,
                  stream,
                  /*cacheMaskPyramid=*/true));
        }
        return CudaStatus(
            cudaBatchedAlphaBlendRemappedToCanvasN<T_input, T_compute, T_pipeline, N>(
                sources,
                stitch_context_->cudaBlendSoftSeam.get(),
                stitch_context_->cudaBlendLoneTaps->data(),
                canvas.surface(),
                blended.width(),
                blended.height(),
                stitch_context_->batch_size(),
                stream));
      }
    }
    BaseScalar_t<T_compute>* blend_out = blended.data_raw();
    bool canvas_is_output = false;
    if constexpr (std::is_same_v<T_pipeline, T_compute>) {
      if (is_flat_like(canvas, blended)) {
        blend_out = canvas.data_raw();
        canvas_is_output = true;
      }
    }
    // cudaBlendOut is cudaFull[0] in a compact workspace, and then a buffer the blend wrote.
    if (blend_out == stitch_context_->cudaFull[0]->data_raw() || compact_pyramid)
      stitch_context_->blend_wrote_scratch = true;
    const cudaError_t blend_error = pyramid ? cudaBatchedLaplacianBlendRemappedN<T_input, T_compute, N>(
                                                  sources,
                                                  stitch_context_->cudaBlendSoftSeam.get(),
                                                  stitch_context_->cudaBlendLoneTaps->data(),
                                                  blended.data_raw(),
                                                  blend_out,
                                                  *context,
                                                  stream,
                                                  /*cacheMaskPyramid=*/true)
                                            : cudaBatchedAlphaBlendRemappedN<T_input, T_compute, N>(
                                                  sources,
                                                  stitch_context_->cudaBlendSoftSeam.get(),
                                                  stitch_context_->cudaBlendLoneTaps->data(),
                                                  blend_out,
                                                  blended.width(),
                                                  blended.height(),
                                                  stitch_context_->batch_size(),
                                                  stream);
    // A borrowed canvas is a view of cudaBlendOut's memory, which the blend has just written. It
    // is returned as it is, as on the route that remaps first: there is nothing to copy.
    if (blend_error != cudaSuccess || canvas_is_output ||
        static_cast<const void*>(canvas.data_raw()) == blended.data_raw())
      return CudaStatus(blend_error);
    return CudaStatus(
        copy_roi_batched<T_compute, T_pipeline>(
            blended.surface(),
            blended.width(),
            blended.height(),
            0,
            0,
            canvas.surface(),
            0,
            0,
            stitch_context_->batch_size(),
            stream));
  } else {
    return CudaStatus(cudaErrorNotSupported, "This alpha blend does not remap these pixel types");
  }
}

template <typename T_pipeline, typename T_compute>
template <typename T_input>
CudaStatusOr<std::unique_ptr<CudaMat<T_pipeline>>> CudaStitchPanoN<T_pipeline, T_compute>::process(
    const std::vector<const CudaMat<T_input>*>& inputs,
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
      if ((compact_workspace_ || borrow_workspace_output) && !stitch_context_->is_hard_seam() && !minimizes_blend()) {
        canvas = std::make_unique<CudaMat<T_pipeline>>(
            stitch_context_->cudaBlendOut->data(), batch_size(), canvas_width(), canvas_height(), 1, stream);
      }
    }
    if (!canvas)
      canvas = std::make_unique<CudaMat<T_pipeline>>(batch_size(), canvas_width(), canvas_height(), 1, stream);
    if (!canvas->is_valid())
      return CudaStatus(cudaErrorMemoryAllocation, "Could not allocate panorama output");
  }
  if ((int)inputs.size() != stitch_context_->n_images)
    return CudaStatus(cudaErrorInvalidValue, "inputs size != N");
  for (auto* in : inputs) {
    if (!in || in->batch_size() != stitch_context_->batch_size())
      return CudaStatus(cudaErrorInvalidValue, "Mismatched batch sizes");
  }
  if (canvas->batch_size() != stitch_context_->batch_size())
    return CudaStatus(cudaErrorInvalidValue, "Canvas batch mismatch");

  const T_input default_pixel = T_input{};

  // The fused hard-seam remap over the whole canvas. No canvas clear: either kernel writes every
  // canvas pixel, black where the owning camera has no valid source.
  //
  // Which camera owns a pixel and where its maps put the pixel are the same every frame, so the
  // seam map's lone-tap table holds both, and the remap reads a tap and a frame pixel where it
  // would read the seam map, the camera's grid, two map entries and the pixel. That kernel takes
  // the frames by value; the one that goes by the seam map and the maps, which is the one for
  // frames too large for a tap to address and for a canvas that is not the table's size, reads
  // them from a device array uploaded every frame.
  const auto render_hard_seam = [&]() -> CudaStatus {
    std::vector<CudaSurface<T_input>> h_inputs(stitch_context_->n_images);
    for (int i = 0; i < stitch_context_->n_images; ++i) {
      h_inputs[i] = inputs[i]->surface();
    }
    if constexpr (kHardSeamTaps<T_input, T_pipeline>) {
      if (hard_seam_taps_fit(stitch_context_->cudaHardSeamTaps.get(), *canvas) &&
          hard_seam_taps_cover(h_inputs.data(), stitch_context_->n_images)) {
        return CudaStatus(
            batched_remap_hard_seam_taps<T_input, T_pipeline>(
                h_inputs.data(),
                stitch_context_->n_images,
                default_pixel,
                stitch_context_->cudaHardSeamTaps->data(),
                canvas->surface(),
                stitch_context_->batch_size(),
                stream));
      }
    }
    auto cuerr = cudaMemcpyAsync(
        reinterpret_cast<CudaSurface<T_input>*>(stitch_context_->d_input_surfaces.get()),
        h_inputs.data(),
        static_cast<size_t>(stitch_context_->n_images) * sizeof(CudaSurface<T_input>),
        cudaMemcpyHostToDevice,
        stream);
    if (cuerr != cudaSuccess)
      return CudaStatus(cuerr);

    return CudaStatus(
        batched_remap_hard_seam_kernel_n<T_input, T_pipeline>(
            reinterpret_cast<CudaSurface<T_input>*>(stitch_context_->d_input_surfaces.get()),
            stitch_context_->d_remap_x_ptrs.get(),
            stitch_context_->d_remap_y_ptrs.get(),
            stitch_context_->d_offsets.get(),
            stitch_context_->d_remap_sizes.get(),
            stitch_context_->n_images,
            stitch_context_->cudaBlendHardSeam->data(),
            canvas->surface(),
            stitch_context_->batch_size(),
            stream));
  };

  if (stitch_context_->is_hard_seam()) {
    CUDA_RETURN_IF_ERROR(render_hard_seam());
    return std::move(canvas);
  }

  const bool use_minimized_blend = minimize_blend_ && blend_roi_canvas_.width > 0 && blend_roi_canvas_.height > 0 &&
      write_roi_canvas_.width > 0 && write_roi_canvas_.height > 0;
  if (use_minimized_blend) {
    if (!stitch_context_->cudaBlendHardSeam) {
      return CudaStatus(cudaErrorInvalidValue, "minimize_blend requested but hard seam mask was not initialized");
    }

    // No canvas clear: the hard-seam baseline below writes every canvas pixel, black where the
    // owning camera has no valid source.
    //
    // The minimized soft-seam path remaps only intersections into these reusable buffers. Their
    // intersections are fixed by the control maps, so outside them the first clear still holds;
    // see scratch_needs_clear. The blend writes cudaBlendOut, which aliases cudaFull[0] only in a
    // compact workspace - and that is the one buffer blend_wrote_scratch has cleared again. The
    // remap stores to every pixel of its intersection, so the clear only has to cover the rest.
    const bool clear_all_scratch = stitch_context_->scratch_needs_clear;
    const bool clear_blend_destination = stitch_context_->blend_wrote_scratch;

    // First fill the entire canvas using a fused hard-seam remap. This gives a correct baseline outside the
    // soft seam ROI at much lower cost than remapping N full-frame buffers.
    CUDA_RETURN_IF_ERROR(render_hard_seam());
    cudaError_t cuerr = cudaSuccess;

    // Remap only each image's intersection with the blend ROI into the compute buffers.
    for (int i = 0; i < stitch_context_->n_images; ++i) {
      const auto& mx = *stitch_context_->remap_x[i];
      const auto& my = *stitch_context_->remap_y[i];
      assert(static_cast<int>(remap_rois_.size()) == stitch_context_->n_images);
      const blend_roi::RemapRoi& ri = remap_rois_[i];

      if (clear_all_scratch || (i == 0 && clear_blend_destination)) {
        cuerr = stitch_context_->cudaFull[i]->clear_outside(blend_roi::remap_footprint(ri), stream);
        if (cuerr != cudaSuccess)
          return CudaStatus(cuerr);
      }
      cuerr = batched_remap_kernel_ex_offset_roi(
          inputs[i]->surface(),
          stitch_context_->cudaFull[i]->surface(),
          mx.data(),
          my.data(),
          default_pixel,
          stitch_context_->batch_size(),
          mx.width(),
          mx.height(),
          ri.offset_x,
          ri.offset_y,
          ri.roi.x,
          ri.roi.y,
          ri.roi.width,
          ri.roi.height,
          /*no_unmapped_write=*/false,
          stream);
      if (cuerr != cudaSuccess)
        return CudaStatus(cuerr);
    }
    stitch_context_->scratch_needs_clear = false;
    stitch_context_->blend_wrote_scratch = compact_workspace_;

    {
      CudaStatus s = blend_soft_dispatch(stream, blend_roi_canvas_.tl(), stitch_context_->cudaBlendOut->data_raw());
      if (!s.ok())
        return s;
    }

    {
      const int src_x = write_roi_canvas_.x - blend_roi_canvas_.x;
      const int src_y = write_roi_canvas_.y - blend_roi_canvas_.y;
      cuerr = copy_roi_batched<T_compute, T_pipeline>(
          stitch_context_->cudaBlendOut->surface(),
          /*regionWidth=*/write_roi_canvas_.width,
          /*regionHeight=*/write_roi_canvas_.height,
          /*srcROI_x=*/src_x,
          /*srcROI_y=*/src_y,
          canvas->surface(),
          /*offsetX=*/write_roi_canvas_.x,
          /*offsetY=*/write_roi_canvas_.y,
          stitch_context_->batch_size(),
          stream);
      if (cuerr != cudaSuccess)
        return CudaStatus(cuerr);
    }

    return std::move(canvas);
  }

  if constexpr (kAlphaBlendRemaps<T_input, T_compute>) {
    if (stitch_context_->cudaBlendLoneTaps) {
      CudaStatus s;
      switch (stitch_context_->n_images) {
        case 2:
          s = blend_alpha_remapped<T_input, 2>(inputs, *canvas, stream);
          break;
        case 3:
          s = blend_alpha_remapped<T_input, 3>(inputs, *canvas, stream);
          break;
        case 4:
          s = blend_alpha_remapped<T_input, 4>(inputs, *canvas, stream);
          break;
        case 5:
          s = blend_alpha_remapped<T_input, 5>(inputs, *canvas, stream);
          break;
        case 6:
          s = blend_alpha_remapped<T_input, 6>(inputs, *canvas, stream);
          break;
        case 7:
          s = blend_alpha_remapped<T_input, 7>(inputs, *canvas, stream);
          break;
        case 8:
          s = blend_alpha_remapped<T_input, 8>(inputs, *canvas, stream);
          break;
        default:
          s = CudaStatus(cudaErrorInvalidValue, "Unsupported N for blend: supported 2..8");
          break;
      }
      if (!s.ok())
        return s;
      return std::move(canvas);
    }
  }

  bool restored = false;
  for (int i = 1; i < stitch_context_->n_images; ++i) {
    CUDA_RETURN_IF_ERROR(ensure_remap_scratch(stitch_context_->cudaFull[i], *stitch_context_->cudaFull[0], restored));
    stitch_context_->cudaFull_raw[i] = stitch_context_->cudaFull[i]->data_raw();
  }
  if (restored) {
    stitch_context_->scratch_needs_clear = true;
    stitch_context_->blend_inputs_need_upload = true;
  }
  if (stitch_context_->blend_inputs_need_upload && stitch_context_->d_blend_inputs) {
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        stitch_context_->d_blend_inputs.get(),
        stitch_context_->cudaFull_raw.data(),
        stitch_context_->cudaFull_raw.size() * sizeof(const BaseScalar_t<T_compute>*),
        cudaMemcpyHostToDevice,
        stream));
    stitch_context_->blend_inputs_need_upload = false;
  }

  // Soft seam: remap each input into its own full canvas buffer, then N-way blend.
  // Remap only touches each input's projected footprint, and that footprint is fixed by the
  // control maps, so outside it the first clear still holds; see scratch_needs_clear. It stores
  // to every pixel of that footprint, so the clear only has to cover the rest. cudaFull[0] is
  // cleared again after a frame whose blend wrote it; see blend_wrote_scratch.
  for (int i = 0; i < stitch_context_->n_images; ++i) {
    const auto& mx = *stitch_context_->remap_x[i];
    const auto& my = *stitch_context_->remap_y[i];
    int dx = canvas_manager_->canvas_positions()[i].x;
    int dy = canvas_manager_->canvas_positions()[i].y;
    if (stitch_context_->scratch_needs_clear || (i == 0 && stitch_context_->blend_wrote_scratch)) {
      // The rectangle remap_soft() launches over: the x map's width and the y map's height.
      auto cuerr = stitch_context_->cudaFull[i]->clear_outside(cv::Rect(dx, dy, mx.width(), my.height()), stream);
      if (cuerr != cudaSuccess)
        return CudaStatus(cuerr);
    }
    CudaStatus s =
        remap_soft(*inputs[i], mx, my, *stitch_context_->cudaFull[i], dx, dy, stitch_context_->batch_size(), stream);
    if (!s.ok())
      return s;
  }
  stitch_context_->scratch_needs_clear = false;

  // The blend writes cudaBlendOut, and the result is then copied to the canvas - unless the
  // canvas can take it as it comes, in which case the blend writes the canvas and there is
  // nothing to copy. A canvas borrowed from the workspace is cudaBlendOut to begin with.
  //
  // An 8-bit canvas over floating-point compute can take it too when it is the size of the
  // workspace: the blend's last kernel then converts each pixel as it stores it, which is all
  // the copy would have done; see blend_converts_to().
  const bool blend_to_canvas = is_flat_like(*canvas, *stitch_context_->cudaBlendOut);
  const bool convert_to_canvas = blend_converts_to(*canvas, *stitch_context_->cudaBlendOut);
  BaseScalar_t<T_compute>* blend_out = stitch_context_->cudaBlendOut->data_raw();
  if constexpr (std::is_same_v<T_pipeline, T_compute>) {
    if (blend_to_canvas)
      blend_out = canvas->data_raw();
  }
  // A compact Laplacian blend also runs in place over cudaFull[0] and its pyramid, wherever its
  // result goes. With one level there is no pyramid: the blend reads cudaFull[0] and writes the
  // output, and that is all.
  stitch_context_->blend_wrote_scratch =
      (!convert_to_canvas && blend_out == stitch_context_->cudaFull[0]->data_raw()) ||
      (compact_workspace_ && blend_.is_pyramid());
  {
    CudaStatus s = blend_soft_dispatch(stream, cv::Point(0, 0), blend_out, convert_to_canvas ? canvas.get() : nullptr);
    if (!s.ok())
      return s;
  }

  // A borrowed canvas is a view of cudaBlendOut's memory, which the blend has just written. It is
  // returned as it is: there is nothing to copy.
  if (blend_to_canvas || convert_to_canvas ||
      static_cast<const void*>(canvas->data_raw()) == stitch_context_->cudaBlendOut->data_raw())
    return std::move(canvas);
  {
    auto cuerr = copy_roi_batched<T_compute, T_pipeline>(
        stitch_context_->cudaBlendOut->surface(),
        /*regionWidth=*/stitch_context_->cudaBlendOut->width(),
        /*regionHeight=*/stitch_context_->cudaBlendOut->height(),
        /*srcROI_x=*/0,
        /*srcROI_y=*/0,
        canvas->surface(),
        /*offsetX=*/0,
        /*offsetY=*/0,
        stitch_context_->batch_size(),
        stream);
    if (cuerr != cudaSuccess)
      return CudaStatus(cuerr);
  }

  return std::move(canvas);
}

} // namespace cuda
} // namespace pano
} // namespace hm
