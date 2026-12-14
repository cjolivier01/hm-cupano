// cudaPanoN_test.cpp

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "cupano/gpu/gpu_runtime.h"
#include "cupano/pano/blendMode.h"
#include "cupano/pano/controlMasksN.h"
#include "cupano/pano/cudaMat.h"
#include "cupano/pano/cudaPanoN.h"

using hm::CudaMat;
using hm::pano::ControlMasksN;
using hm::pano::SpatialTiff;

// ----------------------------------------------------------------------------
// Utility macro to check CUDA calls in tests and fail on error.
// ----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                                             \
  do {                                                                                               \
    cudaError_t err = (call);                                                                        \
    if (err != cudaSuccess) {                                                                        \
      FAIL() << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(err); \
    }                                                                                                \
  } while (0)

namespace {

// Whether a stitcher built a lone-tap table. A soft blend that has one reads the cameras through
// their remap maps, and one that has none remaps them first.
template <class Stitcher>
bool has_lone_taps(const Stitcher& stitcher) {
  struct Probe : Stitcher {
    static bool of(const Stitcher& s) {
      return (s.*(&Probe::stitch_context_))->cudaBlendLoneTaps != nullptr;
    }
  };
  return Probe::of(stitcher);
}

// Whether a stitcher has put its remap maps on the device. They go up together, so one tells.
template <class Stitcher>
bool has_remap_maps(const Stitcher& stitcher) {
  struct Probe : Stitcher {
    static bool of(const Stitcher& s) {
      return (s.*(&Probe::stitch_context_))->remap_x.front() != nullptr;
    }
  };
  return Probe::of(stitcher);
}

// Takes a stitcher's hard-seam tap table away and says whether it had one. With the table a hard
// seam reads a tap and a frame pixel. Without it the kernels that go by the seam map and the remap
// maps render the seam, as they do for frames and canvases the table does not serve.
template <class Stitcher>
bool drop_hard_seam_taps(Stitcher& stitcher) {
  struct Probe : Stitcher {
    static bool drop(Stitcher& s) {
      auto& taps = (s.*(&Probe::stitch_context_))->cudaHardSeamTaps;
      const bool had_one = taps != nullptr;
      taps.reset();
      return had_one;
    }
  };
  return Probe::drop(stitcher);
}

constexpr float kTol = 1e-4f;

// cudaMalloc hands back zeroed pages often enough that a canvas nothing wrote looks exactly like
// one the hard seam blacked out. The remap kernels owe every destination pixel a store now that
// the full-canvas memset is gone, so start from a value that is not black.
template <typename T>
std::unique_ptr<CudaMat<T>> make_stale_canvas(int width, int height, int batch = 1) {
  auto canvas = std::make_unique<CudaMat<T>>(batch, width, height);
  EXPECT_EQ(cudaMemset(canvas->data(), 0x5a, canvas->size()), cudaSuccess);
  return canvas;
}

cv::Mat make_identity_map_x(int w, int h) {
  cv::Mat mx(h, w, CV_16U);
  for (int y = 0; y < h; ++y) {
    uint16_t* row = mx.ptr<uint16_t>(y);
    for (int x = 0; x < w; ++x) {
      row[x] = static_cast<uint16_t>(x);
    }
  }
  return mx;
}

cv::Mat make_identity_map_y(int w, int h) {
  cv::Mat my(h, w, CV_16U);
  for (int y = 0; y < h; ++y) {
    uint16_t* row = my.ptr<uint16_t>(y);
    for (int x = 0; x < w; ++x) {
      row[x] = static_cast<uint16_t>(y);
    }
  }
  return my;
}

cv::Mat make_pattern_image_f4(int w, int h, int idx) {
  cv::Mat img(h, w, CV_32FC4);
  for (int y = 0; y < h; ++y) {
    cv::Vec4f* row = img.ptr<cv::Vec4f>(y);
    for (int x = 0; x < w; ++x) {
      const float base = static_cast<float>(idx * 50);
      row[x][0] = base + static_cast<float>(x % 17);
      row[x][1] = base + static_cast<float>(y % 19);
      row[x][2] = base + static_cast<float>((x + y) % 23);
      row[x][3] = 255.0f;
    }
  }
  return img;
}

float max_abs_diff(const cv::Mat& a, const cv::Mat& b, cv::Point* loc_out, int* ch_out) {
  if (loc_out) {
    *loc_out = {};
  }
  if (ch_out) {
    *ch_out = 0;
  }

  CV_Assert(a.size() == b.size());
  CV_Assert(a.type() == b.type());
  CV_Assert(a.type() == CV_32FC4);

  float max_d = 0.0f;
  for (int y = 0; y < a.rows; ++y) {
    const cv::Vec4f* ra = a.ptr<cv::Vec4f>(y);
    const cv::Vec4f* rb = b.ptr<cv::Vec4f>(y);
    for (int x = 0; x < a.cols; ++x) {
      for (int c = 0; c < 4; ++c) {
        const float d = std::abs(ra[x][c] - rb[x][c]);
        if (d > max_d) {
          max_d = d;
          if (loc_out) {
            *loc_out = cv::Point(x, y);
          }
          if (ch_out) {
            *ch_out = c;
          }
        }
      }
    }
  }
  return max_d;
}

void expect_mats_near(const cv::Mat& a, const cv::Mat& b, float tol) {
  ASSERT_EQ(a.size(), b.size());
  ASSERT_EQ(a.type(), b.type());
  cv::Point loc;
  int ch = 0;
  const float d = max_abs_diff(a, b, &loc, &ch);
  EXPECT_LE(d, tol) << "Max abs diff " << d << " at (" << loc.x << "," << loc.y << ") ch " << ch;
}

// memcmp alone reports a meaningless difference value; locate the first differing pixel instead.
// Also pins the shapes so an empty download cannot pass vacuously.
void expect_bytes_equal(const cv::Mat& a, const cv::Mat& b, int width, int height, const char* what) {
  ASSERT_EQ(a.cols, width);
  ASSERT_EQ(a.rows, height);
  ASSERT_EQ(a.size(), b.size());
  ASSERT_EQ(a.type(), b.type());
  const size_t bytes = a.total() * a.elemSize();
  ASSERT_EQ(bytes, b.total() * b.elemSize());
  if (std::memcmp(a.data, b.data, bytes) == 0) {
    return;
  }
  size_t first = 0;
  while (first < bytes && a.data[first] == b.data[first])
    ++first;
  const size_t pixel = first / a.elemSize();
  ADD_FAILURE() << what << ": hard and one-hot single-level output differ at byte " << first << " (pixel "
                << pixel % a.cols << "," << pixel / a.cols << "), hard=" << int(a.data[first])
                << " soft=" << int(b.data[first]);
}

ControlMasksN make_masks(
    const std::vector<cv::Size>& sizes,
    const std::vector<cv::Point>& positions,
    const cv::Mat& seam_index) {
  const int n = static_cast<int>(sizes.size());
  ControlMasksN m;
  m.img_col.resize(n);
  m.img_row.resize(n);
  m.positions.resize(n);
  for (int i = 0; i < n; ++i) {
    m.img_col[i] = make_identity_map_x(sizes[i].width, sizes[i].height);
    m.img_row[i] = make_identity_map_y(sizes[i].width, sizes[i].height);
    m.positions[i] = SpatialTiff{static_cast<float>(positions[i].x), static_cast<float>(positions[i].y)};
  }
  m.whole_seam_mask_indexed = seam_index.clone();
  EXPECT_TRUE(m.is_valid());
  return m;
}

struct UploadedInputs {
  std::vector<std::unique_ptr<CudaMat<float4>>> mats;
  std::vector<const CudaMat<float4>*> ptrs;
};

UploadedInputs upload_inputs(const std::vector<cv::Mat>& imgs) {
  UploadedInputs up;
  up.mats.reserve(imgs.size());
  up.ptrs.reserve(imgs.size());
  for (const auto& img : imgs) {
    up.mats.emplace_back(std::make_unique<CudaMat<float4>>(img));
    up.ptrs.push_back(up.mats.back().get());
  }
  return up;
}

cv::Mat run_pano(
    const ControlMasksN& masks,
    const std::vector<const CudaMat<float4>*>& inputs,
    hm::pano::BlendSettings blend,
    bool minimize_blend,
    int max_output_width = 0,
    bool hard_seam_taps = true) {
  hm::pano::cuda::CudaStitchPanoN<float4, float4> pano(
      /*batch_size=*/1,
      /*blend=*/blend,
      masks,
      /*minimize_blend=*/minimize_blend,
      /*quiet=*/true,
      /*max_output_width=*/max_output_width);
  if (!pano.status().ok()) {
    ADD_FAILURE() << pano.status().message();
    return {};
  }
  // Whether there is a table to take away is the backend's to say. Where no hard seam reads one
  // the stitcher has none, and its frames go by the seam map with the table asked for or not.
  if (!hard_seam_taps && drop_hard_seam_taps(pano) != hm::kHardSeamTapsInto<float4>) {
    ADD_FAILURE()
        << (hm::kHardSeamTapsInto<float4> ? "this stitcher had no hard-seam tap table to take away"
                                          : "this stitcher had a hard-seam tap table no kernel reads");
    return {};
  }

  auto canvas = make_stale_canvas<float4>(pano.canvas_width(), pano.canvas_height());
  auto out_or = pano.process(inputs, /*stream=*/0, std::move(canvas));
  if (!out_or.ok()) {
    ADD_FAILURE() << out_or.status().message();
    return {};
  }
  auto out = out_or.ConsumeValueOrDie();
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    ADD_FAILURE() << "CUDA error: " << cudaGetErrorString(err);
    return {};
  }
  return out->download();
}

void expect_rect_alpha_zero(const cv::Mat& img, const cv::Rect& r) {
  ASSERT_EQ(img.type(), CV_32FC4);
  for (int y = r.y; y < r.y + r.height; ++y) {
    const cv::Vec4f* row = img.ptr<cv::Vec4f>(y);
    for (int x = r.x; x < r.x + r.width; ++x) {
      EXPECT_NEAR(row[x][3], 0.0f, kTol) << "Non-zero alpha at (" << x << "," << y << ")";
    }
  }
}

} // namespace

TEST(CudaPanoNMinimizeBlendTest, TwoWayOverlapSeamMatchesFullBlend) {
  constexpr int W = 384;
  constexpr int H = 384;
  constexpr int L = 4;

  const std::vector<cv::Size> sizes = {cv::Size(W, H), cv::Size(W, H)};
  const std::vector<cv::Point> pos = {cv::Point(0, 0), cv::Point(0, 0)};

  cv::Mat seam(H, W, CV_8U, cv::Scalar(0));
  seam.colRange(W / 2, W).setTo(1);

  ControlMasksN masks = make_masks(sizes, pos, seam);
  std::vector<cv::Mat> imgs = {make_pattern_image_f4(W, H, 0), make_pattern_image_f4(W, H, 1)};
  auto up = upload_inputs(imgs);

  cv::Mat full = run_pano(masks, up.ptrs, L, /*minimize_blend=*/false);
  cv::Mat mini = run_pano(masks, up.ptrs, L, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

TEST(CudaPanoNMaxOutputWidthTest, ConstructorScalesMasksBeforeCanvasAllocation) {
  constexpr int W = 64;
  constexpr int H = 32;
  const std::vector<cv::Size> sizes = {cv::Size(W, H), cv::Size(W, H), cv::Size(W, H)};
  const std::vector<cv::Point> pos = {cv::Point(0, 0), cv::Point(48, 0), cv::Point(96, 0)};
  cv::Mat seam(H, 160, CV_8U, cv::Scalar(0));
  seam.colRange(48, 96).setTo(1);
  seam.colRange(96, 160).setTo(2);
  ControlMasksN masks = make_masks(sizes, pos, seam);

  hm::pano::cuda::CudaStitchPanoN<float4, float4> pano(
      /*batch_size=*/1,
      /*num_levels=*/0,
      masks,
      /*minimize_blend=*/false,
      /*quiet=*/true,
      /*max_output_width=*/80);

  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  EXPECT_EQ(pano.canvas_width(), 80);
  EXPECT_EQ(pano.canvas_height(), 16);
}

TEST(CudaPanoNMaxOutputWidthTest, MinimizedSoftSeamUsesScaledRemapRois) {
  constexpr int W = 96;
  constexpr int H = 64;
  constexpr int CANVAS_W = 240;
  const std::vector<cv::Size> sizes = {cv::Size(W, H), cv::Size(W, H), cv::Size(W, H)};
  const std::vector<cv::Point> pos = {cv::Point(0, 0), cv::Point(72, 0), cv::Point(144, 0)};
  cv::Mat seam(H, CANVAS_W, CV_8U, cv::Scalar(0));
  seam.colRange(72, 144).setTo(1);
  seam.colRange(144, CANVAS_W).setTo(2);
  ControlMasksN masks = make_masks(sizes, pos, seam);
  std::vector<cv::Mat> imgs = {
      make_pattern_image_f4(W, H, 0), make_pattern_image_f4(W, H, 1), make_pattern_image_f4(W, H, 2)};
  auto up = upload_inputs(imgs);

  cv::Mat capped = run_pano(masks, up.ptrs, /*num_levels=*/2, /*minimize_blend=*/true, /*max_output_width=*/120);

  ASSERT_FALSE(capped.empty());
  EXPECT_EQ(capped.cols, 120);
  EXPECT_EQ(capped.rows, 32);
}

TEST(CudaPanoNMinimizeBlendTest, NoOverlapSeamMatchesFullBlend) {
  constexpr int W = 192;
  constexpr int H = 384;
  constexpr int L = 4;

  const std::vector<cv::Size> sizes = {cv::Size(W, H), cv::Size(W, H)};
  const std::vector<cv::Point> pos = {cv::Point(0, 0), cv::Point(W, 0)}; // butt with no overlap

  cv::Mat seam(H, W * 2, CV_8U, cv::Scalar(0));
  seam.colRange(W, W * 2).setTo(1);

  ControlMasksN masks = make_masks(sizes, pos, seam);
  std::vector<cv::Mat> imgs = {make_pattern_image_f4(W, H, 0), make_pattern_image_f4(W, H, 1)};
  auto up = upload_inputs(imgs);

  cv::Mat full = run_pano(masks, up.ptrs, L, /*minimize_blend=*/false);
  cv::Mat mini = run_pano(masks, up.ptrs, L, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

TEST(CudaPanoNMinimizeBlendTest, GapProducesZerosAndMatchesFullBlend) {
  constexpr int W = 128;
  constexpr int H = 384;
  constexpr int L = 4;
  constexpr int CANVAS_W = 384;
  static_assert(CANVAS_W == 3 * W);

  const std::vector<cv::Size> sizes = {cv::Size(W, H), cv::Size(W, H)};
  const std::vector<cv::Point> pos = {cv::Point(0, 0), cv::Point(2 * W, 0)}; // gap in the middle [W..2W)

  cv::Mat seam(H, CANVAS_W, CV_8U, cv::Scalar(0));
  seam.colRange(CANVAS_W / 2, CANVAS_W).setTo(1);

  ControlMasksN masks = make_masks(sizes, pos, seam);
  std::vector<cv::Mat> imgs = {make_pattern_image_f4(W, H, 0), make_pattern_image_f4(W, H, 1)};
  auto up = upload_inputs(imgs);

  cv::Mat full = run_pano(masks, up.ptrs, L, /*minimize_blend=*/false);
  cv::Mat mini = run_pano(masks, up.ptrs, L, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);

  // The uncovered gap [W..2W) must stay fully transparent (alpha==0).
  expect_rect_alpha_zero(mini, cv::Rect(W, 0, W, H));
}

TEST(CudaPanoNMinimizeBlendTest, MultiSeamIntersectionMatchesFullBlend) {
  constexpr int W = 384;
  constexpr int H = 384;
  constexpr int L = 4;
  constexpr int N = 4;

  const std::vector<cv::Size> sizes = {cv::Size(W, H), cv::Size(W, H), cv::Size(W, H), cv::Size(W, H)};
  const std::vector<cv::Point> pos = {cv::Point(0, 0), cv::Point(0, 0), cv::Point(0, 0), cv::Point(0, 0)};

  cv::Mat seam(H, W, CV_8U, cv::Scalar(0));
  const int cx = W / 2;
  const int cy = H / 2;
  const int half = 32;
  const cv::Rect region(cx - half, cy - half, 2 * half, 2 * half);
  for (int y = region.y; y < region.y + region.height; ++y) {
    uint8_t* row = seam.ptr<uint8_t>(y);
    for (int x = region.x; x < region.x + region.width; ++x) {
      const int qx = (x < cx) ? 0 : 1;
      const int qy = (y < cy) ? 0 : 1;
      row[x] = static_cast<uint8_t>(qy * 2 + qx); // 0..3
    }
  }

  ControlMasksN masks = make_masks(sizes, pos, seam);
  std::vector<cv::Mat> imgs;
  imgs.reserve(N);
  for (int i = 0; i < N; ++i) {
    imgs.push_back(make_pattern_image_f4(W, H, i));
  }
  auto up = upload_inputs(imgs);

  cv::Mat full = run_pano(masks, up.ptrs, L, /*minimize_blend=*/false);
  cv::Mat mini = run_pano(masks, up.ptrs, L, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

namespace {
template <typename Pixel>
void check_compact_borrowed_4(
    bool compact_workspace = true,
    bool minimize_blend = false,
    bool supplied_output = false) {
  const int w = minimize_blend ? 513 : 97, h = 35, n = 4;
  const int stride = minimize_blend ? 400 : 24;
  const int canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int x = 0; x < canvas_width; ++x)
    seam.col(x).setTo(std::min(n - 1, x * n / canvas_width));
  auto masks =
      make_masks({{w, h}, {w, h}, {w, h}, {w, h}}, {{0, 0}, {stride, 0}, {2 * stride, 0}, {3 * stride, 0}}, seam);
  for (int levels : {0, 1, 4}) {
    hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel> reference(1, levels, masks, minimize_blend, true, 0, false);
    hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel> compact(1, levels, masks, minimize_blend, true, 0, compact_workspace);
    ASSERT_TRUE(reference.status().ok()) << reference.status().message();
    ASSERT_TRUE(compact.status().ok()) << compact.status().message();
    if (minimize_blend && levels)
      ASSERT_TRUE(compact.minimizes_blend()) << "fixture must exercise owned minimized output";
    for (int frame = 0; frame < 3; ++frame) {
      std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
      std::vector<const hm::CudaMat<Pixel>*> ptrs;
      for (int i = 0; i < n; ++i) {
        cv::Mat host = make_pattern_image_f4(w, h, frame + i);
        if (sizeof(Pixel) == 8)
          host.convertTo(host, CV_16FC4);
        inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
        ptrs.push_back(inputs.back().get());
      }
      auto expected = reference.process(ptrs, 0, nullptr);
      ASSERT_TRUE(expected.ok()) << expected.status().message();
      auto canvas = supplied_output ? std::make_unique<hm::CudaMat<Pixel>>(1, canvas_width, h) : nullptr;
      const auto* supplied_pointer = canvas ? canvas->data() : nullptr;
      auto actual = compact.process(ptrs, 0, std::move(canvas), /*borrow_workspace_output=*/!compact_workspace);
      ASSERT_TRUE(actual.ok()) << actual.status().message();
      CUDA_CHECK(cudaDeviceSynchronize());
      auto owned = expected.ConsumeValueOrDie();
      auto borrowed = actual.ConsumeValueOrDie();
      EXPECT_TRUE(owned->owns_memory());
      EXPECT_EQ(borrowed->owns_memory(), supplied_output || levels == 0 || compact.minimizes_blend());
      if (supplied_output)
        EXPECT_EQ(borrowed->data(), supplied_pointer);
      EXPECT_EQ(borrowed->width(), canvas_width);
      EXPECT_EQ(borrowed->height(), h);
      cv::Mat a = owned->download(), b = borrowed->download();
      // Compare raw bytes, including alpha and half precision rounding.
      ASSERT_EQ(a.total() * a.elemSize(), b.total() * b.elemSize());
      EXPECT_EQ(std::memcmp(a.data, b.data, a.total() * a.elemSize()), 0) << "frame=" << frame << " levels=" << levels;
      // Destroy the non-owning wrapper before the next frame reuses scratch.
    }
  }
}

// A one-hot seam mask blended at a single level selects exactly one contributor per pixel, so it
// must reproduce the hard-seam kernel byte for byte. The fixture below keeps every label region
// inside its owner's remap footprint, which is the precondition for that equality: where an owner
// is unmapped the hard-seam kernel leaves the memset while the blend kernel falls back to the
// highest-alpha contributor. The assertion below pins that precondition so a fixture edit fails
// with a clear message instead of a bare memcmp mismatch.
//
// This is the regression test for the soft-seam mask being uploaded with a fixed CV_32F depth while
// the blend kernels read it as BaseScalar_t<T_compute>. Half pipelines then read float bit patterns
// as pairs of __half and pick the wrong contributor across roughly half the canvas.
template <typename Pixel>
void check_single_level_matches_hard_seam_4(bool minimize_blend, int w, int h, int stride) {
  constexpr int n = 4;
  const int canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int x = 0; x < canvas_width; ++x)
    seam.col(x).setTo(std::min(n - 1, x * n / canvas_width));

  // Precondition: every labelled column lies within its owner's footprint, and the identity remaps
  // below mark no pixel unmapped, so every owner actually has data wherever it owns.
  for (int x = 0; x < canvas_width; ++x) {
    const int owner = seam.at<uint8_t>(0, x);
    ASSERT_GE(x, stride * owner) << "label " << owner << " starts before its footprint at x=" << x;
    ASSERT_LT(x, stride * owner + w) << "label " << owner << " extends past its footprint at x=" << x;
  }

  std::vector<cv::Size> sizes(n, cv::Size(w, h));
  std::vector<cv::Point> positions;
  for (int i = 0; i < n; ++i)
    positions.emplace_back(stride * i, 0);
  auto masks = make_masks(sizes, positions, seam);

  hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel> hard(1, /*num_levels=*/0, masks, minimize_blend, true, 0, false);
  hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel> soft(1, /*num_levels=*/1, masks, minimize_blend, true, 0, false);
  ASSERT_TRUE(hard.status().ok()) << hard.status().message();
  ASSERT_TRUE(soft.status().ok()) << soft.status().message();
  if (minimize_blend) {
    // Otherwise select_regions rejects the ROI and this degenerates into the full-canvas case,
    // leaving the cropped-seam constructor path untested.
    ASSERT_TRUE(soft.minimizes_blend()) << "fixture too small for the blend ROI to engage";
  }

  std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
  std::vector<const hm::CudaMat<Pixel>*> ptrs;
  for (int i = 0; i < n; ++i) {
    cv::Mat host = make_pattern_image_f4(w, h, i);
    if (sizeof(Pixel) == 8)
      host.convertTo(host, CV_16FC4);
    inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
    ptrs.push_back(inputs.back().get());
  }

  auto hard_out =
      hard.process(ptrs, 0, std::make_unique<hm::CudaMat<Pixel>>(1, hard.canvas_width(), hard.canvas_height()));
  ASSERT_TRUE(hard_out.ok()) << hard_out.status().message();
  auto soft_out =
      soft.process(ptrs, 0, std::make_unique<hm::CudaMat<Pixel>>(1, soft.canvas_width(), soft.canvas_height()));
  ASSERT_TRUE(soft_out.ok()) << soft_out.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());

  cv::Mat a = hard_out.ConsumeValueOrDie()->download();
  cv::Mat b = soft_out.ConsumeValueOrDie()->download();
  expect_bytes_equal(a, b, canvas_width, h, minimize_blend ? "minimized" : "full canvas");
}
} // namespace
TEST(CudaPanoNCompactTest, BorrowedOutputMatchesOwnedFloat4) {
  check_compact_borrowed_4<float4>();
}
TEST(CudaPanoNCompactTest, BorrowedOutputMatchesOwnedHalf4) {
  check_compact_borrowed_4<half4>();
}

TEST(CudaPanoNOutputTest, StandardWorkspaceBorrowedOutputMatchesOwnedFloat4) {
  check_compact_borrowed_4<float4>(false);
}
TEST(CudaPanoNOutputTest, StandardWorkspaceBorrowedOutputMatchesOwnedHalf4) {
  check_compact_borrowed_4<half4>(false);
}
TEST(CudaPanoNOutputTest, BorrowRequestKeepsMinimizedOutputOwned) {
  check_compact_borrowed_4<half4>(false, true);
}
TEST(CudaPanoNOutputTest, BorrowRequestPreservesSuppliedCanvas) {
  check_compact_borrowed_4<half4>(false, false, true);
}
// ControlMasksN derives the canvas from the remaps and positions, never from the seam mask, and
// CanvasManagerN::convertMaskMat only pads. An oversized seam therefore reaches the blend kernel,
// which indexes it with the blend buffers' stride, and silently selects the wrong contributor.
//
// Optimized builds only: convertMaskMat asserts on this first in debug builds, and that assert is
// compiled out under NDEBUG, which is precisely when the status check has to catch it.
#ifdef NDEBUG
TEST(CudaPanoNSeamMaskTest, OversizedSeamMaskIsRejected) {
  constexpr int w = 97, h = 35, n = 4, stride = 24;
  constexpr int canvas_width = w + stride * (n - 1);
  cv::Mat oversized(h + 5, canvas_width + 31, CV_8U, cv::Scalar(0));
  for (int x = 0; x < oversized.cols; ++x)
    oversized.col(x).setTo(std::min(n - 1, x * n / oversized.cols));

  std::vector<cv::Size> sizes(n, cv::Size(w, h));
  std::vector<cv::Point> positions;
  for (int i = 0; i < n; ++i)
    positions.emplace_back(stride * i, 0);
  auto masks = make_masks(sizes, positions, oversized);

  hm::pano::cuda::CudaStitchPanoN<half4, half4> soft(
      1,
      /*num_levels=*/1,
      masks,
      /*minimize_blend=*/false,
      /*quiet=*/true,
      /*max_output_width=*/0,
      /*compact_workspace=*/false);
  EXPECT_FALSE(soft.status().ok()) << "an oversized seam mask must not construct silently";
}
#endif

TEST(CudaPanoNSeamMaskTest, SingleLevelMatchesHardSeamFloat4) {
  check_single_level_matches_hard_seam_4<float4>(/*minimize_blend=*/false, /*w=*/97, /*h=*/35, /*stride=*/24);
}
TEST(CudaPanoNSeamMaskTest, SingleLevelMatchesHardSeamHalf4) {
  check_single_level_matches_hard_seam_4<half4>(/*minimize_blend=*/false, /*w=*/97, /*h=*/35, /*stride=*/24);
}
// The minimize path crops the seam before one-hotting it, so it builds the mask from a ROI view.
// This needs a canvas wide enough that select_regions does not reject the ROI for covering most of
// it; the small fixture above would silently fall back to a full-canvas blend.
TEST(CudaPanoNSeamMaskTest, SingleLevelMatchesHardSeamHalf4Minimized) {
  check_single_level_matches_hard_seam_4<half4>(/*minimize_blend=*/true, /*w=*/2000, /*h=*/200, /*stride=*/700);
}

namespace {

using hm::pano::BlendSettings;

// Overlapping strip rig: every label region sits strictly inside its owner's footprint, so the
// alpha and hard-seam paths are comparable pixel for pixel.
ControlMasksN make_strip_masks(int w, int h, int n, int stride) {
  const int canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int x = 0; x < canvas_width; ++x) {
    seam.col(x).setTo(std::min(n - 1, x * n / canvas_width));
  }
  std::vector<cv::Size> sizes(n, cv::Size(w, h));
  std::vector<cv::Point> positions;
  for (int i = 0; i < n; ++i) {
    positions.emplace_back(stride * i, 0);
  }
  return make_masks(sizes, positions, seam);
}

} // namespace

TEST(CudaPanoNAlphaTest, RejectsIntegralCompute) {
  const ControlMasksN masks = make_strip_masks(97, 35, 4, 24);
  hm::pano::cuda::CudaStitchPanoN<uchar3, uchar3> pano(1, BlendSettings::Alpha(0.2f), masks, false, true);
  EXPECT_EQ(pano.status().code(), cudaErrorNotSupported);
}

// A zero-width feather must reproduce the hard seam exactly, so turning the crossfade off is a
// no-op rather than an approximation.
TEST(CudaPanoNAlphaTest, ZeroFeatherMatchesHardSeam) {
  constexpr int w = 97, h = 35, n = 4;
  const ControlMasksN masks = make_strip_masks(w, h, n, 24);
  std::vector<cv::Mat> imgs;
  for (int i = 0; i < n; ++i) {
    imgs.push_back(make_pattern_image_f4(w, h, i));
  }
  auto up = upload_inputs(imgs);

  const cv::Mat hard = run_pano(masks, up.ptrs, BlendSettings::HardSeam(), /*minimize_blend=*/false);
  const cv::Mat alpha = run_pano(masks, up.ptrs, BlendSettings::Alpha(0.0f), /*minimize_blend=*/false);
  ASSERT_FALSE(hard.empty());
  ASSERT_FALSE(alpha.empty());
  ASSERT_EQ(hard.total() * hard.elemSize(), alpha.total() * alpha.elemSize());
  EXPECT_EQ(std::memcmp(hard.data, alpha.data, hard.total() * hard.elemSize()), 0);
}

// A convex combination of identical inputs must return that input untouched. On float4 the N
// kernel normalizes unconditionally and drops zero-alpha contributors, so this cannot fail on the
// weights not summing to one or on an uncovered camera leaking black - both are pinned in
// featherMask_test. What it pins is that the mask reaches the kernel with the right layout.
TEST(CudaPanoNAlphaTest, ConstantInputIsPreservedExactly) {
  constexpr int w = 97, h = 35, n = 3;
  const ControlMasksN masks = make_strip_masks(w, h, n, 32);
  const cv::Vec4f colour(40.0f, 90.0f, 170.0f, 255.0f);
  std::vector<cv::Mat> imgs(n, cv::Mat(h, w, CV_32FC4, colour));
  auto up = upload_inputs(imgs);

  const cv::Mat out = run_pano(masks, up.ptrs, BlendSettings::Alpha(0.2f), /*minimize_blend=*/false);
  ASSERT_FALSE(out.empty());
  for (int y = 0; y < out.rows; ++y) {
    const cv::Vec4f* row = out.ptr<cv::Vec4f>(y);
    for (int x = 0; x < out.cols; ++x) {
      if (row[x][3] == 0.0f) {
        continue; // nothing covers this pixel
      }
      for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(row[x][c], colour[c], 1e-3f) << "(" << x << "," << y << ") ch " << c;
      }
    }
  }
}

// Alpha mode must actually blend: the output has to differ from the hard seam near the seam, and
// match it away from the seam where the ramp has saturated.
TEST(CudaPanoNAlphaTest, FeatherChangesOnlyTheSeamBand) {
  constexpr int w = 129, h = 24, n = 2;
  const ControlMasksN masks = make_strip_masks(w, h, n, 64);
  std::vector<cv::Mat> imgs;
  for (int i = 0; i < n; ++i) {
    imgs.push_back(make_pattern_image_f4(w, h, i + 1));
  }
  auto up = upload_inputs(imgs);

  const cv::Mat hard = run_pano(masks, up.ptrs, BlendSettings::HardSeam(), /*minimize_blend=*/false);
  const cv::Mat alpha = run_pano(masks, up.ptrs, BlendSettings::Alpha(0.15f), /*minimize_blend=*/false);
  ASSERT_FALSE(hard.empty());
  ASSERT_FALSE(alpha.empty());

  int differing = 0;
  for (int y = 0; y < hard.rows; ++y) {
    const cv::Vec4f* a = hard.ptr<cv::Vec4f>(y);
    const cv::Vec4f* b = alpha.ptr<cv::Vec4f>(y);
    for (int x = 0; x < hard.cols; ++x) {
      if (std::abs(a[x][0] - b[x][0]) > 1e-3f) {
        ++differing;
      }
    }
  }
  EXPECT_GT(differing, 0) << "alpha mode produced no crossfade at all";
  EXPECT_LT(differing, hard.total() / 2) << "the crossfade should be confined to the seam band";
}

// The blend ROI must account for the feather band, so minimizing it cannot change the result.
TEST(CudaPanoNAlphaTest, MinimizeBlendMatchesFullCanvas) {
  // Wide enough that select_regions does not reject the ROI for covering most of the canvas;
  // a smaller fixture silently degenerates into two full-canvas runs.
  constexpr int w = 2000, h = 200, n = 3;
  const ControlMasksN masks = make_strip_masks(w, h, n, 700);
  std::vector<cv::Mat> imgs;
  for (int i = 0; i < n; ++i) {
    imgs.push_back(make_pattern_image_f4(w, h, i));
  }
  auto up = upload_inputs(imgs);

  {
    hm::pano::cuda::CudaStitchPanoN<float4, float4> probe(1, BlendSettings::Alpha(0.1f), masks, true, true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_TRUE(probe.minimizes_blend()) << "fixture too small for the blend ROI to engage";
  }
  const cv::Mat full = run_pano(masks, up.ptrs, BlendSettings::Alpha(0.1f), /*minimize_blend=*/false);
  const cv::Mat mini = run_pano(masks, up.ptrs, BlendSettings::Alpha(0.1f), /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// The seam maximum is not an upper bound on where the band reaches. Where the cap pinches every
// seam pixel but coverage deepens away from the seam, the local radius grows with it, so the ROI
// has to be padded from the request. Canvas height matters: at h = 200 the coverage distance
// saturates near 100 px, the cap pins R below overlap_padding whatever the fraction is, and the
// pad never decides anything.
TEST(CudaPanoNAlphaTest, MinimizeBlendMatchesFullCanvasWhenTheSeamIsPinchedButTheBandIsNot) {
  constexpr int h = 900, canvas_w = 1200, seam_x = 600, seam_w = 5;
  // Camera 0 blankets the canvas; camera 1 is a narrower window whose left edge sits just left of
  // the seam, so its coverage depth at the seam is a couple of pixels and grows 1:1 to the right.
  cv::Mat seam(h, canvas_w, CV_8U, cv::Scalar(0));
  seam.colRange(seam_x, seam_x + seam_w).setTo(1);
  const ControlMasksN masks =
      make_masks({cv::Size(canvas_w, h), cv::Size(605, h)}, {cv::Point(0, 0), cv::Point(595, 0)}, seam);
  std::vector<cv::Mat> imgs{make_pattern_image_f4(canvas_w, h, 0), make_pattern_image_f4(605, h, 1)};
  auto up = upload_inputs(imgs);

  // narrowest = 605, so 0.9 asks for 544.5 and max_px clamps it to 512 against a 22 px seam.
  const BlendSettings blend = BlendSettings::Alpha(0.9f);
  {
    hm::pano::cuda::CudaStitchPanoN<float4, float4> probe(1, blend, masks, true, true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_TRUE(probe.minimizes_blend()) << "fixture too small for the blend ROI to engage";
  }
  const cv::Mat full = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/false);
  const cv::Mat mini = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// A coverage hole inside an overlap must not corrupt the minimized result. As shipped the
// corrected-label ROI grows to cover the hole, so minimizing stays on, which the probe below
// pins. This fixture does not discriminate the ROI change, though: reverting it puts the hole
// outside the ROI, the guard bails, and the comparison passes trivially. See
// MinimizeBlendCoversASeamTheCorrectionMovedInsideTheWriteRoi for the one that does.
TEST(CudaPanoNAlphaTest, MinimizeBlendSurvivesACoverageHole) {
  constexpr int w = 2000, h = 300, n = 3, stride = 1200;
  ControlMasksN masks = make_strip_masks(w, h, n, stride);
  // Camera 0 owns x < 1466 and overlaps camera 1 from x = 1200. A hole at x = 1210 is inside that
  // overlap but outside the padded seam bbox, so only the correction puts a boundary there.
  masks.img_col[0](cv::Rect(1210, 100, 110, 100)).setTo(65535);
  masks.img_row[0](cv::Rect(1210, 100, 110, 100)).setTo(65535);
  std::vector<cv::Mat> imgs;
  for (int i = 0; i < n; ++i) {
    imgs.push_back(make_pattern_image_f4(w, h, i));
  }
  auto up = upload_inputs(imgs);

  const BlendSettings blend = BlendSettings::Alpha(0.05f);
  {
    hm::pano::cuda::CudaStitchPanoN<float4, float4> probe(1, blend, masks, true, true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_TRUE(probe.minimizes_blend()) << "the corrected-label ROI should cover the hole, not bail on it";
  }
  const cv::Mat full = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/false);
  const cv::Mat mini = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// hard_baseline_covers_soft_owners_outside_write guards the hard baseline, which is built from the
// labels handed in. Checking the corrected labels instead passes vacuously, because a corrected
// owner covers by construction, and the minimized path then writes nothing where the original
// owner had no data.
TEST(CudaPanoNAlphaTest, MinimizeBlendBailsWhenTheHardBaselineHasNoDataOutsideTheWriteRoi) {
  constexpr int w = 2000, h = 200, n = 3, stride = 700;
  constexpr int canvas_w = w + stride * (n - 1);
  ControlMasksN masks = make_strip_masks(w, h, n, stride);
  // Camera 1 blankets the canvas, so every pixel is covered by something and the correction can
  // always find an owner. Camera 0 loses its left edge, which the hard baseline still labels 0.
  masks.img_col[1] = make_identity_map_x(canvas_w, h);
  masks.img_row[1] = make_identity_map_y(canvas_w, h);
  masks.positions[1] = SpatialTiff{0.0F, 0.0F};
  masks.img_col[0](cv::Rect(0, 0, 200, h)).setTo(65535);
  masks.img_row[0](cv::Rect(0, 0, 200, h)).setTo(65535);
  ASSERT_TRUE(masks.is_valid());
  std::vector<cv::Mat> imgs{
      make_pattern_image_f4(w, h, 0), make_pattern_image_f4(canvas_w, h, 1), make_pattern_image_f4(w, h, 2)};
  auto up = upload_inputs(imgs);

  const BlendSettings blend = BlendSettings::Alpha(0.05f);
  // The blend it falls back on covers the whole canvas, and reads the cameras the way a blend
  // that was never asked to minimize does. So does a pyramid in its place, whose first level
  // then comes from the frames as well.
  for (const BlendSettings& probed : {blend, BlendSettings(3)}) {
    hm::pano::cuda::CudaStitchPanoN<float4, float4> probe(1, probed, masks, /*minimize_blend=*/true, /*quiet=*/true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_FALSE(probe.minimizes_blend()) << "the hole was meant to trip the guard";
    EXPECT_EQ(has_lone_taps(probe), (hm::kStitcherAlphaBlendRemaps<float4, float4>));
  }
  const cv::Mat full = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/false);
  const cv::Mat mini = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// The guard and the ROI are independent, and a hole that sits just inside the write ROI shows why.
// The guard only inspects pixels outside the ROI, so this hole passes it and minimize stays on.
// But correcting the hole's labels moves a seam to its edge, and the crossfade from that seam runs
// outside a ROI derived from the labels handed in. Only sizing the ROI from the corrected labels
// covers it.
TEST(CudaPanoNAlphaTest, MinimizeBlendCoversASeamTheCorrectionMovedInsideTheWriteRoi) {
  constexpr int canvas_w = 3400, h = 400, seam_x = 1700;
  // Both cameras blanket the canvas, so the corrected labels differ from the originals exactly
  // over the hole and nowhere else.
  cv::Mat seam(h, canvas_w, CV_8U, cv::Scalar(0));
  seam.colRange(seam_x, canvas_w).setTo(1);
  ControlMasksN masks =
      make_masks({cv::Size(canvas_w, h), cv::Size(canvas_w, h)}, {cv::Point(0, 0), cv::Point(0, 0)}, seam);
  // Alpha(0.05) asks for 170 px, so the pad is 128 and the original-label write ROI starts at
  // 1571. The hole starts on that exact column, which is what keeps it out of the guard's reach.
  masks.img_col[0](cv::Rect(1571, 0, 60, h)).setTo(65535);
  masks.img_row[0](cv::Rect(1571, 0, 60, h)).setTo(65535);
  std::vector<cv::Mat> imgs{make_pattern_image_f4(canvas_w, h, 0), make_pattern_image_f4(canvas_w, h, 1)};
  auto up = upload_inputs(imgs);

  const BlendSettings blend = BlendSettings::Alpha(0.05f);
  {
    hm::pano::cuda::CudaStitchPanoN<float4, float4> probe(1, blend, masks, true, true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_TRUE(probe.minimizes_blend()) << "the hole must stay inside the write ROI, not trip the guard";
  }
  const cv::Mat full = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/false);
  const cv::Mat mini = run_pano(masks, up.ptrs, blend, /*minimize_blend=*/true);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

namespace {
template <typename Pixel>
void check_alpha_compact_matches_reference() {
  constexpr int w = 97, h = 35, n = 3;
  constexpr int stride = 32;
  constexpr int canvas_width = w + stride * (n - 1);
  const ControlMasksN masks = make_strip_masks(w, h, n, stride);

  hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel> reference(1, BlendSettings::Alpha(0.12f), masks, false, true, 0, false);
  hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel> compact(1, BlendSettings::Alpha(0.12f), masks, false, true, 0, true);
  ASSERT_TRUE(reference.status().ok()) << reference.status().message();
  ASSERT_TRUE(compact.status().ok()) << compact.status().message();
  EXPECT_GT(reference.feather_radius_px(), 0.0f);

  for (int frame = 0; frame < 3; ++frame) {
    std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
    std::vector<const hm::CudaMat<Pixel>*> ptrs;
    for (int i = 0; i < n; ++i) {
      cv::Mat host = make_pattern_image_f4(w, h, frame + i);
      if (sizeof(Pixel) == 8)
        host.convertTo(host, CV_16FC4);
      inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
      ptrs.push_back(inputs.back().get());
    }
    auto expected = reference.process(ptrs, 0, nullptr);
    ASSERT_TRUE(expected.ok()) << expected.status().message();
    auto actual = compact.process(ptrs, 0, nullptr);
    ASSERT_TRUE(actual.ok()) << actual.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto owned = expected.ConsumeValueOrDie();
    auto borrowed = actual.ConsumeValueOrDie();
    EXPECT_EQ(borrowed->width(), canvas_width);
    cv::Mat a = owned->download(), b = borrowed->download();
    ASSERT_EQ(a.total() * a.elemSize(), b.total() * b.elemSize());
    EXPECT_EQ(std::memcmp(a.data, b.data, a.total() * a.elemSize()), 0) << "frame=" << frame;
  }
}
} // namespace
TEST(CudaPanoNAlphaTest, CompactMatchesReferenceFloat4) {
  check_alpha_compact_matches_reference<float4>();
}
TEST(CudaPanoNAlphaTest, CompactMatchesReferenceHalf4) {
  check_alpha_compact_matches_reference<half4>();
}

TEST(CudaPanoNAlphaTest, RejectsOutOfRangeFeather) {
  constexpr int w = 64, h = 16, n = 2;
  const ControlMasksN masks = make_strip_masks(w, h, n, 32);
  hm::pano::cuda::CudaStitchPanoN<float4, float4> pano(1, BlendSettings::Alpha(-0.5f), masks, false, true);
  EXPECT_FALSE(pano.status().ok());
}

// The field's builder turns the masks down before the constructor uploads a map, so a map that is
// not 16-bit comes back as its status and no map is left on the device.
TEST(CudaPanoNAlphaTest, RejectsRemapMapsThatAreNot16Bit) {
  constexpr int w = 64, h = 16, n = 2;
  ControlMasksN masks = make_strip_masks(w, h, n, 32);
  masks.img_col[0].convertTo(masks.img_col[0], CV_32F);
  hm::pano::cuda::CudaStitchPanoN<float4, float4> pano(1, BlendSettings::Alpha(0.2f), masks, false, true);
  EXPECT_EQ(pano.status().code(), cudaErrorInvalidValue);
  EXPECT_NE(pano.status().message().find("CV_16U"), std::string::npos) << pano.status().message();
  EXPECT_FALSE(has_remap_maps(pano));
}

// Counterpart to CudaPanoHardSeamTest.UnmappedSamplesComeOutBlackWithoutACanvasClear. The
// N-camera hard seam lost the same full-canvas memset, and every other seam in this file is a
// total partition with resolvable remap tables, so a kernel that skipped the store for a pixel
// it could not source would go unnoticed. Punch an unmapped hole to make the case exist. Two
// kernels owe that black: the one that reads the seam map's tap table, and
// batched_remap_hard_seam_kernel_n(), which renders the seam once the table is taken away.
TEST(CudaPanoNHardSeamTest, UnmappedSamplesComeOutBlackWithoutACanvasClear) {
  constexpr int W = 96;
  constexpr int H = 48;
  constexpr uint16_t kUnmapped = 65535;
  const cv::Rect hole(8, 8, 12, 12);

  const std::vector<cv::Size> sizes = {cv::Size(W, H), cv::Size(W, H)};
  const std::vector<cv::Point> pos = {cv::Point(0, 0), cv::Point(0, 0)};
  cv::Mat seam(H, W, CV_8U, cv::Scalar(0));
  seam.colRange(W / 2, W).setTo(1);

  ControlMasksN masks = make_masks(sizes, pos, seam);
  masks.img_col[0](hole).setTo(kUnmapped);
  masks.img_row[0](hole).setTo(kUnmapped);

  std::vector<cv::Mat> imgs = {make_pattern_image_f4(W, H, 0), make_pattern_image_f4(W, H, 1)};
  auto up = upload_inputs(imgs);

  for (const bool taps : {true, false}) {
    SCOPED_TRACE(taps ? "from the tap table" : "from the seam map");
    const cv::Mat out = run_pano(
        masks, up.ptrs, hm::pano::BlendSettings::HardSeam(), /*minimize_blend=*/false, /*max_output_width=*/0, taps);
    ASSERT_FALSE(out.empty());
    ASSERT_EQ(out.type(), CV_32FC4);

    for (int y = hole.y; y < hole.y + hole.height; ++y) {
      for (int x = hole.x; x < hole.x + hole.width; ++x) {
        const cv::Vec4f pixel = out.at<cv::Vec4f>(y, x);
        ASSERT_EQ(pixel, cv::Vec4f(0.0f, 0.0f, 0.0f, 0.0f)) << "unmapped pixel kept at (" << x << "," << y << ")";
      }
    }
    EXPECT_NE(out.at<cv::Vec4f>(hole.y, hole.x + hole.width + 1), cv::Vec4f(0.0f, 0.0f, 0.0f, 0.0f));
  }
}

// A compact workspace aliases the blend output onto cudaFull[0], so that buffer's clear cannot be
// hoisted to the first frame the way every other buffer's is, in either workspace: on the next
// frame everything outside camera 0's remap footprint would arrive holding the last frame's
// panorama instead of zero. The workspace and output-route tests further down catch that between
// two stitchers of one kind that were fed different frames. This one puts label 0's edge one
// pixel inside camera 0's, feeds the same frame repeatedly, and requires every frame to match a
// standard workspace, which does not alias and so is right to hoist.
TEST(CudaPanoNCompactTest, ScratchIsClearedEveryFrame) {
  constexpr int w = 97, h = 35, n = 4, stride = 24, levels = 4;
  constexpr int canvas_width = w + stride * (n - 1);
  // Camera i covers [i * stride, i * stride + w). Every label region sits inside its owner's, and
  // label 0 ends at camera 0's last column, so the Gaussian pyramid reaches across the edge.
  const std::array<int, n> label_end = {w - 1, 121, 145, canvas_width};
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int i = 0, x0 = 0; i < n; x0 = label_end[i], ++i) {
    ASSERT_GE(x0, i * stride);
    ASSERT_LE(label_end[i], i * stride + w);
    seam.colRange(x0, label_end[i]).setTo(i);
  }
  const auto masks =
      make_masks({{w, h}, {w, h}, {w, h}, {w, h}}, {{0, 0}, {stride, 0}, {2 * stride, 0}, {3 * stride, 0}}, seam);

  hm::pano::cuda::CudaStitchPanoN<float4, float4> reference(1, levels, masks, false, true, 0, false);
  hm::pano::cuda::CudaStitchPanoN<float4, float4> compact(1, levels, masks, false, true, 0, true);
  ASSERT_TRUE(reference.status().ok()) << reference.status().message();
  ASSERT_TRUE(compact.status().ok()) << compact.status().message();

  std::vector<cv::Mat> imgs;
  for (int i = 0; i < n; ++i)
    imgs.push_back(make_pattern_image_f4(w, h, i));
  auto up = upload_inputs(imgs);

  cv::Mat expected;
  for (int frame = 0; frame < 3; ++frame) {
    SCOPED_TRACE("frame " + std::to_string(frame));
    auto reference_out = reference.process(up.ptrs, /*stream=*/0, nullptr);
    ASSERT_TRUE(reference_out.ok()) << reference_out.status().message();
    auto compact_out = compact.process(up.ptrs, /*stream=*/0, nullptr);
    ASSERT_TRUE(compact_out.ok()) << compact_out.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
    // Download before the next call: a compact result is a view onto scratch that call reuses.
    const cv::Mat a = reference_out.ConsumeValueOrDie()->download();
    const cv::Mat b = compact_out.ConsumeValueOrDie()->download();
    expect_bytes_equal(a, b, canvas_width, h, "compact vs standard");
    // And the standard workspace is itself frame-independent, so one expectation covers both.
    if (frame == 0) {
      expected = a.clone();
    } else {
      expect_bytes_equal(expected, a, canvas_width, h, "standard workspace across frames");
    }
  }
}

namespace {

// Gives a camera's maps two blocks with nothing to sample: one unmapped, one pointing past the
// frame. The remap owes both a store all the same.
void punch_map_holes(cv::Mat& map_x, cv::Mat& map_y) {
  constexpr uint16_t kUnmapped = 65535;
  const cv::Rect unmapped(16, 8, 6, 5), out_of_range(36, 20, 5, 6);
  map_x(unmapped).setTo(kUnmapped);
  map_y(unmapped).setTo(kUnmapped);
  map_x(out_of_range).setTo(static_cast<uint16_t>(map_x.cols + 1000));
  map_y(out_of_range).setTo(static_cast<uint16_t>(map_x.rows + 1000));
}

void make_transparent(cv::Mat& image, const cv::Rect& where) {
  for (int y = where.y; y < where.br().y; ++y) {
    for (int x = where.x; x < where.br().x; ++x)
      image.at<cv::Vec4f>(y, x)[3] = 0.0f;
  }
}

// The same demand put the other way round, and with frames that differ: what a stitcher returns
// for a frame must not depend on the frames before it. A compact workspace aliases the blend
// output onto camera 0's canvas, so outside camera 0's footprint that canvas holds the previous
// panorama until the clear takes it back to transparent, and inside it until the remap stores
// over it - every pixel of it, whether the maps have a sample for the pixel or not. A standard
// workspace writes its output elsewhere and clears each canvas once. Two stitchers get a
// different frame each and then the same one.
//
// The fixture is built so that a pixel the clear or the remap missed is one the blend reads.
// Camera 0 is a block inside camera 1, so its footprint has a strip on all four sides and camera
// 1 covers each of them: what a missed strip would hold is the last frame's camera 1. Label 0
// runs past the footprint over those strips, so a Laplacian blend looks for camera 0 there.
// Camera 0's maps have an unmapped block and an out-of-range one. And the frame under test has
// transparent pixels in camera 1 across the strips and the blocks: an alpha blend gives camera 0
// no weight outside its coverage, and only a transparent camera 1 sends it to camera 0's canvas.
// The other labels stop one pixel short of their owner's right edge, so the pyramid reads across.
// The canvas is wide enough for a minimized blend to cut its band out of it, and the band holds
// all of camera 0, so the same goes for the buffer the band is remapped into.
//
// Comparing against a stitcher that has seen nothing would prove less. Its scratch comes from the
// allocator, which hands back the block the last stitcher of that shape freed, so a clear that
// missed a strip would miss it in both and the two would still agree.
template <typename Pixel>
void check_result_depends_on_current_frame_only_n(bool compact_workspace, bool minimize_blend) {
  using hm::pano::BlendSettings;
  constexpr int n = 4;
  // Camera i > 0 covers every row of columns [(i - 1) * stride, (i - 1) * stride + w).
  const int w = 513, stride = 400;
  const int canvas_width = (n - 2) * stride + w, canvas_height = 41;
  // Camera 0's footprint: columns [inset, inset + w0) of rows [rise, rise + h0).
  const int inset = 150, rise = 3, w0 = 53, h0 = canvas_height - 2 * rise;
  cv::Mat seam(canvas_height, canvas_width, CV_8U, cv::Scalar(n - 1));
  for (int i = 1; i + 1 < n; ++i)
    seam.colRange(i == 1 ? 0 : (i - 2) * stride + w - 1, (i - 1) * stride + w - 1).setTo(i);
  // Label 0 takes every row of two columns more than camera 0's footprint on either side.
  seam.colRange(inset - 2, inset + w0 + 2).setTo(0);
  std::vector<cv::Size> sizes(n, cv::Size(w, canvas_height));
  sizes[0] = cv::Size(w0, h0);
  std::vector<cv::Point> positions;
  positions.emplace_back(inset, rise);
  for (int i = 1; i < n; ++i)
    positions.emplace_back(stride * (i - 1), 0);
  auto masks = make_masks(sizes, positions, seam);
  punch_map_holes(masks.img_col[0], masks.img_row[0]);
  ASSERT_TRUE(masks.is_valid());
  const std::vector<std::pair<const char*, BlendSettings>> blends = {
      {"one level", BlendSettings(1)}, {"four levels", BlendSettings(4)}, {"alpha", BlendSettings::Alpha(0.2f)}};
  for (const auto& [name, blend] : blends) {
    SCOPED_TRACE(name);
    std::vector<cv::Mat> results;
    // Both stitchers stay alive until the comparison, so neither inherits the other's scratch.
    std::vector<std::unique_ptr<hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel>>> stitchers;
    for (const int earlier_frame : {1, 2}) {
      stitchers.push_back(
          std::make_unique<hm::pano::cuda::CudaStitchPanoN<Pixel, Pixel>>(
              1, blend, masks, minimize_blend, true, 0, compact_workspace));
      auto& stitcher = *stitchers.back();
      ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
      if (minimize_blend && blend.mode == hm::pano::BlendMode::kLaplacian) {
        ASSERT_TRUE(stitcher.minimizes_blend()) << "fixture too small for the blend ROI to engage";
      }
      for (const int frame : {earlier_frame, 0}) {
        std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
        std::vector<const hm::CudaMat<Pixel>*> ptrs;
        for (int i = 0; i < n; ++i) {
          cv::Mat host = i == 0 ? make_pattern_image_f4(w0, h0, n * frame)
                                : make_pattern_image_f4(w, canvas_height, n * frame + i);
          if (frame == 0 && i == 1) {
            // Part of each block and of the rows above and below camera 0, then part of the
            // columns on either side of it, then a few pixels where camera 0 would be had its
            // position been lost.
            make_transparent(host, cv::Rect(inset + 18, 0, 21, canvas_height));
            make_transparent(host, cv::Rect(inset - 2, 10, 2, 10));
            make_transparent(host, cv::Rect(inset + w0, 10, 2, 10));
            make_transparent(host, cv::Rect(20, 12, 3, 5));
          }
          if (sizeof(Pixel) == 8)
            host.convertTo(host, CV_16FC4);
          inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
          ptrs.push_back(inputs.back().get());
        }
        auto out = stitcher.process(ptrs, 0, nullptr);
        ASSERT_TRUE(out.ok()) << out.status().message();
        CUDA_CHECK(cudaDeviceSynchronize());
        // Download before the next call: a compact result is a view onto scratch that call reuses.
        const cv::Mat host = out.ConsumeValueOrDie()->download();
        if (frame == 0)
          results.push_back(host.clone());
      }
    }
    ASSERT_EQ(results.size(), 2u);
    expect_bytes_equal(results[0], results[1], canvas_width, canvas_height, "after different earlier frames");
  }
}

} // namespace

TEST(CudaPanoNWorkspaceTest, ResultDependsOnCurrentFrameOnlyFloat4) {
  check_result_depends_on_current_frame_only_n<float4>(/*compact_workspace=*/false, /*minimize_blend=*/false);
}
TEST(CudaPanoNWorkspaceTest, CompactResultDependsOnCurrentFrameOnlyFloat4) {
  check_result_depends_on_current_frame_only_n<float4>(/*compact_workspace=*/true, /*minimize_blend=*/false);
}
TEST(CudaPanoNWorkspaceTest, CompactResultDependsOnCurrentFrameOnlyHalf4) {
  check_result_depends_on_current_frame_only_n<half4>(/*compact_workspace=*/true, /*minimize_blend=*/false);
}
TEST(CudaPanoNWorkspaceTest, MinimizedResultDependsOnCurrentFrameOnly) {
  check_result_depends_on_current_frame_only_n<float4>(/*compact_workspace=*/false, /*minimize_blend=*/true);
}
TEST(CudaPanoNWorkspaceTest, CompactMinimizedResultDependsOnCurrentFrameOnly) {
  check_result_depends_on_current_frame_only_n<float4>(/*compact_workspace=*/true, /*minimize_blend=*/true);
}

namespace {

// The four ways a soft blend's result reaches the caller. A canvas the blend can address as a
// flat array is written directly. A borrowed canvas is a view of the scratch the blend runs in.
// A canvas whose rows are padded gets a copy of that scratch, and so does one that is larger
// than the panorama, in the top left corner of each of its images.
enum class OutputRoute { kOwned, kBorrowed, kPadded, kLarger };

const char* route_name(OutputRoute route) {
  static const char* const names[] = {"owned", "borrowed", "padded", "larger"};
  return names[static_cast<int>(route)];
}

// A stitcher whose lone-tap table can be taken away. With the table a soft blend reads the
// cameras through their remap maps; without it the stitcher remaps them into buffers and blends
// the buffers.
template <typename T_pipeline, typename T_compute>
class TapProbe : public hm::pano::cuda::CudaStitchPanoN<T_pipeline, T_compute> {
 public:
  using hm::pano::cuda::CudaStitchPanoN<T_pipeline, T_compute>::CudaStitchPanoN;
  std::unique_ptr<hm::CudaMat<int>>& blend_taps() {
    return this->stitch_context_->cudaBlendLoneTaps;
  }
  // Whether a frame has gone through the remaps. The first that does finds their buffers never
  // cleared and clears them; one that reads the cameras through their maps leaves that undone.
  bool remapped_a_frame() const {
    return !this->stitch_context_->scratch_needs_clear;
  }
};

// Whichever route a frame takes, and whichever the frame before it took, the pixels are the same.
// A frame that blends in the scratch leaves its panorama there, where the next frame's remap
// expects nothing outside its footprint; the earlier frame differs between two stitchers so that
// a clear left out would show. For it to show in every blend something has to read the first
// buffer past its footprint: the seam sits a pixel inside the first camera's edge, which sends a
// pyramid there, and the frame under test has a block of transparent pixels in camera 1 beyond
// that edge, which sends the one-level and alpha blends there for want of the pixel's owner.
//
// Each stitcher has a twin with no lone-tap table, which remaps the cameras before it blends
// them. A blend that reads the cameras through their maps remaps nothing, and has to write that
// twin's bytes on every route.
template <typename Pixel>
void check_output_routes_agree_n(bool compact_workspace, int batch = 1) {
  using hm::pano::BlendSettings;
  using Stitcher = TapProbe<Pixel, Pixel>;
  constexpr int n = 4;
  const int w = 97, h = 35, stride = 24, canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(n - 1));
  for (int i = 0; i + 1 < n; ++i)
    seam.colRange(i == 0 ? 0 : (i - 1) * stride + w - 1, i * stride + w - 1).setTo(i);
  std::vector<cv::Size> sizes(n, cv::Size(w, h));
  std::vector<cv::Point> positions;
  for (int i = 0; i < n; ++i)
    positions.emplace_back(stride * i, 0);
  const auto masks = make_masks(sizes, positions, seam);
  const size_t row_bytes = canvas_width * sizeof(Pixel);
  const int padded_pitch = static_cast<int>(row_bytes + 5 * sizeof(Pixel));
  hm::CudaMat<unsigned char> padded_rows(batch, padded_pitch, h);
  ASSERT_TRUE(padded_rows.is_valid());

  const auto run = [&](Stitcher& stitcher, OutputRoute route, int frame, cv::Mat* result) {
    std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
    std::vector<const hm::CudaMat<Pixel>*> ptrs;
    for (int i = 0; i < n; ++i) {
      std::vector<cv::Mat> images;
      for (int b = 0; b < batch; ++b) {
        cv::Mat host = make_pattern_image_f4(w, h, n * (frame + 3 * b) + i);
        // Canvas columns 100 to 104, which camera 1 owns and camera 0 does not reach.
        if (frame == 0 && i == 1)
          make_transparent(host, cv::Rect(76, 10, 5, 10));
        if (sizeof(Pixel) == 8)
          host.convertTo(host, CV_16FC4);
        images.push_back(host);
      }
      inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(images));
      ptrs.push_back(inputs.back().get());
    }
    std::unique_ptr<hm::CudaMat<Pixel>> canvas;
    if (route == OutputRoute::kOwned) {
      canvas = std::make_unique<hm::CudaMat<Pixel>>(batch, canvas_width, h);
      CUDA_CHECK(cudaMemset(canvas->data(), 0x5a, canvas->size()));
    }
    if (route == OutputRoute::kPadded) {
      CUDA_CHECK(cudaMemset(padded_rows.data(), 0x5a, padded_rows.size()));
      canvas = std::make_unique<hm::CudaMat<Pixel>>(
          hm::SurfaceInfo{canvas_width, h, padded_pitch, padded_rows.data()}, batch);
    }
    if (route == OutputRoute::kLarger) {
      canvas = std::make_unique<hm::CudaMat<Pixel>>(batch, canvas_width + 3, h + 1);
      CUDA_CHECK(cudaMemset(canvas->data(), 0x5a, canvas->size()));
    }
    const void* supplied = canvas ? canvas->data() : nullptr;
    auto out = stitcher.process(ptrs, 0, std::move(canvas), route == OutputRoute::kBorrowed);
    ASSERT_TRUE(out.ok()) << out.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto pano = out.ConsumeValueOrDie();
    if (supplied) {
      ASSERT_EQ(pano->data(), supplied);
    } else {
      ASSERT_FALSE(pano->owns_memory());
    }
    // Row by row, one image of the batch after another: download() does not follow a padded pitch,
    // and a larger canvas has the panorama in the top left corner of each of its images. Whatever
    // else a supplied canvas has room for - padding, or the extra columns and row - must still
    // hold what the caller put there.
    cv::Mat host(h * batch, canvas_width, sizeof(Pixel) == 8 ? CV_16FC4 : CV_32FC4);
    std::vector<unsigned char> surface(pano->size());
    CUDA_CHECK(cudaMemcpy(surface.data(), pano->data(), surface.size(), cudaMemcpyDeviceToHost));
    size_t written_outside = 0;
    for (int b = 0; b < batch; ++b) {
      for (int y = 0; y < pano->height(); ++y) {
        const unsigned char* row = surface.data() + (static_cast<size_t>(b) * pano->height() + y) * pano->pitch();
        if (y < h)
          std::memcpy(host.ptr(b * h + y), row, row_bytes);
        for (size_t i = y < h ? row_bytes : 0; supplied && i < static_cast<size_t>(pano->pitch()); ++i)
          written_outside += row[i] != 0x5a;
      }
    }
    EXPECT_EQ(written_outside, 0u) << "bytes outside the panorama in a " << route_name(route) << " canvas";
    *result = host;
  };

  const std::array<OutputRoute, 4> routes = {
      OutputRoute::kOwned, OutputRoute::kBorrowed, OutputRoute::kPadded, OutputRoute::kLarger};
  // Two levels is the shallowest pyramid, and the first depth at which a compact blend runs in
  // place over the first buffer.
  const std::vector<std::pair<const char*, BlendSettings>> blends = {
      {"one level", BlendSettings(1)},
      {"two levels", BlendSettings(2)},
      {"four levels", BlendSettings(4)},
      {"alpha", BlendSettings::Alpha(0.2f)}};
  for (const auto& [name, blend] : blends) {
    SCOPED_TRACE(name);
    std::vector<cv::Mat> results;
    std::vector<std::string> labels;
    // Every stitcher stays alive until the comparison, so none inherits another's scratch.
    std::vector<std::unique_ptr<Stitcher>> stitchers;
    for (const OutputRoute earlier : routes) {
      for (const OutputRoute later : routes) {
        for (const int earlier_frame : {1, 2}) {
          // With the lone-tap table and without it.
          for (const bool tapped : {true, false}) {
            stitchers.push_back(
                std::make_unique<Stitcher>(batch, blend, masks, /*minimize_blend=*/false, true, 0, compact_workspace));
            Stitcher& stitcher = *stitchers.back();
            ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
            // Only a backend with entry points that read the cameras through their maps builds a
            // table. Without one both stitchers of a pair remap first, and one of them is enough.
            const bool has_table = stitcher.blend_taps() != nullptr;
            ASSERT_EQ(has_table, (hm::kStitcherAlphaBlendRemaps<Pixel, Pixel>));
            if (!tapped && !has_table) {
              stitchers.pop_back();
              continue;
            }
            if (!tapped)
              stitcher.blend_taps().reset();
            cv::Mat ignored, result;
            run(stitcher, earlier, earlier_frame, &ignored);
            run(stitcher, later, 0, &result);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
            // The bytes do not say which way a stitcher went: one with a table that remaps first
            // all the same writes its twin's.
            EXPECT_EQ(stitcher.remapped_a_frame(), !(tapped && has_table));
            results.push_back(result);
            labels.push_back(
                std::string(route_name(later)) + " after frame " + std::to_string(earlier_frame) + " " +
                route_name(earlier) + (tapped ? "" : ", remapped first"));
          }
        }
      }
    }
    for (size_t i = 1; i < results.size(); ++i) {
      EXPECT_EQ(std::memcmp(results[0].data, results[i].data, results[0].total() * results[0].elemSize()), 0)
          << labels[i] << " differs from " << labels[0];
    }
  }
}

} // namespace

TEST(CudaPanoNOutputTest, EveryOutputRouteGivesTheSamePixelsFloat4) {
  check_output_routes_agree_n<float4>(/*compact_workspace=*/false);
}
TEST(CudaPanoNOutputTest, EveryOutputRouteGivesTheSamePixelsHalf4) {
  check_output_routes_agree_n<half4>(/*compact_workspace=*/false);
}
TEST(CudaPanoNOutputTest, EveryCompactOutputRouteGivesTheSamePixels) {
  check_output_routes_agree_n<float4>(/*compact_workspace=*/true);
}
TEST(CudaPanoNOutputTest, EveryCompactOutputRouteGivesTheSamePixelsHalf4) {
  check_output_routes_agree_n<half4>(/*compact_workspace=*/true);
}
TEST(CudaPanoNOutputTest, EveryOutputRouteGivesTheSamePixelsBatchOfTwo) {
  check_output_routes_agree_n<float4>(/*compact_workspace=*/false, /*batch=*/2);
  check_output_routes_agree_n<float4>(/*compact_workspace=*/true, /*batch=*/2);
}

namespace {

// How many unmapped columns and rows to put around a camera's maps.
struct MapBorder {
  int left, top, right, bottom;
};

// Surrounds a camera's maps with entries that have nothing to sample. The camera has to move up
// and left by as much for its samples to stay where they were.
void add_unmapped_border(cv::Mat& map_x, cv::Mat& map_y, const MapBorder& border) {
  constexpr uint16_t kUnmapped = 65535;
  for (cv::Mat* map : {&map_x, &map_y}) {
    cv::Mat bordered;
    cv::copyMakeBorder(
        *map,
        bordered,
        border.top,
        border.bottom,
        border.left,
        border.right,
        cv::BORDER_CONSTANT,
        cv::Scalar(kUnmapped));
    *map = bordered;
  }
}

// A stitcher tells its blend where each camera's image can be non-zero - the grid the camera's
// remap writes - and the pyramid below level 0 is built only there. Every other comparison in
// this file is between two stitchers that work that rectangle out the same way, so none of them
// would notice it a pixel short. This one stitches a frame from two sets of maps that differ only
// in how much unmapped border surrounds all but one of the cameras' samples. The border moves the
// rectangles and nothing else - an unmapped entry is remapped to the zero the scratch already
// holds - so the two panoramas have to agree byte for byte. A rectangle one pixel short costs the
// tight layout a column or a row of its pyramid, and the bordered layout only border.
//
// The fixture is built so that the loss shows. All but one of the cameras are blocks inside the
// last one, with every edge at an odd coordinate, where a rectangle one pixel short is one pixel
// short a level down as well. Across a band around the blocks the labels take turns from pixel
// to pixel. Four labels do not fit in a 2x2 block, so every camera has a say all over the band
// from level 2 down, and at level 1 on at least every other pixel; a level the pyramid cut short
// is not something the reconstruction puts back. The first camera and the last take turns as the
// one that fills the canvas, which makes each camera a block at least once. A minimized blend
// passes the same rectangles relative to its ROI. The canvas is wide enough for one to engage,
// and the band is far enough right and down for it to begin away from the canvas's corner, where
// a rectangle left in canvas coordinates is another rectangle.
//
// What this leaves out. A rectangle that is too large passes, the whole image included: the
// comparison shows that the rectangles the stitcher passes are not short, and not that it passes
// any at all. The camera that fills the canvas has the same maps in both layouts, so its own
// rectangle is not under test. The blocks lie inside the canvas and inside a minimized blend's
// ROI: a camera the ROI's edge cuts through is not compared. A compact workspace builds its
// first image's levels whole whatever it is told, so the compact runs say nothing of the first
// camera's rectangle. One frame, float4, a batch of one.
void check_extents_are_remap_footprints_n(bool minimize_blend, bool compact_workspace) {
  using Stitcher = hm::pano::cuda::CudaStitchPanoN<float4, float4>;
  constexpr int n = 4;
  const int canvas_width = 545, canvas_height = 201, levels = 4;
  // The blocks: columns [183, 223) of rows [165, 195), columns [203, 247) of rows [167, 197), and
  // columns [193, 229) of rows [163, 195).
  const std::array<cv::Rect, n - 1> blocks = {
      cv::Rect(183, 165, 40, 30), cv::Rect(203, 167, 44, 30), cv::Rect(193, 163, 36, 32)};
  const std::array<MapBorder, n - 1> borders = {MapBorder{3, 2, 5, 4}, MapBorder{1, 3, 2, 4}, MapBorder{2, 1, 3, 2}};
  const cv::Rect band(179, 160, 72, canvas_height - 160);
  for (const int filler : {n - 1, 0}) {
    SCOPED_TRACE(testing::Message() << "camera " << filler << " fills the canvas");
    // Outside the band every pixel is the canvas-wide camera's.
    cv::Mat seam(canvas_height, canvas_width, CV_8U, cv::Scalar(filler));
    for (int y = band.y; y < band.br().y; ++y) {
      for (int x = band.x; x < band.br().x; ++x)
        seam.at<uint8_t>(y, x) = static_cast<uint8_t>((x + y) % n);
    }
    std::vector<cv::Size> sizes(n);
    std::vector<cv::Point> positions(n);
    std::array<int, n> block_of;
    std::vector<cv::Mat> imgs;
    for (int i = 0, block = 0; i < n; ++i) {
      block_of[i] = i == filler ? -1 : block++;
      sizes[i] = i == filler ? cv::Size(canvas_width, canvas_height) : blocks[block_of[i]].size();
      positions[i] = i == filler ? cv::Point(0, 0) : blocks[block_of[i]].tl();
      imgs.push_back(make_pattern_image_f4(sizes[i].width, sizes[i].height, i));
    }
    const auto up = upload_inputs(imgs);
    std::vector<cv::Mat> results;
    for (const bool bordered : {false, true}) {
      ControlMasksN masks = make_masks(sizes, positions, seam);
      for (int i = 0; bordered && i < n; ++i) {
        if (i == filler)
          continue;
        const MapBorder& border = borders[block_of[i]];
        add_unmapped_border(masks.img_col[i], masks.img_row[i], border);
        masks.positions[i] = SpatialTiff{
            static_cast<float>(positions[i].x - border.left), static_cast<float>(positions[i].y - border.top)};
      }
      ASSERT_TRUE(masks.is_valid());
      Stitcher stitcher(1, levels, masks, minimize_blend, true, 0, compact_workspace);
      ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
      ASSERT_EQ(stitcher.minimizes_blend(), minimize_blend) << "fixture too small for the blend ROI to engage";
      // An ROI in the canvas's corner would make the rectangles relative to it the canvas's own.
      if (minimize_blend) {
        ASSERT_GT(stitcher.blend_roi_canvas().x, 0);
        ASSERT_GT(stitcher.blend_roi_canvas().y, 0);
      }
      auto out = stitcher.process(up.ptrs, /*stream=*/0, nullptr);
      ASSERT_TRUE(out.ok()) << out.status().message();
      CUDA_CHECK(cudaDeviceSynchronize());
      // Download before the stitcher goes: a compact result is a view onto its scratch.
      results.push_back(out.ConsumeValueOrDie()->download().clone());
    }
    ASSERT_EQ(results[0].cols, canvas_width);
    ASSERT_EQ(results[0].rows, canvas_height);
    ASSERT_EQ(results[0].size(), results[1].size());
    ASSERT_EQ(results[0].type(), results[1].type());
    EXPECT_EQ(std::memcmp(results[0].data, results[1].data, results[0].total() * results[0].elemSize()), 0)
        << "an unmapped border around the blocks changed the panorama";
  }
}

} // namespace

TEST(CudaPanoNExtentTest, UnmappedBorderAroundACameraChangesNothing) {
  check_extents_are_remap_footprints_n(/*minimize_blend=*/false, /*compact_workspace=*/false);
}
TEST(CudaPanoNExtentTest, UnmappedBorderAroundACameraChangesNothingMinimized) {
  check_extents_are_remap_footprints_n(/*minimize_blend=*/true, /*compact_workspace=*/false);
}
TEST(CudaPanoNExtentTest, UnmappedBorderAroundACameraChangesNothingCompact) {
  check_extents_are_remap_footprints_n(/*minimize_blend=*/false, /*compact_workspace=*/true);
  check_extents_are_remap_footprints_n(/*minimize_blend=*/true, /*compact_workspace=*/true);
}

namespace {

// The ways an 8-bit canvas gets a soft blend computed in floating point. A canvas the size of the
// panorama is written by the blend itself, which converts each pixel as it stores it - padded
// rows or not, and the canvas the stitcher allocates when it is handed none is one of those. A
// canvas of any other size gets the blend's scratch, converted by a copy.
enum class ConvertedRoute { kFitted, kPadded, kManaged, kLarger };

const char* route_name(ConvertedRoute route) {
  switch (route) {
    case ConvertedRoute::kFitted:
      return "fitted";
    case ConvertedRoute::kPadded:
      return "padded";
    case ConvertedRoute::kManaged:
      return "managed";
    default:
      return "larger";
  }
}

// Every value a byte holds, and nothing two cameras or two frames share.
cv::Mat make_pattern_image_u8(int w, int h, int idx) {
  cv::Mat img(h, w, CV_8UC4);
  for (int y = 0; y < h; ++y) {
    auto* row = img.ptr<cv::Vec4b>(y);
    for (int x = 0; x < w; ++x) {
      row[x][0] = static_cast<unsigned char>(x * 7 + y * 13 + idx * 37);
      row[x][1] = static_cast<unsigned char>(x * 11 + y * 5 + idx * 59);
      row[x][2] = static_cast<unsigned char>(x * 3 + y * 17 + idx * 83);
      row[x][3] = 255;
    }
  }
  return img;
}

// The stitcher, with a look at what it notes for the next frame's clear; see
// StitchingContextN::blend_wrote_scratch.
template <typename Compute>
struct ScratchWitness : TapProbe<uchar4, Compute> {
  using TapProbe<uchar4, Compute>::TapProbe;
  bool blend_wrote_scratch() const {
    return this->stitch_context_->blend_wrote_scratch;
  }
  // A blend with a lone-tap table reads the cameras through their remap maps. It remaps nothing,
  // so it clears nothing either.
  bool reads_through_maps() const {
    return this->stitch_context_->cudaBlendLoneTaps != nullptr;
  }
};

// As check_output_routes_agree_n(), for a pipeline whose canvas is not the compute type: the
// pixels do not depend on the route a frame takes or on the one the frame before it took. The
// blend that writes the canvas leaves cudaBlendOut alone and the copy route blends into it; in a
// compact workspace that is the first camera's scratch, and a compact Laplacian blend of more
// than one level runs over that either way, so each order leaves the next frame's remap a
// different buffer to start from.
//
// Pixels that do not depend on the route cannot say which one a frame took, and a stitcher that
// never let the blend write the canvas would pass on them. What says it is that note: after
// every frame it has to be what the frame's canvas and workspace call for. Only a compact
// workspace has anything to tell, and only with one level or the alpha blend: a standard one
// blends into a buffer no camera is remapped into, by either route, and a deeper compact
// pyramid writes the first camera's scratch by either.
//
// These frames are opaque, and three-channel compute would not know a transparent pixel if it
// had one, so no blend goes past the first camera's footprint for want of a pixel's owner. The
// fixture runs with two seams instead: one a pixel inside the first camera's edge, which sends a
// pyramid past it, and one that labels a pixel past that edge for the first camera, where a
// one-level blend reads its buffer as well. Four channels show what it finds: a clean pixel is
// transparent, and the blend takes the camera that covers it instead. With three, a stale pixel
// is the black an earlier frame read from the same place, and looks clean. The alpha blend gives
// a camera no weight where it has no coverage, and reads nothing there under either seam.
template <typename Compute>
void check_converted_routes_agree_n(bool compact_workspace, int batch = 1, int n = 4) {
  using hm::pano::BlendSettings;
  using Stitcher = ScratchWitness<Compute>;
  constexpr unsigned char stale = 0x5a;
  const int w = 97, h = 35, stride = 24, canvas_width = w + stride * (n - 1);
  std::vector<cv::Size> sizes(n, cv::Size(w, h));
  std::vector<cv::Point> positions;
  for (int i = 0; i < n; ++i)
    positions.emplace_back(stride * i, 0);
  const size_t row_bytes = canvas_width * sizeof(uchar4);
  const int padded_pitch = static_cast<int>(row_bytes + 5 * sizeof(uchar4));
  hm::CudaMat<unsigned char> padded_rows(batch, padded_pitch, h);
  ASSERT_TRUE(padded_rows.is_valid());

  const auto run = [&](Stitcher& stitcher, ConvertedRoute route, int frame, cv::Mat* result) {
    std::vector<std::unique_ptr<hm::CudaMat<uchar4>>> inputs;
    std::vector<const hm::CudaMat<uchar4>*> ptrs;
    for (int i = 0; i < n; ++i) {
      std::vector<cv::Mat> images;
      for (int b = 0; b < batch; ++b)
        images.push_back(make_pattern_image_u8(w, h, n * (frame + 3 * b) + i));
      inputs.push_back(std::make_unique<hm::CudaMat<uchar4>>(images));
      ptrs.push_back(inputs.back().get());
    }
    std::unique_ptr<hm::CudaMat<uchar4>> canvas;
    if (route == ConvertedRoute::kFitted)
      canvas = make_stale_canvas<uchar4>(canvas_width, h, batch);
    if (route == ConvertedRoute::kLarger)
      canvas = make_stale_canvas<uchar4>(canvas_width + 3, h + 2, batch);
    if (route == ConvertedRoute::kPadded) {
      CUDA_CHECK(cudaMemset(padded_rows.data(), stale, padded_rows.size()));
      canvas = std::make_unique<hm::CudaMat<uchar4>>(
          hm::SurfaceInfo{canvas_width, h, padded_pitch, padded_rows.data()}, batch);
    }
    const void* supplied = canvas ? canvas->data() : nullptr;
    auto out = stitcher.process(ptrs, 0, std::move(canvas));
    ASSERT_TRUE(out.ok()) << out.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto pano = out.ConsumeValueOrDie();
    if (supplied) {
      ASSERT_EQ(pano->data(), supplied);
    }
    ASSERT_EQ(pano->batch_size(), batch);
    // The whole canvas, padding included, to see what was left alone; row by row, one image of
    // the batch after another, because download() does not follow a padded pitch.
    cv::Mat all(pano->height() * batch, pano->pitch(), CV_8U);
    CUDA_CHECK(cudaMemcpy2D(
        all.data,
        all.step,
        pano->data(),
        pano->pitch(),
        pano->pitch(),
        pano->height() * batch,
        cudaMemcpyDeviceToHost));
    cv::Mat panorama(h * batch, static_cast<int>(row_bytes), CV_8U);
    cv::Mat margin = all.clone();
    for (int b = 0; b < batch; ++b) {
      const cv::Rect where(0, b * pano->height(), static_cast<int>(row_bytes), h);
      all(where).copyTo(panorama.rowRange(b * h, (b + 1) * h));
      margin(where).setTo(stale);
    }
    *result = panorama;
    if (route == ConvertedRoute::kManaged)
      return;
    // Nothing past the panorama: a larger canvas's margin, a padded one's padding.
    ASSERT_EQ(cv::countNonZero(margin != stale), 0) << route_name(route) << " canvas written outside the panorama";
  };

  const std::array<ConvertedRoute, 4> routes = {
      ConvertedRoute::kFitted, ConvertedRoute::kPadded, ConvertedRoute::kManaged, ConvertedRoute::kLarger};
  // Two levels is the shallowest pyramid, and the first depth at which a compact blend runs in
  // place over the first buffer.
  const std::vector<std::pair<const char*, BlendSettings>> blends = {
      {"one level", BlendSettings(1)},
      {"two levels", BlendSettings(2)},
      {"four levels", BlendSettings(4)},
      {"alpha", BlendSettings::Alpha(0.2f)}};
  // Camera i covers [i * stride, i * stride + w). Every label but the last stops one pixel short
  // of its owner's right edge, except that label 0 also gets a turn one pixel past its own.
  for (const int label_end : {w - 1, w + 1}) {
    cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(n - 1));
    for (int i = 0, begin = 0; i + 1 < n; ++i) {
      const int end = i == 0 ? label_end : i * stride + w - 1;
      seam.colRange(begin, end).setTo(i);
      begin = end;
    }
    const auto masks = make_masks(sizes, positions, seam);
    for (const auto& [name, blend] : blends) {
      SCOPED_TRACE(std::string(name) + (label_end > w ? ", label past the footprint" : ""));
      std::vector<cv::Mat> results;
      std::vector<std::string> labels;
      // Only a canvas of another size has its blend made in cudaBlendOut and copied over, and
      // only a compact workspace has the first camera's scratch for that buffer. There, a
      // pyramid of more than one level runs over the scratch wherever its result goes.
      const bool in_place = blend.mode == hm::pano::BlendMode::kLaplacian && blend.num_levels > 1;
      std::set<std::string> off_route;
      // A frame that remaps clears what the frame before it left in the scratch, so the flag is
      // that frame's own. One that reads the cameras through their maps clears nothing, and the flag
      // stays set once a frame has blended there.
      const auto note_route = [&](const Stitcher& stitcher, ConvertedRoute route, bool wrote_before) {
        const bool wrote = route == ConvertedRoute::kLarger || (wrote_before && stitcher.reads_through_maps());
        if (stitcher.blend_wrote_scratch() != (compact_workspace && (wrote || in_place)))
          off_route.insert(std::string(route_name(route)) + (stitcher.reads_through_maps() ? "" : ", remapped first"));
      };
      // Every stitcher stays alive until the comparison, so none inherits another's scratch.
      std::vector<std::unique_ptr<Stitcher>> stitchers;
      for (const ConvertedRoute earlier : routes) {
        for (const ConvertedRoute later : routes) {
          for (const int earlier_frame : {1, 2}) {
            // With the lone-tap table and without it.
            for (const bool tapped : {true, false}) {
              stitchers.push_back(
                  std::make_unique<Stitcher>(
                      batch, blend, masks, /*minimize_blend=*/false, true, 0, compact_workspace));
              Stitcher& stitcher = *stitchers.back();
              ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
              // Only a backend with entry points that read the cameras through their maps builds a
              // table. Without one both stitchers of a pair remap first, and one of them is enough.
              const bool has_table = stitcher.blend_taps() != nullptr;
              ASSERT_EQ(has_table, (hm::kStitcherAlphaBlendRemaps<uchar4, Compute>));
              if (!tapped && !has_table) {
                stitchers.pop_back();
                continue;
              }
              if (!tapped)
                stitcher.blend_taps().reset();
              cv::Mat ignored, result;
              run(stitcher, earlier, earlier_frame, &ignored);
              note_route(stitcher, earlier, false);
              run(stitcher, later, 0, &result);
              note_route(stitcher, later, earlier == ConvertedRoute::kLarger);
              ASSERT_FALSE(::testing::Test::HasFatalFailure());
              // The bytes do not say which way a stitcher went: one with a table that remaps first
              // all the same writes its twin's.
              EXPECT_EQ(stitcher.remapped_a_frame(), !(tapped && has_table));
              results.push_back(result);
              labels.push_back(
                  std::string(route_name(later)) + " after frame " + std::to_string(earlier_frame) + " " +
                  route_name(earlier) + (tapped ? "" : ", remapped first"));
            }
          }
        }
      }
      for (size_t i = 1; i < results.size(); ++i) {
        EXPECT_EQ(std::memcmp(results[0].data, results[i].data, results[0].total() * results[0].elemSize()), 0)
            << labels[i] << " differs from " << labels[0];
      }
      // The comparison would pass on canvases no route had written; a written pixel is opaque.
      std::vector<cv::Mat> planes;
      cv::split(results[0].reshape(4), planes);
      EXPECT_EQ(cv::countNonZero(planes[3] != 255), 0) << "pixels left unwritten in the panorama";
      EXPECT_TRUE(off_route.empty()) << "canvases whose blend took the other route: "
                                     << ::testing::PrintToString(off_route);
    }
  }
}

} // namespace

TEST(CudaPanoNOutputTest, EveryConvertedRouteGivesTheSamePixelsFloat4) {
  check_converted_routes_agree_n<float4>(/*compact_workspace=*/false);
}
TEST(CudaPanoNOutputTest, EveryConvertedRouteGivesTheSamePixelsHalf3) {
  check_converted_routes_agree_n<half3>(/*compact_workspace=*/false);
}
TEST(CudaPanoNOutputTest, EveryConvertedRouteGivesTheSamePixelsFloat3) {
  check_converted_routes_agree_n<float3>(/*compact_workspace=*/false);
}
// A compact workspace is where the route a frame took can be told, so every compute type that
// has the converting one gets a turn in it.
TEST(CudaPanoNOutputTest, EveryCompactConvertedRouteGivesTheSamePixels) {
  check_converted_routes_agree_n<float4>(/*compact_workspace=*/true);
  check_converted_routes_agree_n<half3>(/*compact_workspace=*/true);
  check_converted_routes_agree_n<float3>(/*compact_workspace=*/true);
}
TEST(CudaPanoNOutputTest, EveryConvertedRouteGivesTheSamePixelsBatchOfTwo) {
  check_converted_routes_agree_n<float4>(/*compact_workspace=*/false, /*batch=*/2);
  check_converted_routes_agree_n<half3>(/*compact_workspace=*/true, /*batch=*/2);
}
TEST(CudaPanoNOutputTest, EveryConvertedRouteGivesTheSamePixelsTwoAndThreeCameras) {
  check_converted_routes_agree_n<float3>(/*compact_workspace=*/false, /*batch=*/1, /*n=*/2);
  check_converted_routes_agree_n<float4>(/*compact_workspace=*/true, /*batch=*/1, /*n=*/3);
}
