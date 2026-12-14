#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cupano/gpu/gpu_runtime.h"
#include "cupano/pano/controlMasks.h"
#include "cupano/pano/cudaMat.h"
#include "cupano/pano/cudaPano.h"

using hm::CudaMat;
using hm::pano::ControlMasks;
using hm::pano::SpatialTiff;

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
      return (s.*(&Probe::stitch_context_))->remap_1_x != nullptr;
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
std::unique_ptr<hm::CudaMat<T>> make_stale_canvas(int width, int height, int batch = 1) {
  auto canvas = std::make_unique<hm::CudaMat<T>>(batch, width, height);
  EXPECT_EQ(cudaMemset(canvas->data(), 0x5a, canvas->size()), cudaSuccess);
  return canvas;
}

cv::Mat make_identity_map_x(int w, int h) {
  cv::Mat mx(h, w, CV_16U);
  for (int y = 0; y < h; ++y) {
    auto* row = mx.ptr<uint16_t>(y);
    for (int x = 0; x < w; ++x) {
      row[x] = static_cast<uint16_t>(x);
    }
  }
  return mx;
}

cv::Mat make_identity_map_y(int w, int h) {
  cv::Mat my(h, w, CV_16U);
  for (int y = 0; y < h; ++y) {
    auto* row = my.ptr<uint16_t>(y);
    for (int x = 0; x < w; ++x) {
      row[x] = static_cast<uint16_t>(y);
    }
  }
  return my;
}

cv::Mat make_pattern_image_f4(int w, int h, int idx) {
  cv::Mat img(h, w, CV_32FC4);
  for (int y = 0; y < h; ++y) {
    auto* row = img.ptr<cv::Vec4f>(y);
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

float max_abs_diff(const cv::Mat& a, const cv::Mat& b) {
  CV_Assert(a.size() == b.size());
  CV_Assert(a.type() == b.type());
  CV_Assert(a.type() == CV_32FC4);

  float max_d = 0.0f;
  for (int y = 0; y < a.rows; ++y) {
    const auto* ra = a.ptr<cv::Vec4f>(y);
    const auto* rb = b.ptr<cv::Vec4f>(y);
    for (int x = 0; x < a.cols; ++x) {
      for (int c = 0; c < 4; ++c) {
        max_d = std::max(max_d, std::abs(ra[x][c] - rb[x][c]));
      }
    }
  }
  return max_d;
}

void expect_mats_near(const cv::Mat& a, const cv::Mat& b, float tol) {
  ASSERT_EQ(a.size(), b.size());
  ASSERT_EQ(a.type(), b.type());
  EXPECT_LE(max_abs_diff(a, b), tol);
}

ControlMasks make_masks(int width, int height, int x2, const cv::Mat& seam) {
  ControlMasks masks;
  masks.img1_col = make_identity_map_x(width, height);
  masks.img1_row = make_identity_map_y(width, height);
  masks.img2_col = make_identity_map_x(width, height);
  masks.img2_row = make_identity_map_y(width, height);
  masks.whole_seam_mask_image = seam.clone();
  masks.positions = {
      SpatialTiff{0.0f, 0.0f},
      SpatialTiff{static_cast<float>(x2), 0.0f},
  };
  EXPECT_TRUE(masks.is_valid());
  return masks;
}

struct LevelSize {
  int width{0};
  int height{0};
};

LevelSize read_level_0_size(const std::filesystem::path& metadata_path) {
  std::ifstream input(metadata_path);
  EXPECT_TRUE(input.good()) << "Unable to open " << metadata_path.string();
  std::string line;
  while (std::getline(input, line)) {
    if (line.rfind("level_0=", 0) == 0) {
      const auto dims = line.substr(std::string("level_0=").size());
      const auto pos = dims.find('x');
      EXPECT_NE(pos, std::string::npos);
      return LevelSize{
          .width = std::stoi(dims.substr(0, pos)),
          .height = std::stoi(dims.substr(pos + 1)),
      };
    }
  }
  ADD_FAILURE() << "Missing level_0 entry in " << metadata_path.string();
  return {};
}

std::filesystem::path make_temp_dir(const std::string& label) {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() / (label + "_" + std::to_string(static_cast<long long>(stamp)));
  std::filesystem::create_directories(dir);
  return dir;
}

} // namespace

TEST(CudaPanoMaxOutputWidthTest, ConstructorScalesMasksBeforeCanvasAllocation) {
  constexpr int kWidth = 96;
  constexpr int kHeight = 32;
  constexpr int kX2 = 64;
  constexpr int kCanvasWidth = kWidth + kX2;
  constexpr int kMaxOutputWidth = kCanvasWidth / 2;

  cv::Mat seam(kHeight, kCanvasWidth, CV_8U, cv::Scalar(0));
  seam.colRange(0, kCanvasWidth / 2).setTo(1);
  ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);

  hm::pano::cuda::CudaStitchPano<float4, float4> pano(
      /*batch_size=*/1,
      /*num_levels=*/0,
      masks,
      /*quiet=*/true,
      /*minimize_blend=*/true,
      /*max_output_width=*/kMaxOutputWidth);

  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  EXPECT_EQ(pano.canvas_width(), kMaxOutputWidth);
  EXPECT_EQ(pano.canvas_height(), kHeight / 2);
  EXPECT_EQ(masks.canvas_width(), static_cast<size_t>(kCanvasWidth));
  EXPECT_EQ(masks.canvas_height(), static_cast<size_t>(kHeight));
}

TEST(CudaPanoMinimizeBlendTest, TwoImageFlagChangesWorkspaceSizeAndPreservesOutput) {
  constexpr int kWidth = 384;
  constexpr int kHeight = 64;
  constexpr int kX2 = 192;
  constexpr int kLevels = 4;
  const int canvas_width = kWidth + kX2;

  cv::Mat seam(kHeight, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, canvas_width / 2).setTo(1);
  ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);

  CudaMat<float4> input_left(make_pattern_image_f4(kWidth, kHeight, 0));
  CudaMat<float4> input_right(make_pattern_image_f4(kWidth, kHeight, 1));

  hm::pano::cuda::CudaStitchPano<float4, float4> pano_full(
      /*batch_size=*/1,
      /*num_levels=*/kLevels,
      masks,
      /*quiet=*/true,
      /*minimize_blend=*/false);
  hm::pano::cuda::CudaStitchPano<float4, float4> pano_mini(
      /*batch_size=*/1,
      /*num_levels=*/kLevels,
      masks,
      /*quiet=*/true,
      /*minimize_blend=*/true);

  ASSERT_TRUE(pano_full.status().ok()) << pano_full.status().message();
  ASSERT_TRUE(pano_mini.status().ok()) << pano_mini.status().message();

  auto canvas_full = make_stale_canvas<float4>(pano_full.canvas_width(), pano_full.canvas_height());
  auto canvas_mini = make_stale_canvas<float4>(pano_mini.canvas_width(), pano_mini.canvas_height());

  auto out_full_or = pano_full.process(input_left, input_right, /*stream=*/0, std::move(canvas_full));
  ASSERT_TRUE(out_full_or.ok()) << out_full_or.status().message();
  auto out_mini_or = pano_mini.process(input_left, input_right, /*stream=*/0, std::move(canvas_mini));
  ASSERT_TRUE(out_mini_or.ok()) << out_mini_or.status().message();

  CUDA_CHECK(cudaDeviceSynchronize());

  const cv::Mat out_full = out_full_or.ConsumeValueOrDie()->download();
  const cv::Mat out_mini = out_mini_or.ConsumeValueOrDie()->download();
  expect_mats_near(out_full, out_mini, kTol);

  const auto full_dir = make_temp_dir("cuda_pano_full");
  const auto mini_dir = make_temp_dir("cuda_pano_mini");
  const auto cleanup = [&]() {
    std::error_code ec;
    std::filesystem::remove_all(full_dir, ec);
    std::filesystem::remove_all(mini_dir, ec);
  };

  ASSERT_TRUE(pano_full.dump_soft_blend_pyramid(input_left, input_right, full_dir.string(), /*stream=*/0).ok());
  ASSERT_TRUE(pano_mini.dump_soft_blend_pyramid(input_left, input_right, mini_dir.string(), /*stream=*/0).ok());

  const LevelSize full_size = read_level_0_size(full_dir / "metadata.txt");
  const LevelSize mini_size = read_level_0_size(mini_dir / "metadata.txt");
  EXPECT_EQ(full_size.width, canvas_width);
  EXPECT_EQ(full_size.height, kHeight);
  EXPECT_LT(mini_size.width, full_size.width);
  EXPECT_EQ(mini_size.height, kHeight);

  cleanup();
}

TEST(CudaPanoMinimizeBlendTest, CroppedUcharComputeSeamIsContiguous) {
  constexpr int kWidth = 384;
  constexpr int kHeight = 64;
  constexpr int kX2 = 192;
  constexpr int kLevels = 4;
  const int canvas_width = kWidth + kX2;

  cv::Mat seam(kHeight, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, canvas_width / 2).setTo(1);
  ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);

  hm::pano::cuda::CudaStitchPano<uchar3, uchar3> pano(
      /*batch_size=*/1,
      /*num_levels=*/kLevels,
      masks,
      /*quiet=*/true,
      /*minimize_blend=*/true);

  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  EXPECT_TRUE(pano.minimizes_blend());
}

TEST(CudaPanoMinimizeBlendTest, NoOverlapFallsBackToFullCanvasBlend) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 32;
  constexpr int kCanvasWidth = kWidth * 2;
  constexpr int kLevels = 2;

  for (const bool reversed_order : {false, true}) {
    SCOPED_TRACE(reversed_order ? "reversed disjoint ordering" : "left-to-right disjoint ordering");
    const int x1 = reversed_order ? kWidth : 0;
    const int x2 = reversed_order ? 0 : kWidth;

    cv::Mat seam(kHeight, kCanvasWidth, CV_8U, cv::Scalar(0));
    seam.colRange(x1, x1 + kWidth).setTo(1);
    ControlMasks masks = make_masks(kWidth, kHeight, x2, seam);
    masks.positions[0].xpos = static_cast<float>(x1);

    const cv::Mat host_image_1 = make_pattern_image_f4(kWidth, kHeight, 0);
    const cv::Mat host_image_2 = make_pattern_image_f4(kWidth, kHeight, 1);
    CudaMat<float4> input_image_1(host_image_1);
    CudaMat<float4> input_image_2(host_image_2);

    hm::pano::cuda::CudaStitchPano<float4, float4> pano_hard(
        /*batch_size=*/1,
        /*num_levels=*/0,
        masks,
        /*quiet=*/true,
        /*minimize_blend=*/true);
    hm::pano::cuda::CudaStitchPano<float4, float4> pano_full(
        /*batch_size=*/1,
        /*num_levels=*/kLevels,
        masks,
        /*quiet=*/true,
        /*minimize_blend=*/false);
    hm::pano::cuda::CudaStitchPano<float4, float4> pano_requested_mini(
        /*batch_size=*/1,
        /*num_levels=*/kLevels,
        masks,
        /*quiet=*/true,
        /*minimize_blend=*/true);

    ASSERT_TRUE(pano_hard.status().ok()) << pano_hard.status().message();
    ASSERT_TRUE(pano_full.status().ok()) << pano_full.status().message();
    ASSERT_TRUE(pano_requested_mini.status().ok()) << pano_requested_mini.status().message();

    auto hard_canvas = make_stale_canvas<float4>(pano_hard.canvas_width(), pano_hard.canvas_height());
    auto full_canvas = make_stale_canvas<float4>(pano_full.canvas_width(), pano_full.canvas_height());
    auto requested_mini_canvas =
        make_stale_canvas<float4>(pano_requested_mini.canvas_width(), pano_requested_mini.canvas_height());

    auto hard_out_or = pano_hard.process(input_image_1, input_image_2, /*stream=*/0, std::move(hard_canvas));
    ASSERT_TRUE(hard_out_or.ok()) << hard_out_or.status().message();
    auto full_out_or = pano_full.process(input_image_1, input_image_2, /*stream=*/0, std::move(full_canvas));
    ASSERT_TRUE(full_out_or.ok()) << full_out_or.status().message();
    auto requested_mini_out_or =
        pano_requested_mini.process(input_image_1, input_image_2, /*stream=*/0, std::move(requested_mini_canvas));
    ASSERT_TRUE(requested_mini_out_or.ok()) << requested_mini_out_or.status().message();

    CUDA_CHECK(cudaDeviceSynchronize());

    const cv::Mat hard_out = hard_out_or.ConsumeValueOrDie()->download();
    const cv::Mat full_out = full_out_or.ConsumeValueOrDie()->download();
    const cv::Mat requested_mini_out = requested_mini_out_or.ConsumeValueOrDie()->download();
    cv::Mat expected_hard(kHeight, kCanvasWidth, CV_32FC4, cv::Scalar(0, 0, 0, 0));
    host_image_1.copyTo(expected_hard.colRange(x1, x1 + kWidth));
    host_image_2.copyTo(expected_hard.colRange(x2, x2 + kWidth));
    expect_mats_near(hard_out, expected_hard, kTol);
    expect_mats_near(requested_mini_out, full_out, kTol);

    const auto fallback_dir =
        make_temp_dir(reversed_order ? "cuda_pano_no_overlap_fallback_reversed" : "cuda_pano_no_overlap_fallback");
    ASSERT_TRUE(
        pano_requested_mini.dump_soft_blend_pyramid(input_image_1, input_image_2, fallback_dir.string(), /*stream=*/0)
            .ok());
    const LevelSize fallback_size = read_level_0_size(fallback_dir / "metadata.txt");
    EXPECT_EQ(fallback_size.width, kCanvasWidth);
    EXPECT_EQ(fallback_size.height, kHeight);
    std::error_code ec;
    std::filesystem::remove_all(fallback_dir, ec);
  }
}

namespace {
template <typename Pixel>
void check_compact_borrowed_2(
    bool compact_workspace = true,
    bool minimize_blend = false,
    bool supplied_output = false) {
  const int w = minimize_blend ? 513 : 97, h = 35, n = 2;
  const int stride = minimize_blend ? 400 : 24;
  const int canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int x = 0; x < canvas_width; ++x)
    seam.col(x).setTo(x < canvas_width / 2 ? 1 : 0);
  auto masks = make_masks(w, h, stride, seam);
  for (int levels : {0, 1, 4}) {
    hm::pano::cuda::CudaStitchPano<Pixel, Pixel> reference(1, levels, masks, true, minimize_blend, 0, false);
    hm::pano::cuda::CudaStitchPano<Pixel, Pixel> compact(1, levels, masks, true, minimize_blend, 0, compact_workspace);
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
      auto expected = reference.process(*inputs[0], *inputs[1], 0, nullptr);
      ASSERT_TRUE(expected.ok()) << expected.status().message();
      auto canvas = supplied_output ? make_stale_canvas<Pixel>(canvas_width, h) : nullptr;
      const auto* supplied_pointer = canvas ? canvas->data() : nullptr;
      auto actual =
          compact.process(*inputs[0], *inputs[1], 0, std::move(canvas), /*borrow_workspace_output=*/!compact_workspace);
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

// Lock-step guard for the soft-seam mask scalar depth (see cudaPanoN's equivalent). A binary mask
// blended at a single level picks exactly one contributor per pixel, so it must reproduce the
// hard-seam kernel byte for byte. This fails if the mask is ever uploaded at a depth the blend
// kernel does not read it at.
template <typename Pixel>
void check_single_level_matches_hard_seam_2() {
  constexpr int w = 97, h = 35, n = 2, stride = 24;
  constexpr int canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  // Label 1 owns image 1 (footprint [0, w)), label 0 owns image 2 (footprint [stride, canvas)).
  for (int x = 0; x < canvas_width; ++x)
    seam.col(x).setTo(x < canvas_width / 2 ? 1 : 0);
  for (int x = 0; x < canvas_width; ++x) {
    if (seam.at<uint8_t>(0, x) == 1) {
      ASSERT_LT(x, w) << "image 1 label extends past its footprint at x=" << x;
    } else {
      ASSERT_GE(x, stride) << "image 2 label starts before its footprint at x=" << x;
    }
  }
  auto masks = make_masks(w, h, stride, seam);

  hm::pano::cuda::CudaStitchPano<Pixel, Pixel> hard(
      1,
      /*num_levels=*/0,
      masks,
      /*quiet=*/true,
      /*minimize_blend=*/false,
      /*max_output_width=*/0,
      /*compact_workspace=*/false);
  hm::pano::cuda::CudaStitchPano<Pixel, Pixel> soft(
      1,
      /*num_levels=*/1,
      masks,
      /*quiet=*/true,
      /*minimize_blend=*/false,
      /*max_output_width=*/0,
      /*compact_workspace=*/false);
  ASSERT_TRUE(hard.status().ok()) << hard.status().message();
  ASSERT_TRUE(soft.status().ok()) << soft.status().message();

  std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
  for (int i = 0; i < n; ++i) {
    cv::Mat host = make_pattern_image_f4(w, h, i);
    if (sizeof(Pixel) == 8)
      host.convertTo(host, CV_16FC4);
    inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
  }

  auto hard_out =
      hard.process(*inputs[0], *inputs[1], 0, make_stale_canvas<Pixel>(hard.canvas_width(), hard.canvas_height()));
  ASSERT_TRUE(hard_out.ok()) << hard_out.status().message();
  auto soft_out =
      soft.process(*inputs[0], *inputs[1], 0, make_stale_canvas<Pixel>(soft.canvas_width(), soft.canvas_height()));
  ASSERT_TRUE(soft_out.ok()) << soft_out.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());

  cv::Mat a = hard_out.ConsumeValueOrDie()->download();
  cv::Mat b = soft_out.ConsumeValueOrDie()->download();
  ASSERT_EQ(a.cols, canvas_width);
  ASSERT_EQ(a.rows, h);
  ASSERT_EQ(a.size(), b.size());
  ASSERT_EQ(a.type(), b.type());
  const size_t bytes = a.total() * a.elemSize();
  ASSERT_EQ(bytes, b.total() * b.elemSize());
  if (std::memcmp(a.data, b.data, bytes) != 0) {
    size_t first = 0;
    while (first < bytes && a.data[first] == b.data[first])
      ++first;
    const size_t pixel = first / a.elemSize();
    ADD_FAILURE() << "hard and binary single-level output differ at byte " << first << " (pixel " << pixel % a.cols
                  << "," << pixel / a.cols << "), hard=" << int(a.data[first]) << " soft=" << int(b.data[first]);
  }
}
} // namespace
TEST(CudaPanoSeamMaskTest, SingleLevelMatchesHardSeamFloat4) {
  check_single_level_matches_hard_seam_2<float4>();
}
TEST(CudaPanoSeamMaskTest, SingleLevelMatchesHardSeamHalf4) {
  check_single_level_matches_hard_seam_2<half4>();
}
TEST(CudaPanoCompactTest, BorrowedOutputMatchesOwnedFloat4) {
  check_compact_borrowed_2<float4>();
}
TEST(CudaPanoCompactTest, BorrowedOutputMatchesOwnedHalf4) {
  check_compact_borrowed_2<half4>();
}

TEST(CudaPanoOutputTest, StandardWorkspaceBorrowedOutputMatchesOwnedFloat4) {
  check_compact_borrowed_2<float4>(false);
}
TEST(CudaPanoOutputTest, StandardWorkspaceBorrowedOutputMatchesOwnedHalf4) {
  check_compact_borrowed_2<half4>(false);
}
TEST(CudaPanoOutputTest, BorrowRequestKeepsMinimizedOutputOwned) {
  check_compact_borrowed_2<half4>(false, true);
}
TEST(CudaPanoOutputTest, BorrowRequestPreservesSuppliedCanvas) {
  check_compact_borrowed_2<half4>(false, false, true);
}

TEST(CudaPanoCompactTest, InvalidContextDumpReturnsError) {
  hm::pano::cuda::CudaStitchPano<half4, half4> pano(1, 4, ControlMasks{}, true, false, 0, true);
  EXPECT_FALSE(pano.status().ok());
  EXPECT_FALSE(pano.dump_soft_blend_pyramid("/unused-invalid-context", nullptr).ok());
}

namespace {

using hm::pano::BlendSettings;

// Two overlapping cameras with the seam inside the overlap, so the crossfade has data on both
// sides. Label 1 owns image 1, label 0 owns image 2.
ControlMasks make_overlap_masks(int w, int h, int stride, int seam_x) {
  const int canvas_width = w + stride;
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, seam_x).setTo(1);
  return make_masks(w, h, stride, seam);
}

template <typename Pixel>
std::unique_ptr<hm::CudaMat<Pixel>> upload(const cv::Mat& host_f4) {
  cv::Mat host = host_f4.clone();
  if (sizeof(Pixel) == 8)
    host.convertTo(host, CV_16FC4);
  return std::make_unique<hm::CudaMat<Pixel>>(host);
}

cv::Mat run_two(const ControlMasks& masks, BlendSettings blend, bool minimize_blend, const std::vector<cv::Mat>& imgs) {
  hm::pano::cuda::CudaStitchPano<float4, float4> pano(1, blend, masks, true, minimize_blend, 0, false);
  EXPECT_TRUE(pano.status().ok()) << pano.status().message();
  if (!pano.status().ok())
    return {};
  auto a = upload<float4>(imgs[0]);
  auto b = upload<float4>(imgs[1]);
  auto out = pano.process(*a, *b, 0, make_stale_canvas<float4>(pano.canvas_width(), pano.canvas_height()));
  EXPECT_TRUE(out.ok()) << out.status().message();
  if (!out.ok())
    return {};
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return out.ConsumeValueOrDie()->download();
}

} // namespace

TEST(CudaPanoAlphaTest, RejectsIntegralCompute) {
  const ControlMasks masks = make_overlap_masks(97, 35, 24, 60);
  hm::pano::cuda::CudaStitchPano<uchar3, uchar3> pano(1, BlendSettings::Alpha(0.2f), masks, true, false);
  EXPECT_EQ(pano.status().code(), cudaErrorNotSupported);
}

// A zero-width feather must reproduce the hard seam exactly.
TEST(CudaPanoAlphaTest, ZeroFeatherMatchesHardSeam) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 60);
  const std::vector<cv::Mat> imgs = {make_pattern_image_f4(w, h, 0), make_pattern_image_f4(w, h, 1)};

  const cv::Mat hard = run_two(masks, BlendSettings::HardSeam(), false, imgs);
  const cv::Mat alpha = run_two(masks, BlendSettings::Alpha(0.0f), false, imgs);
  ASSERT_FALSE(hard.empty());
  ASSERT_FALSE(alpha.empty());
  ASSERT_EQ(hard.total() * hard.elemSize(), alpha.total() * alpha.elemSize());
  EXPECT_EQ(std::memcmp(hard.data, alpha.data, hard.total() * hard.elemSize()), 0);
}

// A convex combination of identical inputs must return that input untouched.
TEST(CudaPanoAlphaTest, ConstantInputIsPreservedExactly) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 60);
  const cv::Vec4f colour(30.0f, 120.0f, 200.0f, 255.0f);
  const std::vector<cv::Mat> imgs = {cv::Mat(h, w, CV_32FC4, colour), cv::Mat(h, w, CV_32FC4, colour)};

  const cv::Mat out = run_two(masks, BlendSettings::Alpha(0.2f), false, imgs);
  ASSERT_FALSE(out.empty());
  for (int y = 0; y < out.rows; ++y) {
    const cv::Vec4f* row = out.ptr<cv::Vec4f>(y);
    for (int x = 0; x < out.cols; ++x) {
      if (row[x][3] == 0.0f)
        continue;
      for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(row[x][c], colour[c], 1e-3f) << "(" << x << "," << y << ") ch " << c;
      }
    }
  }
}

// The crossfade must exist, and must stay near the seam.
TEST(CudaPanoAlphaTest, FeatherChangesOnlyTheSeamBand) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 60);
  const std::vector<cv::Mat> imgs = {make_pattern_image_f4(w, h, 1), make_pattern_image_f4(w, h, 2)};

  const cv::Mat hard = run_two(masks, BlendSettings::HardSeam(), false, imgs);
  const cv::Mat alpha = run_two(masks, BlendSettings::Alpha(0.15f), false, imgs);
  ASSERT_FALSE(hard.empty());
  ASSERT_FALSE(alpha.empty());

  size_t differing = 0;
  for (int y = 0; y < hard.rows; ++y) {
    const cv::Vec4f* a = hard.ptr<cv::Vec4f>(y);
    const cv::Vec4f* b = alpha.ptr<cv::Vec4f>(y);
    for (int x = 0; x < hard.cols; ++x) {
      if (std::abs(a[x][0] - b[x][0]) > 1e-3f)
        ++differing;
    }
  }
  EXPECT_GT(differing, 0u) << "alpha mode produced no crossfade at all";
  EXPECT_LT(differing, hard.total() / 2) << "the crossfade should be confined to the seam band";
}

TEST(CudaPanoAlphaTest, MinimizeBlendMatchesFullCanvas) {
  // Wide enough that select_regions does not reject the ROI for covering most of the canvas.
  constexpr int w = 2000, h = 200, stride = 900;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 1400);
  const std::vector<cv::Mat> imgs = {make_pattern_image_f4(w, h, 0), make_pattern_image_f4(w, h, 1)};

  {
    hm::pano::cuda::CudaStitchPano<float4, float4> probe(1, BlendSettings::Alpha(0.1f), masks, true, true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_TRUE(probe.minimizes_blend()) << "fixture too small for the blend ROI to engage";
  }
  const cv::Mat full = run_two(masks, BlendSettings::Alpha(0.1f), false, imgs);
  const cv::Mat mini = run_two(masks, BlendSettings::Alpha(0.1f), true, imgs);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// The guard and the ROI padding are written out per stitcher rather than shared, so the N-camera
// coverage does not protect this path.

// Correcting a coverage hole moves a seam to its edge. The guard only inspects pixels outside the
// write ROI, so a hole that lands inside it passes, and the crossfade from the moved seam then
// runs outside a ROI derived from the labels handed in.
TEST(CudaPanoAlphaTest, MinimizeBlendCoversASeamTheCorrectionMovedInsideTheWriteRoi) {
  constexpr int w = 3400, h = 400, seam_x = 1700;
  // Both cameras blanket, so the corrected labels differ from the originals exactly over the hole.
  cv::Mat seam(h, w, CV_8U, cv::Scalar(0));
  seam.colRange(0, seam_x).setTo(1);
  ControlMasks masks = make_masks(w, h, 0, seam);
  // Alpha(0.05) asks for 170 px, so the pad is 128 and the write ROI starts at 1572. Label 1 owns
  // x < 1700, so the hole goes in image 1, starting on the ROI's first column.
  masks.img1_col(cv::Rect(1572, 0, 60, h)).setTo(65535);
  masks.img1_row(cv::Rect(1572, 0, 60, h)).setTo(65535);
  const std::vector<cv::Mat> imgs = {make_pattern_image_f4(w, h, 0), make_pattern_image_f4(w, h, 1)};

  const BlendSettings blend = BlendSettings::Alpha(0.05f);
  {
    hm::pano::cuda::CudaStitchPano<float4, float4> probe(1, blend, masks, true, true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_TRUE(probe.minimizes_blend()) << "the hole must stay inside the write ROI, not trip the guard";
  }
  const cv::Mat full = run_two(masks, blend, false, imgs);
  const cv::Mat mini = run_two(masks, blend, true, imgs);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// Outside the write ROI the minimized path keeps the hard baseline, which is remapped from the
// labels handed in. Where the labelled camera has no data there, minimizing has to be abandoned.
TEST(CudaPanoAlphaTest, MinimizeBlendBailsWhenTheHardBaselineHasNoDataOutsideTheWriteRoi) {
  constexpr int w = 2000, h = 200, stride = 900, seam_x = 1700;
  ControlMasks masks = make_overlap_masks(w, h, stride, seam_x);
  // Label 0 owns x >= 1700 and is image 2, which starts at 900. The hole begins at the seam so
  // the corrected seam moves to its far edge and most of the hole stays outside the ROI.
  masks.img2_col(cv::Rect(seam_x - stride, 0, 700, h)).setTo(65535);
  masks.img2_row(cv::Rect(seam_x - stride, 0, 700, h)).setTo(65535);
  const std::vector<cv::Mat> imgs = {make_pattern_image_f4(w, h, 0), make_pattern_image_f4(w, h, 1)};

  const BlendSettings blend = BlendSettings::Alpha(0.05f);
  // The blend it falls back on covers the whole canvas, and reads the cameras the way a blend
  // that was never asked to minimize does. So does a pyramid in its place, whose first level
  // then comes from the frames as well.
  for (const BlendSettings& probed : {blend, BlendSettings(3)}) {
    hm::pano::cuda::CudaStitchPano<float4, float4> probe(1, probed, masks, true, /*minimize_blend=*/true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_FALSE(probe.minimizes_blend()) << "the hole was meant to trip the guard";
    EXPECT_EQ(has_lone_taps(probe), (hm::kStitcherAlphaBlendRemaps<float4, float4>));
  }
  const cv::Mat full = run_two(masks, blend, false, imgs);
  const cv::Mat mini = run_two(masks, blend, true, imgs);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// The seam maximum is not an upper bound on where the band reaches, so the ROI pads from the
// request. A port of the N fixture: canvas height matters, because at 200 rows the coverage
// distance saturates and the cap pins the radius below overlap_padding whatever the fraction is.
TEST(CudaPanoAlphaTest, MinimizeBlendMatchesFullCanvasWhenTheSeamIsPinchedButTheBandIsNot) {
  constexpr int canvas_w = 1200, h = 900, seam_x = 600, seam_w = 5;
  // Image 1 blankets; image 2 is a narrower window whose left edge sits just left of the seam.
  cv::Mat seam(h, canvas_w, CV_8U, cv::Scalar(1));
  seam.colRange(seam_x, seam_x + seam_w).setTo(0);
  ControlMasks masks;
  masks.img1_col = make_identity_map_x(canvas_w, h);
  masks.img1_row = make_identity_map_y(canvas_w, h);
  masks.img2_col = make_identity_map_x(605, h);
  masks.img2_row = make_identity_map_y(605, h);
  masks.whole_seam_mask_image = seam;
  masks.positions = {SpatialTiff{0.0f, 0.0f}, SpatialTiff{595.0f, 0.0f}};
  ASSERT_TRUE(masks.is_valid());
  const std::vector<cv::Mat> imgs = {make_pattern_image_f4(canvas_w, h, 0), make_pattern_image_f4(605, h, 1)};

  // narrowest = 605, so 0.9 asks for 544.5 and max_px clamps it to 512 against a 22 px seam.
  const BlendSettings blend = BlendSettings::Alpha(0.9f);
  {
    hm::pano::cuda::CudaStitchPano<float4, float4> probe(1, blend, masks, true, true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_TRUE(probe.minimizes_blend()) << "fixture too small for the blend ROI to engage";
  }
  const cv::Mat full = run_two(masks, blend, false, imgs);
  const cv::Mat mini = run_two(masks, blend, true, imgs);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// The guard has to read the labels handed in, not the corrected ones. A hole flush to the canvas
// edge leaves part of itself outside even the corrected-label ROI, so a guard reading corrected
// labels passes there (the correction found a covering owner) while the hard baseline it protects
// still has no data.
TEST(CudaPanoAlphaTest, MinimizeBlendGuardReadsTheLabelsTheHardBaselineWasBuiltFrom) {
  constexpr int w = 3400, h = 400, seam_x = 1700;
  cv::Mat seam(h, w, CV_8U, cv::Scalar(0));
  seam.colRange(0, seam_x).setTo(1);
  ControlMasks masks = make_masks(w, h, 0, seam);
  // Label 0 owns x >= 1700 and is image 2. The hole runs to the right canvas edge.
  masks.img2_col(cv::Rect(w - 400, 0, 400, h)).setTo(65535);
  masks.img2_row(cv::Rect(w - 400, 0, 400, h)).setTo(65535);
  const std::vector<cv::Mat> imgs = {make_pattern_image_f4(w, h, 0), make_pattern_image_f4(w, h, 1)};

  const BlendSettings blend = BlendSettings::Alpha(0.05f);
  // The blend it falls back on covers the whole canvas, and reads the cameras the way a blend
  // that was never asked to minimize does. So does a pyramid in its place, whose first level
  // then comes from the frames as well.
  for (const BlendSettings& probed : {blend, BlendSettings(3)}) {
    hm::pano::cuda::CudaStitchPano<float4, float4> probe(1, probed, masks, true, /*minimize_blend=*/true);
    ASSERT_TRUE(probe.status().ok()) << probe.status().message();
    ASSERT_FALSE(probe.minimizes_blend()) << "the hole was meant to trip the guard";
    EXPECT_EQ(has_lone_taps(probe), (hm::kStitcherAlphaBlendRemaps<float4, float4>));
  }
  const cv::Mat full = run_two(masks, blend, false, imgs);
  const cv::Mat mini = run_two(masks, blend, true, imgs);
  ASSERT_FALSE(full.empty());
  ASSERT_FALSE(mini.empty());
  expect_mats_near(full, mini, kTol);
}

// Alpha mode builds no Laplacian context, so the managed-output path must not reach for one.
TEST(CudaPanoAlphaTest, CompactManagedOutputWorks) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 60);
  hm::pano::cuda::CudaStitchPano<float4, float4> reference(
      1, BlendSettings::Alpha(0.12f), masks, true, false, 0, false);
  hm::pano::cuda::CudaStitchPano<float4, float4> compact(1, BlendSettings::Alpha(0.12f), masks, true, false, 0, true);
  ASSERT_TRUE(reference.status().ok()) << reference.status().message();
  ASSERT_TRUE(compact.status().ok()) << compact.status().message();
  EXPECT_GT(reference.feather_radius_px(), 0.0f);

  auto a = upload<float4>(make_pattern_image_f4(w, h, 0));
  auto b = upload<float4>(make_pattern_image_f4(w, h, 1));
  auto expected = reference.process(*a, *b, 0, nullptr);
  ASSERT_TRUE(expected.ok()) << expected.status().message();
  auto actual = compact.process(*a, *b, 0, nullptr);
  ASSERT_TRUE(actual.ok()) << actual.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());
  cv::Mat owned = expected.ConsumeValueOrDie()->download();
  cv::Mat borrowed = actual.ConsumeValueOrDie()->download();
  ASSERT_EQ(owned.total() * owned.elemSize(), borrowed.total() * borrowed.elemSize());
  EXPECT_EQ(std::memcmp(owned.data, borrowed.data, owned.total() * owned.elemSize()), 0);
}

// The pyramid dump is Laplacian-only and must refuse rather than dereference a missing context.
TEST(CudaPanoAlphaTest, PyramidDumpRejectsAlphaMode) {
  constexpr int w = 64, h = 24, stride = 16;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 40);
  hm::pano::cuda::CudaStitchPano<float4, float4> pano(1, BlendSettings::Alpha(0.1f), masks, true, false, 0, false);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  EXPECT_FALSE(pano.dump_soft_blend_pyramid("/unused-alpha-mode", /*stream=*/0).ok());
  auto a = upload<float4>(make_pattern_image_f4(w, h, 0));
  auto b = upload<float4>(make_pattern_image_f4(w, h, 1));
  EXPECT_FALSE(pano.dump_soft_blend_pyramid(*a, *b, "/unused-alpha-mode", /*stream=*/0).ok());
  EXPECT_TRUE(pano.status().ok());
}

// hstream's fp16 path is CudaStitchPano<uchar4, half3>: three-channel compute, where the blend
// kernel does not drop zero-alpha contributors, so nothing but the weights stops a camera
// contributing outside its own footprint. It does not catch a field that fails to sum to one -
// the two-image kernel takes a single-channel mask and synthesizes 1-m, so the output is a convex
// combination whatever the host field summed to; normalization is pinned in featherMask_test
// instead. Nor does it catch black leakage: the seam ramp saturates well inside both footprints
// here, so nothing reaches an edge. What it pins is that the fp16 path runs at all and returns
// the constant it was given.
TEST(CudaPanoAlphaTest, ThreeChannelComputePreservesConstantInput) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 60);
  const cv::Vec4b colour(60, 120, 200, 255);
  cv::Mat host(h, w, CV_8UC4, colour);

  hm::pano::cuda::CudaStitchPano<uchar4, half3> pano(
      1, BlendSettings::Alpha(0.2f), masks, /*quiet=*/true, /*minimize_blend=*/false);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();

  hm::CudaMat<uchar4> a(host), b(host);
  auto out = pano.process(a, b, 0, std::make_unique<hm::CudaMat<uchar4>>(1, pano.canvas_width(), pano.canvas_height()));
  ASSERT_TRUE(out.ok()) << out.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());
  const cv::Mat result = out.ConsumeValueOrDie()->download();
  ASSERT_EQ(result.type(), CV_8UC4);

  // Every pixel either carries the constant or is outside both footprints.
  const cv::Rect covered(0, 0, w + stride, h);
  for (int y = 0; y < result.rows; ++y) {
    const cv::Vec4b* row = result.ptr<cv::Vec4b>(y);
    for (int x = covered.x; x < covered.x + covered.width; ++x) {
      for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(row[x][c], colour[c], 2) << "(" << x << "," << y << ") ch " << c;
      }
    }
  }
}

TEST(CudaPanoAlphaTest, RejectsOutOfRangeFeather) {
  constexpr int w = 64, h = 16, stride = 16;
  const ControlMasks masks = make_overlap_masks(w, h, stride, 40);
  hm::pano::cuda::CudaStitchPano<float4, float4> pano(1, BlendSettings::Alpha(-0.5f), masks, true, false, 0, false);
  EXPECT_FALSE(pano.status().ok());
}

// The field's builder turns the masks down before the constructor uploads a map, so a map that is
// not 16-bit comes back as its status and no map is left on the device.
TEST(CudaPanoAlphaTest, RejectsRemapMapsThatAreNot16Bit) {
  constexpr int w = 64, h = 16, stride = 16;
  ControlMasks masks = make_overlap_masks(w, h, stride, 40);
  masks.img1_col.convertTo(masks.img1_col, CV_32F);
  hm::pano::cuda::CudaStitchPano<float4, float4> pano(1, BlendSettings::Alpha(0.2f), masks, true, false, 0, false);
  EXPECT_EQ(pano.status().code(), cudaErrorInvalidValue);
  EXPECT_NE(pano.status().message().find("CV_16U"), std::string::npos) << pano.status().message();
  EXPECT_FALSE(has_remap_maps(pano));
}

// The hard seam used to start from a full-canvas cudaMemsetAsync and the remaps skipped the
// pixels they could not source. The memset is gone, so the kernel owes those pixels black
// itself. Nothing else in this file produces one: every seam here is a total partition whose
// remap tables resolve, so the canvas comes out fully sourced and a kernel that silently
// skipped a store would still pass. Punch an unmapped hole to make the case exist. Two kernels
// owe that black: the one that reads the seam map's tap table, and
// batched_remap_hard_seam_kernel_2(), which renders the seam once the table is taken away.
TEST(CudaPanoHardSeamTest, UnmappedSamplesComeOutBlackWithoutACanvasClear) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  constexpr uint16_t kUnmapped = 65535;
  const int canvas_width = kWidth + kX2;
  const cv::Rect hole(8, 8, 16, 16);

  cv::Mat seam(kHeight, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, canvas_width / 2).setTo(1); // label 1 is image 1, which sits at x = 0
  ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);
  masks.img1_col(hole).setTo(kUnmapped);
  masks.img1_row(hole).setTo(kUnmapped);

  hm::pano::cuda::CudaStitchPano<float4, float4> pano(
      1, BlendSettings::HardSeam(), masks, /*quiet=*/true, /*minimize_blend=*/false, 0, false);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();

  auto left = upload<float4>(make_pattern_image_f4(kWidth, kHeight, 0));
  auto right = upload<float4>(make_pattern_image_f4(kWidth, kHeight, 1));
  for (const bool taps : {true, false}) {
    SCOPED_TRACE(taps ? "from the tap table" : "from the seam map");
    if (!taps) {
      // Whether the first pass had a table to read is the backend's to say. Where no hard seam
      // reads one it went by the seam map already, and this pass would be that one again.
      ASSERT_EQ(drop_hard_seam_taps(pano), (hm::kHardSeamTapsInto<float4>));
      if (!hm::kHardSeamTapsInto<float4>)
        break;
    }
    auto out_or = pano.process(*left, *right, 0, make_stale_canvas<float4>(pano.canvas_width(), pano.canvas_height()));
    ASSERT_TRUE(out_or.ok()) << out_or.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
    const cv::Mat out = out_or.ConsumeValueOrDie()->download();
    ASSERT_EQ(out.type(), CV_32FC4);
    ASSERT_EQ(out.cols, canvas_width);

    for (int y = hole.y; y < hole.y + hole.height; ++y) {
      for (int x = hole.x; x < hole.x + hole.width; ++x) {
        const cv::Vec4f pixel = out.at<cv::Vec4f>(y, x);
        ASSERT_EQ(pixel, cv::Vec4f(0.0f, 0.0f, 0.0f, 0.0f)) << "unmapped pixel kept at (" << x << "," << y << ")";
      }
    }
    // And the rest of the canvas is real content, not the poison the canvas arrived with.
    EXPECT_NE(out.at<cv::Vec4f>(hole.y, hole.x + hole.width + 1), cv::Vec4f(0.0f, 0.0f, 0.0f, 0.0f));
  }
}

namespace {

cv::Mat read_dumped_level(const std::filesystem::path& dir, const std::string& label, int level, int expected_type) {
  const std::filesystem::path path = dir / label / ("level_" + std::to_string(level) + "_batch_0.tiff");
  EXPECT_TRUE(std::filesystem::exists(path)) << "missing " << path.string();
  if (!std::filesystem::exists(path))
    return {};
  const cv::Mat image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  EXPECT_FALSE(image.empty()) << "unreadable " << path.string();
  EXPECT_EQ(image.type(), expected_type) << path.string();
  return image;
}

} // namespace

// cudaMaterializeLaplacianPyramids() is the only writer of d_lap1/d_lap2 and of the finer d_blend
// levels now that the per-frame path keeps those values in registers, and this dump is its only
// caller. Its failure is silent: write_image_pyramid_level() returns OK on a null pointer, so a
// materialize that did nothing still yields a dump directory and an ok() status - just with no
// lap1/, no lap2/ and a single blend level. Nothing else here would notice. Read the dump back.
TEST(CudaPanoDumpTest, MaterializedPyramidsAreWrittenAndConsistent) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  constexpr int kLevels = 3;
  const int canvas_width = kWidth + kX2;

  cv::Mat seam(kHeight, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, canvas_width / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);

  hm::pano::cuda::CudaStitchPano<float4, float4> pano(
      /*batch_size=*/1, /*num_levels=*/kLevels, masks, /*quiet=*/true, /*minimize_blend=*/false);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();

  auto left = upload<float4>(make_pattern_image_f4(kWidth, kHeight, 0));
  auto right = upload<float4>(make_pattern_image_f4(kWidth, kHeight, 1));
  auto out_or = pano.process(*left, *right, 0, make_stale_canvas<float4>(pano.canvas_width(), pano.canvas_height()));
  ASSERT_TRUE(out_or.ok()) << out_or.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto dir = make_temp_dir("cuda_pano_materialize");
  ASSERT_TRUE(pano.dump_soft_blend_pyramid(*left, *right, dir.string(), /*stream=*/0).ok());

  int saturated_to_image1 = 0;
  int saturated_to_image2 = 0;
  for (int level = 0; level < kLevels; ++level) {
    SCOPED_TRACE("level " + std::to_string(level));
    const cv::Mat gauss1 = read_dumped_level(dir, "gauss1", level, CV_32FC4);
    const cv::Mat gauss2 = read_dumped_level(dir, "gauss2", level, CV_32FC4);
    const cv::Mat lap1 = read_dumped_level(dir, "lap1", level, CV_32FC4);
    const cv::Mat lap2 = read_dumped_level(dir, "lap2", level, CV_32FC4);
    const cv::Mat blend = read_dumped_level(dir, "blend", level, CV_32FC4);
    ASSERT_FALSE(lap1.empty());
    ASSERT_FALSE(lap2.empty());
    ASSERT_FALSE(blend.empty());
    ASSERT_EQ(lap1.size(), gauss1.size());

    if (level == kLevels - 1) {
      // The deepest level has no finer Gaussian above it, so its Laplacian is the Gaussian itself.
      EXPECT_EQ(max_abs_diff(gauss1, lap1), 0.0f);
      EXPECT_EQ(max_abs_diff(gauss2, lap2), 0.0f);
      continue;
    }
    // Every other level went through the Laplacian kernel, which subtracts something nonzero from
    // this pattern. A stray memcpy, or a buffer left as cudaMallocAsync returned it, would not
    // produce a difference here and a matching blend below.
    EXPECT_GT(max_abs_diff(gauss1, lap1), 0.0f);
    EXPECT_GT(max_abs_diff(gauss2, lap2), 0.0f);

    // Where a mask level is saturated the blend owes exactly one side's Laplacian, whatever the
    // weighting does in between. Pixels where either alpha is zero take the kernel's skip branch
    // instead, so leave those out rather than restate the rule here.
    const cv::Mat mask =
        cv::imread((dir / "mask" / ("level_" + std::to_string(level) + ".tiff")).string(), cv::IMREAD_UNCHANGED);
    ASSERT_FALSE(mask.empty());
    ASSERT_EQ(mask.type(), CV_32FC1);
    ASSERT_EQ(mask.size(), lap1.size());
    for (int y = 0; y < mask.rows; ++y) {
      const float* mrow = mask.ptr<float>(y);
      const cv::Vec4f* l1 = lap1.ptr<cv::Vec4f>(y);
      const cv::Vec4f* l2 = lap2.ptr<cv::Vec4f>(y);
      const cv::Vec4f* bl = blend.ptr<cv::Vec4f>(y);
      for (int x = 0; x < mask.cols; ++x) {
        if (l1[x][3] == 0.0f || l2[x][3] == 0.0f)
          continue;
        const cv::Vec4f& expected = mrow[x] == 1.0f ? l1[x] : l2[x];
        if (mrow[x] != 1.0f && mrow[x] != 0.0f)
          continue;
        (mrow[x] == 1.0f ? saturated_to_image1 : saturated_to_image2)++;
        for (int c = 0; c < 3; ++c) {
          ASSERT_FLOAT_EQ(bl[x][c], expected[c]) << "(" << x << "," << y << ") ch " << c;
        }
      }
    }
  }
  // The comparison above is only worth anything if it ran on both sides of the seam.
  EXPECT_GT(saturated_to_image1, 0);
  EXPECT_GT(saturated_to_image2, 0);

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

namespace {

// A stitcher whose lone-tap table and blend context can be looked at, and whose table can be
// taken away: without one it remaps both frames and blends the buffers.
template <typename T_pipeline>
class DumpProbe : public hm::pano::cuda::CudaStitchPano<T_pipeline, float4> {
 public:
  using hm::pano::cuda::CudaStitchPano<T_pipeline, float4>::CudaStitchPano;
  std::unique_ptr<CudaMat<int>>& blend_taps() {
    return this->stitch_context_->cudaBlendLoneTaps;
  }
  const CudaBatchLaplacianBlendContext<float>* blend_context() const {
    return this->stitch_context_->laplacian_blend_context.get();
  }
};

template <typename Pixel>
std::unique_ptr<CudaMat<Pixel>> upload_dump_frame(int w, int h, int idx, int batch = 1) {
  std::vector<cv::Mat> images;
  for (int b = 0; b < batch; ++b) {
    cv::Mat host = make_pattern_image_f4(w, h, idx + 7 * b);
    if (sizeof(Pixel) == 4)
      host.convertTo(host, CV_8UC4);
    images.push_back(host);
  }
  return std::make_unique<CudaMat<Pixel>>(images);
}

// Every file of a dump by its path under the directory. The images are compared as decoded.
std::map<std::string, std::filesystem::path> dump_files(const std::filesystem::path& dir) {
  std::map<std::string, std::filesystem::path> files;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
    if (entry.is_regular_file())
      files[std::filesystem::relative(entry.path(), dir).string()] = entry.path();
  }
  return files;
}

void expect_the_same_dump(const std::filesystem::path& expected_dir, const std::filesystem::path& actual_dir) {
  const auto expected = dump_files(expected_dir);
  const auto actual = dump_files(actual_dir);
  ASSERT_FALSE(expected.empty());
  ASSERT_EQ(expected.size(), actual.size());
  for (const auto& [name, path] : expected) {
    SCOPED_TRACE(name);
    const auto found = actual.find(name);
    ASSERT_NE(found, actual.end());
    if (path.extension() != ".tiff") {
      std::ifstream a(path, std::ios::binary), b(found->second, std::ios::binary);
      const std::string text_a((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
      const std::string text_b((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
      EXPECT_EQ(text_a, text_b);
      continue;
    }
    const cv::Mat a = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    const cv::Mat b = cv::imread(found->second.string(), cv::IMREAD_UNCHANGED);
    ASSERT_FALSE(a.empty());
    ASSERT_EQ(a.size(), b.size());
    ASSERT_EQ(a.type(), b.type());
    ASSERT_TRUE(a.isContinuous() && b.isContinuous());
    EXPECT_EQ(std::memcmp(a.data, b.data, a.total() * a.elemSize()), 0);
  }
}

template <typename T_pipeline>
cv::Mat process_for_dump_test(
    DumpProbe<T_pipeline>& pano,
    const CudaMat<T_pipeline>& left,
    const CudaMat<T_pipeline>& right) {
  auto out = pano.process(left, right, 0, nullptr);
  EXPECT_TRUE(out.ok()) << out.status().message();
  if (!out.ok())
    return {};
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return out.ConsumeValueOrDie()->download().clone();
}

void expect_the_same_bytes(const cv::Mat& a, const cv::Mat& b) {
  ASSERT_FALSE(a.empty());
  ASSERT_EQ(a.size(), b.size());
  ASSERT_EQ(a.type(), b.type());
  EXPECT_EQ(std::memcmp(a.data, b.data, a.total() * a.elemSize()), 0);
}

// The dump that takes the frames against the dump of what a frame left behind in a stitcher that
// remaps first, which is the pyramid the dump has always written: every level of every image of
// the batch.
template <typename T_pipeline>
void check_frames_dump_is_the_remap_first_dump(int levels, int batch = 1) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  const int canvas_width = kWidth + kX2;
  cv::Mat seam(kHeight, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, canvas_width / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);

  const auto make = [&]() {
    auto pano = std::make_unique<DumpProbe<T_pipeline>>(
        /*batch_size=*/batch, /*num_levels=*/levels, masks, /*quiet=*/true, /*minimize_blend=*/false);
    EXPECT_TRUE(pano->status().ok()) << pano->status().message();
    return pano;
  };
  const auto dumped = make();
  const auto remap_first = make();
  const auto untouched = make();
  remap_first->blend_taps().reset();

  const auto left = upload_dump_frame<T_pipeline>(kWidth, kHeight, 0, batch);
  const auto right = upload_dump_frame<T_pipeline>(kWidth, kHeight, 1, batch);
  const auto other_left = upload_dump_frame<T_pipeline>(kWidth, kHeight, 2, batch);
  const auto other_right = upload_dump_frame<T_pipeline>(kWidth, kHeight, 3, batch);

  // The canvas takes the blend, so the scratch still holds image 1 when the pyramid is rebuilt.
  auto reference_out = remap_first->process(
      *left,
      *right,
      0,
      make_stale_canvas<T_pipeline>(remap_first->canvas_width(), remap_first->canvas_height(), batch));
  ASSERT_TRUE(reference_out.ok()) << reference_out.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto reference_dir = make_temp_dir("cuda_pano_dump_reference");
  const CudaStatus reference_status = remap_first->dump_soft_blend_pyramid(reference_dir.string(), /*stream=*/0);
  ASSERT_TRUE(reference_status.ok()) << reference_status.message();

  // Another frame first: the dump is of the frames it is given, not of the last one processed.
  // That frame goes into a canvas larger than the panorama, which gets a copy of a blend staged
  // in the remap scratch, so the dump finds a panorama where it is about to remap image 1.
  {
    auto earlier = dumped->process(
        *other_left,
        *other_right,
        0,
        make_stale_canvas<T_pipeline>(dumped->canvas_width() + 3, dumped->canvas_height() + 2, batch));
    ASSERT_TRUE(earlier.ok()) << earlier.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  const int* const taps_before = dumped->blend_taps() ? dumped->blend_taps()->data() : nullptr;
  const auto* const context_before = dumped->blend_context();
  const bool initialized_before = context_before->initialized;
  const size_t allocated_before = context_before->allocation_size;

  const auto dir = make_temp_dir("cuda_pano_dump_frames");
  const CudaStatus status = dumped->dump_soft_blend_pyramid(*left, *right, dir.string(), /*stream=*/0);
  ASSERT_TRUE(status.ok()) << status.message();
  expect_the_same_dump(reference_dir, dir);

  // A dump that cannot write fails without a mark on the stitcher.
  const auto blocked = dir / "metadata.txt" / "below-a-file";
  EXPECT_FALSE(dumped->dump_soft_blend_pyramid(*left, *right, blocked.string(), /*stream=*/0).ok());
  EXPECT_TRUE(dumped->status().ok());

  // The table and the context are the stitcher's own again, and the context no larger.
  EXPECT_EQ(dumped->blend_taps() ? dumped->blend_taps()->data() : nullptr, taps_before);
  EXPECT_EQ(dumped->blend_context(), context_before);
  EXPECT_EQ(dumped->blend_context()->initialized, initialized_before);
  EXPECT_EQ(dumped->blend_context()->allocation_size, allocated_before);

  // And the frames that follow come out as they do from a stitcher that never dumped.
  ASSERT_FALSE(process_for_dump_test(*untouched, *other_left, *other_right).empty());
  for (const auto& [frame_left, frame_right] :
       {std::pair{left.get(), right.get()},
        std::pair{other_left.get(), other_right.get()},
        std::pair{left.get(), right.get()}}) {
    expect_the_same_bytes(
        process_for_dump_test(*untouched, *frame_left, *frame_right),
        process_for_dump_test(*dumped, *frame_left, *frame_right));
  }

  std::error_code ec;
  std::filesystem::remove_all(reference_dir, ec);
  std::filesystem::remove_all(dir, ec);
}

} // namespace

// A one-level context used to record the first call's output as its level-0 reconstruction, and
// the dump read that back. The blend is handed the caller's canvas where it can take it, which
// the caller is free to release, so the context keeps no such pointer and a one-level dump has
// no reconstruct image, as a deeper one never had at level 0. blend/level_0 is the same pixels.
TEST(CudaPanoDumpTest, OneLevelDumpDoesNotReadTheCallersCanvas) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  const int canvas_width = kWidth + kX2;

  cv::Mat seam(kHeight, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, canvas_width / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);

  DumpProbe<float4> pano(/*batch_size=*/1, /*num_levels=*/1, masks, /*quiet=*/true, /*minimize_blend=*/false);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  // Without the table the frame is remapped and blended through the context, the one place
  // such a pointer could be kept.
  pano.blend_taps().reset();

  auto left = upload<float4>(make_pattern_image_f4(kWidth, kHeight, 0));
  auto right = upload<float4>(make_pattern_image_f4(kWidth, kHeight, 1));
  cv::Mat panorama;
  {
    auto out_or = pano.process(*left, *right, 0, nullptr);
    ASSERT_TRUE(out_or.ok()) << out_or.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto out = out_or.ConsumeValueOrDie();
    ASSERT_TRUE(out->owns_memory());
    panorama = out->download();
  } // and the canvas is freed here

  const auto dir = make_temp_dir("cuda_pano_one_level_dump");
  ASSERT_TRUE(pano.dump_soft_blend_pyramid(dir.string(), /*stream=*/0).ok());
  EXPECT_FALSE(std::filesystem::exists(dir / "reconstruct"));
  const cv::Mat blend = read_dumped_level(dir, "blend", 0, CV_32FC4);
  ASSERT_FALSE(blend.empty());
  EXPECT_EQ(max_abs_diff(blend, panorama), 0.0f);

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(CudaPanoDumpTest, FramesDumpIsTheRemapFirstDumpOneLevel) {
  check_frames_dump_is_the_remap_first_dump<float4>(1);
  check_frames_dump_is_the_remap_first_dump<uchar4>(1);
}

TEST(CudaPanoDumpTest, FramesDumpIsTheRemapFirstDumpThreeLevels) {
  check_frames_dump_is_the_remap_first_dump<float4>(3);
  check_frames_dump_is_the_remap_first_dump<uchar4>(3);
}

TEST(CudaPanoDumpTest, FramesDumpIsTheRemapFirstDumpBatchOfTwo) {
  check_frames_dump_is_the_remap_first_dump<float4>(1, /*batch=*/2);
  check_frames_dump_is_the_remap_first_dump<float4>(3, /*batch=*/2);
}

// A blend that reads the cameras through their remap maps remaps nothing, so there is no level 0
// for the dump that takes no frames, and it has to say what to call instead.
TEST(CudaPanoDumpTest, DumpWithoutFramesAsksForThemWhenTheBlendKeptNone) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  cv::Mat seam(kHeight, kWidth + kX2, CV_8U, cv::Scalar(0));
  seam.colRange(0, (kWidth + kX2) / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);

  for (const int levels : {1, 3}) {
    SCOPED_TRACE(levels);
    DumpProbe<float4> pano(/*batch_size=*/1, levels, masks, /*quiet=*/true, /*minimize_blend=*/false);
    ASSERT_TRUE(pano.status().ok()) << pano.status().message();
    ASSERT_TRUE(pano.blend_taps()) << "this blend was expected to read the cameras through their maps";

    const auto left = upload_dump_frame<float4>(kWidth, kHeight, 0);
    const auto right = upload_dump_frame<float4>(kWidth, kHeight, 1);
    const cv::Mat panorama = process_for_dump_test(pano, *left, *right);
    ASSERT_FALSE(panorama.empty());

    const CudaStatus refused = pano.dump_soft_blend_pyramid("/unused-no-frames", /*stream=*/0);
    EXPECT_FALSE(refused.ok());
    EXPECT_NE(refused.message().find("dump_soft_blend_pyramid(image1, image2"), std::string::npos) << refused.message();
    EXPECT_TRUE(pano.status().ok());

    // With the frames it writes the pyramid, the two remapped frames at the bottom of it.
    const auto dir = make_temp_dir("cuda_pano_dump_kept_none");
    const CudaStatus status = pano.dump_soft_blend_pyramid(*left, *right, dir.string(), /*stream=*/0);
    ASSERT_TRUE(status.ok()) << status.message();
    const cv::Mat gauss1 = read_dumped_level(dir, "gauss1", 0, CV_32FC4);
    const cv::Mat gauss2 = read_dumped_level(dir, "gauss2", 0, CV_32FC4);
    ASSERT_FALSE(gauss1.empty());
    ASSERT_FALSE(gauss2.empty());
    EXPECT_GT(max_abs_diff(gauss1, gauss2), 0.0f);
    if (levels == 1) {
      // The one level there is: its Laplacian is its Gaussian, and its blend is the panorama.
      expect_the_same_bytes(read_dumped_level(dir, "lap1", 0, CV_32FC4), gauss1);
      expect_the_same_bytes(read_dumped_level(dir, "lap2", 0, CV_32FC4), gauss2);
      expect_the_same_bytes(read_dumped_level(dir, "blend", 0, CV_32FC4), panorama);
      EXPECT_FALSE(std::filesystem::exists(dir / "reconstruct"));
    } else {
      // The dump keeps no reconstruction of level 0, which is the canvas. The level above it,
      // upsampled, is what that Laplacian is added to.
      EXPECT_FALSE(read_dumped_level(dir, "lap1", 0, CV_32FC4).empty());
      EXPECT_FALSE(read_dumped_level(dir, "reconstruct", 1, CV_32FC4).empty());
      EXPECT_FALSE(std::filesystem::exists(dir / "reconstruct" / "level_0_batch_0.tiff"));
    }

    // Its frames are in the remap buffers now, and the answer is still to pass the frames: no
    // frame this stitcher processes will remap any.
    const CudaStatus still_refused = pano.dump_soft_blend_pyramid("/unused-no-frames", /*stream=*/0);
    EXPECT_FALSE(still_refused.ok());
    EXPECT_NE(still_refused.message().find("dump_soft_blend_pyramid(image1, image2"), std::string::npos)
        << still_refused.message();

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
}

// A compact workspace has nowhere to keep a pyramid, with or without the frames.
TEST(CudaPanoDumpTest, CompactWorkspaceRefusesBothDumps) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  cv::Mat seam(kHeight, kWidth + kX2, CV_8U, cv::Scalar(0));
  seam.colRange(0, (kWidth + kX2) / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);
  for (const int levels : {1, 3}) {
    SCOPED_TRACE(levels);
    DumpProbe<float4> pano(1, levels, masks, /*quiet=*/true, /*minimize_blend=*/false, 0, /*compact_workspace=*/true);
    ASSERT_TRUE(pano.status().ok()) << pano.status().message();
    const auto left = upload_dump_frame<float4>(kWidth, kHeight, 0);
    const auto right = upload_dump_frame<float4>(kWidth, kHeight, 1);
    ASSERT_FALSE(process_for_dump_test(pano, *left, *right).empty());
    // Into a directory either could write: the dumps are turned away, not tried and failed.
    const auto dir = make_temp_dir("cuda_pano_dump_compact");
    for (const CudaStatus& refused :
         {pano.dump_soft_blend_pyramid(dir.string(), /*stream=*/0),
          pano.dump_soft_blend_pyramid(*left, *right, dir.string(), /*stream=*/0)}) {
      EXPECT_FALSE(refused.ok());
      EXPECT_NE(refused.message().find("non-reused scratch storage"), std::string::npos) << refused.message();
    }
    EXPECT_TRUE(std::filesystem::is_empty(dir));
    EXPECT_TRUE(pano.status().ok());
    // And the stitcher goes on as it was.
    ASSERT_FALSE(process_for_dump_test(pano, *left, *right).empty());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
}

namespace {

// A frame whose result is staged in the workspace, or borrowed from it, leaves the blend where
// the dump remaps image 1, and the grid of image 1 stops short of the canvas. The dump has to
// clear the rest, as a frame that remaps first does after such a frame: the pyramid of the same
// two frames is the same before that frame and after it.
template <typename T_pipeline>
void check_frames_dump_after_a_frame_that_wrote_the_workspace(int levels) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  cv::Mat seam(kHeight, kWidth + kX2, CV_8U, cv::Scalar(0));
  seam.colRange(0, (kWidth + kX2) / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);
  SCOPED_TRACE(::testing::Message() << levels << " levels");
  DumpProbe<T_pipeline> pano(/*batch_size=*/1, levels, masks, /*quiet=*/true, /*minimize_blend=*/false);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  ASSERT_TRUE(pano.blend_taps()) << "this blend was expected to read the cameras through their maps";

  const auto left = upload_dump_frame<T_pipeline>(kWidth, kHeight, 0);
  const auto right = upload_dump_frame<T_pipeline>(kWidth, kHeight, 1);
  const auto other_left = upload_dump_frame<T_pipeline>(kWidth, kHeight, 2);
  const auto other_right = upload_dump_frame<T_pipeline>(kWidth, kHeight, 3);

  // The first frame a stitcher remaps clears all of its scratch, so this dump says nothing yet.
  const auto first_dir = make_temp_dir("cuda_pano_dump_first");
  const CudaStatus first = pano.dump_soft_blend_pyramid(*left, *right, first_dir.string(), /*stream=*/0);
  ASSERT_TRUE(first.ok()) << first.message();

  // A canvas larger than the panorama gets a copy of a result staged in the workspace. A borrowed
  // one is the workspace, where the pipeline's pixels are the workspace's.
  for (const bool borrow : {false, true}) {
    SCOPED_TRACE(borrow ? "borrowed" : "staged");
    auto out = borrow ? pano.process(*other_left, *other_right, 0, nullptr, /*borrow_workspace_output=*/true)
                      : pano.process(
                            *other_left,
                            *other_right,
                            0,
                            make_stale_canvas<T_pipeline>(pano.canvas_width() + 3, pano.canvas_height() + 2));
    ASSERT_TRUE(out.ok()) << out.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto dir = make_temp_dir("cuda_pano_dump_again");
    const CudaStatus again = pano.dump_soft_blend_pyramid(*left, *right, dir.string(), /*stream=*/0);
    ASSERT_TRUE(again.ok()) << again.message();
    expect_the_same_dump(first_dir, dir);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  std::error_code ec;
  std::filesystem::remove_all(first_dir, ec);
}

} // namespace

// One level, and a pyramid, whose frames go the same way.
TEST(CudaPanoDumpTest, FramesDumpClearsAwayABlendTheWorkspaceWasLeftWith) {
  for (int levels : {1, 3}) {
    check_frames_dump_after_a_frame_that_wrote_the_workspace<float4>(levels);
    check_frames_dump_after_a_frame_that_wrote_the_workspace<uchar4>(levels);
  }
}

// The dump that takes frames leaves them in the remap buffers, while the stitcher's blend
// context still holds the deeper levels of the last frame processed. The dump that takes none
// would write a pyramid of the two, and refuses until a frame has been remapped again.
TEST(CudaPanoDumpTest, DumpWithoutFramesRefusesAfterADumpWithFrames) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  cv::Mat seam(kHeight, kWidth + kX2, CV_8U, cv::Scalar(0));
  seam.colRange(0, (kWidth + kX2) / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);
  DumpProbe<float4> pano(/*batch_size=*/1, /*num_levels=*/3, masks, /*quiet=*/true, /*minimize_blend=*/false);
  DumpProbe<float4> untouched(/*batch_size=*/1, /*num_levels=*/3, masks, /*quiet=*/true, /*minimize_blend=*/false);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  ASSERT_TRUE(untouched.status().ok()) << untouched.status().message();
  // Only a stitcher that remaps its frames leaves a pyramid for the dump that takes none, and
  // one with a lone-tap table does not remap.
  pano.blend_taps().reset();
  untouched.blend_taps().reset();

  const auto left = upload_dump_frame<float4>(kWidth, kHeight, 0);
  const auto right = upload_dump_frame<float4>(kWidth, kHeight, 1);
  const auto other_left = upload_dump_frame<float4>(kWidth, kHeight, 2);
  const auto other_right = upload_dump_frame<float4>(kWidth, kHeight, 3);

  ASSERT_FALSE(process_for_dump_test(untouched, *left, *right).empty());
  const auto reference_dir = make_temp_dir("cuda_pano_dump_reference");
  const CudaStatus reference = untouched.dump_soft_blend_pyramid(reference_dir.string(), /*stream=*/0);
  ASSERT_TRUE(reference.ok()) << reference.message();

  ASSERT_FALSE(process_for_dump_test(pano, *left, *right).empty());
  const auto frames_dir = make_temp_dir("cuda_pano_dump_frames");
  const CudaStatus with_frames =
      pano.dump_soft_blend_pyramid(*other_left, *other_right, frames_dir.string(), /*stream=*/0);
  ASSERT_TRUE(with_frames.ok()) << with_frames.message();

  const CudaStatus refused = pano.dump_soft_blend_pyramid("/unused-mixed-pyramid", /*stream=*/0);
  EXPECT_FALSE(refused.ok());
  EXPECT_NE(refused.message().find("Process a frame first"), std::string::npos) << refused.message();
  EXPECT_TRUE(pano.status().ok());

  // A frame puts the remap buffers and the context back in step.
  ASSERT_FALSE(process_for_dump_test(pano, *left, *right).empty());
  const auto dir = make_temp_dir("cuda_pano_dump_after_a_frame");
  const CudaStatus status = pano.dump_soft_blend_pyramid(dir.string(), /*stream=*/0);
  ASSERT_TRUE(status.ok()) << status.message();
  expect_the_same_dump(reference_dir, dir);

  std::error_code ec;
  std::filesystem::remove_all(reference_dir, ec);
  std::filesystem::remove_all(frames_dir, ec);
  std::filesystem::remove_all(dir, ec);
}

// For what the workspace holds, the dump that takes frames is a process call: it remaps them into
// the scratch buffers, and an output borrowed from the workspace is the first of those. The view
// is the panorama until the dump and the dump's first frame after it, and the next frame borrows
// the panorama again.
TEST(CudaPanoDumpTest, FramesDumpCountsAsAProcessCallForABorrowedOutput) {
  constexpr int kWidth = 128;
  constexpr int kHeight = 64;
  constexpr int kX2 = 64;
  cv::Mat seam(kHeight, kWidth + kX2, CV_8U, cv::Scalar(0));
  seam.colRange(0, (kWidth + kX2) / 2).setTo(1);
  const ControlMasks masks = make_masks(kWidth, kHeight, kX2, seam);
  const auto left = upload_dump_frame<float4>(kWidth, kHeight, 0);
  const auto right = upload_dump_frame<float4>(kWidth, kHeight, 1);
  for (const int levels : {1, 3}) {
    SCOPED_TRACE(levels);
    DumpProbe<float4> pano(/*batch_size=*/1, levels, masks, /*quiet=*/true, /*minimize_blend=*/false);
    DumpProbe<float4> owner(/*batch_size=*/1, levels, masks, /*quiet=*/true, /*minimize_blend=*/false);
    ASSERT_TRUE(pano.status().ok()) << pano.status().message();
    ASSERT_TRUE(owner.status().ok()) << owner.status().message();
    const cv::Mat panorama = process_for_dump_test(owner, *left, *right);
    ASSERT_FALSE(panorama.empty());

    const auto borrow = [&]() -> std::unique_ptr<CudaMat<float4>> {
      auto out = pano.process(*left, *right, 0, nullptr, /*borrow_workspace_output=*/true);
      EXPECT_TRUE(out.ok()) << out.status().message();
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      if (!out.ok())
        return nullptr;
      return out.ConsumeValueOrDie();
    };
    auto borrowed = borrow();
    ASSERT_TRUE(borrowed);
    ASSERT_FALSE(borrowed->owns_memory());
    expect_the_same_bytes(borrowed->download(), panorama);

    const auto dir = make_temp_dir("cuda_pano_dump_borrowed");
    const CudaStatus status = pano.dump_soft_blend_pyramid(*left, *right, dir.string(), /*stream=*/0);
    ASSERT_TRUE(status.ok()) << status.message();
    const cv::Mat after = borrowed->download();
    ASSERT_EQ(after.size(), panorama.size());
    ASSERT_EQ(after.type(), panorama.type());
    EXPECT_NE(std::memcmp(after.data, panorama.data, panorama.total() * panorama.elemSize()), 0);
    expect_the_same_bytes(after, read_dumped_level(dir, "gauss1", 0, CV_32FC4));

    borrowed = borrow();
    ASSERT_TRUE(borrowed);
    expect_the_same_bytes(borrowed->download(), panorama);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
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

// Scratch is cleared only outside each camera's remap footprint, and only where a frame can have
// dirtied it. A blend that is not handed a canvas it can write runs in place over image 1's
// canvas, so outside image 1's footprint that canvas holds the previous panorama until the clear
// takes it back to transparent, and inside it until the remap stores over it - every pixel of
// it, whether the maps have a sample for the pixel or not. Two stitchers get a different frame
// each before both get the same one: what they return for it must not depend on what came
// before.
//
// The fixture is built so that a pixel the clear or the remap missed is one the blend reads.
// Image 2 fills the canvas and image 1 is a block inside it, so its footprint has a strip on all
// four sides and image 2 covers each of them: what a missed strip would hold is the last frame's
// image 2. Label 1 runs past the footprint over those strips, so a Laplacian blend looks for
// image 1 there. Image 1's maps have an unmapped block and an out-of-range one. And the frame
// under test has transparent pixels in image 2 across the strips and the blocks: an alpha blend
// gives image 1 no weight outside its coverage, and only a transparent image 2 sends it to image
// 1's canvas. The canvas is wide enough for a minimized blend to cut its band out of it, and the
// band holds all of image 1, so the same goes for the buffer the band is remapped into.
//
// Comparing against a stitcher that has seen nothing would prove less. Its scratch comes from the
// allocator, which hands back the block the last stitcher of that shape freed, so a clear that
// missed a strip would miss it in both and the two would still agree.
template <typename Pixel>
void check_result_depends_on_current_frame_only_2(bool compact_workspace, bool minimize_blend) {
  using hm::pano::BlendSettings;
  const int canvas_width = 513, canvas_height = 41;
  // Image 1's footprint: columns [inset, inset + w) of rows [rise, rise + h).
  const int inset = 150, rise = 3, w = 53, h = canvas_height - 2 * rise;
  // Label 1 is image 1. It takes every row of two columns more than the footprint on either side.
  cv::Mat seam(canvas_height, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(inset - 2, inset + w + 2).setTo(1);
  ControlMasks masks;
  masks.img1_col = make_identity_map_x(w, h);
  masks.img1_row = make_identity_map_y(w, h);
  masks.img2_col = make_identity_map_x(canvas_width, canvas_height);
  masks.img2_row = make_identity_map_y(canvas_width, canvas_height);
  masks.whole_seam_mask_image = seam;
  masks.positions = {SpatialTiff{static_cast<float>(inset), static_cast<float>(rise)}, SpatialTiff{0.0f, 0.0f}};
  punch_map_holes(masks.img1_col, masks.img1_row);
  ASSERT_TRUE(masks.is_valid());
  const auto upload_frame = [&](int frame) {
    std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
    for (int i = 0; i < 2; ++i) {
      cv::Mat host = i == 0 ? make_pattern_image_f4(w, h, 2 * frame)
                            : make_pattern_image_f4(canvas_width, canvas_height, 2 * frame + 1);
      if (frame == 0 && i == 1) {
        // Part of each block and of the rows above and below image 1, then part of the columns on
        // either side of it, then a few pixels where image 1 would be had its position been lost.
        make_transparent(host, cv::Rect(inset + 18, 0, 21, canvas_height));
        make_transparent(host, cv::Rect(inset - 2, 10, 2, 10));
        make_transparent(host, cv::Rect(inset + w, 10, 2, 10));
        make_transparent(host, cv::Rect(20, 12, 3, 5));
      }
      if (sizeof(Pixel) == 8)
        host.convertTo(host, CV_16FC4);
      inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
    }
    return inputs;
  };
  const std::vector<std::pair<const char*, BlendSettings>> blends = {
      {"one level", BlendSettings(1)}, {"four levels", BlendSettings(4)}, {"alpha", BlendSettings::Alpha(0.2f)}};
  for (const auto& [name, blend] : blends) {
    SCOPED_TRACE(name);
    std::vector<cv::Mat> results;
    // Both stitchers stay alive until the comparison, so neither inherits the other's scratch.
    std::vector<std::unique_ptr<hm::pano::cuda::CudaStitchPano<Pixel, Pixel>>> stitchers;
    for (const int earlier_frame : {1, 2}) {
      stitchers.push_back(
          std::make_unique<hm::pano::cuda::CudaStitchPano<Pixel, Pixel>>(
              1, blend, masks, true, minimize_blend, 0, compact_workspace));
      auto& stitcher = *stitchers.back();
      ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
      if (minimize_blend && blend.mode == hm::pano::BlendMode::kLaplacian) {
        ASSERT_TRUE(stitcher.minimizes_blend()) << "fixture too small for the blend ROI to engage";
      }
      for (const int frame : {earlier_frame, 0}) {
        const auto inputs = upload_frame(frame);
        // Borrowed, so that a standard workspace blends in image 1's canvas too. An owned canvas
        // would take the blend itself and leave that scratch clean; the output-route tests cover
        // the frames that mix the two.
        auto out = stitcher.process(*inputs[0], *inputs[1], 0, nullptr, /*borrow_workspace_output=*/true);
        ASSERT_TRUE(out.ok()) << out.status().message();
        CUDA_CHECK(cudaDeviceSynchronize());
        // Download before the next call: a borrowed result is a view onto scratch that call reuses.
        const cv::Mat host = out.ConsumeValueOrDie()->download();
        if (frame == 0)
          results.push_back(host.clone());
      }
    }
    ASSERT_EQ(results.size(), 2u);
    ASSERT_EQ(results[0].cols, canvas_width);
    ASSERT_EQ(results[0].rows, canvas_height);
    ASSERT_EQ(results[0].size(), results[1].size());
    ASSERT_EQ(results[0].type(), results[1].type());
    EXPECT_EQ(std::memcmp(results[0].data, results[1].data, results[0].total() * results[0].elemSize()), 0);
  }
}

} // namespace

TEST(CudaPanoWorkspaceTest, ResultDependsOnCurrentFrameOnlyFloat4) {
  check_result_depends_on_current_frame_only_2<float4>(/*compact_workspace=*/false, /*minimize_blend=*/false);
}
TEST(CudaPanoWorkspaceTest, ResultDependsOnCurrentFrameOnlyHalf4) {
  check_result_depends_on_current_frame_only_2<half4>(/*compact_workspace=*/false, /*minimize_blend=*/false);
}
TEST(CudaPanoWorkspaceTest, CompactResultDependsOnCurrentFrameOnly) {
  check_result_depends_on_current_frame_only_2<float4>(/*compact_workspace=*/true, /*minimize_blend=*/false);
}
TEST(CudaPanoWorkspaceTest, MinimizedResultDependsOnCurrentFrameOnly) {
  check_result_depends_on_current_frame_only_2<float4>(/*compact_workspace=*/false, /*minimize_blend=*/true);
}
TEST(CudaPanoWorkspaceTest, CompactMinimizedResultDependsOnCurrentFrameOnly) {
  check_result_depends_on_current_frame_only_2<float4>(/*compact_workspace=*/true, /*minimize_blend=*/true);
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
class TapProbe : public hm::pano::cuda::CudaStitchPano<T_pipeline, T_compute> {
 public:
  using hm::pano::cuda::CudaStitchPano<T_pipeline, T_compute>::CudaStitchPano;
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
// pyramid there, and the frame under test has a block of transparent pixels in image 2 beyond
// that edge, which sends the one-level and alpha blends there for want of the pixel's owner.
//
// Each stitcher has a twin with no lone-tap table, which remaps the cameras before it blends
// them. A blend that reads the cameras through their maps remaps nothing, and has to write that
// twin's bytes on every route.
template <typename Pixel>
void check_output_routes_agree_2(bool compact_workspace, int batch = 1) {
  using hm::pano::BlendSettings;
  using Stitcher = TapProbe<Pixel, Pixel>;
  constexpr int n = 2;
  const int w = 97, h = 35, stride = 24, canvas_width = w + stride;
  // Label 1 is image 1, whose footprint is [0, w).
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, w - 1).setTo(1);
  const auto masks = make_masks(w, h, stride, seam);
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
        // Canvas columns 100 to 104, which image 2 owns and image 1 does not reach.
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
    auto out = stitcher.process(*ptrs[0], *ptrs[1], 0, std::move(canvas), route == OutputRoute::kBorrowed);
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
                std::make_unique<Stitcher>(batch, blend, masks, true, /*minimize_blend=*/false, 0, compact_workspace));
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

TEST(CudaPanoOutputTest, EveryOutputRouteGivesTheSamePixelsFloat4) {
  check_output_routes_agree_2<float4>(/*compact_workspace=*/false);
}
TEST(CudaPanoOutputTest, EveryOutputRouteGivesTheSamePixelsHalf4) {
  check_output_routes_agree_2<half4>(/*compact_workspace=*/false);
}
TEST(CudaPanoOutputTest, EveryCompactOutputRouteGivesTheSamePixels) {
  check_output_routes_agree_2<float4>(/*compact_workspace=*/true);
}
TEST(CudaPanoOutputTest, EveryCompactOutputRouteGivesTheSamePixelsHalf4) {
  check_output_routes_agree_2<half4>(/*compact_workspace=*/true);
}
TEST(CudaPanoOutputTest, EveryOutputRouteGivesTheSamePixelsBatchOfTwo) {
  check_output_routes_agree_2<float4>(/*compact_workspace=*/false, /*batch=*/2);
  check_output_routes_agree_2<float4>(/*compact_workspace=*/true, /*batch=*/2);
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
// in how much unmapped border surrounds one camera's samples. The border moves the rectangle and
// nothing else - an unmapped entry is remapped to the zero the scratch already holds - so the two
// panoramas have to agree byte for byte. A rectangle one pixel short costs the tight layout a
// column or a row of its pyramid, and the bordered layout only border.
//
// The fixture is built so that the loss shows. The camera in question is a block inside the
// other, with every edge at an odd coordinate, where a rectangle one pixel short is one pixel
// short a level down as well. Across a band around the block the two labels alternate from pixel
// to pixel, so that below level 0 each camera has half the say everywhere in the band, and a
// level the pyramid cut short is not something the reconstruction puts back. Either camera takes
// a turn as the block. A minimized blend passes the same rectangles relative to its ROI. The
// canvas is wide enough for one to engage, and the band is far enough right and down for it to
// begin away from the canvas's corner, where a rectangle left in canvas coordinates is another
// rectangle.
//
// What this leaves out. A rectangle that is too large passes, the whole image included: the
// comparison shows that the rectangle the stitcher passes is not short, and not that it passes
// one at all. The camera that fills the canvas has the same maps in both layouts, so its own
// rectangle is not under test. The block lies inside the canvas and inside a minimized blend's
// ROI: a camera the ROI's edge cuts through is not compared. A compact workspace builds its
// first image's levels whole whatever it is told, so the compact runs say nothing of the first
// camera's rectangle. One frame, float4, a batch of one.
void check_extents_are_remap_footprints_2(bool minimize_blend, bool compact_workspace) {
  using Stitcher = hm::pano::cuda::CudaStitchPano<float4, float4>;
  const int canvas_width = 545, canvas_height = 201, levels = 4;
  // The block: columns [183, 235) of rows [165, 195).
  const cv::Rect block(183, 165, 52, 30);
  const MapBorder border{3, 2, 5, 4};
  const cv::Rect band(block.x - 4, 160, block.width + 8, canvas_height - 160);
  for (const int inner : {0, 1}) {
    SCOPED_TRACE(testing::Message() << "image " << inner + 1 << " is the block");
    // Label 1 is image 1. Outside the band every pixel is the canvas-wide camera's.
    cv::Mat seam(canvas_height, canvas_width, CV_8U, cv::Scalar(inner == 0 ? 0 : 1));
    for (int y = band.y; y < band.br().y; ++y) {
      for (int x = band.x; x < band.br().x; ++x)
        seam.at<uint8_t>(y, x) = static_cast<uint8_t>((x + y) % 2);
    }
    std::vector<cv::Mat> results;
    for (const bool bordered : {false, true}) {
      std::array<cv::Mat, 2> map_x, map_y;
      std::array<cv::Point, 2> positions;
      std::vector<std::unique_ptr<hm::CudaMat<float4>>> inputs;
      for (int i = 0; i < 2; ++i) {
        const cv::Size size = i == inner ? block.size() : cv::Size(canvas_width, canvas_height);
        map_x[i] = make_identity_map_x(size.width, size.height);
        map_y[i] = make_identity_map_y(size.width, size.height);
        positions[i] = i == inner ? block.tl() : cv::Point(0, 0);
        inputs.push_back(std::make_unique<hm::CudaMat<float4>>(make_pattern_image_f4(size.width, size.height, i)));
      }
      if (bordered) {
        add_unmapped_border(map_x[inner], map_y[inner], border);
        positions[inner] -= cv::Point(border.left, border.top);
      }
      ControlMasks masks;
      masks.img1_col = map_x[0];
      masks.img1_row = map_y[0];
      masks.img2_col = map_x[1];
      masks.img2_row = map_y[1];
      masks.whole_seam_mask_image = seam;
      for (const cv::Point& position : positions)
        masks.positions.push_back(SpatialTiff{static_cast<float>(position.x), static_cast<float>(position.y)});
      ASSERT_TRUE(masks.is_valid());
      Stitcher stitcher(1, levels, masks, true, minimize_blend, 0, compact_workspace);
      ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
      ASSERT_EQ(stitcher.minimizes_blend(), minimize_blend) << "fixture too small for the blend ROI to engage";
      // An ROI in the canvas's corner would make the rectangles relative to it the canvas's own.
      if (minimize_blend) {
        ASSERT_GT(stitcher.blend_roi_canvas().x, 0);
        ASSERT_GT(stitcher.blend_roi_canvas().y, 0);
      }
      auto out = stitcher.process(*inputs[0], *inputs[1], 0, nullptr);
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
        << "an unmapped border around the block changed the panorama";
  }
}

} // namespace

TEST(CudaPanoExtentTest, UnmappedBorderAroundACameraChangesNothing) {
  check_extents_are_remap_footprints_2(/*minimize_blend=*/false, /*compact_workspace=*/false);
}
TEST(CudaPanoExtentTest, UnmappedBorderAroundACameraChangesNothingMinimized) {
  check_extents_are_remap_footprints_2(/*minimize_blend=*/true, /*compact_workspace=*/false);
}
TEST(CudaPanoExtentTest, UnmappedBorderAroundACameraChangesNothingCompact) {
  check_extents_are_remap_footprints_2(/*minimize_blend=*/false, /*compact_workspace=*/true);
  check_extents_are_remap_footprints_2(/*minimize_blend=*/true, /*compact_workspace=*/true);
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
// StitchingContext::blend_wrote_scratch.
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

// As check_output_routes_agree_2(), for a pipeline whose canvas is not the compute type: the
// pixels do not depend on the route a frame takes or on the one the frame before it took. The
// blend that writes the canvas leaves the scratch alone, the copy route blends in it, and a
// compact Laplacian blend of more than one level runs over it either way, so each order leaves
// the next frame's remap a different buffer to start from.
//
// Pixels that do not depend on the route cannot say which one a frame took, and a stitcher that
// never let the blend write the canvas would pass on them. What says it is that note: after
// every frame it has to be what the frame's canvas and workspace call for - the first camera's
// scratch written by the copy route and by a compact pyramid, and by nothing else.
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
void check_converted_routes_agree_2(bool compact_workspace, int batch = 1) {
  using hm::pano::BlendSettings;
  using Stitcher = ScratchWitness<Compute>;
  constexpr int n = 2;
  constexpr unsigned char stale = 0x5a;
  const int w = 97, h = 35, stride = 24, canvas_width = w + stride;
  const size_t row_bytes = canvas_width * sizeof(uchar4);
  const int padded_pitch = static_cast<int>(row_bytes + 5 * sizeof(uchar4));
  hm::CudaMat<unsigned char> padded_rows(batch, padded_pitch, h);
  ASSERT_TRUE(padded_rows.is_valid());

  const auto run = [&](Stitcher& stitcher, ConvertedRoute route, int frame, cv::Mat* result) {
    std::vector<std::unique_ptr<hm::CudaMat<uchar4>>> inputs;
    for (int i = 0; i < n; ++i) {
      std::vector<cv::Mat> images;
      for (int b = 0; b < batch; ++b)
        images.push_back(make_pattern_image_u8(w, h, n * (frame + 3 * b) + i));
      inputs.push_back(std::make_unique<hm::CudaMat<uchar4>>(images));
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
    auto out = stitcher.process(*inputs[0], *inputs[1], 0, std::move(canvas));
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
  // Label 1 is image 1, whose footprint is [0, w).
  for (const int label_end : {w - 1, w + 1}) {
    cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
    seam.colRange(0, label_end).setTo(1);
    const auto masks = make_masks(w, h, stride, seam);
    for (const auto& [name, blend] : blends) {
      SCOPED_TRACE(std::string(name) + (label_end > w ? ", label past the footprint" : ""));
      std::vector<cv::Mat> results;
      std::vector<std::string> labels;
      // Only a canvas of another size has its blend made in the scratch and copied over. A
      // compact pyramid of more than one level runs over the scratch wherever its result goes.
      const bool in_place = compact_workspace && blend.mode == hm::pano::BlendMode::kLaplacian && blend.num_levels > 1;
      std::set<std::string> off_route;
      // A frame that remaps clears what the frame before it left in the scratch, so the flag is
      // that frame's own. One that reads the cameras through their maps clears nothing, and the flag
      // stays set once a frame has blended there.
      const auto note_route = [&](const Stitcher& stitcher, ConvertedRoute route, bool wrote_before) {
        const bool wrote = route == ConvertedRoute::kLarger || (wrote_before && stitcher.reads_through_maps());
        if (stitcher.blend_wrote_scratch() != (wrote || in_place))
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
                      batch, blend, masks, true, /*minimize_blend=*/false, 0, compact_workspace));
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

TEST(CudaPanoOutputTest, EveryConvertedRouteGivesTheSamePixelsFloat4) {
  check_converted_routes_agree_2<float4>(/*compact_workspace=*/false);
}
TEST(CudaPanoOutputTest, EveryConvertedRouteGivesTheSamePixelsFloat3) {
  check_converted_routes_agree_2<float3>(/*compact_workspace=*/false);
}
TEST(CudaPanoOutputTest, EveryConvertedRouteGivesTheSamePixelsHalf3) {
  check_converted_routes_agree_2<half3>(/*compact_workspace=*/false);
}
TEST(CudaPanoOutputTest, EveryCompactConvertedRouteGivesTheSamePixels) {
  check_converted_routes_agree_2<float4>(/*compact_workspace=*/true);
  check_converted_routes_agree_2<half3>(/*compact_workspace=*/true);
}
TEST(CudaPanoOutputTest, EveryConvertedRouteGivesTheSamePixelsBatchOfTwo) {
  check_converted_routes_agree_2<float4>(/*compact_workspace=*/false, /*batch=*/2);
  check_converted_routes_agree_2<half3>(/*compact_workspace=*/true, /*batch=*/2);
}

namespace {

// A minimized blend works in buffers the size of its blend ROI, so a canvas of exactly that size
// is one the blend could write whole: as a flat array if it is of the compute type, converting
// if it is 8-bit. It must do neither. By then the canvas holds the hard-seam baseline, and the
// blend owes it the write ROI alone, where the write ROI lies on the panorama and cut off at the
// canvas's edge. Only the stitcher's own test for a minimized blend keeps such a canvas off the
// two routes that would write all of it.
//
// What the baseline is in a canvas narrower than the panorama is the hard-seam remap's business,
// so it is taken from a hard-seam stitcher handed a canvas of the same size.
template <typename Pipeline>
void check_minimized_blend_keeps_to_its_write_roi_2() {
  using Stitcher = hm::pano::cuda::CudaStitchPano<Pipeline, float4>;
  constexpr int w = 384, h = 64, stride = 192, levels = 4;
  const int canvas_width = w + stride;
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  seam.colRange(0, canvas_width / 2).setTo(1);
  const ControlMasks masks = make_masks(w, h, stride, seam);
  Stitcher soft(1, levels, masks, true, /*minimize_blend=*/true);
  Stitcher hard(1, 0, masks, true, /*minimize_blend=*/true);
  ASSERT_TRUE(soft.status().ok()) << soft.status().message();
  ASSERT_TRUE(hard.status().ok()) << hard.status().message();
  ASSERT_TRUE(soft.minimizes_blend());
  const cv::Rect roi = soft.blend_roi_canvas();
  // The part of the write ROI that a canvas of the blend ROI's size has room for.
  const cv::Rect kept = soft.write_roi_canvas() & cv::Rect(cv::Point(0, 0), roi.size());
  // The blend ROI starts away from the panorama's corner, so a blend written whole to that
  // canvas would put every pixel somewhere else; and the canvas has some of the write ROI in it
  // and some of the baseline left around it.
  ASSERT_GT(roi.x, 0);
  ASSERT_GT(kept.area(), 0);
  ASSERT_LT(kept.area(), roi.area());

  std::vector<std::unique_ptr<hm::CudaMat<Pipeline>>> inputs;
  for (int i = 0; i < 2; ++i) {
    cv::Mat host = make_pattern_image_u8(w, h, i);
    if (std::is_same_v<Pipeline, float4>)
      host.convertTo(host, CV_32F);
    inputs.push_back(std::make_unique<hm::CudaMat<Pipeline>>(host));
  }
  const auto run = [&](Stitcher& stitcher, const cv::Size& size) {
    cv::Mat result;
    auto out = stitcher.process(*inputs[0], *inputs[1], 0, make_stale_canvas<Pipeline>(size.width, size.height));
    EXPECT_TRUE(out.ok()) << out.status().message();
    if (out.ok()) {
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      result = out.ConsumeValueOrDie()->download();
    }
    return result;
  };
  const cv::Mat panorama = run(soft, cv::Size(canvas_width, h));
  const cv::Mat baseline = run(hard, roi.size());
  const cv::Mat small = run(soft, roi.size());
  ASSERT_EQ(panorama.size(), cv::Size(canvas_width, h));
  ASSERT_EQ(baseline.size(), roi.size());
  ASSERT_EQ(small.size(), roi.size());
  cv::Mat expected = baseline.clone();
  panorama(kept).copyTo(expected(kept));
  EXPECT_EQ(cv::norm(small, expected, cv::NORM_INF), 0)
      << "a canvas the size of the blend ROI took more from the blend than the write ROI";
  // The comparison would pass on a blend that never reached the canvas.
  EXPECT_GT(cv::norm(small, baseline, cv::NORM_INF), 0);
}

} // namespace

TEST(CudaPanoMinimizeBlendTest, CanvasTheSizeOfTheBlendRoiTakesOnlyTheWriteRoi) {
  check_minimized_blend_keeps_to_its_write_roi_2<uchar4>();
}
TEST(CudaPanoMinimizeBlendTest, FlatCanvasTheSizeOfTheBlendRoiTakesOnlyTheWriteRoi) {
  check_minimized_blend_keeps_to_its_write_roi_2<float4>();
}
