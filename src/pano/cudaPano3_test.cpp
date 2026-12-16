// cudaPano3_test.cpp

#include <cupano/gpu/gpu_runtime.h>
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/opencv.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Include your project headers; adjust include paths as needed:
#include "cupano/pano/controlMasks3.h"
#include "cupano/pano/controlMasksN.h"
#include "cupano/pano/cudaMat.h"
#include "cupano/pano/cudaPano3.h"
#include "cupano/pano/cudaPanoN.h"
#include "cupano/pano/cvTypes.h"

using ControlMasks3 = hm::pano::ControlMasks3;
using SpatialTiff = hm::pano::SpatialTiff;

using namespace hm;

// ----------------------------------------------------------------------------
// Utility macro to check CUDA calls in tests and fail on error.
// ----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                                             \
  do {                                                                                               \
    cudaError_t err = (call);                                                                        \
    if (err != cudaSuccess) {                                                                        \
      FAIL() << "CUDA error at " << __FILE__ << ":" << __LINE__ << " – " << cudaGetErrorString(err); \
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
      return (s.*(&Probe::stitch_context_))->remap_0_x != nullptr;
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

cv::Mat make_identity_map_x(int width, int height) {
  cv::Mat map(height, width, CV_16U);
  for (int y = 0; y < height; ++y) {
    uint16_t* row = map.ptr<uint16_t>(y);
    for (int x = 0; x < width; ++x)
      row[x] = static_cast<uint16_t>(x);
  }
  return map;
}

cv::Mat make_identity_map_y(int width, int height) {
  cv::Mat map(height, width, CV_16U);
  for (int y = 0; y < height; ++y) {
    uint16_t* row = map.ptr<uint16_t>(y);
    for (int x = 0; x < width; ++x)
      row[x] = static_cast<uint16_t>(y);
  }
  return map;
}

cv::Mat make_pattern_image(int width, int height, int image_index) {
  cv::Mat image(height, width, CV_32FC4);
  for (int y = 0; y < height; ++y) {
    cv::Vec4f* row = image.ptr<cv::Vec4f>(y);
    for (int x = 0; x < width; ++x) {
      const float base = static_cast<float>(image_index * 50);
      row[x] = cv::Vec4f(
          base + static_cast<float>(x % 17),
          base + static_cast<float>(y % 19),
          base + static_cast<float>((x + y) % 23),
          255.0f);
    }
  }
  return image;
}

ControlMasks3 make_masks3(
    const std::array<cv::Size, 3>& sizes,
    const std::array<cv::Point, 3>& positions,
    const cv::Mat& seam_index) {
  ControlMasks3 masks;
  masks.img0_col = make_identity_map_x(sizes[0].width, sizes[0].height);
  masks.img0_row = make_identity_map_y(sizes[0].width, sizes[0].height);
  masks.img1_col = make_identity_map_x(sizes[1].width, sizes[1].height);
  masks.img1_row = make_identity_map_y(sizes[1].width, sizes[1].height);
  masks.img2_col = make_identity_map_x(sizes[2].width, sizes[2].height);
  masks.img2_row = make_identity_map_y(sizes[2].width, sizes[2].height);
  masks.whole_seam_mask_image = seam_index.clone();
  masks.positions = {
      SpatialTiff{static_cast<float>(positions[0].x), static_cast<float>(positions[0].y)},
      SpatialTiff{static_cast<float>(positions[1].x), static_cast<float>(positions[1].y)},
      SpatialTiff{static_cast<float>(positions[2].x), static_cast<float>(positions[2].y)}};
  EXPECT_TRUE(masks.is_valid());
  return masks;
}

cv::Mat run_pano3(
    const ControlMasks3& masks,
    const std::array<cv::Mat, 3>& host_inputs,
    int num_levels,
    bool fused,
    int max_output_width = 0,
    bool hard_seam_taps = true) {
  std::array<std::unique_ptr<hm::CudaMat<float4>>, 3> inputs = {
      std::make_unique<hm::CudaMat<float4>>(host_inputs[0]),
      std::make_unique<hm::CudaMat<float4>>(host_inputs[1]),
      std::make_unique<hm::CudaMat<float4>>(host_inputs[2])};
  hm::pano::cuda::CudaStitchPano3<float4, float4> pano(
      /*batch_size=*/1,
      num_levels,
      masks,
      /*quiet=*/true,
      max_output_width);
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

  cv::Mat stale_canvas(pano.canvas_height(), pano.canvas_width(), CV_32FC4, cv::Scalar(7, 11, 13, 17));
  auto canvas = std::make_unique<hm::CudaMat<float4>>(stale_canvas);
  auto result = pano.process(*inputs[0], *inputs[1], *inputs[2], /*stream=*/0, std::move(canvas), fused);
  if (!result.ok()) {
    ADD_FAILURE() << result.status().message();
    return {};
  }
  const cudaError_t sync_status = cudaDeviceSynchronize();
  if (sync_status != cudaSuccess) {
    ADD_FAILURE() << "CUDA error: " << cudaGetErrorString(sync_status);
    return {};
  }
  return result.ConsumeValueOrDie()->download();
}

void expect_mats_near(const cv::Mat& expected, const cv::Mat& actual, float tolerance = 1e-4f) {
  ASSERT_EQ(expected.size(), actual.size());
  ASSERT_EQ(expected.type(), actual.type());
  double max_diff = 0.0;
  cv::Point max_location;
  cv::minMaxLoc(cv::abs(expected.reshape(1) - actual.reshape(1)), nullptr, &max_diff, nullptr, &max_location);
  EXPECT_LE(max_diff, tolerance) << " at (" << max_location.x / expected.channels() << ", " << max_location.y
                                 << ") channel " << max_location.x % expected.channels();
}

} // namespace

// ----------------------------------------------------------------------------
// 3) Soft‐seam trivial: 1×1 labeled seam with value=1 (one-hot for image #1).
//    Expect the output pixel to match image #1 exactly.
// ----------------------------------------------------------------------------
TEST(CudaStitchPano3_SoftSeamTrivial, OneHotLabelSelectsMiddleImage) {
  // 3a) Create a 1×1 indexed seam (CV_8U) with value=1 → selects image #1.
  cv::Mat seam_mask_f(1, 1, CV_8U, cv::Scalar(1));

  // All map to same pixel 0,0
  // 3b) Remap mats same as before:
  cv::Mat map1x(1, 1, CV_16U, cv::Scalar(0)), map1y(1, 1, CV_16U, cv::Scalar(0));
  cv::Mat map2x(1, 1, CV_16U, cv::Scalar(0)), map2y(1, 1, CV_16U, cv::Scalar(0));
  cv::Mat map3x(1, 1, CV_16U, cv::Scalar(0)), map3y(1, 1, CV_16U, cv::Scalar(0));

  // All in same place
  SpatialTiff pos0{0.0f, 0.0f}, pos1{0.0f, 0.0f}, pos2{0.0f, 0.0f};
  std::vector<SpatialTiff> positions = {pos0, pos1, pos2};

  ControlMasks3 masks;
  masks.img0_col = map1x;
  masks.img0_row = map1y;
  masks.img1_col = map2x;
  masks.img1_row = map2y;
  masks.img2_col = map3x;
  masks.img2_row = map3y;
  masks.whole_seam_mask_image = seam_mask_f;
  masks.positions = positions;
  ASSERT_TRUE(masks.is_valid());

  // 3c) Create three 1×1 float images: image1=30.0, image2=60.0, image3=90.0
  using CudaMatF = hm::CudaMat<float4>;
  cv::Mat host1(1, 1, CV_32FC4, cv::Scalar(30.0f, 30.0f, 30.0f, 255.0));
  cv::Mat host2(1, 1, CV_32FC4, cv::Scalar(60.0f, 60.0f, 60.0f, 255.0));
  cv::Mat host3(1, 1, CV_32FC4, cv::Scalar(90.0f, 90.0f, 90.0f, 255.0));
  auto d_img1 = std::make_unique<CudaMatF>(1, 1, 1);
  auto d_img2 = std::make_unique<CudaMatF>(1, 1, 1);
  auto d_img3 = std::make_unique<CudaMatF>(1, 1, 1);
  CUDA_CHECK(d_img1->upload(host1));
  CUDA_CHECK(d_img2->upload(host2));
  CUDA_CHECK(d_img3->upload(host3));

  auto d_canvas = std::make_unique<CudaMatF>(1, 1, 1);

  // 3d) Instantiate with num_levels=1 (soft seam)
  hm::pano::cuda::CudaStitchPano3<float4, float4> stitch(
      /*batch_size=*/1,
      /*num_levels=*/1,
      masks,
      /*quiet=*/true);
  ASSERT_TRUE(stitch.status().ok());

  // 3e) Call process(). Expect output equals image #1 value (60).
  auto resultOr = stitch.process(*d_img1, *d_img2, *d_img3, /*stream=*/0, std::move(d_canvas));
  ASSERT_TRUE(resultOr.ok()) << resultOr.status().message();

  std::unique_ptr<CudaMatF> d_out = std::move(resultOr).ConsumeValueOrDie();
  ASSERT_EQ(d_out->width(), 1);
  ASSERT_EQ(d_out->height(), 1);

  cv::Mat hostOut = d_out->download();
  ASSERT_EQ(hostOut.type(), CV_32FC4);
  cv::Vec4f pixel = hostOut.at<cv::Vec4f>(0, 0);
  EXPECT_NEAR(pixel[0], 60.0f, 1e-3f);
  EXPECT_NEAR(pixel[1], 60.0f, 1e-3f);
  EXPECT_NEAR(pixel[2], 60.0f, 1e-3f);
  // Preserve alpha
  EXPECT_NEAR(pixel[3], 255.0f, 1e-3f);
}

TEST(CudaStitchPano3_MaxOutputWidth, ConstructorScalesMasksBeforeCanvasAllocation) {
  constexpr int W = 64;
  constexpr int H = 32;
  cv::Mat seam_mask(H, 160, CV_8U, cv::Scalar(0));
  seam_mask.colRange(48, 96).setTo(1);
  seam_mask.colRange(96, 160).setTo(2);

  ControlMasks3 masks;
  masks.img0_col = cv::Mat(H, W, CV_16U, cv::Scalar(0));
  masks.img0_row = cv::Mat(H, W, CV_16U, cv::Scalar(0));
  masks.img1_col = cv::Mat(H, W, CV_16U, cv::Scalar(0));
  masks.img1_row = cv::Mat(H, W, CV_16U, cv::Scalar(0));
  masks.img2_col = cv::Mat(H, W, CV_16U, cv::Scalar(0));
  masks.img2_row = cv::Mat(H, W, CV_16U, cv::Scalar(0));
  masks.whole_seam_mask_image = seam_mask;
  masks.positions = {SpatialTiff{0.0f, 0.0f}, SpatialTiff{48.0f, 0.0f}, SpatialTiff{96.0f, 0.0f}};
  ASSERT_TRUE(masks.is_valid());

  hm::pano::cuda::CudaStitchPano3<float4, float4> stitch(
      /*batch_size=*/1,
      /*num_levels=*/0,
      masks,
      /*quiet=*/true,
      /*max_output_width=*/80);

  ASSERT_TRUE(stitch.status().ok()) << stitch.status().message();
  EXPECT_EQ(stitch.canvas_width(), 80);
  EXPECT_EQ(stitch.canvas_height(), 16);
  EXPECT_EQ(masks.canvas_width(), 160u);
  EXPECT_EQ(masks.canvas_height(), 32u);
}

TEST(CudaStitchPano3_SoftSeam, SpecializedThreeMatchesGenericNThree) {
  constexpr int W = 768;
  constexpr int H = 256;
  constexpr int LEVELS = 4;
  const std::array<cv::Size, 3> sizes = {cv::Size(W, H), cv::Size(W, H), cv::Size(W, H)};
  const std::array<cv::Point, 3> positions = {cv::Point(0, 0), cv::Point(0, 0), cv::Point(0, 0)};
  cv::Mat seam(H, W, CV_8U, cv::Scalar(0));
  seam.colRange(W / 3, 2 * W / 3).setTo(1);
  seam.colRange(2 * W / 3, W).setTo(2);
  ControlMasks3 masks3 = make_masks3(sizes, positions, seam);
  const std::array<cv::Mat, 3> host_inputs = {
      make_pattern_image(W, H, 0), make_pattern_image(W, H, 1), make_pattern_image(W, H, 2)};
  const cv::Mat specialized = run_pano3(masks3, host_inputs, LEVELS, /*fused=*/true);
  ASSERT_FALSE(specialized.empty());

  hm::pano::ControlMasksN masks_n;
  masks_n.img_col = {masks3.img0_col, masks3.img1_col, masks3.img2_col};
  masks_n.img_row = {masks3.img0_row, masks3.img1_row, masks3.img2_row};
  masks_n.whole_seam_mask_indexed = seam.clone();
  masks_n.positions = masks3.positions;
  ASSERT_TRUE(masks_n.is_valid());

  std::array<std::unique_ptr<hm::CudaMat<float4>>, 3> inputs = {
      std::make_unique<hm::CudaMat<float4>>(host_inputs[0]),
      std::make_unique<hm::CudaMat<float4>>(host_inputs[1]),
      std::make_unique<hm::CudaMat<float4>>(host_inputs[2])};
  const std::vector<const hm::CudaMat<float4>*> input_ptrs = {inputs[0].get(), inputs[1].get(), inputs[2].get()};
  hm::pano::cuda::CudaStitchPanoN<float4, float4> generic(
      /*batch_size=*/1,
      LEVELS,
      masks_n,
      /*quiet=*/true);
  ASSERT_TRUE(generic.status().ok()) << generic.status().message();
  auto canvas = std::make_unique<hm::CudaMat<float4>>(1, generic.canvas_width(), generic.canvas_height());
  auto generic_result = generic.process(input_ptrs, /*stream=*/0, std::move(canvas));
  ASSERT_TRUE(generic_result.ok()) << generic_result.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());
  const cv::Mat generic_output = generic_result.ConsumeValueOrDie()->download();
  expect_mats_near(specialized, generic_output);
}

TEST(CudaStitchPano3_SoftSeam, BatchTwoUsesCallerStreamAcrossFrames) {
  constexpr int W = 768;
  constexpr int H = 192;
  constexpr int LEVELS = 3;
  const std::array<cv::Size, 3> sizes = {cv::Size(W, H), cv::Size(W, H), cv::Size(W, H)};
  const std::array<cv::Point, 3> positions = {cv::Point(0, 0), cv::Point(0, 0), cv::Point(0, 0)};
  cv::Mat seam(H, W, CV_8U, cv::Scalar(0));
  seam.colRange(W / 3, 2 * W / 3).setTo(1);
  seam.colRange(2 * W / 3, W).setTo(2);
  ControlMasks3 masks = make_masks3(sizes, positions, seam);

  std::array<std::vector<cv::Mat>, 3> host_batches;
  for (int image = 0; image < 3; ++image) {
    host_batches[image].push_back(make_pattern_image(W, H, image));
    cv::Mat changed = make_pattern_image(W, H, image);
    changed += cv::Scalar(3, 5, 7, 0);
    host_batches[image].push_back(changed);
  }
  std::array<hm::CudaMat<float4>, 3> inputs = {
      hm::CudaMat<float4>(host_batches[0]), hm::CudaMat<float4>(host_batches[1]), hm::CudaMat<float4>(host_batches[2])};

  hm::pano::cuda::CudaStitchPano3<float4, float4> full(
      /*batch_size=*/2, LEVELS, masks, /*quiet=*/true, /*max_output_width=*/0);
  ASSERT_TRUE(full.status().ok()) << full.status().message();

  cudaStream_t stream{};
#if defined(USE_VULKAN)
  CUDA_CHECK(cudaStreamCreate(&stream));
#else
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
#endif
  auto full_canvas = std::make_unique<hm::CudaMat<float4>>(2, W, H);
  auto full_result = full.process(inputs[0], inputs[1], inputs[2], stream, std::move(full_canvas));
  ASSERT_TRUE(full_result.ok()) << full_result.status().message();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  auto full_output = full_result.ConsumeValueOrDie();
  const cv::Mat first_full_0 = full_output->download(0);
  const cv::Mat first_full_1 = full_output->download(1);

  std::array<std::vector<cv::Mat>, 3> second_host_batches;
  for (int image = 0; image < 3; ++image) {
    for (int batch = 0; batch < 2; ++batch) {
      cv::Mat changed = make_pattern_image(W, H, image);
      changed += cv::Scalar(19 + batch, 23 + batch, 29 + batch, 0);
      second_host_batches[image].push_back(changed);
    }
  }
  std::array<hm::CudaMat<float4>, 3> second_inputs = {
      hm::CudaMat<float4>(second_host_batches[0]),
      hm::CudaMat<float4>(second_host_batches[1]),
      hm::CudaMat<float4>(second_host_batches[2])};
  const std::vector<cv::Mat> stale_full_batch(2, cv::Mat(H, W, CV_32FC4, cv::Scalar(31, 37, 41, 43)));
  auto second_full_canvas = std::make_unique<hm::CudaMat<float4>>(stale_full_batch);
  auto second_full_result =
      full.process(second_inputs[0], second_inputs[1], second_inputs[2], stream, std::move(second_full_canvas));
  ASSERT_TRUE(second_full_result.ok()) << second_full_result.status().message();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  auto second_full_output = second_full_result.ConsumeValueOrDie();
  const cv::Mat second_full_0 = second_full_output->download(0);
  const cv::Mat second_full_1 = second_full_output->download(1);
  EXPECT_GT(cv::norm(first_full_0, second_full_0, cv::NORM_INF), 1.0);
  EXPECT_GT(cv::norm(first_full_1, second_full_1, cv::NORM_INF), 1.0);
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// ----------------------------------------------------------------------------
// Main runner for Google Test
// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

namespace {
template <typename Pixel>
void check_compact_borrowed_3(bool compact_workspace = true, bool supplied_output = false, bool fused = true) {
  const int w = 97, h = 35, n = 3;
  const int stride = 24;
  const int canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int x = 0; x < canvas_width; ++x)
    seam.col(x).setTo(std::min(n - 1, x * n / canvas_width));
  auto masks = make_masks3(
      {cv::Size(w, h), cv::Size(w, h), cv::Size(w, h)},
      {cv::Point(0, 0), cv::Point(stride, 0), cv::Point(2 * stride, 0)},
      seam);
  for (int levels : {0, 1, 4}) {
    hm::pano::cuda::CudaStitchPano3<Pixel, Pixel> reference(1, levels, masks, true, 0);
    hm::pano::cuda::CudaStitchPano3<Pixel, Pixel> compact(1, levels, masks, true, 0, compact_workspace);
    ASSERT_TRUE(reference.status().ok()) << reference.status().message();
    ASSERT_TRUE(compact.status().ok()) << compact.status().message();
    for (int frame = 0; frame < 3; ++frame) {
      std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
      std::vector<const hm::CudaMat<Pixel>*> ptrs;
      for (int i = 0; i < n; ++i) {
        cv::Mat host = make_pattern_image(w, h, frame + i);
        if (sizeof(Pixel) == 8)
          host.convertTo(host, CV_16FC4);
        inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
        ptrs.push_back(inputs.back().get());
      }
      auto expected = reference.process(*inputs[0], *inputs[1], *inputs[2], 0, nullptr, fused);
      ASSERT_TRUE(expected.ok()) << expected.status().message();
      auto canvas = supplied_output ? std::make_unique<hm::CudaMat<Pixel>>(1, canvas_width, h) : nullptr;
      const auto* supplied_pointer = canvas ? canvas->data() : nullptr;
      auto actual = compact.process(
          *inputs[0],
          *inputs[1],
          *inputs[2],
          0,
          std::move(canvas),
          fused,
          /*borrow_workspace_output=*/!compact_workspace);
      ASSERT_TRUE(actual.ok()) << actual.status().message();
      CUDA_CHECK(cudaDeviceSynchronize());
      auto owned = expected.ConsumeValueOrDie();
      auto borrowed = actual.ConsumeValueOrDie();
      EXPECT_TRUE(owned->owns_memory());
      EXPECT_EQ(borrowed->owns_memory(), supplied_output || levels == 0);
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

// Lock-step guard for the soft-seam mask scalar depth (see cudaPanoN's equivalent). A one-hot mask
// blended at a single level picks exactly one contributor per pixel, so it must reproduce the
// hard-seam kernel byte for byte. This fails if the mask is ever uploaded at a depth the blend
// kernel does not read it at.
template <typename Pixel>
void check_single_level_matches_hard_seam_3() {
  constexpr int w = 97, h = 35, n = 3, stride = 24;
  constexpr int canvas_width = w + stride * (n - 1);
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int x = 0; x < canvas_width; ++x)
    seam.col(x).setTo(std::min(n - 1, x * n / canvas_width));
  for (int x = 0; x < canvas_width; ++x) {
    const int owner = seam.at<uint8_t>(0, x);
    ASSERT_GE(x, stride * owner) << "label " << owner << " starts before its footprint at x=" << x;
    ASSERT_LT(x, stride * owner + w) << "label " << owner << " extends past its footprint at x=" << x;
  }
  auto masks = make_masks3(
      {cv::Size(w, h), cv::Size(w, h), cv::Size(w, h)},
      {cv::Point(0, 0), cv::Point(stride, 0), cv::Point(2 * stride, 0)},
      seam);

  hm::pano::cuda::CudaStitchPano3<Pixel, Pixel> hard(
      1,
      /*num_levels=*/0,
      masks,
      /*quiet=*/true,
      /*max_output_width=*/0,
      /*compact_workspace=*/false);
  hm::pano::cuda::CudaStitchPano3<Pixel, Pixel> soft(
      1,
      /*num_levels=*/1,
      masks,
      /*quiet=*/true,
      /*max_output_width=*/0,
      /*compact_workspace=*/false);
  ASSERT_TRUE(hard.status().ok()) << hard.status().message();
  ASSERT_TRUE(soft.status().ok()) << soft.status().message();

  std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
  for (int i = 0; i < n; ++i) {
    cv::Mat host = make_pattern_image(w, h, i);
    if (sizeof(Pixel) == 8)
      host.convertTo(host, CV_16FC4);
    inputs.push_back(std::make_unique<hm::CudaMat<Pixel>>(host));
  }

  auto hard_out = hard.process(
      *inputs[0],
      *inputs[1],
      *inputs[2],
      0,
      std::make_unique<hm::CudaMat<Pixel>>(1, hard.canvas_width(), hard.canvas_height()));
  ASSERT_TRUE(hard_out.ok()) << hard_out.status().message();
  auto soft_out = soft.process(
      *inputs[0],
      *inputs[1],
      *inputs[2],
      0,
      std::make_unique<hm::CudaMat<Pixel>>(1, soft.canvas_width(), soft.canvas_height()));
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
    ADD_FAILURE() << "hard and one-hot single-level output differ at byte " << first << " (pixel " << pixel % a.cols
                  << "," << pixel / a.cols << "), hard=" << int(a.data[first]) << " soft=" << int(b.data[first]);
  }
}
} // namespace

TEST(CudaPano3SeamMaskTest, SingleLevelMatchesHardSeamFloat4) {
  check_single_level_matches_hard_seam_3<float4>();
}
TEST(CudaPano3SeamMaskTest, SingleLevelMatchesHardSeamHalf4) {
  check_single_level_matches_hard_seam_3<half4>();
}

TEST(CudaPano3CompactTest, BorrowedOutputMatchesOwnedFloat4) {
  check_compact_borrowed_3<float4>();
}
TEST(CudaPano3CompactTest, BorrowedOutputMatchesOwnedHalf4) {
  check_compact_borrowed_3<half4>();
}

TEST(CudaPano3OutputTest, StandardWorkspaceBorrowedOutputMatchesOwnedFloat4) {
  check_compact_borrowed_3<float4>(false);
}
TEST(CudaPano3OutputTest, StandardWorkspaceBorrowedOutputMatchesOwnedHalf4) {
  check_compact_borrowed_3<half4>(false);
}
TEST(CudaPano3OutputTest, BorrowRequestPreservesSuppliedCanvas) {
  check_compact_borrowed_3<half4>(false, true);
}
TEST(CudaPano3OutputTest, StandardWorkspaceBorrowedReferenceRouteMatchesOwnedHalf4) {
  check_compact_borrowed_3<half4>(false, false, false);
}

namespace {

using hm::pano::BlendSettings;

ControlMasks3 make_strip_masks3(int w, int h, int stride) {
  const int canvas_width = w + stride * 2;
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(0));
  for (int x = 0; x < canvas_width; ++x)
    seam.col(x).setTo(std::min(2, x * 3 / canvas_width));
  return make_masks3(
      {cv::Size(w, h), cv::Size(w, h), cv::Size(w, h)},
      {cv::Point(0, 0), cv::Point(stride, 0), cv::Point(2 * stride, 0)},
      seam);
}

cv::Mat run_three(const ControlMasks3& masks, BlendSettings blend, bool fused, const std::vector<cv::Mat>& imgs) {
  hm::pano::cuda::CudaStitchPano3<float4, float4> pano(1, blend, masks, true, 0);
  EXPECT_TRUE(pano.status().ok()) << pano.status().message();
  if (!pano.status().ok())
    return {};
  std::vector<std::unique_ptr<hm::CudaMat<float4>>> ins;
  for (const auto& img : imgs)
    ins.push_back(std::make_unique<hm::CudaMat<float4>>(img));
  auto out = pano.process(
      *ins[0],
      *ins[1],
      *ins[2],
      0,
      std::make_unique<hm::CudaMat<float4>>(1, pano.canvas_width(), pano.canvas_height()),
      fused);
  EXPECT_TRUE(out.ok()) << out.status().message();
  if (!out.ok())
    return {};
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return out.ConsumeValueOrDie()->download();
}

} // namespace

TEST(CudaPano3AlphaTest, RejectsIntegralCompute) {
  const ControlMasks3 masks = make_strip_masks3(97, 35, 24);
  hm::pano::cuda::CudaStitchPano3<uchar3, uchar3> pano(1, BlendSettings::Alpha(0.2f), masks, true, 0);
  EXPECT_EQ(pano.status().code(), cudaErrorNotSupported);
}

TEST(CudaPano3AlphaTest, ZeroFeatherMatchesHardSeam) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks3 masks = make_strip_masks3(w, h, stride);
  const std::vector<cv::Mat> imgs = {
      make_pattern_image(w, h, 0), make_pattern_image(w, h, 1), make_pattern_image(w, h, 2)};

  for (bool fused : {false, true}) {
    const cv::Mat hard = run_three(masks, BlendSettings::HardSeam(), fused, imgs);
    const cv::Mat alpha = run_three(masks, BlendSettings::Alpha(0.0f), fused, imgs);
    ASSERT_FALSE(hard.empty());
    ASSERT_FALSE(alpha.empty());
    ASSERT_EQ(hard.total() * hard.elemSize(), alpha.total() * alpha.elemSize());
    EXPECT_EQ(std::memcmp(hard.data, alpha.data, hard.total() * hard.elemSize()), 0) << "fused=" << fused;
  }
}

TEST(CudaPano3AlphaTest, ConstantInputIsPreservedExactly) {
  constexpr int w = 97, h = 35, stride = 32;
  const ControlMasks3 masks = make_strip_masks3(w, h, stride);
  const cv::Vec4f colour(55.0f, 95.0f, 185.0f, 255.0f);
  const std::vector<cv::Mat> imgs(3, cv::Mat(h, w, CV_32FC4, colour));

  for (bool fused : {false, true}) {
    const cv::Mat out = run_three(masks, BlendSettings::Alpha(0.2f), fused, imgs);
    ASSERT_FALSE(out.empty());
    for (int y = 0; y < out.rows; ++y) {
      const cv::Vec4f* row = out.ptr<cv::Vec4f>(y);
      for (int x = 0; x < out.cols; ++x) {
        if (row[x][3] == 0.0f)
          continue;
        for (int c = 0; c < 3; ++c) {
          EXPECT_NEAR(row[x][c], colour[c], 1e-3f) << "fused=" << fused << " (" << x << "," << y << ") ch " << c;
        }
      }
    }
  }
}

TEST(CudaPano3AlphaTest, FeatherChangesOnlyTheSeamBand) {
  constexpr int w = 129, h = 24, stride = 64;
  const ControlMasks3 masks = make_strip_masks3(w, h, stride);
  const std::vector<cv::Mat> imgs = {
      make_pattern_image(w, h, 1), make_pattern_image(w, h, 2), make_pattern_image(w, h, 3)};

  const cv::Mat hard = run_three(masks, BlendSettings::HardSeam(), false, imgs);
  const cv::Mat alpha = run_three(masks, BlendSettings::Alpha(0.15f), false, imgs);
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

TEST(CudaPano3AlphaTest, RejectsOutOfRangeFeather) {
  constexpr int w = 64, h = 16, stride = 32;
  const ControlMasks3 masks = make_strip_masks3(w, h, stride);
  hm::pano::cuda::CudaStitchPano3<float4, float4> pano(1, BlendSettings::Alpha(-0.5f), masks, true, 0, false);
  EXPECT_FALSE(pano.status().ok());
}

// The field's builder turns the masks down before the constructor uploads a map, so a map that is
// not 16-bit comes back as its status and no map is left on the device. The uploads used to come
// first, and a build with assertions aborted on the first camera's column map.
TEST(CudaPano3AlphaTest, RejectsRemapMapsThatAreNot16Bit) {
  constexpr int w = 64, h = 16, stride = 32;
  ControlMasks3 masks = make_strip_masks3(w, h, stride);
  masks.img0_col.convertTo(masks.img0_col, CV_32F);
  hm::pano::cuda::CudaStitchPano3<float4, float4> pano(1, BlendSettings::Alpha(0.2f), masks, true, 0, false);
  EXPECT_EQ(pano.status().code(), cudaErrorInvalidValue);
  EXPECT_NE(pano.status().message().find("CV_16U"), std::string::npos) << pano.status().message();
  EXPECT_FALSE(has_remap_maps(pano));
}

// The reference and fused paths share one blend dispatch, so they must agree in alpha mode too.
TEST(CudaPano3AlphaTest, FusedMatchesReference) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks3 masks = make_strip_masks3(w, h, stride);
  const std::vector<cv::Mat> imgs = {
      make_pattern_image(w, h, 0), make_pattern_image(w, h, 1), make_pattern_image(w, h, 2)};

  const cv::Mat reference = run_three(masks, BlendSettings::Alpha(0.15f), false, imgs);
  const cv::Mat fused = run_three(masks, BlendSettings::Alpha(0.15f), true, imgs);
  ASSERT_FALSE(reference.empty());
  ASSERT_FALSE(fused.empty());
  expect_mats_near(reference, fused);
}

TEST(CudaPano3AlphaTest, CompactManagedOutputWorks) {
  constexpr int w = 97, h = 35, stride = 24;
  const ControlMasks3 masks = make_strip_masks3(w, h, stride);
  hm::pano::cuda::CudaStitchPano3<float4, float4> reference(1, BlendSettings::Alpha(0.12f), masks, true, 0, false);
  hm::pano::cuda::CudaStitchPano3<float4, float4> compact(1, BlendSettings::Alpha(0.12f), masks, true, 0, true);
  ASSERT_TRUE(reference.status().ok()) << reference.status().message();
  ASSERT_TRUE(compact.status().ok()) << compact.status().message();
  EXPECT_GT(reference.feather_radius_px(), 0.0f);

  std::vector<std::unique_ptr<hm::CudaMat<float4>>> ins;
  for (int i = 0; i < 3; ++i)
    ins.push_back(std::make_unique<hm::CudaMat<float4>>(make_pattern_image(w, h, i)));

  auto expected = reference.process(*ins[0], *ins[1], *ins[2], 0, nullptr);
  ASSERT_TRUE(expected.ok()) << expected.status().message();
  auto actual = compact.process(*ins[0], *ins[1], *ins[2], 0, nullptr);
  ASSERT_TRUE(actual.ok()) << actual.status().message();
  CUDA_CHECK(cudaDeviceSynchronize());
  cv::Mat a = expected.ConsumeValueOrDie()->download();
  cv::Mat b = actual.ConsumeValueOrDie()->download();
  ASSERT_EQ(a.total() * a.elemSize(), b.total() * b.elemSize());
  EXPECT_EQ(std::memcmp(a.data, b.data, a.total() * a.elemSize()), 0);
}

// `fused` is a per-call argument, and the two soft-seam remap routes do not agree on a sample that
// is out of range: the reference route writes opaque black there, FusedRemapToFullKernel3
// transparent black.
// cudaFull1/cudaFull2 are cleared outside their footprints on the first frame only, which is only
// sound if each route overwrites everything inside them that the other one wrote. Alternate the
// routes on one stitcher and require each frame to be the one its route owes on its own. The
// out-of-range samples are what make the two routes differ at all.
TEST(CudaStitchPano3_Workspace, AlternatingRemapRoutesMatchDedicatedStitchers) {
  constexpr int W = 256;
  constexpr int H = 128;
  constexpr int LEVELS = 3;
  constexpr uint16_t UNMAPPED = 65535;
  const std::array<cv::Size, 3> sizes = {cv::Size(W, H), cv::Size(W, H), cv::Size(W, H)};
  const std::array<cv::Point, 3> positions = {cv::Point(0, 0), cv::Point(0, 0), cv::Point(0, 0)};

  cv::Mat seam(H, W, CV_8U, cv::Scalar(0));
  seam.colRange(W / 3, 2 * W / 3).setTo(1);
  seam.colRange(2 * W / 3, W).setTo(2);
  ControlMasks3 masks = make_masks3(sizes, positions, seam);
  const cv::Rect hole(W / 2 - 8, H / 2 - 8, 16, 16);
  masks.img1_col(hole).setTo(UNMAPPED);
  masks.img1_row(hole).setTo(UNMAPPED);
  // An unmapped sample is not enough on its own: the reference route writes transparent black
  // there, which is what the fused route writes too. A sample that is merely out of range gets
  // opaque black instead, and that is the value the fused route has to overwrite, not inherit.
  const cv::Rect out_of_range(W / 2 + 16, H / 2 - 8, 16, 16);
  masks.img1_col(out_of_range).setTo(static_cast<uint16_t>(W + 1000));
  masks.img1_row(out_of_range).setTo(static_cast<uint16_t>(H + 1000));
  // The fused route stores each camera's pixel in its own branch, so the other two cameras get a
  // block as well, each inside its own label.
  const cv::Rect out_of_range0(W / 6 - 8, H / 2 - 8, 16, 16), out_of_range2(5 * W / 6 - 8, H / 2 - 8, 16, 16);
  masks.img0_col(out_of_range0).setTo(static_cast<uint16_t>(W + 1000));
  masks.img0_row(out_of_range0).setTo(static_cast<uint16_t>(H + 1000));
  masks.img2_col(out_of_range2).setTo(static_cast<uint16_t>(W + 1000));
  masks.img2_row(out_of_range2).setTo(static_cast<uint16_t>(H + 1000));
  // What the fused route owes cannot come from a stitcher that runs it: a remap that skipped a
  // store would skip it there too, and the two would agree on whatever the allocator handed back.
  // With the three blocks unmapped rather than out of range, the reference route fills the three
  // buffers with what the fused one has to write, transparent black, and the kernel under test is
  // not in the expectation.
  ControlMasks3 unmapped_masks = masks;
  for (cv::Mat* map :
       {&unmapped_masks.img0_col,
        &unmapped_masks.img0_row,
        &unmapped_masks.img1_col,
        &unmapped_masks.img1_row,
        &unmapped_masks.img2_col,
        &unmapped_masks.img2_row}) {
    *map = map->clone();
  }
  unmapped_masks.img0_col(out_of_range0).setTo(UNMAPPED);
  unmapped_masks.img0_row(out_of_range0).setTo(UNMAPPED);
  unmapped_masks.img1_col(out_of_range).setTo(UNMAPPED);
  unmapped_masks.img1_row(out_of_range).setTo(UNMAPPED);
  unmapped_masks.img2_col(out_of_range2).setTo(UNMAPPED);
  unmapped_masks.img2_row(out_of_range2).setTo(UNMAPPED);

  const std::array<cv::Mat, 3> host_inputs = {
      make_pattern_image(W, H, 0), make_pattern_image(W, H, 1), make_pattern_image(W, H, 2)};
  const cv::Mat only_legacy = run_pano3(masks, host_inputs, LEVELS, /*fused=*/false);
  const cv::Mat fused_expected = run_pano3(unmapped_masks, host_inputs, LEVELS, /*fused=*/false);
  ASSERT_FALSE(only_legacy.empty());
  ASSERT_FALSE(fused_expected.empty());
  // The premise. Inside each block the two routes owe different pixels, so a fused frame that
  // kept what the reference frame before it stored there matches neither expectation.
  for (const cv::Rect& block : {out_of_range0, out_of_range, out_of_range2}) {
    EXPECT_GT(cv::norm(only_legacy(block), fused_expected(block), cv::NORM_INF), 1.0) << block;
  }

  std::array<std::unique_ptr<hm::CudaMat<float4>>, 3> inputs = {
      std::make_unique<hm::CudaMat<float4>>(host_inputs[0]),
      std::make_unique<hm::CudaMat<float4>>(host_inputs[1]),
      std::make_unique<hm::CudaMat<float4>>(host_inputs[2])};
  hm::pano::cuda::CudaStitchPano3<float4, float4> pano(
      /*batch_size=*/1, LEVELS, masks, /*quiet=*/true, /*max_output_width=*/0);
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();

  for (const bool fused : {false, true, false, true}) {
    SCOPED_TRACE(fused ? "fused" : "legacy");
    cv::Mat stale_canvas(pano.canvas_height(), pano.canvas_width(), CV_32FC4, cv::Scalar(7, 11, 13, 17));
    auto canvas = std::make_unique<hm::CudaMat<float4>>(stale_canvas);
    auto result = pano.process(*inputs[0], *inputs[1], *inputs[2], /*stream=*/0, std::move(canvas), fused);
    ASSERT_TRUE(result.ok()) << result.status().message();
    CUDA_CHECK(cudaDeviceSynchronize());
    expect_mats_near(fused ? fused_expected : only_legacy, result.ConsumeValueOrDie()->download());
  }
}

// Counterpart to CudaPanoHardSeamTest.UnmappedSamplesComeOutBlackWithoutACanvasClear and its
// N-camera twin. The three-camera hard seam lost the same full-canvas memset on the fused route,
// so a kernel owes black to a pixel it cannot source. Every other seam in this file is a total
// partition with resolvable remap tables, so a kernel that handed that pixel back whatever the
// canvas arrived with would still pass. Punch an unmapped hole to make the case exist, and run it
// on both routes, with the seam map's tap table and without. With the table both routes are the
// kernel that reads it, and the black is that kernel's store. Without it the fused route gets it
// from FusedRemapHardSeam3's own store, and the reference route from the launch of the camera
// that owns the pixel, which stores the default for a map entry it cannot follow. That route's
// memset is for the pixels no launch writes, and blendRemapped_test holds it. All four owe the
// same answer.
TEST(CudaStitchPano3_HardSeam, UnmappedSamplesComeOutBlackWithoutACanvasClear) {
  constexpr int W = 192;
  constexpr int H = 64;
  constexpr uint16_t kUnmapped = 65535;
  const std::array<cv::Size, 3> sizes = {cv::Size(W, H), cv::Size(W, H), cv::Size(W, H)};
  const std::array<cv::Point, 3> positions = {cv::Point(0, 0), cv::Point(0, 0), cv::Point(0, 0)};

  cv::Mat seam(H, W, CV_8U, cv::Scalar(0));
  seam.colRange(W / 3, 2 * W / 3).setTo(1);
  seam.colRange(2 * W / 3, W).setTo(2);
  ControlMasks3 masks = make_masks3(sizes, positions, seam);
  // Inside label 1's half-open span, so image 1 owns these pixels and no other camera can cover
  // for it.
  const cv::Rect hole(W / 3 + 8, 8, 16, 16);
  masks.img1_col(hole).setTo(kUnmapped);
  masks.img1_row(hole).setTo(kUnmapped);

  const std::array<cv::Mat, 3> host_inputs = {
      make_pattern_image(W, H, 0), make_pattern_image(W, H, 1), make_pattern_image(W, H, 2)};

  for (const bool taps : {true, false}) {
    for (const bool fused : {false, true}) {
      SCOPED_TRACE(
          ::testing::Message() << (fused ? "fused" : "reference")
                               << (taps ? ", from the tap table" : ", from the seam map"));
      const cv::Mat out = run_pano3(masks, host_inputs, /*num_levels=*/0, fused, /*max_output_width=*/0, taps);
      ASSERT_FALSE(out.empty());
      ASSERT_EQ(out.type(), CV_32FC4);
      ASSERT_EQ(out.cols, W);

      for (int y = hole.y; y < hole.y + hole.height; ++y) {
        for (int x = hole.x; x < hole.x + hole.width; ++x) {
          const cv::Vec4f pixel = out.at<cv::Vec4f>(y, x);
          ASSERT_EQ(pixel, cv::Vec4f(0.0f, 0.0f, 0.0f, 0.0f)) << "unmapped pixel kept at (" << x << "," << y << ")";
        }
      }
      // And the rest of the canvas is real content, not the poison run_pano3 seeded it with.
      EXPECT_NE(out.at<cv::Vec4f>(hole.y, hole.x + hole.width + 1), cv::Vec4f(0.0f, 0.0f, 0.0f, 0.0f));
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

// Scratch is cleared only outside each camera's remap footprint, and only where a frame can have
// dirtied it. A blend that is not handed a canvas it can write runs in place over image 0's
// canvas, so outside image 0's footprint that canvas holds the previous panorama until the clear
// takes it back to transparent, and inside it until the remap stores over it - every pixel of
// it, whether the maps have a sample for the pixel or not. Two stitchers get a different frame
// each, on different remap routes, before both get the same one: what they return for it must
// not depend on what came before.
//
// The fixture is built so that a pixel the clear or the remap missed is one the blend reads.
// Image 0 is a block inside image 1, so its footprint has a strip on all four sides and image 1
// covers each of them: what a missed strip would hold is the last frame's image 1. Label 0 runs
// past the footprint over those strips, so a Laplacian blend looks for image 0 there. Image 0's
// maps have an unmapped block and an out-of-range one. And the frame under test has transparent
// pixels in image 1 across the strips and the blocks: an alpha blend gives image 0 no weight
// outside its coverage, and only a transparent image 1 sends it to image 0's canvas.
//
// Comparing against a stitcher that has seen nothing would prove less. Its scratch comes from the
// allocator, which hands back the block the last stitcher of that shape freed, so a clear that
// missed a strip would miss it in both and the two would still agree.
template <typename Pixel>
void check_result_depends_on_current_frame_only_3(bool compact_workspace) {
  // Images 1 and 2 cover every row of columns [0, w) and [stride, stride + w).
  const int w = 513, stride = 400;
  const int canvas_width = stride + w, canvas_height = 41;
  // Image 0's footprint: columns [inset, inset + w0) of rows [rise, rise + h0).
  const int inset = 150, rise = 3, w0 = 53, h0 = canvas_height - 2 * rise;
  // Label 0 takes every row of two columns more than image 0's footprint on either side, and
  // label 1 stops one column short of image 1's right edge.
  cv::Mat seam(canvas_height, canvas_width, CV_8U, cv::Scalar(1));
  seam.colRange(inset - 2, inset + w0 + 2).setTo(0);
  seam.colRange(w - 1, canvas_width).setTo(2);
  auto masks = make_masks3(
      {cv::Size(w0, h0), cv::Size(w, canvas_height), cv::Size(w, canvas_height)},
      {cv::Point(inset, rise), cv::Point(0, 0), cv::Point(stride, 0)},
      seam);
  punch_map_holes(masks.img0_col, masks.img0_row);
  ASSERT_TRUE(masks.is_valid());
  const auto upload_frame = [&](int frame) {
    std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
    for (int i = 0; i < 3; ++i) {
      cv::Mat host =
          i == 0 ? make_pattern_image(w0, h0, 3 * frame) : make_pattern_image(w, canvas_height, 3 * frame + i);
      if (frame == 0 && i == 1) {
        // Part of each block and of the rows above and below image 0, then part of the columns on
        // either side of it, then a few pixels where image 0 would be had its position been lost.
        make_transparent(host, cv::Rect(inset + 18, 0, 21, canvas_height));
        make_transparent(host, cv::Rect(inset - 2, 10, 2, 10));
        make_transparent(host, cv::Rect(inset + w0, 10, 2, 10));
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
    for (const bool fused : {true, false}) {
      SCOPED_TRACE(std::string(name) + (fused ? " fused" : " reference"));
      std::vector<cv::Mat> results;
      // Both stitchers stay alive until the comparison, so neither inherits the other's scratch.
      std::vector<std::unique_ptr<hm::pano::cuda::CudaStitchPano3<Pixel, Pixel>>> stitchers;
      for (const int earlier_frame : {1, 2}) {
        stitchers.push_back(std::make_unique<hm::pano::cuda::CudaStitchPano3<Pixel, Pixel>>(
            1, blend, masks, true, 0, compact_workspace));
        auto& stitcher = *stitchers.back();
        ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
        for (const int frame : {earlier_frame, 0}) {
          // The earlier frame goes down one route in one stitcher and the other in the other.
          const bool route = frame == 0 ? fused : (earlier_frame == 1) == fused;
          const auto inputs = upload_frame(frame);
          // Borrowed, so that a standard workspace blends in image 0's canvas too. An owned
          // canvas would take the blend itself and leave that scratch clean; the output-route
          // tests cover the frames that mix the two.
          auto out =
              stitcher.process(*inputs[0], *inputs[1], *inputs[2], 0, nullptr, route, /*borrow_workspace_output=*/true);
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
}

} // namespace

TEST(CudaStitchPano3_Workspace, ResultDependsOnCurrentFrameOnlyFloat4) {
  check_result_depends_on_current_frame_only_3<float4>(/*compact_workspace=*/false);
}
TEST(CudaStitchPano3_Workspace, ResultDependsOnCurrentFrameOnlyHalf4) {
  check_result_depends_on_current_frame_only_3<half4>(/*compact_workspace=*/false);
}
TEST(CudaStitchPano3_Workspace, CompactResultDependsOnCurrentFrameOnly) {
  check_result_depends_on_current_frame_only_3<float4>(/*compact_workspace=*/true);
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
class TapProbe : public hm::pano::cuda::CudaStitchPano3<T_pipeline, T_compute> {
 public:
  using hm::pano::cuda::CudaStitchPano3<T_pipeline, T_compute>::CudaStitchPano3;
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
// expects nothing outside its footprint; the earlier frame differs between two stitchers, and
// goes down the other remap route in one of them, so that a clear left out would show. For it to
// show in every blend something has to read the first buffer past its footprint: the seam sits a
// pixel inside the first camera's edge, which sends a pyramid there, and the frame under test
// has a block of transparent pixels in image 1 beyond that edge, which sends the one-level and
// alpha blends there for want of the pixel's owner.
//
// Each stitcher has a twin with no lone-tap table, which remaps the cameras before it blends
// them. A blend that reads the cameras through their maps remaps nothing, and has to write that
// twin's bytes on every route.
template <typename Pixel>
void check_output_routes_agree_3(bool compact_workspace, int batch = 1) {
  using hm::pano::BlendSettings;
  using Stitcher = TapProbe<Pixel, Pixel>;
  constexpr int n = 3;
  const int w = 97, h = 35, stride = 24, canvas_width = w + 2 * stride;
  // Camera i covers [i * stride, i * stride + w), and labels 0 and 1 each stop one pixel short of
  // their owner's right edge.
  cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(2));
  seam.colRange(0, w - 1).setTo(0);
  seam.colRange(w - 1, stride + w - 1).setTo(1);
  const auto masks = make_masks3(
      {cv::Size(w, h), cv::Size(w, h), cv::Size(w, h)},
      {cv::Point(0, 0), cv::Point(stride, 0), cv::Point(2 * stride, 0)},
      seam);
  const size_t row_bytes = canvas_width * sizeof(Pixel);
  const int padded_pitch = static_cast<int>(row_bytes + 5 * sizeof(Pixel));
  hm::CudaMat<unsigned char> padded_rows(batch, padded_pitch, h);
  ASSERT_TRUE(padded_rows.is_valid());

  const auto run = [&](Stitcher& stitcher, OutputRoute route, bool fused, int frame, cv::Mat* result) {
    std::vector<std::unique_ptr<hm::CudaMat<Pixel>>> inputs;
    std::vector<const hm::CudaMat<Pixel>*> ptrs;
    for (int i = 0; i < n; ++i) {
      std::vector<cv::Mat> images;
      for (int b = 0; b < batch; ++b) {
        cv::Mat host = make_pattern_image(w, h, n * (frame + 3 * b) + i);
        // Canvas columns 100 to 104, which image 1 owns and image 0 does not reach.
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
    auto out =
        stitcher.process(*ptrs[0], *ptrs[1], *ptrs[2], 0, std::move(canvas), fused, route == OutputRoute::kBorrowed);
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
    for (const bool fused : {true, false}) {
      SCOPED_TRACE(std::string(name) + (fused ? " fused" : " reference"));
      std::vector<cv::Mat> results;
      std::vector<std::string> labels;
      // Every stitcher stays alive until the comparison, so none inherits another's scratch.
      std::vector<std::unique_ptr<Stitcher>> stitchers;
      for (const OutputRoute earlier : routes) {
        for (const OutputRoute later : routes) {
          for (const int earlier_frame : {1, 2}) {
            // With the lone-tap table and without it.
            for (const bool tapped : {true, false}) {
              stitchers.push_back(std::make_unique<Stitcher>(batch, blend, masks, true, 0, compact_workspace));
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
              // The earlier frame goes down this remap route after frame 1 and the other after 2.
              run(stitcher, earlier, (earlier_frame == 1) == fused, earlier_frame, &ignored);
              run(stitcher, later, fused, 0, &result);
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
}

} // namespace

TEST(CudaStitchPano3_Output, EveryOutputRouteGivesTheSamePixelsFloat4) {
  check_output_routes_agree_3<float4>(/*compact_workspace=*/false);
}
TEST(CudaStitchPano3_Output, EveryOutputRouteGivesTheSamePixelsHalf4) {
  check_output_routes_agree_3<half4>(/*compact_workspace=*/false);
}
TEST(CudaStitchPano3_Output, EveryCompactOutputRouteGivesTheSamePixels) {
  check_output_routes_agree_3<float4>(/*compact_workspace=*/true);
}
TEST(CudaStitchPano3_Output, EveryCompactOutputRouteGivesTheSamePixelsHalf4) {
  check_output_routes_agree_3<half4>(/*compact_workspace=*/true);
}
TEST(CudaStitchPano3_Output, EveryOutputRouteGivesTheSamePixelsBatchOfTwo) {
  check_output_routes_agree_3<float4>(/*compact_workspace=*/false, /*batch=*/2);
  check_output_routes_agree_3<float4>(/*compact_workspace=*/true, /*batch=*/2);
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
// in how much unmapped border surrounds two of the cameras' samples. The border moves the
// rectangles and nothing else - an unmapped entry is remapped to the zero the scratch already
// holds - so the two panoramas have to agree byte for byte, down either remap route. A rectangle
// one pixel short costs the tight layout a column or a row of its pyramid, and the bordered
// layout only border.
//
// The fixture is built so that the loss shows. The two cameras are blocks inside the third, with
// every edge at an odd coordinate, where a rectangle one pixel short is one pixel short a level
// down as well. Across a band around the blocks the three labels take turns from pixel to pixel,
// so that below level 0 every camera has a say everywhere in the band, and a level the pyramid
// cut short is not something the reconstruction puts back. The first camera and the last take
// turns as the one that fills the canvas, which makes each camera a block at least once.
//
// What this leaves out. A rectangle that is too large passes, the whole image included: the
// comparison shows that the rectangles the stitcher passes are not short, and not that it passes
// any at all. The camera that fills the canvas has the same maps in both layouts, so its own
// rectangle is not under test. A compact workspace builds its
// first image's levels whole whatever it is told, so the compact runs say nothing of the first
// camera's rectangle. One frame, float4, a batch of one.
void check_extents_are_remap_footprints_3(bool compact_workspace) {
  using Stitcher = hm::pano::cuda::CudaStitchPano3<float4, float4>;
  constexpr int n = 3;
  const int canvas_width = 545, canvas_height = 201, levels = 4;
  // The blocks: columns [183, 223) of rows [165, 195), and columns [203, 247) of rows [167, 197).
  const std::array<cv::Rect, n - 1> blocks = {cv::Rect(183, 165, 40, 30), cv::Rect(203, 167, 44, 30)};
  const std::array<MapBorder, n - 1> borders = {MapBorder{3, 2, 5, 4}, MapBorder{1, 3, 2, 4}};
  const cv::Rect band(179, 160, 72, canvas_height - 160);
  for (const int filler : {n - 1, 0}) {
    // Outside the band every pixel is the canvas-wide camera's.
    cv::Mat seam(canvas_height, canvas_width, CV_8U, cv::Scalar(filler));
    for (int y = band.y; y < band.br().y; ++y) {
      for (int x = band.x; x < band.br().x; ++x)
        seam.at<uint8_t>(y, x) = static_cast<uint8_t>((x + y) % n);
    }
    std::array<cv::Size, n> sizes;
    std::array<cv::Point, n> positions;
    std::array<int, n> block_of;
    for (int i = 0, block = 0; i < n; ++i) {
      block_of[i] = i == filler ? -1 : block++;
      sizes[i] = i == filler ? cv::Size(canvas_width, canvas_height) : blocks[block_of[i]].size();
      positions[i] = i == filler ? cv::Point(0, 0) : blocks[block_of[i]].tl();
    }
    std::vector<std::unique_ptr<hm::CudaMat<float4>>> inputs;
    for (int i = 0; i < n; ++i)
      inputs.push_back(std::make_unique<hm::CudaMat<float4>>(make_pattern_image(sizes[i].width, sizes[i].height, i)));
    for (const bool fused : {true, false}) {
      SCOPED_TRACE(
          testing::Message() << "image " << filler << " fills the canvas, " << (fused ? "fused" : "reference"));
      std::vector<cv::Mat> results;
      for (const bool bordered : {false, true}) {
        ControlMasks3 masks = make_masks3(sizes, positions, seam);
        const std::array<cv::Mat*, n> map_x = {&masks.img0_col, &masks.img1_col, &masks.img2_col};
        const std::array<cv::Mat*, n> map_y = {&masks.img0_row, &masks.img1_row, &masks.img2_row};
        for (int i = 0; bordered && i < n; ++i) {
          if (i == filler)
            continue;
          const MapBorder& border = borders[block_of[i]];
          add_unmapped_border(*map_x[i], *map_y[i], border);
          masks.positions[i] = SpatialTiff{
              static_cast<float>(positions[i].x - border.left), static_cast<float>(positions[i].y - border.top)};
        }
        ASSERT_TRUE(masks.is_valid());
        Stitcher stitcher(1, levels, masks, true, 0, compact_workspace);
        ASSERT_TRUE(stitcher.status().ok()) << stitcher.status().message();
        auto out = stitcher.process(*inputs[0], *inputs[1], *inputs[2], 0, nullptr, fused);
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
}

} // namespace

TEST(CudaStitchPano3_Extent, UnmappedBorderAroundACameraChangesNothing) {
  check_extents_are_remap_footprints_3(/*compact_workspace=*/false);
}
TEST(CudaStitchPano3_Extent, UnmappedBorderAroundACameraChangesNothingCompact) {
  check_extents_are_remap_footprints_3(/*compact_workspace=*/true);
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

// A canvas nothing has written yet, filled with a value that is not black.
template <typename T>
std::unique_ptr<hm::CudaMat<T>> make_stale_canvas(int width, int height, int batch = 1) {
  auto canvas = std::make_unique<hm::CudaMat<T>>(batch, width, height);
  EXPECT_EQ(cudaMemset(canvas->data(), 0x5a, canvas->size()), cudaSuccess);
  return canvas;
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
// StitchingContext3::blend_wrote_scratch.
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

// As check_output_routes_agree_3(), for a pipeline whose canvas is not the compute type: the
// pixels do not depend on the route a frame takes or on the one the frame before it took. The
// blend that writes the canvas leaves the scratch alone, the copy route blends in it, and a
// compact Laplacian blend of more than one level runs over it either way, so each order leaves
// the next frame's remap a different buffer to start from. The earlier frame goes down the other
// remap route in one stitcher of each pair.
//
// Pixels that do not depend on the route cannot say which one a frame took, and a stitcher that
// never let the blend write the canvas would pass on them. What says it is that note: after
// every frame, down either remap route, it has to be what the frame's canvas and workspace call
// for - the first camera's scratch written by the copy route and by a compact pyramid, and by
// nothing else.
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
void check_converted_routes_agree_3(bool compact_workspace, int batch = 1) {
  using hm::pano::BlendSettings;
  using Stitcher = ScratchWitness<Compute>;
  constexpr int n = 3;
  constexpr unsigned char stale = 0x5a;
  const int w = 97, h = 35, stride = 24, canvas_width = w + 2 * stride;
  const size_t row_bytes = canvas_width * sizeof(uchar4);
  const int padded_pitch = static_cast<int>(row_bytes + 5 * sizeof(uchar4));
  hm::CudaMat<unsigned char> padded_rows(batch, padded_pitch, h);
  ASSERT_TRUE(padded_rows.is_valid());

  const auto run = [&](Stitcher& stitcher, ConvertedRoute route, bool fused, int frame, cv::Mat* result) {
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
    auto out = stitcher.process(*inputs[0], *inputs[1], *inputs[2], 0, std::move(canvas), fused);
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
  // Camera i covers [i * stride, i * stride + w). Label 1 stops one pixel short of its owner's
  // right edge, and label 0 one pixel short of its own or one pixel past it.
  for (const int label_end : {w - 1, w + 1}) {
    cv::Mat seam(h, canvas_width, CV_8U, cv::Scalar(2));
    seam.colRange(0, label_end).setTo(0);
    seam.colRange(label_end, stride + w - 1).setTo(1);
    const auto masks = make_masks3(
        {cv::Size(w, h), cv::Size(w, h), cv::Size(w, h)},
        {cv::Point(0, 0), cv::Point(stride, 0), cv::Point(2 * stride, 0)},
        seam);
    for (const auto& [name, blend] : blends) {
      for (const bool fused : {true, false}) {
        SCOPED_TRACE(
            std::string(name) + (fused ? " fused" : " reference") +
            (label_end > w ? ", label past the footprint" : ""));
        std::vector<cv::Mat> results;
        std::vector<std::string> labels;
        // Only a canvas of another size has its blend made in the scratch and copied over. A
        // compact pyramid of more than one level runs over the scratch wherever its result goes.
        const bool in_place =
            compact_workspace && blend.mode == hm::pano::BlendMode::kLaplacian && blend.num_levels > 1;
        std::set<std::string> off_route;
        // A frame that remaps clears what the frame before it left in the scratch, so the flag is
        // that frame's own. One that reads the cameras through their maps clears nothing, and the flag
        // stays set once a frame has blended there.
        const auto note_route =
            [&](const Stitcher& stitcher, ConvertedRoute route, bool fused_remap, bool wrote_before) {
              const bool wrote = GPU_BACKEND_VULKAN || route == ConvertedRoute::kLarger ||
                  (wrote_before && stitcher.reads_through_maps());
              if (stitcher.blend_wrote_scratch() != (wrote || in_place))
                off_route.insert(
                    std::string(route_name(route)) + (fused_remap ? ", fused" : ", reference") +
                    (stitcher.reads_through_maps() ? "" : ", remapped first"));
            };
        // Every stitcher stays alive until the comparison, so none inherits another's scratch.
        std::vector<std::unique_ptr<Stitcher>> stitchers;
        for (const ConvertedRoute earlier : routes) {
          for (const ConvertedRoute later : routes) {
            for (const int earlier_frame : {1, 2}) {
              // With the lone-tap table and without it.
              for (const bool tapped : {true, false}) {
                stitchers.push_back(std::make_unique<Stitcher>(batch, blend, masks, true, 0, compact_workspace));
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
                // The earlier frame goes down this remap route after frame 1 and the other after 2.
                run(stitcher, earlier, (earlier_frame == 1) == fused, earlier_frame, &ignored);
                note_route(stitcher, earlier, (earlier_frame == 1) == fused, false);
                run(stitcher, later, fused, 0, &result);
                note_route(stitcher, later, fused, earlier == ConvertedRoute::kLarger);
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
}

} // namespace

TEST(CudaStitchPano3_Output, EveryConvertedRouteGivesTheSamePixelsFloat4) {
  check_converted_routes_agree_3<float4>(/*compact_workspace=*/false);
}
TEST(CudaStitchPano3_Output, EveryConvertedRouteGivesTheSamePixelsHalf3) {
  check_converted_routes_agree_3<half3>(/*compact_workspace=*/false);
}
TEST(CudaStitchPano3_Output, EveryCompactConvertedRouteGivesTheSamePixels) {
  check_converted_routes_agree_3<float4>(/*compact_workspace=*/true);
  check_converted_routes_agree_3<half3>(/*compact_workspace=*/true);
}
TEST(CudaStitchPano3_Output, EveryConvertedRouteGivesTheSamePixelsBatchOfTwo) {
  check_converted_routes_agree_3<float4>(/*compact_workspace=*/false, /*batch=*/2);
  check_converted_routes_agree_3<half3>(/*compact_workspace=*/true, /*batch=*/2);
}
