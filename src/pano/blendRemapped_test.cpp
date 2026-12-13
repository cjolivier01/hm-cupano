#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "cupano/pano/cudaPano.h"
#include "cupano/pano/cudaPano3.h"
#include "cupano/pano/cudaPanoN.h"

// A blend that is one pass over the canvas - alpha, or a Laplacian of one level - reads each
// camera through its remap maps and a lone-tap table. These tests take the table away from a
// second stitcher, which sends the same blend down the route every other blend takes: remap each
// camera into a buffer, then blend the buffers. The two must write the same bytes.
namespace {
using namespace hm;
using namespace hm::pano;

constexpr int kBatch = 2;

template <typename P, typename C>
struct Pano2 : cuda::CudaStitchPano<P, C> {
  using cuda::CudaStitchPano<P, C>::CudaStitchPano;
  bool has_lone_taps() const {
    return this->stitch_context_->cudaBlendLoneTaps != nullptr;
  }
  void drop_lone_taps() {
    this->stitch_context_->cudaBlendLoneTaps.reset();
  }
};
template <typename P, typename C>
struct Pano3 : cuda::CudaStitchPano3<P, C> {
  using cuda::CudaStitchPano3<P, C>::CudaStitchPano3;
  bool has_lone_taps() const {
    return this->stitch_context_->cudaBlendLoneTaps != nullptr;
  }
  void drop_lone_taps() {
    this->stitch_context_->cudaBlendLoneTaps.reset();
  }
};
template <typename P, typename C>
struct PanoN : cuda::CudaStitchPanoN<P, C> {
  using cuda::CudaStitchPanoN<P, C>::CudaStitchPanoN;
  bool has_lone_taps() const {
    return this->stitch_context_->cudaBlendLoneTaps != nullptr;
  }
  void drop_lone_taps() {
    this->stitch_context_->cudaBlendLoneTaps.reset();
  }
};

// Camera i of a rig. No two neighbours share a frame size, a grid size or a height on the canvas,
// so a blend that reads one camera with another's geometry reads the wrong pixel.
struct Camera {
  int frame_w, frame_h, grid_w, grid_h, x, y;
};
Camera camera(int i) {
  return {53 + 4 * (i % 4), 37 + 3 * (i % 3), 64 + 6 * (i % 2), 40 + 2 * (i % 3), 30 * i, 2 * (i % 3)};
}

// Maps that are nothing like the identity: neighbouring canvas pixels come from frame positions
// far apart, about one entry in thirty is unmapped, and as many again point a column or a row
// outside the frame. Each camera's label region lies inside its grid from side to side but runs
// the whole height of the canvas, past the top and bottom of the grid.
ControlMasksN masks_n(int n) {
  ControlMasksN m;
  int canvas_w = 0, canvas_h = 0;
  for (int i = 0; i < n; ++i) {
    const Camera c = camera(i);
    cv::Mat mx(c.grid_h, c.grid_w, CV_16U), my(c.grid_h, c.grid_w, CV_16U);
    for (int y = 0; y < c.grid_h; ++y)
      for (int x = 0; x < c.grid_w; ++x) {
        const int k = 7 * x + 13 * y + 5 * i;
        int sx = (5 * x + 3 * y + i) % c.frame_w, sy = (7 * y + 2 * x + i) % c.frame_h;
        if (k % 29 == 0) {
          sx = sy = 65535;
        } else if (k % 31 == 0) {
          sx = c.frame_w + k % 3;
        } else if (k % 37 == 0) {
          sy = c.frame_h + k % 2;
        }
        mx.at<uint16_t>(y, x) = static_cast<uint16_t>(sx);
        my.at<uint16_t>(y, x) = static_cast<uint16_t>(sy);
      }
    m.img_col.push_back(mx);
    m.img_row.push_back(my);
    m.positions.push_back(SpatialTiff{static_cast<float>(c.x), static_cast<float>(c.y)});
    canvas_w = std::max(canvas_w, c.x + c.grid_w);
    canvas_h = std::max(canvas_h, c.y + c.grid_h);
  }
  m.whole_seam_mask_indexed = cv::Mat(canvas_h, canvas_w, CV_8U);
  for (int x = 0; x < canvas_w; ++x)
    m.whole_seam_mask_indexed.col(x).setTo(std::min(n - 1, std::max(0, (x - 15) / 30)));
  return m;
}

// A frame pixel of each input type from a number: colours over the type's range, and where the
// type has an alpha, one pixel in eleven transparent.
void set_pixel(unsigned k, uchar4& p) {
  p.x = static_cast<unsigned char>(k * 7);
  p.y = static_cast<unsigned char>(k * 13 + 5);
  p.z = static_cast<unsigned char>(k * 29 + 11);
  p.w = k % 11 == 0 ? 0 : 255;
}
void set_pixel(unsigned k, float4& p) {
  p.x = static_cast<float>(k % 1021) * 0.25f;
  p.y = static_cast<float>((k * 3) % 1019) * 0.25f;
  p.z = static_cast<float>((k * 7) % 1013) * 0.25f;
  p.w = k % 11 == 0 ? 0.0f : 255.0f;
}
void set_pixel(unsigned k, half4& p) {
  float4 f;
  set_pixel(k, f);
  p = {__float2half(f.x), __float2half(f.y), __float2half(f.z), __float2half(f.w)};
}
void set_pixel(unsigned k, Rgb10A2& p) {
  p.value = k * 2654435761u;
}

// A rig's frames for one process() call: two images a camera, rows padded by a different amount
// for each camera.
template <typename T>
struct Frames {
  std::vector<std::unique_ptr<CudaMat<T>>> storage, views;
  std::vector<const CudaMat<T>*> ptrs;
  void fill(int n, int frame) {
    for (int i = 0; i < n; ++i) {
      const Camera c = camera(i);
      const int row = c.frame_w + 3 + i;
      std::vector<T> host(static_cast<size_t>(row) * c.frame_h * kBatch);
      for (int b = 0; b < kBatch; ++b)
        for (int y = 0; y < c.frame_h; ++y)
          for (int x = 0; x < c.frame_w; ++x)
            set_pixel(
                static_cast<unsigned>(((frame * 8 + i) * kBatch + b) * 4099 + y * 131 + x),
                host[(static_cast<size_t>(b) * c.frame_h + y) * row + x]);
      storage.push_back(std::make_unique<CudaMat<T>>(kBatch, row, c.frame_h));
      ASSERT_EQ(
          cudaSuccess,
          cudaMemcpy(storage.back()->data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
      views.push_back(
          std::make_unique<CudaMat<T>>(
              SurfaceInfo{c.frame_w, c.frame_h, static_cast<int>(row * sizeof(T)), storage.back()->data()}, kBatch));
      ptrs.push_back(views.back().get());
    }
  }
};

// Three frames through each stitcher, so the second and third start from whatever the first left
// in the scratch. `run` is (stitcher, inputs, stream) -> the stitcher's process().
template <typename T_input, class Pano, class Run>
void expect_the_remap_first_bytes(Pano& remapped, Pano& remap_first, int n, Run run) {
  ASSERT_TRUE(remapped.status().ok()) << remapped.status().message();
  ASSERT_TRUE(remap_first.status().ok()) << remap_first.status().message();
  // Without the table in the first there is nothing to compare, and with it in the second the
  // comparison is of a route with itself.
  ASSERT_TRUE(remapped.has_lone_taps());
  ASSERT_TRUE(remap_first.has_lone_taps());
  remap_first.drop_lone_taps();
  cudaStream_t stream;
  ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
  for (int frame = 0; frame < 3; ++frame) {
    Frames<T_input> inputs;
    inputs.fill(n, frame);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto new_result = run(remapped, inputs.ptrs, stream);
    auto old_result = run(remap_first, inputs.ptrs, stream);
    ASSERT_TRUE(new_result.ok()) << new_result.status().message();
    ASSERT_TRUE(old_result.ok()) << old_result.status().message();
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    auto a = new_result.ConsumeValueOrDie(), b = old_result.ConsumeValueOrDie();
    ASSERT_EQ(a->size(), b->size());
    std::vector<unsigned char> ah(a->size()), bh(b->size());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(ah.data(), a->data(), ah.size(), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(bh.data(), b->data(), bh.size(), cudaMemcpyDeviceToHost));
    EXPECT_EQ(ah, bh) << "frame=" << frame;
    // Two blank canvases would agree as well.
    EXPECT_GT(
        std::count_if(bh.begin(), bh.end(), [](unsigned char v) { return v != 0; }), static_cast<long>(bh.size() / 4));
  }
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

const std::vector<std::pair<const char*, BlendSettings>>& single_pass_blends() {
  static const std::vector<std::pair<const char*, BlendSettings>> blends = {
      {"alpha 0.2", BlendSettings::Alpha(0.2f)},
      {"alpha 1", BlendSettings::Alpha(1.0f)},
      {"one level", BlendSettings(1)}};
  return blends;
}

template <typename P, typename C, typename T_input>
void check_two_cameras() {
  const ControlMasksN mn = masks_n(2);
  ControlMasks m;
  m.img1_col = mn.img_col[0];
  m.img1_row = mn.img_row[0];
  m.img2_col = mn.img_col[1];
  m.img2_row = mn.img_row[1];
  m.positions = mn.positions;
  // Label 1 is image 1.
  m.whole_seam_mask_image = 1 - mn.whole_seam_mask_indexed;
  for (const auto& [name, blend] : single_pass_blends())
    for (bool compact : {false, true}) {
      SCOPED_TRACE(::testing::Message() << name << (compact ? ", compact" : ", standard"));
      Pano2<P, C> a(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact),
          b(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact);
      expect_the_remap_first_bytes<T_input>(a, b, 2, [](auto& pano, const auto& inputs, auto stream) {
        return pano.process(*inputs[0], *inputs[1], stream, nullptr);
      });
    }
}

// Both remap routes: the reference one gives a pixel that maps outside its frame an opaque
// alpha, the fused one leaves it transparent, and the blend has to follow whichever it replaces.
template <typename P, typename C, typename T_input>
void check_three_cameras() {
  const ControlMasksN mn = masks_n(3);
  ControlMasks3 m;
  m.img0_col = mn.img_col[0];
  m.img0_row = mn.img_row[0];
  m.img1_col = mn.img_col[1];
  m.img1_row = mn.img_row[1];
  m.img2_col = mn.img_col[2];
  m.img2_row = mn.img_row[2];
  m.positions = mn.positions;
  m.whole_seam_mask_image = mn.whole_seam_mask_indexed;
  for (const auto& [name, blend] : single_pass_blends())
    for (bool fused : {false, true})
      for (bool compact : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << name << (fused ? ", fused remap" : ", reference remap")
                                 << (compact ? ", compact" : ", standard"));
        Pano3<P, C> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
            b(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact);
        expect_the_remap_first_bytes<T_input>(a, b, 3, [fused](auto& pano, const auto& inputs, auto stream) {
          return pano.process(*inputs[0], *inputs[1], *inputs[2], stream, nullptr, fused);
        });
      }
}

template <typename P, typename C, typename T_input>
void check_n_cameras() {
  for (int n : {2, 3, 5, 8}) {
    const ControlMasksN m = masks_n(n);
    for (const auto& [name, blend] : single_pass_blends())
      for (bool compact : {false, true}) {
        SCOPED_TRACE(::testing::Message() << n << " cameras, " << name << (compact ? ", compact" : ", standard"));
        PanoN<P, C> a(kBatch, blend, m, /*minimize_blend=*/false, true, 0, compact),
            b(kBatch, blend, m, /*minimize_blend=*/false, true, 0, compact);
        expect_the_remap_first_bytes<T_input>(
            a, b, n, [](auto& pano, const auto& inputs, auto stream) { return pano.process(inputs, stream, nullptr); });
      }
  }
}

// The pixel types hstream builds, packed 10-bit input included, and the other pairs the blend
// reads through the maps; see kAlphaBlendRemaps.
TEST(BlendRemappedTest, TwoCamerasGetTheRemapFirstBytes) {
  check_two_cameras<uchar4, float4, uchar4>();
  check_two_cameras<uchar4, half3, uchar4>();
  check_two_cameras<uchar4, float3, uchar4>();
  check_two_cameras<half4, half4, half4>();
  check_two_cameras<half4, half4, Rgb10A2>();
  check_two_cameras<float4, float4, float4>();
}
// No <uchar4, float3>: the three-camera fused remap is not compiled for it.
TEST(BlendRemappedTest, ThreeCamerasGetTheRemapFirstBytes) {
  check_three_cameras<uchar4, float4, uchar4>();
  check_three_cameras<uchar4, half3, uchar4>();
  check_three_cameras<half4, half4, half4>();
  check_three_cameras<half4, half4, Rgb10A2>();
  check_three_cameras<float4, float4, float4>();
}
TEST(BlendRemappedTest, NCamerasGetTheRemapFirstBytes) {
  check_n_cameras<uchar4, float4, uchar4>();
  check_n_cameras<uchar4, half3, uchar4>();
  check_n_cameras<uchar4, float3, uchar4>();
  check_n_cameras<half4, half4, half4>();
  check_n_cameras<half4, half4, Rgb10A2>();
  check_n_cameras<float4, float4, float4>();
}
} // namespace
