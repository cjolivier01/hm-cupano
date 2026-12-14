/* clang-format off */
// cudaBlend3_test.cpp
//
// Google Test suite for cudaBlend3.h / cudaBlend3.cu
// Verifies the correctness of the three-image Laplacian blending for simple scenarios.
//
// To compile (assuming CUDA, GTest, and your project are set up):
// nvcc -std=c++14 -I<path-to-gtest>/include -L<path-to-gtest>/lib64 cudaBlend3.cu cudaBlend3_test.cpp -lgtest -lgtest_main -lcudart -o cudaBlend3_test
//
// Then run:
// ./cudaBlend3_test
/* clang-format on */

#include <cupano/gpu/gpu_runtime.h>
#include <gtest/gtest.h>
#include "cudaBlend3.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// Helper macro to check CUDA calls
#define CUDA_CHECK(call)                                                                                      \
  do {                                                                                                        \
    cudaError_t err = (call);                                                                                 \
    if (err != cudaSuccess) {                                                                                 \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));              \
      FAIL() << "CUDA error at " << __FILE__ << ":" << __LINE__ << " code=" << static_cast<int>(err) << " \"" \
             << cudaGetErrorString(err) << "\"";                                                              \
    }                                                                                                         \
  } while (0)

// Numeric tolerance for floating-point comparisons
constexpr float kEpsilon = 1e-5f;

std::vector<__half> to_half(const std::vector<float>& values) {
  std::vector<__half> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = __float2half(values[i]);
  }
  return out;
}

struct CudaVector {
  using Type = float;
  CudaVector(std::vector<Type>& vec) : vec_(vec) {
    cudaError_t cuerr = hm::gpu::allocate_device_ready(&d_ptr, vec_.size() * sizeof(Type));
    (void)cuerr;
    assert(cuerr == cudaSuccess);
    cuerr = cudaMemcpy(d_ptr, vec_.data(), vec_.size() * sizeof(Type), cudaMemcpyKind::cudaMemcpyHostToDevice);
    (void)cuerr;
    assert(cuerr == cudaSuccess);
  }
  ~CudaVector() {
    if (d_ptr) {
      cudaError_t cuerr =
          cudaMemcpy(vec_.data(), d_ptr, vec_.size() * sizeof(Type), cudaMemcpyKind::cudaMemcpyDeviceToHost);
      (void)cuerr;
      assert(cuerr == cudaSuccess);
      hm::gpu::free_device_ready(d_ptr);
    }
  }
  float* data() {
    return d_ptr;
  }
  float* d_ptr{nullptr};
  std::vector<float>& vec_;
};

// Test 1: Single-Pixel (1×1) RGB images, identity masks
// Ensure that when mask = (1,0,0), output = image1;
// when mask = (0,1,0), output = image2;
// when mask = (0,0,1), output = image3.
TEST(CudaBlend3SmallTest, SinglePixelIdentityMasks) {
  const int width = 1;
  const int height = 1;
  const int channels = 3; // RGB
  const int batchSize = 1;
  const int numLevels = 1; // No pyramid levels beyond the base
  const int pixelCount = width * height * channels * batchSize;
  const int maskCount = width * height * 3; // 3-channel mask per pixel

  // Allocate host arrays
  std::vector<float> h_image1(pixelCount);
  std::vector<float> h_image2(pixelCount);
  std::vector<float> h_image3(pixelCount);
  std::vector<float> h_mask(maskCount);
  std::vector<float> h_output(pixelCount);

  // Initialize images with distinct values
  // image1 = {10, 20, 30}, image2 = {40, 50, 60}, image3 = {70, 80, 90}
  h_image1 = {10.0f, 20.0f, 30.0f};
  h_image2 = {40.0f, 50.0f, 60.0f};
  h_image3 = {70.0f, 80.0f, 90.0f};

  CudaVector img1(h_image1), img2(h_image2), img3(h_image3);
  {
    // Case A: Mask = (1, 0, 0)
    h_mask = {1.0f, 0.0f, 0.0f};
    CudaVector mask(h_mask);
    CudaVector output(h_output);
    CUDA_CHECK(cudaMemset(output.data(), 0, pixelCount * sizeof(float)));
    CudaBatchLaplacianBlendContext3<float> ctx(width, height, numLevels, batchSize);
    ASSERT_EQ(
        cudaBatchedLaplacianBlendWithContext3<float>(
            img1.data(), img2.data(), img3.data(), mask.data(), output.data(), ctx, channels, 0),
        cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  // Output should match image1 exactly
  for (int c = 0; c < channels; c++) {
    EXPECT_NEAR(h_output[c], h_image1[c], kEpsilon) << "Channel " << c << " mismatch for mask=(1,0,0)";
  }

  // Case B: Mask = (0, 1, 0)
  {
    h_mask = {0.0f, 1.0f, 0.0f};
    CudaVector mask(h_mask);
    CudaVector output(h_output);
    CUDA_CHECK(cudaMemset(output.data(), 0, pixelCount * sizeof(float)));
    CudaBatchLaplacianBlendContext3<float> ctx(width, height, numLevels, batchSize);
    ASSERT_EQ(
        cudaBatchedLaplacianBlendWithContext3<float>(
            img1.data(), img2.data(), img3.data(), mask.data(), output.data(), ctx, channels, 0),
        cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  // Output should match image2
  for (int c = 0; c < channels; c++) {
    EXPECT_NEAR(h_output[c], h_image2[c], kEpsilon) << "Channel " << c << " mismatch for mask=(0,1,0)";
  }
  {
    // Case C: Mask = (0, 0, 1)
    h_mask = {0.0f, 0.0f, 1.0f};
    CudaVector mask(h_mask);
    CudaVector output(h_output);
    CUDA_CHECK(cudaMemset(output.data(), 0, pixelCount * sizeof(float)));
    ASSERT_EQ(
        cudaBatchedLaplacianBlend3<float>(
            img1.data(),
            img2.data(),
            img3.data(),
            mask.data(),
            output.data(),
            width,
            height,
            channels,
            numLevels,
            batchSize,
            0),
        cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  // Output should match image3
  for (int c = 0; c < channels; c++) {
    EXPECT_NEAR(h_output[c], h_image3[c], kEpsilon) << "Channel " << c << " mismatch for mask=(0,0,1)";
  }
}

// Test 2: 2×2 RGB images, uniform equal-weight mask
// image1 all ones, image2 all twos, image3 all threes, mask = (1/3, 1/3, 1/3)
// Then output pixel = (1 + 2 + 3) / 3 = 2 for each channel.
TEST(CudaBlend3SmallTest, TwoByTwoUniformMask) {
  const int width = 2;
  const int height = 2;
  const int channels = 3; // RGB
  const int batchSize = 1;
  const int numLevels = 1; // Single level (no downsampling)
  const int pixelCount = width * height * channels * batchSize;
  const int maskCount = width * height * 3; // 3-channel mask per pixel

  // Allocate host arrays
  std::vector<float> h_image1(pixelCount, 1.0f); // all ones
  std::vector<float> h_image2(pixelCount, 2.0f); // all twos
  std::vector<float> h_image3(pixelCount, 3.0f); // all threes
  std::vector<float> h_mask(maskCount);
  std::vector<float> h_output(pixelCount);

  CudaVector img1(h_image1), img2(h_image2), img3(h_image3);

  // Uniform mask = (1/3, 1/3, 1/3) at each pixel
  for (int i = 0; i < width * height; i++) {
    h_mask[3 * i + 0] = 1.0f / 3.0f;
    h_mask[3 * i + 1] = 1.0f / 3.0f;
    h_mask[3 * i + 2] = 1.0f / 3.0f;
  }
  CudaVector mask(h_mask);
  {
    CudaVector output(h_output);
    CUDA_CHECK(cudaMemset(output.data(), 0, pixelCount * sizeof(float)));
    CudaBatchLaplacianBlendContext3<float> ctx(width, height, numLevels, batchSize);
    ASSERT_EQ(
        cudaBatchedLaplacianBlendWithContext3<float>(
            img1.data(), img2.data(), img3.data(), mask.data(), output.data(), ctx, channels, 0),
        cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  // Expect each blended pixel channel to be exactly 2.0
  for (int idx = 0; idx < pixelCount; idx++) {
    EXPECT_NEAR(h_output[idx], 2.0f, kEpsilon) << "Output mismatch at index " << idx;
  }
}

// Test 3: Single-Pixel RGBA images (channels=4), varying alpha blending
// Verify that RGB gets blended by (m₁,m₂,m₃) but alpha is treated as validity (max pooled), not weighted.
TEST(CudaBlend3SmallTest, SinglePixelRGBAAlphaBlending) {
  const int width = 1;
  const int height = 1;
  const int channels = 4; // RGBA
  const int batchSize = 1;
  const int numLevels = 1;
  const int pixelCount = width * height * channels * batchSize;
  const int maskCount = width * height * 3; // mask has 3 weights

  std::vector<float> h_image1(pixelCount);
  std::vector<float> h_image2(pixelCount);
  std::vector<float> h_image3(pixelCount);
  std::vector<float> h_mask(maskCount);
  std::vector<float> h_output(pixelCount);

  // image1 = [R=10, G=20, B=30, A=40]
  // image2 = [R=50, G=60, B=70, A=80]
  // image3 = [R=90, G=100, B=110, A=120]
  h_image1 = {10.0f, 20.0f, 30.0f, 40.0f};
  h_image2 = {50.0f, 60.0f, 70.0f, 80.0f};
  h_image3 = {90.0f, 100.0f, 110.0f, 120.0f};

  CudaVector img1(h_image1), img2(h_image2), img3(h_image3);

  // Mask = (0.2, 0.3, 0.5)
  h_mask = {0.2f, 0.3f, 0.5f};

  CudaVector mask(h_mask);
  {
    CudaVector output(h_output);
    CUDA_CHECK(cudaMemset(output.data(), 0, pixelCount * sizeof(float)));
    CudaBatchLaplacianBlendContext3<float> ctx(width, height, numLevels, batchSize);
    ASSERT_EQ(
        cudaBatchedLaplacianBlendWithContext3<float>(
            img1.data(), img2.data(), img3.data(), mask.data(), output.data(), ctx, channels, 0),
        cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  // Expected blending:
  // R = 0.2*10 + 0.3*50 + 0.5*90 = 62
  // G = 0.2*20 + 0.3*60 + 0.5*100 = 72
  // B = 0.2*30 + 0.3*70 + 0.5*110 = 82
  // A = max(alpha1, alpha2, alpha3) = 120 (alpha is not weight-blended).
  std::vector<float> expected = {62.0f, 72.0f, 82.0f, 120.0f};

  for (int c = 0; c < channels; c++) {
    EXPECT_NEAR(h_output[c], expected[c], kEpsilon) << "Channel " << c << " mismatch for RGBA blending.";
  }
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

// Test 4: RGBA, alpha==0 in one image should skip that image (weights renormalized)
TEST(CudaBlend3SmallTest, AlphaZeroSkipsContribution) {
  const int width = 1;
  const int height = 1;
  const int channels = 4; // RGBA
  const int batchSize = 1;
  const int numLevels = 1;
  const int pixelCount = width * height * channels * batchSize;

  // Three RGBA pixels with distinct colors; image2 alpha=0 (fully transparent)
  std::vector<float> h_image1{10.0f, 20.0f, 30.0f, 255.0f};
  std::vector<float> h_image2{100.0f, 110.0f, 120.0f, 0.0f};
  std::vector<float> h_image3{90.0f, 100.0f, 110.0f, 255.0f};
  std::vector<float> h_mask{0.1f, 0.8f, 0.1f}; // mostly chooses image2, but it's alpha==0
  std::vector<float> h_output(pixelCount, 0.0f);

  CudaVector img1(h_image1), img2(h_image2), img3(h_image3);
  CudaVector mask(h_mask);
  CudaVector output(h_output);
  CUDA_CHECK(cudaMemset(output.data(), 0, pixelCount * sizeof(float)));
  CudaBatchLaplacianBlendContext3<float> ctx(width, height, numLevels, batchSize);
  ASSERT_EQ(
      cudaBatchedLaplacianBlendWithContext3<float>(
          img1.data(), img2.data(), img3.data(), mask.data(), output.data(), ctx, channels, 0),
      cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  // Pull result back to host for verification
  CUDA_CHECK(cudaMemcpy(h_output.data(), output.data(), pixelCount * sizeof(float), cudaMemcpyDeviceToHost));

  // Because image2 has alpha==0, remaining weights renormalize across non-transparent inputs.
  // m1' = 0.1/(0.1+0.1) = 0.5, m3' = 0.5. So RGB = (img1+img3)/2, A preserved (255).
  std::vector<float> expected{(10.0f + 90.0f) * 0.5f, (20.0f + 100.0f) * 0.5f, (30.0f + 110.0f) * 0.5f, 255.0f};
  for (int c = 0; c < channels; ++c) {
    EXPECT_NEAR(h_output[c], expected[c], kEpsilon) << "Channel " << c << " mismatch with alpha gating.";
  }
}

TEST(CudaBlend3SmallTest, HalfRgbaAlphaZeroSkipsContribution) {
  const int width = 1;
  const int height = 1;
  const int channels = 4;
  const int batchSize = 1;
  const int numLevels = 1;
  const int pixelCount = width * height * channels * batchSize;

  std::vector<__half> h_image1 = to_half({10.0f, 20.0f, 30.0f, 255.0f});
  std::vector<__half> h_image2 = to_half({100.0f, 110.0f, 120.0f, 0.0f});
  std::vector<__half> h_image3 = to_half({90.0f, 100.0f, 110.0f, 255.0f});
  std::vector<__half> h_mask = to_half({0.1f, 0.8f, 0.1f});
  std::vector<__half> h_output(pixelCount, __float2half(0.0f));

  __half* d_image1 = nullptr;
  __half* d_image2 = nullptr;
  __half* d_image3 = nullptr;
  __half* d_mask = nullptr;
  __half* d_output = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image1, h_image1.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image2, h_image2.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image3, h_image3.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, h_output.size() * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(d_image1, h_image1.data(), h_image1.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_image2, h_image2.data(), h_image2.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_image3, h_image3.data(), h_image3.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_output, 0, h_output.size() * sizeof(__half)));

  CudaBatchLaplacianBlendContext3<__half> ctx(width, height, numLevels, batchSize);
  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContext3<__half, float>(
          d_image1, d_image2, d_image3, d_mask, d_output, ctx, channels, cudaStream_t{})),
      cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(__half), cudaMemcpyDeviceToHost));

  const std::vector<float> expected{50.0f, 60.0f, 70.0f, 255.0f};
  for (int c = 0; c < channels; ++c) {
    EXPECT_NEAR(__half2float(h_output[c]), expected[c], 0.01f) << "Channel " << c << " mismatch.";
  }

  hm::gpu::free_device_ready(d_image1);
  hm::gpu::free_device_ready(d_image2);
  hm::gpu::free_device_ready(d_image3);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_output);
}

// Test 5: If mask selects a transparent source (weight=1 on alpha==0),
// kernel should fallback to a non-transparent contributor (highest alpha)
TEST(CudaBlend3SmallTest, MaskSelectsTransparentThenFallback) {
  const int width = 1;
  const int height = 1;
  const int channels = 4; // RGBA
  const int batchSize = 1;
  const int numLevels = 1;
  const int pixelCount = width * height * channels * batchSize;

  // image1: solid red, alpha 255
  std::vector<float> h_image1{255.0f, 0.0f, 0.0f, 255.0f};
  // image2: green, but fully transparent
  std::vector<float> h_image2{0.0f, 255.0f, 0.0f, 0.0f};
  // image3: blue, lower alpha
  std::vector<float> h_image3{0.0f, 0.0f, 255.0f, 128.0f};
  // Mask selects only image2
  std::vector<float> h_mask{0.0f, 1.0f, 0.0f};
  std::vector<float> h_output(pixelCount, 0.0f);

  CudaVector img1(h_image1), img2(h_image2), img3(h_image3);
  CudaVector mask(h_mask);
  CudaVector output(h_output);
  CUDA_CHECK(cudaMemset(output.data(), 0, pixelCount * sizeof(float)));
  CudaBatchLaplacianBlendContext3<float> ctx(width, height, numLevels, batchSize);
  ASSERT_EQ(
      cudaBatchedLaplacianBlendWithContext3<float>(
          img1.data(), img2.data(), img3.data(), mask.data(), output.data(), ctx, channels, 0),
      cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_output.data(), output.data(), pixelCount * sizeof(float), cudaMemcpyDeviceToHost));

  // Expect fallback picked image1 (highest alpha 255).
  std::vector<float> expected{255.0f, 0.0f, 0.0f, 255.0f};
  for (int c = 0; c < channels; ++c) {
    EXPECT_NEAR(h_output[c], expected[c], kEpsilon) << "Channel " << c << " mismatch in fallback.";
  }
}

// Test 6: Multi-level overlap seam (no alpha holes)
// Construct a 4x4 RGBA with full alpha; mask has top-half channel0, bottom-half channel1.
// With 2+ levels, blended alpha should remain 255 across seam and RGB should be non-zero.
TEST(CudaBlend3SmallTest, MultiLevelOverlapHasNoAlphaHoles) {
  const int W = 4, H = 4, C = 4, B = 1, L = 2; // two levels
  const int N = W * H * C;

  // image1 = red(100), image2 = green(150), image3 = blue(200); all alpha=255
  std::vector<float> i1(N, 0.0f), i2(N, 0.0f), i3(N, 0.0f);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      int idx = (y * W + x) * C;
      i1[idx + 0] = 100.0f;
      i1[idx + 3] = 255.0f; // R, A
      i2[idx + 1] = 150.0f;
      i2[idx + 3] = 255.0f; // G, A
      i3[idx + 2] = 200.0f;
      i3[idx + 3] = 255.0f; // B, A
    }
  }
  // Mask: channel0=1 for top half (y<2), channel1=1 for bottom (y>=2), channel2=0
  std::vector<float> m(W * H * 3, 0.0f);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      int mi = (y * W + x) * 3;
      if (y < H / 2)
        m[mi + 0] = 1.0f;
      else
        m[mi + 1] = 1.0f;
    }
  }
  std::vector<float> out(N, 0.0f);

  CudaVector d_i1(i1), d_i2(i2), d_i3(i3);
  CudaVector d_m(m);
  CudaVector d_out(out);
  CUDA_CHECK(cudaMemset(d_out.data(), 0, N * sizeof(float)));

  CudaBatchLaplacianBlendContext3<float> ctx(W, H, L, B);
  ASSERT_EQ(
      cudaBatchedLaplacianBlendWithContext3<float>(
          d_i1.data(), d_i2.data(), d_i3.data(), d_m.data(), d_out.data(), ctx, C, 0),
      cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out.data(), d_out.data(), N * sizeof(float), cudaMemcpyDeviceToHost));

  // Check seam row (y==1 and y==2) — alpha must be 255; RGB should be from red/green mix, not zeros
  auto check_pixel = [&](int y, int x) {
    int idx = (y * W + x) * C;
    EXPECT_GE(out[idx + 3], 250.0f) << "Alpha hole at (" << x << "," << y << ")";
    float rgb_sum = out[idx + 0] + out[idx + 1] + out[idx + 2];
    EXPECT_GT(rgb_sum, 50.0f) << "RGB vanished at (" << x << "," << y << ")";
  };
  for (int x = 0; x < W; ++x) {
    check_pixel(1, x);
    check_pixel(2, x);
  }
}

TEST(CudaBlend3SmallTest, DisabledMaskPyramidCacheTracksInPlaceUpdates) {
  constexpr int W = 4;
  constexpr int H = 4;
  constexpr int C = 3;
  constexpr int B = 1;
  constexpr int L = 2;
  constexpr int N = W * H * C * B;

  std::vector<float> image1(N, 10.0f);
  std::vector<float> image2(N, 50.0f);
  std::vector<float> image3(N, 100.0f);
  std::vector<float> mask(W * H * 3, 0.0f);
  std::vector<float> output(N, 0.0f);
  for (int pixel = 0; pixel < W * H; ++pixel) {
    mask[pixel * 3] = 1.0f;
  }

  CudaVector d_image1(image1);
  CudaVector d_image2(image2);
  CudaVector d_image3(image3);
  CudaVector d_mask(mask);
  CudaVector d_output(output);
  CudaBatchLaplacianBlendContext3<float> context(W, H, L, B);

  ASSERT_EQ(
      cudaBatchedLaplacianBlendWithContext3<float>(
          d_image1.data(), d_image2.data(), d_image3.data(), d_mask.data(), d_output.data(), context, C, 0),
      cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(output.data(), d_output.data(), N * sizeof(float), cudaMemcpyDeviceToHost));
  for (float value : output) {
    EXPECT_NEAR(value, 10.0f, kEpsilon);
  }

  for (int pixel = 0; pixel < W * H; ++pixel) {
    mask[pixel * 3] = 0.0f;
    mask[pixel * 3 + 2] = 1.0f;
  }
  CUDA_CHECK(cudaMemcpy(d_mask.data(), mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice));
  ASSERT_EQ(
      cudaBatchedLaplacianBlendWithContext3<float>(
          d_image1.data(),
          d_image2.data(),
          d_image3.data(),
          d_mask.data(),
          d_output.data(),
          context,
          C,
          0,
          /*cacheMaskPyramid=*/false),
      cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(output.data(), d_output.data(), N * sizeof(float), cudaMemcpyDeviceToHost));
  for (float value : output) {
    EXPECT_NEAR(value, 100.0f, kEpsilon);
  }
}

namespace {

// Deterministic, per-slice-distinct test content. The slice index has to change the pixels or a
// kernel that ignored it would still produce the right answer.
std::vector<float> make_batch_slice(int w, int h, int channels, int seed) {
  std::vector<float> v(static_cast<size_t>(w) * h * channels);
  for (size_t i = 0; i < v.size(); ++i) {
    const int c = static_cast<int>(i % channels);
    v[i] = (channels == 4 && c == 3) ? 255.0f : static_cast<float>((i * 37 + seed * 101) % 251);
  }
  return v;
}

float widen(float v) {
  return v;
}
float widen(__half v) {
  return __half2float(v);
}
float widen(unsigned char v) {
  return v;
}

template <typename T>
std::vector<T> narrow(const std::vector<float>& values) {
  std::vector<T> out(values.size());
  for (size_t i = 0; i < values.size(); ++i)
    out[i] = static_cast<T>(values[i]);
  return out;
}

// Returns the blend widened back to float. The conversion is exact in that direction, so the
// comparison stays bit for bit whatever T is.
template <typename T>
std::vector<float> run_blend_3(
    const std::vector<float>& img1,
    const std::vector<float>& img2,
    const std::vector<float>& img3,
    const std::vector<float>& mask,
    int w,
    int h,
    int channels,
    int levels,
    int batch,
    bool reuse_inputs) {
  const std::vector<T> h1 = narrow<T>(img1), h2 = narrow<T>(img2), h3 = narrow<T>(img3), hm = narrow<T>(mask);
  const size_t pixels = static_cast<size_t>(w) * h * channels * batch;
  T *d1 = nullptr, *d2 = nullptr, *d3 = nullptr, *dm = nullptr, *dout = nullptr;
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d1, h1.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d2, h2.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d3, h3.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dm, hm.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dout, pixels * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d1, h1.data(), h1.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d2, h2.data(), h2.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d3, h3.data(), h3.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dm, hm.data(), hm.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemset(dout, 0, pixels * sizeof(T)), cudaSuccess);

  {
    CudaBatchLaplacianBlendContext3<T> ctx(w, h, levels, batch, reuse_inputs);
    EXPECT_EQ((cudaBatchedLaplacianBlendWithContext3<T, float>(d1, d2, d3, dm, dout, ctx, channels, 0)), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  std::vector<T> raw(pixels);
  EXPECT_EQ(cudaMemcpy(raw.data(), dout, pixels * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
  hm::gpu::free_device_ready(d1);
  hm::gpu::free_device_ready(d2);
  hm::gpu::free_device_ready(d3);
  hm::gpu::free_device_ready(dm);
  hm::gpu::free_device_ready(dout);
  std::vector<float> out(pixels);
  for (size_t i = 0; i < pixels; ++i)
    out[i] = widen(raw[i]);
  return out;
}

template <typename T>
void check_slices_are_independent() {
  constexpr int w = 20;
  constexpr int h = 14;

  // The three weights differ from each other and from their neighbours in both axes, so swapping
  // two images, or reading a pixel from the wrong row, changes the answer. Periods 7 and 11 are
  // coprime with w = 20 and with each other, so no two rows and no two columns repeat.
  std::vector<float> mask(static_cast<size_t>(w) * h * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = (static_cast<size_t>(y) * w + x) * 3;
      const float m1 = static_cast<float>((x * 3 + y) % 7) / 6.0f;
      const float m2 = (1.0f - m1) * (static_cast<float>((x + y * 5) % 11) / 10.0f);
      mask[i] = m1;
      mask[i + 1] = m2;
      mask[i + 2] = 1.0f - m1 - m2;
    }
  }

  for (int channels : {3, 4}) {
    std::vector<std::vector<float>> a, b, batched;
    for (int i = 0; i < 3; ++i) {
      a.push_back(make_batch_slice(w, h, channels, i + 1));
      b.push_back(make_batch_slice(w, h, channels, i + 11));
      std::vector<float> both = a.back();
      both.insert(both.end(), b.back().begin(), b.back().end());
      batched.push_back(std::move(both));
    }

    // A single-level pyramid skips the Gaussian, Laplacian and reconstruction launches entirely
    // and runs only the blend, so it indexes slices through a different set of kernels.
    for (int levels : {1, 3}) {
      for (bool reuse_inputs : {false, true}) {
        const std::vector<float> ref_a =
            run_blend_3<T>(a[0], a[1], a[2], mask, w, h, channels, levels, 1, reuse_inputs);
        const std::vector<float> ref_b =
            run_blend_3<T>(b[0], b[1], b[2], mask, w, h, channels, levels, 1, reuse_inputs);
        const std::vector<float> out =
            run_blend_3<T>(batched[0], batched[1], batched[2], mask, w, h, channels, levels, 2, reuse_inputs);

        SCOPED_TRACE(
            "channels=" + std::to_string(channels) + " levels=" + std::to_string(levels) +
            " reuse_inputs=" + std::to_string(reuse_inputs));
        ASSERT_EQ(out.size(), ref_a.size() + ref_b.size());
        for (size_t i = 0; i < ref_a.size(); ++i) {
          ASSERT_EQ(out[i], ref_a[i]) << "slice 0 element " << i;
          ASSERT_EQ(out[ref_a.size() + i], ref_b[i]) << "slice 1 element " << i;
        }
      }
    }
  }
}

} // namespace

// Every pyramid kernel indexes its buffers by blockIdx.z, and nothing else in this suite runs with
// more than one slice. Blending two distinct slices together must give each slice exactly what it
// would have got on its own - bit for bit, since the arithmetic is identical either way.
TEST(CudaBlend3BatchTest, SlicesAreIndependent) {
  check_slices_are_independent<float>();
}
TEST(CudaBlend3BatchTest, SlicesAreIndependentHalf) {
  check_slices_are_independent<__half>();
}

namespace {

template <typename T>
bool same_bits(const T& a, const T& b) {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// One row of pixels through cudaBatchedAlphaBlend3, as the bits it stored. `in_place` blends over
// image 1, which is how the three-camera stitcher calls it.
template <typename T>
std::vector<T> alpha_blend_row_3(
    const std::array<std::vector<float>, 3>& images,
    const std::vector<float>& mask,
    int channels,
    bool in_place) {
  const int width = static_cast<int>(mask.size() / 3);
  const std::vector<T> host_mask = narrow<T>(mask);
  const size_t bytes = images[0].size() * sizeof(T);
  // An output that was never stored must not pass for an answer.
  const std::vector<T> stale(images[0].size(), static_cast<T>(std::is_same<T, unsigned char>::value ? 77.0f : -77.0f));
  std::array<T*, 3> d = {nullptr, nullptr, nullptr};
  T *dm = nullptr, *dout = nullptr;
  for (int i = 0; i < 3; ++i) {
    const std::vector<T> host = narrow<T>(images[i]);
    EXPECT_EQ(hm::gpu::allocate_device_ready(&d[i], bytes), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d[i], host.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
  }
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dm, host_mask.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dout, bytes), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dm, host_mask.data(), host_mask.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dout, stale.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

  T* destination = in_place ? d[0] : dout;
  EXPECT_EQ(
      (cudaBatchedAlphaBlend3<T, float>(d[0], d[1], d[2], dm, destination, width, /*height=*/1, channels, 1, 0)),
      cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<T> out(images[0].size());
  EXPECT_EQ(cudaMemcpy(out.data(), destination, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
  for (T* pointer : d)
    hm::gpu::free_device_ready(pointer);
  hm::gpu::free_device_ready(dm);
  hm::gpu::free_device_ready(dout);
  return out;
}

// Where the mask gives one image everything, the result is that image's term of the weighted sum
// and nothing else: `1 * value + 0.0`. That is the value itself, except that -0.0 comes out +0.0,
// and it carries that image's alpha. The other two are not consulted, so nothing they hold - a
// negative, whose `0 * value` used to be -0.0, or a NaN - can show in it. BatchedBlendKernelN
// gives the same answer.
//
// A byte has no sign to lose and no NaN to pick up. With T = unsigned char the pixels hold plain
// 8-bit values, and what this adds is that the byte instantiation of the shortcut runs at all:
// no other test blends bytes through this kernel.
template <typename T>
void check_sole_weighted_image_is_its_own_sum_3() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const bool bytes = std::is_same<T, unsigned char>::value;
  const std::vector<float> weighted_values =
      bytes ? std::vector<float>{0.0f, 7.0f, 200.0f, 255.0f} : std::vector<float>{-0.0f, 0.0f, 7.5f, -2.0f};
  const std::vector<float> other_values =
      bytes ? std::vector<float>{5.0f, 0.0f, 255.0f} : std::vector<float>{5.0f, -5.0f, -0.0f, nan};
  constexpr float kWeightedAlpha = 128.0f;
  constexpr float kOtherAlpha = 255.0f;
  for (int channels : {3, 4}) {
    for (bool in_place : {false, true}) {
      std::array<std::vector<float>, 3> images;
      std::vector<float> mask, expected;
      for (int owner = 0; owner < 3; ++owner) {
        for (float weighted : weighted_values) {
          for (float other : other_values) {
            for (int image = 0; image < 3; ++image) {
              for (int c = 0; c < channels; ++c) {
                const bool alpha = channels == 4 && c == 3;
                if (image == owner) {
                  images[image].push_back(alpha ? kWeightedAlpha : weighted);
                } else {
                  images[image].push_back(alpha ? kOtherAlpha : other);
                }
              }
              mask.push_back(image == owner ? 1.0f : 0.0f);
            }
            for (int c = 0; c < channels; ++c) {
              const bool alpha = channels == 4 && c == 3;
              expected.push_back(alpha ? kWeightedAlpha : weighted + 0.0f);
            }
          }
        }
      }
      const std::vector<T> out = alpha_blend_row_3<T>(images, mask, channels, in_place);
      const std::vector<T> want = narrow<T>(expected);
      ASSERT_EQ(out.size(), want.size());
      for (size_t i = 0; i < out.size(); ++i) {
        EXPECT_TRUE(same_bits(out[i], want[i]))
            << "channels=" << channels << " in_place=" << in_place << " pixel " << i / channels << " channel "
            << i % channels << ": got " << widen(out[i]) << ", want " << widen(want[i]);
      }
    }
  }
}

// The same holds with the weight split between two images: the third is not read, so a pixel that
// sums to zero no longer takes its sign from it.
template <typename T>
void check_unweighted_image_cannot_sign_a_zero_3() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr int channels = 3;
  for (int unweighted = 0; unweighted < 3; ++unweighted) {
    std::vector<T> first;
    for (float other : {-5.0f, 5.0f, -0.0f, nan}) {
      std::array<std::vector<float>, 3> images;
      std::vector<float> mask;
      for (int image = 0; image < 3; ++image) {
        images[image].assign(channels, image == unweighted ? other : -0.0f);
        mask.push_back(image == unweighted ? 0.0f : 0.5f);
      }
      const std::vector<T> out = alpha_blend_row_3<T>(images, mask, channels, /*in_place=*/false);
      if (first.empty())
        first = out;
      ASSERT_EQ(out.size(), first.size());
      for (size_t i = 0; i < out.size(); ++i) {
        EXPECT_EQ(widen(out[i]), 0.0f) << "unweighted=" << unweighted << " other=" << other << " channel " << i;
        EXPECT_TRUE(same_bits(out[i], first[i])) << "unweighted=" << unweighted << " other=" << other << " channel "
                                                 << i << ": the image with no weight changed the result";
      }
    }
  }
}

// The shortcut is for an image that can supply the pixel. One that is transparent there loses its
// weight, and with nothing else weighted the pixel goes to the most opaque image there is.
template <typename T>
void check_transparent_weighted_image_hands_over_3() {
  constexpr int channels = 4;
  for (bool in_place : {false, true}) {
    for (int owner = 0; owner < 3; ++owner) {
      std::array<std::vector<float>, 3> images;
      std::vector<float> mask;
      const int heir = (owner + 1) % 3, bystander = (owner + 2) % 3;
      images[owner] = {9.0f, 8.0f, 7.0f, 0.0f};
      images[heir] = {-4.0f, -0.0f, 6.0f, 255.0f};
      images[bystander] = {1.0f, 2.0f, 3.0f, 128.0f};
      for (int image = 0; image < 3; ++image)
        mask.push_back(image == owner ? 1.0f : 0.0f);
      const std::vector<T> out = alpha_blend_row_3<T>(images, mask, channels, in_place);
      const std::vector<T> want = narrow<T>(images[heir]);
      ASSERT_EQ(out.size(), want.size());
      for (size_t i = 0; i < out.size(); ++i) {
        EXPECT_TRUE(same_bits(out[i], want[i])) << "in_place=" << in_place << " owner=" << owner << " channel " << i
                                                << ": got " << widen(out[i]) << ", want " << widen(want[i]);
      }
    }
  }
}

// An image has no say where the mask gives it no weight at any pyramid level: filling it with NaN
// there must leave every output bit where it was. That is what lets the kernels skip reading it,
// and a NaN is the value that shows if one of them multiplies it by zero instead. Image 3 is
// poisoned right through the seam between images 1 and 2, where the weight is split.
template <typename T>
void check_unweighted_image_has_no_say_3() {
  constexpr int w = 160, h = 24;
  constexpr std::array<int, 2> seams = {53, 107};
  // No pyramid here reads an image further than this from where it last has weight: the coarsest
  // of four levels has 8-pixel cells and the upsample reaches one cell further.
  constexpr int margin = 32;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const auto unweighted = [&](int image, int x) {
    const int begin = image == 0 ? 0 : seams[image - 1];
    const int end = image == 2 ? w : seams[image];
    return x < begin - margin || x >= end + margin;
  };

  for (int channels : {3, 4}) {
    std::array<std::vector<float>, 3> clean, poisoned;
    for (int image = 0; image < 3; ++image) {
      clean[image] = make_batch_slice(w, h, channels, 3 + 5 * image);
      poisoned[image] = clean[image];
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          if (!unweighted(image, x))
            continue;
          for (int c = 0; c < 3; ++c)
            poisoned[image][(static_cast<size_t>(y) * w + x) * channels + c] = nan;
        }
      }
    }
    // The feathered ramps are 16 pixels wide, which keeps them inside the margin.
    std::vector<float> hard(static_cast<size_t>(w) * h * 3), feathered(hard.size());
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const size_t i = (static_cast<size_t>(y) * w + x) * 3;
        const int owner = x < seams[0] ? 0 : (x < seams[1] ? 1 : 2);
        for (int image = 0; image < 3; ++image)
          hard[i + image] = image == owner ? 1.0f : 0.0f;
        feathered[i] = std::clamp((seams[0] + 8 - x) / 16.0f, 0.0f, 1.0f);
        feathered[i + 2] = std::clamp((x - (seams[1] - 8)) / 16.0f, 0.0f, 1.0f);
        feathered[i + 1] = 1.0f - feathered[i] - feathered[i + 2];
      }
    }

    for (int levels : {1, 4}) {
      for (bool reuse_inputs : {false, true}) {
        for (const std::vector<float>* mask : {&hard, &feathered}) {
          SCOPED_TRACE(
              "channels=" + std::to_string(channels) + " levels=" + std::to_string(levels) +
              " reuse_inputs=" + std::to_string(reuse_inputs) + (mask == &hard ? " hard" : " feathered"));
          const std::vector<float> want =
              run_blend_3<T>(clean[0], clean[1], clean[2], *mask, w, h, channels, levels, 1, reuse_inputs);
          const std::vector<float> got =
              run_blend_3<T>(poisoned[0], poisoned[1], poisoned[2], *mask, w, h, channels, levels, 1, reuse_inputs);
          ASSERT_EQ(got.size(), want.size());
          for (size_t i = 0; i < want.size(); ++i) {
            ASSERT_FALSE(std::isnan(want[i])) << "the fixture is not supposed to produce NaN, element " << i;
            ASSERT_TRUE(same_bits(got[i], want[i]))
                << "pixel (" << (i / channels) % w << "," << (i / channels) / w << ") channel " << i % channels << ": "
                << got[i] << " with the unweighted images poisoned, " << want[i] << " without";
          }
        }
      }
    }
  }
}

// A pyramid with holes in it, against an answer worked out by hand instead of by a second route
// through the same kernels. Every image is one constant colour. Every Gaussian level is then that
// colour wherever it has a valid pixel under it, because the downsample averages valid pixels
// only; every Laplacian is exactly zero, because the upsample renormalizes over the neighbours it
// keeps; and the blend has to come back as that colour with alpha 255 wherever any image is
// valid, which takes an image that is transparent where the mask gives it all the weight handing
// the pixel over at every level. The colours are small integers and every weight is dyadic, so
// each of those steps is exact.
//
// What the upsample has to get right is a neighbour it drops that carried weight. That takes a
// valid pixel at an odd coordinate whose next 2x2 block lies wholly inside a hole, so the hole's
// left or top edge has to be even at that level. Most of the holes have odd edges and get there
// a level or two down. The hole that is in every image at once has both even, so the first step
// down already drops such a neighbour: in the Laplacian of the image that has the weight, and in
// the reconstruction, whose upsample finds no image at all inside that hole.
//
// Where no image is valid the blend has no pixel to take and stores zero, at every level. A
// one-level blend is zero there, and a deeper one is the reconstruction's upsample alone under
// alpha 0: the constant colour where a cell that upsample weights has a covered pixel under it,
// zero where none has. These pixels are what pins the cell the reconstruction's upsample starts
// from, the one that holds the pixel itself: wherever an image covers the pixel that cell is
// valid, so an upsample that took all four neighbours for kept without looking at that one gets
// every covered pixel right. At (41,43) it is empty and the other three are valid. The same slip
// in an image's Laplacian changes no result, so nothing here can see it: the Laplacian of a
// transparent pixel is never used.
//
// The holes stay 32 pixels or more from the cells the seams fall in at the coarsest level: a
// transparent image that has part of the weight leaves the others' weights to be renormalized,
// and that quotient need not be exact.
template <typename T>
void check_constant_colour_survives_holes_3() {
  constexpr int w = 304, h = 52, channels = 4;
  constexpr std::array<int, 2> seams = {83, 213};
  constexpr float kColour[3] = {40.0f, 80.0f, 120.0f};
  struct Hole {
    int x0, y0, x1, y1;
    unsigned images; // bit i: image i is transparent here
  };
  constexpr Hole kHoles[] = {
      {9, 7, 27, 25, 0b001}, // image 1, where it has all the weight
      {30, 28, 43, 45, 0b111}, // all three: nothing covers this. Even left and top edges.
      {131, 11, 149, 33, 0b010}, // image 2, where it has all the weight
      {151, 35, 169, 49, 0b101}, // images 1 and 3, where they have none
      {251, 9, 269, 31, 0b100}, // image 3, where it has all the weight
      {271, 33, 289, 47, 0b110}, // image 3 where it has all the weight, and image 2 with it
  };
  const auto in_hole = [&](int image, int x, int y) {
    for (const Hole& hole : kHoles) {
      if ((hole.images >> image & 1u) && x >= hole.x0 && x < hole.x1 && y >= hole.y0 && y < hole.y1)
        return true;
    }
    return false;
  };
  const auto covered = [&](int x, int y) { return !(in_hole(0, x, y) && in_hole(1, x, y) && in_hole(2, x, y)); };
  // Whether the blend one level down is valid in this cell: a pixel under it is covered.
  const auto cell_covered = [&](int cx, int cy) {
    for (int y = 2 * cy; y < std::min(2 * cy + 2, h); ++y) {
      for (int x = 2 * cx; x < std::min(2 * cx + 2, w); ++x) {
        if (covered(x, y))
          return true;
      }
    }
    return false;
  };
  // Whether the upsample at this pixel has a valid cell to take the colour from. It weights the
  // cell the pixel is in, the next one across at an odd x, the next one down at an odd y and the
  // diagonal one at both.
  const auto upsample_finds_colour = [&](int x, int y) {
    const int cx = x / 2, cy = y / 2;
    const int cx1 = std::min(cx + 1, (w + 1) / 2 - 1), cy1 = std::min(cy + 1, (h + 1) / 2 - 1);
    const bool across = x % 2 != 0, down = y % 2 != 0;
    return cell_covered(cx, cy) || (across && cell_covered(cx1, cy)) || (down && cell_covered(cx, cy1)) ||
        (across && down && cell_covered(cx1, cy1));
  };

  std::array<std::vector<float>, 3> images;
  std::vector<float> mask(static_cast<size_t>(w) * h * 3);
  for (int image = 0; image < 3; ++image) {
    images[image].resize(static_cast<size_t>(w) * h * channels);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        float* pixel = &images[image][(static_cast<size_t>(y) * w + x) * channels];
        const bool hole = in_hole(image, x, y);
        // A transparent pixel holds another colour, which must not show anywhere.
        for (int c = 0; c < 3; ++c)
          pixel[c] = hole ? 200.0f : kColour[c];
        pixel[3] = hole ? 0.0f : 255.0f;
        const int owner = x < seams[0] ? 0 : (x < seams[1] ? 1 : 2);
        mask[(static_cast<size_t>(y) * w + x) * 3 + image] = image == owner ? 1.0f : 0.0f;
      }
    }
  }

  for (int levels : {1, 2, 4}) {
    for (bool reuse_inputs : {false, true}) {
      SCOPED_TRACE("levels=" + std::to_string(levels) + " reuse_inputs=" + std::to_string(reuse_inputs));
      const std::vector<float> out =
          run_blend_3<T>(images[0], images[1], images[2], mask, w, h, channels, levels, 1, reuse_inputs);
      ASSERT_EQ(out.size(), images[0].size());
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const bool valid = covered(x, y);
          // Where nothing covers the pixel, the upsample alone, which one level does not have.
          const bool coloured = valid || (levels > 1 && upsample_finds_colour(x, y));
          for (int c = 0; c < channels; ++c) {
            const float want = c == 3 ? (valid ? 255.0f : 0.0f) : (coloured ? kColour[c] : 0.0f);
            const float got = out[(static_cast<size_t>(y) * w + x) * channels + c];
            ASSERT_TRUE(same_bits(got, want))
                << "pixel (" << x << "," << y << ") channel " << c << ": got " << got << ", want " << want;
          }
        }
      }
    }
  }
}

} // namespace

// What these expect is the rule the CUDA kernels follow for an image the mask gives no weight and
// for a transparent one. The Vulkan backend's CPU-side blend multiplies every image by its weight
// and pools alpha, so they are not its tests.
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlend3AlphaTest, SoleWeightedImageIsItsOwnWeightedSum) {
  check_sole_weighted_image_is_its_own_sum_3<float>();
}
TEST(CudaBlend3AlphaTest, SoleWeightedImageIsItsOwnWeightedSumHalf) {
  check_sole_weighted_image_is_its_own_sum_3<__half>();
}
TEST(CudaBlend3AlphaTest, SoleWeightedImageIsItsOwnWeightedSumBytes) {
  check_sole_weighted_image_is_its_own_sum_3<unsigned char>();
}
TEST(CudaBlend3AlphaTest, UnweightedImageCannotSignAZero) {
  check_unweighted_image_cannot_sign_a_zero_3<float>();
}
TEST(CudaBlend3AlphaTest, UnweightedImageCannotSignAZeroHalf) {
  check_unweighted_image_cannot_sign_a_zero_3<__half>();
}
TEST(CudaBlend3AlphaTest, TransparentWeightedImageHandsThePixelOver) {
  check_transparent_weighted_image_hands_over_3<float>();
}
TEST(CudaBlend3AlphaTest, TransparentWeightedImageHandsThePixelOverHalf) {
  check_transparent_weighted_image_hands_over_3<__half>();
}
TEST(CudaBlend3WeightTest, UnweightedImageHasNoSay) {
  check_unweighted_image_has_no_say_3<float>();
}
TEST(CudaBlend3WeightTest, UnweightedImageHasNoSayHalf) {
  check_unweighted_image_has_no_say_3<__half>();
}
TEST(CudaBlend3AlphaTest, ConstantColourSurvivesHolesAtEveryLevel) {
  check_constant_colour_survives_holes_3<float>();
}
TEST(CudaBlend3AlphaTest, ConstantColourSurvivesHolesAtEveryLevelHalf) {
  check_constant_colour_survives_holes_3<__half>();
}
#endif

// The three-image pyramid launches are instantiated for 3 and 4 channels only. A count outside
// that range used to fall through the dispatch, launch nothing and report success, handing the
// caller an untouched output buffer and an ok status. The rejection is only worth anything if a
// supported count still goes all the way through, so check that too.
TEST(CudaBlend3SmallTest, RejectsUnsupportedChannelCounts) {
  constexpr int w = 8, h = 6, batch = 1, levels = 2, channels = 4;
  const size_t values = static_cast<size_t>(w) * h * batch * channels;
  // Opaque alpha, so the diagnostic build's PRINT_STRANGE_ALPHAS has nothing to say about this.
  // The three-image API takes a 3-channel seam mask laid out [H x W x 3], not a single-channel
  // one; sizing this w * h reads 2/3 of it out of bounds on both the device and the host side.
  std::vector<float> host(values, 1.0f), host_mask(static_cast<size_t>(w) * h * 3, 1.0f / 3.0f), host_out(values, 0.0f);
  for (size_t i = channels - 1; i < values; i += channels)
    host[i] = 255.0f;
  float *d_image = nullptr, *d_mask = nullptr, *d_out = nullptr;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image, values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, host_mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_out, values * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_image, host.data(), values * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, host_mask.data(), host_mask.size() * sizeof(float), cudaMemcpyHostToDevice));

  for (const int bad : {-1, 0, 2, 5}) {
    CudaBatchLaplacianBlendContext3<float> context(w, h, levels, batch);
    EXPECT_EQ(
        (cudaBatchedLaplacianBlendWithContext3<float, float>(
            d_image, d_image, d_image, d_mask, d_out, context, bad, stream, false)),
        cudaErrorInvalidValue)
        << "channels=" << bad;
    CudaBatchLaplacianBlendContext3<float> optimized_context(w, h, levels, batch);
    EXPECT_EQ(
        (cudaBatchedLaplacianBlendOptimized3<float, float>(
            d_image, d_image, d_image, d_mask, d_out, optimized_context, bad, stream)),
        cudaErrorInvalidValue)
        << "channels=" << bad;
    EXPECT_EQ(
        (cudaBatchedLaplacianBlend3<float, float>(
            host.data(),
            host.data(),
            host.data(),
            host_mask.data(),
            host_out.data(),
            w,
            h,
            bad,
            levels,
            batch,
            stream)),
        cudaErrorInvalidValue)
        << "channels=" << bad;
  }

  CudaBatchLaplacianBlendContext3<float> context(w, h, levels, batch);
  EXPECT_EQ(
      (cudaBatchedLaplacianBlendWithContext3<float, float>(
          d_image, d_image, d_image, d_mask, d_out, context, channels, stream, false)),
      cudaSuccess);
  EXPECT_EQ(
      (cudaBatchedLaplacianBlend3<float, float>(
          host.data(),
          host.data(),
          host.data(),
          host_mask.data(),
          host_out.data(),
          w,
          h,
          channels,
          levels,
          batch,
          stream)),
      cudaSuccess);
  CudaBatchLaplacianBlendContext3<float> optimized_context(w, h, levels, batch);
  EXPECT_EQ(
      (cudaBatchedLaplacianBlendOptimized3<float, float>(
          d_image, d_image, d_image, d_mask, d_out, optimized_context, channels, stream)),
      cudaSuccess);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  CUDA_CHECK(hm::gpu::free_device_ready(d_image));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_out));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// cudaBatchedLaplacianBlendOptimized3() binds level 0 - the caller's images, mask and output - on
// every call. It used to bind them only when it was the call that initialized the context, which
// left two ways to get a successful call that ignores its own arguments.
TEST(CudaBlend3SmallTest, OptimizedBlenderBindsLevelZeroOnEveryCall) {
  constexpr int w = 9, h = 7, batch = 1, channels = 4;
  const size_t values = static_cast<size_t>(w) * h * batch * channels;
  const size_t mask_values = static_cast<size_t>(w) * h * 3;

  auto make = [&](float base) {
    std::vector<float> v(values);
    for (size_t i = 0; i < values; ++i)
      v[i] = (i % channels == channels - 1) ? 255.0f : base + static_cast<float>(i % 23);
    return v;
  };
  const std::vector<float> host_a = make(1.0f), host_b = make(97.0f);
  const std::vector<float> host_mask(mask_values, 1.0f / 3.0f);

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  float *d_a = nullptr, *d_b = nullptr, *d_mask = nullptr, *d_out = nullptr, *d_ref = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_a, values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_b, values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask_values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_out, values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_ref, values * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_a, host_a.data(), values * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, host_b.data(), values * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, host_mask.data(), mask_values * sizeof(float), cudaMemcpyHostToDevice));

  // Not CUDA_CHECK: it expands to a bare `return`, which cannot deduce this lambda's type.
  auto download = [&](const float* d) {
    std::vector<float> v(values);
    EXPECT_EQ(cudaMemcpy(v.data(), d, values * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    return v;
  };

  // Two levels, so the reconstruct loop runs and the level-0 reconstruct writes d_out directly:
  // this isolates the stale input bindings. The reference blender initializes the context with
  // image A, then the optimized blender runs on the same context with image B.
  {
    CudaBatchLaplacianBlendContext3<float> fresh(w, h, 2, batch);
    CUDA_CHECK(
        (cudaBatchedLaplacianBlendOptimized3<float, float>(d_b, d_b, d_b, d_mask, d_ref, fresh, channels, stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  {
    CudaBatchLaplacianBlendContext3<float> shared(w, h, 2, batch);
    CUDA_CHECK((cudaBatchedLaplacianBlendWithContext3<float, float>(
        d_a, d_a, d_a, d_mask, d_out, shared, channels, stream, false)));
    CUDA_CHECK(
        (cudaBatchedLaplacianBlendOptimized3<float, float>(d_b, d_b, d_b, d_mask, d_out, shared, channels, stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Level 0 is reconstructed into the output each call is passed. Neither blender keeps a
    // pointer to it, here or in the one-level context below.
    EXPECT_EQ(shared.d_reconstruct[0], nullptr);
  }
  EXPECT_EQ(download(d_out), download(d_ref)) << "optimized blend on a shared context ignored its own images";

  // One level: the reconstruct loop does not run, so the copy of the one blended level is the only
  // write to the output. A second call on the same context has to land on the second output.
  CUDA_CHECK(cudaMemset(d_out, 0, values * sizeof(float)));
  {
    CudaBatchLaplacianBlendContext3<float> shared(w, h, 1, batch);
    CUDA_CHECK(
        (cudaBatchedLaplacianBlendOptimized3<float, float>(d_a, d_a, d_a, d_mask, d_ref, shared, channels, stream)));
    CUDA_CHECK(
        (cudaBatchedLaplacianBlendOptimized3<float, float>(d_b, d_b, d_b, d_mask, d_out, shared, channels, stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_EQ(shared.d_reconstruct[0], nullptr);
  }
  const std::vector<float> single_level = download(d_out);
  EXPECT_NE(single_level, std::vector<float>(values, 0.0f)) << "second single-level call never wrote its output";

  CUDA_CHECK(hm::gpu::free_device_ready(d_a));
  CUDA_CHECK(hm::gpu::free_device_ready(d_b));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_out));
  CUDA_CHECK(hm::gpu::free_device_ready(d_ref));
  CUDA_CHECK(cudaStreamDestroy(stream));
}
