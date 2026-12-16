/* clang-format off */
// cudaBlendN_test.cpp
//
// Google Test for N-way Laplacian blending (templates in cudaBlendN.h/cudaBlendN.cu).
/* clang-format on */

#include <cupano/gpu/gpu_runtime.h>
#include <gtest/gtest.h>

#include "cudaBlendN.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                                      \
  do {                                                                                                        \
    cudaError_t err = (call);                                                                                 \
    if (err != cudaSuccess) {                                                                                 \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));              \
      FAIL() << "CUDA error at " << __FILE__ << ":" << __LINE__ << " code=" << static_cast<int>(err) << " \"" \
             << cudaGetErrorString(err) << "\"";                                                              \
    }                                                                                                         \
  } while (0)

constexpr float kTol = 1e-5f;

namespace {

std::vector<__half> to_half(const std::vector<float>& values) {
  std::vector<__half> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = __float2half(values[i]);
  }
  return out;
}

} // namespace

// Test: Single-pixel RGBA, alpha==0 image should be ignored in N-way blend
TEST(CudaBlendNSmallTest, AlphaZeroSkipsContribution) {
  constexpr int W = 1, H = 1, C = 4, B = 1, L = 1; // single-level, no pyramids

  // Three inputs, but one is fully transparent
  std::vector<float> h_img1{10, 20, 30, 255};
  std::vector<float> h_img2{100, 110, 120, 0};
  std::vector<float> h_img3{90, 100, 110, 255};
  float* d_img1 = nullptr;
  float* d_img2 = nullptr;
  float* d_img3 = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img1, h_img1.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img2, h_img2.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img3, h_img3.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_img1, h_img1.data(), h_img1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_img2, h_img2.data(), h_img2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_img3, h_img3.data(), h_img3.size() * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<const float*> d_imgs{d_img1, d_img2, d_img3};

  // Mask: mostly selects img2, but alpha==0 → should renormalize to imgs 1 and 3 only
  std::vector<float> h_mask{0.1f, 0.8f, 0.1f};
  std::vector<float> h_out(W * H * C * B, 0.0f);
  // Device buffers for mask/output
  float* d_mask = nullptr;
  float* d_out = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_out, h_out.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0, h_out.size() * sizeof(float)));

  CudaBatchLaplacianBlendContextN<float, 3> ctx(W, H, L, B);
  ASSERT_EQ((cudaBatchedLaplacianBlendWithContextN<float, float, 3, 4>(d_imgs, d_mask, d_out, ctx, 0)), cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // Expected: weights -> 0.5, 0.0, 0.5
  std::vector<float> expected{(10.0f + 90.0f) * 0.5f, (20.0f + 100.0f) * 0.5f, (30.0f + 110.0f) * 0.5f, 255.0f};
  for (int c = 0; c < C; ++c) {
    EXPECT_NEAR(h_out[c], expected[c], kTol) << "Mismatch at channel " << c;
  }
  hm::gpu::free_device_ready(d_img1);
  hm::gpu::free_device_ready(d_img2);
  hm::gpu::free_device_ready(d_img3);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_out);
}

TEST(CudaBlendNSmallTest, HalfRgbaAlphaZeroSkipsContribution) {
  constexpr int W = 1, H = 1, C = 4, B = 1, L = 1;
  constexpr int N = 3;

  std::vector<__half> h_img1 = to_half({10.0f, 20.0f, 30.0f, 255.0f});
  std::vector<__half> h_img2 = to_half({100.0f, 110.0f, 120.0f, 0.0f});
  std::vector<__half> h_img3 = to_half({90.0f, 100.0f, 110.0f, 255.0f});
  std::vector<__half> h_mask = to_half({0.1f, 0.8f, 0.1f});
  std::vector<__half> h_out(W * H * C * B, __float2half(0.0f));

  __half* d_img1 = nullptr;
  __half* d_img2 = nullptr;
  __half* d_img3 = nullptr;
  __half* d_mask = nullptr;
  __half* d_out = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img1, h_img1.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img2, h_img2.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img3, h_img3.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_out, h_out.size() * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(d_img1, h_img1.data(), h_img1.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_img2, h_img2.data(), h_img2.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_img3, h_img3.data(), h_img3.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0, h_out.size() * sizeof(__half)));

  std::vector<const __half*> d_imgs{d_img1, d_img2, d_img3};
  CudaBatchLaplacianBlendContextN<__half, N> ctx(W, H, L, B);
  ASSERT_EQ((cudaBatchedLaplacianBlendWithContextN<__half, float, N, C>(d_imgs, d_mask, d_out, ctx, 0)), cudaSuccess);
  // Reusing this context as RGB must fail before the RGBA output can be overwritten.
  EXPECT_EQ(
      (cudaBatchedLaplacianBlendWithContextN<__half, float, N, 3>(d_imgs, d_mask, d_out, ctx, 0)),
      cudaErrorInvalidValue);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half), cudaMemcpyDeviceToHost));

  const std::vector<float> expected{50.0f, 60.0f, 70.0f, 255.0f};
  for (int c = 0; c < C; ++c) {
    EXPECT_NEAR(__half2float(h_out[c]), expected[c], 0.01f) << "Mismatch at channel " << c;
  }

  hm::gpu::free_device_ready(d_img1);
  hm::gpu::free_device_ready(d_img2);
  hm::gpu::free_device_ready(d_img3);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_out);
}

TEST(CudaBlendNSmallTest, HalfRgbaNonContextApiIsInstantiated) {
  constexpr int W = 1, H = 1, C = 4, B = 1, L = 1;
  constexpr int N = 3;

  std::vector<const __half*> h_imgs{nullptr, nullptr};
  std::vector<__half> h_mask(W * H * N, __float2half(0.0f));
  std::vector<__half> h_out(W * H * C * B, __float2half(0.0f));

  EXPECT_EQ(
      (cudaBatchedLaplacianBlendN<__half, float, N, C>(h_imgs, h_mask.data(), h_out.data(), W, H, L, B, 0)),
      cudaErrorInvalidValue);
}

// Test: Multi-level blend of constant inputs should match per-pixel weighted average.
TEST(CudaBlendNTest, MultiLevelConstantBlendMatchesWeights) {
  constexpr int W = 8, H = 8, C = 4, B = 2, L = 4;
  constexpr int N = 2;

  const float w0 = 0.25f;
  const float w1 = 0.75f;

  const int pixels = W * H * B;
  std::vector<float> h_img0(pixels * C);
  std::vector<float> h_img1(pixels * C);
  for (int p = 0; p < pixels; ++p) {
    int base = p * C;
    h_img0[base + 0] = 10.0f;
    h_img0[base + 1] = 20.0f;
    h_img0[base + 2] = 30.0f;
    h_img0[base + 3] = 255.0f;
    h_img1[base + 0] = 110.0f;
    h_img1[base + 1] = 120.0f;
    h_img1[base + 2] = 130.0f;
    h_img1[base + 3] = 255.0f;
  }

  std::vector<float> h_mask(W * H * N);
  for (int p = 0; p < W * H; ++p) {
    h_mask[p * N + 0] = w0;
    h_mask[p * N + 1] = w1;
  }

  float* d_img0 = nullptr;
  float* d_img1 = nullptr;
  float* d_mask = nullptr;
  float* d_out = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img0, h_img0.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img1, h_img1.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_out, h_img0.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_img0, h_img0.data(), h_img0.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_img1, h_img1.data(), h_img1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0, h_img0.size() * sizeof(float)));

  std::vector<const float*> d_imgs{d_img0, d_img1};
  CudaBatchLaplacianBlendContextN<float, N> ctx(W, H, L, B);
  ASSERT_EQ((cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(d_imgs, d_mask, d_out, ctx, 0)), cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_out(h_img0.size(), 0.0f);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

  const float exp_r = w0 * 10.0f + w1 * 110.0f;
  const float exp_g = w0 * 20.0f + w1 * 120.0f;
  const float exp_b = w0 * 30.0f + w1 * 130.0f;
  const float exp_a = 255.0f;
  for (int p = 0; p < pixels; ++p) {
    int base = p * C;
    EXPECT_NEAR(h_out[base + 0], exp_r, kTol) << "Mismatch at pixel " << p << " channel 0";
    EXPECT_NEAR(h_out[base + 1], exp_g, kTol) << "Mismatch at pixel " << p << " channel 1";
    EXPECT_NEAR(h_out[base + 2], exp_b, kTol) << "Mismatch at pixel " << p << " channel 2";
    EXPECT_NEAR(h_out[base + 3], exp_a, kTol) << "Mismatch at pixel " << p << " channel 3";
  }

  hm::gpu::free_device_ready(d_img0);
  hm::gpu::free_device_ready(d_img1);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_out);
}

// Test: If mask selects only a transparent source (alpha==0), blend should fall back to a valid contributor.
TEST(CudaBlendNTest, MaskSelectsTransparentThenFallback) {
  constexpr int W = 1, H = 1, C = 4, B = 1, L = 1;
  constexpr int N = 3;

  // image1: solid red, alpha 255
  std::vector<float> h_img1{255.0f, 0.0f, 0.0f, 255.0f};
  // image2: green, but fully transparent
  std::vector<float> h_img2{0.0f, 255.0f, 0.0f, 0.0f};
  // image3: blue, lower alpha
  std::vector<float> h_img3{0.0f, 0.0f, 255.0f, 128.0f};
  std::vector<const float*> d_imgs;

  float* d_img1 = nullptr;
  float* d_img2 = nullptr;
  float* d_img3 = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img1, h_img1.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img2, h_img2.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_img3, h_img3.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_img1, h_img1.data(), h_img1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_img2, h_img2.data(), h_img2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_img3, h_img3.data(), h_img3.size() * sizeof(float), cudaMemcpyHostToDevice));
  d_imgs = {d_img1, d_img2, d_img3};

  // Mask selects only image2
  std::vector<float> h_mask{0.0f, 1.0f, 0.0f};
  float* d_mask = nullptr;
  float* d_out = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_out, W * H * C * B * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0, W * H * C * B * sizeof(float)));

  CudaBatchLaplacianBlendContextN<float, N> ctx(W, H, L, B);
  ASSERT_EQ((cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(d_imgs, d_mask, d_out, ctx, 0)), cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_out(W * H * C * B, 0.0f);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // Expect fallback picked image1 (highest alpha 255).
  std::vector<float> expected{255.0f, 0.0f, 0.0f, 255.0f};
  for (int c = 0; c < C; ++c) {
    EXPECT_NEAR(h_out[c], expected[c], kTol) << "Channel " << c << " mismatch in fallback.";
  }

  hm::gpu::free_device_ready(d_img1);
  hm::gpu::free_device_ready(d_img2);
  hm::gpu::free_device_ready(d_img3);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_out);
}

TEST(CudaBlendNTest, MaskCachePreservesDynamicMaskCompatibility) {
  constexpr int W = 4;
  constexpr int H = 4;
  constexpr int C = 3;
  constexpr int B = 1;
  constexpr int L = 2;
  constexpr int N = 3;
  constexpr int image_value_count = W * H * C * B;
  constexpr int mask_value_count = W * H * N;

  const std::vector<float> h_image1(image_value_count, 10.0f);
  const std::vector<float> h_image2(image_value_count, 50.0f);
  const std::vector<float> h_image3(image_value_count, 100.0f);
  std::vector<float> h_mask1(mask_value_count, 0.0f);
  std::vector<float> h_mask2(mask_value_count, 0.0f);
  std::vector<float> h_output(image_value_count, 0.0f);
  for (int pixel = 0; pixel < W * H; ++pixel) {
    h_mask1[pixel * N] = 1.0f;
    h_mask2[pixel * N + 2] = 1.0f;
  }

  float* d_image1 = nullptr;
  float* d_image2 = nullptr;
  float* d_image3 = nullptr;
  float* d_mask1 = nullptr;
  float* d_mask2 = nullptr;
  float* d_output = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image1, h_image1.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image2, h_image2.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image3, h_image3.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask1, h_mask1.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask2, h_mask2.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, h_output.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_image1, h_image1.data(), h_image1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_image2, h_image2.data(), h_image2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_image3, h_image3.data(), h_image3.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask1, h_mask1.data(), h_mask1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask2, h_mask2.data(), h_mask2.size() * sizeof(float), cudaMemcpyHostToDevice));

  const std::vector<const float*> d_images{d_image1, d_image2, d_image3};
  CudaBatchLaplacianBlendContextN<float, N> context(W, H, L, B);
  auto expect_output = [&](float expected) {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : h_output) {
      EXPECT_NEAR(value, expected, kTol);
    }
  };

  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(d_images, d_mask1, d_output, context, 0)),
      cudaSuccess);
  expect_output(10.0f);

  for (int pixel = 0; pixel < W * H; ++pixel) {
    h_mask1[pixel * N] = 0.0f;
    h_mask1[pixel * N + 1] = 1.0f;
  }
  CUDA_CHECK(cudaMemcpy(d_mask1, h_mask1.data(), h_mask1.size() * sizeof(float), cudaMemcpyHostToDevice));
  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(d_images, d_mask1, d_output, context, 0)),
      cudaSuccess);
  expect_output(50.0f);

  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(
          d_images, d_mask2, d_output, context, 0, /*cacheMaskPyramid=*/true)),
      cudaSuccess);
  expect_output(100.0f);

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
  // A call the context refuses must not pass for the one that built the mask levels. The first
  // image is zero from here on, which honours an extent that leaves its last column out, so that
  // extent has room to grow. d_mask1 now picks the second image and d_mask2 the third. The Vulkan
  // backend takes no notice of the extents and refuses nothing, so this part is not its test.
  CUDA_CHECK(cudaMemset(d_image1, 0, h_image1.size() * sizeof(float)));
  CudaBatchLaplacianBlendContextN<float, N> refused(W, H, L, B);
  const ImageExtent narrow{0, 0, W - 1, H};
  refused.imageExtents[0] = narrow;
  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(
          d_images, d_mask1, d_output, refused, 0, /*cacheMaskPyramid=*/true)),
      cudaSuccess);
  expect_output(50.0f);
  refused.imageExtents[0] = ImageExtent{0, 0, W, H};
  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(
          d_images, d_mask2, d_output, refused, 0, /*cacheMaskPyramid=*/true)),
      cudaErrorInvalidValue);
  refused.imageExtents[0] = narrow;
  // The refused call was the first to see d_mask2. Had it been recorded then, this one would find
  // nothing new about the mask and blend with the levels d_mask1 left: 50.
  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(
          d_images, d_mask2, d_output, refused, 0, /*cacheMaskPyramid=*/true)),
      cudaSuccess);
  expect_output(100.0f);
#endif

  hm::gpu::free_device_ready(d_image1);
  hm::gpu::free_device_ready(d_image2);
  hm::gpu::free_device_ready(d_image3);
  hm::gpu::free_device_ready(d_mask1);
  hm::gpu::free_device_ready(d_mask2);
  hm::gpu::free_device_ready(d_output);
}

// The context uploads its table of image pointers once. Level 0 of that table is the caller's
// images, and a later call is free to pass different ones. A compact context also blends in place
// over the first image, which has to be the first image of the call in hand and not of an earlier
// one. Neither keeps the output pointer: level 0 is reconstructed into the output each call is
// passed.
TEST(CudaBlendNTest, ContextFollowsTheImagesItIsHanded) {
  constexpr int W = 9, H = 7, C = 3, B = 1, L = 3, N = 3;
  constexpr size_t values = W * H * C * B;
  constexpr size_t bytes = values * sizeof(float);

  std::array<std::vector<float>, 2 * N> h_images;
  std::array<float*, 2 * N> d_images{};
  for (int i = 0; i < 2 * N; ++i) {
    h_images[i].resize(values);
    for (size_t v = 0; v < values; ++v)
      h_images[i][v] = static_cast<float>((v * 7 + i * 29) % 97);
    CUDA_CHECK(hm::gpu::allocate_device_ready(&d_images[i], bytes));
  }
  // A compact context writes over one of the images, so every blend gets its own upload.
  const auto upload = [&]() {
    for (int i = 0; i < 2 * N; ++i)
      CUDA_CHECK(cudaMemcpy(d_images[i], h_images[i].data(), bytes, cudaMemcpyHostToDevice));
  };
  std::vector<float> h_mask(W * H * N);
  for (size_t i = 0; i < h_mask.size(); ++i)
    h_mask[i] = static_cast<float>(i % 5) / 4.0f;
  float *d_mask = nullptr, *d_output = nullptr, *d_expected = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_expected, bytes));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));

  // The second set moves two of the three images and leaves one where it was.
  const std::array<std::vector<const float*>, 3> sets = {{
      {d_images[0], d_images[1], d_images[2]},
      {d_images[4], d_images[1], d_images[3]},
      {d_images[0], d_images[1], d_images[2]},
  }};
  for (const bool compact : {false, true}) {
    CudaBatchLaplacianBlendContextN<float, N> reused(W, H, L, B, compact);
    for (size_t call = 0; call < sets.size(); ++call) {
      SCOPED_TRACE(testing::Message() << (compact ? "compact" : "standard") << " context, call " << call);
      CudaBatchLaplacianBlendContextN<float, N> fresh(W, H, L, B, compact);
      upload();
      ASSERT_EQ(
          (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(sets[call], d_mask, d_output, reused, 0)),
          cudaSuccess);
      CUDA_CHECK(cudaDeviceSynchronize());
      EXPECT_EQ(reused.d_reconstruct[0], nullptr);
      // A standard context writes none of the caller's images, and a compact one only the first
      // of those this call was handed.
      for (int i = 0; i < 2 * N; ++i) {
        if (compact && d_images[i] == sets[call][0])
          continue;
        std::vector<float> h_after(values);
        CUDA_CHECK(cudaMemcpy(h_after.data(), d_images[i], bytes, cudaMemcpyDeviceToHost));
        EXPECT_EQ(std::memcmp(h_after.data(), h_images[i].data(), bytes), 0) << "image " << i << " was written";
      }
      upload();
      ASSERT_EQ(
          (cudaBatchedLaplacianBlendWithContextN<float, float, N, C>(sets[call], d_mask, d_expected, fresh, 0)),
          cudaSuccess);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> h_output(values), h_expected(values);
      CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_expected.data(), d_expected, bytes, cudaMemcpyDeviceToHost));
      ASSERT_EQ(std::memcmp(h_output.data(), h_expected.data(), bytes), 0);
    }
  }

  for (float* d_image : d_images)
    hm::gpu::free_device_ready(d_image);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_output);
  hm::gpu::free_device_ready(d_expected);
}

namespace {

// Leaving alpha at 255 everywhere, which this fixture used to do, never reaches
// BatchedBlendKernelN's fallback: that branch wants every contributor the mask gave weight to be
// transparent. These two periods carve out the pixels that do reach it, and the mask below has to
// agree with them, so both sides read the same rule.
//
// At a fallback pixel the mask is one-hot on a transparent contributor and its neighbour is the
// only opaque image, so the fallback has to scan past the mask to find it. At an all-transparent
// pixel there is nothing to find and the fallback owes black. Everything else gets a per-image
// pattern that leaves a mix.
constexpr size_t kFallbackPeriod = 17;
constexpr size_t kAllTransparentPeriod = 13;

bool is_fallback_pixel(size_t pixel) {
  return pixel % kFallbackPeriod == 0;
}

int fallback_owner(size_t pixel, int n_images) {
  return static_cast<int>(pixel % static_cast<size_t>(n_images));
}

float alpha_for(size_t pixel, int image_index, int n_images) {
  if (image_index < 0)
    return 255.0f;
  if (is_fallback_pixel(pixel))
    return image_index == (fallback_owner(pixel, n_images) + 1) % n_images ? 255.0f : 0.0f;
  if (pixel % kAllTransparentPeriod == 0)
    return 0.0f;
  return (pixel + static_cast<size_t>(image_index) * 5) % 4 == 0 ? 0.0f : 255.0f;
}

// Deterministic, per-slice-distinct test content. The slice index has to change the pixels or a
// kernel that ignored it would still produce the right answer. Pass image_index < 0 to keep every
// pixel opaque.
std::vector<float> make_batch_slice(int w, int h, int channels, int seed, int image_index = -1, int n_images = 1) {
  std::vector<float> v(static_cast<size_t>(w) * h * channels);
  for (size_t i = 0; i < v.size(); ++i) {
    const int c = static_cast<int>(i % channels);
    if (channels == 4 && c == 3) {
      v[i] = alpha_for(i / channels, image_index, n_images);
    } else {
      v[i] = static_cast<float>((i * 37 + seed * 101) % 251);
    }
  }
  return v;
}

float widen(float v) {
  return v;
}
float widen(__half v) {
  return __half2float(v);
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
template <typename T, int N, int C>
std::vector<float> run_blend_n(
    const std::vector<std::vector<float>>& imgs,
    const std::vector<float>& mask,
    int w,
    int h,
    int levels,
    int batch,
    bool reuse_inputs) {
  const size_t pixels = static_cast<size_t>(w) * h * C * batch;
  std::vector<T*> owned(N, nullptr);
  std::vector<const T*> d_imgs(N, nullptr);
  for (int i = 0; i < N; ++i) {
    const std::vector<T> host = narrow<T>(imgs[i]);
    EXPECT_EQ(hm::gpu::allocate_device_ready(&owned[i], host.size() * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(owned[i], host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    d_imgs[i] = owned[i];
  }
  const std::vector<T> host_mask = narrow<T>(mask);
  T *dm = nullptr, *dout = nullptr;
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dm, host_mask.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dout, pixels * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dm, host_mask.data(), host_mask.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemset(dout, 0, pixels * sizeof(T)), cudaSuccess);

  {
    CudaBatchLaplacianBlendContextN<T, N> ctx(w, h, levels, batch, reuse_inputs);
    EXPECT_EQ((cudaBatchedLaplacianBlendWithContextN<T, float, N, C>(d_imgs, dm, dout, ctx, 0)), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  std::vector<T> raw(pixels);
  EXPECT_EQ(cudaMemcpy(raw.data(), dout, pixels * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
  for (int i = 0; i < N; ++i) {
    hm::gpu::free_device_ready(owned[i]);
  }
  hm::gpu::free_device_ready(dm);
  hm::gpu::free_device_ready(dout);
  std::vector<float> out(pixels);
  for (size_t i = 0; i < pixels; ++i)
    out[i] = widen(raw[i]);
  return out;
}

// The same blend through cudaBatchedLaplacianBlendN(), the entry point that takes host pointers
// and owns every buffer. It builds its Laplacians with BatchedComputeLaplacianKernelN, which
// nothing else launches.
template <typename T, int N, int C>
std::vector<float> run_blend_n_contextless(
    const std::vector<std::vector<float>>& imgs,
    const std::vector<float>& mask,
    int w,
    int h,
    int levels,
    int batch) {
  std::vector<std::vector<T>> host(N);
  std::vector<const T*> h_imgs(N, nullptr);
  for (int i = 0; i < N; ++i) {
    host[i] = narrow<T>(imgs[i]);
    h_imgs[i] = host[i].data();
  }
  const std::vector<T> host_mask = narrow<T>(mask);
  std::vector<T> raw(static_cast<size_t>(w) * h * C * batch);
  EXPECT_EQ(
      (cudaBatchedLaplacianBlendN<T, float, N, C>(h_imgs, host_mask.data(), raw.data(), w, h, levels, batch, 0)),
      cudaSuccess);
  std::vector<float> out(raw.size());
  for (size_t i = 0; i < raw.size(); ++i)
    out[i] = widen(raw[i]);
  return out;
}

} // namespace

// Every pyramid kernel indexes its buffers by blockIdx.z, and nothing else in this suite runs with
// more than one slice. Blending two distinct slices together must give each slice exactly what it
// would have got on its own - bit for bit, since the arithmetic is identical either way.
namespace {

template <typename T, int N, int C>
void check_slices_are_independent() {
  constexpr int w = 20;
  constexpr int h = 14;

  // Weights vary along both axes and differ between images, so swapping two images, or reading a
  // pixel from the wrong row, changes the answer. Period 7 is coprime with w = 20, so no two rows
  // and no two columns repeat, and the per-image offsets keep at most one weight zero per pixel.
  // BatchedBlendKernelN normalizes, so they need not sum to one.
  std::vector<float> mask(static_cast<size_t>(w) * h * N);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t pixel = static_cast<size_t>(y) * w + x;
      for (int i = 0; i < N; ++i) {
        mask[pixel * N + i] = is_fallback_pixel(pixel) ? (i == fallback_owner(pixel, N) ? 1.0f : 0.0f)
                                                       : static_cast<float>((x * 3 + y + i) % 7) / 6.0f;
      }
    }
  }

  std::vector<std::vector<float>> a, b, batched;
  for (int i = 0; i < N; ++i) {
    a.push_back(make_batch_slice(w, h, C, i + 1, i, N));
    b.push_back(make_batch_slice(w, h, C, i + 11, i, N));
    std::vector<float> both = a.back();
    both.insert(both.end(), b.back().begin(), b.back().end());
    batched.push_back(std::move(both));
  }

  // A single-level pyramid skips the Gaussian, Laplacian and reconstruction launches entirely and
  // runs only the blend, so it indexes slices through a different set of kernels. It is also the
  // only level at which the alpha pattern above survives intact, which is what puts the
  // fallback arm of BatchedBlendKernelN in a batch of two.
  for (int levels : {1, 3}) {
    for (bool reuse_inputs : {false, true}) {
      const std::vector<float> ref_a = run_blend_n<T, N, C>(a, mask, w, h, levels, 1, reuse_inputs);
      const std::vector<float> ref_b = run_blend_n<T, N, C>(b, mask, w, h, levels, 1, reuse_inputs);
      const std::vector<float> out = run_blend_n<T, N, C>(batched, mask, w, h, levels, 2, reuse_inputs);

      SCOPED_TRACE(
          "N=" + std::to_string(N) + " C=" + std::to_string(C) + " levels=" + std::to_string(levels) +
          " reuse_inputs=" + std::to_string(reuse_inputs));
      ASSERT_EQ(out.size(), ref_a.size() + ref_b.size());
      for (size_t i = 0; i < ref_a.size(); ++i) {
        ASSERT_EQ(out[i], ref_a[i]) << "slice 0 element " << i;
        ASSERT_EQ(out[ref_a.size() + i], ref_b[i]) << "slice 1 element " << i;
      }
    }
  }
}

} // namespace

TEST(CudaBlendNBatchTest, SlicesAreIndependent) {
  check_slices_are_independent<float, 4, 4>();
  check_slices_are_independent<float, 4, 3>();
  check_slices_are_independent<float, 3, 4>();
}

TEST(CudaBlendNBatchTest, SlicesAreIndependentHalf) {
  check_slices_are_independent<__half, 4, 4>();
  check_slices_are_independent<__half, 4, 3>();
  check_slices_are_independent<__half, 3, 4>();
}

namespace {

template <typename T>
bool same_bits(const T& a, const T& b) {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// One row of pixels through cudaBatchedAlphaBlendN, as the bits it stored. `in_place` blends over
// image 0, which is what a compact N-camera workspace does.
template <typename T, int N, int C>
std::vector<T> alpha_blend_row_n(
    const std::vector<std::vector<float>>& images,
    const std::vector<float>& mask,
    bool in_place) {
  const int width = static_cast<int>(mask.size() / N);
  const std::vector<T> host_mask = narrow<T>(mask);
  const size_t bytes = images[0].size() * sizeof(T);
  // An output that was never stored must not pass for an answer.
  const std::vector<T> stale(images[0].size(), static_cast<T>(-77.0f));
  std::vector<T*> d(N, nullptr);
  for (int i = 0; i < N; ++i) {
    const std::vector<T> host = narrow<T>(images[i]);
    EXPECT_EQ(hm::gpu::allocate_device_ready(&d[i], bytes), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d[i], host.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
  }
  // The entry point takes its image pointers as a device array.
  T** d_table = nullptr;
  T *dm = nullptr, *dout = nullptr;
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d_table, N * sizeof(T*)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_table, d.data(), N * sizeof(T*), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dm, host_mask.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dout, bytes), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dm, host_mask.data(), host_mask.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dout, stale.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

  T* destination = in_place ? d[0] : dout;
  EXPECT_EQ(
      (cudaBatchedAlphaBlendN<T, float, N, C>(d_table, dm, destination, width, /*height=*/1, /*batch=*/1, 0)),
      cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<T> out(images[0].size());
  EXPECT_EQ(cudaMemcpy(out.data(), destination, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
  for (T* pointer : d)
    hm::gpu::free_device_ready(pointer);
  hm::gpu::free_device_ready(d_table);
  hm::gpu::free_device_ready(dm);
  hm::gpu::free_device_ready(dout);
  return out;
}

// Where the mask gives one image all the weight there is, of whatever size, the weights normalize
// to that image alone and the result is its term of the sum: `1 * value + 0.0`, the value itself
// except that -0.0 comes out +0.0, with that image's alpha. The others are not consulted, so
// neither a negative nor a NaN in them can show.
//
// An infinite weight is the one size that does not normalize: divided by itself it is NaN. The
// kernel does not divide a lone weight and has to return that image all the same. The others
// carry the higher alpha, so a kernel that divides shows it at four channels by falling back to
// one of them, and at three by the NaN itself.
template <typename T, int N, int C>
void check_lone_weight_is_that_image_n() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  constexpr float kWeightedAlpha = 128.0f;
  constexpr float kOtherAlpha = 255.0f;
  for (bool in_place : {false, true}) {
    std::vector<std::vector<float>> images(N);
    std::vector<float> mask, expected;
    for (int owner = 0; owner < N; ++owner) {
      for (float weight : {1.0f, 0.5f, 2.0f, 0.25f, infinity}) {
        for (float weighted : {-0.0f, 0.0f, 7.5f, -2.0f}) {
          for (float other : {5.0f, -5.0f, -0.0f, nan}) {
            for (int image = 0; image < N; ++image) {
              for (int c = 0; c < C; ++c) {
                const bool alpha = C == 4 && c == 3;
                if (image == owner) {
                  images[image].push_back(alpha ? kWeightedAlpha : weighted);
                } else {
                  images[image].push_back(alpha ? kOtherAlpha : other);
                }
              }
              mask.push_back(image == owner ? weight : 0.0f);
            }
            for (int c = 0; c < C; ++c) {
              const bool alpha = C == 4 && c == 3;
              expected.push_back(alpha ? kWeightedAlpha : weighted + 0.0f);
            }
          }
        }
      }
    }
    const std::vector<T> out = alpha_blend_row_n<T, N, C>(images, mask, in_place);
    const std::vector<T> want = narrow<T>(expected);
    ASSERT_EQ(out.size(), want.size());
    for (size_t i = 0; i < out.size(); ++i) {
      EXPECT_TRUE(same_bits(out[i], want[i]))
          << "N=" << N << " C=" << C << " in_place=" << in_place << " pixel " << i / C << " channel " << i % C
          << ": got " << widen(out[i]) << ", want " << widen(want[i]);
    }
  }
}

// The fused kernels have a copy of that rule, which a pyramid runs at every level but its
// coarsest. One image with an infinite weight over the whole canvas has it at every level of the
// mask pyramid too, and the blend has to be bit for bit what a weight of 1 gives. Every alpha is
// 255 here, so a kernel that divides falls back to image 0 at four channels: the other owners
// are the ones that show it.
template <typename T, int C>
void check_lone_infinite_weight_is_a_weight_of_one_n() {
  constexpr int n = 4, w = 64, h = 24;
  std::vector<std::vector<float>> images(n);
  for (int image = 0; image < n; ++image)
    images[image] = make_batch_slice(w, h, C, 3 + 5 * image);
  for (int owner = 0; owner < n; ++owner) {
    std::vector<float> one(static_cast<size_t>(w) * h * n, 0.0f), infinite(one.size(), 0.0f);
    for (size_t i = owner; i < one.size(); i += n) {
      one[i] = 1.0f;
      infinite[i] = std::numeric_limits<float>::infinity();
    }
    for (int levels : {2, 4}) {
      for (bool reuse_inputs : {false, true}) {
        SCOPED_TRACE(
            "channels=" + std::to_string(C) + " owner=" + std::to_string(owner) + " levels=" + std::to_string(levels) +
            " reuse_inputs=" + std::to_string(reuse_inputs));
        const std::vector<float> want = run_blend_n<T, n, C>(images, one, w, h, levels, 1, reuse_inputs);
        const std::vector<float> got = run_blend_n<T, n, C>(images, infinite, w, h, levels, 1, reuse_inputs);
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i) {
          ASSERT_FALSE(std::isnan(want[i])) << "the fixture is not supposed to produce NaN, element " << i;
          ASSERT_TRUE(same_bits(got[i], want[i]))
              << "pixel " << i / C << " channel " << i % C << ": got " << got[i] << ", want " << want[i];
        }
      }
    }
  }
}

// An image has no say where the mask gives it no weight at any pyramid level: filling it with NaN
// there must leave every output bit where it was. That is what lets the kernels skip reading it,
// and a NaN is the value that shows if one of them multiplies it by zero instead. Each image is
// poisoned right through the seams it takes no part in, where the weight is split between others.
template <typename T, int C>
void check_unweighted_image_has_no_say_n() {
  constexpr int n = 4, w = 224, h = 24;
  constexpr std::array<int, n + 1> edges = {0, 53, 107, 163, w};
  // No pyramid here reads an image further than this from where it last has weight: the coarsest
  // of four levels has 8-pixel cells and the upsample reaches one cell further.
  constexpr int margin = 32;
  const float nan = std::numeric_limits<float>::quiet_NaN();

  std::vector<std::vector<float>> clean(n), poisoned(n);
  for (int image = 0; image < n; ++image) {
    clean[image] = make_batch_slice(w, h, C, 3 + 5 * image);
    poisoned[image] = clean[image];
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const bool unweighted =
            (image > 0 && x < edges[image] - margin) || (image < n - 1 && x >= edges[image + 1] + margin);
        if (!unweighted)
          continue;
        for (int c = 0; c < 3; ++c)
          poisoned[image][(static_cast<size_t>(y) * w + x) * C + c] = nan;
      }
    }
  }
  // The feathered ramps are 16 pixels wide, which keeps them inside the margin.
  std::vector<float> hard(static_cast<size_t>(w) * h * n), feathered(hard.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = (static_cast<size_t>(y) * w + x) * n;
      for (int image = 0; image < n; ++image) {
        hard[i + image] = (x >= edges[image] && x < edges[image + 1]) ? 1.0f : 0.0f;
        // Up across the image's left seam, down across its right one.
        const float rise = image == 0 ? 1.0f : std::clamp((x - (edges[image] - 8)) / 16.0f, 0.0f, 1.0f);
        const float fall = image == n - 1 ? 1.0f : std::clamp((edges[image + 1] + 8 - x) / 16.0f, 0.0f, 1.0f);
        feathered[i + image] = std::min(rise, fall);
      }
    }
  }

  for (int levels : {1, 4}) {
    for (bool reuse_inputs : {false, true}) {
      for (const std::vector<float>* mask : {&hard, &feathered}) {
        SCOPED_TRACE(
            "channels=" + std::to_string(C) + " levels=" + std::to_string(levels) +
            " reuse_inputs=" + std::to_string(reuse_inputs) + (mask == &hard ? " hard" : " feathered"));
        const std::vector<float> want = run_blend_n<T, n, C>(clean, *mask, w, h, levels, 1, reuse_inputs);
        const std::vector<float> got = run_blend_n<T, n, C>(poisoned, *mask, w, h, levels, 1, reuse_inputs);
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i) {
          ASSERT_FALSE(std::isnan(want[i])) << "the fixture is not supposed to produce NaN, element " << i;
          ASSERT_TRUE(same_bits(got[i], want[i]))
              << "pixel (" << (i / C) % w << "," << (i / C) / w << ") channel " << i % C << ": " << got[i]
              << " with the unweighted images poisoned, " << want[i] << " without";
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
//
// `contextless` takes cudaBatchedLaplacianBlendN() instead of a context. With three images the
// last one has the weight of the fourth as well, and the holes that are only in the fourth are
// not there.
template <typename T, int n>
void check_constant_colour_survives_holes_n(bool contextless) {
  constexpr int w = 432, h = 52, channels = 4;
  static_assert(n == 3 || n == 4, "the holes below are placed for three or four images");
  constexpr std::array<int, 4> kEdges = {0, 83, 213, 339};
  std::array<int, n + 1> edges;
  std::copy_n(kEdges.begin(), n, edges.begin());
  edges[n] = w;
  constexpr float kColour[3] = {40.0f, 80.0f, 120.0f};
  struct Hole {
    int x0, y0, x1, y1;
    unsigned images; // bit i: image i is transparent here
  };
  constexpr Hole kHoles[] = {
      {9, 7, 27, 25, 0b0001}, // image 0, where it has all the weight
      {30, 28, 43, 45, 0b1111}, // every image: nothing covers this. Even left and top edges.
      {131, 11, 149, 33, 0b0010}, // image 1, where it has all the weight
      {151, 35, 169, 49, 0b1101}, // the other three, where they have none
      {251, 9, 269, 31, 0b0100}, // image 2, where it has all the weight
      {381, 9, 399, 31, 0b1000}, // image 3, where it has all the weight
      {401, 33, 419, 47, 0b1110}, // image 3 where it has all the weight, and two more with it
  };
  const auto in_hole = [&](int image, int x, int y) {
    for (const Hole& hole : kHoles) {
      if ((hole.images >> image & 1u) && x >= hole.x0 && x < hole.x1 && y >= hole.y0 && y < hole.y1)
        return true;
    }
    return false;
  };
  const auto covered = [&](int x, int y) {
    for (int image = 0; image < n; ++image) {
      if (!in_hole(image, x, y))
        return true;
    }
    return false;
  };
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

  std::vector<std::vector<float>> images(n);
  std::vector<float> mask(static_cast<size_t>(w) * h * n);
  for (int image = 0; image < n; ++image) {
    images[image].resize(static_cast<size_t>(w) * h * channels);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        float* pixel = &images[image][(static_cast<size_t>(y) * w + x) * channels];
        const bool hole = in_hole(image, x, y);
        // A transparent pixel holds another colour, which must not show anywhere.
        for (int c = 0; c < 3; ++c)
          pixel[c] = hole ? 200.0f : kColour[c];
        pixel[3] = hole ? 0.0f : 255.0f;
        mask[(static_cast<size_t>(y) * w + x) * n + image] = (x >= edges[image] && x < edges[image + 1]) ? 1.0f : 0.0f;
      }
    }
  }

  const auto expect_colour = [&](const std::vector<float>& out, int levels) {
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
  };
  for (int levels : {1, 2, 4}) {
    if (contextless) {
      SCOPED_TRACE("contextless levels=" + std::to_string(levels));
      expect_colour(run_blend_n_contextless<T, n, channels>(images, mask, w, h, levels, 1), levels);
      continue;
    }
    for (bool reuse_inputs : {false, true}) {
      SCOPED_TRACE("levels=" + std::to_string(levels) + " reuse_inputs=" + std::to_string(reuse_inputs));
      expect_colour(run_blend_n<T, n, channels>(images, mask, w, h, levels, 1, reuse_inputs), levels);
    }
  }
}

} // namespace

// What these expect is the rule the CUDA kernels follow for an image the mask gives no weight and
// for a transparent one. The Vulkan backend's CPU-side blend multiplies every image by its weight
// and pools alpha, so they are not its tests.
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlendNAlphaTest, LoneWeightIsThatImageWhateverItsSize) {
  check_lone_weight_is_that_image_n<float, 2, 4>();
  check_lone_weight_is_that_image_n<float, 3, 3>();
  check_lone_weight_is_that_image_n<float, 4, 4>();
}
TEST(CudaBlendNAlphaTest, LoneWeightIsThatImageWhateverItsSizeHalf) {
  check_lone_weight_is_that_image_n<__half, 2, 4>();
  check_lone_weight_is_that_image_n<__half, 3, 3>();
  check_lone_weight_is_that_image_n<__half, 4, 4>();
}
TEST(CudaBlendNAlphaTest, LoneInfiniteWeightIsAWeightOfOneAtEveryLevel) {
  check_lone_infinite_weight_is_a_weight_of_one_n<float, 3>();
  check_lone_infinite_weight_is_a_weight_of_one_n<float, 4>();
}
TEST(CudaBlendNAlphaTest, LoneInfiniteWeightIsAWeightOfOneAtEveryLevelHalf) {
  check_lone_infinite_weight_is_a_weight_of_one_n<__half, 3>();
  check_lone_infinite_weight_is_a_weight_of_one_n<__half, 4>();
}
TEST(CudaBlendNWeightTest, UnweightedImageHasNoSay) {
  check_unweighted_image_has_no_say_n<float, 3>();
  check_unweighted_image_has_no_say_n<float, 4>();
}
TEST(CudaBlendNWeightTest, UnweightedImageHasNoSayHalf) {
  check_unweighted_image_has_no_say_n<__half, 3>();
  check_unweighted_image_has_no_say_n<__half, 4>();
}
TEST(CudaBlendNAlphaTest, ConstantColourSurvivesHolesAtEveryLevel) {
  check_constant_colour_survives_holes_n<float, 4>(/*contextless=*/false);
}
TEST(CudaBlendNAlphaTest, ConstantColourSurvivesHolesAtEveryLevelHalf) {
  check_constant_colour_survives_holes_n<__half, 4>(/*contextless=*/false);
}
// In float the contextless entry point is instantiated for three images only.
TEST(CudaBlendNAlphaTest, ContextlessConstantColourSurvivesHolesAtEveryLevel) {
  check_constant_colour_survives_holes_n<float, 3>(/*contextless=*/true);
}
TEST(CudaBlendNAlphaTest, ContextlessConstantColourSurvivesHolesAtEveryLevelHalf) {
  check_constant_colour_survives_holes_n<__half, 3>(/*contextless=*/true);
  check_constant_colour_survives_holes_n<__half, 4>(/*contextless=*/true);
}
#endif
