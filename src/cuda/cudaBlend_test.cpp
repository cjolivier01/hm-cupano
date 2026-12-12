#include <cupano/gpu/gpu_runtime.h>
#include <gtest/gtest.h>
#include <cstring>

#include "cudaBlend.h"

#include <algorithm>
#include <array>
#include <cmath>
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

namespace {

std::vector<__half> to_half(const std::vector<float>& values) {
  std::vector<__half> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = __float2half(values[i]);
  }
  return out;
}

} // namespace

TEST(CudaBlendSmallTest, HalfRgbaAlphaZeroSkipsContribution) {
  constexpr int width = 1;
  constexpr int height = 1;
  constexpr int channels = 4;
  constexpr int batch_size = 1;
  constexpr int num_levels = 1;
  constexpr int pixel_count = width * height * channels * batch_size;

  std::vector<__half> h_image1 = to_half({10.0f, 20.0f, 30.0f, 0.0f});
  std::vector<__half> h_image2 = to_half({100.0f, 110.0f, 120.0f, 255.0f});
  std::vector<__half> h_mask = to_half({0.9f});
  std::vector<__half> h_output(pixel_count, __float2half(0.0f));

  __half* d_image1 = nullptr;
  __half* d_image2 = nullptr;
  __half* d_mask = nullptr;
  __half* d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_image1, h_image1.size() * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_image2, h_image2.size() * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_output, h_output.size() * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(d_image1, h_image1.data(), h_image1.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_image2, h_image2.data(), h_image2.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_output, 0, h_output.size() * sizeof(__half)));

  CudaBatchLaplacianBlendContext<__half> ctx(width, height, num_levels, batch_size);
  ASSERT_EQ(
      (cudaBatchedLaplacianBlendWithContext<__half, float>(
          d_image1, d_image2, d_mask, d_output, ctx, channels, cudaStream_t{})),
      cudaSuccess);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(__half), cudaMemcpyDeviceToHost));

  const std::vector<float> expected{100.0f, 110.0f, 120.0f, 255.0f};
  for (int c = 0; c < channels; ++c) {
    EXPECT_NEAR(__half2float(h_output[c]), expected[c], 0.01f) << "Channel " << c << " mismatch.";
  }

  cudaFree(d_image1);
  cudaFree(d_image2);
  cudaFree(d_mask);
  cudaFree(d_output);
}

TEST(CudaBlendSmallTest, DisabledMaskPyramidCacheTracksInPlaceUpdates) {
  constexpr int width = 4;
  constexpr int height = 4;
  constexpr int channels = 3;
  constexpr int batch_size = 1;
  constexpr int num_levels = 2;
  constexpr int image_value_count = width * height * channels * batch_size;
  constexpr int mask_value_count = width * height;

  const std::vector<float> h_image1(image_value_count, 10.0f);
  const std::vector<float> h_image2(image_value_count, 100.0f);
  std::vector<float> h_mask(mask_value_count, 1.0f);
  std::vector<float> h_output(image_value_count, 0.0f);

  float* d_image1 = nullptr;
  float* d_image2 = nullptr;
  float* d_mask = nullptr;
  float* d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_image1, h_image1.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_image2, h_image2.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_output, h_output.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_image1, h_image1.data(), h_image1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_image2, h_image2.data(), h_image2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));

  {
    CudaBatchLaplacianBlendContext<float> ctx(width, height, num_levels, batch_size);
    ASSERT_EQ(
        (cudaBatchedLaplacianBlendWithContext<float, float>(
            d_image1, d_image2, d_mask, d_output, ctx, channels, cudaStream_t{})),
        cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : h_output) {
      EXPECT_NEAR(value, 10.0f, 1e-5f);
    }

    std::fill(h_mask.begin(), h_mask.end(), 0.0f);
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice));
    ASSERT_EQ(
        (cudaBatchedLaplacianBlendWithContext<float, float>(
            d_image1,
            d_image2,
            d_mask,
            d_output,
            ctx,
            channels,
            cudaStream_t{},
            /*cacheMaskPyramid=*/false)),
        cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : h_output) {
      EXPECT_NEAR(value, 100.0f, 1e-5f);
    }
  }

  cudaFree(d_image1);
  cudaFree(d_image2);
  cudaFree(d_mask);
  cudaFree(d_output);
}

namespace {
// Bytes a compact workspace saves by aliasing the reconstruction onto the Gaussian pyramid.
// That is nearly all of what it saves now: a standard workspace no longer allocates the
// Laplacian pyramids or the blended levels above the deepest one either, because the fused
// kernels never write them. The ratio between the two is therefore much closer than it was.
template <typename Context>
size_t reconstruction_pyramid_bytes(const Context& context, int channels, int batch, size_t element_size) {
  size_t bytes = 0;
  for (int level = 1; level < context.numLevels; ++level) {
    bytes += static_cast<size_t>(context.widths[level]) * context.heights[level] * channels * batch * element_size;
  }
  return bytes;
}

template <typename T>
void check_compact_workspace() {
  for (int channels : {3, 4}) {
    for (int levels : {1, 6}) {
      constexpr int w = 65, h = 49, batch = 2;
      const size_t values = w * h * batch * channels;
      const size_t bytes = values * sizeof(T);
      std::vector<T> left(values), right(values), mask(w * h), reference(values), compact(values);
      T *d_left = nullptr, *d_right = nullptr, *d_mask = nullptr, *d_reference = nullptr, *d_compact = nullptr,
        *d_alternate = nullptr;
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));
      CUDA_CHECK(cudaMalloc(&d_left, bytes));
      CUDA_CHECK(cudaMalloc(&d_right, bytes));
      CUDA_CHECK(cudaMalloc(&d_mask, mask.size() * sizeof(T)));
      CUDA_CHECK(cudaMalloc(&d_reference, bytes));
      CUDA_CHECK(cudaMalloc(&d_compact, bytes));
      CUDA_CHECK(cudaMalloc(&d_alternate, bytes));
      {
        CudaBatchLaplacianBlendContext<T> normal(w, h, levels, batch);
        CudaBatchLaplacianBlendContext<T> lean(w, h, levels, batch, true);
        for (int frame = 0; frame < 4; ++frame) {
          for (size_t i = 0; i < values; ++i) {
            left[i] = static_cast<T>(float((i * 17 + frame * 41) % 1024) / 4.0f);
            right[i] = static_cast<T>(float((i * 31 + frame * 57) % 1024) / 4.0f);
            if (channels == 4 && i % 4 == 3) {
              left[i] = static_cast<T>(float((i + frame) % 5 ? 255 : 0));
              right[i] = static_cast<T>(float((i + frame) % 7 ? 255 : 0));
            }
          }
          for (size_t i = 0; i < mask.size(); ++i)
            mask[i] = static_cast<T>(float((i + frame * 11) % 101) / 100.0f);
          CUDA_CHECK(cudaMemcpyAsync(d_left, left.data(), bytes, cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_right, right.data(), bytes, cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
          ASSERT_EQ(
              (cudaBatchedLaplacianBlendWithContext<T, float>(
                  d_left, d_right, d_mask, d_reference, normal, channels, stream, false)),
              cudaSuccess);
          ASSERT_EQ(
              (cudaBatchedLaplacianBlendWithContext<T, float>(
                  d_left,
                  d_right,
                  d_mask,
                  frame % 3 == 0 ? d_left : (frame % 3 == 1 ? d_compact : d_alternate),
                  lean,
                  channels,
                  stream,
                  false)),
              cudaSuccess);
          CUDA_CHECK(cudaMemcpyAsync(reference.data(), d_reference, bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(
              compact.data(),
              frame % 3 == 0 ? d_left : (frame % 3 == 1 ? d_compact : d_alternate),
              bytes,
              cudaMemcpyDeviceToHost,
              stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          ASSERT_EQ(std::memcmp(reference.data(), compact.data(), bytes), 0)
              << "channels=" << channels << " levels=" << levels << " frame=" << frame;
          ASSERT_LT(lean.allocation_size, normal.allocation_size);
          ASSERT_GE(
              normal.allocation_size - lean.allocation_size,
              reconstruction_pyramid_bytes(normal, channels, batch, sizeof(T)));
        }
      }
      CUDA_CHECK(cudaFree(d_left));
      CUDA_CHECK(cudaFree(d_right));
      CUDA_CHECK(cudaFree(d_mask));
      CUDA_CHECK(cudaFree(d_reference));
      CUDA_CHECK(cudaFree(d_compact));
      CUDA_CHECK(cudaFree(d_alternate));
      CUDA_CHECK(cudaStreamDestroy(stream));
    }
  }
}
} // namespace
TEST(CudaBlendSmallTest, CompactWorkspaceIsBitExactFloat) {
  check_compact_workspace<float>();
}
TEST(CudaBlendSmallTest, CompactWorkspaceIsBitExactHalf) {
  check_compact_workspace<__half>();
}

#include <type_traits>
#include "cupano/cuda/cudaBlend3.h"
#include "cupano/cuda/cudaBlendN.h"

namespace {
template <typename T, int N, bool three>
void check_multi_compact_workspace() {
  for (int channels : {3, 4}) {
    for (int levels : {1, 5}) {
      constexpr int w = 65, h = 49, batch = 2;
      const size_t values = w * h * batch * channels, bytes = values * sizeof(T);
      std::array<std::vector<T>, N> host;
      std::array<T*, N> device{};
      std::vector<const T*> pointers(N);
      std::vector<T> mask(w * h * N), reference(values), compact(values);
      T *d_mask = nullptr, *d_reference = nullptr, *d_compact = nullptr, *d_alternate = nullptr;
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));
      for (int i = 0; i < N; ++i) {
        host[i].resize(values);
        CUDA_CHECK(cudaMalloc(&device[i], bytes));
        pointers[i] = device[i];
      }
      CUDA_CHECK(cudaMalloc(&d_mask, mask.size() * sizeof(T)));
      CUDA_CHECK(cudaMalloc(&d_reference, bytes));
      CUDA_CHECK(cudaMalloc(&d_compact, bytes));
      CUDA_CHECK(cudaMalloc(&d_alternate, bytes));
      {
        using Context =
            std::conditional_t<three, CudaBatchLaplacianBlendContext3<T>, CudaBatchLaplacianBlendContextN<T, N>>;
        Context normal(w, h, levels, batch), lean(w, h, levels, batch, true);
        auto blend = [&](Context& ctx, T* output) {
          if constexpr (three) {
            return cudaBatchedLaplacianBlendWithContext3<T, float>(
                pointers[0], pointers[1], pointers[2], d_mask, output, ctx, channels, stream, false);
          } else {
            if (channels == 3)
              return cudaBatchedLaplacianBlendWithContextN<T, float, N, 3>(
                  pointers, d_mask, output, ctx, stream, false);
            return cudaBatchedLaplacianBlendWithContextN<T, float, N, 4>(pointers, d_mask, output, ctx, stream, false);
          }
        };
        for (int frame = 0; frame < 4; ++frame) {
          for (int camera = 0; camera < N; ++camera) {
            for (size_t i = 0; i < values; ++i) {
              host[camera][i] = static_cast<T>(float((i * 17 + camera * 131 + frame * 41) % 1024) / 4.0f);
              if (channels == 4 && i % 4 == 3)
                host[camera][i] = static_cast<T>(float((i + camera + frame) % 5 ? 255 : 0));
            }
            CUDA_CHECK(cudaMemcpyAsync(device[camera], host[camera].data(), bytes, cudaMemcpyHostToDevice, stream));
          }
          for (size_t i = 0; i < mask.size(); ++i)
            mask[i] = static_cast<T>(float((i + frame * 11) % 101) / 100.0f);
          CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
          if constexpr (!three) {
            if (frame)
              std::rotate(pointers.begin(), pointers.begin() + 1, pointers.end());
          }
          T* output = frame % 2 ? const_cast<T*>(pointers[0]) : d_compact;
          ASSERT_EQ(blend(normal, d_reference), cudaSuccess);
          ASSERT_EQ(blend(lean, output), cudaSuccess);
          CUDA_CHECK(cudaMemcpyAsync(reference.data(), d_reference, bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(compact.data(), output, bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          ASSERT_EQ(std::memcmp(reference.data(), compact.data(), bytes), 0)
              << "channels=" << channels << " levels=" << levels << " frame=" << frame;
          ASSERT_LT(lean.allocation_size, normal.allocation_size);
          ASSERT_GE(
              normal.allocation_size - lean.allocation_size,
              reconstruction_pyramid_bytes(normal, channels, batch, sizeof(T)));
        }
      }
      for (T* p : device)
        CUDA_CHECK(cudaFree(p));
      CUDA_CHECK(cudaFree(d_mask));
      CUDA_CHECK(cudaFree(d_reference));
      CUDA_CHECK(cudaFree(d_compact));
      CUDA_CHECK(cudaFree(d_alternate));
      CUDA_CHECK(cudaStreamDestroy(stream));
    }
  }
}
} // namespace
TEST(CudaBlendSmallTest, ThreeCompactWorkspaceIsBitExactFloat) {
  check_multi_compact_workspace<float, 3, true>();
}
TEST(CudaBlendSmallTest, ThreeCompactWorkspaceIsBitExactHalf) {
  check_multi_compact_workspace<__half, 3, true>();
}
TEST(CudaBlendSmallTest, NCompactWorkspaceIsBitExactFloat) {
  check_multi_compact_workspace<float, 5, false>();
}
TEST(CudaBlendSmallTest, NCompactWorkspaceIsBitExactHalf) {
  check_multi_compact_workspace<__half, 5, false>();
}

namespace {
template <typename T>
void check_partial_tiles() {
  for (const auto size : {std::pair<int, int>{1, 1}, {31, 3}, {33, 5}, {65, 9}}) {
    const int width = size.first, height = size.second, batch = 2;
    for (int channels : {3, 4}) {
      const size_t pixels = static_cast<size_t>(width) * height;
      std::vector<T> input(pixels * channels * batch), output(input.size());
      for (int b = 0; b < batch; ++b) {
        for (size_t pixel = 0; pixel < pixels; ++pixel) {
          for (int c = 0; c < channels; ++c)
            input[(b * pixels + pixel) * channels + c] = T(c == 3 ? 255.0f : 7.0f + 8 * b + c);
        }
      }
      std::vector<T> mask_two(pixels, T(1.0f)), mask_three(pixels * 3, T(0.0f));
      for (size_t pixel = 0; pixel < pixels; ++pixel)
        mask_three[pixel * 3] = T(1.0f);

      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));
      T *images[3], *mask, *result;
      const size_t bytes = input.size() * sizeof(T);
      for (auto& image : images)
        CUDA_CHECK(cudaMalloc(&image, bytes));
      CUDA_CHECK(cudaMalloc(&mask, mask_three.size() * sizeof(T)));
      CUDA_CHECK(cudaMalloc(&result, bytes));
      for (int variant : {2, 3, 4}) {
        for (bool compact : {false, true}) {
          for (int levels : {1, 3}) {
            SCOPED_TRACE(
                ::testing::Message() << width << "x" << height << " channels=" << channels << " variant=" << variant
                                     << " compact=" << compact << " levels=" << levels);
            for (auto image : images)
              CUDA_CHECK(cudaMemcpyAsync(image, input.data(), bytes, cudaMemcpyHostToDevice, stream));
            const auto& weights = variant == 2 ? mask_two : mask_three;
            CUDA_CHECK(
                cudaMemcpyAsync(mask, weights.data(), weights.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
            // Unwritten edge pixels must fail even if both workspace modes use
            // the same incorrect launch grid.
            CUDA_CHECK(cudaMemsetAsync(result, 0xcd, bytes, stream));
            if (variant == 2) {
              CudaBatchLaplacianBlendContext<T> context(width, height, levels, batch, compact);
              CUDA_CHECK((cudaBatchedLaplacianBlendWithContext<T, float>(
                  images[0], images[1], mask, result, context, channels, stream)));
            } else if (variant == 3) {
              CudaBatchLaplacianBlendContext3<T> context(width, height, levels, batch, compact);
              CUDA_CHECK((cudaBatchedLaplacianBlendWithContext3<T, float>(
                  images[0], images[1], images[2], mask, result, context, channels, stream)));
            } else {
              CudaBatchLaplacianBlendContextN<T, 3> context(width, height, levels, batch, compact);
              const std::vector<const T*> pointers{images[0], images[1], images[2]};
              if (channels == 4) {
                CUDA_CHECK(
                    (cudaBatchedLaplacianBlendWithContextN<T, float, 3, 4>(pointers, mask, result, context, stream)));
              } else {
                CUDA_CHECK(
                    (cudaBatchedLaplacianBlendWithContextN<T, float, 3, 3>(pointers, mask, result, context, stream)));
              }
            }
            CUDA_CHECK(cudaMemcpyAsync(output.data(), result, bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            EXPECT_EQ(std::memcmp(input.data(), output.data(), bytes), 0);
          }
        }
      }
      for (auto image : images)
        CUDA_CHECK(cudaFree(image));
      CUDA_CHECK(cudaFree(mask));
      CUDA_CHECK(cudaFree(result));
      CUDA_CHECK(cudaStreamDestroy(stream));
    }
  }
}
} // namespace

TEST(CudaBlendSmallTest, PartialTilesPreserveEveryFloatPixel) {
  check_partial_tiles<float>();
}

TEST(CudaBlendSmallTest, PartialTilesPreserveEveryHalfPixel) {
  check_partial_tiles<__half>();
}

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlendLifetime, ContextCleanupAfterCallerStreamDestruction) {
  constexpr int W = 65, H = 33;
  const std::vector<float> input(W * H * 3, 7.0f);
  const std::vector<float> mask(W * H * 3, 1.0f / 3.0f);
  float *d_input, *d_mask, *d_output;
  CUDA_CHECK(cudaMalloc(&d_input, input.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mask, mask.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_output, input.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice));

  // Variant 4 is cudaMaterializeLaplacianPyramids(), which allocates context-owned buffers and
  // launches on the caller's stream like the blenders do, and so owes the same completion event.
  for (int variant = 0; variant < 5; ++variant) {
    std::vector<float> reference;
    for (bool wait_before_destroy : {true, false}) {
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      {
        CudaBatchLaplacianBlendContext<float> two(W, H, 3, 1);
        CudaBatchLaplacianBlendContext3<float> three(W, H, 3, 1);
        CudaBatchLaplacianBlendContextN<float, 3> many(W, H, 3, 1);
        if (variant == 0) {
          CUDA_CHECK(
              (cudaBatchedLaplacianBlendWithContext<float, float>(d_input, d_input, d_mask, d_output, two, 3, stream)));
        } else if (variant == 1) {
          CUDA_CHECK((cudaBatchedLaplacianBlendWithContext3<float, float>(
              d_input, d_input, d_input, d_mask, d_output, three, 3, stream)));
        } else if (variant == 2) {
          CUDA_CHECK((cudaBatchedLaplacianBlendWithContextN<float, float, 3, 3>(
              {d_input, d_input, d_input}, d_mask, d_output, many, stream)));
        } else if (variant == 3) {
          CUDA_CHECK((cudaBatchedLaplacianBlendOptimized3<float, float>(
              d_input, d_input, d_input, d_mask, d_output, three, 3, stream)));
        } else {
          CUDA_CHECK(
              (cudaBatchedLaplacianBlendWithContext<float, float>(d_input, d_input, d_mask, d_output, two, 3, stream)));
          // Allocates and launches again, on the same stream, after the blend already recorded
          // the context's event. Without its own record the destructor's frees are ordered
          // against the blend, not against this, and the stream is gone before they run.
          CUDA_CHECK((cudaMaterializeLaplacianPyramids<float, float>(two, 3, stream)));
        }
        // Destroying a stream does not wait for its kernels. The contexts must
        // retain a dependency on that work without accessing the destroyed handle.
        if (wait_before_destroy)
          CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamDestroy(stream));
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> output(input.size());
      CUDA_CHECK(cudaMemcpy(output.data(), d_output, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
      if (wait_before_destroy) {
        reference = output;
      } else {
        EXPECT_EQ(output, reference) << "variant=" << variant;
      }
      if (variant != 3) {
        for (float value : output)
          ASSERT_NEAR(value, 7.0f, 1e-4f) << "variant=" << variant;
      }
    }
  }
  CUDA_CHECK(cudaFree(d_input));
  CUDA_CHECK(cudaFree(d_mask));
  CUDA_CHECK(cudaFree(d_output));
}
#endif

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlendOptimized3, MultiBlockPyramidsMatchCpuReference) {
  for (int channels : {3, 4}) {
    for (const auto size : {std::pair<int, int>{64, 32}, {65, 33}, {257, 65}}) {
      const int width = size.first, height = size.second, batch = 2, levels = 4;
      const size_t count = static_cast<size_t>(width) * height * channels * batch;
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      {
        CudaBatchLaplacianBlendContext3<float> context(width, height, levels, batch);
        float *images[3], *mask, *output;
        for (auto& image : images)
          CUDA_CHECK(cudaMallocAsync(&image, count * sizeof(float), stream));
        CUDA_CHECK(cudaMallocAsync(&mask, static_cast<size_t>(width) * height * 3 * sizeof(float), stream));
        CUDA_CHECK(cudaMallocAsync(&output, count * sizeof(float), stream));
        std::vector<float> host_mask(width * height * 3, 1.0f / 3.0f);
        CUDA_CHECK(
            cudaMemcpyAsync(mask, host_mask.data(), host_mask.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        std::array<std::vector<float>, 3> host;
        for (int frame = 0; frame < 3; ++frame) {
          for (int camera = 0; camera < 3; ++camera) {
            host[camera].resize(count);
            for (size_t i = 0; i < count; ++i)
              host[camera][i] = 20.0f + static_cast<float>((i * 13 + camera * 17 + frame * 19) % 101);
            CUDA_CHECK(cudaMemcpyAsync(
                images[camera], host[camera].data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
          }
          if (frame) {
            // Expose reads of a neighboring block's unwritten next-level data,
            // rather than letting an allocation retain plausible values.
            for (int level = 1; level < context.numLevels; ++level) {
              const size_t bytes = static_cast<size_t>(context.widths[level]) * context.heights[level] * channels *
                  batch * sizeof(float);
              for (float* ptr : {context.d_gauss1[level], context.d_gauss2[level], context.d_gauss3[level]})
                CUDA_CHECK(cudaMemsetAsync(ptr, 0xff, bytes, stream));
            }
          }
          CUDA_CHECK((cudaBatchedLaplacianBlendOptimized3<float, float>(
              images[0], images[1], images[2], mask, output, context, channels, stream)));
          CUDA_CHECK(cudaStreamSynchronize(stream));

          const std::array<const std::vector<float*>*, 3> gauss = {
              &context.d_gauss1, &context.d_gauss2, &context.d_gauss3};
          const std::array<const std::vector<float*>*, 3> lap = {&context.d_lap1, &context.d_lap2, &context.d_lap3};
          for (int camera = 0; camera < 3; ++camera) {
            std::vector<float> current = host[camera];
            for (int level = 0; level < context.numLevels - 1; ++level) {
              const int w = context.widths[level], h = context.heights[level];
              const int nw = context.widths[level + 1], nh = context.heights[level + 1];
              std::vector<float> next(static_cast<size_t>(nw) * nh * channels * batch);
              for (int b = 0; b < batch; ++b) {
                for (int y = 0; y < nh; ++y) {
                  for (int x = 0; x < nw; ++x) {
                    for (int c = 0; c < channels; ++c) {
                      float sum = 0;
                      int samples = 0;
                      for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                          if (2 * x + dx < w && 2 * y + dy < h) {
                            sum += current[((b * h + 2 * y + dy) * w + 2 * x + dx) * channels + c];
                            ++samples;
                          }
                        }
                      }
                      next[((b * nh + y) * nw + x) * channels + c] = sum / samples;
                    }
                  }
                }
              }
              std::vector<float> actual_next(next.size()), actual_lap(current.size());
              CUDA_CHECK(cudaMemcpyAsync(
                  actual_next.data(),
                  (*gauss[camera])[level + 1],
                  next.size() * sizeof(float),
                  cudaMemcpyDeviceToHost,
                  stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              CUDA_CHECK(cudaMemcpyAsync(
                  actual_lap.data(),
                  (*lap[camera])[level],
                  current.size() * sizeof(float),
                  cudaMemcpyDeviceToHost,
                  stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              ASSERT_EQ(actual_next, next);
              for (int b = 0; b < batch; ++b) {
                for (int y = 0; y < h; ++y) {
                  for (int x = 0; x < w; ++x) {
                    const int x0 = x / 2, x1 = std::min(x0 + 1, nw - 1);
                    const int y0 = y / 2, y1 = std::min(y0 + 1, nh - 1);
                    const float dx = (x % 2) * 0.5f, dy = (y % 2) * 0.5f;
                    for (int c = 0; c < channels; ++c) {
                      auto value = [&](int xx, int yy) { return next[((b * nh + yy) * nw + xx) * channels + c]; };
                      const float up = (1 - dx) * (1 - dy) * value(x0, y0) + dx * (1 - dy) * value(x1, y0) +
                          (1 - dx) * dy * value(x0, y1) + dx * dy * value(x1, y1);
                      const size_t i = ((b * h + y) * w + x) * channels + c;
                      ASSERT_NEAR(actual_lap[i], current[i] - up, 1e-4f)
                          << "size=" << width << 'x' << height << " channels=" << channels << " frame=" << frame
                          << " camera=" << camera << " level=" << level << " batch=" << b << " pixel=" << x << ',' << y;
                    }
                  }
                }
              }
              current = std::move(next);
            }
          }
        }
        for (auto image : images)
          CUDA_CHECK(cudaFreeAsync(image, stream));
        CUDA_CHECK(cudaFreeAsync(mask, stream));
        CUDA_CHECK(cudaFreeAsync(output, stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaStreamDestroy(stream));
    }
  }
}
#endif

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlendOptimized3, BytePyramidsDoNotReadPoisonedNeighbors) {
  constexpr int width = 65, height = 33, batch = 2, levels = 4;
  for (int channels : {3, 4}) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
      CudaBatchLaplacianBlendContext3<unsigned char> context(width, height, levels, batch);
      const size_t count = static_cast<size_t>(width) * height * channels * batch;
      unsigned char *images[3], *mask, *output;
      std::array<std::vector<unsigned char>, 3> host;
      for (int camera = 0; camera < 3; ++camera) {
        host[camera].resize(count);
        for (int b = 0; b < batch; ++b)
          std::fill_n(host[camera].begin() + b * count / batch, count / batch, 20 + camera * 15 + b * 25);
        CUDA_CHECK(cudaMallocAsync(&images[camera], count, stream));
        CUDA_CHECK(cudaMemcpyAsync(images[camera], host[camera].data(), count, cudaMemcpyHostToDevice, stream));
      }
      std::vector<unsigned char> host_mask(width * height * 3, 0);
      for (size_t i = 0; i < host_mask.size(); i += 3)
        host_mask[i] = 1;
      CUDA_CHECK(cudaMallocAsync(&mask, host_mask.size(), stream));
      CUDA_CHECK(cudaMemcpyAsync(mask, host_mask.data(), host_mask.size(), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMallocAsync(&output, count, stream));
      const std::array<const std::vector<unsigned char*>*, 3> gauss = {
          &context.d_gauss1, &context.d_gauss2, &context.d_gauss3};
      const std::array<const std::vector<unsigned char*>*, 3> lap = {&context.d_lap1, &context.d_lap2, &context.d_lap3};
      for (int frame = 0; frame < 2; ++frame) {
        if (frame) {
          for (int camera = 0; camera < 3; ++camera) {
            for (int level = 1; level < levels; ++level) {
              const size_t bytes =
                  static_cast<size_t>(context.widths[level]) * context.heights[level] * channels * batch;
              CUDA_CHECK(cudaMemsetAsync((*gauss[camera])[level], 0xff, bytes, stream));
            }
          }
        }
        CUDA_CHECK((cudaBatchedLaplacianBlendOptimized3<unsigned char, float>(
            images[0], images[1], images[2], mask, output, context, channels, stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int camera = 0; camera < 3; ++camera) {
          for (int level = 0; level < levels; ++level) {
            const size_t bytes = static_cast<size_t>(context.widths[level]) * context.heights[level] * channels * batch;
            std::vector<unsigned char> actual(bytes), expected(bytes);
            for (int b = 0; b < batch; ++b)
              std::fill_n(expected.begin() + b * bytes / batch, bytes / batch, 20 + camera * 15 + b * 25);
            CUDA_CHECK(cudaMemcpyAsync(actual.data(), (*gauss[camera])[level], bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ASSERT_EQ(actual, expected) << "camera=" << camera << " level=" << level;
            if (level < levels - 1) {
              CUDA_CHECK(cudaMemcpyAsync(actual.data(), (*lap[camera])[level], bytes, cudaMemcpyDeviceToHost, stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              ASSERT_EQ(actual, std::vector<unsigned char>(bytes, 0)) << "camera=" << camera << " level=" << level;
            }
          }
        }
      }
      for (auto image : images)
        CUDA_CHECK(cudaFreeAsync(image, stream));
      CUDA_CHECK(cudaFreeAsync(mask, stream));
      CUDA_CHECK(cudaFreeAsync(output, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
  }
}
#endif

namespace {

// Deterministic, per-slice-distinct test content. The slice index has to change the pixels or a
// kernel that ignored it would still produce the right answer.
std::vector<float> make_slice(int w, int h, int channels, int seed) {
  std::vector<float> v(static_cast<size_t>(w) * h * channels);
  for (size_t i = 0; i < v.size(); ++i) {
    const int c = static_cast<int>(i % channels);
    v[i] = (channels == 4 && c == 3) ? 255.0f : static_cast<float>((i * 37 + seed * 101) % 251);
  }
  return v;
}

float to_float(float v) {
  return v;
}
float to_float(__half v) {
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
template <typename T>
std::vector<float> run_blend_2(
    const std::vector<float>& img1,
    const std::vector<float>& img2,
    const std::vector<float>& mask,
    int w,
    int h,
    int channels,
    int levels,
    int batch,
    bool reuse_inputs) {
  const std::vector<T> h1 = narrow<T>(img1), h2 = narrow<T>(img2), hm = narrow<T>(mask);
  const size_t pixels = static_cast<size_t>(w) * h * channels * batch;
  T *d1 = nullptr, *d2 = nullptr, *dm = nullptr, *dout = nullptr;
  EXPECT_EQ(cudaMalloc(&d1, h1.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d2, h2.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dm, hm.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dout, pixels * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d1, h1.data(), h1.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d2, h2.data(), h2.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dm, hm.data(), hm.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemset(dout, 0, pixels * sizeof(T)), cudaSuccess);

  {
    CudaBatchLaplacianBlendContext<T> ctx(w, h, levels, batch, reuse_inputs);
    EXPECT_EQ(
        (cudaBatchedLaplacianBlendWithContext<T, float>(d1, d2, dm, dout, ctx, channels, cudaStream_t{})), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  std::vector<T> raw(pixels);
  EXPECT_EQ(cudaMemcpy(raw.data(), dout, pixels * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d1);
  cudaFree(d2);
  cudaFree(dm);
  cudaFree(dout);
  std::vector<float> out(pixels);
  for (size_t i = 0; i < pixels; ++i)
    out[i] = to_float(raw[i]);
  return out;
}

template <typename T>
void check_slices_are_independent() {
  constexpr int w = 20;
  constexpr int h = 14;

  // The weight varies along both axes. Period 7 is coprime with w = 20, so no two rows and no two
  // columns carry the same weights; a pattern driven by the linear index alone would repeat every
  // row and let a kernel that read the wrong row still pass.
  std::vector<float> mask(static_cast<size_t>(w) * h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      mask[static_cast<size_t>(y) * w + x] = static_cast<float>((x * 3 + y) % 7) / 6.0f;
    }
  }

  // Which channel counts reach the vectorized whole-pixel path depends on sizeof(T) * channels
  // being 4, 8 or 16: for float that is 1, 2 and 4 channels, for __half it is 2 and 4. Running
  // both types over all four counts covers every access width in both directions, plus the
  // per-scalar fallback, plus the alpha-aware arms at 4 channels.
  for (int channels : {1, 2, 3, 4}) {
    const std::vector<float> a1 = make_slice(w, h, channels, 1);
    const std::vector<float> a2 = make_slice(w, h, channels, 2);
    const std::vector<float> b1 = make_slice(w, h, channels, 3);
    const std::vector<float> b2 = make_slice(w, h, channels, 4);

    std::vector<float> batched1 = a1;
    batched1.insert(batched1.end(), b1.begin(), b1.end());
    std::vector<float> batched2 = a2;
    batched2.insert(batched2.end(), b2.begin(), b2.end());

    // A single-level pyramid skips the Gaussian, Laplacian and reconstruction launches entirely
    // and runs only the blend, so it indexes slices through a different set of kernels.
    for (int levels : {1, 3}) {
      for (bool reuse_inputs : {false, true}) {
        const std::vector<float> ref_a = run_blend_2<T>(a1, a2, mask, w, h, channels, levels, 1, reuse_inputs);
        const std::vector<float> ref_b = run_blend_2<T>(b1, b2, mask, w, h, channels, levels, 1, reuse_inputs);
        const std::vector<float> both =
            run_blend_2<T>(batched1, batched2, mask, w, h, channels, levels, 2, reuse_inputs);

        SCOPED_TRACE(
            "channels=" + std::to_string(channels) + " levels=" + std::to_string(levels) +
            " reuse_inputs=" + std::to_string(reuse_inputs));
        ASSERT_EQ(both.size(), ref_a.size() + ref_b.size());
        for (size_t i = 0; i < ref_a.size(); ++i) {
          ASSERT_EQ(both[i], ref_a[i]) << "slice 0 element " << i;
          ASSERT_EQ(both[ref_a.size() + i], ref_b[i]) << "slice 1 element " << i;
        }
      }
    }
  }
}

} // namespace

// Every pyramid kernel indexes its buffers by blockIdx.z, and nothing else in this suite runs with
// more than one slice. Blending two distinct slices together must give each slice exactly what it
// would have got on its own - bit for bit, since the arithmetic is identical either way.
TEST(CudaBlendBatchTest, SlicesAreIndependent) {
  check_slices_are_independent<float>();
}
TEST(CudaBlendBatchTest, SlicesAreIndependentHalf) {
  check_slices_are_independent<__half>();
}

// The two-camera twin of CudaBlend3AlphaTest.ZeroWeightNegativeContributorKeepsTheSignOfZero.
// BatchedBlendKernel is in the same position as BatchedBlendKernel3: its result is stored as it
// stands, never passing through reconstruct_pixel()'s +0.0-seeded sum, so substituting a zero
// pixel for a contributor the mask gave no weight would be visible in the sign of the result.
TEST(CudaBlendAlphaTest, ZeroWeightNegativeContributorKeepsTheSignOfZero) {
  constexpr int kWidth = 1;
  constexpr int kHeight = 1;
  constexpr int kChannels = 3;

  // Weight 0 on image 1, so its product is -0.0 rather than the +0.0 a skip would give, and the
  // surviving contributor is -0.0 too: -0.0 + -0.0 is -0.0, but +0.0 + -0.0 is +0.0.
  const std::vector<float> image1{-5.0f, -5.0f, -5.0f};
  const std::vector<float> image2{-0.0f, -0.0f, -0.0f};
  const std::vector<float> mask{0.0f};

  float *d1 = nullptr, *d2 = nullptr, *dmask = nullptr, *dout = nullptr;
  const size_t bytes = image1.size() * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d1, bytes));
  CUDA_CHECK(cudaMalloc(&d2, bytes));
  CUDA_CHECK(cudaMalloc(&dmask, mask.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, bytes));
  CUDA_CHECK(cudaMemcpy(d1, image1.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d2, image2.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dmask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice));

  CUDA_CHECK((cudaBatchedAlphaBlend<float, float>(
      d1, d2, dmask, dout, kWidth, kHeight, kChannels, /*batchSize=*/1, /*stream=*/0)));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> out(image1.size(), 1.0f);
  CUDA_CHECK(cudaMemcpy(out.data(), dout, bytes, cudaMemcpyDeviceToHost));
  for (int c = 0; c < kChannels; ++c) {
    EXPECT_EQ(out[c], 0.0f) << "channel " << c;
    EXPECT_TRUE(std::signbit(out[c])) << "channel " << c << " lost the negative zero";
  }

  CUDA_CHECK(cudaFree(d1));
  CUDA_CHECK(cudaFree(d2));
  CUDA_CHECK(cudaFree(dmask));
  CUDA_CHECK(cudaFree(dout));
}

// The pyramid launches dispatch on a channel count in [1, 4]. Anything else used to fall through
// DISPATCH_CHANNELS, launch nothing at all and still report success, so the caller got an
// untouched output buffer and an ok status. The rejection is only worth anything if a supported
// count still goes all the way through, so check that too.
TEST(CudaBlendSmallTest, RejectsUnsupportedChannelCounts) {
  constexpr int w = 8, h = 6, batch = 1, levels = 2, channels = 4;
  const size_t values = static_cast<size_t>(w) * h * batch * channels;
  // Opaque alpha, so the diagnostic build's PRINT_STRANGE_ALPHAS has nothing to say about this.
  std::vector<float> host(values, 1.0f), host_mask(static_cast<size_t>(w) * h, 0.5f), host_out(values, 0.0f);
  for (size_t i = channels - 1; i < values; i += channels)
    host[i] = 255.0f;
  float *d_image = nullptr, *d_mask = nullptr, *d_out = nullptr;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(cudaMalloc(&d_image, values * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mask, host_mask.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, values * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_image, host.data(), values * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mask, host_mask.data(), host_mask.size() * sizeof(float), cudaMemcpyHostToDevice));

  // Scoped so the context is destroyed while `stream` is still alive. Its buffers come from
  // cudaMallocAsync() on that stream, and outliving it is the case
  // CudaBlendLifetime.ContextCleanupAfterCallerStreamDestruction exists to cover; this test is
  // about the channel guards and has no business entering it.
  {
    // A supported count first, both so the rejections below are not the only thing this test can
    // observe and so the context is initialized: cudaMaterializeLaplacianPyramids() also rejects
    // an uninitialized one, and checking its channel guard on a fresh context would prove nothing.
    CudaBatchLaplacianBlendContext<float> context(w, h, levels, batch);
    EXPECT_EQ(
        (cudaBatchedLaplacianBlendWithContext<float, float>(
            d_image, d_image, d_mask, d_out, context, channels, stream, false)),
        cudaSuccess);
    EXPECT_EQ(
        (cudaBatchedLaplacianBlend<float, float>(
            host.data(), host.data(), host_mask.data(), host_out.data(), w, h, channels, levels, batch, stream)),
        cudaSuccess);
    EXPECT_EQ((cudaMaterializeLaplacianPyramids<float, float>(context, channels, stream)), cudaSuccess);

    for (const int bad : {-1, 0, 5}) {
      EXPECT_EQ(
          (cudaBatchedLaplacianBlendWithContext<float, float>(
              d_image, d_image, d_mask, d_out, context, bad, stream, false)),
          cudaErrorInvalidValue)
          << "channels=" << bad;
      EXPECT_EQ(
          (cudaBatchedLaplacianBlend<float, float>(
              host.data(), host.data(), host_mask.data(), host_out.data(), w, h, bad, levels, batch, stream)),
          cudaErrorInvalidValue)
          << "channels=" << bad;
      EXPECT_EQ((cudaMaterializeLaplacianPyramids<float, float>(context, bad, stream)), cudaErrorInvalidValue)
          << "channels=" << bad;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaFree(d_image));
  CUDA_CHECK(cudaFree(d_mask));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaStreamDestroy(stream));
}
