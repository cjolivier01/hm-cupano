#include <cupano/gpu/gpu_runtime.h>
#include <gtest/gtest.h>
#include <cstring>

#include "cudaBlend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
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
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image1, h_image1.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image2, h_image2.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(__half)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, h_output.size() * sizeof(__half)));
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

  hm::gpu::free_device_ready(d_image1);
  hm::gpu::free_device_ready(d_image2);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_output);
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
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image1, h_image1.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image2, h_image2.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, h_mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, h_output.size() * sizeof(float)));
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

  hm::gpu::free_device_ready(d_image1);
  hm::gpu::free_device_ready(d_image2);
  hm::gpu::free_device_ready(d_mask);
  hm::gpu::free_device_ready(d_output);
}

namespace {
// Bytes a compact workspace saves by aliasing the reconstruction onto the Gaussian pyramid.
// That is all it saves now. A standard workspace no longer allocates the Laplacian pyramids or
// the blended levels above the deepest one, because the fused kernels never write them, and the
// deepest blended level is its own reconstruction: one buffer for every level above the first.
template <typename Context>
size_t reconstruction_pyramid_bytes(const Context& context, int channels, int batch, size_t element_size) {
  if (GPU_BACKEND_VULKAN)
    return 0; // This backend computes at full resolution without a pyramid.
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
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_left, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_right, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_reference, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_compact, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_alternate, bytes));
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
          // One level is blended straight into the output, so neither kind of context has
          // anything to allocate for it and there is nothing for a compact one to save.
          if (levels == 1 || GPU_BACKEND_VULKAN) {
            ASSERT_EQ(normal.allocation_size, 0u);
            ASSERT_EQ(lean.allocation_size, 0u);
          } else {
            ASSERT_LT(lean.allocation_size, normal.allocation_size);
          }
          ASSERT_EQ(
              normal.allocation_size - lean.allocation_size,
              reconstruction_pyramid_bytes(normal, channels, batch, sizeof(T)));
        }
      }
      CUDA_CHECK(hm::gpu::free_device_ready(d_left));
      CUDA_CHECK(hm::gpu::free_device_ready(d_right));
      CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
      CUDA_CHECK(hm::gpu::free_device_ready(d_reference));
      CUDA_CHECK(hm::gpu::free_device_ready(d_compact));
      CUDA_CHECK(hm::gpu::free_device_ready(d_alternate));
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

#include <memory>
#include <random>
#include <type_traits>
#include "cupano/cuda/cudaBlend3.h"
#include "cupano/cuda/cudaBlendN.h"
#include "cupano/cuda/cudaMakeFull.h"
#include "cupano/cuda/cudaRemap.h"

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
        CUDA_CHECK(hm::gpu::allocate_device_ready(&device[i], bytes));
        pointers[i] = device[i];
      }
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_reference, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_compact, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_alternate, bytes));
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
          // One level is blended straight into the output, so neither kind of context has
          // anything to allocate for it and there is nothing for a compact one to save.
          if (levels == 1 || GPU_BACKEND_VULKAN) {
            ASSERT_EQ(normal.allocation_size, 0u);
            ASSERT_EQ(lean.allocation_size, 0u);
          } else {
            ASSERT_LT(lean.allocation_size, normal.allocation_size);
          }
          ASSERT_EQ(
              normal.allocation_size - lean.allocation_size,
              reconstruction_pyramid_bytes(normal, channels, batch, sizeof(T)));
        }
      }
      for (T* p : device)
        CUDA_CHECK(hm::gpu::free_device_ready(p));
      CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
      CUDA_CHECK(hm::gpu::free_device_ready(d_reference));
      CUDA_CHECK(hm::gpu::free_device_ready(d_compact));
      CUDA_CHECK(hm::gpu::free_device_ready(d_alternate));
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

// -----------------------------------------------------------------------------
// imageExtents: a stitcher's images are zero outside each camera's footprint, and a context told
// so builds its Gaussian pyramids only inside the footprints.
namespace {
enum class Family { Two, Three, Many };

template <typename T, int N, Family family>
struct ExtentBlend {
  using Context = std::conditional_t<
      family == Family::Two,
      CudaBatchLaplacianBlendContext<T>,
      std::conditional_t<
          family == Family::Three,
          CudaBatchLaplacianBlendContext3<T>,
          CudaBatchLaplacianBlendContextN<T, N>>>;
  // Two images share one weight; three or more have one each.
  static constexpr int mask_channels = family == Family::Two ? 1 : N;

  static cudaError_t run(
      const std::vector<const T*>& images,
      const T* mask,
      T* output,
      Context& context,
      int channels,
      cudaStream_t stream,
      bool cache_mask = false) {
    if constexpr (family == Family::Two) {
      return cudaBatchedLaplacianBlendWithContext<T, float>(
          images[0], images[1], mask, output, context, channels, stream, cache_mask);
    } else if constexpr (family == Family::Three) {
      return cudaBatchedLaplacianBlendWithContext3<T, float>(
          images[0], images[1], images[2], mask, output, context, channels, stream, cache_mask);
    } else {
      if (channels == 3)
        return cudaBatchedLaplacianBlendWithContextN<T, float, N, 3>(images, mask, output, context, stream, cache_mask);
      return cudaBatchedLaplacianBlendWithContextN<T, float, N, 4>(images, mask, output, context, stream, cache_mask);
    }
  }

  // The Gaussian level `level` the context built for image `image`.
  static const T* gaussian(const Context& context, int image, int level) {
    if constexpr (family == Family::Two) {
      return image == 0 ? context.d_gauss1[level] : context.d_gauss2[level];
    } else if constexpr (family == Family::Three) {
      return image == 0 ? context.d_gauss1[level] : (image == 1 ? context.d_gauss2[level] : context.d_gauss3[level]);
    } else {
      return context.d_gauss[image][level];
    }
  }
};

// Odd and even edges, one that reaches two borders, a single pixel, one that overhangs the image
// on every side and one that misses it altogether.
constexpr int kExtentW = 67, kExtentH = 37;
const std::array<ImageExtent, 6> kExtentShapes = {
    {{5, 3, 40, 30}, {22, 0, 67, 37}, {0, 7, 33, 22}, {31, 11, 32, 12}, {-4, -2, 80, 50}, {70, 40, 90, 60}}};

// The blend of images that are zero outside their extents must not depend on whether the context
// was told about the extents. A compact workspace of more than one level writes over its first
// image, so each blend gets its own upload.
template <typename T, int N, Family family>
void check_image_extents_change_nothing(bool compact) {
  using Blend = ExtentBlend<T, N, family>;
  constexpr int w = kExtentW, h = kExtentH, batch = 2;
  for (int channels : {3, 4}) {
    for (int levels : {1, 2, 6}) {
      const size_t pixels = static_cast<size_t>(w) * h;
      const size_t values = pixels * batch * channels, bytes = values * sizeof(T);
      std::array<std::vector<T>, N> host;
      std::array<T*, N> device{};
      std::vector<const T*> pointers(N);
      std::vector<T> mask(pixels * Blend::mask_channels), reference(values), restricted(values);
      T *d_mask = nullptr, *d_reference = nullptr, *d_restricted = nullptr;
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));
      for (int i = 0; i < N; ++i) {
        host[i].resize(values);
        CUDA_CHECK(hm::gpu::allocate_device_ready(&device[i], bytes));
        pointers[i] = device[i];
      }
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_reference, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_restricted, bytes));
      // Every image gets every shape at every depth and channel count. One level has no pyramid
      // for an extent to bound, so one arrangement does there.
      const int rotations = levels == 1 ? 1 : static_cast<int>(kExtentShapes.size());
      for (int rotation = 0; rotation < rotations; ++rotation) {
        typename Blend::Context whole(w, h, levels, batch, compact), tight(w, h, levels, batch, compact);
        std::array<ImageExtent, N> extents;
        for (int i = 0; i < N; ++i) {
          extents[i] = kExtentShapes[(i + rotation) % kExtentShapes.size()];
          tight.imageExtents[i] = extents[i];
        }
        const auto upload = [&]() {
          for (int camera = 0; camera < N; ++camera)
            CUDA_CHECK(cudaMemcpyAsync(device[camera], host[camera].data(), bytes, cudaMemcpyHostToDevice, stream));
        };
        for (int frame = 0; frame < 3; ++frame) {
          for (int camera = 0; camera < N; ++camera) {
            std::fill(host[camera].begin(), host[camera].end(), static_cast<T>(0.0f));
            for (int b = 0; b < batch; ++b) {
              for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                  if (!extent_contains(extents[camera], x, y))
                    continue;
                  const size_t pixel = (b * pixels + static_cast<size_t>(y) * w + x);
                  for (int c = 0; c < channels; ++c) {
                    const size_t i = pixel * channels + c;
                    // Never zero inside the extent, so a level cut short would show.
                    host[camera][i] = static_cast<T>(float((i * 17 + camera * 131 + frame * 41) % 1023 + 1) / 4.0f);
                    if (c == 3)
                      host[camera][i] = static_cast<T>(float((pixel + camera + frame) % 5 ? 255 : 0));
                  }
                }
              }
            }
          }
          for (size_t i = 0; i < mask.size(); ++i)
            mask[i] = static_cast<T>(float((i + frame * 11) % 101) / 100.0f);
          CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
          upload();
          ASSERT_EQ(Blend::run(pointers, d_mask, d_reference, whole, channels, stream), cudaSuccess);
          upload();
          ASSERT_EQ(Blend::run(pointers, d_mask, d_restricted, tight, channels, stream), cudaSuccess);
          CUDA_CHECK(cudaMemcpyAsync(reference.data(), d_reference, bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(restricted.data(), d_restricted, bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          ASSERT_EQ(std::memcmp(reference.data(), restricted.data(), bytes), 0)
              << "channels=" << channels << " levels=" << levels << " rotation=" << rotation << " frame=" << frame
              << " compact=" << compact;
          // A compact workspace writes over its first image and no other, and not over that one
          // either when it has one level: the blend then reads the images and writes the output.
          // A standard workspace writes none of them. The stitchers skip the per-frame clear of
          // every buffer the blend left alone on the strength of this.
          const int first_untouched = compact && levels > 1 ? 1 : 0;
          for (int camera = first_untouched; camera < N; ++camera) {
            std::vector<T> after(values);
            CUDA_CHECK(cudaMemcpy(after.data(), device[camera], bytes, cudaMemcpyDeviceToHost));
            ASSERT_EQ(std::memcmp(after.data(), host[camera].data(), bytes), 0)
                << "image " << camera << " was written: channels=" << channels << " levels=" << levels
                << " rotation=" << rotation << " compact=" << compact;
          }
        }
      }
      for (T* p : device)
        CUDA_CHECK(hm::gpu::free_device_ready(p));
      CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
      CUDA_CHECK(hm::gpu::free_device_ready(d_reference));
      CUDA_CHECK(hm::gpu::free_device_ready(d_restricted));
      CUDA_CHECK(cudaStreamDestroy(stream));
    }
  }
}

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
// What the extents buy: a level is written inside its halved extent and nowhere else. The images
// here are non-zero everywhere, which breaks the promise the extents make, so that a pixel the
// downsample computed can be told from one it left alone.
template <typename T, int N, Family family>
void check_image_extents_bound_the_pyramid(bool compact) {
  using Blend = ExtentBlend<T, N, family>;
  constexpr int w = kExtentW, h = kExtentH, batch = 2, channels = 4, levels = 4;
  const size_t pixels = static_cast<size_t>(w) * h;
  const size_t values = pixels * batch * channels, bytes = values * sizeof(T);
  std::vector<T> image(values), mask(pixels * Blend::mask_channels, static_cast<T>(0.5f));
  for (size_t i = 0; i < values; ++i)
    image[i] = static_cast<T>(i % channels == 3 ? 255.0f : float(i % 251 + 1));
  std::array<T*, N> device{};
  std::vector<const T*> pointers(N);
  T *d_mask = nullptr, *d_output = nullptr;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  for (int i = 0; i < N; ++i) {
    CUDA_CHECK(hm::gpu::allocate_device_ready(&device[i], bytes));
    CUDA_CHECK(cudaMemcpyAsync(device[i], image.data(), bytes, cudaMemcpyHostToDevice, stream));
    pointers[i] = device[i];
  }
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, bytes));
  CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  {
    typename Blend::Context context(w, h, levels, batch, compact);
    for (int i = 0; i < N; ++i)
      context.imageExtents[i] = kExtentShapes[i % kExtentShapes.size()];
    ASSERT_EQ(Blend::run(pointers, d_mask, d_output, context, channels, stream), cudaSuccess);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int i = 0; i < N; ++i) {
      // A compact workspace blends in place over its first image's levels, so it cannot leave
      // any of one out - and by now holds the blend there, not the Gaussian.
      const bool scratch = compact && i == 0;
      ImageExtent extent =
          scratch ? ImageExtent{0, 0, w, h} : clip_extent(kExtentShapes[i % kExtentShapes.size()], w, h);
      for (int level = 1; level < levels; ++level) {
        extent = halve_extent(extent);
        ASSERT_EQ(context.levelExtents[i][level].x0, extent.x0);
        ASSERT_EQ(context.levelExtents[i][level].y0, extent.y0);
        ASSERT_EQ(context.levelExtents[i][level].x1, extent.x1);
        ASSERT_EQ(context.levelExtents[i][level].y1, extent.y1);
        if (scratch)
          continue;
        const int lw = context.widths[level], lh = context.heights[level];
        std::vector<T> built(static_cast<size_t>(lw) * lh * batch * channels);
        CUDA_CHECK(cudaMemcpy(
            built.data(), Blend::gaussian(context, i, level), built.size() * sizeof(T), cudaMemcpyDeviceToHost));
        const T zero[channels] = {};
        for (int b = 0; b < batch; ++b) {
          for (int y = 0; y < lh; ++y) {
            for (int x = 0; x < lw; ++x) {
              const T* pixel = built.data() + ((static_cast<size_t>(b) * lh + y) * lw + x) * channels;
              const bool untouched = std::memcmp(pixel, zero, sizeof(zero)) == 0;
              ASSERT_EQ(untouched, !extent_contains(extent, x, y))
                  << "image=" << i << " level=" << level << " batch=" << b << " x=" << x << " y=" << y;
            }
          }
        }
      }
    }
  }
  for (T* p : device)
    CUDA_CHECK(hm::gpu::free_device_ready(p));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_output));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// Once latched, an extent may shrink - the levels are then built wider than they need be - but
// not grow: the levels are zero outside the old one, and the blend refuses rather than read them.
// A refused call leaves the context as it found it, so the next blend comes out as it would from
// a context that was never refused anything. A smaller extent is not latched in its turn: the
// levels go on being built over the first one, so a frame that honours the smaller extent blends
// as it would from a new context too, whatever the frame before it left in the levels.
template <typename T, int N, Family family>
void check_extents_cannot_grow(bool compact) {
  using Blend = ExtentBlend<T, N, family>;
  constexpr int w = kExtentW, h = kExtentH, batch = 1, channels = 4, levels = 3;
  const size_t pixels = static_cast<size_t>(w) * h;
  const size_t bytes = pixels * batch * channels * sizeof(T);
  // Two masks that differ at every level. Every image is zero to begin with, which honours any
  // extent at all.
  std::vector<T> mask(pixels * Blend::mask_channels), other_mask(mask.size());
  for (size_t i = 0; i < mask.size(); ++i) {
    mask[i] = static_cast<T>(float(i * 7 % 101) / 100.0f);
    other_mask[i] = static_cast<T>(float((i * 13 + 50) % 101) / 100.0f);
  }
  std::array<T*, N> device{};
  std::vector<const T*> pointers(N);
  T *d_mask = nullptr, *d_other_mask = nullptr, *d_output = nullptr, *d_expected = nullptr;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  for (int i = 0; i < N; ++i) {
    CUDA_CHECK(hm::gpu::allocate_device_ready(&device[i], bytes));
    CUDA_CHECK(cudaMemset(device[i], 0, bytes));
    pointers[i] = device[i];
  }
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_other_mask, mask.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(d_other_mask, other_mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_expected, bytes));
  {
    typename Blend::Context context(w, h, levels, batch, compact);
    const ImageExtent latched{8, 6, 40, 30};
    for (int i = 0; i < N; ++i)
      context.imageExtents[i] = latched;
    const auto blend = [&]() { return Blend::run(pointers, d_mask, d_output, context, channels, stream); };
    ASSERT_EQ(blend(), cudaSuccess);
    for (int i = 0; i < N; ++i) {
      SCOPED_TRACE(testing::Message() << "image " << i << " compact=" << compact);
      // One edge in, another edge in, and off the image altogether.
      for (const ImageExtent& smaller : {ImageExtent{9, 6, 40, 30}, ImageExtent{8, 6, 40, 29}, kExtentShapes[5]}) {
        context.imageExtents[i] = smaller;
        EXPECT_EQ(blend(), cudaSuccess);
      }
      // A compact workspace builds its first image whole, so that one has nothing to outgrow.
      const cudaError_t grown = compact && i == 0 ? cudaSuccess : cudaErrorInvalidValue;
      // Each edge out by one, then the whole image.
      for (const ImageExtent& larger :
           {ImageExtent{7, 6, 40, 30},
            ImageExtent{8, 5, 40, 30},
            ImageExtent{8, 6, 41, 30},
            ImageExtent{8, 6, 40, 31},
            ImageExtent{0, 0, w, h}}) {
        context.imageExtents[i] = larger;
        EXPECT_EQ(blend(), grown);
      }
      context.imageExtents[i] = latched;
    }
    EXPECT_EQ(blend(), cudaSuccess);

    // Only cudaBatchedLaplacianBlendWithContextN() takes a new mask pointer after its first call,
    // and builds the mask levels again when it sees one it is asked to cache. Here the pointer
    // first arrives with a call that is refused, and the levels are still the old mask's.
    const T* d_final_mask = d_mask;
    const bool cache_mask = family == Family::Many;
    if (family == Family::Many) {
      d_final_mask = d_other_mask;
      context.imageExtents[N - 1] = ImageExtent{0, 0, w, h};
      EXPECT_EQ(
          Blend::run(pointers, d_final_mask, d_output, context, channels, stream, cache_mask), cudaErrorInvalidValue);
      context.imageExtents[N - 1] = latched;
    }
    // Images with something in every pixel of the latched extent and nothing outside it, and the
    // same images with nothing outside a smaller extent either.
    const ImageExtent smaller{16, 12, 32, 24};
    std::array<std::vector<T>, N> host, cropped;
    for (int i = 0; i < N; ++i) {
      host[i].assign(pixels * channels, static_cast<T>(0.0f));
      cropped[i] = host[i];
      for (int y = latched.y0; y < latched.y1; ++y) {
        for (int x = latched.x0; x < latched.x1; ++x) {
          const size_t pixel = static_cast<size_t>(y) * w + x;
          for (int c = 0; c < channels; ++c) {
            const size_t at = pixel * channels + c;
            host[i][at] = static_cast<T>(c == 3 ? 255.0f : float((pixel * 7 + i * 131 + c * 29) % 251 + 1));
            if (extent_contains(smaller, x, y))
              cropped[i][at] = host[i][at];
          }
        }
      }
    }
    // A compact workspace writes over its first image, so each blend gets its own upload. `shrunk`
    // is the image that gets its cropped frame, if any.
    const auto upload = [&](int shrunk) {
      for (int i = 0; i < N; ++i) {
        const std::vector<T>& image = i == shrunk ? cropped[i] : host[i];
        CUDA_CHECK(cudaMemcpyAsync(device[i], image.data(), bytes, cudaMemcpyHostToDevice, stream));
      }
    };
    // One frame through the context all of the above happened to and through one that has seen
    // none of it and knows the latched extents only.
    const auto expect_blends_like_a_new_context = [&](int shrunk) {
      typename Blend::Context fresh(w, h, levels, batch, compact);
      for (int i = 0; i < N; ++i)
        fresh.imageExtents[i] = latched;
      upload(shrunk);
      ASSERT_EQ(Blend::run(pointers, d_final_mask, d_output, context, channels, stream, cache_mask), cudaSuccess);
      upload(shrunk);
      ASSERT_EQ(Blend::run(pointers, d_final_mask, d_expected, fresh, channels, stream, cache_mask), cudaSuccess);
      std::vector<T> blended(pixels * channels), expected(pixels * channels);
      CUDA_CHECK(cudaMemcpyAsync(blended.data(), d_output, bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(expected.data(), d_expected, bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      EXPECT_EQ(std::memcmp(blended.data(), expected.data(), bytes), 0);
    };
    {
      SCOPED_TRACE(testing::Message() << N << " images, compact=" << compact << ", after the refused blends");
      expect_blends_like_a_new_context(-1);
    }
    // Each image in turn is told it has shrunk and handed a frame that is zero outside the
    // smaller extent, straight after a frame that filled the latched one. Levels built inside the
    // smaller extent only would keep the earlier frame around them.
    for (int i = 0; i < N; ++i) {
      SCOPED_TRACE(testing::Message() << N << " images, compact=" << compact << ", image " << i << " shrunk");
      context.imageExtents[i] = smaller;
      expect_blends_like_a_new_context(i);
      context.imageExtents[i] = latched;
    }
    {
      SCOPED_TRACE(testing::Message() << N << " images, compact=" << compact << ", back at the latched extent");
      expect_blends_like_a_new_context(-1);
    }
  }
  for (T* p : device)
    CUDA_CHECK(hm::gpu::free_device_ready(p));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_other_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_output));
  CUDA_CHECK(hm::gpu::free_device_ready(d_expected));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// allocateLevels(): a context that is asked for its levels before its first blend holds, before
// that blend, what one that is not asked holds after it. For every level above the first that is
// a mask level, a Gaussian level for each image and, in a standard workspace, one level more to
// blend or reconstruct into. It blends the same bytes, and neither asking again nor blending
// asks the device for more.
//
// Both contexts are told where each image can be non-zero, as a stitcher's are, so their levels
// are written inside the extents only and the rest of each has to be the zero the first blend
// leaves there. That blend clears the levels it finds as it clears the ones it allocates: the
// ones asked for ahead are filled with something else first.
template <typename T, int N, Family family>
void check_levels_asked_for_ahead(bool compact) {
  using Blend = ExtentBlend<T, N, family>;
  constexpr int w = kExtentW, h = kExtentH, batch = 2;
  for (int channels : {3, 4}) {
    for (int levels : {1, 2, 6}) {
      SCOPED_TRACE(testing::Message() << "channels=" << channels << " levels=" << levels << " compact=" << compact);
      const size_t pixels = static_cast<size_t>(w) * h;
      const size_t values = pixels * batch * channels, bytes = values * sizeof(T);
      std::array<std::vector<T>, N> host;
      std::array<T*, N> device{};
      std::vector<const T*> pointers(N);
      std::vector<T> mask(pixels * Blend::mask_channels), reference(values), asked_ahead(values);
      T *d_mask = nullptr, *d_reference = nullptr, *d_asked_ahead = nullptr;
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));
      for (int i = 0; i < N; ++i) {
        host[i].resize(values);
        CUDA_CHECK(hm::gpu::allocate_device_ready(&device[i], bytes));
        pointers[i] = device[i];
      }
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_reference, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_asked_ahead, bytes));
      {
        typename Blend::Context lazy(w, h, levels, batch, compact), ahead(w, h, levels, batch, compact);
        std::array<ImageExtent, N> extents;
        for (int i = 0; i < N; ++i) {
          extents[i] = kExtentShapes[i % kExtentShapes.size()];
          lazy.imageExtents[i] = ahead.imageExtents[i] = extents[i];
        }
        ASSERT_EQ(ahead.allocateLevels(channels), cudaSuccess);
        EXPECT_FALSE(ahead.initialized);
        size_t expected = 0;
        for (int level = 1; level < ahead.numLevels; ++level) {
          const size_t level_pixels = static_cast<size_t>(ahead.widths[level]) * ahead.heights[level];
          const size_t image = level_pixels * channels * batch * sizeof(T);
          expected += level_pixels * Blend::mask_channels * sizeof(T) + (compact ? N : N + 1) * image;
          for (int i = 0; i < N; ++i)
            CUDA_CHECK(cudaMemset(const_cast<T*>(Blend::gaussian(ahead, i, level)), 0x3C, image));
        }
        EXPECT_EQ(levels > 1, expected > 0);
        // Any other total is a context short of a buffer or with one of another size, and not one
        // to blend in.
        ASSERT_EQ(ahead.allocation_size, expected);
        // Asked again, on another stream, there is nothing left to ask for.
        ASSERT_EQ(ahead.allocateLevels(channels, stream), cudaSuccess);
        EXPECT_EQ(ahead.allocation_size, expected);
        // The levels are sized for the channels they were asked for with, and are no use to a
        // blend of images with more: that blend would write past the end of every one of them.
        const int other = channels == 3 ? 4 : 3;
        ASSERT_EQ(ahead.allocateLevels(other), cudaErrorInvalidValue);
        EXPECT_EQ(Blend::run(pointers, d_mask, d_asked_ahead, ahead, other, stream), cudaErrorInvalidValue);
        EXPECT_FALSE(ahead.initialized);
        const auto upload = [&]() {
          for (int camera = 0; camera < N; ++camera)
            CUDA_CHECK(cudaMemcpyAsync(device[camera], host[camera].data(), bytes, cudaMemcpyHostToDevice, stream));
        };
        for (int frame = 0; frame < 2; ++frame) {
          for (int camera = 0; camera < N; ++camera) {
            // Zero outside the image's extent, which is the promise an extent makes.
            std::fill(host[camera].begin(), host[camera].end(), static_cast<T>(0.0f));
            for (size_t pixel = 0; pixel < pixels * batch; ++pixel) {
              const int x = static_cast<int>(pixel % pixels % w), y = static_cast<int>(pixel % pixels / w);
              if (!extent_contains(extents[camera], x, y))
                continue;
              for (int c = 0; c < channels; ++c) {
                const size_t i = pixel * channels + c;
                host[camera][i] = static_cast<T>(float((i * 17 + camera * 131 + frame * 41) % 1023 + 1) / 4.0f);
                if (c == 3)
                  host[camera][i] = static_cast<T>(float((pixel + camera + frame) % 5 ? 255 : 0));
              }
            }
          }
          for (size_t i = 0; i < mask.size(); ++i)
            mask[i] = static_cast<T>(float((i + frame * 11) % 101) / 100.0f);
          CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
          // A compact workspace of more than one level writes over its first image.
          upload();
          ASSERT_EQ(Blend::run(pointers, d_mask, d_reference, lazy, channels, stream), cudaSuccess);
          upload();
          ASSERT_EQ(Blend::run(pointers, d_mask, d_asked_ahead, ahead, channels, stream), cudaSuccess);
          CUDA_CHECK(cudaMemcpyAsync(reference.data(), d_reference, bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(asked_ahead.data(), d_asked_ahead, bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          EXPECT_EQ(std::memcmp(reference.data(), asked_ahead.data(), bytes), 0) << "frame=" << frame;
          EXPECT_TRUE(ahead.initialized);
          EXPECT_EQ(lazy.allocation_size, expected) << "frame=" << frame;
          EXPECT_EQ(ahead.allocation_size, expected) << "frame=" << frame;
        }
        // The count holds for as long as the context does, whether a request settled it or the
        // first blend did.
        EXPECT_EQ(Blend::run(pointers, d_mask, d_asked_ahead, lazy, other, stream), cudaErrorInvalidValue);
        EXPECT_EQ(Blend::run(pointers, d_mask, d_asked_ahead, ahead, other, stream), cudaErrorInvalidValue);
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      for (T* p : device)
        CUDA_CHECK(hm::gpu::free_device_ready(p));
      CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
      CUDA_CHECK(hm::gpu::free_device_ready(d_reference));
      CUDA_CHECK(hm::gpu::free_device_ready(d_asked_ahead));
      CUDA_CHECK(cudaStreamDestroy(stream));
    }
  }
}
#endif
} // namespace

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlendSmallTest, LevelsAskedForAheadAreTheFirstBlends) {
  for (bool compact : {false, true}) {
    check_levels_asked_for_ahead<float, 2, Family::Two>(compact);
    check_levels_asked_for_ahead<__half, 2, Family::Two>(compact);
    check_levels_asked_for_ahead<float, 3, Family::Three>(compact);
    check_levels_asked_for_ahead<__half, 3, Family::Three>(compact);
    check_levels_asked_for_ahead<float, 4, Family::Many>(compact);
    check_levels_asked_for_ahead<__half, 5, Family::Many>(compact);
  }
}

// cudaBatchedLaplacianBlendOptimized3() keeps a set of buffers of its own and does not look for
// the reference blender's: it would allocate over levels that were asked for ahead. It refuses
// such a context until a reference blend has made the levels its own.
TEST(CudaBlendSmallTest, OptimizedBlendRefusesLevelsAskedForAhead) {
  constexpr int w = 33, h = 17, batch = 1, channels = 4, levels = 3;
  const size_t bytes = static_cast<size_t>(w) * h * batch * channels * sizeof(float);
  float *d_image = nullptr, *d_mask = nullptr, *d_output = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, bytes));
  CUDA_CHECK(cudaMemset(d_image, 0, bytes));
  CUDA_CHECK(cudaMemset(d_mask, 0, bytes));
  {
    CudaBatchLaplacianBlendContext3<float> context(w, h, levels, batch);
    const auto optimized = [&]() {
      return cudaBatchedLaplacianBlendOptimized3<float, float>(
          d_image, d_image, d_image, d_mask, d_output, context, channels, 0);
    };
    ASSERT_EQ(context.allocateLevels(channels), cudaSuccess);
    const size_t asked = context.allocation_size;
    EXPECT_EQ(optimized(), cudaErrorInvalidValue);
    EXPECT_FALSE(context.initialized);
    EXPECT_EQ(context.allocation_size, asked);
    EXPECT_EQ(
        (cudaBatchedLaplacianBlendWithContext3<float, float>(
            d_image, d_image, d_image, d_mask, d_output, context, channels, 0)),
        cudaSuccess);
    EXPECT_EQ(context.allocation_size, asked);
    // The levels it reads from here on are the reference blender's, of that blender's channels.
    EXPECT_EQ(
        (cudaBatchedLaplacianBlendOptimized3<float, float>(d_image, d_image, d_image, d_mask, d_output, context, 3, 0)),
        cudaErrorInvalidValue);
    EXPECT_EQ(optimized(), cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  {
    // The levels of a context this blender initialized are its own, sized for its first call's
    // channels. It records that count as allocateLevels() does, so a second count is refused by
    // this blender, by the reference one and by a request ahead, each of which would otherwise
    // run four-channel kernels over levels sized for three.
    CudaBatchLaplacianBlendContext3<float> context(w, h, levels, batch);
    const auto optimized = [&](int count) {
      return cudaBatchedLaplacianBlendOptimized3<float, float>(
          d_image, d_image, d_image, d_mask, d_output, context, count, 0);
    };
    ASSERT_EQ(optimized(3), cudaSuccess);
    EXPECT_TRUE(context.initialized);
    EXPECT_EQ(context.allocatedChannels, 3);
    EXPECT_EQ(optimized(4), cudaErrorInvalidValue);
    EXPECT_EQ(
        (cudaBatchedLaplacianBlendWithContext3<float, float>(
            d_image, d_image, d_image, d_mask, d_output, context, 4, 0)),
        cudaErrorInvalidValue);
    EXPECT_EQ(context.allocateLevels(4), cudaErrorInvalidValue);
    EXPECT_EQ(context.allocatedChannels, 3);
    EXPECT_EQ(optimized(3), cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  CUDA_CHECK(hm::gpu::free_device_ready(d_image));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_output));
}
#endif

TEST(CudaBlendExtentTest, TwoImagesBlendTheSameFloat) {
  check_image_extents_change_nothing<float, 2, Family::Two>(false);
}
TEST(CudaBlendExtentTest, TwoImagesBlendTheSameHalf) {
  check_image_extents_change_nothing<__half, 2, Family::Two>(false);
}
TEST(CudaBlendExtentTest, ThreeImagesBlendTheSameFloat) {
  check_image_extents_change_nothing<float, 3, Family::Three>(false);
}
TEST(CudaBlendExtentTest, ThreeImagesBlendTheSameHalf) {
  check_image_extents_change_nothing<__half, 3, Family::Three>(false);
}
TEST(CudaBlendExtentTest, NImagesBlendTheSameFloat) {
  check_image_extents_change_nothing<float, 2, Family::Many>(false);
  check_image_extents_change_nothing<float, 7, Family::Many>(false);
}
TEST(CudaBlendExtentTest, NImagesBlendTheSameHalf) {
  check_image_extents_change_nothing<__half, 2, Family::Many>(false);
  check_image_extents_change_nothing<__half, 7, Family::Many>(false);
}
TEST(CudaBlendExtentTest, CompactWorkspacesBlendTheSame) {
  check_image_extents_change_nothing<float, 2, Family::Two>(true);
  check_image_extents_change_nothing<__half, 2, Family::Two>(true);
  check_image_extents_change_nothing<float, 3, Family::Three>(true);
  check_image_extents_change_nothing<__half, 3, Family::Three>(true);
  check_image_extents_change_nothing<float, 2, Family::Many>(true);
  check_image_extents_change_nothing<__half, 7, Family::Many>(true);
}

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlendExtentTest, PyramidIsBuiltInsideTheExtentsOnly) {
  check_image_extents_bound_the_pyramid<float, 2, Family::Two>(false);
  check_image_extents_bound_the_pyramid<__half, 2, Family::Two>(false);
  check_image_extents_bound_the_pyramid<float, 3, Family::Three>(false);
  check_image_extents_bound_the_pyramid<__half, 3, Family::Three>(false);
  check_image_extents_bound_the_pyramid<float, 6, Family::Many>(false);
  check_image_extents_bound_the_pyramid<__half, 6, Family::Many>(false);
}
TEST(CudaBlendExtentTest, CompactWorkspaceBuildsOnlyItsFirstImageWhole) {
  check_image_extents_bound_the_pyramid<float, 2, Family::Two>(true);
  check_image_extents_bound_the_pyramid<__half, 3, Family::Three>(true);
  check_image_extents_bound_the_pyramid<float, 6, Family::Many>(true);
}
TEST(CudaBlendExtentTest, ALatchedExtentCanShrinkButNotGrow) {
  check_extents_cannot_grow<float, 2, Family::Two>(false);
  check_extents_cannot_grow<__half, 2, Family::Two>(true);
  check_extents_cannot_grow<float, 3, Family::Three>(false);
  check_extents_cannot_grow<__half, 3, Family::Three>(true);
  check_extents_cannot_grow<float, 5, Family::Many>(false);
  check_extents_cannot_grow<__half, 5, Family::Many>(true);
}

// cudaBatchedLaplacianBlendOptimized3() takes no notice of the extents and writes every level end
// to end. A reference blend that follows it on the same context must not go on trusting the levels
// to be zero outside what it latched. The three calls share their buffers, as one context's calls
// have to, and differ in what the buffers hold.
TEST(CudaBlendExtentTest, OptimizedBlendDropsTheExtents) {
  constexpr int w = kExtentW, h = kExtentH, batch = 1, channels = 4, levels = 4, N = 3;
  const size_t pixels = static_cast<size_t>(w) * h;
  const size_t values = pixels * channels, bytes = values * sizeof(float);
  const std::array<ImageExtent, N> extents = {kExtentShapes[0], kExtentShapes[1], kExtentShapes[2]};
  // `inside` honours the extents and `everywhere` does not.
  std::array<std::vector<float>, N> inside, everywhere;
  for (int i = 0; i < N; ++i) {
    inside[i].assign(values, 0.0f);
    everywhere[i].resize(values);
    for (size_t pixel = 0; pixel < pixels; ++pixel) {
      const int x = static_cast<int>(pixel % w), y = static_cast<int>(pixel / w);
      for (int c = 0; c < channels; ++c) {
        const size_t at = pixel * channels + c;
        everywhere[i][at] = c == 3 ? 255.0f : float((at * 13 + i * 71) % 251 + 1);
        if (extent_contains(extents[i], x, y))
          inside[i][at] = everywhere[i][at];
      }
    }
  }
  const std::vector<float> mask(pixels * N, 1.0f / N);
  std::array<float*, N> device{};
  float *d_mask = nullptr, *d_shared = nullptr, *d_fresh = nullptr;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  for (float*& p : device)
    CUDA_CHECK(hm::gpu::allocate_device_ready(&p, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_shared, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_fresh, bytes));
  CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  const auto upload = [&](const std::array<std::vector<float>, N>& images) {
    for (int i = 0; i < N; ++i)
      CUDA_CHECK(cudaMemcpyAsync(device[i], images[i].data(), bytes, cudaMemcpyHostToDevice, stream));
  };
  const auto reference = [&](CudaBatchLaplacianBlendContext3<float>& context, float* d_output) {
    return cudaBatchedLaplacianBlendWithContext3<float, float>(
        device[0], device[1], device[2], d_mask, d_output, context, channels, stream, false);
  };
  std::vector<float> shared_result(values), fresh_result(values);
  {
    CudaBatchLaplacianBlendContext3<float> shared(w, h, levels, batch), fresh(w, h, levels, batch);
    shared.imageExtents = extents;
    upload(inside);
    ASSERT_EQ(reference(shared, d_shared), cudaSuccess);
    for (int i = 0; i < N; ++i)
      ASSERT_NE(shared.levelExtents[i][0].x1 - shared.levelExtents[i][0].x0, w) << "image " << i;
    upload(everywhere);
    ASSERT_EQ(
        (cudaBatchedLaplacianBlendOptimized3<float, float>(
            device[0], device[1], device[2], d_mask, d_shared, shared, channels, stream)),
        cudaSuccess);
    upload(inside);
    ASSERT_EQ(reference(shared, d_shared), cudaSuccess);
    ASSERT_EQ(reference(fresh, d_fresh), cudaSuccess);
    CUDA_CHECK(cudaMemcpyAsync(shared_result.data(), d_shared, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(fresh_result.data(), d_fresh, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  EXPECT_EQ(std::memcmp(shared_result.data(), fresh_result.data(), bytes), 0);
  for (float* p : device)
    CUDA_CHECK(hm::gpu::free_device_ready(p));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_shared));
  CUDA_CHECK(hm::gpu::free_device_ready(d_fresh));
  CUDA_CHECK(cudaStreamDestroy(stream));
}
#endif

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
// -----------------------------------------------------------------------------
// The ...ToCanvas entry points: the blend's last kernel converts each finished pixel and stores it
// in the caller's canvas, where the others blend into a flat buffer for copy_roi_batched() to
// convert afterwards.
namespace {
template <typename T>
struct PixelOf;
template <>
struct PixelOf<float> {
  using Three = float3;
  using Four = float4;
};
template <>
struct PixelOf<__half> {
  using Three = half3;
  using Four = half4;
};

// The two ways to an 8-bit canvas, for one family of blend. `context` is null for the alpha
// composite, which has none; `d_pointers` is the device copy of `images` that composite takes
// with N images.
template <typename T, int N, Family family>
struct CanvasBlend {
  using Blend = ExtentBlend<T, N, family>;
  using Context = typename Blend::Context;

  static cudaError_t to_flat(
      const std::vector<const T*>& images,
      const T* const* d_pointers,
      const T* mask,
      T* output,
      Context* context,
      int channels,
      int w,
      int h,
      int batch,
      cudaStream_t stream,
      bool cache_mask) {
    if (context)
      return Blend::run(images, mask, output, *context, channels, stream, cache_mask);
    if constexpr (family == Family::Two) {
      return cudaBatchedAlphaBlend<T, float>(images[0], images[1], mask, output, w, h, channels, batch, stream);
    } else if constexpr (family == Family::Three) {
      return cudaBatchedAlphaBlend3<T, float>(
          images[0], images[1], images[2], mask, output, w, h, channels, batch, stream);
    } else {
      if (channels == 3)
        return cudaBatchedAlphaBlendN<T, float, N, 3>(d_pointers, mask, output, w, h, batch, stream);
      return cudaBatchedAlphaBlendN<T, float, N, 4>(d_pointers, mask, output, w, h, batch, stream);
    }
  }

  static cudaError_t to_canvas(
      const std::vector<const T*>& images,
      const T* const* d_pointers,
      const T* mask,
      const CudaSurface<uchar4>& canvas,
      Context* context,
      int channels,
      int w,
      int h,
      int batch,
      cudaStream_t stream,
      bool cache_mask) {
    if constexpr (family == Family::Two) {
      if (context)
        return cudaBatchedLaplacianBlendToCanvas<T, uchar4, float>(
            images[0], images[1], mask, canvas, *context, channels, stream, cache_mask);
      return cudaBatchedAlphaBlendToCanvas<T, uchar4, float>(
          images[0], images[1], mask, canvas, w, h, channels, batch, stream);
    } else if constexpr (family == Family::Three) {
      if (context)
        return cudaBatchedLaplacianBlendToCanvas3<T, uchar4, float>(
            images[0], images[1], images[2], mask, canvas, *context, channels, stream, cache_mask);
      return cudaBatchedAlphaBlendToCanvas3<T, uchar4, float>(
          images[0], images[1], images[2], mask, canvas, w, h, channels, batch, stream);
    } else {
      if (channels == 3) {
        if (context)
          return cudaBatchedLaplacianBlendToCanvasN<T, uchar4, float, N, 3>(
              images, mask, canvas, *context, stream, cache_mask);
        return cudaBatchedAlphaBlendToCanvasN<T, uchar4, float, N, 3>(d_pointers, mask, canvas, w, h, batch, stream);
      }
      if (context)
        return cudaBatchedLaplacianBlendToCanvasN<T, uchar4, float, N, 4>(
            images, mask, canvas, *context, stream, cache_mask);
      return cudaBatchedAlphaBlendToCanvasN<T, uchar4, float, N, 4>(d_pointers, mask, canvas, w, h, batch, stream);
    }
  }

  // What the stitchers did with a flat result before the blend could write the canvas itself.
  static cudaError_t copy(
      T* flat,
      const CudaSurface<uchar4>& canvas,
      int channels,
      int w,
      int h,
      int batch,
      cudaStream_t stream) {
    using Three = typename PixelOf<T>::Three;
    using Four = typename PixelOf<T>::Four;
    const auto width = static_cast<std::uint32_t>(w), height = static_cast<std::uint32_t>(h);
    if (channels == 3) {
      const CudaSurface<Three> source{
          reinterpret_cast<Three*>(flat), width, height, static_cast<std::uint32_t>(width * sizeof(Three))};
      return copy_roi_batched<Three, uchar4>(source, w, h, 0, 0, canvas, 0, 0, batch, stream);
    }
    const CudaSurface<Four> source{
        reinterpret_cast<Four*>(flat), width, height, static_cast<std::uint32_t>(width * sizeof(Four))};
    return copy_roi_batched<Four, uchar4>(source, w, h, 0, 0, canvas, 0, 0, batch, stream);
  }
};

// The canvas a blend wrote must be, byte for byte, the canvas a copy of the flat blend leaves:
// every pixel, and none of the padding between rows. One context serves both, alternately and in
// either order, as a stitcher handed canvases of different sizes would use it; which of the two
// initializes it turns on the channel count.
//
// The values run from below zero to above 255 in quarters, so the conversion clamps at both ends
// and has fractions to drop: it truncates, and a cast that rounded would store other bytes. The
// weights include exact zeros and ones, and one camera in seven pixels has all of them, which is
// the blend kernels' shortcut; and at four channels a fifth of each image is transparent, which
// is their fallback.
//
// Those values differ from camera to camera, and a blend of them lands within a rounding of an
// integer only by accident. A canvas kernel compiled to round one product where its flat twin
// fuses it into a multiply-add would store another byte only there. The N-image kernels meet
// such accidents in these frames and the two-image ones do not: worked out in float for the
// two-image blend without a pyramid, no byte of these frames tells one way of contracting the
// sum from another. So the last two frames give every camera the same image, as an overlap
// mostly does. The blend is then that image again, give or take a rounding, and the cast drops
// all of a value that came out just under its integer: the same sums then differ in hundreds of
// bytes a frame. One frame is 255 throughout. The other holds every integer a byte does, in an
// order that keeps neighbours far apart, so a pyramid has Laplacians to blend.
//
// The weights are the ones the other frames use. Where each camera has its own, those two
// frames divide a pixel's weights by their sum, as the stitchers' masks are: the three-image
// kernel takes them as they come at three channels, and would blend the image scaled by that sum
// rather than the image. A half result is rounded to half before the cast, and a rounding of
// the float sum is lost in that one, so these frames add nothing for half.
//
// With `cache_mask` the mask is the same on every frame and both routes are told so, as the
// stitchers tell them: the context builds its mask pyramid in whichever call comes first and
// every later one reads it. A second context, which builds the pyramid on every call, says what
// the canvas should hold.
template <typename T, int N, Family family>
void check_canvas_blend_is_the_copied_blend(bool compact, bool cache_mask = false) {
  using Canvas = CanvasBlend<T, N, family>;
  using Blend = typename Canvas::Blend;
  constexpr int w = kExtentW, h = kExtentH, batch = 2;
  constexpr std::uint32_t pitch = w * sizeof(uchar4) + 12;
  constexpr unsigned char untouched = 0xA5;
  const size_t canvas_bytes = static_cast<size_t>(pitch) * h * batch;
  // 0 is the alpha composite, which has no pyramid: no workspace to be compact, no mask levels
  // to keep.
  for (int channels : {3, 4}) {
    for (int levels : {0, 1, 2, 6}) {
      if (levels == 0 && (compact || cache_mask))
        continue;
      const size_t pixels = static_cast<size_t>(w) * h;
      const size_t values = pixels * batch * channels, bytes = values * sizeof(T);
      std::array<std::vector<T>, N> host;
      std::array<T*, N> device{};
      std::vector<const T*> pointers(N);
      std::vector<T> mask(pixels * Blend::mask_channels);
      std::vector<unsigned char> direct(canvas_bytes), copied(canvas_bytes), rebuilt(canvas_bytes);
      T *d_mask = nullptr, *d_flat = nullptr;
      const T** d_pointers = nullptr;
      unsigned char *d_direct = nullptr, *d_copied = nullptr, *d_rebuilt = nullptr;
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));
      for (int i = 0; i < N; ++i) {
        host[i].resize(values);
        CUDA_CHECK(hm::gpu::allocate_device_ready(&device[i], bytes));
        pointers[i] = device[i];
      }
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_flat, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_pointers, N * sizeof(T*)));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_direct, canvas_bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_copied, canvas_bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&d_rebuilt, canvas_bytes));
      CUDA_CHECK(cudaMemcpy(d_pointers, pointers.data(), N * sizeof(T*), cudaMemcpyHostToDevice));
      const CudaSurface<uchar4> direct_canvas{reinterpret_cast<uchar4*>(d_direct), w, h, pitch};
      const CudaSurface<uchar4> copied_canvas{reinterpret_cast<uchar4*>(d_copied), w, h, pitch};
      const CudaSurface<uchar4> rebuilt_canvas{reinterpret_cast<uchar4*>(d_rebuilt), w, h, pitch};
      {
        std::unique_ptr<typename Canvas::Context> context, uncached;
        if (levels > 0)
          context = std::make_unique<typename Canvas::Context>(w, h, levels, batch, compact);
        if (cache_mask)
          uncached = std::make_unique<typename Canvas::Context>(w, h, levels, batch, compact);
        // A compact workspace of more than one level writes over its first image.
        const auto upload = [&]() {
          for (int camera = 0; camera < N; ++camera)
            CUDA_CHECK(cudaMemcpyAsync(device[camera], host[camera].data(), bytes, cudaMemcpyHostToDevice, stream));
        };
        for (int frame = 0; frame < 6; ++frame) {
          const bool same_image = frame >= 4;
          for (int camera = 0; camera < N; ++camera) {
            for (size_t i = 0; i < values; ++i) {
              const size_t pixel = i / channels;
              float value = float(int((i * 17 + camera * 131 + frame * 41) % 1279) - 64) / 4.0f;
              if (same_image)
                value = frame == 4 ? 255.0f : float((pixel * 37 + (i % channels) * 85) % 256);
              host[camera][i] = static_cast<T>(value);
              if (i % channels == 3) {
                // Mostly opaque, with holes: in one camera, and in every camera at once, where the
                // blend has nothing to show and stores alpha 0. Without a pyramid there is a
                // partial alpha as well, which has to reach the canvas as the copy would have
                // truncated it. A pyramid gets none: its kernels report every alpha that is
                // neither 0 nor 255, by the thousand. Cameras that hold the same image have the
                // same holes.
                float alpha = same_image || (pixel + camera + frame) % 5 ? 255.0f : 0.0f;
                if (pixel % 11 == 3)
                  alpha = 0.0f;
                else if (pixel % 13 == 5 && levels <= 1)
                  alpha = 100.5f;
                host[camera][i] = static_cast<T>(alpha);
              }
            }
          }
          // Each depth and channel count has a mask of its own: a context that never built the
          // pyramid it keeps must not find the right one in memory an earlier context freed.
          const int mask_shift = (cache_mask ? 0 : frame * 11) + channels * 3 + levels;
          // A kept mask is the same on every frame, so it stays as it is.
          const bool unit_sum = same_image && !cache_mask && Blend::mask_channels > 1;
          for (size_t pixel = 0; pixel < pixels; ++pixel) {
            const auto weight_of = [&](int c) {
              if (pixel % 7 == 0)
                return static_cast<int>(pixel / 7 % N) == c ? 1.0f : 0.0f;
              return float((pixel * Blend::mask_channels + c + mask_shift) % 101) / 100.0f;
            };
            float sum = 1.0f;
            if (unit_sum) {
              sum = 0.0f;
              for (int c = 0; c < Blend::mask_channels; ++c)
                sum += weight_of(c);
            }
            for (int c = 0; c < Blend::mask_channels; ++c)
              mask[pixel * Blend::mask_channels + c] = static_cast<T>(weight_of(c) / sum);
          }
          CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemsetAsync(d_direct, untouched, canvas_bytes, stream));
          CUDA_CHECK(cudaMemsetAsync(d_copied, untouched, canvas_bytes, stream));
          CUDA_CHECK(cudaMemsetAsync(d_rebuilt, untouched, canvas_bytes, stream));
          for (int pass = 0; pass < 2; ++pass) {
            upload();
            if ((pass == 0) == ((frame + channels) % 2 == 0)) {
              ASSERT_EQ(
                  Canvas::to_canvas(
                      pointers,
                      d_pointers,
                      d_mask,
                      direct_canvas,
                      context.get(),
                      channels,
                      w,
                      h,
                      batch,
                      stream,
                      cache_mask),
                  cudaSuccess);
            } else {
              ASSERT_EQ(
                  Canvas::to_flat(
                      pointers, d_pointers, d_mask, d_flat, context.get(), channels, w, h, batch, stream, cache_mask),
                  cudaSuccess);
              ASSERT_EQ(Canvas::copy(d_flat, copied_canvas, channels, w, h, batch, stream), cudaSuccess);
            }
          }
          if (uncached) {
            upload();
            ASSERT_EQ(
                Canvas::to_flat(
                    pointers, d_pointers, d_mask, d_flat, uncached.get(), channels, w, h, batch, stream, false),
                cudaSuccess);
            ASSERT_EQ(Canvas::copy(d_flat, rebuilt_canvas, channels, w, h, batch, stream), cudaSuccess);
          }
          CUDA_CHECK(cudaMemcpyAsync(direct.data(), d_direct, canvas_bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(copied.data(), d_copied, canvas_bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(rebuilt.data(), d_rebuilt, canvas_bytes, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          ASSERT_EQ(std::memcmp(direct.data(), copied.data(), canvas_bytes), 0)
              << "channels=" << channels << " levels=" << levels << " frame=" << frame << " compact=" << compact;
          if (uncached) {
            ASSERT_EQ(std::memcmp(direct.data(), rebuilt.data(), canvas_bytes), 0)
                << "the kept mask pyramid: channels=" << channels << " levels=" << levels << " frame=" << frame
                << " compact=" << compact;
          }
          // The comparison would pass on two canvases neither route had written.
          size_t opaque = 0;
          for (size_t i = 0; i < canvas_bytes; ++i)
            opaque += direct[i] == 255;
          ASSERT_GT(opaque, pixels * batch / 2) << "channels=" << channels << " levels=" << levels;
        }
      }
      for (T* p : device)
        CUDA_CHECK(hm::gpu::free_device_ready(p));
      CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
      CUDA_CHECK(hm::gpu::free_device_ready(d_flat));
      CUDA_CHECK(hm::gpu::free_device_ready(d_pointers));
      CUDA_CHECK(hm::gpu::free_device_ready(d_direct));
      CUDA_CHECK(hm::gpu::free_device_ready(d_copied));
      CUDA_CHECK(hm::gpu::free_device_ready(d_rebuilt));
      CUDA_CHECK(cudaStreamDestroy(stream));
    }
  }
}
} // namespace

TEST(CudaBlendCanvasTest, TwoImagesWriteTheCopiedBlend) {
  check_canvas_blend_is_the_copied_blend<float, 2, Family::Two>(false);
  check_canvas_blend_is_the_copied_blend<__half, 2, Family::Two>(false);
}
TEST(CudaBlendCanvasTest, ThreeImagesWriteTheCopiedBlend) {
  check_canvas_blend_is_the_copied_blend<float, 3, Family::Three>(false);
  check_canvas_blend_is_the_copied_blend<__half, 3, Family::Three>(false);
}
TEST(CudaBlendCanvasTest, NImagesWriteTheCopiedBlend) {
  check_canvas_blend_is_the_copied_blend<float, 2, Family::Many>(false);
  check_canvas_blend_is_the_copied_blend<__half, 2, Family::Many>(false);
  check_canvas_blend_is_the_copied_blend<float, 5, Family::Many>(false);
  check_canvas_blend_is_the_copied_blend<__half, 8, Family::Many>(false);
}
TEST(CudaBlendCanvasTest, CompactWorkspacesWriteTheCopiedBlend) {
  check_canvas_blend_is_the_copied_blend<float, 2, Family::Two>(true);
  check_canvas_blend_is_the_copied_blend<__half, 2, Family::Two>(true);
  check_canvas_blend_is_the_copied_blend<float, 3, Family::Three>(true);
  check_canvas_blend_is_the_copied_blend<__half, 3, Family::Three>(true);
  check_canvas_blend_is_the_copied_blend<float, 4, Family::Many>(true);
  check_canvas_blend_is_the_copied_blend<__half, 6, Family::Many>(true);
}
// The stitchers tell the blend its mask does not change. The context then builds the mask pyramid
// once, in whichever of the two entry points it meets first, and both read it from there on.
TEST(CudaBlendCanvasTest, KeptMaskPyramidServesBothRoutes) {
  check_canvas_blend_is_the_copied_blend<float, 2, Family::Two>(false, /*cache_mask=*/true);
  check_canvas_blend_is_the_copied_blend<__half, 3, Family::Three>(false, /*cache_mask=*/true);
  check_canvas_blend_is_the_copied_blend<float, 5, Family::Many>(false, /*cache_mask=*/true);
  check_canvas_blend_is_the_copied_blend<__half, 2, Family::Two>(true, /*cache_mask=*/true);
  check_canvas_blend_is_the_copied_blend<float, 3, Family::Three>(true, /*cache_mask=*/true);
  check_canvas_blend_is_the_copied_blend<__half, 4, Family::Many>(true, /*cache_mask=*/true);
}

// A canvas has to be the size of the blend: the kernels address it by pixel and write all of it.
TEST(CudaBlendCanvasTest, RejectsACanvasOfAnotherSize) {
  constexpr int w = 16, h = 8, batch = 1, channels = 4;
  const size_t values = static_cast<size_t>(w) * h * batch * channels;
  float *d_image = nullptr, *d_mask = nullptr;
  uchar4* d_canvas = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image, values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_canvas, static_cast<size_t>(w + 1) * (h + 1) * sizeof(uchar4)));
  CUDA_CHECK(cudaMemset(d_image, 0, values * sizeof(float)));
  CUDA_CHECK(cudaMemset(d_mask, 0, values * sizeof(float)));
  const std::uint32_t pitch = w * sizeof(uchar4);
  const CudaSurface<uchar4> fits{d_canvas, w, h, pitch};
  const std::array<CudaSurface<uchar4>, 4> misfits = {
      {{d_canvas, w + 1, h, pitch + 4},
       {d_canvas, w, h + 1, pitch},
       {d_canvas, w, h, pitch - 1},
       {nullptr, w, h, pitch}}};
  {
    CudaBatchLaplacianBlendContext<float> two(w, h, 2, batch);
    CudaBatchLaplacianBlendContext3<float> three(w, h, 2, batch);
    CudaBatchLaplacianBlendContextN<float, 2> many(w, h, 2, batch);
    const std::vector<const float*> images = {d_image, d_image};
    for (const CudaSurface<uchar4>& canvas : misfits) {
      EXPECT_EQ(
          (cudaBatchedLaplacianBlendToCanvas<float, uchar4>(d_image, d_image, d_mask, canvas, two, channels, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedAlphaBlendToCanvas<float, uchar4>(d_image, d_image, d_mask, canvas, w, h, channels, batch, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedLaplacianBlendToCanvas3<float, uchar4>(
              d_image, d_image, d_image, d_mask, canvas, three, channels, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedAlphaBlendToCanvas3<float, uchar4>(
              d_image, d_image, d_image, d_mask, canvas, w, h, channels, batch, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedLaplacianBlendToCanvasN<float, uchar4, float, 2, 4>(images, d_mask, canvas, many, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedAlphaBlendToCanvasN<float, uchar4, float, 2, 4>(
              reinterpret_cast<const float* const*>(d_image), d_mask, canvas, w, h, batch, 0)),
          cudaErrorInvalidValue);
    }
    // Nothing above reached a context, so each is still there to be initialized by a blend.
    EXPECT_FALSE(two.initialized);
    EXPECT_FALSE(three.initialized);
    EXPECT_FALSE(many.initialized);
    // A canvas holds three or four channels.
    for (int unsupported : {1, 2, 5}) {
      EXPECT_EQ(
          (cudaBatchedLaplacianBlendToCanvas<float, uchar4>(d_image, d_image, d_mask, fits, two, unsupported, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedAlphaBlendToCanvas<float, uchar4>(d_image, d_image, d_mask, fits, w, h, unsupported, batch, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedLaplacianBlendToCanvas3<float, uchar4>(
              d_image, d_image, d_image, d_mask, fits, three, unsupported, 0)),
          cudaErrorInvalidValue);
      EXPECT_EQ(
          (cudaBatchedAlphaBlendToCanvas3<float, uchar4>(
              d_image, d_image, d_image, d_mask, fits, w, h, unsupported, batch, 0)),
          cudaErrorInvalidValue);
    }
  }
  CUDA_CHECK(hm::gpu::free_device_ready(d_image));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_canvas));
}

// The last kernel of a blend stores through the output pointer, at any depth, so a null one is
// refused before anything is launched or allocated.
TEST(CudaBlendSmallTest, RejectsANullOutput) {
  constexpr int w = 16, h = 8, batch = 1, channels = 4;
  const size_t bytes = static_cast<size_t>(w) * h * batch * channels * sizeof(float);
  float *d_image = nullptr, *d_mask = nullptr, *d_output = nullptr;
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, bytes));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, bytes));
  CUDA_CHECK(cudaMemset(d_image, 0, bytes));
  CUDA_CHECK(cudaMemset(d_mask, 0, bytes));
  const std::vector<const float*> images = {d_image, d_image};
  for (int levels : {1, 3}) {
    SCOPED_TRACE(testing::Message() << "levels=" << levels);
    CudaBatchLaplacianBlendContext<float> two(w, h, levels, batch);
    CudaBatchLaplacianBlendContext3<float> three(w, h, levels, batch);
    CudaBatchLaplacianBlendContextN<float, 2> many(w, h, levels, batch);
    const auto blend_two = [&](float* output) {
      return cudaBatchedLaplacianBlendWithContext<float, float>(d_image, d_image, d_mask, output, two, channels, 0);
    };
    const auto blend_three = [&](float* output) {
      return cudaBatchedLaplacianBlendWithContext3<float, float>(
          d_image, d_image, d_image, d_mask, output, three, channels, 0);
    };
    const auto blend_many = [&](float* output) {
      return cudaBatchedLaplacianBlendWithContextN<float, float, 2, 4>(images, d_mask, output, many, 0);
    };
    EXPECT_EQ(blend_two(nullptr), cudaErrorInvalidValue);
    EXPECT_EQ(blend_three(nullptr), cudaErrorInvalidValue);
    EXPECT_EQ(blend_many(nullptr), cudaErrorInvalidValue);
    // Nothing above reached a context, so each is still there for a blend with somewhere to go.
    // `initialized` is the last thing a blend sets, and would stay false after one that had
    // allocated its pyramid before it refused.
    EXPECT_FALSE(two.initialized);
    EXPECT_FALSE(three.initialized);
    EXPECT_FALSE(many.initialized);
    EXPECT_EQ(two.allocation_size, 0u);
    EXPECT_EQ(three.allocation_size, 0u);
    EXPECT_EQ(many.allocation_size, 0u);
    EXPECT_EQ(blend_two(d_output), cudaSuccess);
    EXPECT_EQ(blend_three(d_output), cudaSuccess);
    EXPECT_EQ(blend_many(d_output), cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  CUDA_CHECK(hm::gpu::free_device_ready(d_image));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_output));
}

// -----------------------------------------------------------------------------
// One level: the blend goes straight to the caller's output and the context keeps none of it.
namespace {
// What a diagnostic shows for that level comes from cudaMaterializeLaplacianPyramids(), which
// runs the blend kernel again over the same images and mask, into a buffer of the context's own.
// That has to be the output, byte for byte, and each image is its own Laplacian.
template <typename T>
void check_one_level_materialize() {
  constexpr int w = 37, h = 21, batch = 2;
  for (int channels : {3, 4}) {
    const size_t pixels = static_cast<size_t>(w) * h;
    const size_t values = pixels * batch * channels, bytes = values * sizeof(T);
    std::vector<T> left(values), right(values), mask(pixels), output(values), level(values);
    for (size_t i = 0; i < values; ++i) {
      left[i] = static_cast<T>(float((i * 17 + 5) % 1024) / 4.0f);
      right[i] = static_cast<T>(float((i * 31 + 9) % 1024) / 4.0f);
      if (channels == 4 && i % 4 == 3) {
        left[i] = static_cast<T>(float(i % 5 ? 255 : 0));
        right[i] = static_cast<T>(float(i % 7 ? 255 : 0));
      }
    }
    for (size_t i = 0; i < mask.size(); ++i)
      mask[i] = static_cast<T>(float(i % 101) / 100.0f);
    T *d_left = nullptr, *d_right = nullptr, *d_mask = nullptr, *d_output = nullptr;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(hm::gpu::allocate_device_ready(&d_left, bytes));
    CUDA_CHECK(hm::gpu::allocate_device_ready(&d_right, bytes));
    CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(T)));
    CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_left, left.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_right, right.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(T), cudaMemcpyHostToDevice));
    {
      CudaBatchLaplacianBlendContext<T> context(w, h, 1, batch);
      ASSERT_EQ(
          (cudaBatchedLaplacianBlendWithContext<T, float>(
              d_left, d_right, d_mask, d_output, context, channels, stream, false)),
          cudaSuccess);
      ASSERT_EQ(context.allocation_size, 0u);
      ASSERT_EQ(context.d_blend[0], nullptr);
      ASSERT_EQ((cudaMaterializeLaplacianPyramids<T, float>(context, channels, stream)), cudaSuccess);
      // The blended level and a Laplacian for each image, every one the size of the images.
      ASSERT_EQ(context.allocation_size, 3 * bytes);
      ASSERT_NE(context.d_blend[0], nullptr);
      ASSERT_NE(context.d_blend[0], d_output);
      const auto expect_level = [&](const T* d_level, const std::vector<T>& expected, const char* what) {
        CUDA_CHECK(cudaMemcpyAsync(level.data(), d_level, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        EXPECT_EQ(std::memcmp(level.data(), expected.data(), bytes), 0) << what << ", channels=" << channels;
      };
      CUDA_CHECK(cudaMemcpyAsync(output.data(), d_output, bytes, cudaMemcpyDeviceToHost, stream));
      expect_level(context.d_blend[0], output, "blend");
      expect_level(context.d_lap1[0], left, "lap1");
      expect_level(context.d_lap2[0], right, "lap2");
      // The buffers stay with the context, so a second call has nothing to allocate.
      ASSERT_EQ((cudaMaterializeLaplacianPyramids<T, float>(context, channels, stream)), cudaSuccess);
      ASSERT_EQ(context.allocation_size, 3 * bytes);
      // They are sized for the channels the context blended at, as the images it reads are. At
      // another count the kernels would run past the end of all of them.
      EXPECT_EQ(
          (cudaMaterializeLaplacianPyramids<T, float>(context, channels == 3 ? 4 : 3, stream)), cudaErrorInvalidValue);
      EXPECT_EQ(context.allocation_size, 3 * bytes);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(hm::gpu::free_device_ready(d_left));
    CUDA_CHECK(hm::gpu::free_device_ready(d_right));
    CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
    CUDA_CHECK(hm::gpu::free_device_ready(d_output));
    CUDA_CHECK(cudaStreamDestroy(stream));
  }
}
} // namespace

TEST(CudaBlendSmallTest, OneLevelMaterializeRebuildsTheBlend) {
  check_one_level_materialize<float>();
  check_one_level_materialize<__half>();
}

// -----------------------------------------------------------------------------
// The ...Remapped entry points: the alpha composite reads each camera through its remap maps,
// where the others blend buffers a remap filled first.
namespace {
// Host data on the device for as long as a check runs.
template <typename V>
class OnDevice {
 public:
  explicit OnDevice(const std::vector<V>& host) : OnDevice(host.size()) {
    if (data_ && cudaMemcpy(data_, host.data(), bytes_, cudaMemcpyHostToDevice) != cudaSuccess)
      release();
  }
  // Zeroed.
  explicit OnDevice(size_t count) : bytes_(count * sizeof(V)) {
    if (hm::gpu::allocate_device_ready(&data_, bytes_) != cudaSuccess) {
      data_ = nullptr;
    } else if (cudaMemset(data_, 0, bytes_) != cudaSuccess) {
      release();
    }
  }
  OnDevice(const OnDevice&) = delete;
  OnDevice& operator=(const OnDevice&) = delete;
  ~OnDevice() {
    release();
  }
  V* get() const {
    return static_cast<V*>(data_);
  }
  std::vector<V> download() const {
    std::vector<V> host(bytes_ / sizeof(V));
    if (!data_ || cudaMemcpy(host.data(), data_, bytes_, cudaMemcpyDeviceToHost) != cudaSuccess)
      host.clear();
    return host;
  }

 private:
  void release() {
    hm::gpu::free_device_ready(data_);
    data_ = nullptr;
  }
  void* data_ = nullptr;
  size_t bytes_ = 0;
};

// Frame pixels of each input type: colours across the type's range, and an alpha that is opaque
// for most, transparent for some and neither for a few - below zero included, where the type can
// hold one, since the kernels do not all read that the same way. About one colour in thirty-two
// is a negative zero: the blend of the buffers makes a positive one of it wherever a camera is
// alone, and a blend that copies that camera's pixel has to as well. The positive zero is still
// among the rest.
float frame_colour(std::mt19937& rng) {
  const int step = static_cast<int>(rng() % 1209);
  return step < 38 ? -0.0f : (step - 46) * 0.25f;
}
float frame_alpha(std::mt19937& rng) {
  const unsigned pick = rng() % 20;
  return pick < 14 ? 255.0f : (pick < 18 ? 0.0f : (pick == 18 ? -1.0f : 3.5f));
}
void frame_pixel(std::mt19937& rng, uchar4& p) {
  const unsigned bits = rng();
  const unsigned pick = rng() % 20;
  p.x = static_cast<unsigned char>(bits);
  p.y = static_cast<unsigned char>(bits >> 8);
  p.z = static_cast<unsigned char>(bits >> 16);
  p.w = pick < 14 ? 255 : (pick < 18 ? 0 : static_cast<unsigned char>(bits >> 24));
}
void frame_pixel(std::mt19937& rng, float4& p) {
  p.x = frame_colour(rng);
  p.y = frame_colour(rng);
  p.z = frame_colour(rng);
  p.w = frame_alpha(rng);
}
void frame_pixel(std::mt19937& rng, half4& p) {
  p.x = __float2half(frame_colour(rng));
  p.y = __float2half(frame_colour(rng));
  p.z = __float2half(frame_colour(rng));
  p.w = __float2half(frame_alpha(rng));
}
void frame_pixel(std::mt19937& rng, Rgb10A2& p) {
  p.value = rng();
}

// What the frames of a scene hold for alpha. The level 0 kernels of two and of three cameras
// print a line for every pixel they blend to an alpha that is neither 0 nor 255, and the float
// downsamples one for every such block (PRINT_STRANGE_ALPHAS in cudaBlend.cu and cudaBlend3.cu).
// Frames as frame_pixel() draws them make that tens of megabytes over the pyramids below, and
// bazel does not show the log of a failed test that is over one. The N-camera kernels and the
// single pass of one level print nothing.
enum class FrameAlphas {
  // As drawn: about one pixel in ten holds an alpha that is neither 0 nor 255.
  kAsDrawn,
  // 0, 255, and the -1 a floating-point frame draws. Three cameras take an alpha at or below zero
  // for no pixel of theirs: they blend it to 0 or to another camera's 255, and print nothing.
  kNoneBetween,
  // 0 and 255 only. Two cameras hand an alpha below zero on as it is, and print it.
  kWhole,
};
constexpr FrameAlphas pyramid_alphas(Family family) {
  return family == Family::Two ? FrameAlphas::kWhole
                               : (family == Family::Three ? FrameAlphas::kNoneBetween : FrameAlphas::kAsDrawn);
}

// Makes a drawn alpha one that `alphas` allows, with no draw of its own: the frames are the same
// ones otherwise, and so are the maps and the mask that are drawn after them.
float settled_alpha(float alpha, FrameAlphas alphas) {
  if (alphas == FrameAlphas::kAsDrawn || alpha == 0.0f || alpha == 255.0f)
    return alpha;
  if (alpha > 0.0f)
    return 255.0f;
  return alphas == FrameAlphas::kWhole ? 0.0f : alpha;
}
void settle_alpha(uchar4& p, FrameAlphas alphas) {
  if (alphas != FrameAlphas::kAsDrawn)
    p.w = p.w < 128 ? 0 : 255;
}
void settle_alpha(float4& p, FrameAlphas alphas) {
  p.w = settled_alpha(p.w, alphas);
}
void settle_alpha(half4& p, FrameAlphas alphas) {
  p.w = __float2half(settled_alpha(__half2float(p.w), alphas));
}
// A packed pixel has no alpha a kernel reads: it is opaque wherever a map reaches it.
void settle_alpha(Rgb10A2&, FrameAlphas) {}

float frame_alpha_of(const float4& p) {
  return p.w;
}
float frame_alpha_of(const half4& p) {
  return __half2float(p.w);
}
void set_frame_alpha(float4& p, float alpha) {
  p.w = alpha;
}
void set_frame_alpha(half4& p, float alpha) {
  p.w = __float2half(alpha);
}

// Whether a kernel that takes this pixel as it stands has a negative zero to make positive: an
// opaque pixel with such a colour. Only the floating-point inputs can hold one.
bool is_negative_zero(float v) {
  return v == 0.0f && std::signbit(v);
}
bool has_negative_zero(const float4& p) {
  return p.w == 255.0f && (is_negative_zero(p.x) || is_negative_zero(p.y) || is_negative_zero(p.z));
}
bool has_negative_zero(const half4& p) {
  return has_negative_zero(float4{__half2float(p.x), __half2float(p.y), __half2float(p.z), __half2float(p.w)});
}
bool has_negative_zero(const uchar4&) {
  return false;
}
bool has_negative_zero(const Rgb10A2&) {
  return false;
}

// A camera as a stitcher holds it. Each has frames of a size and a row padding of its own, so a
// kernel that reads one camera's frames with another's geometry reads the wrong pixel.
template <typename T_in>
struct RemappedCamera {
  int frameW = 0, frameH = 0, remapW = 0, remapH = 0, offsetX = 0, offsetY = 0;
  std::uint32_t pitch = 0;
  std::unique_ptr<OnDevice<unsigned char>> frames;
  // The same frames with the batch turned by one: other frames for the same maps, with no draw
  // of their own.
  std::unique_ptr<OnDevice<unsigned char>> otherFrames;
  // The frames on the host, for a scene that changes a pixel and uploads them again.
  std::vector<unsigned char> hostFrames;
  // The maps as given, and with every entry that leaves the frame made the unmapped marker.
  std::unique_ptr<OnDevice<unsigned short>> mapX, mapY, markedX, markedY;
  // The maps as given, on the host: what a lone-tap table is built from.
  std::vector<unsigned short> hostMapX, hostMapY;

  CudaSurface<T_in> surface(bool other_frames = false) const {
    return CudaSurface<T_in>{
        reinterpret_cast<T_in*>((other_frames ? otherFrames : frames)->get()),
        static_cast<std::uint32_t>(frameW),
        static_cast<std::uint32_t>(frameH),
        pitch};
  }
  RemapSource<T_in> source(int outside_alpha, bool other_frames = false) const {
    return RemapSource<T_in>{
        surface(other_frames), mapX->get(), mapY->get(), offsetX, offsetY, remapW, remapH, outside_alpha};
  }
  // The pixel of the batch's first frame a canvas position reads, in hostFrames, or nullptr where
  // this camera has none for it.
  unsigned char* first_frame_pixel(int x, int y) {
    const int gx = x - offsetX, gy = y - offsetY;
    if (gx < 0 || gy < 0 || gx >= remapW || gy >= remapH)
      return nullptr;
    const size_t entry = static_cast<size_t>(gy) * remapW + gx;
    const int fx = hostMapX[entry], fy = hostMapY[entry];
    if (fx >= frameW || fy >= frameH)
      return nullptr;
    return hostFrames.data() + static_cast<size_t>(fy) * pitch + fx * sizeof(T_in);
  }
  HostRemapMaps host_maps() const {
    return HostRemapMaps{hostMapX.data(), hostMapY.data(), offsetX, offsetY, remapW, remapH};
  }
};

constexpr int kRemappedW = 83, kRemappedH = 45, kRemappedBatch = 2;

// The first camera hangs off the top left of the canvas and the last off the bottom right; the
// rest land where the seed puts them, over each other and over nothing. A map entry is a frame
// position, the unmapped marker, or one that leaves the frame by a column, by a row, or by a
// marker in one coordinate only.
template <typename T_in>
RemappedCamera<T_in> make_remapped_camera(
    int index,
    int cameras,
    std::mt19937& rng,
    FrameAlphas alphas = FrameAlphas::kAsDrawn) {
  RemappedCamera<T_in> camera;
  camera.frameW = 40 + 3 * index;
  camera.frameH = 31 + 2 * index;
  // Padded by whole pixels of the widest input: a float4 has to sit on sixteen bytes.
  camera.pitch = static_cast<std::uint32_t>(camera.frameW * sizeof(T_in) + 16 * (index % 3));
  camera.remapW = 44 + static_cast<int>(rng() % 20);
  camera.remapH = 30 + static_cast<int>(rng() % 14);
  if (index == 0) {
    camera.offsetX = -7;
    camera.offsetY = -4;
  } else if (index == cameras - 1) {
    camera.offsetX = kRemappedW - camera.remapW + 11;
    camera.offsetY = kRemappedH - camera.remapH + 6;
  } else {
    camera.offsetX = static_cast<int>(rng() % (kRemappedW - 20)) - 10;
    camera.offsetY = static_cast<int>(rng() % (kRemappedH - 10)) - 6;
  }

  std::vector<unsigned char> frames(static_cast<size_t>(camera.pitch) * camera.frameH * kRemappedBatch, 0x5A);
  for (int b = 0; b < kRemappedBatch; ++b) {
    for (int y = 0; y < camera.frameH; ++y) {
      unsigned char* row = frames.data() + (static_cast<size_t>(b) * camera.frameH + y) * camera.pitch;
      for (int x = 0; x < camera.frameW; ++x) {
        T_in pixel;
        frame_pixel(rng, pixel);
        settle_alpha(pixel, alphas);
        std::memcpy(row + x * sizeof(T_in), &pixel, sizeof(T_in));
      }
    }
  }
  camera.frames = std::make_unique<OnDevice<unsigned char>>(frames);
  const size_t frame_bytes = static_cast<size_t>(camera.pitch) * camera.frameH;
  std::vector<unsigned char> turned(frames.size());
  for (int b = 0; b < kRemappedBatch; ++b) {
    std::memcpy(turned.data() + b * frame_bytes, frames.data() + ((b + 1) % kRemappedBatch) * frame_bytes, frame_bytes);
  }
  camera.otherFrames = std::make_unique<OnDevice<unsigned char>>(turned);
  camera.hostFrames = std::move(frames);

  const size_t entries = static_cast<size_t>(camera.remapW) * camera.remapH;
  std::vector<unsigned short> mapX(entries), mapY(entries);
  for (size_t i = 0; i < entries; ++i) {
    mapX[i] = static_cast<unsigned short>(rng() % camera.frameW);
    mapY[i] = static_cast<unsigned short>(rng() % camera.frameH);
    switch (rng() % 24) {
      case 0:
      case 1:
        mapX[i] = mapY[i] = 65535;
        break;
      case 2:
        mapX[i] = static_cast<unsigned short>(camera.frameW + rng() % 3);
        break;
      case 3:
        mapY[i] = static_cast<unsigned short>(camera.frameH + rng() % 3);
        break;
      case 4:
        mapY[i] = 65535;
        break;
      case 5:
        mapX[i] = 65535;
        break;
      default:
        break;
    }
  }
  std::vector<unsigned short> markedX = mapX, markedY = mapY;
  for (size_t i = 0; i < entries; ++i) {
    if (mapX[i] >= camera.frameW || mapY[i] >= camera.frameH)
      markedX[i] = markedY[i] = 65535;
  }
  camera.mapX = std::make_unique<OnDevice<unsigned short>>(mapX);
  camera.mapY = std::make_unique<OnDevice<unsigned short>>(mapY);
  camera.hostMapX = mapX;
  camera.hostMapY = mapY;
  camera.markedX = std::make_unique<OnDevice<unsigned short>>(markedX);
  camera.markedY = std::make_unique<OnDevice<unsigned short>>(markedY);
  return camera;
}

// A weight strictly between none and all: sixty-fourths, which a float product with a frame value
// holds exactly, and for one draw in four sixty-firsts, which it does not. With exact products a
// kernel that fused the multiply into the add another way would store the same bits, and the
// comparison with the blend of the buffers would not see it.
float mixed_weight(std::mt19937& rng) {
  const unsigned k = 1 + rng() % 63;
  return k % 4 == 0 ? static_cast<float>(k) / 61.0f : static_cast<float>(k) / 64.0f;
}

// One camera with all the weight at about half the pixels, none with any at a tenth, one with a
// weight that is not 1 and the rest with none at another tenth, and a mix elsewhere. Two cameras
// share one weight.
std::vector<float> make_remapped_mask(int cameras, Family family, std::mt19937& rng) {
  const size_t pixels = static_cast<size_t>(kRemappedW) * kRemappedH;
  if (family == Family::Two) {
    std::vector<float> mask(pixels);
    for (float& m : mask) {
      const unsigned pick = rng() % 10;
      m = pick < 3 ? 0.0f : (pick < 6 ? 1.0f : mixed_weight(rng));
    }
    return mask;
  }
  std::vector<float> mask(pixels * cameras, 0.0f);
  for (size_t i = 0; i < pixels; ++i) {
    float* weights = mask.data() + i * cameras;
    const unsigned pick = rng() % 10;
    if (pick < 5) {
      weights[rng() % cameras] = 1.0f;
    } else if (pick == 5) {
      weights[rng() % cameras] = 0.25f;
    } else if (pick > 6) {
      for (int c = 0; c < cameras; ++c)
        weights[c] = (rng() % 3 == 0) ? 0.0f : mixed_weight(rng);
    }
  }
  return mask;
}

template <typename T>
std::vector<T> as_scalars(const std::vector<float>& values) {
  std::vector<T> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    if constexpr (std::is_same_v<T, __half>) {
      out[i] = __float2half(values[i]);
    } else {
      out[i] = values[i];
    }
  }
  return out;
}

// The blend of the remapped cameras must be, bit for bit, the blend of buffers the cameras were
// remapped into first: zero outside each camera's remap grid, as a stitcher keeps them.
//
// `outside_alpha` picks the remap to match; see RemapSource. 255 is
// batched_remap_kernel_ex_offset() as it is. 0 is the three-camera fused remap, which leaves a
// pixel transparent black wherever its map entry leaves the frame - what
// batched_remap_kernel_ex_offset() does for the unmapped marker, so that kernel stands in for it
// over maps with every such entry marked.
//
// The same blend runs with other lone-tap tables. One with no taps and one whose taps name a
// camera the blend does not have must change nothing: a tap is a shortcut, and a kernel that
// cannot take it goes by the mask and the maps. One whose taps point at other pixels of the
// right camera must change the image: the shortcut is taken where there is one. And the blend
// runs into an 8-bit canvas where the input is 8-bit.
template <typename T_in, typename T_compute, int N, Family family>
void check_remapped_blend_is_the_blend_of_the_remapped(int outside_alpha) {
  using T = BaseScalar_t<T_compute>;
  constexpr int channels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  constexpr int w = kRemappedW, h = kRemappedH, batch = kRemappedBatch;
  const size_t pixels = static_cast<size_t>(w) * h;
  const size_t values = pixels * batch * channels;
  SCOPED_TRACE(
      "cameras=" + std::to_string(N) + " channels=" + std::to_string(channels) +
      " outside_alpha=" + std::to_string(outside_alpha) + " input bytes=" + std::to_string(sizeof(T_in)) +
      " scalar bytes=" + std::to_string(sizeof(T)));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  std::mt19937 rng(20240611u + 97u * N + 7u * channels + static_cast<unsigned>(sizeof(T_in) + sizeof(T)));
  std::vector<RemappedCamera<T_in>> cameras;
  for (int i = 0; i < N; ++i)
    cameras.push_back(make_remapped_camera<T_in>(i, N, rng));
  const std::vector<float> weights = make_remapped_mask(N, family, rng);
  std::vector<unsigned char> lone;
  if (family == Family::Two) {
    lone = cudaLoneCameraMap(weights.data(), pixels);
  } else if (family == Family::Three) {
    lone = cudaLoneCameraMap3(weights.data(), pixels);
  } else {
    lone = cudaLoneCameraMapN(weights.data(), pixels, N);
  }
  // The map has to have something to say, and somewhere to say nothing.
  ASSERT_GT(std::count(lone.begin(), lone.end(), kNoLoneCamera), 0);
  ASSERT_GT(std::count(lone.begin(), lone.end(), static_cast<unsigned char>(N - 1)), 0);
  std::vector<HostRemapMaps> host_maps;
  for (const RemappedCamera<T_in>& camera : cameras)
    host_maps.push_back(camera.host_maps());
  const std::vector<int> taps = cudaLoneTaps(lone.data(), w, h, host_maps.data(), N);
  // So does the table: taps inside a frame, taps that leave it, and lone cameras with no tap. And
  // where the frames can hold one, taps on an opaque pixel with a negative zero for a colour,
  // which the blend of the buffers stores as a positive one.
  std::vector<std::vector<unsigned char>> frame_bytes;
  for (const RemappedCamera<T_in>& camera : cameras)
    frame_bytes.push_back(camera.frames->download());
  std::vector<int> stray_taps = taps, moved_taps = taps;
  size_t inside = 0, outside = 0, untapped = 0, negative_zeros = 0;
  for (size_t i = 0; i < pixels; ++i) {
    if (taps[i] == kNoLoneTap) {
      untapped += lone[i] != kNoLoneCamera;
      continue;
    }
    const int c = lone_tap_camera(taps[i]);
    ASSERT_EQ(c, lone[i]);
    const int x = lone_tap_x(taps[i]), y = lone_tap_y(taps[i]);
    stray_taps[i] = lone_tap(kLoneTapCameraLimit - 1, x, y);
    if (x < cameras[c].frameW && y < cameras[c].frameH) {
      ++inside;
      moved_taps[i] = lone_tap(c, (x + 1) % cameras[c].frameW, (y + 1) % cameras[c].frameH);
      for (int b = 0; b < batch; ++b) {
        T_in pixel;
        std::memcpy(
            &pixel,
            frame_bytes[c].data() + (static_cast<size_t>(b) * cameras[c].frameH + y) * cameras[c].pitch +
                x * sizeof(T_in),
            sizeof(T_in));
        negative_zeros += has_negative_zero(pixel);
      }
    } else {
      ++outside;
    }
  }
  ASSERT_GT(inside, 0u);
  ASSERT_GT(outside, 0u);
  ASSERT_GT(untapped, 0u);
  if constexpr (std::is_same_v<T_in, float4> || std::is_same_v<T_in, half4>) {
    ASSERT_GT(negative_zeros, 0u);
  }
  const OnDevice<T> d_mask(as_scalars<T>(weights));
  const OnDevice<int> d_taps(taps);
  const OnDevice<int> d_no_taps(std::vector<int>(pixels, kNoLoneTap));
  const OnDevice<int> d_stray_taps(stray_taps);
  const OnDevice<int> d_moved_taps(moved_taps);

  // The reference: remap, then blend.
  std::vector<std::unique_ptr<OnDevice<T>>> remapped;
  std::vector<const T*> pointers;
  for (int i = 0; i < N; ++i) {
    remapped.push_back(std::make_unique<OnDevice<T>>(values));
    pointers.push_back(remapped.back()->get());
    const RemappedCamera<T_in>& camera = cameras[i];
    const CudaSurface<T_compute> dest{
        reinterpret_cast<T_compute*>(remapped.back()->get()),
        static_cast<std::uint32_t>(w),
        static_cast<std::uint32_t>(h),
        static_cast<std::uint32_t>(w * sizeof(T_compute))};
    CUDA_CHECK((batched_remap_kernel_ex_offset<T_in, T_compute>(
        camera.surface(),
        dest,
        outside_alpha == 0 ? camera.markedX->get() : camera.mapX->get(),
        outside_alpha == 0 ? camera.markedY->get() : camera.mapY->get(),
        T_in{},
        batch,
        camera.remapW,
        camera.remapH,
        camera.offsetX,
        camera.offsetY,
        /*no_unmapped_write=*/false,
        stream)));
  }
  const OnDevice<const T*> d_pointers(pointers);
  const OnDevice<T> d_expected(values);
  if constexpr (family == Family::Two) {
    CUDA_CHECK((cudaBatchedAlphaBlend<T, float>(
        pointers[0], pointers[1], d_mask.get(), d_expected.get(), w, h, channels, batch, stream)));
  } else if constexpr (family == Family::Three) {
    CUDA_CHECK((cudaBatchedAlphaBlend3<T, float>(
        pointers[0], pointers[1], pointers[2], d_mask.get(), d_expected.get(), w, h, channels, batch, stream)));
  } else {
    CUDA_CHECK((cudaBatchedAlphaBlendN<T, float, N, channels>(
        d_pointers.get(), d_mask.get(), d_expected.get(), w, h, batch, stream)));
  }

  // The same in one pass.
  const auto blend = [&](const int* lone_taps, T* output) -> cudaError_t {
    if constexpr (family == Family::Two) {
      return cudaBatchedAlphaBlendRemapped<T_in, T_compute>(
          cameras[0].source(outside_alpha),
          cameras[1].source(outside_alpha),
          d_mask.get(),
          lone_taps,
          output,
          w,
          h,
          batch,
          stream);
    } else if constexpr (family == Family::Three) {
      return cudaBatchedAlphaBlendRemapped3<T_in, T_compute>(
          cameras[0].source(outside_alpha),
          cameras[1].source(outside_alpha),
          cameras[2].source(outside_alpha),
          d_mask.get(),
          lone_taps,
          output,
          w,
          h,
          batch,
          stream);
    } else {
      RemapSources<T_in, N> sources{};
      for (int i = 0; i < N; ++i)
        sources.image[i] = cameras[i].source(outside_alpha);
      return cudaBatchedAlphaBlendRemappedN<T_in, T_compute, N>(
          sources, d_mask.get(), lone_taps, output, w, h, batch, stream);
    }
  };
  const OnDevice<T> d_gathered(values), d_untapped(values), d_stray(values), d_moved(values);
  CUDA_CHECK(blend(d_taps.get(), d_gathered.get()));
  CUDA_CHECK(blend(d_no_taps.get(), d_untapped.get()));
  CUDA_CHECK(blend(d_stray_taps.get(), d_stray.get()));
  CUDA_CHECK(blend(d_moved_taps.get(), d_moved.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::vector<T> expected = d_expected.download();
  const std::vector<T> gathered = d_gathered.download();
  const std::vector<T> untapped_blend = d_untapped.download();
  const std::vector<T> stray = d_stray.download();
  const std::vector<T> moved = d_moved.download();
  ASSERT_EQ(expected.size(), values);
  ASSERT_EQ(gathered.size(), values);
  ASSERT_EQ(untapped_blend.size(), values);
  ASSERT_EQ(stray.size(), values);
  ASSERT_EQ(moved.size(), values);
  // The reference has to have had something to get wrong: pixels that are not zero.
  ASSERT_FALSE(std::all_of(expected.begin(), expected.end(), [](const T& v) {
    T zero{};
    return std::memcmp(&v, &zero, sizeof(T)) == 0;
  }));
  EXPECT_EQ(0, std::memcmp(expected.data(), gathered.data(), values * sizeof(T)))
      << "the remapped blend differs from the blend of the remapped";
  EXPECT_EQ(0, std::memcmp(expected.data(), untapped_blend.data(), values * sizeof(T)))
      << "the remapped blend differs without lone taps";
  // With N_IMAGES at the limit every camera a tap can name is one the blend has.
  if (N < kLoneTapCameraLimit) {
    EXPECT_EQ(0, std::memcmp(expected.data(), stray.data(), values * sizeof(T)))
        << "the remapped blend took a tap that names a camera it does not have";
  }
  EXPECT_NE(0, std::memcmp(expected.data(), moved.data(), values * sizeof(T)))
      << "the remapped blend ignores its lone taps";

  if constexpr (std::is_same_v<T_in, uchar4>) {
    constexpr std::uint32_t pitch = w * sizeof(uchar4) + 12;
    constexpr unsigned char untouched = 0xA5;
    const size_t canvas_bytes = static_cast<size_t>(pitch) * h * batch;
    const OnDevice<unsigned char> d_direct(std::vector<unsigned char>(canvas_bytes, untouched));
    const OnDevice<unsigned char> d_copied(std::vector<unsigned char>(canvas_bytes, untouched));
    const auto canvas = [&](const OnDevice<unsigned char>& bytes) {
      return CudaSurface<uchar4>{
          reinterpret_cast<uchar4*>(bytes.get()), static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), pitch};
    };
    const CudaSurface<T_compute> flat{
        reinterpret_cast<T_compute*>(d_expected.get()),
        static_cast<std::uint32_t>(w),
        static_cast<std::uint32_t>(h),
        static_cast<std::uint32_t>(w * sizeof(T_compute))};
    CUDA_CHECK((copy_roi_batched<T_compute, uchar4>(flat, w, h, 0, 0, canvas(d_copied), 0, 0, batch, stream)));
    if constexpr (family == Family::Two) {
      CUDA_CHECK((cudaBatchedAlphaBlendRemappedToCanvas<T_in, T_compute, uchar4>(
          cameras[0].source(outside_alpha),
          cameras[1].source(outside_alpha),
          d_mask.get(),
          d_taps.get(),
          canvas(d_direct),
          w,
          h,
          batch,
          stream)));
    } else if constexpr (family == Family::Three) {
      CUDA_CHECK((cudaBatchedAlphaBlendRemappedToCanvas3<T_in, T_compute, uchar4>(
          cameras[0].source(outside_alpha),
          cameras[1].source(outside_alpha),
          cameras[2].source(outside_alpha),
          d_mask.get(),
          d_taps.get(),
          canvas(d_direct),
          w,
          h,
          batch,
          stream)));
    } else {
      RemapSources<T_in, N> sources{};
      for (int i = 0; i < N; ++i)
        sources.image[i] = cameras[i].source(outside_alpha);
      CUDA_CHECK((cudaBatchedAlphaBlendRemappedToCanvasN<T_in, T_compute, uchar4, N>(
          sources, d_mask.get(), d_taps.get(), canvas(d_direct), w, h, batch, stream)));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<unsigned char> direct = d_direct.download(), copied = d_copied.download();
    ASSERT_EQ(direct.size(), canvas_bytes);
    ASSERT_EQ(copied.size(), canvas_bytes);
    EXPECT_EQ(direct, copied) << "the canvas the remapped blend wrote differs from the copied blend";
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// Every pixel type pair the entry points are compiled for; see CUPANO_REMAPPED_ALPHA_PAIRS.
template <int N, Family family>
void check_remapped_blends(int outside_alpha) {
  check_remapped_blend_is_the_blend_of_the_remapped<uchar4, float3, N, family>(outside_alpha);
  check_remapped_blend_is_the_blend_of_the_remapped<uchar4, float4, N, family>(outside_alpha);
  check_remapped_blend_is_the_blend_of_the_remapped<uchar4, half3, N, family>(outside_alpha);
  check_remapped_blend_is_the_blend_of_the_remapped<float4, float4, N, family>(outside_alpha);
  check_remapped_blend_is_the_blend_of_the_remapped<half4, half4, N, family>(outside_alpha);
  check_remapped_blend_is_the_blend_of_the_remapped<Rgb10A2, half4, N, family>(outside_alpha);
}

// What the ...Remapped entry points turn away rather than launch over: a camera with no frames,
// without a map or with a negative grid, a missing mask, table or output, an image or a batch of
// nothing, and a canvas that is not the blend's size or whose rows are too short for its pixels.
template <int N, Family family>
void check_remapped_blend_refusals() {
  SCOPED_TRACE("cameras=" + std::to_string(N));
  using T_in = uchar4;
  using T_compute = float4;
  constexpr int w = kRemappedW, h = kRemappedH, batch = kRemappedBatch;
  const size_t pixels = static_cast<size_t>(w) * h;
  std::mt19937 rng(8191u + N);
  std::vector<RemappedCamera<T_in>> cameras;
  for (int i = 0; i < N; ++i)
    cameras.push_back(make_remapped_camera<T_in>(i, N, rng));
  const OnDevice<float> d_mask(pixels * (family == Family::Two ? 1 : N));
  const OnDevice<int> d_taps(std::vector<int>(pixels, kNoLoneTap));
  const OnDevice<float> d_output(pixels * batch * 4);
  const OnDevice<uchar4> d_canvas(pixels * batch);

  struct Arguments {
    std::array<RemapSource<T_in>, N> cameras;
    const float* mask;
    const int* taps;
    float* output;
    CudaSurface<uchar4> canvas;
    int width, height, batch;
  };
  Arguments good{};
  for (int i = 0; i < N; ++i)
    good.cameras[i] = cameras[i].source(255);
  good.mask = d_mask.get();
  good.taps = d_taps.get();
  good.output = d_output.get();
  good.canvas = CudaSurface<uchar4>{
      d_canvas.get(),
      static_cast<std::uint32_t>(w),
      static_cast<std::uint32_t>(h),
      static_cast<std::uint32_t>(w * sizeof(uchar4))};
  good.width = w;
  good.height = h;
  good.batch = batch;

  const auto blend = [](const Arguments& a) -> cudaError_t {
    if constexpr (family == Family::Two) {
      return cudaBatchedAlphaBlendRemapped<T_in, T_compute>(
          a.cameras[0], a.cameras[1], a.mask, a.taps, a.output, a.width, a.height, a.batch, nullptr);
    } else if constexpr (family == Family::Three) {
      return cudaBatchedAlphaBlendRemapped3<T_in, T_compute>(
          a.cameras[0], a.cameras[1], a.cameras[2], a.mask, a.taps, a.output, a.width, a.height, a.batch, nullptr);
    } else {
      RemapSources<T_in, N> sources{};
      for (int i = 0; i < N; ++i)
        sources.image[i] = a.cameras[i];
      return cudaBatchedAlphaBlendRemappedN<T_in, T_compute, N>(
          sources, a.mask, a.taps, a.output, a.width, a.height, a.batch, nullptr);
    }
  };
  const auto blend_to_canvas = [](const Arguments& a) -> cudaError_t {
    if constexpr (family == Family::Two) {
      return cudaBatchedAlphaBlendRemappedToCanvas<T_in, T_compute, uchar4>(
          a.cameras[0], a.cameras[1], a.mask, a.taps, a.canvas, a.width, a.height, a.batch, nullptr);
    } else if constexpr (family == Family::Three) {
      return cudaBatchedAlphaBlendRemappedToCanvas3<T_in, T_compute, uchar4>(
          a.cameras[0], a.cameras[1], a.cameras[2], a.mask, a.taps, a.canvas, a.width, a.height, a.batch, nullptr);
    } else {
      RemapSources<T_in, N> sources{};
      for (int i = 0; i < N; ++i)
        sources.image[i] = a.cameras[i];
      return cudaBatchedAlphaBlendRemappedToCanvasN<T_in, T_compute, uchar4, N>(
          sources, a.mask, a.taps, a.canvas, a.width, a.height, a.batch, nullptr);
    }
  };
  // What is refused below is refused for the one thing that was changed.
  EXPECT_EQ(cudaSuccess, blend(good));
  EXPECT_EQ(cudaSuccess, blend_to_canvas(good));

  enum Which { kBoth, kFlat, kCanvas };
  const auto expect_refused = [&](const std::string& what, Which which, const std::function<void(Arguments&)>& change) {
    SCOPED_TRACE(what);
    Arguments changed = good;
    change(changed);
    // Turned away by the entry point, that is, and not by a launch that failed. The runtime turns
    // a launch of no blocks away with the same error, and the entry point hands that on, so the
    // status cannot tell the two apart. What an entry point prints about a failed launch can.
    testing::internal::CaptureStderr();
    if (which != kCanvas)
      EXPECT_EQ(cudaErrorInvalidValue, blend(changed));
    if (which != kFlat)
      EXPECT_EQ(cudaErrorInvalidValue, blend_to_canvas(changed));
    EXPECT_EQ("", testing::internal::GetCapturedStderr());
  };
  for (int i = 0; i < N; ++i) {
    const std::string camera = "camera " + std::to_string(i);
    expect_refused(camera + " without frames", kBoth, [i](Arguments& a) { a.cameras[i].src.d_ptr = nullptr; });
    expect_refused(camera + " without a column map", kBoth, [i](Arguments& a) { a.cameras[i].mapX = nullptr; });
    expect_refused(camera + " without a row map", kBoth, [i](Arguments& a) { a.cameras[i].mapY = nullptr; });
    expect_refused(camera + " with a negative grid width", kBoth, [i](Arguments& a) { a.cameras[i].remapW = -1; });
    expect_refused(camera + " with a negative grid height", kBoth, [i](Arguments& a) { a.cameras[i].remapH = -1; });
  }
  expect_refused("no mask", kBoth, [](Arguments& a) { a.mask = nullptr; });
  expect_refused("no lone-tap table", kBoth, [](Arguments& a) { a.taps = nullptr; });
  expect_refused("no width", kBoth, [](Arguments& a) { a.width = 0; });
  expect_refused("no height", kBoth, [](Arguments& a) { a.height = 0; });
  expect_refused("no batch", kBoth, [](Arguments& a) { a.batch = 0; });
  expect_refused("no output", kFlat, [](Arguments& a) { a.output = nullptr; });
  expect_refused("no canvas", kCanvas, [](Arguments& a) { a.canvas.d_ptr = nullptr; });
  expect_refused("a wider canvas", kCanvas, [](Arguments& a) { a.canvas.width += 1; });
  expect_refused("a taller canvas", kCanvas, [](Arguments& a) { a.canvas.height += 1; });
  expect_refused("canvas rows too short", kCanvas, [](Arguments& a) { a.canvas.pitch -= 1; });
  CUDA_CHECK(cudaDeviceSynchronize());
}

// -----------------------------------------------------------------------------
// The Laplacian ...Remapped entry points: a pyramid of more than one level reads its first level
// through the remap maps too, and never has the remapped images in a buffer.

// What the checks below work on: cameras, a mask, the lone-tap table with its variants, and the
// buffers a remap fills for the blend that goes by buffers. It is what
// check_remapped_blend_is_the_blend_of_the_remapped() sets up for itself.
template <typename T_in, typename T_compute, int N, Family family>
struct RemappedScene {
  using T = BaseScalar_t<T_compute>;
  using Context = typename ExtentBlend<T, N, family>::Context;
  static constexpr int channels = static_cast<int>(sizeof(T_compute) / sizeof(T));
  static constexpr int w = kRemappedW, h = kRemappedH, batch = kRemappedBatch;
  static constexpr size_t pixels = static_cast<size_t>(w) * h;
  static constexpr size_t values = pixels * batch * channels;

  int outside_alpha = 255;
  // A camera the entry points are handed without one of the things it is read through, or -1.
  enum class Missing { ColumnMap, RowMap, Frames };
  int broken_camera = -1;
  Missing missing = Missing::ColumnMap;
  // Whether the pyramid entry points are handed no mask.
  bool without_mask = false;
  std::vector<RemappedCamera<T_in>> cameras;
  std::unique_ptr<OnDevice<T>> mask;
  // The table, one with no taps, one whose taps name a camera no blend here has, and one whose
  // taps point at other pixels of the right camera.
  std::unique_ptr<OnDevice<int>> taps, no_taps, stray_taps, moved_taps;
  // The table on the host.
  std::vector<int> host_taps;
  std::vector<std::unique_ptr<OnDevice<T>>> remapped;
  std::vector<const T*> pointers;

  void build(int alpha_outside_the_frame, FrameAlphas alphas = FrameAlphas::kAsDrawn) {
    outside_alpha = alpha_outside_the_frame;
    std::mt19937 rng(20250307u + 89u * N + 5u * channels + static_cast<unsigned>(sizeof(T_in) + sizeof(T)));
    for (int i = 0; i < N; ++i)
      cameras.push_back(make_remapped_camera<T_in>(i, N, rng, alphas));
    const std::vector<float> weights = make_remapped_mask(N, family, rng);
    std::vector<unsigned char> lone;
    if (family == Family::Two) {
      lone = cudaLoneCameraMap(weights.data(), pixels);
    } else if (family == Family::Three) {
      lone = cudaLoneCameraMap3(weights.data(), pixels);
    } else {
      lone = cudaLoneCameraMapN(weights.data(), pixels, N);
    }
    std::vector<HostRemapMaps> host_maps;
    for (const RemappedCamera<T_in>& camera : cameras)
      host_maps.push_back(camera.host_maps());
    const std::vector<int> table = cudaLoneTaps(lone.data(), w, h, host_maps.data(), N);
    std::vector<int> stray = table, moved = table;
    size_t inside = 0, outside = 0, untapped = 0;
    for (size_t i = 0; i < pixels; ++i) {
      if (table[i] == kNoLoneTap) {
        untapped += lone[i] != kNoLoneCamera;
        continue;
      }
      const int c = lone_tap_camera(table[i]);
      const int x = lone_tap_x(table[i]), y = lone_tap_y(table[i]);
      stray[i] = lone_tap(kLoneTapCameraLimit - 1, x, y);
      if (x < cameras[c].frameW && y < cameras[c].frameH) {
        ++inside;
        moved[i] = lone_tap(c, (x + 1) % cameras[c].frameW, (y + 1) % cameras[c].frameH);
      } else {
        ++outside;
      }
    }
    // Taps inside a frame, taps that leave it, and lone cameras with no tap.
    ASSERT_GT(inside, 0u);
    ASSERT_GT(outside, 0u);
    ASSERT_GT(untapped, 0u);
    mask = std::make_unique<OnDevice<T>>(as_scalars<T>(weights));
    taps = std::make_unique<OnDevice<int>>(table);
    host_taps = table;
    no_taps = std::make_unique<OnDevice<int>>(std::vector<int>(pixels, kNoLoneTap));
    stray_taps = std::make_unique<OnDevice<int>>(stray);
    moved_taps = std::make_unique<OnDevice<int>>(moved);
    for (int i = 0; i < N; ++i) {
      remapped.push_back(std::make_unique<OnDevice<T>>(values));
      pointers.push_back(remapped.back()->get());
    }
  }

  // The canvas pixels at which a tap reads an alpha below zero in the batch's first frame while
  // every other camera reads 255 there: where a kernel that took such an alpha for no pixel would
  // blend another camera in.
  size_t taps_on_an_alpha_below_zero() {
    const auto alpha_at = [](const unsigned char* bytes) {
      T_in pixel;
      std::memcpy(&pixel, bytes, sizeof(T_in));
      return frame_alpha_of(pixel);
    };
    size_t found = 0;
    for (size_t i = 0; i < pixels; ++i) {
      if (host_taps[i] == kNoLoneTap)
        continue;
      const int tapped = lone_tap_camera(host_taps[i]);
      const int x = static_cast<int>(i % w), y = static_cast<int>(i / w);
      bool is_one = true;
      for (int c = 0; c < N && is_one; ++c) {
        const unsigned char* bytes = cameras[c].first_frame_pixel(x, y);
        is_one = bytes != nullptr && (c == tapped ? alpha_at(bytes) < 0.0f : alpha_at(bytes) == 255.0f);
      }
      found += is_one;
    }
    return found;
  }

  // Gives an alpha of -1 to one frame pixel of each camera, in the batch's first frame: an opaque
  // one that a tap reads at a canvas pixel where every other camera is opaque too. A scene of
  // FrameAlphas::kWhole then has a handful of pixels a two-camera pyramid prints, and no more.
  // Frames of floating point only: no other holds such an alpha.
  void put_an_alpha_below_zero_under_a_tap() {
    std::vector<bool> placed(N, false);
    for (size_t i = 0; i < pixels; ++i) {
      if (host_taps[i] == kNoLoneTap || placed[lone_tap_camera(host_taps[i])])
        continue;
      const int tapped = lone_tap_camera(host_taps[i]);
      const int x = static_cast<int>(i % w), y = static_cast<int>(i / w);
      bool opaque = true;
      for (int c = 0; c < N && opaque; ++c) {
        const unsigned char* bytes = cameras[c].first_frame_pixel(x, y);
        T_in pixel{};
        if (bytes != nullptr)
          std::memcpy(&pixel, bytes, sizeof(T_in));
        opaque = bytes != nullptr && frame_alpha_of(pixel) == 255.0f;
      }
      if (!opaque)
        continue;
      unsigned char* bytes = cameras[tapped].first_frame_pixel(x, y);
      T_in pixel;
      std::memcpy(&pixel, bytes, sizeof(T_in));
      set_frame_alpha(pixel, -1.0f);
      std::memcpy(bytes, &pixel, sizeof(T_in));
      placed[tapped] = true;
    }
    for (int c = 0; c < N; ++c) {
      ASSERT_TRUE(placed[c]) << "camera " << c << " has no tap over opaque pixels";
      cameras[c].frames = std::make_unique<OnDevice<unsigned char>>(cameras[c].hostFrames);
    }
    // One camera's pixel can be what another's tap was chosen against.
    ASSERT_GE(taps_on_an_alpha_below_zero(), static_cast<size_t>(N));
  }

  RemapSource<T_in> source(int i, bool other_frames = false) const {
    RemapSource<T_in> camera = cameras[i].source(outside_alpha, other_frames);
    if (i == broken_camera) {
      if (missing == Missing::ColumnMap)
        camera.mapX = nullptr;
      else if (missing == Missing::RowMap)
        camera.mapY = nullptr;
      else
        camera.src.d_ptr = nullptr;
    }
    return camera;
  }

  // Where camera i's remap grid sits, which is not all on the canvas.
  ImageExtent grid(int i) const {
    const RemappedCamera<T_in>& camera = cameras[i];
    return ImageExtent{camera.offsetX, camera.offsetY, camera.offsetX + camera.remapW, camera.offsetY + camera.remapH};
  }

  // Every camera into its buffer, as a stitcher's remap leaves them: clear outside the grid. Each
  // blend of the buffers needs it again, because a compact workspace blends over the first.
  cudaError_t remap(cudaStream_t stream, bool other_frames = false) const {
    for (int i = 0; i < N; ++i) {
      const RemappedCamera<T_in>& camera = cameras[i];
      cudaError_t status = cudaMemsetAsync(remapped[i]->get(), 0, values * sizeof(T), stream);
      if (status != cudaSuccess)
        return status;
      const CudaSurface<T_compute> dest{
          reinterpret_cast<T_compute*>(remapped[i]->get()),
          static_cast<std::uint32_t>(w),
          static_cast<std::uint32_t>(h),
          static_cast<std::uint32_t>(w * sizeof(T_compute))};
      // See check_remapped_blend_is_the_blend_of_the_remapped() for the maps at an alpha of zero.
      status = batched_remap_kernel_ex_offset<T_in, T_compute>(
          camera.surface(other_frames),
          dest,
          outside_alpha == 0 ? camera.markedX->get() : camera.mapX->get(),
          outside_alpha == 0 ? camera.markedY->get() : camera.mapY->get(),
          T_in{},
          batch,
          camera.remapW,
          camera.remapH,
          camera.offsetX,
          camera.offsetY,
          /*no_unmapped_write=*/false,
          stream);
      if (status != cudaSuccess)
        return status;
    }
    return cudaSuccess;
  }

  // The blend of the buffers.
  cudaError_t blend_remapped(Context& context, T* output, cudaStream_t stream) const {
    return ExtentBlend<T, N, family>::run(pointers, mask->get(), output, context, channels, stream);
  }

  // The mask the two below hand on.
  const T* blend_mask() const {
    return without_mask ? nullptr : mask->get();
  }

  // The blend of the cameras, or of the same cameras with their other frames.
  cudaError_t blend(
      Context& context,
      const int* lone_taps,
      T* scratch,
      T* output,
      cudaStream_t stream,
      bool other_frames = false) const {
    const auto camera = [&](int i) { return source(i, other_frames); };
    if constexpr (family == Family::Two) {
      return cudaBatchedLaplacianBlendRemapped<T_in, T_compute>(
          camera(0), camera(1), blend_mask(), lone_taps, scratch, output, context, stream);
    } else if constexpr (family == Family::Three) {
      return cudaBatchedLaplacianBlendRemapped3<T_in, T_compute>(
          camera(0), camera(1), camera(2), blend_mask(), lone_taps, scratch, output, context, stream);
    } else {
      RemapSources<T_in, N> sources{};
      for (int i = 0; i < N; ++i)
        sources.image[i] = camera(i);
      return cudaBatchedLaplacianBlendRemappedN<T_in, T_compute, N>(
          sources, blend_mask(), lone_taps, scratch, output, context, stream, /*cacheMaskPyramid=*/true);
    }
  }

  // The same into an 8-bit canvas, for the inputs that have one.
  cudaError_t blend_to_canvas(
      Context& context,
      const int* lone_taps,
      T* scratch,
      const CudaSurface<uchar4>& canvas,
      cudaStream_t stream) const {
    if constexpr (family == Family::Two) {
      return cudaBatchedLaplacianBlendRemappedToCanvas<T_in, T_compute, uchar4>(
          source(0), source(1), blend_mask(), lone_taps, scratch, canvas, context, stream);
    } else if constexpr (family == Family::Three) {
      return cudaBatchedLaplacianBlendRemappedToCanvas3<T_in, T_compute, uchar4>(
          source(0), source(1), source(2), blend_mask(), lone_taps, scratch, canvas, context, stream);
    } else {
      RemapSources<T_in, N> sources{};
      for (int i = 0; i < N; ++i)
        sources.image[i] = source(i);
      return cudaBatchedLaplacianBlendRemappedToCanvasN<T_in, T_compute, uchar4, N>(
          sources, blend_mask(), lone_taps, scratch, canvas, context, stream, /*cacheMaskPyramid=*/true);
    }
  }
};

template <typename T>
bool same_bytes(const std::vector<T>& expected, const OnDevice<T>& device) {
  const std::vector<T> got = device.download();
  return got.size() == expected.size() && std::memcmp(got.data(), expected.data(), got.size() * sizeof(T)) == 0;
}

// A Laplacian blend of the remapped cameras must be, bit for bit, the Laplacian blend of buffers
// the cameras were remapped into first: at every depth, in either workspace, and whether or not
// the context was told where each camera's grid is.
//
// The context then blends the same cameras with the other lone-tap tables, as
// check_remapped_blend_is_the_blend_of_the_remapped() does and for the same reasons, then with
// other frames in them, and with the first table and frames again: a context used before must
// have kept nothing of a table or of a frame. Level 1 is the level it builds from the frames, and
// one it built once and kept would pass every blend of the same frames. A compact workspace does
// that last blend into its own scratch, which is where a stitcher's borrowed output goes. Where
// the input is 8-bit the same context writes an 8-bit canvas too.
//
// Last, the two kinds of call meet on one context. A two- or three-camera context belongs to the
// kind that used it first and turns the other away. An N-camera context takes either, in any
// order.
template <typename T_in, typename T_compute, int N, Family family>
void check_remapped_pyramid_is_the_pyramid_of_the_remapped(int outside_alpha) {
  using Scene = RemappedScene<T_in, T_compute, N, family>;
  using T = typename Scene::T;
  constexpr int w = Scene::w, h = Scene::h, batch = Scene::batch;
  constexpr size_t values = Scene::values;
  SCOPED_TRACE(
      "cameras=" + std::to_string(N) + " channels=" + std::to_string(Scene::channels) +
      " outside_alpha=" + std::to_string(outside_alpha) + " input bytes=" + std::to_string(sizeof(T_in)) +
      " scalar bytes=" + std::to_string(sizeof(T)));
  // One level is a single pass, which prints nothing whatever the alpha: it keeps the frames as
  // they are drawn. A pyramid gets the ones its kernels take without a line for each pixel.
  Scene as_drawn;
  ASSERT_NO_FATAL_FAILURE(as_drawn.build(outside_alpha));
  std::unique_ptr<Scene> quiet;
  if (pyramid_alphas(family) != FrameAlphas::kAsDrawn) {
    quiet = std::make_unique<Scene>();
    ASSERT_NO_FATAL_FAILURE(quiet->build(outside_alpha, pyramid_alphas(family)));
  }
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  for (int levels : {1, 2, 3, 6}) {
    const Scene& scene = levels > 1 && quiet ? *quiet : as_drawn;
    for (bool compact : {false, true}) {
      for (bool extents : {false, true}) {
        SCOPED_TRACE(
            "levels=" + std::to_string(levels) + (compact ? " compact" : " standard") +
            (extents ? " with extents" : " without extents"));
        // The reference: remap, then blend.
        typename Scene::Context flat(w, h, levels, batch, compact);
        const OnDevice<T> d_expected(values);
        CUDA_CHECK(scene.remap(stream));
        ASSERT_EQ(scene.blend_remapped(flat, d_expected.get(), stream), cudaSuccess);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::vector<T> expected = d_expected.download();
        ASSERT_EQ(expected.size(), values);
        // It has to have had something to get wrong: pixels that are not zero.
        ASSERT_FALSE(std::all_of(expected.begin(), expected.end(), [](const T& v) {
          T zero{};
          return std::memcmp(&v, &zero, sizeof(T)) == 0;
        }));
        // And the same of the cameras' other frames, which blend to something else.
        typename Scene::Context flat_other(w, h, levels, batch, compact);
        const OnDevice<T> d_expected_other(values);
        CUDA_CHECK(scene.remap(stream, /*other_frames=*/true));
        ASSERT_EQ(scene.blend_remapped(flat_other, d_expected_other.get(), stream), cudaSuccess);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::vector<T> expected_other = d_expected_other.download();
        ASSERT_EQ(expected_other.size(), values);
        ASSERT_NE(std::memcmp(expected_other.data(), expected.data(), values * sizeof(T)), 0);

        typename Scene::Context gathered(w, h, levels, batch, compact);
        if (extents) {
          for (int i = 0; i < N; ++i)
            gathered.imageExtents[i] = scene.grid(i);
        }
        // What a compact workspace blends level 0 into. It starts out as nothing a blend writes,
        // and no other workspace is handed one.
        const OnDevice<T> d_scratch(as_scalars<T>(std::vector<float>(values, 77.0f)));
        T* const scratch = compact ? d_scratch.get() : nullptr;
        const OnDevice<T> d_tapped(values), d_untapped(values), d_stray(values), d_moved(values), d_again(values);
        const OnDevice<T> d_other_frames(values);
        ASSERT_EQ(scene.blend(gathered, scene.taps->get(), scratch, d_tapped.get(), stream), cudaSuccess);
        ASSERT_EQ(scene.blend(gathered, scene.no_taps->get(), scratch, d_untapped.get(), stream), cudaSuccess);
        ASSERT_EQ(scene.blend(gathered, scene.stray_taps->get(), scratch, d_stray.get(), stream), cudaSuccess);
        ASSERT_EQ(scene.blend(gathered, scene.moved_taps->get(), scratch, d_moved.get(), stream), cudaSuccess);
        ASSERT_EQ(
            scene.blend(gathered, scene.taps->get(), scratch, d_other_frames.get(), stream, /*other_frames=*/true),
            cudaSuccess);
        const OnDevice<T>& second = compact ? d_scratch : d_again;
        ASSERT_EQ(scene.blend(gathered, scene.taps->get(), scratch, second.get(), stream), cudaSuccess);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        EXPECT_TRUE(same_bytes(expected, d_tapped))
            << "the pyramid of the cameras differs from the pyramid of the remapped";
        EXPECT_TRUE(same_bytes(expected, d_untapped)) << "the pyramid of the cameras differs without lone taps";
        // With N_IMAGES at the limit every camera a tap can name is one the blend has.
        if (N < kLoneTapCameraLimit) {
          EXPECT_TRUE(same_bytes(expected, d_stray))
              << "the pyramid of the cameras took a tap that names a camera it does not have";
        }
        EXPECT_FALSE(same_bytes(expected, d_moved)) << "the pyramid of the cameras ignores its lone taps";
        EXPECT_TRUE(same_bytes(expected_other, d_other_frames))
            << "the pyramid of the cameras differs over other frames";
        EXPECT_TRUE(same_bytes(expected, second)) << "the pyramid of the cameras differs the second time";
        // One level reads no scratch in either workspace, and the context has latched none: the
        // next call can bring another buffer, or none. A build with assertions aborts otherwise.
        if (levels == 1) {
          const OnDevice<T> d_other(values);
          ASSERT_EQ(scene.blend(gathered, scene.taps->get(), nullptr, d_other.get(), stream), cudaSuccess);
          ASSERT_EQ(scene.blend(gathered, scene.taps->get(), d_other.get(), d_other.get(), stream), cudaSuccess);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          EXPECT_TRUE(same_bytes(expected, d_other)) << "the single pass differs with another scratch";
        }

        if constexpr (std::is_same_v<T_in, uchar4>) {
          constexpr std::uint32_t pitch = w * sizeof(uchar4) + 12;
          constexpr unsigned char untouched = 0xA5;
          const size_t canvas_bytes = static_cast<size_t>(pitch) * h * batch;
          const OnDevice<unsigned char> d_direct(std::vector<unsigned char>(canvas_bytes, untouched));
          const OnDevice<unsigned char> d_copied(std::vector<unsigned char>(canvas_bytes, untouched));
          const auto canvas = [&](const OnDevice<unsigned char>& bytes) {
            return CudaSurface<uchar4>{
                reinterpret_cast<uchar4*>(bytes.get()),
                static_cast<std::uint32_t>(w),
                static_cast<std::uint32_t>(h),
                pitch};
          };
          const CudaSurface<T_compute> blended{
              reinterpret_cast<T_compute*>(d_expected.get()),
              static_cast<std::uint32_t>(w),
              static_cast<std::uint32_t>(h),
              static_cast<std::uint32_t>(w * sizeof(T_compute))};
          CUDA_CHECK((copy_roi_batched<T_compute, uchar4>(blended, w, h, 0, 0, canvas(d_copied), 0, 0, batch, stream)));
          ASSERT_EQ(scene.blend_to_canvas(gathered, scene.taps->get(), scratch, canvas(d_direct), stream), cudaSuccess);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const std::vector<unsigned char> direct = d_direct.download(), copied = d_copied.download();
          ASSERT_EQ(direct.size(), canvas_bytes);
          ASSERT_EQ(copied.size(), canvas_bytes);
          EXPECT_EQ(direct, copied) << "the canvas the pyramid of the cameras wrote differs from the copied blend";
        }

        const OnDevice<T> d_buffers(values), d_cameras(values);
        CUDA_CHECK(scene.remap(stream));
        if constexpr (family == Family::Many) {
          ASSERT_EQ(scene.blend_remapped(gathered, d_buffers.get(), stream), cudaSuccess);
          ASSERT_EQ(scene.blend(gathered, scene.taps->get(), scratch, d_cameras.get(), stream), cudaSuccess);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          EXPECT_TRUE(same_bytes(expected, d_buffers)) << "buffers blend differently in a context that blended cameras";
          EXPECT_TRUE(same_bytes(expected, d_cameras)) << "cameras blend differently after the context blended buffers";
          ASSERT_EQ(scene.blend(flat, scene.taps->get(), scratch, d_cameras.get(), stream), cudaSuccess);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          EXPECT_TRUE(same_bytes(expected, d_cameras)) << "cameras blend differently in a context that blended buffers";
        } else {
          EXPECT_EQ(scene.blend_remapped(gathered, d_buffers.get(), stream), cudaErrorInvalidValue);
          EXPECT_EQ(scene.blend(flat, scene.taps->get(), scratch, d_cameras.get(), stream), cudaErrorInvalidValue);
          CUDA_CHECK(cudaStreamSynchronize(stream));
        }
      }
    }
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// The pyramids above leave two cameras without an alpha below zero, which their level 0 hands on
// as it does one of 255: is_zero() is the test, on a tapped pixel as on any other. This is that
// alpha under one tap of each camera, in a pyramid of two levels and in either workspace, and it
// costs a few printed lines where the frames as drawn cost thousands.
template <typename T_in, typename T_compute>
void check_two_camera_pyramid_hands_on_an_alpha_below_zero() {
  using Scene = RemappedScene<T_in, T_compute, 2, Family::Two>;
  using T = typename Scene::T;
  constexpr int w = Scene::w, h = Scene::h, batch = Scene::batch, channels = Scene::channels;
  constexpr size_t values = Scene::values;
  static_assert(channels == 4, "an alpha takes four channels");
  SCOPED_TRACE("input bytes=" + std::to_string(sizeof(T_in)) + " scalar bytes=" + std::to_string(sizeof(T)));
  Scene scene;
  ASSERT_NO_FATAL_FAILURE(scene.build(255, FrameAlphas::kWhole));
  ASSERT_NO_FATAL_FAILURE(scene.put_an_alpha_below_zero_under_a_tap());
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  for (bool compact : {false, true}) {
    SCOPED_TRACE(compact ? "compact" : "standard");
    typename Scene::Context flat(w, h, 2, batch, compact), gathered(w, h, 2, batch, compact);
    const OnDevice<T> d_expected(values), d_scratch(values), d_tapped(values);
    CUDA_CHECK(scene.remap(stream));
    ASSERT_EQ(scene.blend_remapped(flat, d_expected.get(), stream), cudaSuccess);
    ASSERT_EQ(
        scene.blend(gathered, scene.taps->get(), compact ? d_scratch.get() : nullptr, d_tapped.get(), stream),
        cudaSuccess);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<T> expected = d_expected.download();
    ASSERT_EQ(expected.size(), values);
    // The blend of the buffers handed the alpha on, or there is nothing here to agree on.
    const std::vector<T> below_zero = as_scalars<T>(std::vector<float>(1, -1.0f));
    size_t handed_on = 0;
    for (size_t i = channels - 1; i < values; i += channels)
      handed_on += std::memcmp(&expected[i], below_zero.data(), sizeof(T)) == 0;
    EXPECT_GE(handed_on, 2u);
    EXPECT_TRUE(same_bytes(expected, d_tapped))
        << "the pyramid of the cameras differs from the pyramid of the remapped";
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// Every pixel type pair the entry points are compiled for; see CUPANO_REMAPPED_ALPHA_PAIRS.
template <int N, Family family>
void check_remapped_pyramids(int outside_alpha) {
  check_remapped_pyramid_is_the_pyramid_of_the_remapped<uchar4, float3, N, family>(outside_alpha);
  check_remapped_pyramid_is_the_pyramid_of_the_remapped<uchar4, float4, N, family>(outside_alpha);
  check_remapped_pyramid_is_the_pyramid_of_the_remapped<uchar4, half3, N, family>(outside_alpha);
  check_remapped_pyramid_is_the_pyramid_of_the_remapped<float4, float4, N, family>(outside_alpha);
  check_remapped_pyramid_is_the_pyramid_of_the_remapped<half4, half4, N, family>(outside_alpha);
  check_remapped_pyramid_is_the_pyramid_of_the_remapped<Rgb10A2, half4, N, family>(outside_alpha);
}

// What the extents buy where the cameras are gathered: level 1 is written inside each camera's
// halved extent and nowhere else. The extents here are smaller than the cameras' grids, which
// breaks the promise extents make, so that a pixel the downsample computed can be told from one
// it left alone; see check_image_extents_bound_the_pyramid().
template <typename T_in, typename T_compute, int N, Family family>
void check_gathered_extents_bound_the_pyramid(bool compact) {
  using Scene = RemappedScene<T_in, T_compute, N, family>;
  using T = typename Scene::T;
  using Blend = ExtentBlend<T, N, family>;
  constexpr int channels = Scene::channels, w = Scene::w, h = Scene::h, batch = Scene::batch, levels = 3;
  SCOPED_TRACE("cameras=" + std::to_string(N) + " channels=" + std::to_string(channels) + (compact ? " compact" : ""));
  Scene scene;
  ASSERT_NO_FATAL_FAILURE(scene.build(255, pyramid_alphas(family)));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  {
    typename Scene::Context whole(w, h, levels, batch, compact), tight(w, h, levels, batch, compact);
    std::array<ImageExtent, N> extents;
    for (int i = 0; i < N; ++i) {
      const ImageExtent grid = clip_extent(scene.grid(i), w, h);
      extents[i] = ImageExtent{grid.x0 + 3, grid.y0 + 1, grid.x1 - 5, grid.y1 - 2};
      tight.imageExtents[i] = extents[i];
    }
    const OnDevice<T> d_scratch(Scene::values), d_output(Scene::values);
    T* const scratch = compact ? d_scratch.get() : nullptr;
    ASSERT_EQ(scene.blend(whole, scene.taps->get(), scratch, d_output.get(), stream), cudaSuccess);
    ASSERT_EQ(scene.blend(tight, scene.taps->get(), scratch, d_output.get(), stream), cudaSuccess);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int lw = whole.widths[1], lh = whole.heights[1];
    const size_t level_values = static_cast<size_t>(lw) * lh * batch * channels;
    // A compact workspace blends in place over its first image's levels, so those are built
    // whole - and by now hold the blend, not the Gaussian.
    for (int i = compact ? 1 : 0; i < N; ++i) {
      const ImageExtent extent = halve_extent(clip_extent(extents[i], w, h));
      ASSERT_EQ(tight.levelExtents[i][1].x0, extent.x0);
      ASSERT_EQ(tight.levelExtents[i][1].y0, extent.y0);
      ASSERT_EQ(tight.levelExtents[i][1].x1, extent.x1);
      ASSERT_EQ(tight.levelExtents[i][1].y1, extent.y1);
      std::vector<T> everywhere(level_values), inside(level_values);
      CUDA_CHECK(cudaMemcpy(
          everywhere.data(), Blend::gaussian(whole, i, 1), level_values * sizeof(T), cudaMemcpyDeviceToHost));
      CUDA_CHECK(
          cudaMemcpy(inside.data(), Blend::gaussian(tight, i, 1), level_values * sizeof(T), cudaMemcpyDeviceToHost));
      const T zero[channels] = {};
      size_t kept = 0, cut = 0;
      for (int b = 0; b < batch; ++b) {
        for (int y = 0; y < lh; ++y) {
          for (int x = 0; x < lw; ++x) {
            const size_t at = ((static_cast<size_t>(b) * lh + y) * lw + x) * channels;
            const bool built = std::memcmp(&everywhere[at], zero, sizeof(zero)) != 0;
            if (extent_contains(extent, x, y)) {
              ASSERT_EQ(std::memcmp(&inside[at], &everywhere[at], sizeof(zero)), 0)
                  << "image=" << i << " batch=" << b << " x=" << x << " y=" << y;
              kept += built;
            } else {
              ASSERT_EQ(std::memcmp(&inside[at], zero, sizeof(zero)), 0)
                  << "image=" << i << " batch=" << b << " x=" << x << " y=" << y;
              cut += built;
            }
          }
        }
      }
      // The camera has pixels on both sides of the line, or the line proved nothing.
      EXPECT_GT(kept, 0u) << "image=" << i;
      EXPECT_GT(cut, 0u) << "image=" << i;
    }
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// What the entry points turn away, and that they do before the context is anyone's. Then what a
// context that is someone's turns away: the same cameras at another channel count, which the
// entry points take from the compute type and one context of floats would serve, and with three
// cameras the optimized blender.
template <int N, Family family>
void check_remapped_pyramids_reject_what_they_cannot_blend() {
  using Scene = RemappedScene<uchar4, float4, N, family>;
  constexpr int w = Scene::w, h = Scene::h, batch = Scene::batch;
  SCOPED_TRACE("cameras=" + std::to_string(N));
  Scene scene;
  ASSERT_NO_FATAL_FAILURE(scene.build(255, pyramid_alphas(family)));
  RemappedScene<uchar4, float3, N, family> narrow;
  ASSERT_NO_FATAL_FAILURE(narrow.build(255, pyramid_alphas(family)));
  const OnDevice<float> d_output(Scene::values);
  const OnDevice<unsigned char> d_canvas(static_cast<size_t>(w + 1) * h * batch * sizeof(uchar4));
  const auto canvas = [&](int width) {
    return CudaSurface<uchar4>{
        reinterpret_cast<uchar4*>(d_canvas.get()),
        static_cast<std::uint32_t>(width),
        static_cast<std::uint32_t>(h),
        static_cast<std::uint32_t>(width * sizeof(uchar4))};
  };
  for (int levels : {1, 3}) {
    for (bool compact : {false, true}) {
      SCOPED_TRACE("levels=" + std::to_string(levels) + (compact ? " compact" : " standard"));
      typename Scene::Context context(w, h, levels, batch, compact);
      // No lone-tap table.
      EXPECT_EQ(scene.blend(context, nullptr, d_output.get(), d_output.get(), 0), cudaErrorInvalidValue);
      // A canvas of another size.
      EXPECT_EQ(
          scene.blend_to_canvas(context, scene.taps->get(), d_output.get(), canvas(w + 1), 0), cudaErrorInvalidValue);
      // A compact pyramid with nowhere to blend its first level.
      if (compact && levels > 1) {
        EXPECT_EQ(scene.blend(context, scene.taps->get(), nullptr, d_output.get(), 0), cudaErrorInvalidValue);
      }
      // A camera that cannot be read, each in turn: without its column map, its row map, its
      // frames.
      for (int camera = 0; camera < N; ++camera) {
        for (auto missing : {Scene::Missing::ColumnMap, Scene::Missing::RowMap, Scene::Missing::Frames}) {
          static const char* const kWithout[] = {"its column map", "its row map", "its frames"};
          SCOPED_TRACE("camera " + std::to_string(camera) + " without " + kWithout[static_cast<int>(missing)]);
          scene.broken_camera = camera;
          scene.missing = missing;
          EXPECT_EQ(scene.blend(context, scene.taps->get(), d_output.get(), d_output.get(), 0), cudaErrorInvalidValue);
          EXPECT_EQ(
              scene.blend_to_canvas(context, scene.taps->get(), d_output.get(), canvas(w), 0), cudaErrorInvalidValue);
        }
      }
      scene.broken_camera = -1;
      // No mask.
      scene.without_mask = true;
      EXPECT_EQ(scene.blend(context, scene.taps->get(), d_output.get(), d_output.get(), 0), cudaErrorInvalidValue);
      EXPECT_EQ(scene.blend_to_canvas(context, scene.taps->get(), d_output.get(), canvas(w), 0), cudaErrorInvalidValue);
      scene.without_mask = false;
      // Nowhere to put the result: no output, and a canvas without pixels.
      EXPECT_EQ(scene.blend(context, scene.taps->get(), d_output.get(), nullptr, 0), cudaErrorInvalidValue);
      CudaSurface<uchar4> no_pixels = canvas(w);
      no_pixels.d_ptr = nullptr;
      EXPECT_EQ(scene.blend_to_canvas(context, scene.taps->get(), d_output.get(), no_pixels, 0), cudaErrorInvalidValue);
      EXPECT_FALSE(context.initialized);
      // And the context still serves a call that is in order.
      EXPECT_EQ(scene.blend(context, scene.taps->get(), d_output.get(), d_output.get(), 0), cudaSuccess);
      EXPECT_EQ(scene.blend_to_canvas(context, scene.taps->get(), d_output.get(), canvas(w), 0), cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_TRUE(context.initialized);
      // Its levels are sized for four channels now.
      EXPECT_EQ(narrow.blend(context, narrow.taps->get(), d_output.get(), d_output.get(), 0), cudaErrorInvalidValue);
      EXPECT_EQ(
          narrow.blend_to_canvas(context, narrow.taps->get(), d_output.get(), canvas(w), 0), cudaErrorInvalidValue);
      if constexpr (family == Family::Three) {
        // cudaBatchedLaplacianBlendOptimized3() binds level-0 images of its own, and would leave
        // a context that passes for one that blends buffers.
        EXPECT_EQ(
            (cudaBatchedLaplacianBlendOptimized3<float, float>(
                scene.pointers[0],
                scene.pointers[1],
                scene.pointers[2],
                scene.mask->get(),
                d_output.get(),
                context,
                4,
                0)),
            cudaErrorInvalidValue);
      }
      EXPECT_EQ(scene.blend(context, scene.taps->get(), d_output.get(), d_output.get(), 0), cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
  }
}
} // namespace

TEST(CudaBlendRemappedTest, TwoCamerasBlendAsTheRemappedDo) {
  check_remapped_blends<2, Family::Two>(255);
  check_remapped_blends<2, Family::Two>(0);
}
TEST(CudaBlendRemappedTest, ThreeCamerasBlendAsTheRemappedDo) {
  check_remapped_blends<3, Family::Three>(255);
  check_remapped_blends<3, Family::Three>(0);
}
TEST(CudaBlendRemappedTest, NCamerasBlendAsTheRemappedDo) {
  check_remapped_blends<2, Family::Many>(255);
  check_remapped_blends<3, Family::Many>(255);
  check_remapped_blends<5, Family::Many>(255);
  check_remapped_blends<6, Family::Many>(255);
  check_remapped_blends<8, Family::Many>(255);
  check_remapped_blends<4, Family::Many>(0);
  check_remapped_blends<7, Family::Many>(0);
}

TEST(CudaBlendRemappedTest, EntryPointsRefuseWhatTheyCannotBlend) {
  check_remapped_blend_refusals<2, Family::Two>();
  check_remapped_blend_refusals<3, Family::Three>();
  check_remapped_blend_refusals<2, Family::Many>();
  check_remapped_blend_refusals<5, Family::Many>();
}

TEST(CudaBlendRemappedTest, TwoCameraPyramidsBlendAsTheRemappedDo) {
  check_remapped_pyramids<2, Family::Two>(255);
  check_remapped_pyramids<2, Family::Two>(0);
}
TEST(CudaBlendRemappedTest, TwoCameraPyramidsHandOnAnAlphaBelowZero) {
  check_two_camera_pyramid_hands_on_an_alpha_below_zero<float4, float4>();
  check_two_camera_pyramid_hands_on_an_alpha_below_zero<half4, half4>();
}
TEST(CudaBlendRemappedTest, ThreeCameraPyramidsBlendAsTheRemappedDo) {
  check_remapped_pyramids<3, Family::Three>(255);
  check_remapped_pyramids<3, Family::Three>(0);
}
// Every camera count the N-camera entry points are compiled for.
TEST(CudaBlendRemappedTest, NCameraPyramidsBlendAsTheRemappedDo) {
  check_remapped_pyramids<2, Family::Many>(255);
  check_remapped_pyramids<3, Family::Many>(255);
  check_remapped_pyramids<5, Family::Many>(255);
  check_remapped_pyramids<8, Family::Many>(255);
  check_remapped_pyramids<4, Family::Many>(0);
  check_remapped_pyramids<6, Family::Many>(0);
  check_remapped_pyramids<7, Family::Many>(0);
}
TEST(CudaBlendRemappedTest, GatheredPyramidIsBuiltInsideTheExtentsOnly) {
  for (bool compact : {false, true}) {
    check_gathered_extents_bound_the_pyramid<uchar4, float4, 2, Family::Two>(compact);
    check_gathered_extents_bound_the_pyramid<half4, half4, 2, Family::Two>(compact);
    check_gathered_extents_bound_the_pyramid<uchar4, half3, 3, Family::Three>(compact);
    check_gathered_extents_bound_the_pyramid<float4, float4, 3, Family::Three>(compact);
    check_gathered_extents_bound_the_pyramid<uchar4, float3, 2, Family::Many>(compact);
    check_gathered_extents_bound_the_pyramid<Rgb10A2, half4, 6, Family::Many>(compact);
  }
}

namespace {
// A level count the image has no room for. The three- and N-camera contexts lower theirs to what
// fits when the levels are sized, which is in the first blend unless the caller asked ahead. A
// compact context over an image one pixel high has room for one level whatever it was built
// with, and one level is a single pass that reads no scratch: the first call has to take a null
// scratch like any after it, and must not latch the one it is handed, which the next call need
// not bring. A build with assertions aborts on a latch that has changed. The two-camera context
// keeps the count it was built with: its levels halve down to a single pixel.
template <int N, Family family>
void check_a_lowered_level_count_reads_no_scratch() {
  using Context = typename ExtentBlend<float, N, family>::Context;
  constexpr int w = 64, h = 1, batch = 1, frame_w = 8, frame_h = 4;
  constexpr size_t pixels = static_cast<size_t>(w) * h, values = pixels * batch * 4;
  SCOPED_TRACE("cameras=" + std::to_string(N));
  // Opaque frames, grids that cover the canvas, an even weight and no taps: none of this is about
  // what is blended.
  std::vector<std::unique_ptr<OnDevice<unsigned char>>> frames;
  for (int c = 0; c < N; ++c) {
    std::vector<unsigned char> frame(static_cast<size_t>(frame_w) * frame_h * sizeof(uchar4));
    for (size_t i = 0; i < frame.size(); ++i)
      frame[i] = i % 4 == 3 ? 255 : static_cast<unsigned char>(i * 7 + c * 37 + 1);
    frames.push_back(std::make_unique<OnDevice<unsigned char>>(frame));
  }
  std::vector<unsigned short> map_x(pixels), map_y(pixels);
  for (size_t i = 0; i < pixels; ++i) {
    map_x[i] = static_cast<unsigned short>(i % frame_w);
    map_y[i] = static_cast<unsigned short>(i / frame_w % frame_h);
  }
  const OnDevice<unsigned short> d_map_x(map_x), d_map_y(map_y);
  const OnDevice<float> d_mask(std::vector<float>(pixels * N, 1.0f / N));
  const OnDevice<int> d_taps(std::vector<int>(pixels, kNoLoneTap));
  const auto camera = [&](int c) {
    const CudaSurface<uchar4> surface{
        reinterpret_cast<uchar4*>(frames[c]->get()),
        static_cast<std::uint32_t>(frame_w),
        static_cast<std::uint32_t>(frame_h),
        static_cast<std::uint32_t>(frame_w * sizeof(uchar4))};
    return RemapSource<uchar4>{surface, d_map_x.get(), d_map_y.get(), 0, 0, w, h, 255};
  };
  const auto blend = [&](Context& context, float* scratch, const OnDevice<float>& output) {
    if constexpr (family == Family::Three) {
      return cudaBatchedLaplacianBlendRemapped3<uchar4, float4>(
          camera(0), camera(1), camera(2), d_mask.get(), d_taps.get(), scratch, output.get(), context, 0);
    } else {
      RemapSources<uchar4, N> sources{};
      for (int c = 0; c < N; ++c)
        sources.image[c] = camera(c);
      return cudaBatchedLaplacianBlendRemappedN<uchar4, float4, N>(
          sources, d_mask.get(), d_taps.get(), scratch, output.get(), context, 0, /*cacheMaskPyramid=*/true);
    }
  };
  const OnDevice<float> d_expected(values), d_scratch(values);
  {
    Context one(w, h, 1, batch, /*reuseInputs=*/true);
    ASSERT_EQ(blend(one, nullptr, d_expected), cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  const std::vector<float> expected = d_expected.download();
  ASSERT_EQ(expected.size(), values);
  ASSERT_FALSE(std::all_of(expected.begin(), expected.end(), [](float v) { return v == 0.0f; }));
  // With no scratch on the first call and one on the second, and the other way round.
  for (bool scratch_first : {false, true}) {
    SCOPED_TRACE(scratch_first ? "a scratch on the first call" : "no scratch on the first call");
    Context lowered(w, h, 3, batch, /*reuseInputs=*/true);
    EXPECT_EQ(lowered.levelsThatFit(), 1);
    const OnDevice<float> d_first(values), d_second(values), d_third(values);
    ASSERT_EQ(blend(lowered, scratch_first ? d_scratch.get() : nullptr, d_first), cudaSuccess)
        << "a single pass was refused for want of a scratch";
    EXPECT_EQ(lowered.numLevels, 1);
    ASSERT_EQ(blend(lowered, scratch_first ? nullptr : d_scratch.get(), d_second), cudaSuccess);
    ASSERT_EQ(blend(lowered, scratch_first ? d_scratch.get() : nullptr, d_third), cudaSuccess);
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_TRUE(same_bytes(expected, d_first));
    EXPECT_TRUE(same_bytes(expected, d_second));
    EXPECT_TRUE(same_bytes(expected, d_third));
  }
}
} // namespace

TEST(CudaBlendRemappedTest, ALevelCountTheImageLowersToOneReadsNoScratch) {
  check_a_lowered_level_count_reads_no_scratch<3, Family::Three>();
  check_a_lowered_level_count_reads_no_scratch<2, Family::Many>();
  check_a_lowered_level_count_reads_no_scratch<5, Family::Many>();
}

TEST(CudaBlendRemappedTest, PyramidsRejectWhatTheyCannotBlend) {
  check_remapped_pyramids_reject_what_they_cannot_blend<2, Family::Two>();
  check_remapped_pyramids_reject_what_they_cannot_blend<3, Family::Three>();
  check_remapped_pyramids_reject_what_they_cannot_blend<4, Family::Many>();
}

// A lone-camera map says what the kernel's own test on the weights says, and no more. The
// expectations are written out by hand from those tests; no kernel runs here, and the masks of
// the byte-for-byte comparisons above hold none of these edge weights.
TEST(CudaBlendRemappedTest, LoneCameraMapsFollowTheKernelsTests) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  // Two cameras: camera 1's weight; all of it, none of it, or neither.
  const std::vector<float> two = {1.0f, 0.0f, -0.0f, 0.5f, 0.99999994f, 1.0000001f, nan, -1.0f};
  EXPECT_EQ(
      cudaLoneCameraMap(two.data(), two.size()),
      (std::vector<unsigned char>{0, 1, 1, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera}));
  // Three cameras: a weight of exactly one beside two of exactly zero.
  const std::vector<float> three = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, -0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f,
                                    0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f,  1.0f, 1.0f, 0.0f, nan,  0.0f, 0.0f};
  EXPECT_EQ(
      cudaLoneCameraMap3(three.data(), three.size() / 3),
      (std::vector<unsigned char>{0, 1, 2, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera}));
  // None of the three is lone with less than one, or with one beside a weight for either other.
  const std::vector<float> shared = {0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.5f, 1.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.5f,
                                     0.5f, 1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f};
  EXPECT_EQ(cudaLoneCameraMap3(shared.data(), shared.size() / 3), std::vector<unsigned char>(8, kNoLoneCamera));
  // N cameras: one weight that is not zero, and above it. A negative weight is not zero.
  const std::vector<float> many = {0.0f, 0.0f, 1.0f, 0.0f, 0.25f, 0.0f, 0.0f, -0.0f, 0.0f, 0.0f, 0.0f,
                                   2.0f, 0.0f, 0.0f, 0.0f, 0.0f,  0.5f, 0.5f, 0.0f,  0.0f, 0.0f, -1.0f,
                                   0.0f, 0.0f, nan,  0.0f, 0.0f,  0.0f, 0.5f, -0.5f, 0.0f, 0.0f};
  EXPECT_EQ(
      cudaLoneCameraMapN(many.data(), many.size() / 4, 4),
      (std::vector<unsigned char>{2, 0, 3, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera, kNoLoneCamera}));
}

// A lone tap is the lone camera and that camera's map entry for the pixel, where the pixel is on
// the camera's grid and the entry is a position a tap can hold.
TEST(CudaBlendRemappedTest, LoneTapsAreTheLoneCamerasMapEntries) {
  // A tap holds any camera and position up to the limits, and is never kNoLoneTap's sign.
  const int last = lone_tap(kLoneTapCameraLimit - 1, kLoneTapCoordLimit - 1, kLoneTapCoordLimit - 1);
  EXPECT_EQ(last, std::numeric_limits<int>::max());
  EXPECT_EQ(lone_tap_camera(last), kLoneTapCameraLimit - 1);
  EXPECT_EQ(lone_tap_x(last), kLoneTapCoordLimit - 1);
  EXPECT_EQ(lone_tap_y(last), kLoneTapCoordLimit - 1);
  EXPECT_EQ(lone_tap(0, 0, 0), 0);
  EXPECT_EQ(lone_tap_camera(lone_tap(5, 3, 9)), 5);
  EXPECT_EQ(lone_tap_x(lone_tap(5, 3, 9)), 3);
  EXPECT_EQ(lone_tap_y(lone_tap(5, 3, 9)), 9);

  // A 4 x 3 canvas. Camera 0's grid is 3 x 2 at (-1, 0), its first column off the canvas, and
  // camera 1's is 2 x 2 at (2, 1).
  const std::vector<unsigned short> x0 = {9, 10, 11, 12, 16383, 16384}, y0 = {1, 2, 3, 4, 5, 6};
  const std::vector<unsigned short> x1 = {20, 65535, 22, 23}, y1 = {30, 65535, 16383, 16384};
  const HostRemapMaps cameras[2] = {{x0.data(), y0.data(), -1, 0, 3, 2}, {x1.data(), y1.data(), 2, 1, 2, 2}};
  const unsigned char none = kNoLoneCamera;
  const std::vector<unsigned char> lone = {0, 0, 0, 1, 0, 0, 1, 1, none, 0, 1, 1};
  const int no = kNoLoneTap;
  // Row 0: two entries of camera 0, then a pixel right of its grid and one above camera 1's.
  // Row 1: a column at the limit, a column past it, an entry of camera 1, and an unmapped one.
  // Row 2: no lone camera, a pixel below camera 0's grid, a row at the limit, and a row past it.
  EXPECT_EQ(
      cudaLoneTaps(lone.data(), 4, 3, cameras, 2),
      (std::vector<int>{
          lone_tap(0, 10, 2),
          lone_tap(0, 11, 3),
          no,
          no,
          lone_tap(0, 16383, 5),
          no,
          lone_tap(1, 20, 30),
          no,
          no,
          no,
          lone_tap(1, 22, 16383),
          no}));
  // A camera the caller did not pass has no taps.
  EXPECT_EQ(
      cudaLoneTaps(lone.data(), 4, 3, cameras, 1),
      (std::vector<int>{
          lone_tap(0, 10, 2), lone_tap(0, 11, 3), no, no, lone_tap(0, 16383, 5), no, no, no, no, no, no, no}));
  // Nor has a ninth camera, which a tap has no number for.
  const std::vector<HostRemapMaps> nine(kLoneTapCameraLimit + 1, cameras[1]);
  const std::vector<unsigned char> ninth(lone.size(), static_cast<unsigned char>(kLoneTapCameraLimit));
  EXPECT_EQ(cudaLoneTaps(ninth.data(), 4, 3, nine.data(), kLoneTapCameraLimit + 1), std::vector<int>(lone.size(), no));
  // The eighth has one.
  const std::vector<unsigned char> eighth(lone.size(), static_cast<unsigned char>(kLoneTapCameraLimit - 1));
  EXPECT_EQ(cudaLoneTaps(eighth.data(), 4, 3, nine.data(), kLoneTapCameraLimit + 1)[6], lone_tap(7, 20, 30));
}

#endif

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
        CUDA_CHECK(hm::gpu::allocate_device_ready(&image, bytes));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&mask, mask_three.size() * sizeof(T)));
      CUDA_CHECK(hm::gpu::allocate_device_ready(&result, bytes));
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
        CUDA_CHECK(hm::gpu::free_device_ready(image));
      CUDA_CHECK(hm::gpu::free_device_ready(mask));
      CUDA_CHECK(hm::gpu::free_device_ready(result));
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
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_input, input.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_output, input.size() * sizeof(float)));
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
  CUDA_CHECK(hm::gpu::free_device_ready(d_input));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_output));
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
float to_float(unsigned char v) {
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
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d1, h1.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d2, h2.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dm, hm.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dout, pixels * sizeof(T)), cudaSuccess);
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
  hm::gpu::free_device_ready(d1);
  hm::gpu::free_device_ready(d2);
  hm::gpu::free_device_ready(dm);
  hm::gpu::free_device_ready(dout);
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

namespace {

template <typename T>
bool same_bits(const T& a, const T& b) {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// One row of pixels through cudaBatchedAlphaBlend, as the bits it stored. `in_place` blends over
// image 1, which is how the two-camera stitcher calls it.
template <typename T>
std::vector<T> alpha_blend_row_2(
    const std::vector<float>& image1,
    const std::vector<float>& image2,
    const std::vector<float>& mask,
    int channels,
    bool in_place) {
  const std::vector<T> h1 = narrow<T>(image1), h2 = narrow<T>(image2), hm = narrow<T>(mask);
  const int width = static_cast<int>(mask.size());
  const size_t bytes = h1.size() * sizeof(T);
  // An output that was never stored must not pass for an answer.
  const std::vector<T> stale(h1.size(), static_cast<T>(std::is_same<T, unsigned char>::value ? 77.0f : -77.0f));
  T *d1 = nullptr, *d2 = nullptr, *dm = nullptr, *dout = nullptr;
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d1, bytes), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&d2, bytes), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dm, hm.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(hm::gpu::allocate_device_ready(&dout, bytes), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d1, h1.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d2, h2.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dm, hm.data(), hm.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dout, stale.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

  T* destination = in_place ? d1 : dout;
  EXPECT_EQ(
      (cudaBatchedAlphaBlend<T, float>(d1, d2, dm, destination, width, /*height=*/1, channels, 1, cudaStream_t{})),
      cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<T> out(h1.size());
  EXPECT_EQ(cudaMemcpy(out.data(), destination, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
  hm::gpu::free_device_ready(d1);
  hm::gpu::free_device_ready(d2);
  hm::gpu::free_device_ready(dm);
  hm::gpu::free_device_ready(dout);
  return out;
}

// Where the mask gives one camera everything, the output is that camera's term of the weighted
// sum on its own - its value plus +0.0, so the value itself unless that is -0.0 - carrying its
// alpha, and the other camera is not consulted. The two-term sum would not hand all of these
// back: `1 * -0.0 + 0 * -5` is -0.0, `0 * NaN` is NaN, and with alpha the both-valid branch
// writes camera 2's. The three- and N-camera kernels answer a lone contributor the same way.
//
// At four channels the other camera is tried transparent as well as opaque. Beside a transparent
// camera the weighted pixel used to be copied as it stood, so a -0.0 kept its sign there; it is
// +0.0 now, as it is beside an opaque one.
//
// A byte has no sign to lose and no NaN to pick up. With T = unsigned char the pixels hold plain
// 8-bit values, and what this adds is that the byte instantiation of the shortcut runs at all:
// no other test blends bytes through this kernel.
template <typename T>
void check_sole_weighted_camera_is_its_own_sum_2() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const bool bytes = std::is_same<T, unsigned char>::value;
  const std::vector<float> weighted_values =
      bytes ? std::vector<float>{0.0f, 7.0f, 200.0f, 255.0f} : std::vector<float>{-0.0f, 0.0f, 7.5f, -2.0f};
  const std::vector<float> other_values =
      bytes ? std::vector<float>{5.0f, 0.0f, 255.0f} : std::vector<float>{5.0f, -5.0f, -0.0f, 0.0f, nan};
  constexpr float kWeightedAlpha = 128.0f;
  for (int channels : {1, 3, 4}) {
    for (float other_alpha : {255.0f, 0.0f}) {
      if (channels != 4 && other_alpha == 0.0f)
        continue;
      for (bool in_place : {false, true}) {
        std::vector<float> image1, image2, mask, expected;
        for (float weighted : weighted_values) {
          for (float other : other_values) {
            for (float m : {1.0f, 0.0f}) {
              std::vector<float>& weighted_image = m == 1.0f ? image1 : image2;
              std::vector<float>& other_image = m == 1.0f ? image2 : image1;
              for (int c = 0; c < channels; ++c) {
                const bool alpha = channels == 4 && c == 3;
                weighted_image.push_back(alpha ? kWeightedAlpha : weighted);
                other_image.push_back(alpha ? other_alpha : other);
                expected.push_back(alpha ? kWeightedAlpha : weighted + 0.0f);
              }
              mask.push_back(m);
            }
          }
        }
        const std::vector<T> out = alpha_blend_row_2<T>(image1, image2, mask, channels, in_place);
        const std::vector<T> want = narrow<T>(expected);
        ASSERT_EQ(out.size(), want.size());
        for (size_t i = 0; i < out.size(); ++i) {
          EXPECT_TRUE(same_bits(out[i], want[i]))
              << "channels=" << channels << " other_alpha=" << other_alpha << " in_place=" << in_place << " pixel "
              << i / channels << " channel " << i % channels << ": got " << to_float(out[i]) << ", want "
              << to_float(want[i]);
        }
      }
    }
  }
}

// The shortcut is for a camera that can supply the pixel. One that is transparent there hands it
// to the other camera, whatever the mask says.
template <typename T>
void check_transparent_weighted_camera_hands_over_2() {
  constexpr int channels = 4;
  for (bool in_place : {false, true}) {
    // Pixel 0: the mask picks camera 1, which is transparent. Pixel 1: it picks camera 2, likewise.
    const std::vector<float> image1 = {9.0f, 8.0f, 7.0f, 0.0f, -1.0f, -0.0f, 3.0f, 255.0f};
    const std::vector<float> image2 = {-4.0f, -0.0f, 6.0f, 255.0f, 5.0f, 5.0f, 5.0f, 0.0f};
    const std::vector<float> mask = {1.0f, 0.0f};
    const std::vector<float> expected = {-4.0f, -0.0f, 6.0f, 255.0f, -1.0f, -0.0f, 3.0f, 255.0f};
    const std::vector<T> out = alpha_blend_row_2<T>(image1, image2, mask, channels, in_place);
    const std::vector<T> want = narrow<T>(expected);
    ASSERT_EQ(out.size(), want.size());
    for (size_t i = 0; i < out.size(); ++i) {
      EXPECT_TRUE(same_bits(out[i], want[i]))
          << "in_place=" << in_place << " pixel " << i / channels << " channel " << i % channels << ": got "
          << to_float(out[i]) << ", want " << to_float(want[i]);
    }
  }
}

// A camera has no say where the mask gives it no weight at any pyramid level: filling it with NaN
// there must leave every output bit where it was. That is what lets the kernels skip reading it,
// and a NaN is the value that shows if one of them multiplies it by zero instead.
template <typename T>
void check_unweighted_camera_has_no_say_2() {
  constexpr int w = 160, h = 24, seam = 67;
  // No pyramid here reads a camera further than this from where it last has weight: the coarsest
  // of four levels has 8-pixel cells and the upsample reaches one cell further.
  constexpr int margin = 32;
  const float nan = std::numeric_limits<float>::quiet_NaN();

  for (int channels : {3, 4}) {
    const std::vector<float> clean1 = make_slice(w, h, channels, 3), clean2 = make_slice(w, h, channels, 8);
    std::vector<float> poisoned1 = clean1, poisoned2 = clean2;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        for (int c = 0; c < std::min(channels, 3); ++c) {
          const size_t i = (static_cast<size_t>(y) * w + x) * channels + c;
          if (x >= seam + margin)
            poisoned1[i] = nan;
          if (x < seam - margin)
            poisoned2[i] = nan;
        }
      }
    }
    // Image 1 owns everything left of the seam. The feathered mask stays inside the margin.
    std::vector<float> hard(static_cast<size_t>(w) * h), feathered(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        hard[static_cast<size_t>(y) * w + x] = x < seam ? 1.0f : 0.0f;
        feathered[static_cast<size_t>(y) * w + x] = std::clamp((seam + 8 - x) / 16.0f, 0.0f, 1.0f);
      }
    }

    for (int levels : {1, 4}) {
      for (bool reuse_inputs : {false, true}) {
        for (const std::vector<float>* mask : {&hard, &feathered}) {
          SCOPED_TRACE(
              "channels=" + std::to_string(channels) + " levels=" + std::to_string(levels) +
              " reuse_inputs=" + std::to_string(reuse_inputs) + (mask == &hard ? " hard" : " feathered"));
          const std::vector<float> want =
              run_blend_2<T>(clean1, clean2, *mask, w, h, channels, levels, 1, reuse_inputs);
          const std::vector<float> got =
              run_blend_2<T>(poisoned1, poisoned2, *mask, w, h, channels, levels, 1, reuse_inputs);
          ASSERT_EQ(got.size(), want.size());
          for (size_t i = 0; i < want.size(); ++i) {
            ASSERT_FALSE(std::isnan(want[i])) << "the fixture is not supposed to produce NaN, element " << i;
            ASSERT_TRUE(same_bits(got[i], want[i]))
                << "pixel (" << (i / channels) % w << "," << (i / channels) / w << ") channel " << i % channels << ": "
                << got[i] << " with the unweighted camera poisoned, " << want[i] << " without";
          }
        }
      }
    }
  }
}

// A pyramid with holes in it, against an answer worked out by hand instead of by a second route
// through the same kernels. Both images are one constant colour. Every Gaussian level is then
// that colour wherever it has a valid pixel under it, because the downsample averages valid
// pixels only; every Laplacian is exactly zero, because the upsample renormalizes over the
// neighbours it keeps; and the blend has to come back as that colour with alpha 255 wherever
// either image is valid, which takes an image that is transparent where the mask gives it all the
// weight handing the pixel over at every level. The colours are small integers and every weight
// is dyadic, so each of those steps is exact.
//
// What the upsample has to get right is a neighbour it drops that carried weight. That takes a
// valid pixel at an odd coordinate whose next 2x2 block lies wholly inside a hole, so the hole's
// left or top edge has to be even at that level. Most of the holes have odd edges and get there
// a level or two down. The hole that is in both images at once has both even, so the first step
// down already drops such a neighbour: in the Laplacian of the image that has the weight, and in
// the reconstruction, whose upsample finds neither image inside that hole.
//
// Where neither image is valid the answer is image 2's own transparent pixel, hole colour and
// alpha 0. With image 1 transparent the blend takes image 2 whatever the mask says, so every
// level's detail there is image 2's Laplacian, and around this hole image 2's pyramid and the
// blended one are valid in the same cells, so the upsample that Laplacian subtracted is the one
// the reconstruction adds back. These pixels are what pins the cell an upsample starts from, the
// one that holds the pixel itself: wherever an image covers the pixel that cell is valid, so an
// upsample that took all four neighbours for kept without looking at that one gets every covered
// pixel right. At (41,43) it is empty and the other three are valid, in image 2's Laplacian and
// in the reconstruction alike.
//
// The holes stay clear of the seam.
template <typename T>
void check_constant_colour_survives_holes_2() {
  constexpr int w = 176, h = 52, seam = 83, channels = 4;
  constexpr float kColour[3] = {40.0f, 80.0f, 120.0f};
  constexpr float kHoleColour = 200.0f;
  struct Hole {
    int x0, y0, x1, y1;
    bool in1, in2;
  };
  constexpr Hole kHoles[] = {
      {9, 7, 27, 25, true, false}, // image 1, where it has all the weight
      {30, 28, 43, 45, true, true}, // both: nothing covers this. Even left and top edges.
      {131, 11, 149, 33, false, true}, // image 2, where it has all the weight
      {151, 35, 169, 49, true, false}, // image 1, where it has none
  };
  const auto in_hole = [&](int image, int x, int y) {
    for (const Hole& hole : kHoles) {
      if ((image == 0 ? hole.in1 : hole.in2) && x >= hole.x0 && x < hole.x1 && y >= hole.y0 && y < hole.y1)
        return true;
    }
    return false;
  };

  std::array<std::vector<float>, 2> images;
  std::vector<float> mask(static_cast<size_t>(w) * h);
  for (int image = 0; image < 2; ++image) {
    images[image].resize(mask.size() * channels);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        float* pixel = &images[image][(static_cast<size_t>(y) * w + x) * channels];
        const bool hole = in_hole(image, x, y);
        // A transparent pixel holds another colour, which must not show where either image is
        // valid.
        for (int c = 0; c < 3; ++c)
          pixel[c] = hole ? kHoleColour : kColour[c];
        pixel[3] = hole ? 0.0f : 255.0f;
        mask[static_cast<size_t>(y) * w + x] = x < seam ? 1.0f : 0.0f;
      }
    }
  }

  for (int levels : {1, 2, 4}) {
    for (bool reuse_inputs : {false, true}) {
      SCOPED_TRACE("levels=" + std::to_string(levels) + " reuse_inputs=" + std::to_string(reuse_inputs));
      const std::vector<float> out =
          run_blend_2<T>(images[0], images[1], mask, w, h, channels, levels, 1, reuse_inputs);
      ASSERT_EQ(out.size(), images[0].size());
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const bool covered = !(in_hole(0, x, y) && in_hole(1, x, y));
          for (int c = 0; c < channels; ++c) {
            // Where neither image is valid, image 2's transparent pixel as it went in.
            const float want = c == 3 ? (covered ? 255.0f : 0.0f) : (covered ? kColour[c] : kHoleColour);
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

// What these expect is the rule the CUDA kernels follow for a camera the mask gives no weight and
// for a transparent one. The Vulkan backend's CPU-side blend multiplies every camera by its
// weight and pools alpha, so they are not its tests.
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(CudaBlendAlphaTest, SoleWeightedCameraIsItsOwnWeightedSum) {
  check_sole_weighted_camera_is_its_own_sum_2<float>();
}
TEST(CudaBlendAlphaTest, SoleWeightedCameraIsItsOwnWeightedSumHalf) {
  check_sole_weighted_camera_is_its_own_sum_2<__half>();
}
TEST(CudaBlendAlphaTest, SoleWeightedCameraIsItsOwnWeightedSumBytes) {
  check_sole_weighted_camera_is_its_own_sum_2<unsigned char>();
}
TEST(CudaBlendAlphaTest, TransparentWeightedCameraHandsThePixelOver) {
  check_transparent_weighted_camera_hands_over_2<float>();
}
TEST(CudaBlendAlphaTest, TransparentWeightedCameraHandsThePixelOverHalf) {
  check_transparent_weighted_camera_hands_over_2<__half>();
}
TEST(CudaBlendWeightTest, UnweightedCameraHasNoSay) {
  check_unweighted_camera_has_no_say_2<float>();
}
TEST(CudaBlendWeightTest, UnweightedCameraHasNoSayHalf) {
  check_unweighted_camera_has_no_say_2<__half>();
}
TEST(CudaBlendAlphaTest, ConstantColourSurvivesHolesAtEveryLevel) {
  check_constant_colour_survives_holes_2<float>();
}
TEST(CudaBlendAlphaTest, ConstantColourSurvivesHolesAtEveryLevelHalf) {
  check_constant_colour_survives_holes_2<__half>();
}
#endif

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
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_image, values * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_mask, host_mask.size() * sizeof(float)));
  CUDA_CHECK(hm::gpu::allocate_device_ready(&d_out, values * sizeof(float)));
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
    EXPECT_EQ(
        (cudaMaterializeLaplacianPyramids<float, float>(context, channels, stream)),
        GPU_BACKEND_VULKAN ? cudaErrorNotSupported : cudaSuccess);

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
    // A count the launches take is still not one this context's levels are sized for.
    for (const int other : {1, 3}) {
      EXPECT_EQ(
          (cudaBatchedLaplacianBlendWithContext<float, float>(
              d_image, d_image, d_mask, d_out, context, other, stream, false)),
          cudaErrorInvalidValue)
          << "channels=" << other;
      EXPECT_EQ((cudaMaterializeLaplacianPyramids<float, float>(context, other, stream)), cudaErrorInvalidValue)
          << "channels=" << other;
    }
    EXPECT_EQ(
        (cudaMaterializeLaplacianPyramids<float, float>(context, channels, stream)),
        GPU_BACKEND_VULKAN ? cudaErrorNotSupported : cudaSuccess);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(hm::gpu::free_device_ready(d_image));
  CUDA_CHECK(hm::gpu::free_device_ready(d_mask));
  CUDA_CHECK(hm::gpu::free_device_ready(d_out));
  CUDA_CHECK(cudaStreamDestroy(stream));
}
