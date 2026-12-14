#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

#include <cupano/pano/cudaMat.h>

using namespace hm;

TEST(CudaMatBasic, UploadDownloadUchar3) {
  // Create a small 2x2 BGR image
  cv::Mat cpu(2, 2, CV_8UC3, cv::Scalar(10, 20, 30));

  // Construct GPU image from cv::Mat
  CudaMat<uchar3> gpu(cpu, /*copy=*/true);
  ASSERT_TRUE(gpu.is_valid());
  EXPECT_EQ(gpu.width(), 2);
  EXPECT_EQ(gpu.height(), 2);
  EXPECT_EQ(gpu.batch_size(), 1);

  // Round-trip back to CPU
  cv::Mat rt = gpu.download(0);
  EXPECT_EQ(rt.rows, 2);
  EXPECT_EQ(rt.cols, 2);
  EXPECT_EQ(rt.type(), cpu.type());
}

TEST(CudaMatBasic, ExplicitStreamsAndHostCopies) {
  cudaStream_t stream;
  ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (cudaStream_t selected : {cudaStream_t{}, stream}) {
    cv::Mat cpu(8, 16, CV_32FC1, cv::Scalar(17));
    CudaMat<float> uploaded(cpu, true, selected);
    EXPECT_EQ(cv::norm(cpu, uploaded.download(), cv::NORM_INF), 0);
    cpu.setTo(cv::Scalar(23));
    ASSERT_EQ(cudaSuccess, uploaded.upload(cpu));
    EXPECT_EQ(cv::norm(cpu, uploaded.download(), cv::NORM_INF), 0);
    CudaMat<float> batch(std::vector<cv::Mat>{cpu, cpu}, true, selected);
    EXPECT_EQ(cv::norm(cpu, batch.download(1), cv::NORM_INF), 0);

    CudaMat<float> gpu(1, cpu.cols, cpu.rows, 1, CUDA_PIXEL_FLOAT1, selected);
    ASSERT_EQ(
        cudaSuccess, cudaMemcpyAsync(gpu.data(), uploaded.data(), gpu.size(), cudaMemcpyDeviceToDevice, selected));
    CudaMat<float> view(gpu.data(), 1, cpu.cols, cpu.rows, 1, selected);
    EXPECT_FALSE(view.owns_memory());
    EXPECT_EQ(cv::norm(cpu, view.download(), cv::NORM_INF), 0);
  }
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
  EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
}

// clear_outside() stands in for a whole-buffer clear ahead of a write that covers `keep`, so it
// owes zero to every pixel outside the rectangle and must not touch one inside it - on each image
// of a batch, for a rectangle that hangs over an edge, and for one that misses the image, where
// there is nothing to keep. The rectangle is handed to the fill in bytes, so a pixel whose size is
// not a power of two is tried as well.
template <typename T>
void check_clear_outside(int channels, int depth) {
  constexpr int W = 37;
  constexpr int H = 23;
  const cv::Rect image(0, 0, W, H);
  cv::Mat pattern(H, W, CV_32FC(channels));
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      float* pixel = pattern.ptr<float>(y, x);
      for (int c = 0; c < channels; ++c) {
        pixel[c] = 1.0f + x + (c + 1) * y;
      }
    }
  }
  // Small integers, so the narrower depth holds every value exactly.
  cv::Mat fill;
  pattern.convertTo(fill, CV_MAKETYPE(depth, channels));
  const std::vector<cv::Rect> keeps = {
      cv::Rect(5, 4, 11, 7), // interior: all four strips
      image, // nothing to clear
      cv::Rect(0, 0, 9, H), // left column band
      cv::Rect(20, 0, 17, H), // right column band
      cv::Rect(0, 6, W, 5), // row band
      cv::Rect(-5, -3, 12, 9), // hangs over the top-left corner
      cv::Rect(30, 18, 50, 50), // hangs over the bottom-right corner
      cv::Rect(W, 0, 4, 4), // misses the image
      cv::Rect(3, 3, 0, 5), // empty
  };
  for (const cv::Rect& keep : keeps) {
    SCOPED_TRACE(testing::Message() << "keep " << keep);
    CudaMat<T> gpu(std::vector<cv::Mat>{fill, fill}, /*copy=*/true);
    ASSERT_EQ(cudaSuccess, gpu.clear_outside(keep, cudaStream_t{}));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    cv::Mat expected(H, W, pattern.type(), cv::Scalar::all(0));
#if !GPU_BACKEND_HIP
    // On ROCm the kept rectangle goes with the rest; see clear_outside().
    const cv::Rect kept = keep & image;
    if (!kept.empty()) {
      pattern(kept).copyTo(expected(kept));
    }
#endif
    for (int b = 0; b < gpu.batch_size(); ++b) {
      cv::Mat got;
      gpu.download(b).convertTo(got, CV_32F);
      EXPECT_EQ(cv::norm(expected, got, cv::NORM_INF), 0) << "batch item " << b;
    }
  }
}

TEST(CudaMatBasic, ClearOutsideZeroesEverythingButTheKeptRectangle) {
  check_clear_outside<float4>(4, CV_32F);
}
TEST(CudaMatBasic, ClearOutsideZeroesEverythingButTheKeptRectangleSixBytePixels) {
  check_clear_outside<half3>(3, CV_16F);
}

// is_flat_like() decides whether a blend may write a canvas as it writes its own workspace: one
// flat array of pixels. Each thing that has to match is varied on its own here, the rest held
// equal. It reads the two headers and nothing else, so these are views of memory nobody touches.
TEST(CudaMatBasic, FlatLikeNeedsTheSameTypeShapeBatchAndUnpaddedRows) {
  constexpr int W = 37, H = 23, B = 2;
  constexpr int flat_pitch = W * static_cast<int>(sizeof(float4));
  float4 memory{};
  const CudaMat<float4> workspace(SurfaceInfo{W, H, 0, &memory}, B);
  const auto flat_like = [&](int width, int height, int pitch, int batch) {
    return is_flat_like(CudaMat<float4>(SurfaceInfo{width, height, pitch, &memory}, batch), workspace);
  };
  EXPECT_TRUE(flat_like(W, H, 0, B));
  // A pitch that is spelled out and adds nothing is no padding.
  EXPECT_TRUE(flat_like(W, H, flat_pitch, B));
  EXPECT_FALSE(flat_like(W + 3, H, 0, B)) << "wider";
  EXPECT_FALSE(flat_like(W - 1, H, 0, B)) << "narrower";
  EXPECT_FALSE(flat_like(W, H + 1, 0, B)) << "taller";
  EXPECT_FALSE(flat_like(W, H - 1, 0, B)) << "shorter";
  EXPECT_FALSE(flat_like(W, H, 0, B + 1)) << "larger batch";
  EXPECT_FALSE(flat_like(W, H, 0, B - 1)) << "smaller batch";
  EXPECT_FALSE(flat_like(W, H, flat_pitch + 5 * static_cast<int>(sizeof(float4)), B)) << "padded rows";
  // Another pixel type is another array, whatever its shape. half4, uchar4 and float3 differ from
  // float4 in size; int4 is the same sixteen bytes and differs only in what they hold.
  EXPECT_FALSE(is_flat_like(CudaMat<half4>(SurfaceInfo{W, H, 0, &memory}, B), workspace));
  EXPECT_FALSE(is_flat_like(CudaMat<uchar4>(SurfaceInfo{W, H, 0, &memory}, B), workspace));
  EXPECT_FALSE(is_flat_like(CudaMat<float3>(SurfaceInfo{W, H, 0, &memory}, B), workspace));
  static_assert(sizeof(int4) == sizeof(float4), "int4 is here for having float4's size");
  EXPECT_FALSE(is_flat_like(CudaMat<int4>(SurfaceInfo{W, H, 0, &memory}, B), workspace));
  // The workspace's own rows are never padded, and its pitch is not consulted.
  EXPECT_TRUE(is_flat_like(workspace, workspace));
}

// A soft blend computed in floating point can store straight into an 8-bit canvas wherever the
// blend sources are the CUDA ones, and the stitchers send it there when blend_converts_to() says
// the canvas fits. This pins the predicate and no more: which pairs have the route, and which
// canvases. Whether a stitcher acts on the answer is for the stitcher tests, which hold every
// frame to the route its canvas calls for; the pixels are the same by either. Keyed on the one
// backend without it, so that a build which loses track of its backend fails here.
#if GPU_BACKEND_VULKAN
static_assert(!kBlendConvertsTo<uchar4, float4>);
#else
static_assert(kBlendConvertsTo<uchar4, float3> && kBlendConvertsTo<uchar4, float4>);
static_assert(kBlendConvertsTo<uchar4, half3> && kBlendConvertsTo<uchar4, half4>);
#endif
// Only to an 8-bit RGBA canvas, and only from floating point.
static_assert(!kBlendConvertsTo<float4, float4> && !kBlendConvertsTo<half4, half3>);
static_assert(!kBlendConvertsTo<uchar3, float3> && !kBlendConvertsTo<uchar4, uchar4>);

TEST(CudaMatBasic, BlendConvertsToAnEightBitCanvasOfTheSameShape) {
  constexpr int w = 24, h = 10, batch = 2;
  const bool converts = !GPU_BACKEND_VULKAN;
  const CudaMat<float4> workspace(batch, w, h);
  const CudaMat<half3> narrow_workspace(batch, w, h);
  ASSERT_TRUE(workspace.is_valid());
  ASSERT_TRUE(narrow_workspace.is_valid());

  // The size of the workspace, with or without padding between the rows.
  const CudaMat<uchar4> fitted(batch, w, h);
  const int padded_pitch = (w + 5) * static_cast<int>(sizeof(uchar4));
  CudaMat<unsigned char> padded_rows(batch, padded_pitch, h);
  const CudaMat<uchar4> padded(SurfaceInfo{w, h, padded_pitch, padded_rows.data()}, batch);
  ASSERT_EQ(padded.pitch(), padded_pitch);
  EXPECT_EQ(blend_converts_to(fitted, workspace), converts);
  EXPECT_EQ(blend_converts_to(padded, workspace), converts);
  EXPECT_EQ(blend_converts_to(fitted, narrow_workspace), converts);
  EXPECT_EQ(blend_converts_to(padded, narrow_workspace), converts);

  // Any other shape keeps the copy.
  EXPECT_FALSE(blend_converts_to(CudaMat<uchar4>(batch, w + 1, h), workspace));
  EXPECT_FALSE(blend_converts_to(CudaMat<uchar4>(batch, w - 1, h), workspace));
  EXPECT_FALSE(blend_converts_to(CudaMat<uchar4>(batch, w, h + 1), workspace));
  EXPECT_FALSE(blend_converts_to(CudaMat<uchar4>(batch, w, h - 1), workspace));
  EXPECT_FALSE(blend_converts_to(CudaMat<uchar4>(batch - 1, w, h), workspace));
  EXPECT_FALSE(blend_converts_to(CudaMat<uchar4>(batch + 1, w, h), workspace));

  // So does a canvas that is not 8-bit: one of the compute type is is_flat_like()'s to judge, and
  // the two never both say yes.
  const CudaMat<float4> flat(batch, w, h);
  EXPECT_FALSE(blend_converts_to(flat, workspace));
  EXPECT_TRUE(is_flat_like(flat, workspace));
  EXPECT_FALSE(is_flat_like(fitted, workspace));
  EXPECT_FALSE(blend_converts_to(CudaMat<half4>(batch, w, h), narrow_workspace));
}

#if GPU_BACKEND_CUDA
TEST(CudaMatBasic, ExplicitStreamAllocationAndFreeCanBeCaptured) {
  cudaStream_t stream;
  ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  {
    CudaMat<float> gpu(1, 16, 8, 1, stream);
    ASSERT_TRUE(gpu.is_valid());
    ASSERT_EQ(cudaSuccess, cudaMemsetAsync(gpu.data(), 0, gpu.size(), stream));
  }
  cudaGraph_t graph;
  ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t executable;
  ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream));
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
  EXPECT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
  EXPECT_EQ(cudaSuccess, cudaGraphDestroy(graph));
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}
#endif
