#include "benchPixelTypes.h"
#include "cupano/cuda/cudaStatus.h"
#include "cupano/pano/controlMasks3.h"
#include "cupano/pano/cudaMat.h"
#include "cupano/pano/cudaPano3.h"
#include "cupano/utils/showImage.h"

#include <opencv2/opencv.hpp>
#include "cupano/gpu/gpu_runtime.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <type_traits>

#include <opencv2/core/hal/interface.h>

#include <opencv2/imgcodecs.hpp>

#include <fcntl.h>
#include <getopt.h>
#include <stdio.h>
#include <termios.h>
#include <unistd.h>

std::vector<cv::Mat> as_batch(const cv::Mat& mat, int batch_size) {
  std::vector<cv::Mat> batch;
  batch.reserve(batch_size);
  for (int i = 0; i < batch_size; ++i) {
    batch.emplace_back(mat.clone());
  }
  return batch;
}

namespace {

// Everything the run needs that does not depend on the pixel types, so the templated part below
// stays limited to the part that actually varies between configurations.
struct Options {
  bool perf = false;
  bool show = false;
  std::string output;
  int batch_size = 1;
  int minimize_blend = 1;
  int compact_workspace = 0;
  int iterations = 100;
  int borrow_output = 0;
  int fused = 1;
  bool canvas_hash = false;
  hm::pano::BlendSettings blend_settings{0};
};

template <typename T_input, typename T_pipeline, typename T_compute>
int stitch_and_time(
    const Options& options,
    const cv::Mat& sample_img_image_0,
    const cv::Mat& sample_img_image_1,
    const cv::Mat& sample_img_image_2,
    const hm::pano::ControlMasks3& control_masks,
    cudaStream_t stream) {
  hm::pano::cuda::CudaStitchPano3<T_pipeline, T_compute> pano(
      options.batch_size,
      options.blend_settings,
      control_masks,
      /*quiet=*/false,
      /*max_output_width=*/0,
      /*minimize_blend=*/options.minimize_blend != 0,
      /*compact_workspace=*/options.compact_workspace != 0);
  if (!pano.status().ok()) {
    std::cerr << pano.status().message() << std::endl;
    return pano.status().code();
  }

  std::cout << "Canvas size: " << pano.canvas_width() << " x " << pano.canvas_height() << std::endl;

  hm::CudaMat<T_input> inputImage0(as_batch(hm::bench::to_input_mat<T_input>(sample_img_image_0), options.batch_size));
  hm::CudaMat<T_input> inputImage1(as_batch(hm::bench::to_input_mat<T_input>(sample_img_image_1), options.batch_size));
  hm::CudaMat<T_input> inputImage2(as_batch(hm::bench::to_input_mat<T_input>(sample_img_image_2), options.batch_size));

  hm::bench::Canvas<T_pipeline> canvas(
      options.borrow_output != 0, pano.batch_size(), pano.canvas_width(), pano.canvas_height());

  auto blendedCanvasResult =
      pano.process(inputImage0, inputImage1, inputImage2, stream, canvas.take(), options.fused != 0, canvas.borrow());
  if (!blendedCanvasResult.ok()) {
    std::cerr << blendedCanvasResult.status().message() << std::endl;
    return blendedCanvasResult.status().code();
  }
  canvas.put(blendedCanvasResult.ConsumeValueOrDie());

  cudaStreamSynchronize(stream);
  // The frame that finds the scratch as the allocator left it. With --perf the hash printed after
  // the loop is of the last frame instead, which finds it as the frame before left it. That frame
  // was this same one, so the two hashes differ only if what a frame leaves behind changes the
  // next stitch of the same picture; see hash_after_another_frame.
  if (options.canvas_hash) {
    std::cout << "First canvas hash: " << std::hex << hm::bench::canvas_hash(canvas.latest()) << std::dec << std::endl;
  }

  if (options.show) {
    hm::utils::display_scaled_image(
        "canvas", hm::bench::to_writable_mat(canvas.latest().download()), 0.25, /*wait=*/true);
    usleep(10000);
  }

  if (options.perf) {
    // steady_clock, not system_clock: the latter is not monotonic. And keep sub-millisecond
    // resolution - truncating to whole milliseconds over 100 frames quantizes the result to
    // ~0.2%, which is coarser than most of what this benchmark is used to detect.
    const auto start = std::chrono::steady_clock::now();

    size_t frame_count = options.iterations > 0 ? static_cast<size_t>(options.iterations) : 100;
    for (size_t i = 0; i < frame_count; ++i) {
      canvas.put(
          pano.process(
                  inputImage0, inputImage1, inputImage2, stream, canvas.take(), options.fused != 0, canvas.borrow())
              .ConsumeValueOrDie());
      cudaStreamSynchronize(stream);
    }

    const auto stop = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double frames = static_cast<double>(frame_count) * pano.batch_size();
    const double sec_per_frame = (ms / 1000.0) / frames;
    std::cout << "Blend speed: " << (1.0 / sec_per_frame) << "fps"
              << " (" << (ms / frames) << " ms/frame)" << std::endl;
  }
  // Dumped after the timing loop, not before it: with --perf this writes the steady-state frame
  // rather than the first one. The loop repeats one frame, so this catches inherited scratch that
  // builds up, such as a pyramid that takes in its own last output and drifts. It cannot catch a
  // stale pixel that is handed through as it is: left by the same picture, it is the pixel this
  // frame should have anyway. Without --perf there is only ever one frame and nothing changes.
  if (!options.output.empty()) {
    cv::imwrite(options.output, hm::bench::to_writable_mat(canvas.latest().download()));
  }
  if (options.canvas_hash) {
    std::cout << "Canvas hash: " << std::hex << hm::bench::canvas_hash(canvas.latest()) << std::dec << std::endl;
  }

  return cudaSuccess;
}

// The third --canvas-hash line: the frame above, stitched after a different one. A stale pixel
// that survives into the next frame is invisible while every frame is the same picture, and one
// that is never rewritten stays the first frame's for good, so stitching another frame and then
// this one again on the stitcher above would still come out right. This takes a second stitcher,
// built the same way, whose first frame is the other one. A correct stitcher prints the first
// frame's hash again.
//
// What it shows is a clear or a store that a later frame depends on: the hash moves only if a
// pixel written while stitching the other frame is read while stitching this one. Past its own
// remap footprint the only scratch a frame writes is the blend destination, so that buffer's
// clear is what this checks. It says nothing about scratch no frame writes, which holds what the
// allocator returned whichever frame came first.
template <typename T_input, typename T_pipeline, typename T_compute>
int hash_after_another_frame(
    const Options& options,
    const cv::Mat& sample_img_image_0,
    const cv::Mat& sample_img_image_1,
    const cv::Mat& sample_img_image_2,
    const hm::pano::ControlMasks3& control_masks,
    cudaStream_t stream) {
  hm::pano::cuda::CudaStitchPano3<T_pipeline, T_compute> pano(
      options.batch_size,
      options.blend_settings,
      control_masks,
      /*quiet=*/true,
      /*max_output_width=*/0,
      /*minimize_blend=*/options.minimize_blend != 0,
      /*compact_workspace=*/options.compact_workspace != 0);
  if (!pano.status().ok()) {
    std::cerr << pano.status().message() << std::endl;
    return pano.status().code();
  }

  hm::bench::Canvas<T_pipeline> canvas(
      options.borrow_output != 0, pano.batch_size(), pano.canvas_width(), pano.canvas_height());
  for (const bool other : {true, false}) {
    const auto upload = [&](const cv::Mat& bgr) {
      return as_batch(hm::bench::to_input_mat<T_input>(other ? hm::bench::other_frame(bgr) : bgr), options.batch_size);
    };
    hm::CudaMat<T_input> inputImage0(upload(sample_img_image_0));
    hm::CudaMat<T_input> inputImage1(upload(sample_img_image_1));
    hm::CudaMat<T_input> inputImage2(upload(sample_img_image_2));
    auto result =
        pano.process(inputImage0, inputImage1, inputImage2, stream, canvas.take(), options.fused != 0, canvas.borrow());
    if (!result.ok()) {
      std::cerr << result.status().message() << std::endl;
      return result.status().code();
    }
    canvas.put(result.ConsumeValueOrDie());
    cudaStreamSynchronize(stream);
  }
  std::cout << "Canvas hash after another frame: " << std::hex << hm::bench::canvas_hash(canvas.latest()) << std::dec
            << std::endl;
  return cudaSuccess;
}

template <typename T_input, typename T_pipeline, typename T_compute>
int run(
    const Options& options,
    const cv::Mat& sample_img_image_0,
    const cv::Mat& sample_img_image_1,
    const cv::Mat& sample_img_image_2,
    const hm::pano::ControlMasks3& control_masks,
    cudaStream_t stream) {
  // One stitcher at a time: the first is gone, and its workspace with it, before the second is built.
  const int rc = stitch_and_time<T_input, T_pipeline, T_compute>(
      options, sample_img_image_0, sample_img_image_1, sample_img_image_2, control_masks, stream);
  if (rc != cudaSuccess || !options.canvas_hash) {
    return rc;
  }
  return hash_after_another_frame<T_input, T_pipeline, T_compute>(
      options, sample_img_image_0, sample_img_image_1, sample_img_image_2, control_masks, stream);
}

int dispatch(
    hm::bench::PixelTypes pixel_types,
    const Options& options,
    const cv::Mat& sample_img_image_0,
    const cv::Mat& sample_img_image_1,
    const cv::Mat& sample_img_image_2,
    const hm::pano::ControlMasks3& control_masks,
    cudaStream_t stream) {
  BENCH_DISPATCH_PIXEL_TYPES(
      pixel_types, options, sample_img_image_0, sample_img_image_1, sample_img_image_2, control_masks, stream);
}

} // namespace

int main(int argc, char** argv) {
  // Usage check.

  bool perf = false;
  bool show = false;
  std::string game_id;
  std::string directory;
  std::string output;
  int device_id = 0;
  int batch_size = 1;

#ifdef __aarch64__
  int num_levels = 0;
#else
  int num_levels = 6;
#endif

  // Blend-operator selection. Default "auto" keeps the historical meaning of --levels, in which 0
  // is a hard seam and anything else is a Laplacian pyramid of that depth.
  std::string blend_mode = "auto";
  float feather_fraction = hm::pano::BlendSettings::kDefaultFeatherFraction;
  int minimize_blend = 1;
  int compact_workspace = 0;
  int iterations = 100;
  int borrow_output = 0;
  // CudaStitchPano3::process's `fused`: 0 takes the reference remap route instead of the fused one.
  int fused = 1;
  bool canvas_hash = false;
  std::string pixel_types_name = "u8-f32";

  // Define the long options.
  // The 'val' field provides a short option equivalent.
  static struct option long_options[] = {
      {"show", no_argument, 0, 's'}, // --show (flag)
      {"perf", no_argument, 0, 'p'}, // --perf (flag)
      {"game-id", required_argument, 0, 'g'}, // --game-id <value>
      {"levels", required_argument, 0, 'l'}, // --levels <value>
      {"directory", required_argument, 0, 'd'}, // --directory <value>
      {"output", required_argument, 0, 'o'}, // --output <value>
      {"cuda-device", required_argument, 0, 'c'}, // --cuda-device <value>
      {"batch-size", required_argument, 0, 'b'}, // --batch-size <value>
      {"blend-mode", required_argument, 0, 'm'}, // --blend-mode hard|laplacian|alpha|auto
      {"feather", required_argument, 0, 'f'}, // --feather <fraction>
      {"minimize", required_argument, 0, 'M'}, // --minimize 0|1
      {"compact", required_argument, 0, 'C'}, // --compact 0|1
      {"iterations", required_argument, 0, 'i'}, // --iterations <value>
      {"pixel-types", required_argument, 0, 'T'}, // --pixel-types <name>
      {"borrow-output", required_argument, 0, 'B'}, // --borrow-output 0|1
      {"canvas-hash", no_argument, 0, 'H'}, // --canvas-hash (flag)
      {"fused", required_argument, 0, 'F'}, // --fused 0|1
      {0, 0, 0, 0} // End-of-array marker
  };

  // The short options string:
  // 's' for --show (no argument),
  // 'g:' means option 'g' requires an argument,
  // 'd:' means option 'd' requires an argument.
  const char* short_opts = "spg:d:o:c:l:b:m:f:M:C:i:T:B:HF:";

  int option_index = 0;
  int opt;
  // Loop through and parse each option.
  while ((opt = getopt_long(argc, argv, short_opts, long_options, &option_index)) != -1) {
    switch (opt) {
      case 'l': // --levels
        num_levels = std::atoi(optarg);
        break;
      case 'm': // --blend-mode
        blend_mode = optarg;
        break;
      case 'f': // --feather
        feather_fraction = static_cast<float>(std::atof(optarg));
        break;
      case 'M': // --minimize
        minimize_blend = std::atoi(optarg);
        break;
      case 'C': // --compact
        compact_workspace = std::atoi(optarg);
        break;
      case 'i': // --iterations
        iterations = std::atoi(optarg);
        break;
      case 'T': // --pixel-types
        pixel_types_name = optarg;
        break;
      case 'B': // --borrow-output
        borrow_output = std::atoi(optarg);
        break;
      case 'H': // --canvas-hash
        canvas_hash = true;
        break;
      case 'F': // --fused
        fused = std::atoi(optarg);
        break;
      case 'b':
        batch_size = std::atoi(optarg);
        break;
      case 'p': // --perf
        perf = true;
        break;
      case 's': // --show
        show = true;
        break;
      case 'c': // --cuda-device
        device_id = std::atoi(optarg);
        break;
      case 'g': // --game-id
        game_id = optarg;
        break;
      case 'd': // --directory
        directory = optarg;
        break;
      case 'o': // --directory
        output = optarg;
        break;
      case '?': // Unknown option or missing required argument.
        std::cerr << "Usage: " << argv[0]
                  << " [--show] [--perf] [--game-id <id>] [--directory <dir>] [--cuda-device <value>]"
                     " [--output <value>] [--levels <value>] [--batch-size <value>]"
                     " [--blend-mode hard|laplacian|alpha|auto] [--feather <fraction>] [--minimize 0|1]"
                     " [--compact 0|1] [--iterations <value>] [--pixel-types "
                  << hm::bench::pixel_types_usage() << "] [--borrow-output 0|1] [--canvas-hash] [--fused 0|1]"
                  << std::endl;
        exit(EXIT_FAILURE);
      default:
        break;
    }
  }

  // (Optional) Process any remaining non-option arguments.
  if (optind < argc) {
    std::cout << "Non-option arguments: ";
    for (int i = optind; i < argc; ++i)
      std::cout << argv[i] << " ";
    std::cout << std::endl;
  }

  cudaSetDevice(device_id);
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  if (directory.empty()) {
    directory = std::string(::getenv("HOME")) + "/Videos";
  }
  if (!game_id.empty()) {
    directory += std::string("/") + game_id;
  }

  // Left video frame
  std::string sample_img_image_0_path = directory + "/image0.png";
  // Middle video frame
  std::string sample_img_image_1_path = directory + "/image1.png";
  // Right video frame
  std::string sample_img_image_2_path = directory + "/image2.png";

  cv::Mat sample_img_image_0 = cv::imread(sample_img_image_0_path, cv::IMREAD_COLOR);
  if (sample_img_image_0.empty()) {
    std::cerr << "Unable to load image: " << sample_img_image_0_path << std::endl;
    return 1;
  }
  cv::Mat sample_img_image_1 = cv::imread(sample_img_image_1_path, cv::IMREAD_COLOR);
  if (sample_img_image_1.empty()) {
    std::cerr << "Unable to load image: " << sample_img_image_1_path << std::endl;
    return 1;
  }
  cv::Mat sample_img_image_2 = cv::imread(sample_img_image_2_path, cv::IMREAD_COLOR);
  if (sample_img_image_2.empty()) {
    std::cerr << "Unable to load image: " << sample_img_image_2_path << std::endl;
    return 1;
  }

  hm::pano::ControlMasks3 control_masks;
  if (!control_masks.load(directory)) {
    std::cerr << "Failed to load control masks from directory: " << directory << ", reason: " << strerror(errno)
              << std::endl;
    return 1;
  }

  hm::bench::PixelTypes pixel_types = hm::bench::PixelTypes::kU8F32;
  if (!hm::bench::parse_pixel_types(pixel_types_name, &pixel_types)) {
    std::cerr << "Unknown --pixel-types: " << pixel_types_name << " (expected " << hm::bench::pixel_types_usage() << ")"
              << std::endl;
    return 1;
  }

  hm::pano::BlendSettings blend_settings(num_levels);
  if (blend_mode == "hard") {
    blend_settings = hm::pano::BlendSettings::HardSeam();
  } else if (blend_mode == "laplacian") {
    blend_settings = hm::pano::BlendSettings::Laplacian(num_levels > 0 ? num_levels : 1);
  } else if (blend_mode == "alpha") {
    blend_settings = hm::pano::BlendSettings::Alpha(feather_fraction);
  } else if (blend_mode != "auto") {
    std::cerr << "Unknown --blend-mode: " << blend_mode << " (expected hard|laplacian|alpha|auto)" << std::endl;
    return 1;
  }

  Options options;
  options.perf = perf;
  options.show = show;
  options.output = output;
  options.batch_size = batch_size;
  options.minimize_blend = minimize_blend;
  options.compact_workspace = compact_workspace;
  options.iterations = iterations;
  options.borrow_output = borrow_output;
  options.fused = fused;
  options.canvas_hash = canvas_hash;
  options.blend_settings = blend_settings;

  std::cout << "Pixel types: " << hm::bench::pixel_types_name(pixel_types) << std::endl;
  const int rc =
      dispatch(pixel_types, options, sample_img_image_0, sample_img_image_1, sample_img_image_2, control_masks, stream);

  cudaStreamDestroy(stream);

  return rc;
}
