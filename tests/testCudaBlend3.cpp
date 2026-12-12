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
      {0, 0, 0, 0} // End-of-array marker
  };

  // The short options string:
  // 's' for --show (no argument),
  // 'g:' means option 'g' requires an argument,
  // 'd:' means option 'd' requires an argument.
  const char* short_opts = "spg:d:o:c:l:b:m:f:M:C:i:";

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
                     " [--compact 0|1] [--iterations <value>]"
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
  if (sample_img_image_0.empty()) {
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

  // Configurable parameter: number of pyramid levels.
#if 1
#if 1
  using T_pipeline = uchar4;
  // using T_pipeline = uchar3;
  // using T_pipeline = float3;
  using T_compute = float4;
  // using T_compute = float3;
  // using T_compute = half3;
#else
  using T_pipeline = float3;
  using T_compute = float3;
#endif
#else
  using T_pipeline = float;
  using T_compute = __half;
#endif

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

  hm::pano::cuda::CudaStitchPano3<T_pipeline, T_compute> pano(
      batch_size,
      blend_settings,
      control_masks,
      /*quiet=*/false,
      /*max_output_width=*/0,
      /*minimize_blend=*/minimize_blend != 0,
      /*compact_workspace=*/compact_workspace != 0);
  if (!pano.status().ok()) {
    std::cerr << pano.status().message() << std::endl;
    return pano.status().code();
  }

  std::cout << "Canvas size: " << pano.canvas_width() << " x " << pano.canvas_height() << std::endl;

  const int cvPipelineType = cudaPixelTypeToCvType(hm::CudaTypeToPixelType<T_pipeline>::value);

  if (sample_img_image_0.type() != cvPipelineType) {
    if (std::is_floating_point<BaseScalar_t<T_pipeline>>()) {
      sample_img_image_0.convertTo(sample_img_image_0, cvPipelineType, 1.0 / 255.0);
      sample_img_image_1.convertTo(sample_img_image_1, cvPipelineType, 1.0 / 255.0);
      sample_img_image_2.convertTo(sample_img_image_1, cvPipelineType, 1.0 / 255.0);
    } else {
      if (sizeof(T_pipeline) / sizeof(BaseScalar_t<T_pipeline>) == 4) {
        cv::cvtColor(sample_img_image_0, sample_img_image_0, cv::COLOR_BGR2BGRA);
        cv::cvtColor(sample_img_image_1, sample_img_image_1, cv::COLOR_BGR2BGRA);
        cv::cvtColor(sample_img_image_2, sample_img_image_2, cv::COLOR_BGR2BGRA);
      }
    }
  }

  hm::CudaMat<T_pipeline> inputImage0(as_batch(sample_img_image_0, batch_size));
  hm::CudaMat<T_pipeline> inputImage1(as_batch(sample_img_image_1, batch_size));
  hm::CudaMat<T_pipeline> inputImage2(as_batch(sample_img_image_2, batch_size));

  auto canvas = std::make_unique<hm::CudaMat<T_pipeline>>(pano.batch_size(), pano.canvas_width(), pano.canvas_height());

  auto blendedCanvasResult = pano.process(inputImage0, inputImage1, inputImage2, stream, std::move(canvas));
  if (!blendedCanvasResult.ok()) {
    std::cerr << blendedCanvasResult.status().message() << std::endl;
    return blendedCanvasResult.status().code();
  }
  canvas = blendedCanvasResult.ConsumeValueOrDie();

  cudaStreamSynchronize(stream);

  if (show) {
    SHOW_SCALED(canvas, 0.25);
    // hm::utils::show_surface("Canvas", canvas->surface(), /*wait=*/true);
    usleep(10000);
  }

  if (perf) {
    // steady_clock, not system_clock: the latter is not monotonic. And keep sub-millisecond
    // resolution - truncating to whole milliseconds over 100 frames quantizes the result to
    // ~0.2%, which is coarser than most of what this benchmark is used to detect.
    const auto start = std::chrono::steady_clock::now();

    size_t frame_count = iterations > 0 ? static_cast<size_t>(iterations) : 100;
    for (size_t i = 0; i < frame_count; ++i) {
      canvas = pano.process(inputImage0, inputImage1, inputImage2, stream, std::move(canvas)).ConsumeValueOrDie();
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
  // rather than the first one, which is what catches scratch a later frame inherits from an
  // earlier one. Without --perf there is only ever one frame and nothing changes.
  if (!output.empty()) {
    cv::imwrite(output, canvas->download());
  }

  cudaStreamDestroy(stream);

  return cudaSuccess;
}
