#include "benchPixelTypes.h"
#include "cupano/cuda/cudaStatus.h"
#include "cupano/pano/controlMasksN.h"
#include "cupano/pano/cudaMat.h"
#include "cupano/pano/cudaPanoN.h"
#include "cupano/utils/showImage.h"

#include <opencv2/opencv.hpp>
#include "cupano/gpu/gpu_runtime.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <type_traits>

#include <getopt.h>
#include <unistd.h>

static std::vector<cv::Mat> as_batch(const cv::Mat& mat, int batch_size) {
  std::vector<cv::Mat> batch;
  batch.reserve(batch_size);
  for (int i = 0; i < batch_size; ++i)
    batch.emplace_back(mat.clone());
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
  int num_images = 3;
  int minimize_blend = 1;
  int compact_workspace = 0;
  int iterations = 100;
  int borrow_output = 0;
  bool canvas_hash = false;
  hm::pano::BlendSettings blend_settings{0};
};

template <typename T_input, typename T_pipeline, typename T_compute>
int stitch_and_time(
    const Options& options,
    const std::vector<cv::Mat>& imgs_cv,
    const hm::pano::ControlMasksN& control_masks,
    cudaStream_t stream) {
  hm::pano::cuda::CudaStitchPanoN<T_pipeline, T_compute> pano(
      options.batch_size,
      options.blend_settings,
      control_masks,
      /*minimize_blend=*/options.minimize_blend != 0,
      /*quiet=*/false,
      /*max_output_width=*/0,
      /*compact_workspace=*/options.compact_workspace != 0);
  if (!pano.status().ok()) {
    std::cerr << pano.status().message() << std::endl;
    return pano.status().code();
  }
  std::cout << "Canvas size: " << pano.canvas_width() << " x " << pano.canvas_height() << std::endl;

  // Upload to device and prepare pointers
  std::vector<std::unique_ptr<hm::CudaMat<T_input>>> inputs;
  std::vector<const hm::CudaMat<T_input>*> input_ptrs;
  inputs.reserve(options.num_images);
  input_ptrs.reserve(options.num_images);
  for (int i = 0; i < options.num_images; ++i) {
    inputs.emplace_back(
        std::make_unique<hm::CudaMat<T_input>>(
            as_batch(hm::bench::to_input_mat<T_input>(imgs_cv[i]), options.batch_size)));
    input_ptrs.push_back(inputs.back().get());
  }

  hm::bench::Canvas<T_pipeline> canvas(
      options.borrow_output != 0, pano.batch_size(), pano.canvas_width(), pano.canvas_height());

  auto blendedCanvasResult = pano.process(input_ptrs, stream, canvas.take(), canvas.borrow());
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
    hm::utils::display_scaled_image("canvas", hm::bench::to_writable_mat(canvas.latest().download()), 1, /*wait=*/true);
    usleep(10000);
  }

  if (options.perf) {
    // steady_clock, not system_clock: the latter is not monotonic. And keep sub-millisecond
    // resolution - truncating to whole milliseconds over 100 frames quantizes the result to
    // ~0.2%, which is coarser than most of what this benchmark is used to detect.
    const auto start = std::chrono::steady_clock::now();
    size_t frame_count = options.iterations > 0 ? static_cast<size_t>(options.iterations) : 100;
    for (size_t i = 0; i < frame_count; ++i) {
      canvas.put(pano.process(input_ptrs, stream, canvas.take(), canvas.borrow()).ConsumeValueOrDie());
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
  if (!options.output.empty())
    cv::imwrite(options.output, hm::bench::to_writable_mat(canvas.latest().download()));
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
// allocator returned whichever frame came first. A standard workspace here blends into
// cudaBlendOut, which no remap writes, so with one no remap buffer's clear is under test at all.
template <typename T_input, typename T_pipeline, typename T_compute>
int hash_after_another_frame(
    const Options& options,
    const std::vector<cv::Mat>& imgs_cv,
    const hm::pano::ControlMasksN& control_masks,
    cudaStream_t stream) {
  hm::pano::cuda::CudaStitchPanoN<T_pipeline, T_compute> pano(
      options.batch_size,
      options.blend_settings,
      control_masks,
      /*minimize_blend=*/options.minimize_blend != 0,
      /*quiet=*/true,
      /*max_output_width=*/0,
      /*compact_workspace=*/options.compact_workspace != 0);
  if (!pano.status().ok()) {
    std::cerr << pano.status().message() << std::endl;
    return pano.status().code();
  }

  hm::bench::Canvas<T_pipeline> canvas(
      options.borrow_output != 0, pano.batch_size(), pano.canvas_width(), pano.canvas_height());
  for (const bool other : {true, false}) {
    std::vector<std::unique_ptr<hm::CudaMat<T_input>>> inputs;
    std::vector<const hm::CudaMat<T_input>*> input_ptrs;
    for (int i = 0; i < options.num_images; ++i) {
      const cv::Mat bgr = other ? hm::bench::other_frame(imgs_cv[i]) : imgs_cv[i];
      inputs.emplace_back(
          std::make_unique<hm::CudaMat<T_input>>(as_batch(hm::bench::to_input_mat<T_input>(bgr), options.batch_size)));
      input_ptrs.push_back(inputs.back().get());
    }
    auto result = pano.process(input_ptrs, stream, canvas.take(), canvas.borrow());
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
    const std::vector<cv::Mat>& imgs_cv,
    const hm::pano::ControlMasksN& control_masks,
    cudaStream_t stream) {
  // One stitcher at a time: the first is gone, and its workspace with it, before the second is built.
  const int rc = stitch_and_time<T_input, T_pipeline, T_compute>(options, imgs_cv, control_masks, stream);
  if (rc != cudaSuccess || !options.canvas_hash) {
    return rc;
  }
  return hash_after_another_frame<T_input, T_pipeline, T_compute>(options, imgs_cv, control_masks, stream);
}

int dispatch(
    hm::bench::PixelTypes pixel_types,
    const Options& options,
    const std::vector<cv::Mat>& imgs_cv,
    const hm::pano::ControlMasksN& control_masks,
    cudaStream_t stream) {
  BENCH_DISPATCH_PIXEL_TYPES(pixel_types, options, imgs_cv, control_masks, stream);
}

} // namespace

int main(int argc, char** argv) {
  bool perf = false;
  bool show = false;
  std::string game_id;
  std::string directory;
  std::string output;
  int device_id = 0;
  int batch_size = 1;
  int num_images = 3; // default to 3, supports N >= 2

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
  bool canvas_hash = false;
  std::string pixel_types_name = "u8-f32";

  static struct option long_options[] = {
      {"show", no_argument, 0, 's'},
      {"perf", no_argument, 0, 'p'},
      {"game-id", required_argument, 0, 'g'},
      {"levels", required_argument, 0, 'l'},
      {"directory", required_argument, 0, 'd'},
      {"output", required_argument, 0, 'o'},
      {"cuda-device", required_argument, 0, 'c'},
      {"batch-size", required_argument, 0, 'b'},
      {"num-images", required_argument, 0, 'n'},
      {"blend-mode", required_argument, 0, 'm'},
      {"feather", required_argument, 0, 'f'},
      {"minimize", required_argument, 0, 'M'},
      {"compact", required_argument, 0, 'C'},
      {"iterations", required_argument, 0, 'i'},
      {"pixel-types", required_argument, 0, 'T'},
      {"borrow-output", required_argument, 0, 'B'}, // --borrow-output 0|1
      {"canvas-hash", no_argument, 0, 'H'}, // --canvas-hash (flag)
      {0, 0, 0, 0}};

  const char* short_opts = "spg:d:o:c:l:b:n:m:f:M:C:i:T:B:H";
  int option_index = 0;
  int opt;
  while ((opt = getopt_long(argc, argv, short_opts, long_options, &option_index)) != -1) {
    switch (opt) {
      case 'l':
        num_levels = std::atoi(optarg);
        break;
      case 'm':
        blend_mode = optarg;
        break;
      case 'f':
        feather_fraction = static_cast<float>(std::atof(optarg));
        break;
      case 'M':
        minimize_blend = std::atoi(optarg);
        break;
      case 'C':
        compact_workspace = std::atoi(optarg);
        break;
      case 'i':
        iterations = std::atoi(optarg);
        break;
      case 'T':
        pixel_types_name = optarg;
        break;
      case 'B': // --borrow-output
        borrow_output = std::atoi(optarg);
        break;
      case 'H': // --canvas-hash
        canvas_hash = true;
        break;
      case 'b':
        batch_size = std::atoi(optarg);
        break;
      case 'p':
        perf = true;
        break;
      case 's':
        show = true;
        break;
      case 'c':
        device_id = std::atoi(optarg);
        break;
      case 'g':
        game_id = optarg;
        break;
      case 'd':
        directory = optarg;
        break;
      case 'o':
        output = optarg;
        break;
      case 'n':
        num_images = std::max(2, std::atoi(optarg));
        break;
      case '?':
        std::cerr << "Usage: " << argv[0]
                  << " [--show] [--perf] [--game-id <id>] [--directory <dir>] [--cuda-device <v>] [--output <v>]"
                     " [--levels <v>] [--batch-size <v>] [--num-images <N>]"
                     " [--blend-mode hard|laplacian|alpha|auto] [--feather <fraction>] [--minimize 0|1]"
                     " [--compact 0|1] [--iterations <v>] [--pixel-types "
                  << hm::bench::pixel_types_usage() << "] [--borrow-output 0|1] [--canvas-hash]" << std::endl;
        return 2;
      default:
        break;
    }
  }

  cudaSetDevice(device_id);
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  if (directory.empty())
    directory = std::string(::getenv("HOME")) + "/Videos";
  if (!game_id.empty())
    directory += std::string("/") + game_id;

  // Load N input images: image0.png .. image{N-1}.png
  std::vector<cv::Mat> imgs_cv;
  imgs_cv.reserve(num_images);
  for (int i = 0; i < num_images; ++i) {
    std::string path = directory + "/image" + std::to_string(i) + ".png";
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) {
      std::cerr << "Unable to load image: " << path << std::endl;
      return 1;
    }
    imgs_cv.push_back(std::move(img));
  }

  hm::pano::ControlMasksN control_masks;
  if (!control_masks.load(directory, num_images)) {
    std::cerr << "Failed to load control masks from directory: " << directory << "; errno: " << strerror(errno)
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
  options.num_images = num_images;
  options.minimize_blend = minimize_blend;
  options.compact_workspace = compact_workspace;
  options.iterations = iterations;
  options.borrow_output = borrow_output;
  options.canvas_hash = canvas_hash;
  options.blend_settings = blend_settings;

  std::cout << "Pixel types: " << hm::bench::pixel_types_name(pixel_types) << std::endl;
  const int rc = dispatch(pixel_types, options, imgs_cv, control_masks, stream);

  cudaStreamDestroy(stream);
  return rc;
}
