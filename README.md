Fast panorama stitching of two images.

Used for stitching two high-resolution (5K) GoPro videos into a single (roughly) 8500x3300 panorama video.
This repo simply delivers the high-performance stitching code.  Running through each frame of videos and stitching them is not currently part of this repo, since this repo is focused mainly on the stitching code wrt a single frame.

```
Speed on RTX4090 with 6 laplacian levels:     340 fps
Speed on Jetson with 6 levels:                  8 fps
Speed on Jetson with 0 levels:                 20 fps
```

For the Jetson, scaling down the pano config to around 6000 pixels width brings it up to 50 fps

Procedure:

Install Hugin and Enblend:
```
sudo apt-get install hugin hugin-tools enblend
```

Maybe install bazelisk
```
./scripts/install_bazelisk.sh
```

Build the code
```
bazelisk build //...
```

Put the left and right videos into some directory
Run the configuration to configure the stitching. 
It will write some project and mapping files (along with keypoint matching illustrations to) the directory where the videos reside.
```
python scripts/create_control_points.py <path to left video> <path to right video>
```
 
Run the stitching test
```
./bazel-bin/tests/test_cuda_blend --show --perf --output=myframe.png --directory=<directory where the video was/project files were saved>
```

Left frame:
![alt text](./assets/left.png)

Right frame:
![alt text](./assets/right.png)

Key points (SuperPoint)
![alt text](./assets/keypoints.png)

Matches (LightGlue)
![alt text](./assets/matches.png)

Stitched Panorama (CUDA Kernels, hard seam or laplacian blending)
![alt text](./assets/s.png)

## Working Examples

The commands below are tested on the provided assets using the Python from the `ubuntu` conda env and the built Bazel binaries.

### 1) Two-Image Stitch (assets/left.png + assets/right.png)

- Generate control points and Hugin mappings (writes into `assets/`):
```
python3 scripts/create_control_points.py --left assets/left.png --right assets/right.png --max-control-points 200
```
- Run the CUDA stitcher (0 levels = hard seam, fastest):
```
./bazel-bin/tests/test_cuda_blend --levels=6 --directory=assets --output=assets/pano_left_right.png
```
- View the result:
```
viewnior assets/pano_left_right.png &
```
- Result preview (clickable path): `assets/pano_left_right.png`

Example outputs and diagnostics written to `assets/`:
- Matches: `assets/matches.png`
- Keypoints: `assets/keypoints.png`
- Seam file (from enblend): `assets/seam_file.png`
- Mappings: `assets/mapping_000{0,1}_[xy].tif`

### 2) Three-Image Stitch (assets/weir_1,2,3 → assets/three/)

Prepare a small working folder and convert the inputs to the naming the demos expect (`image0.png`, `image1.png`, `image2.png`):
```
mkdir -p assets/three
ffmpeg -y -loglevel error -i assets/weir_1.jpg assets/three/image0.png
ffmpeg -y -loglevel error -i assets/weir_2.jpg assets/three/image1.png
ffmpeg -y -loglevel error -i assets/weir_3.jpg assets/three/image2.png
```

Create the Hugin project, find control points with LightGlue, optimize, and export remap files (`mapping_000i_[xy].tif`) and warped layers (`mapping_000i.tif`):
```
cd assets/three
python3 ../../scripts/create_control_points_multi.py --inputs image0.png image1.png image2.png --max-control-points 200
```

Generate the seam mask with multiblend (recommended for 3+). This uses the Bazel external `@multiblend`:
```
bazelisk run @multiblend//:multiblend -- --save-seams=seam_file.png -o panorama.tif mapping_????.tif
```
Alternatively, you can use enblend (also available as Bazel external `@enblend`) and convert to a 3‑class paletted mask automatically:
```
python3 ../../scripts/generate_seam.py --directory=$(pwd) --num-images=3 --seam enblend
```

Stitch using the 3-image path (6 levels) and view it:
```
cd -
./bazel-bin/tests/test_cuda_blend3 --levels=6 --directory=assets/three --output=assets/three/pano_three_3way.png
viewnior assets/three/pano_three_3way.png &
```

Alternatively, the generic N-image path works with the same folder (num-images=3):
```
./bazel-bin/tests/test_cuda_blend_n --levels=6 --num-images=3 --directory=assets/three --output=assets/three/pano_three_n.png
```

Input previews:
- `assets/three/image0.png`
- `assets/three/image1.png`
- `assets/three/image2.png`

Output previews:
- `assets/three/pano_three_3way.png`
- `assets/three/pano_three_n.png`

## N-Image Stitching (Arbitrary N)

You can stitch 2–8 images using the N-image path.

Build:
```
bazelisk build //tests:test_cuda_blend_n
```

Run (soft seam example with 4 inputs):
```
./bazel-bin/tests/test_cuda_blend_n \
  --num-images=4 --levels=6 \
  --directory=<data_dir> \
  --output=out.png --show
```

Run (hard seam, no pyramid):
```
./bazel-bin/tests/test_cuda_blend_n \
  --num-images=3 --levels=0 \
  --directory=<data_dir> \
  --output=out.png
```

Expected files under `<data_dir>` for N images (0..N-1):
- Input frames: `image0.png`, `image1.png`, ..., `image{N-1}.png`
- Remaps (CV_16U): `mapping_000i_x.tif`, `mapping_000i_y.tif` for each i
- Positions (TIFF tags): `mapping_000i.tif` (used to derive canvas placement)
- Seam mask (indexed 8-bit paletted): `seam_file.png` with classes `[0..N-1]` (one class per image)

## Video Stitching Apps

Two runnable apps use OpenCV to decode/encode entire videos while stitching each frame with the CUDA pano:

- `//tests:stitch_two_videos`
- `//tests:stitch_three_videos`

Build:
```
bazelisk build //tests:stitch_two_videos //tests:stitch_three_videos
```

Usage (two videos):
```
./bazel-bin/tests/stitch_two_videos \
  --left=<left.mp4> --right=<right.mp4> \
  --control=<dir_with_mapping_and_seam> \
  --output=stitched_two.mp4 \
  --levels=6 --gpu-decode=1 --gpu-encode=1 \
  --show \
  --show-scaled=0.5
```

Usage (three videos):
```
./bazel-bin/tests/stitch_three_videos \
  --left=<video0.mp4> --middle=<video1.mp4> --right=<video2.mp4> \
  --control=<dir_with_mapping_and_seam> \
  --output=stitched_three.mp4 \
  --levels=6 --gpu-decode=1 --gpu-encode=1
```

Notes:
- `--control` must point to a folder containing the Hugin-generated remaps and seam: `mapping_000{i}_{x,y}.tif`, `mapping_000{i}.tif`, and `seam_file.png` (2 files for two-video, 3 files for three-video).
- The apps attempt GPU decode/encode via OpenCV cudacodec if available; otherwise they fall back to CPU.
- Output codec defaults to `mp4v` for broad compatibility; override with `--fourcc=avc1` or `--fourcc=hevc` if supported.

## C++ GPU Backend Ports

The C++ stitcher supports three backend ports with a shared public pano/kernel API and shared test targets.

### CUDA Port (Default)

The CUDA port is the default backend on NVIDIA systems.

- Build: `bazelisk build --config=cuda //src/... //tests/...`
- Test: `bazelisk test --config=cuda //src/... //tests/...`
- CUDA builds use NVCC and compile fatbins for all GPU architectures supported by the installed CUDA toolchain.

### HIP/ROCm Port (Experimental)

The HIP/ROCm port targets AMD GPUs using the same kernel and pano interfaces.

- Prerequisites:
  - ROCm installation with `hipcc`, HIP headers, and `libamdhip64`
  - either `ROCM_PATH` / `HIP_PATH` exported or a standard ROCm install path
- Build: `bazelisk build --config=rocm //src/... //tests/...`
- Test: `bazelisk test --config=rocm //src/... //tests/...`

Notes:
- CUDA/HIP runtime differences are bridged via `cupano/gpu/gpu_runtime.h` and `cupano/gpu/gpu_gl_interop.h`.
- HIP kernel compilation is provided by a `genrule` that invokes `hipcc` (tagged `manual`).
- Explicit HIP kernel build target: `bazelisk build --config=rocm //src/cuda:cuda_blend_cuda_lib_hip`.

### Vulkan Port (Experimental)

The experimental Vulkan backend runs the panorama API on host buffers. It uses a full-resolution blend
and GLFW for image previews. It does not build Laplacian pyramids or support pyramid dumps.
The panorama tests cover remapping before blending. The gathered remap and tap kernels are CUDA/HIP only.

- Build: `bazelisk build --config=vulkan //src/... //tests/...`
- Test: `bazelisk test --config=vulkan //src/... //tests/...`

Backend selection:
- `--config=cuda`, `--config=rocm`, and `--config=vulkan` set the corresponding backend port.
- You can also set `GPU_BACKEND=cuda|rocm|vulkan` directly (for Vulkan this matches `--define=backend=vulkan`).

## Python/PyTorch Port

A Python port of the two-image and generic N-image stitchers now lives under `cupano/`.
It mirrors the C++ control-mask loaders and the `cudaPano` / `cudaPanoN` orchestration, but runs on PyTorch tensors in `BHWC` layout.

Key points:
- `cupano.CudaStitchPano`: two-image path with hard seam or Laplacian blend.
- `cupano.CudaStitchPanoN`: generic 2..8 image path.
- `cupano.ControlMasks` / `cupano.ControlMasksN`: Python loaders for the same Hugin/enblend mapping outputs used by the C++ code.
- Backend selection is exposed as `backend="auto" | "triton"`.
- There is no separate public `python-torch` mode anymore; `auto` selects Triton for supported GPU tensors and otherwise falls back internally.
- The implementation targets portability across CUDA and ROCm through PyTorch, with Triton kernels for ROI copy, remap, mask/image pyramid construction, Laplacian generation, reconstruction, and N-way blend when Triton is installed.
- The Python stitchers reuse persistent blend scratch buffers, and on CUDA they can optionally capture steady-state execution with CUDA graphs.

Example:
```python
import cv2
import torch

from cupano import ControlMasks, CudaStitchPano

masks = ControlMasks("assets")
left = torch.from_numpy(cv2.cvtColor(cv2.imread("assets/image0.png"), cv2.COLOR_BGR2BGRA)).float().cuda().unsqueeze(0)
right = torch.from_numpy(cv2.cvtColor(cv2.imread("assets/image1.png"), cv2.COLOR_BGR2BGRA)).float().cuda().unsqueeze(0)

stitcher = CudaStitchPano(batch_size=1, num_levels=6, control_masks=masks, backend="auto", enable_cuda_graphs=True)
out = stitcher.process(left, right)
```

Tests:
```bash
pytest -q tests/python/test_pytorch_pano.py
pytest -q tests/python/test_triton_backend.py
```

Real-image parity harness:
```bash
python scripts/compare_pano_parity.py \
  --left assets/left.png \
  --right assets/right.png \
  --levels 0 \
  --backend triton \
  --work-dir /tmp/cupano_parity \
  --build-if-needed
```

This compares the Python stitcher against the existing C++ binary on the same control-mask directory and writes:
- C++ output
- Python output
- a diff heatmap
- JSON metrics (`max_abs`, `mean_abs`, `rmse`, `psnr`)

Synthetic performance benchmarks:
```bash
make benchmark
```

The standard input sizes are 512x256, 1024x512, 2048x1024, 3840x2160 (4K), and 7680x4320 (8K). The target builds the optimized two-, three-, and N-image C++ benchmark binaries when needed. Results are labelled `2x`, `3x`, `n2`, `n3`, and `n4`, with C++ and Python FPS reported for each configuration.

Override `BENCHMARK_SIZES`, `BENCHMARK_LEVELS`, `BENCHMARK_CONFIGS`, `BENCHMARK_N_IMAGES`, `BENCHMARK_PIXEL_TYPES`, `BENCHMARK_ITERATIONS`, or `BENCHMARK_WARMUP` to customize a sweep, and set `BENCHMARK_OUTPUT_JSON` to save its results:

```bash
make benchmark BENCHMARK_CONFIGS=2x
make benchmark BENCHMARK_CONFIGS=3x
make benchmark BENCHMARK_CONFIGS=nx BENCHMARK_N_IMAGES="2 3 4"
make benchmark BENCHMARK_SIZES="512x256 1024x512 2048x1024"
make benchmark BENCHMARK_PIXEL_TYPES="f16-f16 rgb10-f16"

make benchmark \
  BENCHMARK_SIZES="768x384 1024x512 1536x768" \
  BENCHMARK_LEVELS="0 1 6" \
  BENCHMARK_CONFIGS="2x nx" \
  BENCHMARK_N_IMAGES="2 3 4" \
  BENCHMARK_OUTPUT_JSON=/tmp/cupano_bench.json
```

The 4K and 8K sizes are most of a sweep's time and nearly all of its memory. The figures in this paragraph were measured on 13 and 14 December 2026. With the inputs already written, the default sweep took about 9 minutes on an RTX 4090 and about 22 on a Jetson AGX Orin. Four 8K cameras stitch onto a 19200x4320 canvas. With a six-level Laplacian over `float4` the C++ stitcher takes about 12 GB of device memory for that point and the Python stitcher about 34 GB, more than a 24 GB card has, and the Python stitcher runs it at about a frame a second on a Jetson AGX Orin with 64 GB. Set `BENCHMARK_SIZES` as above to leave the two sizes out. `BENCHMARK_PIXEL_TYPES` cuts a sweep the other way: the C++ binaries run every size, configuration and level once for each input/compute pair, `u8-f32`, `u8-f16`, `f16-f16` and `rgb10-f16` by default, which is four fifths of a default sweep's points, and the Python engine runs only when `u8-f32` is among the pairs. Each Python point runs in a process of its own, so the memory it took is back before the next point starts. The process ends with the sweep, a sweep that is killed included. The exception is a process stuck inside a call that does not let Python run, a driver call that hangs say: after a killed sweep that one is still there and has to be killed by hand.

A point that fails, on a device without the room for it say, shows a dash in the table and is listed under it with how its run ended and the last line it wrote to stderr, or to stdout if it wrote none there, such as `exit 2: out of memory` or `signal 9: Canvas size: 19200 x 4320`. A Python point is listed with what it raised, or with how its process ended if it was killed: `signal 9: no result`. The line of a run is its last message and can be a consequence of the cause rather than the cause. The sweep carries on. One that is interrupted drops the point it was at, still prints the table of what it measured, and writes no JSON. One that is ended by SIGTERM or a hangup, a dropped ssh session say, prints no table and writes no JSON, so run a long sweep under `nohup` or in `tmux`. The Python loader refuses a seam wider than 32768 pixels or of more than 134 million pixels, so `BENCHMARK_N_IMAGES=8` at 8K, a 34560x4320 canvas, has C++ numbers only.

The script generates synthetic images, identity mappings, and the appropriate grayscale or indexed seam masks, sharing common input files between configurations. It writes them to `.benchmarks/pano` under the checkout, the images, maps and positions once and the seams on every sweep: about 280 MB of files with the default sizes, 209 MB of them the 8K inputs. Each file is written under a name of its own and renamed, so sweeps can share the directory; one that is killed can leave a `partial.*` file there. `BENCHMARK_ARGS="--work-dir <dir>"` puts them elsewhere. Pass `BENCHMARK_ARGS=--disable-cuda-graphs` to benchmark the eager Python path instead of the CUDA-graph replay path. A Python point that could not capture its graph also runs eagerly, and is listed under the table.

`BENCHMARK_ARGS=--borrow-output` has the C++ stitchers lend their workspace as the canvas, the way hstream's high-bit stage runs the `f16-f16` and `rgb10-f16` stitchers; without it those rows include a copy of the whole canvas every frame. `BENCHMARK_ARGS="--blend-mode alpha"` benchmarks the feathered crossfade in both engines instead of the hard seam or Laplacian pyramid that `BENCHMARK_LEVELS` selects. `BENCHMARK_ARGS=--warp` lays the cameras out like a real rig, with warped maps and unmapped borders.

Note on CuTe DSL:
- NVIDIA CuTe DSL is CUDA-only, so it cannot satisfy a single-source CUDA+ROCm requirement.
- The Python port therefore prioritizes a portable PyTorch implementation rather than introducing a CUDA-only CuTe dependency.
- Triton is the cross-vendor kernel path in this repo; on ROCm it depends on a ROCm-capable Triton/PyTorch installation, and on CUDA it uses the regular Triton GPU backend.
