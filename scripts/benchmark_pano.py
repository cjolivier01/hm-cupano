#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import io
import json
import multiprocessing
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

# The library search path this script was started with. OpenCV's Python package puts its own
# library directory at the front of LD_LIBRARY_PATH when it is imported, and a benchmark binary
# started with that loads the package's OpenCV where the soname matches, in place of the one it
# was built against. The binaries get this path instead (binary_environment()).
STARTUP_LD_LIBRARY_PATH = os.environ.get("LD_LIBRARY_PATH")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tifffile  # noqa: E402
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
# First on the path, where the path names the checkout already as well: behind an entry that
# holds another cupano, PYTHONPATH's other checkout say, this one's would never be imported.
if sys.path[:1] != [str(REPO_ROOT)]:
    sys.path.insert(0, str(REPO_ROOT))

from cupano import (
    ControlMasks,
    ControlMasksN,
    CudaStitchPano,
    CudaStitchPanoN,
)  # noqa: E402
from cupano.triton_ops import triton_available  # noqa: E402


@dataclass(frozen=True)
class BenchmarkConfig:
    label: str
    num_images: int
    layout: str
    binary_kind: str
    generic_python: bool


@dataclass
class BenchmarkResult:
    width: int
    height: int
    levels: int
    configuration: str
    engine: str
    fps: float | None
    ms_per_frame: float | None
    ok: bool
    note: str = ""
    pixel_types: str = "u8-f32"
    blend_mode: str = "auto"
    # The C++ stitcher was asked to lend its workspace as the canvas and this configuration can.
    borrow_output: bool = False
    # Why a failed point has no number, in a line (failure_reason()). `note` has the whole text.
    reason: str = ""


# Input/canvas/compute pixel types the C++ binaries can be asked for. The last three are what
# production instantiates (hstream's STITCHER_FP32, STITCHER_FP16 and STITCHER_RGB10_FP16, the
# last of which its AMD video stages also use), so a number measured only on u8-f32 does not
# describe the configuration most frames actually go through.
PIXEL_TYPES = ("u8-f32", "u8-f16", "f16-f16", "rgb10-f16")

# The pairs whose pipeline and compute types are the same, half4 both times. Only such a stitcher
# has a workspace it can lend as the canvas; the others convert into a canvas the caller owns.
LENDING_PIXEL_TYPES = ("f16-f16", "rgb10-f16")

# The Triton stitchers take their canvas type from the input tensor and always accumulate in
# float32, so only this one has a Python counterpart to compare against.
PYTHON_PIXEL_TYPES = "u8-f32"

# The input sizes of a sweep that is not given any: three small ones, then 4K and 8K frames.
DEFAULT_SIZES = ((512, 256), (1024, 512), (2048, 1024), (3840, 2160), (7680, 4320))

# The note of a Python point that was asked for a CUDA graph and ran without one. The stitcher
# takes a capture that fails, or a device that has none, as a reason to run every frame eagerly,
# so the point has a frame rate, and it is the eager path's.
NO_CUDA_GRAPH = "cuda_graphs=off (asked for, none captured)"

# What --blend-mode asks both engines for. "auto" is their reading of a bare level count: 0 is a
# hard seam and anything else a Laplacian pyramid of that depth.
BLEND_MODES = ("auto", "hard", "laplacian", "alpha")


BINARY_SPECS = {
    "two": ("test_cuda_blend", "//tests:test_cuda_blend"),
    "three": ("test_cuda_blend3", "//tests:test_cuda_blend3"),
    "n": ("test_cuda_blend_n", "//tests:test_cuda_blend_n"),
}


def two_image_config() -> BenchmarkConfig:
    return BenchmarkConfig("2x", 2, "2x", "two", False)


def binary_environment() -> dict[str, str]:
    """This process's environment, with the library search path it was started with."""
    environment = dict(os.environ)
    if STARTUP_LD_LIBRARY_PATH is None:
        environment.pop("LD_LIBRARY_PATH", None)
    else:
        environment["LD_LIBRARY_PATH"] = STARTUP_LD_LIBRARY_PATH
    return environment


class RunFailed(RuntimeError):
    """A run that left no result.

    `reason` says how it ended and gives the last line it left: of what it wrote to stderr, or of
    its output if it wrote nothing there. The message is the whole text. A Python point's
    process that ended without an answer left `no result`.
    """

    def __init__(self, ending: str, output: str, message: str) -> None:
        super().__init__(message)
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        self.reason = f"{ending}: {lines[-1] if lines else 'no output'}"
        self.given = (ending, output, message)

    def __reduce__(self) -> tuple:
        # For the way back from a process of run_apart(): an exception is rebuilt from its
        # message alone unless it says otherwise, and this one is made from three things.
        return (type(self), self.given)


def failure_reason(exc: BaseException) -> str:
    """Why a point has no number, in a line.

    A run says how it ended (RunFailed). Anything else is an exception: its class, and the first
    line of its message, which is where torch puts the cause, ahead of its advice. Triton's
    compile errors open with a place in the source, `at 44:12:`, and put the cause last, so a
    first line that ends in a colon is followed by the last one.
    """
    if isinstance(exc, RunFailed):
        return exc.reason
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    if not lines:
        return type(exc).__name__
    cause = f"{lines[0]} {lines[-1]}" if lines[0].endswith(":") and len(lines) > 1 else lines[0]
    return f"{type(exc).__name__}: {cause}"


def run_capture(cmd: list[str], cwd: Path | None = None) -> str:
    print("EXEC:", " ".join(str(part) for part in cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=False,
        text=True,
        capture_output=True,
        env=binary_environment(),
    )
    output = proc.stdout + proc.stderr
    if proc.returncode != 0:
        # A negative status is the signal that ended the run: -9 is a kill.
        status = proc.returncode
        raise RunFailed(
            f"signal {-status}" if status < 0 else f"exit {status}",
            output,
            f"Command failed ({status}): {' '.join(cmd)}\n{output}",
        )
    return output


# What the server a Python point is forked from imports first: what this script imports from
# outside the checkout, in its order, and Triton, which cupano imports. A point's process runs
# the script again whatever the server holds, and with these in place that costs it a fork and
# the import of cupano. A name the server cannot import is left to the process. cupano always
# is: a server that keeps its own module path, as Python 3.12.3's does, would import whatever
# cupano that path names, and the point would run that one: another checkout's on PYTHONPATH,
# an installed copy, or, before Python 3.11 or when the sweep is started with -E, the one in
# the directory the sweep was started from. Each process imports the checkout's, through this
# script's path.
#
# Such a server would look for the other names in the directory it was started from as well.
# run_apart() has it leave that directory off its path, which Python 3.11 and later do unless
# the sweep is started with -E.
PRELOADED = ("cv2", "numpy", "torch", "tifffile", "PIL.Image", "triton")


def leave_with_parent() -> None:
    """Ends this process once the one that started it has ended."""
    multiprocessing.parent_process().join()
    os._exit(1)


def answer_apart(sender, function: Callable[..., object], args: tuple, kwargs: dict) -> None:
    """What run_apart() starts: sends what function(*args, **kwargs) returns or raises."""
    # An interrupt is the script's to act on. The keyboard's reaches this process as well, and
    # the script kills it on its way out.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # A script that is killed runs nothing on its way out, and without this the process it
    # left behind would hold the device until its frames were done, or for as long as it hung.
    threading.Thread(target=leave_with_parent, daemon=True).start()
    try:
        answer = (function(*args, **kwargs), None)
    except Exception as exc:
        answer = (None, exc)
    sender.send(answer)


def run_apart(function: Callable[..., object], *args: object, **kwargs: object) -> object:
    """What function(*args, **kwargs) returns or raises, from a process of its own.

    The process is forked from a server that has imported PRELOADED. The server starts with
    the library path binary_environment() gives: started with the one cv2 leaves behind, it
    loaded that directory's libgomp on one machine where this process has the system's. It
    also starts with PYTHONSAFEPATH set, which from Python 3.11 keeps the directory the
    sweep was started from off its module path: it is a `python -c`, and this script,
    started by its path, looks there only where its own path names that directory. Four
    starts are not covered. From the checkout's root, where `make benchmark` starts it, from
    the script's own directory, or with -m, the script does look there; with -E the server
    is handed the flag and ignores the variable. A server that keeps its own module path
    can then have a module of one name from another place than the script. For a module in
    the checkout's root or in the script's own directory it does not take one of those
    starts. The script puts the root first on its path before it imports cupano, after its
    other imports, and started by its path without -P, -I or PYTHONSAFEPATH set it has its
    own directory first from the beginning. A server that takes the script's path looks in
    the root for every name, so for a module there it can differ from the script for the
    five imported before cupano. A server that keeps its own path can differ there for
    Triton, which cupano imports, and for a module in the script's own directory for all
    six: it has either directory only where PYTHONPATH names it. Neither holds a module of
    a name the server imports.

    The process does not outlive the call: it is killed on every way out of here, an
    interrupt included, and after its answer too if it has not left by then. When this
    process is killed it ends by itself, as soon as Python runs in it again: one that is
    inside a call that holds the interpreter stays until the call returns. Raises RunFailed
    if it ended without a whole answer, with how it ended.
    """
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(list(PRELOADED))
    if STARTUP_LD_LIBRARY_PATH is None:
        os.environ.pop("LD_LIBRARY_PATH", None)
    else:
        os.environ["LD_LIBRARY_PATH"] = STARTUP_LD_LIBRARY_PATH
    os.environ["PYTHONSAFEPATH"] = "1"
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=answer_apart, args=(sender, function, args, kwargs))
    process.start()
    try:
        sender.close()
        try:
            result, raised = receiver.recv()
        except (EOFError, OSError):  # no answer, or one that was cut short
            process.join()
            status = process.exitcode
            ending = f"signal {-status}" if status < 0 else f"exit {status}"
            name = getattr(function, "__name__", "work")
            message = f"The process running {name}() ended without a result ({ending})"
            raise RunFailed(ending, "no result", message) from None
    finally:
        if process.is_alive():
            process.kill()
        process.join()
        receiver.close()
    if raised is not None:
        raise raised
    return result


def ensure_binary(binary: Path, target: str, build_if_needed: bool) -> Path:
    if binary.exists():
        return binary
    if not build_if_needed:
        raise FileNotFoundError(f"Missing binary: {binary}")
    bazelisk = shutil.which("bazelisk") or shutil.which("bazel")
    if not bazelisk:
        raise FileNotFoundError(
            "bazelisk/bazel not found; cannot build benchmark binary"
        )
    run_capture([bazelisk, "build", target], cwd=REPO_ROOT)
    if not binary.exists():
        raise FileNotFoundError(f"Binary still missing after build: {binary}")
    return binary


def parse_size(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)x(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError(
            f"Invalid size '{value}', expected WIDTHxHEIGHT"
        )
    return int(match.group(1)), int(match.group(2))


def identity_map_x(width: int, height: int) -> np.ndarray:
    return np.tile(np.arange(width, dtype=np.uint16), (height, 1))


def identity_map_y(width: int, height: int) -> np.ndarray:
    return np.tile(np.arange(height, dtype=np.uint16)[:, None], (1, width))


UNMAPPED = 65535

# Where --warp puts each camera vertically. A real rig's cameras do not line up.
WARP_Y_OFFSETS = (0, 36, 12, 44, 20, 8, 28, 4)


def warped_maps(width: int, height: int, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Maps shaped like a real rig's: the frame rolled a little and stretched away from its centre.

    The grid's edges and corners then have no source pixel and are marked unmapped, about a
    tenth of it, which an identity map never is. Nearest-neighbour, as the stitchers sample.
    """
    roll = np.radians(1.5 if index % 2 == 0 else -1.5)
    stretch = 0.08
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    xs, ys = np.meshgrid(
        np.arange(width, dtype=np.float64) - cx, np.arange(height, dtype=np.float64) - cy
    )
    rolled_x = xs * np.cos(roll) - ys * np.sin(roll)
    rolled_y = xs * np.sin(roll) + ys * np.cos(roll)
    scale = 1.0 + stretch * (rolled_x**2 + rolled_y**2) / (cx**2 + cy**2)
    source_x = np.rint(cx + rolled_x * scale)
    source_y = np.rint(cy + rolled_y * scale)
    outside = (
        (source_x < 0) | (source_x > width - 1) | (source_y < 0) | (source_y > height - 1)
    )
    map_x = np.where(outside, UNMAPPED, source_x).astype(np.uint16)
    map_y = np.where(outside, UNMAPPED, source_y).astype(np.uint16)
    return map_x, map_y


def patterned_bgr(width: int, height: int, seed: int) -> np.ndarray:
    xs = np.tile(np.arange(width, dtype=np.uint16), (height, 1))
    ys = np.tile(np.arange(height, dtype=np.uint16)[:, None], (1, width))
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = ((seed * 17) + xs) % 251
    image[..., 1] = ((seed * 29) + ys) % 253
    image[..., 2] = ((seed * 37) + xs + ys) % 255
    return image


def write_whole(path: Path, write: Callable[[Path], object]) -> None:
    """Has `write` fill a file beside `path`, then gives it the name.

    An input is written only where it is missing, so one that an interrupted run left half
    written would be kept by every run after it. The 8K ones are 17 and 33 MB. The file beside
    it has a name no other write has, so two sweeps that share a directory each rename a whole
    file, whatever host, container or process each is in. A writer that returns False could
    not write, and neither could one that left an empty file.
    """
    partial = path.with_name(f"partial.{secrets.token_hex(8)}.{path.name}")
    try:
        if write(partial) is False or partial.stat().st_size == 0:
            raise OSError(f"Could not write {path}")
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_encoded(path: Path, image: np.ndarray) -> None:
    """Writes the file cv2.imwrite() would, and raises where the write fails.

    imwrite() says True over a PNG whose last block did not fit the disk, a short file that
    is not empty and that no reader takes. Python's own write raises there.
    """
    encoded, data = cv2.imencode(path.suffix, image)
    if not encoded:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(data)


def write_position_tiff(
    path: Path, width: int, height: int, xpos: int, ypos: int
) -> None:
    """Writes a camera's position, and raises where the write fails.

    Handed a file, tifffile has numpy write the pixels through a C stream of its own, and
    what that stream still holds when it is closed can fail to reach the disk without a
    word. Handed memory it writes the same bytes, and Python's own write raises.
    """
    encoded = io.BytesIO()
    tifffile.imwrite(
        encoded,
        np.zeros((height, width), dtype=np.uint8),
        resolution=(1.0, 1.0),
        extratags=[
            (286, 5, 1, (xpos, 1), False),
            (287, 5, 1, (ypos, 1), False),
        ],
    )
    path.write_bytes(encoded.getbuffer())


def shared_image_name(index: int) -> str:
    if index == 0:
        return "left.png"
    if index == 1:
        return "right.png"
    return f"image{index}.png"


def link_shared_input(source: Path, destination: Path) -> None:
    try:
        destination.symlink_to(os.path.relpath(source, destination.parent))
    except FileExistsError:
        pass  # from an earlier sweep, or from one that is preparing this directory now


def write_indexed_seam(path: Path, seam: np.ndarray) -> None:
    # Not Image.fromarray(seam, mode="P"): Pillow 11.3 warns that mode is deprecated there, at
    # every seam. frombytes() never had the argument and writes the same file.
    image = Image.frombytes("P", (seam.shape[1], seam.shape[0]), seam.tobytes())
    image.putpalette(
        [channel for index in range(256) for channel in (index, index, index)]
    )
    image.save(path)


def prepare_benchmark_directory(
    root: Path,
    width: int,
    height: int,
    overlap: int,
    config: BenchmarkConfig | None = None,
    warp: bool = False,
) -> Path:
    """Writes the inputs, maps, positions and seam of one layout and returns its directory.

    By default every map is the identity and the cameras sit in a row: no pixel of a remap grid is
    unmapped and no camera is offset vertically, which is the cheapest case there is. With `warp`
    the maps come from warped_maps() and the cameras from WARP_Y_OFFSETS, so the canvas has
    unmapped borders inside each grid and rows that only some cameras reach.
    """
    config = config or two_image_config()
    if overlap <= 0 or overlap >= width:
        raise ValueError(f"Invalid overlap={overlap} for width={width}")
    stride = width - overlap
    if stride < 128:
        raise ValueError(
            f"Benchmark overlap implies stride={stride}, but image placement requires stride >= 128"
        )
    if config.layout == "2x" and config.num_images != 2:
        raise ValueError("The 2x layout requires two images")
    if config.layout == "3x" and config.num_images != 3:
        raise ValueError("The 3x layout requires three images")
    if config.layout not in ("2x", "3x", "nx"):
        raise ValueError(f"Unknown benchmark layout: {config.layout}")

    base_directory = root / f"w{width}_h{height}_ov{overlap}{'_warp' if warp else ''}"
    base_directory.mkdir(parents=True, exist_ok=True)
    y_offsets = WARP_Y_OFFSETS if warp else (0,) * len(WARP_Y_OFFSETS)
    for index in range(config.num_images):
        image_path = base_directory / shared_image_name(index)
        if not image_path.exists():
            image = patterned_bgr(width, height, index)
            write_whole(image_path, lambda path: write_encoded(path, image))
        map_x_path = base_directory / f"mapping_{index:04d}_x.tif"
        map_y_path = base_directory / f"mapping_{index:04d}_y.tif"
        if not map_x_path.exists() or not map_y_path.exists():
            map_x, map_y = (
                warped_maps(width, height, index)
                if warp
                else (identity_map_x(width, height), identity_map_y(width, height))
            )
            write_whole(map_x_path, lambda path: write_encoded(path, map_x))
            write_whole(map_y_path, lambda path: write_encoded(path, map_y))
        position_path = base_directory / f"mapping_{index:04d}.tif"
        if not position_path.exists():
            position = (index * stride, y_offsets[index])
            write_whole(
                position_path, lambda path: write_position_tiff(path, width, height, *position)
            )

    canvas_width = width + (config.num_images - 1) * stride
    canvas_height = height + max(y_offsets[: config.num_images])
    if config.layout == "2x":
        # ControlMasks::load inverts a grayscale seam: the darkest value becomes label 1 (image 1,
        # placed at x=0) and the brightest becomes label 0 (image 2, placed at x=stride). Writing
        # 255 on the left would therefore hand the left edge of the canvas to the camera that does
        # not cover it, leaving two thirds of the panorama black and disabling minimize_blend.
        seam = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
        seam[:, stride + overlap // 2 :] = 255
        write_whole(base_directory / "seam_file.png", lambda path: write_encoded(path, seam))
        return base_directory

    directory = base_directory / (
        "3x" if config.layout == "3x" else f"n{config.num_images}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(config.num_images):
        link_shared_input(
            base_directory / shared_image_name(index), directory / f"image{index}.png"
        )
        for suffix in ("", "_x", "_y"):
            filename = f"mapping_{index:04d}{suffix}.tif"
            link_shared_input(base_directory / filename, directory / filename)

    seam = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    for index in range(1, config.num_images):
        seam[:, index * stride + overlap // 2 :] = index
    write_whole(directory / "seam_file.png", lambda path: write_indexed_seam(path, seam))
    return directory


def load_python_input(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image_bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return (
        torch.from_numpy(np.ascontiguousarray(image_bgra))
        .to(device=device, dtype=torch.uint8)
        .unsqueeze(0)
    )


def load_python_inputs(
    directory: Path, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        load_python_input(directory / "left.png", device),
        load_python_input(directory / "right.png", device),
    )


def load_python_inputs_n(
    directory: Path, device: torch.device, num_images: int
) -> list[torch.Tensor]:
    return [
        load_python_input(directory / f"image{index}.png", device)
        for index in range(num_images)
    ]


def benchmark_python(
    directory: Path,
    size: tuple[int, int],
    levels: int,
    device: torch.device,
    iterations: int,
    warmup: int,
    enable_cuda_graphs: bool,
    config: BenchmarkConfig | None = None,
    blend_mode: str = "auto",
) -> BenchmarkResult:
    config = config or two_image_config()
    width, height = size
    stitcher = None
    inputs = None
    masks = None
    try:
        if not triton_available():
            return BenchmarkResult(
                width,
                height,
                levels,
                config.label,
                "python",
                None,
                None,
                False,
                "Triton not installed",
                blend_mode=blend_mode,
                reason="Triton not installed",
            )
        if config.generic_python:
            inputs = load_python_inputs_n(directory, device, config.num_images)
            masks = ControlMasksN(str(directory), config.num_images)
            if not masks.is_valid():
                raise RuntimeError(
                    f"Failed to load N-image control masks from {directory}"
                )
            stitcher = CudaStitchPanoN(
                batch_size=1,
                num_levels=levels,
                blend_mode=None if blend_mode == "auto" else blend_mode,
                control_masks=masks,
                quiet=True,
                minimize_blend=False,  # match the C++ side; see benchmark_cpp
                backend="triton",
                enable_cuda_graphs=enable_cuda_graphs,
            )
        else:
            inputs = load_python_inputs(directory, device)
            masks = ControlMasks(str(directory))
            if not masks.is_valid():
                raise RuntimeError(f"Failed to load control masks from {directory}")
            stitcher = CudaStitchPano(
                batch_size=1,
                num_levels=levels,
                blend_mode=None if blend_mode == "auto" else blend_mode,
                control_masks=masks,
                quiet=True,
                minimize_blend=False,  # match the C++ side; see benchmark_cpp
                backend="triton",
                enable_cuda_graphs=enable_cuda_graphs,
            )

        if config.generic_python:
            process = lambda: stitcher.process(inputs)
        else:
            process = lambda: stitcher.process(*inputs)
        with torch.inference_mode():
            for _ in range(max(warmup, 1)):
                _ = process()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(iterations):
                _ = process()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        fps = iterations / elapsed
        if not enable_cuda_graphs:
            note = "cuda_graphs=off"
        else:
            note = "cuda_graphs=on" if stitcher.cuda_graph_captured else NO_CUDA_GRAPH
        return BenchmarkResult(
            width,
            height,
            levels,
            config.label,
            "python",
            fps,
            1000.0 / fps,
            True,
            note,
            blend_mode=blend_mode,
        )
    except Exception as exc:  # pragma: no cover - exercised through command execution
        return BenchmarkResult(
            width,
            height,
            levels,
            config.label,
            "python",
            None,
            None,
            False,
            str(exc),
            blend_mode=blend_mode,
            reason=failure_reason(exc),
        )
    finally:
        stitcher = None
        inputs = None
        masks = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def python_point(
    directory: Path,
    size: tuple[int, int],
    levels: int,
    device: torch.device,
    iterations: int,
    warmup: int,
    *,
    enable_cuda_graphs: bool,
    config: BenchmarkConfig,
    blend_mode: str,
) -> BenchmarkResult:
    """benchmark_python() with these arguments, in a process of its own.

    What a point takes from the device then goes back with its process, whatever torch keeps
    cached: on one machine empty_cache() returned nothing and the points after a few 4K ones
    ran out of memory. This process never puts a context on the device, so the binaries have
    all of it. And a point the system kills, an 8K one on a board without the memory for it,
    costs the sweep that point and not its table: it is a failed point, with how its process
    ended for a reason.
    """
    try:
        return run_apart(
            benchmark_python,
            directory,
            size,
            levels,
            device,
            iterations,
            warmup,
            enable_cuda_graphs=enable_cuda_graphs,
            config=config,
            blend_mode=blend_mode,
        )
    except Exception as exc:  # the process did not come back with a result
        return BenchmarkResult(
            *size,
            levels,
            config.label,
            "python",
            None,
            None,
            False,
            str(exc),
            blend_mode=blend_mode,
            reason=failure_reason(exc),
        )


def lends_output(pixel_types: str, blend_mode: str, levels: int) -> bool:
    """Whether a C++ stitcher asked for a borrowed output has one to lend.

    It lends its workspace where its pipeline and compute types are the same and the blend is a
    soft one over the whole canvas. A hard seam, a minimized blend and mixed types all return a
    canvas the caller owns. benchmark_cpp() always turns minimizing off, which leaves the types
    and the hard seam.
    """
    hard_seam = blend_mode == "hard" or (blend_mode == "auto" and levels == 0)
    return pixel_types in LENDING_PIXEL_TYPES and not hard_seam


def benchmark_cpp(
    binary: Path,
    directory: Path,
    size: tuple[int, int],
    levels: int,
    config: BenchmarkConfig | None = None,
    pixel_types: str = "u8-f32",
    blend_mode: str = "auto",
    borrow_output: bool = False,
) -> BenchmarkResult:
    config = config or two_image_config()
    width, height = size
    command = [
        str(binary),
        "--perf",
        f"--directory={directory}",
        f"--levels={levels}",
        "--batch-size=1",
        # Both engines default this on, which makes a soft-blend frame mostly a full-canvas
        # hard-seam baseline with the blend confined to a band around the seam. That hides the
        # blend path being measured: at 2048x1024 with one level, the baseline remap is ~64% of
        # the frame and the blend kernel ~14%. Benchmark the full-canvas blend instead.
        "--minimize=0",
        f"--pixel-types={pixel_types}",
    ]
    if config.binary_kind == "n":
        command.append(f"--num-images={config.num_images}")
    if blend_mode != "auto":
        command.append(f"--blend-mode={blend_mode}")
    if borrow_output:
        # No canvas is handed in and the stitcher lends its workspace where it can, which is how
        # hstream's high-bit stage runs. An owned canvas costs a stitcher whose pipeline and
        # compute types are the same a copy of the whole canvas every frame.
        command.append("--borrow-output=1")
    # The flag goes to every run. A stitcher with nothing to lend returns a canvas that owns its
    # memory, which the binary hands back to it for every later frame, so such a row measures what
    # it does without the flag. The row says which it was.
    lent = borrow_output and lends_output(pixel_types, blend_mode, levels)
    try:
        output = run_capture(command, cwd=REPO_ROOT)
        match = re.search(r"Blend speed:\s*([0-9.]+)fps", output)
        if not match:
            raise RunFailed(
                "no Blend speed line", output, f"Unable to parse C++ benchmark output:\n{output}"
            )
        fps = float(match.group(1))
        return BenchmarkResult(
            width,
            height,
            levels,
            config.label,
            "cpp",
            fps,
            1000.0 / fps,
            True,
            pixel_types=pixel_types,
            blend_mode=blend_mode,
            borrow_output=lent,
        )
    except Exception as exc:  # pragma: no cover - exercised through command execution
        return BenchmarkResult(
            width,
            height,
            levels,
            config.label,
            "cpp",
            None,
            None,
            False,
            str(exc),
            pixel_types=pixel_types,
            blend_mode=blend_mode,
            borrow_output=lent,
            reason=failure_reason(exc),
        )


def configuration_sort_key(configuration: str) -> tuple[int, int]:
    if configuration == "2x":
        return (0, 0)
    if configuration == "3x":
        return (1, 0)
    return (2, int(configuration[1:]))


def pixel_types_sort_key(pixel_types: str) -> int:
    return PIXEL_TYPES.index(pixel_types) if pixel_types in PIXEL_TYPES else len(PIXEL_TYPES)


def summarize_rows(results: Iterable[BenchmarkResult]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, int, int, str, str], dict[str, object]] = {}
    for result in results:
        key = (
            result.width,
            result.height,
            result.levels,
            result.configuration,
            result.pixel_types,
        )
        row = grouped.setdefault(
            key,
            {
                "width": result.width,
                "height": result.height,
                "levels": result.levels,
                "configuration": result.configuration,
                "pixel_types": result.pixel_types,
                "blend_mode": result.blend_mode,
                "borrow_output": False,
            },
        )
        # Only the C++ run can borrow; the Python result of the same row never says so.
        row["borrow_output"] = row["borrow_output"] or result.borrow_output
        row[f"{result.engine}_fps"] = result.fps
        row[f"{result.engine}_ms"] = result.ms_per_frame
        if not result.ok:
            row[f"{result.engine}_note"] = result.note
    for row in grouped.values():
        cpp_fps = row.get("cpp_fps")
        py_fps = row.get("python_fps")
        row["cpp_over_python"] = (
            (cpp_fps / py_fps)
            if isinstance(cpp_fps, float) and isinstance(py_fps, float) and py_fps > 0
            else None
        )
    return sorted(
        grouped.values(),
        key=lambda item: (
            int(item["width"]),
            int(item["height"]),
            int(item["levels"]),
            configuration_sort_key(str(item["configuration"])),
            pixel_types_sort_key(str(item["pixel_types"])),
        ),
    )


def format_value(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def print_table(rows: list[dict[str, object]]) -> None:
    columns = [
        ("size", lambda row: f"{row['width']}x{row['height']}"),
        ("levels", lambda row: row["levels"]),
        ("mode", lambda row: row["blend_mode"]),
        ("config", lambda row: row["configuration"]),
        ("types", lambda row: row["pixel_types"]),
        ("borrow", lambda row: "yes" if row["borrow_output"] else "no"),
        ("cpp_fps", lambda row: row.get("cpp_fps")),
        ("python_fps", lambda row: row.get("python_fps")),
        ("cpp/python", lambda row: row.get("cpp_over_python")),
    ]
    widths = []
    for name, getter in columns:
        values = [format_value(getter(row)) for row in rows]
        widths.append(max(len(name), *(len(value) for value in values)))
    header = "  ".join(
        name.ljust(width) for (name, _), width in zip(columns, widths, strict=True)
    )
    print(header)
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(
            "  ".join(
                format_value(getter(row)).ljust(width)
                for (_, getter), width in zip(columns, widths, strict=True)
            )
        )


def point_name(result: BenchmarkResult) -> str:
    name = f"{result.width}x{result.height} {result.configuration} levels={result.levels}"
    return f"{name} {result.pixel_types}" if result.engine == "cpp" else name


def points_line(what: str, why: str, points: list[str]) -> str:
    """A line under the table: what happened, at how many points, and the first three."""
    count = f"{len(points)} point{'s' if len(points) > 1 else ''}"
    named = ", ".join(points[:3]) + (f" and {len(points) - 3} more" if len(points) > 3 else "")
    return f"{what} at {count}{why}: {named}"


# The longest reason a line under the table shows. The rest is cut.
REASON_COLUMNS = 110


def failure_lines(results: Iterable[BenchmarkResult]) -> list[str]:
    """Why each failed point has no number: its reason, and the points that share it.

    The larger sizes are where this happens, when a device has no room for a canvas. Reasons
    that differ only in the numbers of their message, a size's unit included, count as one, as
    torch's out-of-memory messages do, and the first is the one shown. So do reasons that are
    the same for as much of them as a line shows. A dash in the table can also be a cell that
    was never run, and those have no line: the Python engine runs one point for a row's four
    pixel types.
    """
    failed: dict[tuple[str, str], tuple[str, list[str]]] = {}
    shown: dict[tuple[str, str], tuple[str, str]] = {}
    for result in results:
        if result.ok:
            continue
        reason = "".join(ch if ch.isprintable() else " " for ch in result.reason)
        reason = reason or "no reason given"
        # How the point ended stays as it is: exit 1 and exit 2 are not one reason.
        ending, colon, message = reason.partition(": ")
        numbers = r"\d+(\.\d+)?( (bytes|[KMGT]iB))?"
        same = (ending + colon + re.sub(numbers, "N", message))[:REASON_COLUMNS]
        if len(reason) > REASON_COLUMNS:
            reason = reason[: REASON_COLUMNS - 3] + "..."
        key = (result.engine, same)
        if key not in failed:
            # Two reasons that part only past what a line shows would print one line twice.
            key = shown.setdefault((result.engine, reason), key)
        failed.setdefault(key, (reason, []))[1].append(point_name(result))
    return [
        points_line(f"{engine} failed", f" ({reason})", points)
        for (engine, _), (reason, points) in failed.items()
    ]


def no_graph_lines(results: Iterable[BenchmarkResult]) -> list[str]:
    """The Python points whose frame rate is not the CUDA-graph path's they were asked for."""
    points = [point_name(result) for result in results if result.note == NO_CUDA_GRAPH]
    why = " (none captured, so these are eager frame rates)"
    return [points_line("python ran without a CUDA graph", why, points)] if points else []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark 2x, 3x, and Nx C++ pano binaries against the Python Triton backends"
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=parse_size,
        default=list(DEFAULT_SIZES),
        help="Input image sizes as WIDTHxHEIGHT",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[0, 1, 6],
        help="Blend levels to benchmark",
    )
    parser.add_argument(
        "--blend-mode",
        choices=BLEND_MODES,
        default="auto",
        help="Blend operator for both engines. auto reads --levels the old way: 0 is a hard seam, "
        "anything else a Laplacian pyramid. hard and alpha have no pyramid and run once per "
        "point, recorded as 0 levels.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=("2x", "3x", "nx"),
        default=["2x", "3x", "nx"],
        help="Camera configurations to benchmark",
    )
    parser.add_argument(
        "--pixel-types",
        nargs="+",
        choices=PIXEL_TYPES,
        default=list(PIXEL_TYPES),
        help="Input/canvas/compute pixel type combinations for the C++ benchmark",
    )
    parser.add_argument(
        "--n-images",
        nargs="+",
        type=int,
        default=[2, 3, 4],
        help="Image counts for the nx configuration (2 through 8)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Python iterations per benchmark point",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Python warmup iterations per benchmark point",
    )
    parser.add_argument(
        "--device",
        default=("cuda" if torch.cuda.is_available() else "cpu"),
        help="Torch device for the Python benchmark",
    )
    parser.add_argument(
        "--build-if-needed",
        action="store_true",
        help="Build missing C++ benchmark binaries",
    )
    parser.add_argument(
        "--binary", default=None, help="Path to the C++ two-image benchmark binary"
    )
    parser.add_argument(
        "--binary-3", default=None, help="Path to the C++ three-image benchmark binary"
    )
    parser.add_argument(
        "--binary-n", default=None, help="Path to the C++ N-image benchmark binary"
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional JSON file for the benchmark summary",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Directory for generated synthetic benchmark inputs",
    )
    parser.add_argument(
        "--overlap-fraction",
        type=float,
        default=0.5,
        help="Fractional overlap between adjacent inputs",
    )
    parser.add_argument(
        "--warp",
        action="store_true",
        help="Lay the cameras out like a real rig: warped maps with unmapped borders, and "
        "cameras at different heights. The default is identity maps in a row.",
    )
    parser.add_argument(
        "--borrow-output",
        action="store_true",
        help="Have the C++ stitchers lend their workspace as the canvas where they can, as "
        "hstream's high-bit stage does, instead of filling one the benchmark owns. The borrow "
        "column says yes for the rows that can: f16-f16 and rgb10-f16 with a soft blend.",
    )
    parser.add_argument(
        "--disable-cuda-graphs",
        action="store_true",
        help="Disable CUDA graph capture in the Python stitcher benchmark",
    )
    args = parser.parse_args()
    if any(count < 2 or count > 8 for count in args.n_images):
        parser.error("--n-images values must be between 2 and 8")
    if args.blend_mode == "laplacian" and any(levels < 1 for levels in args.levels):
        parser.error("--blend-mode laplacian needs --levels of at least 1")
    return args


def swept_levels(blend_mode: str, levels: list[int]) -> list[int]:
    """The level counts that are each worth a run.

    A hard seam and an alpha blend have no pyramid and ignore the count, so sweeping it would
    print one measurement under several labels.
    """
    return list(levels) if blend_mode in ("auto", "laplacian") else [0]


def selected_configurations(
    configs: list[str], n_images: list[int]
) -> list[BenchmarkConfig]:
    configurations = []
    for config in configs:
        if config == "2x":
            configurations.append(two_image_config())
        elif config == "3x":
            configurations.append(BenchmarkConfig("3x", 3, "3x", "three", True))
        else:
            configurations.extend(
                BenchmarkConfig(f"n{count}", count, "nx", "n", True)
                for count in n_images
            )
    return configurations


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    work_dir = (
        Path(args.work_dir).resolve()
        if args.work_dir
        else (REPO_ROOT / ".benchmarks" / "pano")
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    configurations = selected_configurations(args.configs, args.n_images)

    binary_args = {"two": args.binary, "three": args.binary_3, "n": args.binary_n}
    binaries = {}
    for kind in dict.fromkeys(config.binary_kind for config in configurations):
        binary_name, target = BINARY_SPECS[kind]
        binary = (
            Path(binary_args[kind]).resolve()
            if binary_args[kind]
            else REPO_ROOT / "bazel-bin" / "tests" / binary_name
        )
        binaries[kind] = ensure_binary(
            binary, target, build_if_needed=args.build_if_needed
        )

    results: list[BenchmarkResult] = []
    try:
        for width, height in args.sizes:
            overlap = max(128, min(width - 1, int(round(width * args.overlap_fraction))))
            for config in configurations:
                directory = prepare_benchmark_directory(
                    work_dir, width, height, overlap, config, warp=args.warp
                )
                for levels in swept_levels(args.blend_mode, args.levels):
                    for pixel_types in args.pixel_types:
                        results.append(
                            benchmark_cpp(
                                binaries[config.binary_kind],
                                directory,
                                (width, height),
                                levels,
                                config,
                                pixel_types,
                                blend_mode=args.blend_mode,
                                borrow_output=args.borrow_output,
                            )
                        )
                    # Run once rather than once per pixel type: the Triton path has no
                    # equivalent knob, so the extra runs would be the same measurement relabelled.
                    if PYTHON_PIXEL_TYPES in args.pixel_types:
                        results.append(
                            python_point(
                                directory,
                                (width, height),
                                levels,
                                device,
                                args.iterations,
                                args.warmup,
                                enable_cuda_graphs=not args.disable_cuda_graphs,
                                config=config,
                                blend_mode=args.blend_mode,
                            )
                        )
    finally:
        # Also on the way out of a sweep that was interrupted or that raised: the largest sizes
        # come last, and what was measured before them is printed whatever happens there.
        rows = summarize_rows(results)
        if rows:
            print_table(rows)
        for line in failure_lines(results) + no_graph_lines(results):
            print(line)

    if args.output_json:
        output_path = Path(args.output_json).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {"results": [asdict(result) for result in results], "summary": rows},
                indent=2,
            )
            + "\n"
        )
        print(f"JSON written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
