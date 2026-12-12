from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts import benchmark_pano as benchmark


def test_parse_uhd_sizes() -> None:
    assert benchmark.parse_size("3840x2160") == (3840, 2160)
    assert benchmark.parse_size("7680x4320") == (7680, 4320)


def test_selected_configurations_cover_specialized_and_generic_paths() -> None:
    configs = benchmark.selected_configurations(["2x", "3x", "nx"], [2, 3, 4])
    assert [config.label for config in configs] == ["2x", "3x", "n2", "n3", "n4"]
    assert [config.binary_kind for config in configs] == ["two", "three", "n", "n", "n"]
    assert [config.generic_python for config in configs] == [
        False,
        True,
        True,
        True,
        True,
    ]


def test_generated_inputs_have_valid_seam_ownership(tmp_path: Path) -> None:
    width = 256
    height = 32
    overlap = 128
    stride = width - overlap

    for config in benchmark.selected_configurations(["2x", "3x", "nx"], [2, 3, 4]):
        directory = benchmark.prepare_benchmark_directory(
            tmp_path, width, height, overlap, config
        )
        with Image.open(directory / "seam_file.png") as seam_image:
            assert seam_image.mode == ("L" if config.layout == "2x" else "P")
            seam = np.array(seam_image)

        assert seam.shape == (height, width + (config.num_images - 1) * stride)
        if config.layout == "2x":
            # Pin the two values the generator writes before reading labels out of them, so a
            # generator that changed them fails here rather than on an empty column search below.
            assert set(np.unique(seam).tolist()) == {0, 255}
        for index in range(config.num_images):
            # A 2x seam is grayscale, and ControlMasks::load inverts it: the darkest value
            # becomes label 1, which is the camera at x=0. So image 0 owns the black side.
            expected_label = (
                (0 if index == 0 else 255) if config.layout == "2x" else index
            )
            columns = np.flatnonzero(np.any(seam == expected_label, axis=0))
            assert columns.size > 0
            assert columns.min() >= index * stride
            assert columns.max() < index * stride + width

            image_name = (
                "left.png"
                if config.layout == "2x" and index == 0
                else ("right.png" if config.layout == "2x" else f"image{index}.png")
            )
            assert (directory / image_name).is_file()
            for suffix in ("", "_x", "_y"):
                assert (directory / f"mapping_{index:04d}{suffix}.tif").is_file()


def test_n_camera_cpp_benchmark_passes_image_count(monkeypatch, tmp_path: Path) -> None:
    assert benchmark.cv2.imwrite(
        str(tmp_path / "image0.png"), np.zeros((8, 16, 3), dtype=np.uint8)
    )
    commands = []

    def capture(command, cwd):
        commands.append(command)
        return "Blend speed: 25fps (40 ms/frame)\n"

    monkeypatch.setattr(benchmark, "run_capture", capture)
    config = benchmark.BenchmarkConfig("n4", 4, "nx", "n", True)
    result = benchmark.benchmark_cpp(
        Path("/bin/true"), tmp_path, 6, config, "f16-f16"
    )

    assert result.ok
    assert result.configuration == "n4"
    assert result.fps == 25.0
    assert result.pixel_types == "f16-f16"
    assert commands == [
        [
            "/bin/true",
            "--perf",
            f"--directory={tmp_path}",
            "--levels=6",
            "--batch-size=1",
            # The benchmark measures the full-canvas blend, not the seam-ROI blend the
            # binaries default to.
            "--minimize=0",
            "--pixel-types=f16-f16",
            "--num-images=4",
        ]
    ]


def test_summary_keeps_pixel_type_variants_separate() -> None:
    # One configuration measured at several pixel types is several rows, not one row whose
    # numbers depend on which variant was appended last.
    results = [
        benchmark.BenchmarkResult(
            256, 32, 1, "2x", "cpp", fps, 1000.0 / fps, True, pixel_types=types
        )
        for types, fps in zip(benchmark.PIXEL_TYPES, (100.0, 200.0, 300.0, 400.0))
    ]
    rows = benchmark.summarize_rows(results)
    assert [row["pixel_types"] for row in rows] == list(benchmark.PIXEL_TYPES)
    assert [row["cpp_fps"] for row in rows] == [100.0, 200.0, 300.0, 400.0]


def test_python_n_benchmark_uses_generic_n_api(monkeypatch, tmp_path: Path) -> None:
    assert benchmark.cv2.imwrite(
        str(tmp_path / "image0.png"), np.zeros((8, 16, 3), dtype=np.uint8)
    )
    monkeypatch.setattr(benchmark, "triton_available", lambda: True)
    monkeypatch.setattr(
        benchmark,
        "load_python_inputs_n",
        lambda directory, device, count: [f"input-{index}" for index in range(count)],
    )
    monkeypatch.setattr(
        benchmark,
        "torch",
        SimpleNamespace(inference_mode=nullcontext, version=SimpleNamespace(hip=None)),
    )

    class Masks:
        def __init__(self, directory, count):
            assert Path(directory) == tmp_path
            assert count == 4

        def is_valid(self):
            return True

    class Stitcher:
        instance = None

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []
            Stitcher.instance = self

        def process(self, inputs):
            self.calls.append(inputs)
            return "canvas"

    monkeypatch.setattr(benchmark, "ControlMasksN", Masks)
    monkeypatch.setattr(benchmark, "CudaStitchPanoN", Stitcher)
    config = benchmark.BenchmarkConfig("n4", 4, "nx", "n", True)
    result = benchmark.benchmark_python(
        tmp_path,
        6,
        SimpleNamespace(type="cpu"),
        iterations=2,
        warmup=1,
        enable_cuda_graphs=False,
        config=config,
    )

    assert result.ok
    assert result.configuration == "n4"
    assert Stitcher.instance.kwargs["num_levels"] == 6
    assert Stitcher.instance.kwargs["backend"] == "triton"
    assert Stitcher.instance.calls == [["input-0", "input-1", "input-2", "input-3"]] * 3


def test_summary_keeps_camera_configurations_separate() -> None:
    results = []
    for config in benchmark.selected_configurations(["2x", "3x", "nx"], [2, 3, 4]):
        for engine, fps in (("cpp", 100.0), ("python", 50.0)):
            results.append(
                benchmark.BenchmarkResult(
                    256,
                    32,
                    1,
                    config.label,
                    engine,
                    fps,
                    1000.0 / fps,
                    True,
                )
            )

    rows = benchmark.summarize_rows(results)
    assert [row["configuration"] for row in rows] == ["2x", "3x", "n2", "n3", "n4"]
    assert all(row["cpp_over_python"] == 2.0 for row in rows)
