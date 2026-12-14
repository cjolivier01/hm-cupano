from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import re
import resource
import select
import signal
import struct
import subprocess
import sys
import textwrap
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image

from scripts import benchmark_pano as benchmark


def test_the_script_under_test_is_this_checkouts() -> None:
    # `scripts` has no __init__.py, so the script is the first scripts/benchmark_pano.py on
    # the module path. conftest.py puts this checkout ahead of every entry the start put
    # there; only the tests' own directory, which pytest's default import mode puts first
    # again and which holds no `scripts`, can come before it. Left behind another checkout
    # that PYTHONPATH names, every test here would run that one's script, and read that
    # one's Makefile and README.
    assert benchmark.REPO_ROOT == Path(__file__).resolve().parents[2]


def test_parse_uhd_sizes() -> None:
    assert benchmark.parse_size("3840x2160") == (3840, 2160)
    assert benchmark.parse_size("7680x4320") == (7680, 4320)


def test_default_sizes_end_with_uhd_and_match_the_makefile(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_pano.py"])
    sizes = benchmark.parse_args().sizes
    assert sizes[-2:] == [(3840, 2160), (7680, 4320)]
    # `make benchmark` always passes --sizes, so the Makefile's default is the one it runs.
    makefile = (benchmark.REPO_ROOT / "Makefile").read_text()
    (line,) = [line for line in makefile.splitlines() if line.startswith("BENCHMARK_SIZES ?=")]
    assert [benchmark.parse_size(size) for size in line.split("?=")[1].split()] == sizes
    # The help text of `make print_targets` repeats the list, the recipe passes the variable,
    # and what the recipe calls hands it to the script.
    listed = " ".join(f"{width}x{height}" for width, height in sizes)
    assert f"'BENCHMARK_SIZES Override benchmark input sizes (default: {listed}).'" in makefile
    assert "@$(call run_pano_benchmark,$(BENCHMARK_SIZES))" in makefile
    macro = re.search(r"^define run_pano_benchmark\n(.*?)^endef$", makefile, re.S | re.M)
    assert macro and "--sizes $(1)" in macro.group(1)
    # So does the README.
    readme = (benchmark.REPO_ROOT / "README.md").read_text()
    (said,) = [line for line in readme.splitlines() if line.startswith("The standard input sizes")]
    assert re.findall(r"\d+x\d+", said.split(". ")[0]) == listed.split()


def test_default_pixel_types_match_the_makefile_and_the_readme(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_pano.py"])
    default = benchmark.parse_args().pixel_types
    pairs = " ".join(default)
    # `make benchmark` always passes --pixel-types as well, so the Makefile's default is the
    # one it runs, and the help text of `make print_targets` repeats it.
    makefile = (benchmark.REPO_ROOT / "Makefile").read_text()
    assert f"\nBENCHMARK_PIXEL_TYPES ?= {pairs}\n" in makefile
    listed = f"'BENCHMARK_PIXEL_TYPES Override input/canvas/compute types (default: {pairs}).'"
    assert listed in makefile
    macro = re.search(r"^define run_pano_benchmark\n(.*?)^endef$", makefile, re.S | re.M)
    assert macro and "--pixel-types $(BENCHMARK_PIXEL_TYPES)" in macro.group(1)
    # The README names the pairs of a default sweep, and the one the Python engine needs.
    readme = (benchmark.REPO_ROOT / "README.md").read_text()
    sentence = r"once for each input/compute pair, (.*?) by default.*?only when (\S+) is among"
    said = re.search(sentence, readme)
    assert said and re.findall(r"`(.+?)`", said.group(1)) == default
    assert said.group(2) == f"`{benchmark.PYTHON_PIXEL_TYPES}`"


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
        with warnings.catch_warnings():
            # Pillow 11.3 warns at every seam written with Image.fromarray(seam, mode="P").
            warnings.filterwarnings("error", message="'mode' parameter is deprecated")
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
    # Every input went to its own name once it was whole.
    assert not list(tmp_path.rglob("partial.*"))


def test_an_interrupted_write_leaves_no_input_behind(tmp_path: Path) -> None:
    path = tmp_path / "left.png"

    def interrupted(partial: Path) -> None:
        partial.write_bytes(b"half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        benchmark.write_whole(path, interrupted)
    # Nothing has the input's name, so the next run writes it instead of keeping half of it,
    # and the half is not left lying about either.
    assert list(tmp_path.iterdir()) == []
    benchmark.write_whole(path, lambda partial: partial.write_bytes(b"whole"))
    assert path.read_bytes() == b"whole"
    assert [entry.name for entry in tmp_path.iterdir()] == ["left.png"]


def test_a_write_that_fails_is_an_error_and_leaves_no_input_behind(tmp_path: Path) -> None:
    path = tmp_path / "left.png"

    def refused(partial: Path) -> bool:
        partial.write_bytes(b"half")
        return False

    # A writer that returns False could not write, whether it removed what it wrote or not.
    for writer in (refused, lambda partial: False):
        with pytest.raises(OSError, match=f"Could not write {path}"):
            benchmark.write_whole(path, writer)
        assert list(tmp_path.iterdir()) == []
    # Neither could one that left a file that holds nothing, as cv2.imwrite() did for a seam
    # on a full disk, saying True.
    with pytest.raises(OSError, match=f"Could not write {path}"):
        benchmark.write_whole(path, lambda partial: partial.touch())
    assert list(tmp_path.iterdir()) == []
    # What the script's writers return, None, is no failure.
    benchmark.write_whole(path, lambda partial: partial.write_bytes(b"whole") and None)
    assert path.read_bytes() == b"whole"


def test_an_input_that_lost_its_last_block_is_not_kept(tmp_path: Path) -> None:
    # A disk that fills during the last block of a file. cv2.imwrite() says True there, over a
    # PNG that is short and not empty, and no reader takes such a file.
    config = benchmark.two_image_config()
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)

    def refused_with_room_for(size: int, write) -> None:
        # Python ignores SIGXFSZ, so a write past this size fails as one to a full disk does.
        resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))
        try:
            with pytest.raises(OSError, match="File too large"):
                write()
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    def prepare(root: Path) -> Path:
        return benchmark.prepare_benchmark_directory(root, 256, 32, 128, config)

    whole = prepare(tmp_path / "whole")
    image = (whole / "left.png").stat().st_size
    seam = (whole / "seam_file.png").read_bytes()
    # The first camera's image, the first file of a new directory. It is kept once written,
    # so a short one would be every later sweep's.
    refused_with_room_for(image - 100, lambda: prepare(tmp_path / "short"))
    assert [entry for entry in (tmp_path / "short").rglob("*") if not entry.is_dir()] == []
    # The seam, which every sweep writes again, in a directory that has the rest.
    refused_with_room_for(len(seam) - 100, lambda: prepare(tmp_path / "whole"))
    assert (whole / "seam_file.png").read_bytes() == seam
    # A camera's position. Handed the file, tifffile has numpy write the pixels through a C
    # stream of its own, and says nothing when what that stream held at its end does not
    # fit: the end of any image whose pixels do not fill whole blocks, as 250x30 do not.
    position = tmp_path / "mapping_0000.tif"

    def write_position() -> None:
        write = benchmark.write_position_tiff
        benchmark.write_whole(position, lambda path: write(path, 250, 30, 5, 7))

    write_position()
    size = position.stat().st_size
    position.unlink()
    refused_with_room_for(size - 100, write_position)
    assert not position.exists()
    assert not list(tmp_path.rglob("partial.*"))


def test_inputs_are_the_files_opencv_and_tifffile_write(tmp_path: Path) -> None:
    # The script has OpenCV encode an input and writes the bytes itself, and has tifffile
    # write a position to memory. They have to be the files cv2.imwrite() and tifffile write:
    # inputs are compared across revisions byte for byte, and a sweep is not run again for a
    # change that leaves them as they were. The image, the map and the seam are compared at
    # two sizes, because an encoder parameter can leave one as it was. A strip of the TIFF
    # encoder holds 16 rows of a map 256 wide and 2 of one 2048 wide, and a strip height set
    # to what a width has anyway changes nothing there. The larger image is more than one
    # buffer of the PNG encoder, so another buffer size shows in it; the smaller fits one.
    # tifffile writes a position as one strip, so a strip height shows only in a position
    # higher than it: at 2048x1024 one under 1024 rows does, and an alignment. One more
    # position is compared for the others, 4320 rows high as an 8K camera's is and 8 columns
    # wide: strips go by rows. A strip height of 4320 rows or more changes no position of a
    # default sweep.
    #
    # The 3x and nN configurations have indexed seams, which Pillow writes
    # (write_indexed_seam()). Nothing here compares those.
    def position_is_tifffiles(directory: Path, width: int, height: int) -> bool:
        # A camera's position, against tifffile handed a file and the script's arguments.
        tifffile.imwrite(
            directory / "tifffile.mapping_0000.tif",
            np.zeros((height, width), dtype=np.uint8),
            resolution=(1.0, 1.0),
            extratags=[(286, 5, 1, (5, 1), False), (287, 5, 1, (7, 1), False)],
        )
        benchmark.write_position_tiff(directory / "mapping_0000.tif", width, height, 5, 7)
        written = (directory / "mapping_0000.tif").read_bytes()
        return written == (directory / "tifffile.mapping_0000.tif").read_bytes()

    for width, height in ((256, 32), (2048, 1024)):
        directory = tmp_path / f"{width}x{height}"
        directory.mkdir()
        seam = np.zeros((height, 3 * width // 2), dtype=np.uint8)
        seam[:, 3 * width // 4 :] = 255
        inputs = {
            "left.png": benchmark.patterned_bgr(width, height, 0),
            "mapping_0000_x.tif": benchmark.identity_map_x(width, height),
            "seam_file.png": seam,
        }
        for name, image in inputs.items():
            assert benchmark.cv2.imwrite(str(directory / f"opencv.{name}"), image)
            benchmark.write_encoded(directory / name, image)
            same = (directory / name).read_bytes() == (directory / f"opencv.{name}").read_bytes()
            assert same, f"{width}x{height}: {name} is not the file cv2.imwrite() writes"
        same = position_is_tifffiles(directory, width, height)
        assert same, f"{width}x{height}: the position is not the file tifffile writes"
    assert position_is_tifffiles(tmp_path, 8, 4320), "8x4320: the position is not tifffile's"


def test_two_sweeps_can_write_one_input_at_once(tmp_path: Path) -> None:
    path = tmp_path / "seam_file.png"
    names = []

    def second_sweep(partial: Path) -> None:
        names.append(partial.name)
        partial.write_bytes(b"the second sweep's seam")

    def first_sweep(partial: Path) -> None:
        names.append(partial.name)
        partial.write_bytes(b"half")
        # Every sweep rewrites its seams, so another sweep on the same directory can write
        # this one, start to finish, while this sweep is in the middle of it.
        benchmark.write_whole(path, second_sweep)
        assert path.read_bytes() == b"the second sweep's seam"
        partial.write_bytes(b"the first sweep's seam")

    benchmark.write_whole(path, first_sweep)
    # Each renamed a file of its own, whole, and the name is the last writer's.
    assert path.read_bytes() == b"the first sweep's seam"
    assert [entry.name for entry in tmp_path.iterdir()] == ["seam_file.png"]
    # No two writes share a name, and nothing of a name is the host's or the process's: two
    # containers can have both alike. The extension stays last: OpenCV and tifffile choose
    # the encoder by it.
    assert len(set(names)) == 2
    assert all(re.fullmatch(r"partial\.[0-9a-f]{16}\.seam_file\.png", name) for name in names)


def test_two_sweeps_can_link_one_input_at_once(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "mapping_0002.tif"
    source.write_bytes(b"a map")
    destination = tmp_path / "3x" / "mapping_0002.tif"
    destination.parent.mkdir()
    link = Path.symlink_to
    raced = []

    def after_another_sweep(self: Path, target: str) -> None:
        # Another sweep on the directory makes the link just before this one does, so this
        # one's is refused the way the second of two is.
        link(self, target)
        raced.append(self)
        link(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "symlink_to", after_another_sweep)
        benchmark.link_shared_input(source, destination)
    assert raced == [destination]
    assert destination.is_symlink() and destination.read_bytes() == b"a map"
    # A link from an earlier sweep is left as it is.
    benchmark.link_shared_input(tmp_path / "another.tif", destination)
    assert destination.read_bytes() == b"a map"
    # Anything else that keeps a link from being made is an error: here its directory is not
    # there. Passed over, it would be a binary that fails later for an input it cannot find.
    with pytest.raises(FileNotFoundError):
        benchmark.link_shared_input(source, tmp_path / "n4" / "mapping_0002.tif")


def test_warped_inputs_have_offset_cameras_and_unmapped_borders(tmp_path: Path) -> None:
    width = 256
    height = 32
    overlap = 128
    stride = width - overlap

    for config in benchmark.selected_configurations(["2x", "3x", "nx"], [2, 3, 4]):
        directory = benchmark.prepare_benchmark_directory(
            tmp_path, width, height, overlap, config, warp=True
        )
        y_offsets = benchmark.WARP_Y_OFFSETS[: config.num_images]
        assert len(set(y_offsets)) == config.num_images
        with Image.open(directory / "seam_file.png") as seam_image:
            seam = np.array(seam_image)
        # The canvas has to reach the lowest camera, or the C++ loader rejects the seam.
        assert seam.shape == (
            height + max(y_offsets),
            width + (config.num_images - 1) * stride,
        )
        for index in range(config.num_images):
            with tifffile.TiffFile(directory / f"mapping_{index:04d}.tif") as position:
                tags = position.pages[0].tags
                assert tags["XPosition"].value == (index * stride, 1)
                assert tags["YPosition"].value == (y_offsets[index], 1)
            map_x, map_y = (
                benchmark.cv2.imread(
                    str(directory / f"mapping_{index:04d}_{axis}.tif"),
                    benchmark.cv2.IMREAD_UNCHANGED,
                )
                for axis in "xy"
            )
            assert map_x.dtype == np.uint16 and map_x.shape == (height, width)
            assert map_y.dtype == np.uint16 and map_y.shape == (height, width)
            # A pixel with no source says so in both maps, and a warped grid has some: without
            # them this layout is the identity one moved up and down.
            unmapped = map_x == benchmark.UNMAPPED
            assert np.array_equal(unmapped, map_y == benchmark.UNMAPPED)
            assert 0 < np.count_nonzero(unmapped) < unmapped.size
            assert map_x[~unmapped].max() < width
            assert map_y[~unmapped].max() < height


def test_n_camera_cpp_benchmark_passes_image_count(monkeypatch, tmp_path: Path) -> None:
    commands = []

    def capture(command, cwd):
        commands.append(command)
        return "Blend speed: 25fps (40 ms/frame)\n"

    monkeypatch.setattr(benchmark, "run_capture", capture)
    config = benchmark.BenchmarkConfig("n4", 4, "nx", "n", True)
    result = benchmark.benchmark_cpp(
        Path("/bin/true"), tmp_path, (16, 8), 6, config, "f16-f16"
    )

    assert result.ok
    assert (result.width, result.height) == (16, 8)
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


def test_cpp_benchmark_passes_blend_mode_and_borrowed_output(
    monkeypatch, tmp_path: Path
) -> None:
    commands = []

    def capture(command, cwd):
        commands.append(command)
        return "Blend speed: 25fps (40 ms/frame)\n"

    monkeypatch.setattr(benchmark, "run_capture", capture)
    result = benchmark.benchmark_cpp(
        Path("/bin/true"),
        tmp_path,
        (16, 8),
        0,
        pixel_types="rgb10-f16",
        blend_mode="alpha",
        borrow_output=True,
    )

    assert result.ok
    assert (result.blend_mode, result.borrow_output) == ("alpha", True)
    assert commands[0][-2:] == ["--blend-mode=alpha", "--borrow-output=1"]

    # A run that fails is still a row, and it is labelled the same way.
    def fail(command, cwd):
        raise RuntimeError("no such option")

    monkeypatch.setattr(benchmark, "run_capture", fail)
    result = benchmark.benchmark_cpp(
        Path("/bin/true"),
        tmp_path,
        (16, 8),
        0,
        pixel_types="rgb10-f16",
        blend_mode="alpha",
        borrow_output=True,
    )
    assert not result.ok
    assert (result.blend_mode, result.borrow_output) == ("alpha", True)
    assert (result.reason, result.note) == ("RuntimeError: no such option", "no such option")


@pytest.mark.parametrize(
    ("pixel_types", "blend_mode", "levels", "lent"),
    [
        ("f16-f16", "auto", 1, True),
        ("rgb10-f16", "auto", 6, True),
        ("f16-f16", "laplacian", 3, True),
        ("rgb10-f16", "alpha", 0, True),
        # A hard seam returns a canvas of its own, under either name.
        ("f16-f16", "auto", 0, False),
        ("rgb10-f16", "hard", 0, False),
        # So does a stitcher whose pipeline and compute types differ.
        ("u8-f32", "auto", 6, False),
        ("u8-f16", "alpha", 0, False),
    ],
)
def test_cpp_benchmark_reports_a_borrow_only_where_the_stitcher_lends(
    monkeypatch, tmp_path: Path, pixel_types: str, blend_mode: str, levels: int, lent: bool
) -> None:
    commands = []

    def capture(command, cwd):
        commands.append(command)
        return "Blend speed: 25fps (40 ms/frame)\n"

    monkeypatch.setattr(benchmark, "run_capture", capture)
    asked = benchmark.benchmark_cpp(
        Path("/bin/true"),
        tmp_path,
        (16, 8),
        levels,
        pixel_types=pixel_types,
        blend_mode=blend_mode,
        borrow_output=True,
    )
    not_asked = benchmark.benchmark_cpp(
        Path("/bin/true"),
        tmp_path,
        (16, 8),
        levels,
        pixel_types=pixel_types,
        blend_mode=blend_mode,
    )

    # The request reaches the binary whatever the configuration; the row says yes only where
    # the stitcher has a workspace to lend.
    assert commands[0][-1] == "--borrow-output=1"
    assert asked.borrow_output is lent
    assert "--borrow-output=1" not in commands[1]
    assert not_asked.borrow_output is False


def test_modes_without_a_pyramid_run_once() -> None:
    assert benchmark.swept_levels("auto", [0, 1, 6]) == [0, 1, 6]
    assert benchmark.swept_levels("laplacian", [1, 6]) == [1, 6]
    assert benchmark.swept_levels("hard", [0, 1, 6]) == [0]
    assert benchmark.swept_levels("alpha", [0, 1, 6]) == [0]


def test_parse_args_takes_blend_mode_and_borrowed_output(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_pano.py"])
    args = benchmark.parse_args()
    assert (args.blend_mode, args.borrow_output) == ("auto", False)

    monkeypatch.setattr(
        sys, "argv", ["benchmark_pano.py", "--blend-mode", "alpha", "--borrow-output"]
    )
    args = benchmark.parse_args()
    assert (args.blend_mode, args.borrow_output) == ("alpha", True)

    # The default level counts start at 0, which the binaries would run as one level and the
    # Python stitchers refuse.
    monkeypatch.setattr(sys, "argv", ["benchmark_pano.py", "--blend-mode", "laplacian"])
    with pytest.raises(SystemExit):
        benchmark.parse_args()


def test_main_hands_blend_mode_and_borrowed_output_to_the_engines(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_pano.py",
            "--sizes=256x32",
            "--configs=2x",
            "--pixel-types",
            "u8-f32",
            "rgb10-f16",
            "--blend-mode=alpha",
            "--borrow-output",
            "--device=cpu",
            f"--work-dir={tmp_path}",
            f"--output-json={tmp_path / 'out.json'}",
        ],
    )
    monkeypatch.setattr(
        benchmark, "ensure_binary", lambda binary, target, build_if_needed: binary
    )
    cpp_calls = []
    python_calls = []

    # The real function over a binary that is not run, so the rows are labelled by its rule.
    benchmark_cpp = benchmark.benchmark_cpp
    monkeypatch.setattr(
        benchmark, "run_capture", lambda command, cwd: "Blend speed: 100fps (10 ms/frame)\n"
    )

    def cpp(binary, directory, size, levels, config, pixel_types, **options):
        cpp_calls.append((size, levels, pixel_types, options))
        return benchmark_cpp(binary, directory, size, levels, config, pixel_types, **options)

    def python(directory, size, levels, device, iterations, warmup, **options):
        python_calls.append((size, levels, options["blend_mode"]))
        return benchmark.BenchmarkResult(
            *size,
            levels,
            "2x",
            "python",
            50.0,
            20.0,
            True,
            benchmark.NO_CUDA_GRAPH,
            blend_mode=options["blend_mode"],
        )

    monkeypatch.setattr(benchmark, "benchmark_cpp", cpp)
    monkeypatch.setattr(benchmark, "python_point", python)
    assert benchmark.main() == 0

    # Alpha has no pyramid, so the three default level counts are one run for each pixel type.
    asked = {"blend_mode": "alpha", "borrow_output": True}
    size = (256, 32)
    assert cpp_calls == [(size, 0, "u8-f32", asked), (size, 0, "rgb10-f16", asked)]
    assert python_calls == [(size, 0, "alpha")]
    written = json.loads((tmp_path / "out.json").read_text())
    assert [row["blend_mode"] for row in written["summary"]] == ["alpha", "alpha"]
    # Both runs were asked to borrow. Only the stitcher whose pipeline and compute types are the
    # same can lend, and the table and both lists of the JSON say so alike.
    assert [row["borrow_output"] for row in written["summary"]] == [False, True]
    assert [result["borrow_output"] for result in written["results"]] == [False, True, False]
    out = capsys.readouterr().out.splitlines()
    table = [line.split() for line in out]
    borrow = next(line for line in table if line[:1] == ["size"]).index("borrow")
    assert [(line[borrow - 1], line[borrow]) for line in table if line[:1] == ["256x32"]] == [
        ("u8-f32", "no"),
        ("rgb10-f16", "yes"),
    ]
    # The Python point has a number, so the table cannot say that it is not the graph's.
    assert [result["note"] for result in written["results"]] == ["", "", benchmark.NO_CUDA_GRAPH]
    assert out[-2:] == [
        "python ran without a CUDA graph at 1 point "
        "(none captured, so these are eager frame rates): 256x32 2x levels=0",
        f"JSON written to: {tmp_path / 'out.json'}",
    ]


def test_main_lists_a_failed_point_under_the_table(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_pano.py",
            "--sizes=256x32",
            "--configs=2x",
            "--levels=1",
            "--pixel-types",
            "u8-f16",
            "f16-f16",
            "--device=cpu",
            f"--work-dir={tmp_path}",
            f"--output-json={tmp_path / 'out.json'}",
        ],
    )
    monkeypatch.setattr(
        benchmark, "ensure_binary", lambda binary, target, build_if_needed: binary
    )

    def capture(command, cwd):
        if "--pixel-types=f16-f16" in command:
            output = "Canvas size: 384 x 32\nout of memory\n"
            raise benchmark.RunFailed("exit 2", output, f"Command failed (2): x\n{output}")
        return "Blend speed: 100fps (10 ms/frame)\n"

    monkeypatch.setattr(benchmark, "run_capture", capture)
    assert benchmark.main() == 0

    out = capsys.readouterr().out.splitlines()
    rows = [index for index, line in enumerate(out) if line.startswith("256x32")]
    # The cpp_fps column is third from the end: a number, and a dash for the point that failed.
    assert [out[index].split()[-3] for index in rows] == ["100.00", "-"]
    # Its line is under the table, where the reader of a long sweep finds it.
    line = out.index("cpp failed at 1 point (exit 2: out of memory): 256x32 2x levels=1 f16-f16")
    assert rows[-1] < line < out.index(f"JSON written to: {tmp_path / 'out.json'}")
    written = json.loads((tmp_path / "out.json").read_text())["results"]
    assert [result["reason"] for result in written] == ["", "exit 2: out of memory"]
    assert written[1]["note"].startswith("Command failed (2): x")


def test_a_sweep_that_is_cut_short_prints_what_it_measured(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    def sweep(*sizes: str) -> list[str]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_pano.py",
                "--sizes",
                *sizes,
                "--configs=2x",
                "--levels=1",
                "--pixel-types=u8-f16",
                "--device=cpu",
                f"--work-dir={tmp_path}",
                f"--output-json={tmp_path / 'out.json'}",
            ],
        )
        benchmark.main()
        return capsys.readouterr().out.splitlines()

    monkeypatch.setattr(
        benchmark, "ensure_binary", lambda binary, target, build_if_needed: binary
    )

    def capture(command, cwd):
        if "w512_h64" in " ".join(command):
            raise KeyboardInterrupt
        return "Blend speed: 100fps (10 ms/frame)\n"

    monkeypatch.setattr(benchmark, "run_capture", capture)
    # Interrupted at the second size: the first one's row is printed on the way out.
    with pytest.raises(KeyboardInterrupt):
        sweep("256x32", "512x64")
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out if line[:1].isdigit()] == ["256x32"]
    assert not (tmp_path / "out.json").exists()
    # A sweep that ends before its first point has no table, and its error is the one raised:
    # this width leaves the cameras less than the 128 pixels apart that their placement needs.
    with pytest.raises(ValueError, match="stride"):
        sweep("200x32")
    assert not any(line.startswith("size") for line in capsys.readouterr().out.splitlines())


def test_a_python_point_without_its_inputs_is_a_failed_point(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(benchmark, "triton_available", lambda: True)
    result = benchmark.benchmark_python(
        tmp_path, (16, 8), 1, benchmark.torch.device("cpu"), 2, 1, enable_cuda_graphs=False
    )
    assert (result.ok, result.width, result.height) == (False, 16, 8)
    assert result.reason == f"FileNotFoundError: {tmp_path / 'left.png'}"


@pytest.fixture
def fork_server_environment(monkeypatch) -> None:
    """What importing cv2 leaves: a directory in front of the path this process started with.

    run_apart() takes it off again for the server it starts, and sets PYTHONSAFEPATH, here
    empty, which is as good as not set. monkeypatch puts back what was there of both when the
    test is over.
    """
    started_with = benchmark.STARTUP_LD_LIBRARY_PATH or ""
    monkeypatch.setenv("LD_LIBRARY_PATH", f"/python/site-packages/cv2/../../lib:{started_with}")
    monkeypatch.setenv("PYTHONSAFEPATH", "")


def running(pid: int) -> bool:
    """Whether a process is there, and is more than an exit status nobody has collected yet."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def begin_and_stay(parent: int) -> None:
    """Work for run_apart() that tells `parent` it is under way and never comes to an end."""
    os.kill(parent, signal.SIGUSR1)
    time.sleep(120)


def half_an_answer() -> None:
    """Work for run_apart() that is killed with its answer on the way.

    What goes out is the length of a message and less than that much of it. `sender` is the
    pipe of answer_apart(), which calls this.
    """
    sender = sys._getframe(1).f_locals["sender"]
    os.write(sender.fileno(), struct.pack("!i", 1000) + b"half")
    signal.raise_signal(signal.SIGKILL)


class Unbuildable(Exception):
    """An exception that cannot be made again from what it says: it takes two things, keeps one."""

    def __init__(self, first: str, second: str) -> None:
        super().__init__(first)


def raise_unbuildable() -> None:
    """Work for run_apart() whose exception this process cannot rebuild."""
    raise Unbuildable("one", "two")


def test_work_runs_in_a_process_of_its_own(fork_server_environment) -> None:
    environment = benchmark.binary_environment()
    assert benchmark.run_apart(os.getpid) != os.getpid()
    # The process is forked from a server. It is not a fork of this process, which cannot use
    # CUDA once this process has asked torch for a device count, and not a new interpreter
    # started by it, which pays the script's imports again.
    assert benchmark.run_apart(os.getppid) != os.getpid()
    # Two variables of this process change: the library path, to the one the script started
    # with, and the one that keeps a start directory off a module path. The server was
    # started with both: not with the directory cv2 put in front of the library path, and not
    # as the `python -c` it is, which looks for modules in the directory it is started from.
    assert dict(os.environ) == {**environment, "PYTHONSAFEPATH": "1"}
    started = benchmark.run_apart(Path("/proc/self/environ").read_bytes).split(b"\0")
    started_with = [entry[16:] for entry in started if entry.startswith(b"LD_LIBRARY_PATH=")]
    startup = benchmark.STARTUP_LD_LIBRARY_PATH
    assert started_with == ([] if startup is None else [os.fsencode(startup)])
    assert b"PYTHONSAFEPATH=1" in started
    # An interrupt is this process's to act on. The keyboard's reaches the other one as well,
    # which leaves it alone and is killed by this one on its way out.
    assert benchmark.run_apart(signal.getsignal, signal.SIGINT) == signal.SIG_IGN
    # What the work raises comes back as itself, a failed run of the script's own included.
    with pytest.raises(ValueError, match="invalid literal for int.*'seven'"):
        benchmark.run_apart(int, "seven")
    command = [sys.executable, "-c", "raise SystemExit('no room')"]
    with pytest.raises(benchmark.RunFailed) as failed:
        benchmark.run_apart(benchmark.run_capture, command)
    assert failed.value.reason == "exit 1: no room"
    assert str(failed.value) == f"Command failed (1): {' '.join(command)}\nno room\n"
    # A process that ends without an answer says how it ended, as the run of a binary does.
    with pytest.raises(benchmark.RunFailed) as killed:
        benchmark.run_apart(signal.raise_signal, signal.SIGKILL)
    assert killed.value.reason == "signal 9: no result"
    message = "The process running raise_signal() ended without a result (signal 9)"
    assert str(killed.value) == message
    with pytest.raises(benchmark.RunFailed) as left:
        benchmark.run_apart(sys.exit, 3)
    assert left.value.reason == "exit 3: no result"
    # So does one that was killed with its answer on the way.
    with pytest.raises(benchmark.RunFailed) as cut:
        benchmark.run_apart(half_an_answer)
    assert cut.value.reason == "signal 9: no result"
    # An answer that arrived whole and cannot be rebuilt here is not a process that ended
    # without one: the error of rebuilding it is what comes out.
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'second'"):
        benchmark.run_apart(raise_unbuildable)


def test_an_interrupt_ends_the_work_in_flight(fork_server_environment) -> None:
    children = []
    interrupted = []

    def interrupt(signum, frame):
        # What Ctrl-C does to the script while a Python point is under way in its process.
        children.extend(child.pid for child in multiprocessing.active_children())
        interrupted.append(time.monotonic())
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGUSR1, interrupt)
    try:
        with pytest.raises(KeyboardInterrupt):
            benchmark.run_apart(begin_and_stay, os.getpid())
    finally:
        signal.signal(signal.SIGUSR1, before)
    # The interrupt is out at once, with the table to follow, and the process is gone by then:
    # it was killed, not waited for, and it would have kept the device.
    assert time.monotonic() - interrupted[0] < 30
    (child,) = children
    assert not running(child)


def test_the_server_is_never_asked_for_cupano() -> None:
    # PRELOADED says why. The script test below shows what a point makes of a cupano the
    # server found; this holds whatever a server can find.
    assert not [name for name in benchmark.PRELOADED if name.split(".")[0] == "cupano"]


def test_a_script_has_its_work_done_by_a_loaded_server_and_takes_it_along(tmp_path: Path) -> None:
    # A script started by its path from a directory that holds a module named like one the
    # server imports first, while PYTHONPATH names the root of another checkout, a directory
    # with a cupano of its own, ahead of this one's. The script's work and what the work
    # returns are named after the main module, which is another module in the process that
    # does the work.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "tifffile.py").write_text("")
    another = tmp_path / "another"
    (another / "cupano").mkdir(parents=True)
    names = "ControlMasks = ControlMasksN = CudaStitchPano = CudaStitchPanoN = None\n"
    (another / "cupano" / "__init__.py").write_text(names)
    (another / "cupano" / "triton_ops.py").write_text("triton_available = None\n")
    script = tmp_path / "sweep.py"
    script.write_text(
        textwrap.dedent(
            r"""
            from __future__ import annotations

            import json
            import os
            import sys
            import time
            from dataclasses import dataclass
            from pathlib import Path

            # In a process forked from the server, this is what the server had imported.
            BORN_WITH = sorted(set(sys.modules) & {"cv2", "torch", "triton", "cupano"})
            sys.path.insert(0, sys.argv[1])
            import benchmark_pano as benchmark
            import cupano


            def origins() -> dict[str, str]:
                # The file this process has cupano from, and each module the server imports
                # first.
                names = ("cupano", *benchmark.PRELOADED)
                return {name: sys.modules[name].__file__ for name in names if name in sys.modules}


            @dataclass
            class Seen:
                born_with: list[str]
                origins: dict[str, str]
                parent: int
                started_with: list[str]


            def look() -> Seen:
                started = Path("/proc/self/environ").read_text().split("\0")
                path = [entry[16:] for entry in started if entry.startswith("LD_LIBRARY_PATH=")]
                return Seen(BORN_WITH, origins(), os.getppid(), path)


            def stay(told: str) -> None:
                Path(told).write_text(str(os.getpid()))
                time.sleep(120)


            if __name__ == "__main__":
                # What importing cv2 does to this variable on some installations.
                path = os.environ.get("LD_LIBRARY_PATH", "")
                os.environ["LD_LIBRARY_PATH"] = "/python/site-packages/cv2/../../lib:" + path
                seen = benchmark.run_apart(look)
                said = dict(
                    own_class=type(seen) is Seen,
                    born_with=seen.born_with,
                    origins=[origins(), seen.origins],
                    here=BORN_WITH,
                    forked_from_this=seen.parent == os.getpid(),
                    started_with=seen.started_with,
                )
                print(json.dumps(said), flush=True)
                benchmark.run_apart(stay, sys.argv[2])
            """
        )
    )
    told = tmp_path / "child"
    # A directory in front of the path this process started with, and not in its place: an
    # interpreter that finds its libraries through that path has to find them still.
    startup = benchmark.STARTUP_LD_LIBRARY_PATH
    started_with = "/started/with" + (f":{startup}" if startup else "")
    environment = {**benchmark.binary_environment(), "LD_LIBRARY_PATH": started_with}
    # The other checkout comes first, then this one, then whatever this process was started
    # with. The script puts its own checkout before them all, though the path names it, and
    # so has that one's cupano all the same. One that left a path that names its checkout as
    # it found it would have the other's.
    #
    # What this process was started with is handed on as this process read it. A `.` or an
    # empty entry names the directory a process is in, and the script is started in the one
    # that holds the other tifffile: it would import that one itself.
    inherited = environment.get("PYTHONPATH")
    inherited = inherited.split(os.pathsep) if inherited else []
    named = [str(another), str(benchmark.REPO_ROOT), *map(os.path.abspath, inherited)]
    # A path separator in the temporary directory's name would split the other checkout's
    # entry in two that do not exist, and this test would pass whatever the script's path
    # line was.
    assert os.pathsep not in str(another), f"{another} cannot be named on PYTHONPATH"
    environment["PYTHONPATH"] = os.pathsep.join(named)
    # What keeps a start directory off a module path is the script's to set.
    environment.pop("PYTHONSAFEPATH", None)
    sweep = subprocess.Popen(
        [sys.executable, str(script), str(benchmark.REPO_ROOT / "scripts"), str(told)],
        cwd=elsewhere,
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        # A script that hangs fails here, and so does one that ends without a line. A healthy
        # one prints its line in seconds, and within a minute on a machine that is busy.
        ready, _, _ = select.select([sweep.stdout], [], [], 300)
        assert ready, "the script printed no line within 300 s"
        line = sweep.stdout.readline()
        assert line, "the script ended without a line: what it wrote to stderr says why"
        said = json.loads(line)
        # The work has the checkout's cupano, as the script has, and the script's copy of
        # every module the server imports first. A server that keeps its own module path
        # looks where PYTHONPATH says and, left to itself, in the directory it is started from
        # before anywhere else. Asked for a cupano it would have found the other checkout's,
        # and the work would have run that one. It would have found the start directory's
        # tifffile, had the script not kept that directory off its path. The script's own is
        # not that one: having the script's copy would then say nothing of the server. A name
        # without a file is a bare directory, what an uninstall can leave behind.
        in_script, in_work = said.pop("origins")
        assert Path(in_script["cupano"]).parents[1] == benchmark.REPO_ROOT
        assert elsewhere not in [Path(file).parent for file in in_script.values() if file]
        assert in_work == in_script
        # The result is of the script's own class. The process that made it was forked from a
        # server that was started with the library path the script was started with, and that
        # had what the script imports from outside the checkout already, and no cupano. A
        # server that takes the script's module path, asked for one, would have had the
        # checkout's, and the work would have been born with it.
        triton = ["triton"] if importlib.util.find_spec("triton") else []
        assert said == dict(
            own_class=True,
            born_with=["cv2", "torch"] + triton,
            here=[],
            forked_from_this=False,
            started_with=[started_with],
        )
        # Now the script is killed while its work is under way. Nothing of it runs after that,
        # so the work has to end by itself: left alone it would hold the device until its
        # frames were done.
        deadline = time.monotonic() + 120
        while not (told.exists() and told.read_text()) and time.monotonic() < deadline:
            time.sleep(0.05)
        child = int(told.read_text())
        assert running(child)
        sweep.kill()
        sweep.wait()
        deadline = time.monotonic() + 10
        while running(child) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not running(child)
    finally:
        sweep.kill()
        sweep.wait()
        sweep.stdout.close()


def test_importing_the_script_leaves_forked_children_able_to_use_cuda() -> None:
    # The Python points are forked from a server that has imported what the script imports
    # from outside the checkout, and each runs the script again. torch will not initialize
    # CUDA in a child of a process that has asked it for the device count, which
    # torch.cuda.is_available() does. Nothing the script imports, and nothing it does while it
    # is imported, may ask.
    code = (
        "import os, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import benchmark_pano, torch\n"
        "child = os.fork()\n"
        "if child == 0:\n"
        "    print('bad fork:', torch.cuda._is_in_bad_fork(), flush=True)\n"
        "    os._exit(0)\n"
        "os.waitpid(child, 0)\n"
    )
    scripts = str(benchmark.REPO_ROOT / "scripts")
    ran = subprocess.run(
        [sys.executable, "-c", code, scripts], capture_output=True, text=True, check=True
    )
    assert ran.stdout.splitlines()[-1] == "bad fork: False"


def test_a_python_point_that_is_killed_is_a_failed_point(
    monkeypatch, tmp_path: Path, fork_server_environment
) -> None:
    config = benchmark.BenchmarkConfig("n4", 4, "nx", "n", True)
    where = (tmp_path, (7680, 4320), 6, "cuda", 100, 10)
    how = dict(enable_cuda_graphs=True, config=config, blend_mode="alpha")
    run_apart = benchmark.run_apart
    calls = []

    def apart(function, *args, **kwargs):
        calls.append((function, args, kwargs))
        return "what the process returned"

    monkeypatch.setattr(benchmark, "run_apart", apart)
    assert benchmark.python_point(*where, **how) == "what the process returned"
    assert calls == [(benchmark.benchmark_python, where, how)]

    # Now a process that is killed where benchmark_python() would have run, as the system does
    # to one that takes more memory than the board has.
    monkeypatch.setattr(
        benchmark,
        "run_apart",
        lambda function, *args, **kwargs: run_apart(signal.raise_signal, signal.SIGKILL),
    )
    result = benchmark.python_point(*where, **how)
    assert (result.ok, result.fps, result.engine) == (False, None, "python")
    assert (result.width, result.height, result.levels) == (7680, 4320, 6)
    assert (result.configuration, result.blend_mode) == ("n4", "alpha")
    # How the process ended is the reason, as for a binary: a kill is not a crash.
    assert result.reason == "signal 9: no result"
    assert result.note == "The process running raise_signal() ended without a result (signal 9)"
    assert benchmark.failure_lines([result]) == [
        "python failed at 1 point (signal 9: no result): 7680x4320 n4 levels=6"
    ]

    # An interrupt is not a failed point. It ends the sweep, which prints its table on the way.
    def interrupted(function, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(benchmark, "run_apart", interrupted)
    with pytest.raises(KeyboardInterrupt):
        benchmark.python_point(*where, **how)


def test_a_python_point_comes_back_from_its_process(
    tmp_path: Path, fork_server_environment
) -> None:
    # The real function in a real process, on the CPU: with no inputs to load it gets as far as
    # a reason, and that comes back as a result of this process's own class.
    result = benchmark.python_point(
        tmp_path,
        (16, 8),
        1,
        benchmark.torch.device("cpu"),
        2,
        1,
        enable_cuda_graphs=False,
        config=benchmark.two_image_config(),
        blend_mode="auto",
    )
    assert type(result) is benchmark.BenchmarkResult
    assert (result.ok, result.width, result.height, result.engine) == (False, 16, 8, "python")
    assert result.reason in (f"FileNotFoundError: {tmp_path / 'left.png'}", "Triton not installed")


def test_binaries_get_the_library_path_the_script_started_with(monkeypatch) -> None:
    # What importing cv2 can leave behind: its own directory in front of what was there.
    monkeypatch.setenv("LD_LIBRARY_PATH", "/python/site-packages/cv2/../../lib:/opt/cuda/lib64")
    monkeypatch.setattr(benchmark, "STARTUP_LD_LIBRARY_PATH", "/opt/cuda/lib64")
    assert benchmark.binary_environment()["LD_LIBRARY_PATH"] == "/opt/cuda/lib64"
    monkeypatch.setattr(benchmark, "STARTUP_LD_LIBRARY_PATH", None)
    assert "LD_LIBRARY_PATH" not in benchmark.binary_environment()
    # A command is run with that, and with the rest of the environment as it is.
    monkeypatch.setenv("CUPANO_BENCHMARK_TEST", "kept")
    show = "import os; e = os.environ; print(e.get('LD_LIBRARY_PATH'), e['CUPANO_BENCHMARK_TEST'])"
    assert benchmark.run_capture([sys.executable, "-c", show]).split() == ["None", "kept"]


def test_a_failed_run_says_how_it_ended_and_the_last_line_it_left() -> None:
    def reason(script: str) -> str:
        with pytest.raises(benchmark.RunFailed) as failed:
            benchmark.run_capture([sys.executable, "-c", script])
        # The whole text is still there, command and output, for the JSON.
        assert str(failed.value).startswith("Command failed (")
        assert sys.executable in str(failed.value) and sys.executable not in failed.value.reason
        return failed.value.reason

    progress = "print('Pixel types: u8-f32'); print('Canvas size: 19200 x 4320', flush=True); "
    assert reason(f"import sys; {progress}sys.exit(2)") == "exit 2: Canvas size: 19200 x 4320"
    # Killed after its progress lines: the status says so, whatever the last line is.
    killed = reason(f"import os; {progress}os.kill(os.getpid(), 9)")
    assert killed == "signal 9: Canvas size: 19200 x 4320"
    # What a run wrote to stderr counts as written last.
    complained = f"import sys; print('out of memory', file=sys.stderr); {progress}sys.exit(1)"
    assert reason(complained) == "exit 1: out of memory"
    assert reason("import sys; sys.exit(3)") == "exit 3: no output"
    # Blank lines after the last line do not hide it.
    assert reason("import sys; print('bad seam\\n\\n   \\n'); sys.exit(1)") == "exit 1: bad seam"


def test_a_cpp_run_without_a_speed_line_is_a_failed_point(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        benchmark,
        "run_capture",
        lambda command, cwd: "Pixel types: u8-f32\nCanvas size: 11520 x 4320\n",
    )
    result = benchmark.benchmark_cpp(Path("/bin/true"), tmp_path, (7680, 4320), 6)
    assert not result.ok
    assert result.reason == "no Blend speed line: Canvas size: 11520 x 4320"
    assert result.note.startswith("Unable to parse C++ benchmark output:")


def test_an_exception_is_reported_by_its_class_and_first_line() -> None:
    # torch leads with the cause and follows it with advice.
    cuda_error = RuntimeError(
        "CUDA error: out of memory\n"
        "CUDA kernel errors might be asynchronously reported at some other API call, so the "
        "stacktrace below might be incorrect.\n"
        "For debugging consider passing CUDA_LAUNCH_BLOCKING=1\n"
        "Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.\n"
    )
    assert benchmark.failure_reason(cuda_error) == "RuntimeError: CUDA error: out of memory"
    # Triton leads with a place in its source, shows the source, and gives the cause last.
    compile_error = RuntimeError(
        "at 44:12:\n    weight = tl.load(weights + offsets)\n            ^\n\n"
        "ValueError('Cannot load from a non-pointer')\n"
    )
    assert benchmark.failure_reason(compile_error) == (
        "RuntimeError: at 44:12: ValueError('Cannot load from a non-pointer')"
    )
    assert benchmark.failure_reason(RuntimeError("at 44:12:\n")) == "RuntimeError: at 44:12:"
    # An exception with nothing to say still has a name.
    assert benchmark.failure_reason(MemoryError()) == "MemoryError"
    assert benchmark.failure_reason(MemoryError(" \n ")) == "MemoryError"
    run = benchmark.RunFailed("exit 2", "loading\nout of memory\n", "the whole text")
    assert (benchmark.failure_reason(run), str(run)) == ("exit 2: out of memory", "the whole text")


def failed_point(
    configuration: str,
    engine: str,
    reason: str,
    pixel_types: str = "u8-f32",
    size: tuple[int, int] = (7680, 4320),
    levels: int = 6,
) -> benchmark.BenchmarkResult:
    return benchmark.BenchmarkResult(
        *size,
        levels,
        configuration,
        engine,
        None,
        None,
        False,
        pixel_types=pixel_types,
        reason=reason,
    )


def test_failed_points_are_listed_with_their_reasons() -> None:
    uhd = (3840, 2160)
    results = [
        benchmark.BenchmarkResult(7680, 4320, 6, "2x", "cpp", 100.0, 10.0, True),
        failed_point("n4", "cpp", "exit 1: out of memory"),
        failed_point("n4", "cpp", "exit 1: out of memory", pixel_types="f16-f16"),
        failed_point("n4", "python", "Triton not installed"),
        failed_point("n3", "cpp", "exit 1: no output"),
        # The same line is another reason from the other engine, and after another ending.
        failed_point("n3", "python", "exit 1: out of memory"),
        failed_point("n2", "cpp", "exit 2: out of memory"),
        failed_point("2x", "cpp", "signal 9: Canvas size: 5760 x 2160", size=uhd, levels=1),
        failed_point("n2", "cpp", "signal 11: Canvas size: 5760 x 2160", size=uhd),
    ]
    assert benchmark.failure_lines(results) == [
        "cpp failed at 2 points (exit 1: out of memory): "
        "7680x4320 n4 levels=6 u8-f32, 7680x4320 n4 levels=6 f16-f16",
        "python failed at 1 point (Triton not installed): 7680x4320 n4 levels=6",
        "cpp failed at 1 point (exit 1: no output): 7680x4320 n3 levels=6 u8-f32",
        "python failed at 1 point (exit 1: out of memory): 7680x4320 n3 levels=6",
        "cpp failed at 1 point (exit 2: out of memory): 7680x4320 n2 levels=6 u8-f32",
        "cpp failed at 1 point (signal 9: Canvas size: 5760 x 2160): "
        "3840x2160 2x levels=1 u8-f32",
        "cpp failed at 1 point (signal 11: Canvas size: 5760 x 2160): "
        "3840x2160 n2 levels=6 u8-f32",
    ]
    assert benchmark.failure_lines(results[:1]) == []
    # A machine without Triton fails every Python point the same way; the line stays short.
    for count, more in ((3, ""), (4, " and 1 more"), (5, " and 2 more")):
        everywhere = [
            failed_point(f"n{cameras}", "python", "Triton not installed")
            for cameras in range(2, 2 + count)
        ]
        assert benchmark.failure_lines(everywhere) == [
            f"python failed at {count} points (Triton not installed): "
            f"7680x4320 n2 levels=6, 7680x4320 n3 levels=6, 7680x4320 n4 levels=6{more}"
        ]


def test_python_points_without_their_graph_share_a_line() -> None:
    def python(configuration: str, note: str) -> benchmark.BenchmarkResult:
        return benchmark.BenchmarkResult(
            3840, 2160, 6, configuration, "python", 50.0, 20.0, True, note
        )

    results = [python("2x", "cuda_graphs=on"), python("n2", "cuda_graphs=off")]
    assert benchmark.no_graph_lines(results) == []
    results += [python(f"n{cameras}", benchmark.NO_CUDA_GRAPH) for cameras in (3, 4)]
    assert benchmark.no_graph_lines(results) == [
        "python ran without a CUDA graph at 2 points "
        "(none captured, so these are eager frame rates): "
        "3840x2160 n3 levels=6, 3840x2160 n4 levels=6"
    ]
    assert benchmark.failure_lines(results) == []


def test_reasons_that_differ_in_their_numbers_share_a_line() -> None:
    def out_of_memory(tried: str, free: str, used: str) -> str:
        return (
            f"OutOfMemoryError: CUDA out of memory. Tried to allocate {tried}. GPU 0 has a total "
            f"capacity of 23.64 GiB of which {free} is free. Including non-PyTorch memory, this "
            f"process has {used} memory in use."
        )

    lines = benchmark.failure_lines(
        [
            failed_point("n4", "python", out_of_memory("1.24 GiB", "96.50 MiB", "18.61 GiB")),
            failed_point("n3", "python", out_of_memory("954.00 MiB", "1.10 GiB", "22.9 GiB")),
            failed_point("2x", "python", out_of_memory("12.24 GiB", "0 bytes", "23.08 GiB")),
            # The canvas sizes differ, the way the runs ended does not.
            failed_point("n3", "cpp", "signal 9: Canvas size: 15360 x 4320"),
            failed_point("n4", "cpp", "signal 9: Canvas size: 19200 x 4320"),
        ]
    )
    shown = (
        "OutOfMemoryError: CUDA out of memory. Tried to allocate 1.24 GiB. GPU 0 has a total "
        "capacity of 23.64 GiB o..."
    )
    assert len(shown) == benchmark.REASON_COLUMNS
    assert lines == [
        f"python failed at 3 points ({shown}): "
        "7680x4320 n4 levels=6, 7680x4320 n3 levels=6, 7680x4320 2x levels=6",
        "cpp failed at 2 points (signal 9: Canvas size: 15360 x 4320): "
        "7680x4320 n3 levels=6 u8-f32, 7680x4320 n4 levels=6 u8-f32",
    ]


def test_a_reason_is_cut_to_a_line_of_printable_characters() -> None:
    long = benchmark.failure_lines([failed_point("n4", "cpp", "exit 1: " + "x" * 300)])
    assert long == [
        "cpp failed at 1 point (exit 1: " + "x" * 99 + "...): 7680x4320 n4 levels=6 u8-f32"
    ]
    coloured = failed_point("n4", "cpp", "exit 1: \x1b[31mfatal:\x1b[0m bad\tseam\x07")
    assert benchmark.failure_lines([coloured]) == [
        "cpp failed at 1 point (exit 1:  [31mfatal: [0m bad seam ): 7680x4320 n4 levels=6 u8-f32"
    ]
    # A failed result that was given no reason is still listed.
    assert benchmark.failure_lines([failed_point("n4", "cpp", "")]) == [
        "cpp failed at 1 point (no reason given): 7680x4320 n4 levels=6 u8-f32"
    ]
    # Reasons that part only past the cut are one line: two lines would read the same. With
    # its number counted as one character, the first of these is compared past where it is
    # shown, as far as the words that differ.
    alike = "exit 1: allocating 123456789012 bytes for " + "x" * 70
    assert len(alike) > benchmark.REASON_COLUMNS > len(alike.replace("123456789012 bytes", "N"))
    parted = [
        failed_point("n2", "cpp", alike + " in the remap"),
        failed_point("n3", "cpp", alike + " in the blend"),
        failed_point("n4", "cpp", alike + " in the remap"),
        # Another ending is another reason however much of the rest is the same.
        failed_point("n4", "cpp", alike.replace("exit 1", "exit 2") + " in the remap"),
    ]
    shown = "allocating 123456789012 bytes for " + "x" * 65 + "..."
    assert benchmark.failure_lines(parted) == [
        f"cpp failed at 3 points (exit 1: {shown}): "
        "7680x4320 n2 levels=6 u8-f32, 7680x4320 n3 levels=6 u8-f32, 7680x4320 n4 levels=6 u8-f32",
        f"cpp failed at 1 point (exit 2: {shown}): 7680x4320 n4 levels=6 u8-f32",
    ]


def test_summary_records_blend_mode_and_borrowed_output() -> None:
    results = [
        benchmark.BenchmarkResult(
            256, 32, 0, "2x", "cpp", 100.0, 10.0, True, blend_mode="alpha", borrow_output=True
        ),
        benchmark.BenchmarkResult(
            256, 32, 0, "2x", "python", 50.0, 20.0, True, blend_mode="alpha"
        ),
    ]
    # One row for the two engines. Only the C++ run can borrow, and the Python result merged
    # into the row must not take that back, whichever comes first.
    for ordered in (results, results[::-1]):
        (row,) = benchmark.summarize_rows(ordered)
        assert row["blend_mode"] == "alpha"
        assert row["borrow_output"] is True
    (row,) = benchmark.summarize_rows(results[1:])
    assert row["borrow_output"] is False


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
    monkeypatch.setattr(benchmark, "triton_available", lambda: True)
    monkeypatch.setattr(
        benchmark,
        "load_python_inputs_n",
        lambda directory, device, count: [f"input-{index}" for index in range(count)],
    )
    monkeypatch.setattr(benchmark, "torch", SimpleNamespace(inference_mode=nullcontext))

    class Masks:
        def __init__(self, directory, count):
            assert Path(directory) == tmp_path
            assert count == 4

        def is_valid(self):
            return True

    class Stitcher:
        instance = None
        cuda_graph_captured = False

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
        (16, 8),
        6,
        SimpleNamespace(type="cpu"),
        iterations=2,
        warmup=1,
        enable_cuda_graphs=False,
        config=config,
    )

    assert result.ok
    assert result.configuration == "n4"
    assert result.note == "cuda_graphs=off"
    assert Stitcher.instance.kwargs["num_levels"] == 6
    assert Stitcher.instance.kwargs["backend"] == "triton"
    # No mode named: the stitcher reads the level count the way it always has.
    assert Stitcher.instance.kwargs["blend_mode"] is None
    assert result.blend_mode == "auto"
    assert Stitcher.instance.calls == [["input-0", "input-1", "input-2", "input-3"]] * 3

    result = benchmark.benchmark_python(
        tmp_path,
        (16, 8),
        0,
        SimpleNamespace(type="cpu"),
        iterations=2,
        warmup=1,
        enable_cuda_graphs=False,
        config=config,
        blend_mode="alpha",
    )
    assert result.ok
    assert Stitcher.instance.kwargs["blend_mode"] == "alpha"
    assert result.blend_mode == "alpha"

    # The note says what the stitcher did, not what it was asked for: a capture that fails
    # leaves it running every frame eagerly, and that frame rate is not the graph's.
    notes = []
    for captured in (True, False):
        monkeypatch.setattr(Stitcher, "cuda_graph_captured", captured)
        result = benchmark.benchmark_python(
            tmp_path,
            (16, 8),
            6,
            SimpleNamespace(type="cpu"),
            iterations=2,
            warmup=1,
            enable_cuda_graphs=True,
            config=config,
        )
        assert result.ok and Stitcher.instance.kwargs["enable_cuda_graphs"] is True
        notes.append(result.note)
    assert notes == ["cuda_graphs=on", benchmark.NO_CUDA_GRAPH]

    # A frame that raises is a failed point. Its reason is the first line of what was raised.
    def out_of_memory(self, inputs):
        raise RuntimeError(
            "CUDA error: out of memory\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1\n"
        )

    monkeypatch.setattr(Stitcher, "process", out_of_memory)
    result = benchmark.benchmark_python(
        tmp_path,
        (16, 8),
        6,
        SimpleNamespace(type="cpu"),
        iterations=2,
        warmup=1,
        enable_cuda_graphs=False,
        config=config,
    )
    assert (result.ok, result.fps) == (False, None)
    assert result.reason == "RuntimeError: CUDA error: out of memory"
    assert result.note.rstrip().endswith("CUDA_LAUNCH_BLOCKING=1")

    monkeypatch.setattr(benchmark, "triton_available", lambda: False)
    result = benchmark.benchmark_python(
        tmp_path,
        (16, 8),
        6,
        SimpleNamespace(type="cpu"),
        iterations=2,
        warmup=1,
        enable_cuda_graphs=False,
        config=config,
    )
    assert (result.ok, result.reason) == (False, "Triton not installed")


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
