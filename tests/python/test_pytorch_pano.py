from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
import torch
import tifffile

import cupano.pano
from cupano import (
    CanvasInfo,
    ControlMasks,
    ControlMasksN,
    CudaStitchPano,
    CudaStitchPanoN,
    SpatialTiff,
)
from cupano.canvas import CanvasManager
from cupano.geometry import Rect
from cupano.pano import hard_baseline_covers_soft_owners_outside_write
from cupano.ops import compute_laplacian
from cupano.masks import _read_tiff_shape, _tag_to_float

_MIN_TEST_FREE_BYTES = 1 << 30


def _has_enough_cuda_memory(min_free_bytes: int = _MIN_TEST_FREE_BYTES) -> bool:
    if not torch.cuda.is_available():
        return False
    free_bytes, _ = torch.cuda.mem_get_info()
    return free_bytes >= min_free_bytes


def identity_map_x(width: int, height: int) -> np.ndarray:
    return np.tile(np.arange(width, dtype=np.uint16), (height, 1))


def identity_map_y(width: int, height: int) -> np.ndarray:
    return np.tile(np.arange(height, dtype=np.uint16)[:, None], (1, width))


def constant_image(
    width: int,
    height: int,
    rgba: tuple[float, float, float, float],
    device: torch.device,
) -> torch.Tensor:
    image = torch.zeros((1, height, width, 4), dtype=torch.float32, device=device)
    image[..., 0] = rgba[0]
    image[..., 1] = rgba[1]
    image[..., 2] = rgba[2]
    image[..., 3] = rgba[3]
    return image


def patterned_image(
    width: int, height: int, idx: int, device: torch.device
) -> torch.Tensor:
    ys = torch.arange(height, dtype=torch.float32, device=device).view(1, height, 1, 1)
    xs = torch.arange(width, dtype=torch.float32, device=device).view(1, 1, width, 1)
    base = float(idx * 50)
    image = torch.zeros((1, height, width, 4), dtype=torch.float32, device=device)
    image[..., 0] = base + (xs[..., 0] % 17)
    image[..., 1] = base + (ys[..., 0] % 19)
    image[..., 2] = base + ((xs[..., 0] + ys[..., 0]) % 23)
    image[..., 3] = 255.0
    return image


def make_two_masks(width: int, height: int, seam: np.ndarray, x2: int) -> ControlMasks:
    masks = ControlMasks()
    masks.img1_col = identity_map_x(width, height)
    masks.img1_row = identity_map_y(width, height)
    masks.img2_col = identity_map_x(width, height)
    masks.img2_row = identity_map_y(width, height)
    masks.whole_seam_mask_image = seam
    masks.positions = [SpatialTiff(0.0, 0.0), SpatialTiff(float(x2), 0.0)]
    assert masks.is_valid()
    return masks


def make_n_masks(
    sizes: list[tuple[int, int]],
    positions: list[tuple[int, int]],
    seam_index: np.ndarray,
) -> ControlMasksN:
    masks = ControlMasksN()
    masks.img_col = [identity_map_x(w, h) for w, h in sizes]
    masks.img_row = [identity_map_y(w, h) for w, h in sizes]
    masks.positions = [SpatialTiff(float(x), float(y)) for x, y in positions]
    masks.whole_seam_mask_indexed = seam_index.astype(np.uint8)
    assert masks.is_valid()
    return masks


def assert_tensor_equal(a: torch.Tensor, b: torch.Tensor, tol: float = 0.0) -> None:
    if tol == 0.0:
        assert torch.equal(a, b), (a - b).abs().max().item()
    else:
        assert torch.allclose(a, b, atol=tol, rtol=0.0), (a - b).abs().max().item()


def read_level_0_size(metadata_path) -> tuple[int, int]:
    for line in metadata_path.read_text().splitlines():
        if line.startswith("level_0="):
            dims = line.split("=", 1)[1]
            width, height = dims.split("x", 1)
            return int(width), int(height)
    raise AssertionError(f"Missing level_0 entry in {metadata_path}")


def write_position_tiff(path, width: int, height: int, xpos: int, ypos: int) -> None:
    tifffile.imwrite(
        path,
        np.zeros((height, width), dtype=np.uint8),
        resolution=(1.0, 1.0),
        extratags=[
            (286, 5, 1, (xpos, 1), False),
            (287, 5, 1, (ypos, 1), False),
        ],
    )


def write_rgba_position_tiff(path, width: int, height: int, xpos: int, ypos: int) -> None:
    tifffile.imwrite(
        path,
        np.zeros((height, width, 4), dtype=np.uint8),
        resolution=(1.0, 1.0),
        extratags=[
            (286, 5, 1, (xpos, 1), False),
            (287, 5, 1, (ypos, 1), False),
        ],
    )


def write_bad_position_tiff(path, width: int, height: int) -> None:
    tifffile.imwrite(path, np.zeros((height, width), dtype=np.uint8))


def write_identity_mapping_set(directory, index: int, width: int, height: int, xpos: int) -> None:
    write_position_tiff(directory / f"mapping_{index:04d}.tif", width, height, xpos, 0)
    tifffile.imwrite(directory / f"mapping_{index:04d}_x.tif", identity_map_x(width, height))
    tifffile.imwrite(directory / f"mapping_{index:04d}_y.tif", identity_map_y(width, height))


@pytest.fixture(scope="module")
def device() -> torch.device:
    return torch.device("cuda" if _has_enough_cuda_memory() else "cpu")


def test_cuda_pano_hard_seam_matches_expected_selection(device: torch.device) -> None:
    width = 256
    height = 32
    x2 = 128
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, :192] = 1
    masks = make_two_masks(width, height, seam, x2)

    image1 = constant_image(width, height, (10.0, 20.0, 30.0, 255.0), device)
    image2 = constant_image(width, height, (100.0, 110.0, 120.0, 255.0), device)
    pano = CudaStitchPano(1, 0, masks, quiet=True)
    out = pano.process(image1, image2)

    expected = torch.zeros(
        (1, height, canvas_width, 4), dtype=torch.float32, device=device
    )
    expected[:, :, :192, :] = image1[:, :, :192, :]
    expected[:, :, 192:, :] = image2[:, :, 64:, :]
    assert_tensor_equal(out, expected)


def test_stitchers_say_whether_a_cuda_graph_was_captured(device: torch.device) -> None:
    width = 48
    height = 24
    seam = np.zeros((height, width), dtype=np.uint8)
    seam[:, 24:] = 1
    image = constant_image(width, height, (10.0, 20.0, 30.0, 255.0), device)
    two = make_two_masks(width, height, seam, 0)
    several = make_n_masks([(width, height)] * 2, [(0, 0)] * 2, seam)

    for graphs in (True, False):
        pano = CudaStitchPano(1, 0, two, quiet=True, enable_cuda_graphs=graphs)
        pano_n = CudaStitchPanoN(1, 0, several, quiet=True, enable_cuda_graphs=graphs)
        # Nothing is captured before the first frame, and never without CUDA or when turned
        # off. Whether a capture that was tried succeeded is the installation's affair, and
        # the stitcher says which it was: it has a graph, or has given up on having one.
        assert not pano.cuda_graph_captured and not pano_n.cuda_graph_captured
        pano.process(image, image)
        pano_n.process([image, image])
        if graphs and cupano.pano._cuda_graphs_supported(device):
            assert pano.cuda_graph_captured is not pano._graph_disabled
            assert pano_n.cuda_graph_captured is not pano_n._graph_disabled
        else:
            assert not pano.cuda_graph_captured and not pano_n.cuda_graph_captured


@pytest.mark.parametrize("captures", (True, False))
def test_stitchers_tell_a_capture_from_one_that_failed(monkeypatch, captures: bool) -> None:
    # Both outcomes on any machine: the device is said to have CUDA graphs, and the capture
    # either fails, as torch's does for some blends, or hands back a graph that replays by
    # running the frame.
    cpu = torch.device("cpu")
    width = 48
    height = 24
    seam = np.zeros((height, width), dtype=np.uint8)
    seam[:, 24:] = 1
    left = constant_image(width, height, (10.0, 20.0, 30.0, 255.0), cpu)
    right = constant_image(width, height, (100.0, 110.0, 120.0, 255.0), cpu)
    two = make_two_masks(width, height, seam, 0)
    several = make_n_masks([(width, height)] * 2, [(0, 0)] * 2, seam)
    eager = CudaStitchPano(1, 0, two, quiet=True, enable_cuda_graphs=False)
    eager_n = CudaStitchPanoN(1, 0, several, quiet=True, enable_cuda_graphs=False)
    expected = eager.process(left, right)
    expected_n = eager_n.process([left, right])
    # The frame is a stitch of both inputs, so one that comes back equal to it was run.
    assert not torch.equal(expected, left) and not torch.equal(expected, right)

    def capture(stitcher, key, inputs: list[torch.Tensor], run) -> cupano.pano._GraphState:
        if not captures:
            raise RuntimeError("CUDA error: operation failed due to a previous error")
        statics = [torch.empty_like(image) for image in inputs]
        size = (1, stitcher.canvas_height(), stitcher.canvas_width(), inputs[0].shape[-1])
        output = torch.empty(size, dtype=inputs[0].dtype)
        graph = SimpleNamespace(replay=lambda: run(statics, output))
        return cupano.pano._GraphState(key, graph, statics, output)

    monkeypatch.setattr(cupano.pano, "_cuda_graphs_supported", lambda device: True)
    monkeypatch.setattr(
        CudaStitchPano,
        "_capture_graph",
        lambda self, first, second: capture(
            self,
            self._graph_key(first, second),
            [first, second],
            lambda statics, output: self._process_impl(*statics, output),
        ),
    )
    monkeypatch.setattr(
        CudaStitchPanoN,
        "_capture_graph",
        lambda self, inputs: capture(self, self._graph_key(inputs), inputs, self._process_impl),
    )

    pano = CudaStitchPano(1, 0, two, quiet=True, enable_cuda_graphs=True)
    pano_n = CudaStitchPanoN(1, 0, several, quiet=True, enable_cuda_graphs=True)
    assert not pano.cuda_graph_captured and not pano_n.cuda_graph_captured
    # Twice: the first frame captures or gives up, the second replays or runs as the first.
    for _ in range(2):
        assert_tensor_equal(pano.process(left, right), expected)
        assert_tensor_equal(pano_n.process([left, right]), expected_n)
        assert pano.cuda_graph_captured is captures and pano_n.cuda_graph_captured is captures
        # A capture that failed is not tried again, and the frame is run without a graph.
        assert pano._graph_disabled is not captures and pano_n._graph_disabled is not captures


def test_cuda_pano_soft_seam_single_level_matches_binary_mask(
    device: torch.device,
) -> None:
    width = 256
    height = 32
    x2 = 128
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, :192] = 1
    masks = make_two_masks(width, height, seam, x2)

    image1 = constant_image(width, height, (10.0, 20.0, 30.0, 255.0), device)
    image2 = constant_image(width, height, (100.0, 110.0, 120.0, 255.0), device)
    pano = CudaStitchPano(1, 1, masks, quiet=True)
    out = pano.process(image1, image2)

    expected = torch.zeros(
        (1, height, canvas_width, 4), dtype=torch.float32, device=device
    )
    expected[:, :, :192, :] = image1[:, :, :192, :]
    expected[:, :, 192:, :] = image2[:, :, 64:, :]
    assert_tensor_equal(out, expected, tol=1e-5)


@pytest.mark.parametrize("reversed_order", [False, True])
def test_cuda_pano_no_overlap_falls_back_to_full_canvas_blend(
    device: torch.device, reversed_order: bool
) -> None:
    width = 64
    height = 16
    x1 = width if reversed_order else 0
    x2 = 0 if reversed_order else width
    canvas_width = width * 2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, x1 : x1 + width] = 1
    masks = make_two_masks(width, height, seam, x2)
    masks.positions[0] = SpatialTiff(float(x1), 0.0)

    image1 = patterned_image(width, height, 0, device)
    image2 = patterned_image(width, height, 1, device)
    pano_hard = CudaStitchPano(1, 0, masks, quiet=True)
    pano_full = CudaStitchPano(
        1,
        2,
        masks,
        quiet=True,
        minimize_blend=False,
        enable_cuda_graphs=False,
    )
    pano_requested_mini = CudaStitchPano(
        1,
        2,
        masks,
        quiet=True,
        minimize_blend=True,
        enable_cuda_graphs=False,
    )

    assert pano_hard.status.ok()
    assert pano_full.status.ok()
    assert pano_requested_mini.status.ok()
    assert not pano_requested_mini._minimize_blend
    assert not pano_requested_mini._canvas_manager.minimize_blend

    hard_out = pano_hard.process(image1, image2)
    full_out = pano_full.process(image1, image2)
    requested_mini_out = pano_requested_mini.process(image1, image2)
    expected_hard = torch.zeros(
        (1, height, canvas_width, 4), dtype=torch.float32, device=device
    )
    expected_hard[:, :, x1 : x1 + width, :] = image1
    expected_hard[:, :, x2 : x2 + width, :] = image2
    assert_tensor_equal(hard_out, expected_hard)
    assert_tensor_equal(requested_mini_out, full_out, tol=1e-5)


def test_canvas_manager_minimize_blend_falls_back_for_reversed_layout() -> None:
    manager = CanvasManager(
        CanvasInfo(width=12, height=4, positions=[(4, 0), (0, 0)]),
        minimize_blend=True,
    )

    manager.updateMinimizeBlend((8, 4), (8, 4))

    assert not manager.minimize_blend
    mask = np.zeros((4, 12), dtype=np.uint8)
    assert manager.convertMaskMat(mask).shape == mask.shape


def test_cuda_pano_max_output_width_does_not_mutate_input_masks(device: torch.device) -> None:
    width = 64
    height = 16
    x2 = 32
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, :48] = 1
    masks = make_two_masks(width, height, seam, x2)

    pano = CudaStitchPano(1, 0, masks, quiet=True, max_output_width=48)

    assert pano.canvas_width() == 48
    assert masks.canvas_width() == canvas_width
    assert masks.canvas_height() == height


def test_cuda_pano_legacy_positional_max_output_width(device: torch.device) -> None:
    width = 64
    height = 16
    x2 = 32
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, :48] = 1
    masks = make_two_masks(width, height, seam, x2)

    pano = CudaStitchPano(1, 0, masks, True, True, 48)

    assert pano.status.ok()
    assert pano.canvas_width() == 48


def test_cuda_pano_max_output_width_rejects_collapsed_seam_class(device: torch.device) -> None:
    height = 4
    seam = np.zeros((height, 80), dtype=np.uint8)
    seam[:, 40:] = 1
    masks = make_two_masks(40, height, seam, 40)

    pano = CudaStitchPano(1, 0, masks, quiet=True, max_output_width=1)

    assert not pano.status.ok()


def test_cuda_pano_minimize_blend_changes_workspace_size(
    device: torch.device, tmp_path
) -> None:
    width = 384
    height = 64
    x2 = 192
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, : (canvas_width // 2)] = 1
    masks = make_two_masks(width, height, seam, x2)

    image1 = patterned_image(width, height, 0, device)
    image2 = patterned_image(width, height, 1, device)

    pano_full = CudaStitchPano(
        1, 4, masks, quiet=True, minimize_blend=False, enable_cuda_graphs=False
    )
    pano_mini = CudaStitchPano(
        1, 4, masks, quiet=True, minimize_blend=True, enable_cuda_graphs=False
    )

    out_full = pano_full.process(image1, image2)
    out_mini = pano_mini.process(image1, image2)
    assert_tensor_equal(out_full, out_mini, tol=1e-5)

    full_dir = tmp_path / "full"
    mini_dir = tmp_path / "mini"
    pano_full.dump_soft_blend_pyramid(full_dir)
    pano_mini.dump_soft_blend_pyramid(mini_dir)

    full_w, full_h = read_level_0_size(full_dir / "metadata.txt")
    mini_w, mini_h = read_level_0_size(mini_dir / "metadata.txt")
    assert (full_w, full_h) == (canvas_width, height)
    assert (mini_h) == height
    assert mini_w < full_w


def test_compute_laplacian_renormalizes_fractional_alpha_weights_cpu() -> None:
    high = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    low = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
    low[:, 1, 1, :] = torch.tensor([100.0, 110.0, 120.0, 255.0])

    lap = compute_laplacian(high, low, backend="auto")
    assert_tensor_equal(
        lap[0, 1, 1, :3], torch.tensor([-100.0, -110.0, -120.0]), tol=1e-5
    )
    assert lap[0, 1, 1, 3].item() == 0.0


def test_cuda_pano_n_minimize_blend_matches_full_blend(device: torch.device) -> None:
    width = 64
    height = 64
    seam = np.zeros((height, width), dtype=np.uint8)
    seam[:, width // 2 :] = 1
    masks = make_n_masks([(width, height), (width, height)], [(0, 0), (0, 0)], seam)
    images = [
        patterned_image(width, height, 0, device),
        patterned_image(width, height, 1, device),
    ]

    pano_full = CudaStitchPanoN(1, 4, masks, quiet=True, minimize_blend=False)
    pano_mini = CudaStitchPanoN(1, 4, masks, quiet=True, minimize_blend=True)
    out_full = pano_full.process(images)
    out_mini = pano_mini.process(images)

    assert_tensor_equal(out_full, out_mini, tol=1e-5)


def test_cuda_pano_n_hard_seam_selects_indexed_image(device: torch.device) -> None:
    width = 48
    height = 24
    seam = np.zeros((height, width), dtype=np.uint8)
    seam[:, 16:32] = 1
    seam[:, 32:] = 2
    masks = make_n_masks(
        [(width, height), (width, height), (width, height)],
        [(0, 0), (0, 0), (0, 0)],
        seam,
    )
    images = [
        constant_image(width, height, (10.0, 0.0, 0.0, 255.0), device),
        constant_image(width, height, (0.0, 20.0, 0.0, 255.0), device),
        constant_image(width, height, (0.0, 0.0, 30.0, 255.0), device),
    ]

    pano = CudaStitchPanoN(1, 0, masks, quiet=True)
    out = pano.process(images)
    expected = torch.zeros((1, height, width, 4), dtype=torch.float32, device=device)
    expected[:, :, :16, :] = images[0][:, :, :16, :]
    expected[:, :, 16:32, :] = images[1][:, :, 16:32, :]
    expected[:, :, 32:, :] = images[2][:, :, 32:, :]
    assert_tensor_equal(out, expected)


def test_cuda_pano_n_max_output_width_does_not_mutate_input_masks(device: torch.device) -> None:
    width = 48
    height = 24
    seam = np.zeros((height, 120), dtype=np.uint8)
    seam[:, 40:80] = 1
    seam[:, 80:] = 2
    masks = make_n_masks(
        [(width, height), (width, height), (width, height)],
        [(0, 0), (36, 0), (72, 0)],
        seam,
    )

    pano = CudaStitchPanoN(1, 0, masks, quiet=True, max_output_width=60)

    assert pano.canvas_width() == 60
    assert masks.canvas_width() == 120
    assert masks.canvas_height() == height


@pytest.mark.parametrize("camera", [0, 1])
def test_python_loaders_accept_crop_with_one_contributing_camera(tmp_path, camera) -> None:
    for i, xpos in enumerate((0, 8)):
        write_identity_mapping_set(tmp_path, i, 8, 4, xpos)
        if i != camera:
            unmapped = np.full((4, 8), 65535, dtype=np.uint16)
            for axis in ("x", "y"):
                tifffile.imwrite(tmp_path / f"mapping_{i:04d}_{axis}.tif", unmapped)
    seam = np.full((4, 16), 255, dtype=np.uint8)
    Image.fromarray(seam).save(tmp_path / "seam_file.png")
    two = ControlMasks()
    assert two.load(str(tmp_path))
    assert two.scale_to_max_output_width(8)
    assert np.all(two.whole_seam_mask_image == 1 - camera)
    indexed = ControlMasksN()
    assert indexed.load(str(tmp_path), 2)
    assert indexed.scale_to_max_output_width(8)
    assert np.all(indexed.whole_seam_mask_indexed == camera)

    palette_seam = Image.new("P", (16, 4), 1)
    palette_seam.putpalette([0, 0, 0, 255, 255, 255])
    palette_seam.save(tmp_path / "seam_file.png")
    assert two.load(str(tmp_path))
    assert np.all(two.whole_seam_mask_image == 1 - camera)

    palette_seam.putpalette([0] * 768)
    palette_seam.paste(255, (0, 0, 16, 4))
    palette_seam.save(tmp_path / "seam_file.png")
    assert not two.load(str(tmp_path))
    assert not indexed.load(str(tmp_path), 2)

    wide_seam = np.ones((4, 16), dtype=np.uint16)
    wide_seam[0, :2] = [2, 3]
    Image.fromarray(wide_seam).save(tmp_path / "seam_file.png")
    assert not two.load(str(tmp_path))
    assert not indexed.load(str(tmp_path), 2)

    seam[0, :2] = [0, 1]
    Image.fromarray(seam).save(tmp_path / "seam_file.png")
    assert not two.load(str(tmp_path))
    assert not indexed.load(str(tmp_path), 2)



def test_failed_single_camera_mask_load_leaves_no_usable_state(tmp_path) -> None:
    for i, xpos in enumerate((0, 8)):
        write_identity_mapping_set(tmp_path, i, 8, 4, xpos)
    unmapped = np.full((4, 8), 65535, dtype=np.uint16)
    for axis in ("x", "y"):
        tifffile.imwrite(tmp_path / f"mapping_0000_{axis}.tif", unmapped)

    seam_path = tmp_path / "seam_file.png"
    Image.new("L", (16, 4), 1).save(seam_path)
    assert not ControlMasksN(str(tmp_path), 2).is_valid()
    pair = ControlMasks(str(tmp_path))
    assert not pair.is_valid()
    assert not pair.positions and pair.img1_col.size == 0

    Image.new("L", (16, 4), 0).save(seam_path, format="TIFF")
    assert not ControlMasks(str(tmp_path)).is_valid()
    assert not ControlMasksN(str(tmp_path), 2).is_valid()

    Image.new("L", (16, 4), 255).save(seam_path)
    masks = ControlMasksN(str(tmp_path), 2)
    assert masks.is_valid()
    assert not masks.load(str(tmp_path), 257)
    assert not masks.is_valid()
    assert not masks.img_col and not masks.positions

    seam = np.zeros((4, 120), dtype=np.uint8)
    seam[:, 59:60] = 1
    seam[:, 60:] = 2
    three = make_n_masks([(40, 4)] * 3, [(0, 0), (40, 0), (80, 0)], seam)
    assert three.is_valid()
    assert not three.scale_to_max_output_width(2)
    assert not three.img_col and not three.positions


def test_python_loaders_return_false_for_missing_mapping_metadata(tmp_path) -> None:
    assert not ControlMasks().load(str(tmp_path), max_output_width=48)
    assert not ControlMasksN().load(str(tmp_path), 3, max_output_width=48)


def test_python_loaders_return_false_for_corrupt_mapping_metadata(tmp_path) -> None:
    for i, xpos in enumerate((0, 8, 16)):
        write_identity_mapping_set(tmp_path, i, 8, 4, xpos)
        write_bad_position_tiff(tmp_path / f"mapping_{i:04d}.tif", 8, 4)

    assert not ControlMasks().load(str(tmp_path))
    assert not ControlMasksN().load(str(tmp_path), 3)


def test_python_loaders_reject_mismatched_y_remap_metadata(tmp_path) -> None:
    for i, xpos in enumerate((0, 8, 16)):
        write_identity_mapping_set(tmp_path, i, 8, 4, xpos)
    tifffile.imwrite(tmp_path / "mapping_0001_y.tif", identity_map_y(80, 40))

    assert not ControlMasks().load(str(tmp_path), max_output_width=16)
    assert not ControlMasksN().load(str(tmp_path), 3, max_output_width=24)


def test_python_loaders_reject_non_uint16_remaps(tmp_path) -> None:
    for i, xpos in enumerate((0, 8, 16)):
        write_identity_mapping_set(tmp_path, i, 8, 4, xpos)
    tifffile.imwrite(tmp_path / "mapping_0000_x.tif", np.zeros((4, 8), dtype=np.uint8))

    assert not ControlMasks().load(str(tmp_path))
    assert not ControlMasksN().load(str(tmp_path), 3)


def test_python_rejects_invalid_tiff_rational_and_oversized_remap(tmp_path) -> None:
    with pytest.raises(ValueError):
        _tag_to_float((1, 0))
    path = tmp_path / "oversized_remap.tif"
    tifffile.imwrite(
        path,
        data=None,
        shape=(32769, 1),
        dtype=np.uint16,
    )
    with pytest.raises(ValueError):
        _read_tiff_shape(path)


def test_python_loaders_reject_placement_remap_dimension_mismatch(tmp_path) -> None:
    for i, xpos in enumerate((0, 8, 16)):
        write_identity_mapping_set(tmp_path, i, 8, 4, xpos)
    write_position_tiff(tmp_path / "mapping_0001.tif", 16, 4, 8, 0)

    assert not ControlMasks().load(str(tmp_path))
    assert not ControlMasksN().load(str(tmp_path), 3)


def test_python_loaders_accept_rgba_placement_tiffs(tmp_path) -> None:
    two_dir = tmp_path / "two"
    two_dir.mkdir()
    for i, xpos in enumerate((0, 8)):
        write_identity_mapping_set(two_dir, i, 8, 4, xpos)
        write_rgba_position_tiff(two_dir / f"mapping_{i:04d}.tif", 8, 4, xpos, 0)
    two_seam = np.zeros((4, 16), dtype=np.uint8)
    two_seam[:, 8:] = 255
    tifffile.imwrite(two_dir / "seam_file.png", two_seam)

    assert ControlMasks().load(str(two_dir))

    n_dir = tmp_path / "n"
    n_dir.mkdir()
    for i, xpos in enumerate((0, 8, 16)):
        write_identity_mapping_set(n_dir, i, 8, 4, xpos)
        write_rgba_position_tiff(n_dir / f"mapping_{i:04d}.tif", 8, 4, xpos, 0)
    seam = np.zeros((4, 24), dtype=np.uint8)
    seam[:, 8:16] = 1
    seam[:, 16:] = 2
    tifffile.imwrite(n_dir / "seam_file.png", seam)

    assert ControlMasksN().load(str(n_dir), 3)


def test_python_loaders_return_false_for_missing_seam(tmp_path) -> None:
    for i, xpos in enumerate((0, 8, 16)):
        write_identity_mapping_set(tmp_path, i, 8, 4, xpos)

    two = ControlMasks()
    assert not two.load(str(tmp_path), max_output_width=12)
    assert not two.is_valid()

    many = ControlMasksN()
    assert not many.load(str(tmp_path), 3, max_output_width=12)
    assert not many.is_valid()


def test_python_two_image_loader_rejects_collapsed_capped_seam(tmp_path) -> None:
    for i, xpos in enumerate((0, 40)):
        write_identity_mapping_set(tmp_path, i, 40, 4, xpos)
    seam = np.zeros((4, 80), dtype=np.uint8)
    seam[:, 40:] = 255
    tifffile.imwrite(tmp_path / "seam_file.png", seam)

    masks = ControlMasks()
    assert not masks.load(str(tmp_path), max_output_width=1)
    assert not masks.is_valid()


def test_cuda_pano_n_max_output_width_rejects_collapsed_seam_class(device: torch.device) -> None:
    height = 4
    seam = np.zeros((height, 120), dtype=np.uint8)
    seam[:, 40:80] = 1
    seam[:, 80:] = 2
    masks = make_n_masks(
        [(40, height), (40, height), (40, height)],
        [(0, 0), (40, 0), (80, 0)],
        seam,
    )

    pano = CudaStitchPanoN(1, 0, masks, quiet=True, max_output_width=2)

    assert not pano.status.ok()


def test_cuda_pano_alpha_zero_feather_matches_hard_seam(device: torch.device) -> None:
    """A zero-width feather must reproduce the hard seam exactly."""
    width, height, x2 = 256, 32, 128
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, :192] = 1
    masks = make_two_masks(width, height, seam, x2)

    image1 = constant_image(width, height, (10.0, 20.0, 30.0, 255.0), device)
    image2 = constant_image(width, height, (100.0, 110.0, 120.0, 255.0), device)

    hard = CudaStitchPano(1, 0, masks, quiet=True).process(image1, image2)
    alpha = CudaStitchPano(
        1, 0, masks, quiet=True, blend_mode="alpha", feather_fraction=0.0
    ).process(image1, image2)
    assert_tensor_equal(alpha, hard, tol=0.0)


def test_cuda_pano_alpha_preserves_constant_input(device: torch.device) -> None:
    """A convex combination of identical inputs must return that input untouched."""
    width, height, x2 = 256, 32, 128
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, :192] = 1
    masks = make_two_masks(width, height, seam, x2)

    colour = (40.0, 90.0, 170.0, 255.0)
    image1 = constant_image(width, height, colour, device)
    image2 = constant_image(width, height, colour, device)

    pano = CudaStitchPano(1, 0, masks, quiet=True, blend_mode="alpha", feather_fraction=0.1)
    out = pano.process(image1, image2)
    covered = out[..., 3] > 0
    for channel in range(3):
        values = out[..., channel][covered]
        assert torch.allclose(values, torch.full_like(values, colour[channel]), atol=1e-3)


def test_cuda_pano_alpha_crossfades_only_near_the_seam(device: torch.device) -> None:
    width, height, x2 = 256, 32, 128
    canvas_width = width + x2
    seam = np.zeros((height, canvas_width), dtype=np.uint8)
    seam[:, :192] = 1
    masks = make_two_masks(width, height, seam, x2)

    image1 = constant_image(width, height, (10.0, 20.0, 30.0, 255.0), device)
    image2 = constant_image(width, height, (100.0, 110.0, 120.0, 255.0), device)

    hard = CudaStitchPano(1, 0, masks, quiet=True).process(image1, image2)
    pano = CudaStitchPano(1, 0, masks, quiet=True, blend_mode="alpha", feather_fraction=0.1)
    alpha = pano.process(image1, image2)

    differing = (alpha[..., 0] - hard[..., 0]).abs() > 1e-3
    assert differing.any(), "alpha mode produced no crossfade at all"
    assert int(differing.sum()) < differing.numel() // 2
    assert pano.feather_radius_px > 0.0
    assert pano.blend_mode == "alpha"


def _alpha_strip_masks_n(width: int, height: int, n: int, stride: int) -> ControlMasksN:
    canvas_width = width + stride * (n - 1)
    seam = np.minimum(n - 1, np.arange(canvas_width) * n // canvas_width).astype(np.uint8)
    seam = np.repeat(seam[None], height, axis=0)
    return make_n_masks(
        [(width, height)] * n, [(stride * i, 0) for i in range(n)], seam
    )


def test_cuda_pano_n_alpha_zero_feather_matches_hard_seam(device: torch.device) -> None:
    """A zero-width feather must reproduce the hard seam exactly on the N-camera path too."""
    width, height, n, stride = 97, 35, 3, 32
    masks = _alpha_strip_masks_n(width, height, n, stride)
    images = [
        constant_image(width, height, (10.0 * i, 20.0 + i, 30.0, 255.0), device) for i in range(n)
    ]

    hard = CudaStitchPanoN(1, 0, masks, quiet=True).process(images)
    alpha = CudaStitchPanoN(
        1, 0, masks, quiet=True, blend_mode="alpha", feather_fraction=0.0
    ).process(images)
    assert_tensor_equal(alpha, hard, tol=0.0)


def test_cuda_pano_n_alpha_preserves_constant_input(device: torch.device) -> None:
    """A convex combination of identical inputs must return that input. On float4 the kernel
    normalizes unconditionally and drops zero-alpha contributors, so this cannot fail on the
    weights not summing to one or on black leaking in; both are pinned in test_feather.py. What
    it pins is that the mask reaches the kernel with the right layout."""
    width, height, n, stride = 97, 35, 3, 32
    masks = _alpha_strip_masks_n(width, height, n, stride)
    colour = (40.0, 90.0, 170.0, 255.0)
    images = [constant_image(width, height, colour, device) for _ in range(n)]

    pano = CudaStitchPanoN(1, 0, masks, quiet=True, blend_mode="alpha", feather_fraction=0.15)
    out = pano.process(images)
    covered = out[..., 3] > 0
    for channel in range(3):
        values = out[..., channel][covered]
        assert torch.allclose(values, torch.full_like(values, colour[channel]), atol=1e-3)
    assert pano.blend_mode == "alpha"
    assert pano.feather_radius_px > 0.0


def test_cuda_pano_n_alpha_minimize_blend_matches_full_blend(device: torch.device) -> None:
    """The N-camera minimize path pads the ROI for the feather; both routes must agree."""
    width, height, n, stride = 2000, 200, 3, 700
    masks = _alpha_strip_masks_n(width, height, n, stride)
    images = [
        constant_image(width, height, (12.0 * i, 34.0, 56.0 + i, 255.0), device) for i in range(n)
    ]

    full = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.1
    ).process(images)
    mini = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=True, blend_mode="alpha", feather_fraction=0.1
    ).process(images)
    assert_tensor_equal(mini, full, tol=1e-4)


def test_cuda_pano_n_alpha_minimize_blend_matches_full_blend_when_capped(device: torch.device) -> None:
    """The uncapped fixture above cannot tell the ROI pad apart from the seam maximum, because
    there the two are equal. With a 100 px overlap the cap bites and they differ by 3x."""
    width, height, n, stride = 2000, 200, 3, 1900
    masks = _alpha_strip_masks_n(width, height, n, stride)
    images = [
        constant_image(width, height, (12.0 * i, 34.0, 56.0 + i, 255.0), device) for i in range(n)
    ]

    full = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.1
    ).process(images)
    mini = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=True, blend_mode="alpha", feather_fraction=0.1
    ).process(images)
    assert_tensor_equal(mini, full, tol=1e-4)


def test_cuda_pano_n_alpha_minimize_blend_when_the_seam_is_pinched_but_the_band_is_not(
    device: torch.device,
) -> None:
    """The seam maximum is not an upper bound on where the band reaches. Where the cap pinches
    every seam pixel but coverage deepens away from it, the local radius grows too, so the ROI has
    to be padded from the request. Canvas height matters: at 200 rows the coverage distance
    saturates near 100 px and the cap pins the radius below overlap_padding whatever the fraction
    is, so the pad never decides anything."""
    height, canvas_width, seam_x, seam_w = 900, 1200, 600, 5
    seam = np.zeros((height, canvas_width), np.uint8)
    seam[:, seam_x : seam_x + seam_w] = 1
    masks = make_n_masks([(canvas_width, height), (605, height)], [(0, 0), (595, 0)], seam)
    images = [
        constant_image(canvas_width, height, (20.0, 40.0, 60.0, 255.0), device),
        constant_image(605, height, (200.0, 160.0, 120.0, 255.0), device),
    ]

    # narrowest = 605, so 0.9 asks for 544.5 and max_px clamps it to 512 against a 22 px seam.
    full = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.9
    ).process(images)
    mini = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=True, blend_mode="alpha", feather_fraction=0.9
    ).process(images)
    assert_tensor_equal(mini, full, tol=1e-4)


def test_negative_level_count_is_a_status_not_a_raise(device: torch.device) -> None:
    """BlendSettings::Validate rejects a negative count; the Python side used to build a soft
    stitcher that then ran max(1, num_levels) levels. Reported the way its two sibling
    validations are, so a caller checking status.ok() sees it."""
    width, height = 64, 32
    seam = np.repeat((np.arange(width) >= 32).astype(np.uint8)[None], height, axis=0)
    two = CudaStitchPano(1, -3, make_two_masks(width, height, seam, 0), quiet=True)
    assert not two.status.ok()
    assert "negative" in two.status.message

    masks_n = _alpha_strip_masks_n(64, 32, 2, 32)
    n_camera = CudaStitchPanoN(1, -3, masks_n, quiet=True)
    assert not n_camera.status.ok()
    assert "negative" in n_camera.status.message

    # Zero and positive counts keep their meaning.
    assert CudaStitchPanoN(1, 0, masks_n, quiet=True).blend_mode == "hard"
    assert CudaStitchPanoN(1, 4, masks_n, quiet=True).blend_mode == "laplacian"

    # Naming laplacian explicitly with no levels is what BlendSettings::Laplacian(0) rejects.
    zero_levels = CudaStitchPanoN(1, 0, masks_n, quiet=True, blend_mode="laplacian")
    assert not zero_levels.status.ok()
    assert "at least one pyramid level" in zero_levels.status.message

    # Alpha carries no level count, so the check must not fire there.
    assert CudaStitchPanoN(1, 0, masks_n, quiet=True, blend_mode="alpha").status.ok()

    # ControlMasks (two-image) does not range-check the seam, so a stray label reaches
    # build_weights. It must come back as a status, not as an exception out of the constructor.
    stray = make_two_masks(width, height, np.full((height, width), 2, np.uint8), 0)
    broken = CudaStitchPano(1, 0, stray, quiet=True, blend_mode="alpha", feather_fraction=0.1)
    assert not broken.status.ok()
    assert "label" in broken.status.message


def test_guard_rejects_a_write_roi_that_does_not_cover_a_hole() -> None:
    """Directly, because the guard is module level and the stitchers only ever hand it a clamped
    rect. A negative right/bottom must not become a negative numpy stop index."""
    seam = np.zeros((1, 3), np.uint8)
    remap = [np.array([[65535, 65535, 0]], np.uint16)]
    positions = [(0, 0)]
    # Columns 0 and 1 have no data and no ROI covers them.
    assert not hard_baseline_covers_soft_owners_outside_write(
        seam, positions, remap, [remap[0].copy()], Rect(-1, 0, 0, 1)
    )
    assert not hard_baseline_covers_soft_owners_outside_write(
        seam, positions, remap, [remap[0].copy()], Rect(0, 0, 0, 0)
    )
    # A ROI over the holes answers for them.
    assert hard_baseline_covers_soft_owners_outside_write(
        seam, positions, remap, [remap[0].copy()], Rect(0, 0, 2, 1)
    )


def test_cuda_pano_n_alpha_minimize_blend_covers_a_seam_the_correction_moved(
    device: torch.device,
) -> None:
    """The guard only inspects pixels outside the write ROI, so a coverage hole landing inside it
    passes. Correcting that hole moves a seam to its edge, and the crossfade from the moved seam
    runs outside a ROI derived from the labels handed in."""
    width, height, seam_x = 3400, 400, 1700
    # Both cameras blanket, so the corrected labels differ from the originals exactly over the hole.
    seam = np.zeros((height, width), np.uint8)
    seam[:, seam_x:] = 1
    masks = make_n_masks([(width, height), (width, height)], [(0, 0), (0, 0)], seam)
    # Alpha(0.05) asks for 170 px, so the pad is 128 and the write ROI starts at 1571. The hole
    # begins on that exact column, which is what keeps it out of the guard's reach.
    masks.img_col[0][:, 1571:1631] = 65535
    masks.img_row[0][:, 1571:1631] = 65535
    images = [
        constant_image(width, height, (20.0, 40.0, 60.0, 255.0), device),
        constant_image(width, height, (200.0, 160.0, 120.0, 255.0), device),
    ]

    full = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.05
    ).process(images)
    mini = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=True, blend_mode="alpha", feather_fraction=0.05
    ).process(images)
    assert_tensor_equal(mini, full, tol=1e-4)


def test_cuda_pano_n_alpha_minimize_blend_bails_when_the_hard_baseline_has_no_data(
    device: torch.device,
) -> None:
    """Outside the write ROI the minimized path keeps whatever the hard baseline produced, and
    that baseline is remapped from the labels handed in. Where the labelled camera has no data
    there, the baseline is transparent while the full-canvas run is not, so minimizing has to be
    abandoned. The corrected-label ROI does not rescue this: the hole is outside the ROI, not
    inside it."""
    width, height, n, stride = 2000, 200, 3, 700
    canvas_width = width + stride * (n - 1)
    masks = _alpha_strip_masks_n(width, height, n, stride)
    # Camera 1 blankets, so every pixel has an owner and the correction always succeeds. Camera 0
    # loses its left edge, which the hard baseline still labels 0.
    masks.img_col[1] = np.zeros((height, canvas_width), np.uint16)
    masks.img_row[1] = np.zeros((height, canvas_width), np.uint16)
    masks.positions[1] = SpatialTiff(0.0, 0.0)
    masks.img_col[0][:, 0:300] = 65535
    masks.img_row[0][:, 0:300] = 65535
    images = [
        constant_image(width, height, (12.0 * i, 34.0, 56.0 + i, 255.0), device) for i in range(n)
    ]
    images[1] = constant_image(canvas_width, height, (200.0, 160.0, 120.0, 255.0), device)

    full = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.05
    ).process(images)
    mini = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=True, blend_mode="alpha", feather_fraction=0.05
    ).process(images)
    assert_tensor_equal(mini, full, tol=1e-4)


def test_cuda_pano_n_alpha_minimize_blend_survives_a_coverage_hole(device: torch.device) -> None:
    """A coverage hole inside an overlap must not corrupt the minimized result. As shipped the
    corrected-label ROI grows to cover the hole and minimizing stays on. This fixture does not
    discriminate the ROI change, though: reverting it puts the hole outside the ROI, the guard
    bails, and the comparison passes trivially. The next test is the one that does."""
    width, height, n, stride = 2000, 300, 3, 1200
    masks = _alpha_strip_masks_n(width, height, n, stride)
    # Camera 0 owns x < 1466 and overlaps camera 1 from x = 1200. A hole in camera 0 at x = 1210
    # is inside that overlap but outside the padded seam bbox, so only the label correction puts
    # a boundary there and only the corrected labels can tell the ROI about it.
    masks.img_col[0][100:200, 1210:1320] = 65535
    masks.img_row[0][100:200, 1210:1320] = 65535
    images = [
        constant_image(width, height, (12.0 * i, 34.0, 56.0 + i, 255.0), device) for i in range(n)
    ]

    full_stitcher = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.1
    )
    mini_stitcher = CudaStitchPanoN(
        1, 0, masks, quiet=True, minimize_blend=True, blend_mode="alpha", feather_fraction=0.1
    )
    # Enforced, not narrated: the C++ sibling asserts the same thing with a probe.
    assert not mini_stitcher._write_roi_canvas.empty, (
        "the corrected-label ROI should cover the hole, not bail on it"
    )
    assert_tensor_equal(mini_stitcher.process(images), full_stitcher.process(images), tol=1e-4)


def test_cuda_pano_alpha_feather_input_order_matches_the_label_convention(
    device: torch.device,
) -> None:
    """The two-image seam labels double as blend weights: label 1 owns image 1, label 0 owns
    image 2, so the feather inputs are handed over swapped. The zero-feather test catches the
    output-channel swap, but every two-image alpha fixture uses full-coverage maps, under which
    the remap and position swaps are invisible: the tapers they select are identical. This one
    gives the cameras different footprints so those two swaps change the mix."""
    width, height, x2 = 300, 120, 150
    canvas_width = width + x2
    seam_x = 225
    seam = np.repeat((np.arange(canvas_width) < seam_x).astype(np.uint8)[None], height, axis=0)
    masks = make_two_masks(width, height, seam, x2)
    # Image 1 covers canvas [0, 260), image 2 covers [190, 450): they overlap on [190, 260) and
    # each has a region the other cannot see.
    masks.img1_col = masks.img1_col.copy()
    masks.img1_row = masks.img1_row.copy()
    masks.img1_col[:, 260:] = 65535
    masks.img1_row[:, 260:] = 65535
    masks.img2_col = masks.img2_col.copy()
    masks.img2_row = masks.img2_row.copy()
    masks.img2_col[:, :40] = 65535
    masks.img2_row[:, :40] = 65535

    colour_1 = (250.0, 30.0, 30.0, 255.0)
    colour_2 = (30.0, 30.0, 250.0, 255.0)
    pano = CudaStitchPano(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.3
    )
    assert pano.status.ok(), pano.status.message
    out = pano.process(
        constant_image(width, height, colour_1, device),
        constant_image(width, height, colour_2, device),
    ).cpu().numpy()[0]

    row = height // 2
    # Checked on the mask rather than only the render: where one camera has no data the blend's
    # zero-alpha substitution produces the right pixel from the wrong weights, so reverting the
    # remap and position swaps together is invisible in the output. Channel 0 of blend_mask is
    # image 1's weight, and image 1 is the only camera reaching x = 100.
    mask = pano._context.blend_mask
    assert mask[row, 100, 0] == pytest.approx(1.0), mask[row, 100]
    assert mask[row, 350, 0] == pytest.approx(0.0), mask[row, 350]
    assert np.allclose(out[row, 100, :3], colour_1[:3], atol=1e-3), out[row, 100]
    assert np.allclose(out[row, 350, :3], colour_2[:3], atol=1e-3), out[row, 350]
    middle = out[row, 225, :3]
    assert abs(middle[0] - middle[2]) < 20, f"the seam itself should be an even mix: {middle}"
    # x = 210 and x = 240 are inside the overlap and close enough to a footprint edge that the
    # coverage taper is below one, so which camera it is applied to changes the mix. Away from
    # those edges normalization cancels the difference, which is why the whole-canvas checks
    # above cannot see a swap. The fraction matters: at 0.15 and below the baseline and the
    # swapped variant land close enough together that these bounds stop discriminating.
    assert out[row, 210, 0] > 228, f"image 1 is tapered by the wrong footprint: {out[row, 210]}"
    assert out[row, 240, 0] < 50, f"image 2 is tapered by the wrong footprint: {out[row, 240]}"


def test_cuda_pano_alpha_minimize_blend_matches_full_blend(device: torch.device) -> None:
    """The two-image minimize path crops the seam to the blend ROI. The feather must still be
    built on the whole canvas: distance transforms are non-local, and the camera positions handed
    to it are canvas coordinates a cropped mask no longer shares."""
    width, height, x2 = 512, 200, 400
    canvas_width = width + x2
    seam = np.repeat(
        (np.arange(canvas_width) >= (x2 + width) // 2).astype(np.uint8)[None], height, axis=0
    )
    masks = make_two_masks(width, height, seam, x2)
    images = [
        constant_image(width, height, (20.0, 40.0, 60.0, 255.0), device),
        constant_image(width, height, (200.0, 160.0, 120.0, 255.0), device),
    ]

    full = CudaStitchPano(
        1, 0, masks, quiet=True, minimize_blend=False, blend_mode="alpha", feather_fraction=0.1
    ).process(images[0], images[1])
    mini = CudaStitchPano(
        1, 0, masks, quiet=True, minimize_blend=True, blend_mode="alpha", feather_fraction=0.1
    ).process(images[0], images[1])
    assert_tensor_equal(mini, full, tol=1e-4)
