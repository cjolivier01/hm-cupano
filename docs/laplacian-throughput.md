# Laplacian kernel occupancy

The reference two-, three-, and N-camera blend paths use 32-by-4 thread blocks.
Each warp follows one image row, and the 128-thread blocks permit finer register
allocation than the previous 16-by-16 blocks. The separate shared-memory tiled
three-camera implementation keeps its own launch geometry.

Reconstruction accumulates the alpha-valid interpolation weight once per pixel,
then reconstructs the color channels and copies alpha afterward. This preserves
the addition order, while shortening the live state across the existing
device-side alpha diagnostic. The division by that weight is skipped where all
four neighbours are kept: the weights then sum to exactly 1 and the quotient is
the sum itself. The kernel changes retain the workspace allocation sizes, pixel
formats and pyramid levels.

On SM 12.0, reconstruction uses `__launch_bounds__(128, 12)` to give the compiler
the register budget for twelve resident blocks (1536 threads). Other architectures
keep the compiler's default register budget. With CUDA 13.3 on an RTX 5090, the
two-camera FP16 reconstruction uses 40 registers per thread instead of 56. Its
reported local storage remains zero and its diagnostic stack remains 8 bytes.
This removes the register limit on theoretical occupancy for that kernel; it
does not guarantee 100% achieved occupancy or whole-program SM activity.

The bound is on `BatchedReconstructKernel{,1,N}`. A standard workspace no
longer launches the first two, and nothing launches `BatchedReconstructKernelN`
at all - the N-camera path reconstructs with `BatchedReconstructKernel1` over
its single blended pyramid. The standard workspace reconstructs inside
`FusedBatchedLaplacianBlendReconstructKernel{,3,N}` instead, and compact
workspaces keep the two-pass route. The fused kernels carry no SM 12.0 bound.
They also compute the Laplacian and the blend, so they need more registers -
with CUDA 13.2 at `sm_120`, worst instantiation, 49 for two cameras against 38,
56 for three against 38, and 53 for N against 34 - and the twelve-block budget
is 42 by division, 40 if registers are handed out eight to a thread there as
they are on Orin. Forcing the bound on the two-camera kernel does bring it to 40, but at
`<float, float, 4>` its stack frame goes from 8 bytes to 32 and it spills 16
bytes each way, which it does not without the bound. Measuring that trade needs
an SM 12.0 part.

On Jetson Orin (SM 8.7) the trade has been measured. An Orin SM also has room
for twelve 128-thread blocks, and holds twelve of them up to 40 registers a
thread, ten up to 48, nine up to 56 and eight up to 64.
`CUPANO_ORIN_LAUNCH_BOUNDS` in `cudaUtils.cuh` asks for the 40 and is compiled
for SM 8.7 only. It is on the three- and N-camera fused reconstruction kernels
and on the N-camera compact blend kernel, whose four-channel instantiations
take 42 to 56 registers without it. Frame times on an Orin, 2048x1024 inputs,
three levels:

| Layout, compute type, workspace | Unbounded | Bounded |
| --- | ---: | ---: |
| Three cameras, float4, standard | 4.85 ms | 4.77 ms |
| Three cameras, half4, standard | 3.24 ms | 3.15 ms |
| Four cameras, float4, standard | 7.34 ms | 6.92 ms |
| Four cameras, half4, standard | 4.64 ms | 4.40 ms |
| Four cameras, float4, compact | 9.32 ms | 9.20 ms |
| Four cameras, half4, compact | 5.60 ms | 5.32 ms |

The three-channel instantiations fit in 40 already and do not move. The
two-camera reconstruction kernel is left unbounded: with the bound a frame went
from 2.95 to 2.90 ms at float4 and from 1.57 to 1.61 ms at half3, where the
kernel already fits and the bound only changes how it is compiled. The two- and
three-camera compact blend kernels did not move either way, and the N-camera
downsample got up to 7% slower. An RTX 4090 (SM 8.9) has the same register
limits and measured between no change and 2% slower with the bounds, which is
why they are not compiled there.

In hstream's `gse-16a` Program path, the 14,468-by-4,190 panorama already supplies
ample blocks without temporal batching. Matching native Blackwell builds gave:

| Measurement | Previous | Updated |
| --- | ---: | ---: |
| Completed Program FPS, two unprofiled runs | 90.05 / 90.60 | 93.72 / 94.77 |
| Steady-state resident compute warps | 72.58% | 78.62% |
| Steady-state SM activity | 96.43% | 96.25% |
| Full-resolution reconstruction | 981.9 us | 906.4 us |
| Full-resolution Laplacian kernel | 960.5 us | 871.4 us |

GPU metrics come from Nsight Systems over the first-to-last output conversion
window, excluding the first three and last one seconds. They are device-wide;
runs with unrelated GPU computations were excluded. The throughput runs use a
warmed FP16 detector, the same calibration and a FAKE sink after Program
processing, audio and telemetry. See hstream's `docs/gpu-throughput.md` for
end-to-end reproduction and archive/low-memory qualification.

`cudaBlend_test.cpp` covers odd tile boundaries and sub-tile images, two-frame
batches, RGB/RGBA, float/half, and standard/compact workspaces across the three
reference implementations. Poisoned outputs are checked against known pixels
so a shared launch-grid mistake cannot pass by comparing two incorrect outputs.

## Borrowing standard-workspace output

The panorama `process` API also accepts an opt-in `borrow_workspace_output` flag.
With a null canvas, matching pixel types and full-canvas soft blending, it returns
a view of the existing blend output. Standard-workspace callers otherwise retain
owned output by default; compact mode keeps its existing borrowing behavior.
Explicit canvases, hard seams, minimized blending and mixed pixel types preserve
owned/caller-supplied storage. See [low-memory stitching](low-memory-stitching.md)
for stream ordering and lifetime requirements.

In hstream's high-bit path this removes a 462.5 MiB FP16 panorama allocation, one
clear and a 626.2 us device copy per frame. Fresh Program/FAKE comparisons against
the kernel-only revision measured 95.24/94.71 FPS before and 103.02/102.35 FPS
afterward, another 8.1% gain. Resident compute warps averaged 78.60% before and
79.00% afterward; SM activity was 96.25% and 95.80%. These are separate runs from
the kernel comparison above. Removing memory traffic improves throughput without
needing larger batches or higher occupancy.
