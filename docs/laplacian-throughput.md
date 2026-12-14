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
for SM 8.7 only. Of the flat kernels, which read remapped buffers and not the
camera frames (those are under "Building the pyramid from the camera frames"),
it is on the three- and N-camera fused reconstruction kernels and on the
N-camera compact blend kernel, whose four-channel instantiations take 42 to 56
registers without it. Frame times on an Orin, 2048x1024 inputs, three levels:

| Layout, compute type, workspace | Unbounded | Bounded |
| --- | ---: | ---: |
| Three cameras, float4, standard | 4.85 ms | 4.77 ms |
| Three cameras, half4, standard | 3.24 ms | 3.15 ms |
| Four cameras, float4, standard | 7.34 ms | 6.92 ms |
| Four cameras, half4, standard | 4.64 ms | 4.40 ms |
| Four cameras, float4, compact | 9.32 ms | 9.20 ms |
| Four cameras, half4, compact | 5.60 ms | 5.32 ms |

The three-channel instantiations fit in 40 already and do not move. The flat
two-camera reconstruction kernel is left unbounded: with the bound a frame went
from 2.95 to 2.90 ms at float4 and from 1.57 to 1.61 ms at half3, where the
kernel already fits and the bound only changes how it is compiled. The flat
two- and three-camera compact blend kernels
(`FusedBatchedLaplacianBlendKernel{,3}`) did not move either way, and the
N-camera downsample got up to 7% slower. An RTX 4090 (SM 8.9) has the same
register limits and measured between no change and 2% slower with the bounds,
which is why they are not compiled there.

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

## Building the pyramid from the camera frames

A Laplacian of more than one level used to start from remapped images. One remap
kernel per camera wrote a canvas-sized buffer in the compute type, the downsample
read those buffers to build level 1, and the kernel that produces level 0 read one
pixel of each. Nothing else on the frame path read them. A full-canvas blend now
skips the remap pass, as alpha and a one-level Laplacian already did (see
[alpha blend mode](alpha-blend-mode.md)). The entry points are
`cudaBatchedLaplacianBlendRemapped{,3,N}` and `...RemappedToCanvas{,3,N}`, and two
kernels per camera count do the reading:

- `FusedBatchedDownsampleRemappedKernel{,3,N}` builds level 1. It fetches the
  four pixels of each 2x2 block with `remapped_pixel()`, which returns what the
  remap would have stored, and averages them as the flat downsample does. It
  stays inside each camera's extent.
- `FusedBatchedLaplacianBlendReconstructRemappedKernel{,3,N}` writes the panorama
  in a standard workspace, and `FusedBatchedLaplacianBlendRemappedKernel{,3,N}`
  blends level 0 in a compact one. Level 0 of a seam mask is one-hot, so nearly
  every pixel has a lone tap: the kernel reads the tap, the frame pixel it names
  and that one camera's half-resolution neighbours. A pixel with no tap, or
  whose tap lands outside the frame or on a transparent pixel, gathers every
  camera through its maps and goes by the mask, which is what the flat kernel
  computes from the buffers.

Level 1 comes out of the new downsample as the bytes the flat one makes of the
remapped buffers. Every level above 1 is built, and every level above 0 blended,
by the kernels that were there before, so the panorama is the same bytes.

What this costs: each frame pixel is read twice a frame, once by the downsample
and once by the level-0 kernel, and each map entry once. Before, the remap read
the map entry and the frame pixel once and wrote the remapped pixel, and the
pyramid read that back twice in the compute type, 6 to 16 bytes a pixel. The
lone-tap table is four bytes per canvas pixel and is now built for a Laplacian
of more than one level too.

The remap buffers are still allocated. What they are for is the stitcher that is
refused its table, which remaps into all of them. A stitcher that has its table
uses one buffer: the first camera's stages the result for a canvas the blend
cannot write and is where a compact workspace blends level 0, and a standard
N-camera workspace stages in `cudaBlendOut`, which no remap writes. The
two-camera pyramid dump that takes frames remaps into both of its buffers, in a
standard workspace only. Nothing else reaches the rest once the table is up:
not the second and third buffers of three cameras, not any `cudaFull[i]` of a
standard N workspace or any but the first of a compact one, not the second
buffer of a compact two-camera workspace. They could be freed when the table
upload has succeeded, since the table is asked for last. That is not done here.

Building the table takes host memory for a moment at construction, which a
pyramid's stitcher did not need before: a float copy of the mask next to a byte
map, 5 bytes a canvas pixel with two cameras, 13 with three and 4N+1 with N, and
then the map and the taps, 5 bytes. The N-camera constructor holds its own mask
through that, so it peaks at 8N+1 bytes a pixel at float compute: 33 with four
cameras, about 0.5 GB over an 8000x2000 canvas. On a Jetson that comes out of
the memory the device shares with the host, after the levels have been given,
and the order described below does not cover it: a host that cannot give it
throws, where a device that refuses the table is handled.

The table is asked for at construction, and a blend context used to allocate its
pyramid at the first frame. Left that way, a device with room for the pyramid
and not for the table as well would be given the table and then refused a level
at its first frame, where it used to stitch. So a stitcher with a Laplacian now
asks for the levels at construction, before either tap table:
`allocate_levels_ahead()` (`cudaMat.h`) calls the context's `allocateLevels()`.
That is also what the first blend calls, and it leaves alone a buffer that is
already there, so the buffers and their total are what they were and the first
frame allocates nothing. One level has no level buffers; the N-camera context
keeps a table of level pointers at any depth, and that is asked for ahead as
well. The request is made in the default stream's order, and the constructor
then waits for that stream, which is the dependency a first frame on another
stream needs. Such a device is refused the table, says so and remaps first, as
it does under alpha. A level refused at construction is not reported there, any
more than a scratch buffer is: the first frame asks again for whatever is
missing and returns the error. A two- or three-camera stitcher then returns that
error for every later frame, as it does after any frame that failed; the
N-camera stitcher asks again on each frame. The order covers a minimized
Laplacian too, whose hard-seam table is asked for at construction in the same
way. The pyramid is now held from construction and not from the first frame, so
a program that builds a second stitcher before it drops the first holds two
pyramids at that moment, where it held one until the new stitcher's first frame.

A constructor that was refused a level still asks for the table, and can be
given it. `allocateLevels()` stops at its first refusal, so that takes a refused
buffer larger than the table's four bytes a canvas pixel: a level-1 image buffer
from float4 at a batch of two or half4 at a batch of three, or the N-camera mask
level from five cameras at float compute. With a batch of one and up to four
cameras a refused level means a refused table. The first frame of a stitcher
that was given it asks for the rest of the pyramid on a device that now holds
the table too. If memory was released in between, enough for the levels without
the table and not with it, that frame is refused a level and returns the error,
where a stitcher that built no table and asked for its levels at the first frame
stitched. The window is one table wide.

The order ends with the constructor. A canvas that `process()` allocates, on
every call, for a caller that hands it none and cannot be lent the workspace's
is still asked for after the table. A device that had room for the table and has
none left for that canvas fails the frame with an error, where it stitched
before a pyramid had a table. Measured on the 4090, a discrete GPU with memory
of its own, capped at everything a stitcher asks for through its first frame
less half a table, for pyramids of three and eleven levels over the whole
canvas, with two cameras, three on either route, and N of two and four. Handed a
canvas, or lent the workspace's, every one of them loses its table, says so and
stitches the same bytes. Left to allocate its canvas, every one of them keeps
its table and fails its first frame, the canvas refused.

It also costs device code. The two- and three-camera blenders gain 21 kernels
each, about 0.4 MB and 0.5 MB. The N-camera blender is compiled for two to eight
cameras and six pixel pairs, which makes 147 new kernels, and its device image
goes from 5.6 MB to 12.1 MB on SM 8.7 and from 5.3 MB to 11.6 MB on SM 8.9. The
file that carries it gets smaller all the same: nvcc stored the old image as it
was and stores the new one compressed. `cuobjdump -xelf` shows what it unpacks
to.

On SM 8.7 the level-0 kernels need about as many registers as their flat twins,
and the count depends on where the result goes. All six carry
`CUPANO_ORIN_LAUNCH_BOUNDS`. Left alone, the two-camera standard kernel that
writes a uchar4 canvas, which is what a `uchar4` stitcher over `float4` runs
into a canvas of the panorama's size, takes 47 registers where the flat kernel
takes 49. The one that stages the result in a float4 buffer takes 53 from
uchar4 frames and 51 from float4 frames, where the flat takes 48. In a compact
workspace it is 48 against 45, from uchar4 frames, and the three-camera compact
kernel takes 52 where its flat twin takes 54. Those flat twins stay unbounded,
as the timings above left them. Bounded, the three compile to 40 registers or
fewer. At four channels the two-camera standard kernel keeps the 8-byte frame
it had, except at float4 from float4, where it spills 8 more (16 bytes). The
two-camera compact one spills 8 bytes at float4 from uchar4 and nothing
elsewhere, and the three-camera compact one gets frames of 24 to 48 bytes. The
three-camera standard kernel and both
N-camera kernels compile to 40 registers too, at the price of deeper spill
frames: up to 56 bytes for three cameras, where the flat kernel has 40, and up
to 64 for N, where the flat ones have 24. Without the bound those kernels take
up to 58 and 54 registers and have no frame beyond the 8 bytes of the alpha
diagnostic, so the frames are spills and not copies of the camera table. The
uchar4 rows of the first table below run instantiations that take fewer: 57
with three cameras and up to 51 with N where the kernel writes a uchar4 canvas,
and up to 50 in a compact N workspace. The downsample and the single-pass
blend kernels (`BatchedBlendKernel{,3,N}` reading the frames through the maps:
alpha, and a Laplacian of one level) are the gathered kernels without the
bound. The downsample needs no more registers than the flat one (30 at most
against 39) and the single-pass kernels take 20 to 36, so an Orin SM holds
twelve blocks of each as it is. On SM 8.9, where nothing is bounded, no
N-camera kernel has a stack frame.

The bound on the three-camera standard kernel and the two N-camera kernels was
timed on its own: the same build with and without it on the three kernels, on
an Orin with 2048x1024 inputs and three levels, medians of five runs of 100
frames.

| Layout, input and compute type, workspace | Unbounded | Bounded |
| --- | ---: | ---: |
| Three cameras, uchar4 to float4, standard | 2.063 ms | 1.826 ms |
| Three cameras, half4, standard | 1.738 ms | 1.650 ms |
| Three cameras, Rgb10A2 to half4, standard | 1.575 ms | 1.451 ms |
| Four cameras, uchar4 to float4, standard | 2.429 ms | 2.310 ms |
| Four cameras, half4, standard | 2.185 ms | 2.069 ms |
| Four cameras, Rgb10A2 to half4, standard | 1.894 ms | 1.807 ms |
| Four cameras, uchar4 to float4, compact | 3.342 ms | 3.241 ms |
| Four cameras, half4, compact | 2.600 ms | 2.507 ms |
| Four cameras, Rgb10A2 to half4, compact | 2.321 ms | 2.259 ms |
| Six cameras, uchar4 to float4, standard | 3.646 ms | 3.455 ms |
| Six cameras, half4, standard | 3.266 ms | 3.080 ms |
| Six cameras, Rgb10A2 to half4, standard | 2.816 ms | 2.686 ms |
| Six cameras, uchar4 to float4, compact | 4.947 ms | 4.862 ms |
| Six cameras, half4, compact | 3.869 ms | 3.845 ms |
| Six cameras, Rgb10A2 to half4, compact | 3.433 ms | 3.349 ms |
| Eight cameras, uchar4 to float4, standard | 5.319 ms | 4.657 ms |
| Eight cameras, half4, standard | 4.410 ms | 4.177 ms |
| Eight cameras, Rgb10A2 to half4, standard | 3.783 ms | 3.641 ms |
| Eight cameras, uchar4 to float4, compact | 6.897 ms | 6.501 ms |
| Eight cameras, half4, compact | 5.191 ms | 5.039 ms |
| Eight cameras, Rgb10A2 to half4, compact | 4.607 ms | 4.481 ms |

Two cameras through the N-camera stitcher are 5.9 to 6.8% slower without the
bound in a standard workspace and 2.5 to 3.8% in a compact one. Eleven levels
lose the same milliseconds as three, on a longer frame. At 3840x2160 inputs and
eleven levels a standard frame is 6.6 to 14.1% slower without it with three
cameras and 3.9 to 4.5% with four. The half3 rows, whose kernels fit in 40
registers already, stay within 0.6% either way at every size and camera count.

The six- and eight-camera rows are a later session of the same two builds. Over
three and eleven levels the unbounded build is 4.0 to 6.1% slower with six
cameras in a standard workspace and 3.6 to 14.2% with eight, and 0.6 to 2.7%
and 2.3 to 6.1% in a compact one. Eight cameras have the deepest spill frames,
and there they still cost less than the extra resident blocks give. Three, five
and seven cameras through the N-camera kernels were not timed.

The bound on the two-camera kernels and the three-camera compact kernel was
timed the same way, a build with it on those three against the same build
without, on the same inputs.

| Layout, input and compute type, workspace | Unbounded | Bounded |
| --- | ---: | ---: |
| Two cameras, uchar4 to float4, standard | 1.345 ms | 1.285 ms |
| Two cameras, half4, standard | 1.258 ms | 1.195 ms |
| Two cameras, Rgb10A2 to half4, standard | 1.103 ms | 1.065 ms |
| Two cameras, uchar4 to float4, compact | 1.831 ms | 1.798 ms |
| Two cameras, half4, compact | 1.470 ms | 1.425 ms |
| Two cameras, Rgb10A2 to half4, compact | 1.284 ms | 1.288 ms |
| Three cameras, uchar4 to float4, compact | 2.618 ms | 2.509 ms |
| Three cameras, half4, compact | 2.044 ms | 1.966 ms |
| Three cameras, Rgb10A2 to half4, compact | 1.825 ms | 1.775 ms |

Two cameras were also timed at eleven levels, with two 7680x4190 inputs on a
14468x4190 canvas at three and eleven, and with 3840x2160 and 7680x4320 inputs
at eleven. Over all of those a standard or borrowed frame at four channels
gains 3.2 to 9.4%, and a compact one 1.5 to 6.4% at float4 from uchar4 and at
half4. A compact three-camera frame, timed at eleven levels too, gains 2.6 to
4.2% at four channels. Three instantiations of the two-camera compact kernel
fit in 40 registers already. The two of them that were timed, half4 from
Rgb10A2 and half3, are compiled differently under the bound all the same and
come out 0.2 to 0.6% and up to 0.5% slower, where two builds with the same
N-camera code, timed at N = 2 in a standard workspace, were up to 0.34% apart
in the same session. The half3 rows of the other two kernels stay within 0.4%.
float4 from float4, float3 and the instantiations that stage a uchar4
pipeline's result in a float or half buffer were not timed, and three cameras
were timed at the table's layout only.

With the bound a standard two-camera frame at four channels is 0.7 to 3.6%
slower than two cameras through the N-camera stitcher, on the table's inputs
and on 7680x4320 ones. Without it, it was 5.5 to 12.2% slower.

The two- and three-camera kernels share their pixel functions with the flat
kernels. The N-camera ones do not. `blend_laplacian_pixel_n_remapped()` repeats
`blend_laplacian_pixel_n()` step for step, with the flat function's upsample
geometry and its Laplacian of one contributor in `upsample_taps_n()` and
`laplacian_pixel_n()`, and `FusedBatchedDownsampleRemappedKernelN` repeats the
body of `FusedBatchedDownsampleKernelN`. Sharing one body changed the code of
34 flat N kernels, and their launch bounds were chosen from timings of the code
they had, so the flat text is untouched and each of those four has to be edited
with the flat code it repeats. `cudaBlend_test` compares their output byte for
byte.

A two- or three-camera blend context latches its level-0 pointers on the first
call. It therefore serves flat calls or gathered ones, whichever came first, and
returns `cudaErrorInvalidValue` to the other kind. The N context binds level 0
on every call and takes both. A compact context has no level-0 image to blend
into when the cameras are gathered, so these entry points take one canvas-sized
scratch buffer for it. A standard workspace ignores that argument, and so does
a compact one of one level, which is a single pass. That is the level count the
image has room for: the three-camera and N contexts lower theirs when the
levels are sized, and a first blend reads `levelsThatFit()` before that.

A context's levels are sized for one channel count, by a request ahead, by the
first reference blend or by `cudaBatchedLaplacianBlendOptimized3()`, and every
entry point that takes a context and a count returns `cudaErrorInvalidValue`
for another: the blends, `allocateLevels()` and
`cudaMaterializeLaplacianPyramids()`.

A stitcher on this route keeps no remapped frame, so there is nothing to rebuild
a pyramid from afterwards. `CudaStitchPano::dump_soft_blend_pyramid(image1,
image2, directory, stream)` takes the frames, blends them once more down the
remap-first route in a context of its own, and dumps that. The form without
frames returns an error that says so.

`CudaBlendRemappedTest` in `cudaBlend_test` compares each entry point with
`batched_remap_kernel_ex_offset()` followed by the flat blend, byte for byte: 1,
2, 3 and 6 levels, both workspaces, with and without extents, a batch of two,
maps with holes and out-of-frame entries, every compiled pixel pair and two to
eight cameras. Two and three cameras run at both outside alphas, and each
N-camera count at one of the two. It repeats each with a table of no taps and
with taps that name a camera the blend does not have, which must change nothing,
and with taps moved by a pixel, which must. The pyramids of two and three
cameras run over frames whose alphas are 0 or 255, and for three cameras the -1
a floating-point frame draws, because their level-0 kernels print a line for
every other alpha they blend; a two-camera check of its own puts an alpha below
zero under a tap of each camera. `blendRemapped_test` and the three stitcher
tests run every output route on a stitcher that gathers and on one whose table
was taken away and require the same bytes. `blendRemapped_test` also watches
the device requests a constructor makes, through `cudaMalloc()` and
`cudaMallocAsync()` of its own that hand each call on to the runtime: every
level has to be asked for before the table, a stitcher built on a device half a
table short has to come up without its table and with its whole pyramid, and
one refused a level has to fail its first frame and no sooner.
