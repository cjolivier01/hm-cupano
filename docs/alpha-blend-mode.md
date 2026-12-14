# Alpha blend mode

`CudaStitchPano`, `CudaStitchPano3` and `CudaStitchPanoN` can blend with a feathered crossfade
instead of a Laplacian pyramid. Select it with `BlendSettings::Alpha(fraction)` in place of the
pyramid level count:

```cpp
CudaStitchPano<uchar4, float4> pano(batch, hm::pano::BlendSettings::Alpha(0.05f), masks, ...);
```

Alpha mode requires a floating-point compute type such as `float3`, `float4`, `half3` or `half4`.
Integer input and output pixels remain supported. An integral compute type returns
`cudaErrorNotSupported` at construction because it would round the fractional feather weights
to zero or one, losing the crossfade.

`BlendSettings` converts implicitly from `int`, so existing callers that pass a level count keep
working and keep their meaning, including the convention that `0` means a hard seam.

## Why

The Laplacian blend mixes the two cameras across every spatial scale in the overlap. That hides
exposure and white-balance differences well, but it also attenuates the high-frequency detail a
downstream object detector relies on, over a band as wide as the coarsest pyramid level. A
crossfade confined to a few dozen pixels around the seam leaves the rest of the overlap carrying
unmodified source pixels.

It is also much cheaper. Alpha mode is one kernel launch over level 0 with no pyramid: at
7680x2160, half4, three cameras, six levels, the Laplacian context allocates about 875 MiB of
scratch that alpha mode does not allocate at all.

The tradeoff is real and runs the other way: a narrow crossfade cannot hide a brightness step
between cameras. There is no exposure compensation anywhere in this repository, so if the two
cameras disagree over the overlap, alpha mode will show it and the Laplacian blend will not.
Measure the mean per-channel difference over the overlap band on real footage before switching.

## The weight field

The seam labels are a total partition: every canvas pixel names exactly one owning camera. A weight
field built from `distanceTransform(label == i)` alone is inert, because that distance is zero
everywhere outside region `i`, so after the blend kernel normalizes, the owner always wins and the
seam stays hard. Widening a camera's influence past its own label needs a *signed* distance.

For each camera `i`, with `S(t) = clamp(t,0,1)^2 * (3 - 2*clamp(t,0,1))`:

```
phi_i = (label == i) ? -(inside_i - 0.5) : (outside_i - 0.5)
w_i   = S(0.5 - phi_i / R(p)) * S((coverage_i - 0.5) / (R(p) / 2))
w_i  /= sum_j w_j
```

`inside_i` and `outside_i` are Euclidean distance transforms of the label region and its
complement; `coverage_i` is the distance into camera `i`'s valid remap footprint.

Four details are load bearing:

- **The 0.5 offsets** put the 50% point exactly on the geometric boundary between the two pixel
  centres. Without them the two pixels flanking the seam step by twice the intended slope, which
  shows as a one-pixel line at small radii.
- **The coverage taper** (the second factor) is not optional. The blend kernels only drop
  zero-alpha contributors when `CHANNELS == 4`, and hstream's fp16 path is
  `CudaStitchPano<uchar4, half3>`. Without the taper, a feather reaching past a camera's footprint
  would mix in the memset black outside it and darken the seam by up to 30 code values.
- **Coverage-corrected labels.** Intersecting label with footprint would break the partition and
  leave pixels where every weight is zero, which sends the kernel down its `sumW == 0` branch.
  Instead, a pixel whose owner has no data is reassigned to the camera that covers it most deeply,
  keeping the partition total.
- **The radius is per pixel.**

      R(p) = min( R_requested, min{ max(2*coverage_i(p), 2*outside_i(p) - 1) : coverage_i(p) > 0 } )

  Camera `i` only bends the ramp at `p` if it is inside the band, and from the weight formula it is
  inside exactly when `outside_i(p) < R/2 + 0.5`. So `i` is satisfied by either of two things: `R`
  small enough to keep it out, which is `R <= 2*outside_i - 1`, or enough depth to survive its own
  taper, which is `R <= 2*coverage_i`. Taking the larger of the two per camera and the minimum
  across cameras gives the widest `R` that holds at `R` itself.

  That fixed-point framing is the point. Testing reach against `R_requested` instead is circular,
  and not conservatively so: a camera 60 px from the seam whose weight is exactly zero once the
  band narrows still pinned the cap, collapsing a 400 px crossfade to 4 px across an entire seam.
  Nor can the circularity be broken by iterating, because the map is discontinuous and
  non-increasing, so iterating oscillates between the two extremes rather than converging.

  Three other things here are load bearing. A single global cap does not survive real data: on a
  14220x4938 two-camera rig where 10.8% of the canvas is uncovered, a global minimum over the seam
  reduced a requested 439 px to 0 and turned alpha mode into a hard seam. Capping on "covered by at
  least two cameras" is wrong for N > 2, because a third camera blanketing the area inflates that
  count and the cap never engages while the two cameras meeting at the seam are strangled by their
  own tapers. And the coverage term is not optional: a camera that does not cover `p` has weight
  exactly zero there whatever `R` is, because its own taper reads `coverage_i == 0`, so without it
  a nearby seam-label island would drive the cap to zero and turn a healthy seam hard.

  Both cameras at a pixel divide by the same `R(p)`, so the partition-of-unity argument below still
  holds pointwise. `R(p)` cannot fall below a pixel: the distance transforms in use return at least
  one for any foreground pixel, so the cap leaves `R(p) >= min(2, R_requested)`, and a requested
  radius under one pixel degenerates the whole field before this point.

`S(t) + S(1-t) == 1` identically, so the *seam* factors of two cameras across a seam already sum
to one. Two things break that. Three or more overlapping regions, obviously; but also the coverage
factor, which is below one near a footprint edge (measured between 0.50 and 0.9966 for two
cameras, depending on how much of the band sits near an edge), so even the
two-image field needs normalizing. It is done here rather than in the kernels: only
`BatchedBlendKernelN` normalizes unconditionally, `BatchedBlendKernel3` does so only for
four-channel compute, and the two-image kernel takes a single-channel mask and synthesizes the
second weight as `1-m`. Normalizing once on the host makes all three consistent and makes the
kernels' own normalization a no-op.

A pixel with one contributor has to come out of that division at exactly one. The two- and
three-image kernels' shortcuts and their lone-tap tables take a pixel for one camera's only at
one, and the three-image kernel asserts, over four channels, that no weight is above it. The
N-image kernel and its table take any lone positive weight. A weight a float off one can also
cost an 8-bit canvas a count where a kernel uses it without normalizing, because the store
truncates. The two-image kernel takes the other weight as `1-m` and never normalizes. Over four
channels it copies the pixel where the other camera's alpha is zero, so the weight counts only
where the other camera has data too: under one the result is short of the camera's value unless
the other camera's term rounds it back, and over one, where `1-m` is negative, it can be short
where the other camera holds the larger value. Over three channels, with no alpha to go by, it
blends where the other camera has nothing as well, and there a weight under one always loses the
count. The three-image kernel normalizes over four channels only; over three a weight under one
always loses the count. The N-image kernel always normalizes, and a mask of `half` rounds such a
weight to one.
`cv::divide` does not promise the one: OpenCV 4.8 on aarch64 returns something else for `x / x`,
above it or below, for about a third of `x`, and a camera that tapers at its own footprint edge,
with no other weight there, is such a quotient. `build_weights()` therefore sets those weights to
one after dividing. An exact divide, numpy's among them, has no need of that.

The field is built once at construction, on the full padded canvas and then cropped. Distance
transforms are non-local, so building them from a blend-ROI crop would invent a boundary at the
crop edge.

## Feather width

`fraction` is a fraction of the narrowest camera footprint width, matching the `blend_width`
parameter this was ported from. It keeps its meaning across rigs and across `max_output_width`
rescaling, because the footprint rescales with the canvas. The default is 0.05; useful values are
well under 0.3.

The radius is the total ramp width in canvas pixels, centred on the seam, and it is capped per
pixel as described above. `feather_radius_px()` reports the *widest* crossfade any seam pixel got
and
`Result::min_seam_radius_px` the narrowest, which is what tells you whether some part of the seam
is effectively hard. Neither is a safe blend-ROI pad: the local radius grows away from a pinched
seam, so the ROI pads with `Result::requested_radius_px`, the width asked for before the cap.

`min_seam_radius_px` is a single worst pixel, and on a real rig it is almost always small: a
coverage
hole anywhere along the seam produces one. `Result::capped_seam_fraction` gives the share of seam
pixels that were narrowed at all, which is what separates a local pinch from a general one. On the
14220x4938 rig above the tightest pixel is 2 px while 97% of the seam keeps the full 439 px.
Construction logs both when the cap bites anywhere along the seam. A radius below one pixel
degenerates to the
exact one-hot partition built from the labels handed in, so `Alpha(0)` reproduces the hard-seam
*mask* byte for byte. The rendered output matches too on a rig where every label region sits
inside its owner's footprint; where it does not, the blend kernels' zero-alpha handling differs
from the hard-seam path and the two diverge, for Laplacian just as much as for alpha. There is no
per-pixel version of that fallback, because the cap cannot leave a local radius small enough to
need one.

`Params::max_px` (512 by default) clamps the requested width before the cap, so a very wide
footprint saturates rather than asking for an enormous ramp. That clamp is not reported through
`overlap_capped`, which only describes the coverage cap.

## Implementation

`cudaBatchedAlphaBlend`, `cudaBatchedAlphaBlend3` and `cudaBatchedAlphaBlendN` are level 0 of the
Laplacian path run once at full resolution: the same kernels, the same mask layouts, the same
alpha-validity semantics, with no pyramid, no context and no device allocation. They live in the
same translation units as the kernels they call, which are file-local (anonymous namespaces in the
three- and N-camera units).

Two things about the ROI are easy to get backwards, and both cost real pixels.

The ROI is sized from `Result::corrected_labels`, not from the seam handed in. Correction moves a
seam to the edge of any coverage hole inside an overlap, and a ROI built from the original labels
does not know that seam is there.

The coverage guard, `blend_roi::hard_baseline_covers_soft_owners_outside_write`, takes the
*original* labels instead. It protects the hard baseline in `cudaBlendHardSeam`, which is built
from the originals, and a corrected owner covers by construction, so checking corrected labels
would only ever fail where no camera covers at all.

The two are independent, not one subsuming the other, and the argument for the pair runs:
correction fires exactly where the original owner has no data and some other camera does, and the
guard fails exactly when
some pixel *outside* the write ROI has an original owner with no data. So a guard pass means
corrected and original agree everywhere outside the ROI, while the corrected-label ROI plus the
feather pad covers the whole band of every corrected seam inside it. The guard alone is not
enough, because it never looks inside the ROI: a hole landing there passes it, and the seam the
correction moves to that hole's edge still feathers outward. Sizing the ROI from the corrected
labels also grows it over such a hole, which can re-enable minimizing where the guard used to veto
it.

A consequence worth knowing: on a rig with uncovered canvas outside the write ROI the guard turns
minimizing off entirely. On `vegas-calheat-1`, 10.8% uncovered, expect the minimized path not to
engage.

Alpha mode has no pyramid, so `BlendSettings::roi_levels()` reports zero levels to
`blend_roi::select_regions`, which zeroes the blend ROI's pyramid margin. The write ROI is padded
by `max(overlap_padding, ceil(requested_radius_px/2) + 1)` so it covers the crossfade. The
request, not the seam maximum: the local radius grows away from a pinched seam, so the band can
reach far past the widest radius any seam pixel got; outside alpha mode that
extra term is zero, leaving existing callers' ROIs untouched.

`cupano/feather.py` mirrors the C++ step for step and calls the same `cv2.distanceTransform`.
`scripts/compare_feather_parity.py --all` checks the two element by element over seven rigs (2, 3
and 8 cameras, a blanketing third, a grazing zero-weight camera, a coverage hole, the hard
fallback) and reports bit-identical weights, labels and metadata on all of them where OpenCV
divides exactly. Expect a float or two of difference on some builds rather than exact equality:
OpenCV's `DIST_MASK_PRECISE` is not reproducible run to run, so neither side can promise
bit-identity, and where `cv::divide` is not correctly rounded (OpenCV 4.8 on aarch64) the
normalized weights differ from numpy's at many elements. The script takes anything within 2e-7
and reports it as one ULP.
`Params::fast` selects the 5x5
chamfer approximation, which differs between OpenCV builds by up to 3e-04 on its own, so the two
sides are not comparable there; leave it off when they have to agree. `cupano/pano.py` exposes the
same choice as `blend_mode="alpha"` plus
`feather_fraction`.

## Reading the cameras through their maps

Without a pyramid nothing needs a remapped image twice, so a full-canvas alpha blend does not
remap first. `cudaBatchedAlphaBlendRemapped`, `...Remapped3` and `...RemappedN` take each camera
as a `RemapSource` - its frames, its two maps, and where its remap grid sits on the canvas - and
the blend kernel fetches each pixel it needs through the maps. The per-camera remap buffers are
neither written nor read, and a frame is one kernel launch. The kernel is the same
`BatchedBlendKernel{,3,N}`, instantiated with `RemapSource` inputs where the other route passes
pointers. `remapped_pixel()` in `cudaUtils.cuh` follows `BatchedRemapKernelExOffset` branch for
branch, so the blend computes the same bits from the same pixels.

Outside the seam band one camera has all the weight. Which camera, and which frame position its
maps give for the pixel, never change from frame to frame, so `cudaLoneTaps()` looks both up once
at construction into a table of one `int` per canvas pixel (`kNoLoneTap`, `cudaTypes.h`). The
kernel reads the tap and then the frame pixel it names: two reads, where it would otherwise read
the weights to find the camera, the camera's two map entries to find the position, and the pixel
last, each waiting on the one before. A pixel has no tap where no camera has all its weight,
where that camera's grid does not reach, where the map entry is the unmapped marker, and where a
coordinate does not fit the tap's 14 bits. A tap that points outside the frame the kernel is
handed, or at a transparent pixel, is not taken. All of those pixels go by the mask and the maps,
as the kernel does without a table, so the table changes no pixel. It costs four bytes a canvas
pixel on the device.

The stitchers take this route when the blend covers the whole canvas and the pixel types are a
pair the entry points are compiled for (`kAlphaBlendRemaps`, `cudaMat.h`): `uchar4` input over
`float3`, `float4` or `half3`; `float4` over `float4`; `half4` over `half4`; packed `Rgb10A2`
over `half4`. The three-camera stitcher has five of the six: it does not link for `uchar4` over
`float3`. Those come from the CUDA sources, which the HIP build shares, though the route has not
been built or run there. Other pairs, the Vulkan backend and a minimized blend remap first. A blend that was asked to minimize and found
no region to minimize covers the whole canvas and takes the route like any other, in all three
stitchers. In the three-camera stitcher the route stands in for either remap and gives a map
entry outside the frame the alpha that remap would have: opaque for the reference remap,
transparent for the fused one.

A stitcher builds the table only where a frame could use it: the blend is alpha or a Laplacian
(one of more than one level reads the same table, see below), it is not minimized, and the
pipeline's pixel type - or packed `Rgb10A2`, where the pipeline is `half4` - is the input of one
of those pairs (`kStitcherAlphaBlendRemaps`). A `uchar3` pipeline, a `<half4, float4>` stitcher and every
stitcher of the Vulkan build have no such pair, build no table and pay nothing for it. Nor is
there a table for maps that are not as the uploader takes them - `CV_16U`, a camera's two the same
size, rows in one run of memory - or when the device will not allocate or take the table. That
stitcher remaps first. (An alpha blend does not get that far with maps that are not `CV_16U`, or
with a camera's two of different sizes: its weight field is built from the maps before anything
is uploaded, and the stitcher's status is the builder's refusal. Those two are a one-level
Laplacian's case.) Its status is still ok, and where no CUDA error was pending the refusal
leaves none behind for a later call to find; unless it was built quiet the stitcher prints one
line saying that it goes without the table, since nothing else tells a frame that takes twice as
long from one that does not. Each constructor asks the device for the table last, after its
scratch buffers and remap maps, whose allocations it does not check, and after the levels of a
pyramid, which it asks for at construction for this reason
([building the pyramid from the camera frames](laplacian-throughput.md#building-the-pyramid-from-the-camera-frames)):
a device with room for everything but the table then refuses the table, which a stitcher can go
without, and not a buffer it cannot. That holds for what a constructor allocates. A canvas the
stitcher allocates itself, for a caller that hands `process()` none, is asked for when the frame
comes, after the table: a device that had room for the table and has none left for that canvas
fails the frame with an error, where it would have stitched without the table's four bytes a
pixel. A frame takes the route when the stitcher has a table and the frame's own
pixel type has a pair. Building the table takes host memory for the length of the constructor: a
float copy of the mask, four bytes per mask channel and pixel, which is released before the taps
are worked out, and then five bytes per canvas pixel until the table is on the device.

The result goes where the canvas can take it. A `uchar4` canvas over floating-point compute
that is the size of the panorama is written by the kernel, each pixel converted as it is stored
(`cudaBatchedAlphaBlendRemappedToCanvas{,3,N}`), padded rows or not. A canvas of the compute
type with unpadded rows is written directly too, and that includes one borrowed from the
workspace. For any other canvas the result is staged in the first scratch buffer - `cudaFull1`
with two cameras, `cudaFull0` with three, `cudaBlendOut` with N - and copied, unless the canvas
is itself a view of that buffer: a canvas borrowed from a workspace of another shape, which
takes a seam image that is not the canvas's size, is returned as it is, as the remap-first route
returns it. A frame that
staged or borrowed has written a buffer the remaps fill, and sets `blend_wrote_scratch` so that
a frame that remaps afterwards clears that buffer first; no other frame on this route writes
the workspace at all, except a compact Laplacian of more than one level, which blends level 0
into that buffer on every frame and sets the flag too. With N cameras `cudaBlendOut` is a remap
buffer only in a compact workspace, so only there is the flag set.

A Laplacian of one level has no pyramid either. It is `BatchedBlendKernel{,3,N}` over the hard
mask, so it takes the same route, and with no seam band every pixel its camera maps has a tap.
It keeps no remapped frame, so its pyramid dump has to be given the frames; see
[low-memory stitching](low-memory-stitching.md).

A Laplacian of more levels does not remap first either, but it has a pyramid to build, so it
uses two kernels of its own that read the same maps and the same table; see
[building the pyramid from the camera frames](laplacian-throughput.md#building-the-pyramid-from-the-camera-frames).

## Tests

- `//src/pano:featherMask_test` and `tests/python/test_feather.py` check the weight field on the
  CPU with no GPU: the closed-form ramp, partition of unity, exact saturation outside the band, a
  gradient bound, triple points splitting evenly and summing to one, zero weight outside coverage,
  the per-pixel overlap cap (including that a blanketing third camera does not defeat it), exact
  one-hot at zero width, and canvas-border independence.

  The gradient bound is `3/R` and is asserted only on fixtures with uniform coverage, where the
  local radius is constant. The field is `3/R_local`-Lipschitz, not `3/radius_px`, so where the cap
  varies — around coverage holes and thin overlaps — steps are legitimately much larger: a camera
  with no data at all must reach zero weight over however many pixels the hole spans, exactly as
  the hard-seam path does.
- `CudaPano{,3,N}AlphaTest` cover the stitchers end to end: zero feather reproduces the hard seam
  byte for byte, a constant input is preserved exactly, the crossfade is confined to the seam band,
  minimized and full-canvas blends agree, and compact and reference workspaces agree.
- `//src/pano:blendRemapped_test` builds each stitcher twice and takes the lone-tap table away
  from one, which sends it down the remap-first route. The two must return the same bytes over
  three frames, for 2, 3 and N cameras (N from 2 to 8), both three-camera remap routes and a
  stitcher that alternates them, both workspaces, alpha and Laplacians of one, two and four
  levels, and every pixel pair above that the stitcher links for. The maps are nothing like the
  identity, with unmapped entries and entries outside the frame; the frames have padded rows,
  transparent pixels and, where they are floating point, negative zeros that lone taps land on.
  The stitcher that kept its table must not have remapped a frame and the other must have, and
  a pair that leaves `kAlphaBlendRemaps` stops the test from building. The comparison also runs
  on a panorama scaled by `max_output_width` and on a rig that was asked to minimize and could
  not.

  Further cases swap the table for one that sends every pixel to one frame pixel, which must
  change the image; check each stitcher's table against the map entries it should hold; send a
  frame to each kind of canvas after each kind, the workspace of the stitcher with a table
  poisoned beforehand, so that nothing but a staged or borrowed result, or the first level of a
  compact pyramid, may land in it and the stitcher that remaps first has to get the same bytes
  whatever the frame before left; follow
  a staged result with a frame that remaps; and check which stitchers have a table at all: none
  where the blend minimizes, where the pixel types have no pair, or where the maps are not as
  uploaded. A stitcher that goes without has to say so, in one line and not when it is quiet,
  and one that has its table has to say nothing. The line is compared whole: the size of the
  stitcher's own mask at four bytes a pixel, the device or the maps as the reason, and the
  slower route. A table the device refuses has to leave no CUDA error behind, and has to leave
  one that was pending. A canvas borrowed over a seam image wider than it has to come back as
  the view of the staging buffer that it is, with the bytes of the stitcher that remaps first.
- `CudaBlendRemappedTest` in `cudaBlend_test` does the same below the stitchers, against
  `batched_remap_kernel_ex_offset()` followed by the flat blend, for two, three and N cameras
  (N from 2 to 8), and then with a table of no taps, a table whose taps name a camera the blend
  does not have, and a table whose taps point somewhere else. The first two must not change a
  byte and the third must. The masks mix weights whose products a float holds exactly with
  weights whose products it does not, and the floating-point frames have negative zeros under
  lone taps. It also checks what the entry points refuse, the lone-camera maps against answers
  written out by hand for the weights at the edges of the kernels' tests (-0.0, the floats next
  to one, NaN, a negative weight, a weight above one), and the limits of the table: the 14-bit
  coordinates, the eight cameras, the grid edges and the unmapped marker.
- `CudaPanoDumpTest` in `cudaPano_test` compares the pyramid dump that takes frames, file for
  file, with the dump of a stitcher that remaps first, at one and three levels and a batch of
  two, and checks what it leaves: the stitcher's table and context where they were after a dump
  that worked and after one that could not write, the frames that follow unchanged, a borrowed
  output overwritten, the dump without frames refused until another frame is remapped, and both
  forms refused in a compact workspace.
