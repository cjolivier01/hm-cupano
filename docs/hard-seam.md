# Hard seam

A hard seam gives every canvas pixel to one camera. The seam map (`cudaBlendHardSeam`) says which,
and the stitchers render it straight from the camera frames, with no remap buffers:
`batched_remap_hard_seam_kernel_2()` for two cameras, `batched_remap_hard_seam_kernel_n()` for N
and, for three, `launchFusedRemapHardSeam3` on the fused route and one remap per camera over a
cleared canvas on the reference route. For each canvas pixel they read the seam label, then the
owning camera's two remap-map entries, then the frame pixel. A minimized blend renders the same
thing as its baseline and then blends over the write ROI.

## Reading a tap instead

Neither the seam map nor the remap maps change from frame to frame, so which camera owns a canvas
pixel and which frame position its maps give for it are known at construction.
`upload_hard_seam_taps()` (`cudaMat.h`) looks both up once into the kind of table the single-pass
blend reads (`cudaLoneTaps()`, one `int` per canvas pixel; see
[alpha blend mode](alpha-blend-mode.md#reading-the-cameras-through-their-maps)), and
`batched_remap_hard_seam_taps()` (`cudaRemap.h`) reads the tap and then the frame pixel it names:
two loads, one waiting on the other, where the kernels above load the label, then two map entries,
then the pixel. One launch covers the canvas for two to eight cameras. The N-camera stitcher no
longer uploads a table of frames each frame, since the frames go to the kernel by value, and the
three-camera reference route does in one launch what took a canvas clear and three.

A pixel has no tap where its label belongs to no camera, where the owner's remap grid does not
reach, where the map entry is the unmapped marker, and where a coordinate does not fit the tap's
14 bits. Those pixels get the default pixel, and so does a tap that points outside the frame the
kernel is handed. That is byte for byte what the other kernels write, as long as no frame is wider
or higher than 16384 (`kLoneTapCoordLimit`): a map entry the table has no bits for is then outside
every frame, which is what the table takes it to be. `hard_seam_taps_cover()` checks the frames of
each call, and the stitchers render from the seam map and the remap maps when it fails.

The canvas is checked on each call as well. The table has a tap for each pixel of the panorama and
the kernel finds a canvas pixel's tap at `y * canvas_width + x`, so on a canvas of another width it
would read other pixels' taps, and on one with more pixels it would read past the table. The
stitchers take the route only into a canvas of the table's width and height
(`hard_seam_taps_fit()`, `cudaMat.h`), padded rows or not. Any other canvas is rendered from the
seam map and the remap maps and gets the bytes it got before there were tables: the panorama over
black rows, for one of the panorama's width that is higher. Those kernels read the seam map by the
canvas's width too, so a canvas of another width is no more right than it was; see
[low-memory stitching](low-memory-stitching.md).

The other kernels stay for three more cases. A tap numbers eight cameras and the kernel is compiled
for two to eight, so `upload_hard_seam_taps()` returns no table for any other number, and an
N-camera stitcher of one camera or of more than eight renders from the seam map. Like
`upload_lone_taps()` it also returns none, and throws nothing, for a seam map or remap maps that
are not as a stitcher uploads them - a camera's two maps of different sizes, say - and a stitcher
over such maps is built as it was before there were tables. And the entry point is compiled from
the CUDA sources only, for the pixel pairs in `kHardSeamTaps` (`cudaMat.h`), which are the pairs
the other hard-seam kernels have. On the Vulkan backend that is no pair, and a stitcher whose
canvas type no frames can take the route into builds no table (`kHardSeamTapsInto`).

The table costs four bytes a canvas pixel on the device, in a stitcher built with a hard seam or
with a minimized blend that engages. A blend asked to minimize that falls back to the whole canvas
renders no hard baseline, and its stitcher uploads neither the seam map nor the table. The seam
map and the remap maps stay allocated beside the table for the fallback.

The kernel takes the frames as a parameter table and picks the one a tap names with
`pick_surface()` (`cudaUtils.cuh`), a field at a time. Assigning the surface whole under
`if (i == camera)` reads better, but for some camera counts the compiler turns that into one read
at an address worked out from the camera number, and a kernel parameter read at a run-time address
is first copied, all of it, into every thread's stack frame.

## Tests

`HardSeamTapsTest` in `//src/pano:blendRemapped_test`:

- The tapped kernel against `batched_remap_hard_seam_kernel_2()` and `..._n()` on the same frames,
  maps and seam map, byte for byte: every compiled pixel pair, N of 2 to 8, labels in any order,
  labels no camera owns, a non-zero default pixel, unmapped entries and entries outside the frame.
  Every pair launched there has to be one `kHardSeamTaps` names.
- Each stitcher built twice, with the table taken away from one, over a hard seam and over
  minimized alpha and Laplacian blends, standard and compact workspaces, both three-camera routes.
  The canvases start dirty and must come back the same.
- A hard seam's frames hold bits rather than colours, in the kernel comparisons and in the
  stitchers: hashed bytes, and one pixel in seven a negative zero, a quiet or a signalling NaN
  with a payload, an infinity or a denormal, as a float and as a half, and as bytes an alpha that
  is neither 0 nor 255. Both routes copy a pixel, so each of those has to come out as it went in.
  A minimized blend's frames stay colours: the blend reads them too, and the Laplacian kernels
  print a line for every alpha that is neither 0 nor 255.
- A table of no taps must leave black wherever the hard seam is all there is: the whole canvas, or
  under a minimized blend everything outside the region the blend writes. That shows the stitcher
  reads the table, which a comparison of two routes cannot. There is one such test for each
  stitcher and one for each three-camera route, over four pixel pairs, so a stitcher that stops
  asking for the table, or a pair `kHardSeamTaps` leaves out, fails the test of every stitcher it
  sends by the seam map.
- Frames wider than a tap can address must go by the seam map and give the same bytes.
- A seam map that stops short of the canvas is stretched over it before the two- and N-camera
  stitchers upload it, and the table has to come from the stretched map.
- A blend asked to minimize over a rig it cannot minimize over keeps no seam map and no table, and
  stitches what a blend that was never asked to does. It is refused in two ways, and both are
  tested: its region is most of the canvas, or the region is small and the hard baseline would
  leave holes outside it.
- A hard seam asked to minimize is a hard seam like any other, over a rig a blend minimizes over
  and over one no blend does: it keeps its table, reads it, and stitches the host's canvas.
- Each stitcher's hard seam against the canvas worked out on the host, which is the one check here
  that is not of one route against another: `uchar4`, `float4` and `half4` frames of bits, two
  cameras, three by both routes, and N of 1, 4, 8 and 9, of which 1 and 9 have no table.
- `hard_seam_taps_cover()` at its limits, the entry point refusing frames it cannot serve, a null
  frame array and a null table, and a table only for the numbers of cameras the kernel takes.
- No table and no exception from a seam map or remap maps that are not as a stitcher uploads them,
  and a stitcher over such maps built with its seam map and without a table.
