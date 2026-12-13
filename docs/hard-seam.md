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
three-camera reference route does in one launch what took a canvas clear and three. That clear
covered the whole buffer, so on that route the bytes between the rows of a padded canvas used to
come back zero. The tapped kernel stores pixels and nothing else, and leaves those bytes as the
caller handed them in, as the fused route and the other two stitchers always have. No pixel
changes.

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
canvas's width too, so a canvas of another width is no more right than it was. And all but the
three-camera reference route read a label for every canvas pixel before they look at a camera's
grid, so for the rows of a higher canvas they read past the end of the seam map, as they did
before: the rows come out black because they are outside every grid, whatever the label read
there. See [low-memory stitching](low-memory-stitching.md).

A table is the size of the seam map it is built from, so a seam map that is not the panorama's
width and height would give a table no canvas of the stitcher's own could take. The three-camera
stitcher uploads its seam map as it is handed; the other two stretch a smaller one to the canvas
first and, in a build without assertions, keep a larger one. Over such a map a stitcher builds no
table (`hard_seam_taps_would_fit()`, `cudaMat.h`) and renders from the seam map, as before.

The other kernels also stay for a stitcher that has no table. A tap numbers eight cameras and the
kernel is compiled for two to eight, so `upload_hard_seam_taps()` returns no table for any other
number, and an N-camera stitcher of one camera or of more than eight renders from the seam map.
Like `upload_lone_taps()` it also returns none, and throws nothing, for a seam map or remap maps
that are not as a stitcher uploads them - a camera's two maps of different sizes, say, or a seam
map that is a view of a wider one and so not one run of rows - and a stitcher over such maps is
built as it was before there were tables. The same goes for a table the device will not take: when
the allocation or the copy fails there is no table, and where no CUDA error was pending the failure
leaves none behind for the first frame's remap to report as its own. A stitcher that goes without
its table for either reason has an ok status and stitches the same bytes, so unless it was built
quiet it prints one line saying so (`note_missing_tap_table()`, `cudaMat.h`), as it does for the
blend's table. Over a seam map that is not the canvas's size it prints the line too, and there the
line gives the seam map's size as the reason, not the device or the maps, and says that frames
take the older route, which reads the seam map by the canvas's width and height. That is more
than slower in two cases, both as they were before there were tables. A map with fewer entries
than the canvas, which only the three-camera stitcher lets it have, is read past its end. And a
map of another width is read sheared, each row starting where the one before ran out, so the
seams drawn are not the map's: over a map a column wider, a vertical seam moves a column to the
right on every row. A map of the canvas's width that is higher is read cut to the canvas, and
there the route is only slower. A stitcher whose number of cameras never has a table prints
nothing. No stitcher has this table and the blend's. And the entry point is compiled from the CUDA
sources only, for the pixel pairs in `kHardSeamTaps` (`cudaMat.h`), which are the pairs the other
hard-seam kernels have. On the Vulkan backend that is no pair, and a stitcher whose canvas type no
frames can take the route into builds no table (`kHardSeamTapsInto`).

Each constructor asks the device for the table last, after the seam map, the scratch buffers and
mask of a blend that minimizes and the remap maps, and after the pyramid levels of a minimized
Laplacian blend of more than one level. The first blend used to allocate those; the constructor
now asks for them ahead of the table (`allocate_levels_ahead()`, see
[building the pyramid from the camera frames](laplacian-throughput.md#building-the-pyramid-from-the-camera-frames)).
No constructor checks the allocations of its `CudaMat`s, which is all of the buffers and maps in
the two- and three-camera stitchers; the N-camera one's mask and device arrays are plain
allocations, which it does check, failing with a status; and a pyramid level the device refuses
is left to the first frame, which asks again and returns the error. A device with room for
everything the constructor asks for but the table then refuses the table, which a stitcher can
go without, and not a buffer it cannot. That is as far as the order reaches. On the frame route
two requests come after the constructor: the canvas `process()` allocates, on every call, for a
caller that hands it none (a hard seam and a minimized blend never borrow one from the
workspace), and, in the N-camera stitcher, the blend context's table of level pointers at the
first Laplacian blend of one level, eight bytes a camera (`d_levelPtrs`, `cudaBlendN.h`); a
blend of more than one level asks for it with its levels. The two-camera stitcher's
`dump_soft_blend_pyramid()`, a diagnostic and not a frame, allocates after the constructor as
well. A device that has room for the table and then not for one of those has given the table
its four bytes a pixel and fails the frame with an error, where the same stitcher without a
table would have stitched. Measured with the device capped at everything a stitcher asks for
through its first frame less half a table, for a hard seam and a minimized three-level blend,
with two cameras, three on either route, and N of two and four. Handed a canvas, every one of
them loses its table and nothing else. Handed none, every one of them keeps its table and fails
its first frame, the canvas refused.

The table costs four bytes a canvas pixel on the device, in a stitcher built with a hard seam or
with a minimized blend that engages, in a compact workspace as in a standard one. A blend asked to
minimize that falls back to the whole canvas renders no hard baseline, and its stitcher uploads
neither the seam map nor the table. The seam map and the remap maps stay allocated beside the table
for the fallback.

Building it takes host memory for as long as the constructor runs: a byte a canvas pixel for the
camera that owns each pixel and four for the table before it is uploaded, both freed on return.
At 14468x4190 that is 289 MiB on the host next to the 231 MiB the table takes on the device. On a
Jetson the two are the same RAM, so construction peaks nine bytes a pixel (520 MiB there) above a
stitcher without the table and settles at four.

The kernel takes the frames as a parameter table and picks the one a tap names with
`pick_surface()` (`cudaUtils.cuh`), a field at a time. Assigning the surface whole under
`if (i == camera)` reads better, but for some camera counts the compiler turns that into one read
at an address worked out from the camera number, and a kernel parameter read at a run-time address
is first copied, all of it, into every thread's stack frame.

## Tests

`HardSeamTapsTest` in `//src/pano:blendRemapped_test`:

- The tapped kernel against `batched_remap_hard_seam_kernel_2()` and `..._n()` on the same frames,
  maps and seam map, byte for byte: all nine pixel pairs at two cameras and six at 2 to 8 (the
  N-camera kernel is not compiled for the one-channel types), labels in any order, labels no
  camera owns, a non-zero default pixel, unmapped entries and entries outside the frame. Every
  pair launched there has to be one `kHardSeamTaps` names.
- The tapped kernel against its table. Those comparisons build their tables with
  `upload_hard_seam_taps()`, which writes no tap the kernel has to turn down. This one writes the
  table by hand and works the canvas out on the host from the table and the frames: the pixel a
  tap names, and the default pixel for no tap, for another word with its sign bit set, for a
  camera the launch does not have and for a column or a row outside that camera's frame. All nine
  pairs at every count from two to eight, so each of the 63 kernels is launched, and frames are
  handed in for all eight cameras whatever the count, so a kernel launched for another count, or
  one that reads a camera it was not given, shows a pixel where the default belongs or the other
  way round.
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
- Frames a tap cannot address, the first camera's too wide or the last one's too high, must go by
  the seam map and give the same bytes. A stitcher handed such frames and ordinary ones in turn
  takes the right route for each call: with a table of no taps it leaves black for the ordinary
  ones and the seam map's bytes for the others.
- A canvas that is not the table's size goes by the seam map, through every stitcher and both
  three-camera routes, for a hard seam and under a minimized blend. There are three, which differ
  from the table in height alone, in width alone and in both: one of the panorama's width with a
  row more, which has to come back as the panorama over a black row, one a column narrower, and
  one a column wider and a row shorter. A stitcher with its table, one without and one with a
  table of no taps have to write the same bytes there; read, that last table would leave the
  canvas black.
- A canvas of the panorama's size with padded rows is rendered from the table, pixel for pixel
  what the seam map gives, and the bytes between its rows are not written.
- A hard seam under `max_output_width`: the table comes from the scaled maps and seam map, is the
  scaled canvas's size, is read, and gives the seam map's bytes.
- A seam map that stops short of the canvas is stretched over it before the two- and N-camera
  stitchers upload it, and the table has to come from the stretched map and be the canvas's size.
  Every comparison of a stitcher with its table against one without checks that size first, since
  two tables of another size are not read and compare equal.
- A seam map that is not the canvas's size gets no table, whether it is the height or the width
  that differs. Over a map two rows higher and over one a column wider, the three-camera stitcher
  on both routes, and the other two in a build without assertions, are built with the seam map
  alone, print the line with the seam map's size as its reason, and return the bytes of a
  stitcher over the canvas-sized map the kernels read the larger one as: the higher map cut to
  the canvas, and the wider one sheared, since they find a label by the canvas's width.
  `hard_seam_taps_would_fit()` is also asked on the host about canvases a column and a row either
  side of the seam map's size, and about two of the seam map's area in another shape. The line is
  held whole, to its last word: the seam map's own width and height, four bytes a pixel of it, the
  reason, and what it says of the frames. The baseline under a minimized blend meets a seam map of
  another size in the two cases tested here, and there may be others. A three-camera stitcher that
  minimizes its blend over a seam map two rows short of the canvas keeps the map and builds no
  table. So does a stitcher that minimizes over a seam map a column wider: three cameras in any
  build, the other two in a build without assertions. With the seams in the middle of the canvas
  no blend minimizes over a wider map, since no camera's grid has the extra column; with the seams
  within 128 columns of the right edge, which is how far either side of them a blend writes, the
  column is inside what the blend writes and nothing asks a grid for it. Neither case is handed a
  frame. The kernels would read labels past the end of the short map. Over the wider one the
  region the blend writes ends a column past the canvas, where the copy into the canvas stops, and
  the baseline under it reads the map sheared while the blend's mask is cut from the map as it is.
- A blend asked to minimize over a rig it cannot minimize over keeps no seam map and no table, and
  stitches what a blend that was never asked to does. It is refused in two ways, and both are
  tested: its region is most of the canvas, or the region is small and the hard baseline would
  leave holes outside it.
- A hard seam asked to minimize is a hard seam like any other, over a rig a blend minimizes over
  and over one no blend does: it keeps its table, reads it, and stitches the host's canvas.
- Each stitcher's hard seam against the canvas worked out on the host, which is the one check here
  that is not of one route against another: `uchar4`, `float4` and `half4` frames of bits, two
  cameras, three by both routes, and N of 1, 4, 8 and 9, of which 1 and 9 have no table.
- `hard_seam_taps_cover()` at its limits for each of the frames it is asked about, in width and in
  height, and not for the frame after them; the entry point refusing frames it cannot serve, a
  null frame array and a null table, and a table only for the numbers of cameras the kernel takes.
- No table and no exception from a seam map or remap maps that are not as a stitcher uploads them,
  a seam map that is a view of a wider one included, and a stitcher over such maps built with its
  seam map and without a table, for a hard seam and for the baseline of a minimized blend. It
  prints the line that says so unless it was built quiet, and that line is held whole too: the
  size of the seam map the stitcher kept at four bytes a pixel, the device or the maps as the
  reason, the slower route, and no word of a seam map's size or of how frames read one. Under a
  minimized blend that size is not the blend region's, and over a seam map short of the canvas,
  which the two- and N-camera stitchers stretch, it is the stretched map's and not that of the
  map handed in. A blend minimizes over such maps where the camera that has them owns nothing
  outside what the blend writes: a camera between the seams of three or of four, and the second
  of two on the rig with its seam by the right edge. A stitcher that has its table, and an
  N-camera one of one camera or of nine, print nothing about a table.
- In `cudaPano_test`, `cudaPano3_test` and `cudaPanoN_test`, the tests that hold unmapped samples
  to black on a canvas nobody cleared run each stitcher twice, with its table and with the table
  taken away, so the tapped kernel and the kernels that go by the seam map are both held to it.
  Whether a stitcher had a table to take away is compared with `kHardSeamTapsInto`, so on a
  backend that reads none the tests expect none.
