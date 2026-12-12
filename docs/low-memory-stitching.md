# Low-memory CUDA stitching

`CudaStitchPano`, `CudaStitchPano3`, and `CudaStitchPanoN` accept packed `CudaMat<Rgb10A2>` camera inputs with `half4` pipeline and compute types. Wrap existing pitched device surfaces with `SurfaceInfo` to avoid a full source-frame allocation. Batch images are contiguous at `pitch * height` bytes per image. Inputs must remain valid until work on the supplied stream completes; serialize calls on each context.

Remapping loads each packed source sample directly into FP16 compute scratch. R/G/B occupy bits 0–9, 10–19, and 20–29. Conversion preserves the staged path's float multiply by `255.0f / 1023.0f`, followed by round-to-nearest half conversion. Packed alpha is ignored: valid source samples receive alpha 255. Invalid mappings retain the selected remapper's existing behavior, including the distinct reference and fused three-camera routes. Existing half4 input calls remain available for unpack-then-remap callers.

For two 7680 × 4320 sources, eliminating the two half4 staging images saves exactly 530,841,600 bytes (506.25 MiB). Canvas resolution, remap coordinates, blend levels, and downstream grading are unchanged. No host readback is introduced.

## Compact workspace

The trailing constructor option `compact_workspace` defaults to false. When enabled, writable remap scratch is reused for Gaussian, Laplacian, blended, and reconstruction values after their last use. Arithmetic, precision, alpha, and pyramid levels are preserved. Intermediate pyramid display/dumps are unavailable because earlier values have been overwritten. The separate optimized low-level three-image blend API rejects compact contexts; panorama remap fusion uses the compatible blender.

A standard workspace no longer retains the intermediate pyramids either. The per-frame path fuses the Laplacian into the blend and the blend into the reconstruction, so nothing writes the Laplacian pyramids or the finer blended levels, and they are not allocated. `CudaStitchPano::dump_soft_blend_pyramid()` and the two-image `displayPyramids()` rebuild them on demand through `cudaMaterializeLaplacianPyramids()`, allocating as they go; that is exact at every level except 0 when `CudaStitchPano` had to alias the blend output onto image 1, which it does unless the canvas could take the blend directly. The dump has no `reconstruct` image for level 0: that is the canvas the caller was handed. The three- and N-image paths have no such rebuild, so their Laplacian panes are gone. None of this changes blended output.

A null output canvas requests managed output. Full-canvas soft blending with matching pipeline/compute types returns a non-owning view when compact mode is enabled or the trailing `process(..., borrow_workspace_output)` argument is true. The argument defaults to false, so standard-workspace callers retain owned output unless they opt in. For three cameras, it follows the existing `fused` argument and works with either remap route. Borrowing the standard workspace avoids a full-panorama allocation and device copy without changing the blend intermediates.

The view is valid until the next process call or context destruction. Consume it on the producing stream before reuse; retaining its `unique_ptr` does not retain the scratch storage. Hard seams, minimized blending, and different pipeline/compute types return owned output. An explicitly supplied output always takes precedence. `CudaMat::owns_memory()` distinguishes the two: retain and reuse owned output to avoid per-frame allocation, and discard borrowed wrappers before the stitcher is reused or destroyed.

Owned output does not cost a device copy either when the blend can address the canvas the way it addresses its own scratch: matching pipeline/compute types, full-canvas soft blending, and a canvas of the panorama's size whose rows have no padding (`is_flat_like()` in `cudaMat.h`). The blend then writes the canvas directly, in both blend modes and both workspaces. The scratch it would have written then stays clean and its per-frame clear is skipped as well, with one exception: a compact Laplacian blend still runs in place over the first image's pyramid, so its buffer is cleared as before. That scratch is the first remap buffer in the two- and three-camera stitchers and in a compact N-camera workspace; a standard N-camera workspace blends into a buffer no remap reads, which was never cleared. A canvas with a padded pitch or of another size, minimized blending and mixed pixel types still blend in scratch and copy. Which route a frame takes can change from one call to the next; the pixels do not.

A canvas of another size is supported for full-canvas soft blending only. The copy there takes what fits, from the top left corner, and leaves the rest of a larger canvas as it was. A hard seam and a minimized blend need a canvas of the panorama's width and height; padded rows are fine. Both render hard-seam pixels over the whole canvas, and those kernels read a canvas pixel's seam label at `y * canvas_width + x` from a label map of the panorama's size. On a canvas of another width every row after the first reads other pixels' labels and takes the wrong camera, or black; on a canvas with more pixels than the panorama the read can run past the end of the map. `process()` checks the canvas's batch size and nothing else.

One mixed pair does without the copy as well: a `uchar4` canvas over `float3`, `float4`, `half3` or `half4` compute, when the canvas is exactly the size of the panorama (`blend_converts_to()` in `cudaMat.h`). The copy's only work there is to convert each pixel, so the blend's last kernel does it instead: it applies the same cast to the same rounded value and stores the result in the canvas, through the `cudaBatchedLaplacianBlendToCanvas*` and `cudaBatchedAlphaBlendToCanvas*` entry points. The canvas is addressed a pixel at a time, as the copy addressed it, so its rows may be padded. The scratch the blend would have written stays clean here too. A canvas of any other size, and a minimized blend, keep the copy. These entry points exist where the kernels are built from the CUDA sources; the Vulkan backend always copies.

`CudaMat` constructors accept a trailing `std::optional<cudaStream_t>`. Omitting it
or passing `std::nullopt` preserves synchronous `cudaMalloc`/`cudaFree` behavior.
Supplying a stream uses `cudaMallocAsync`/`cudaFreeAsync`; an explicitly supplied
default stream (`cudaStream_t{}` or `nullptr`) also selects the async APIs.
For example, `CudaMat<half4>(batch, width, height, 1, stream)` allocates on `stream`.
Keep that stream alive until the matrix is destroyed, and order any access from
other streams after allocation and before release. CPU-image constructors and
`download()` wait for their host copies to finish. `upload()` without an override
uses the matrix's stream; for an async matrix, keep the source image alive until
the upload completes. Borrowed matrices never free their pointers.

All three panorama paths pass their processing stream when allocating managed
output (and when wrapping borrowed output for download). Destroy owned managed
outputs before destroying that stream. Blend pyramids and pointer tables allocate
on their processing stream. Blend contexts record completion events and order
their async cleanup after the last call, so contexts can outlive caller streams.
Successive calls on a context must use the same stream or establish an explicit
GPU dependency before switching streams; a host mutex alone does not order work
already queued on different streams.
The low-level wrappers returning CPU images still wait for their output copies;
the functions returning device output remain asynchronous.

Low-level blend contexts expose `reuseInputs`. Their input images must be writable and refilled before each call. Two-/three-image contexts retain their established input-pointer lifetime contract; N-image contexts rebind inputs on each call. Context calls must be serialized. Outputs may alias the supported input scratch or use separate allocations.

They also expose `imageExtents`, one rectangle per image, for a caller that knows an image is zero outside it on every call. The context then builds that image's Gaussian levels only inside the rectangle, halved level by level: a 2x2 block of zeros averages to the zero the level buffer was allocated with, so the result is bit-identical and the downsample skips the rest. The stitchers pass each camera's remap footprint, which on a four-camera rig is 40% of the canvas. Set the extents before the first blend; they default to the whole image.

Of the caller's images a compact context writes over the first and no other: the blend and the reconstruction run in place over that image and its pyramid. The other images are only read, and their pyramid levels are written by the downsample alone, inside each image's extent. So the first image's levels are built whole whatever its extent, and the stitchers clear only that image's scratch between frames, outside its footprint. The other buffers keep the zeros their first clear left.

## Validation

`rgb10Remap_test` compares packed and staged FP16 images byte-for-byte across pitched, batched inputs, all channel codes, packed alpha values, odd sizes, offsets, invalid coordinates, hard/soft seams, full/minimized blending, compact/standard storage, repeated frames, and 2/3/N cameras. Three-camera parity covers both remap routes. Compact blend tests also compare float and half precision and alternating output allocations. Run with Compute Sanitizer memcheck to check device accesses.

Panorama output tests compare standard borrowed output with owned output byte for byte across 2/3/N cameras, float4/half4, hard/soft seams, repeated frames and both three-camera remap routes. They also check minimized fallback ownership and preservation of explicitly supplied canvases. A second set runs a frame down each output route - written directly, borrowed, copied to a padded canvas, copied to a larger canvas - after an earlier frame down each of the four, and requires the same bytes from all sixteen orders. The padded and the larger canvas start out filled, and the fill has to survive wherever the panorama does not go. A third does the same for an 8-bit canvas over floating-point compute: a canvas that fits, one with padded rows, the managed one and one larger than the panorama, in all sixteen orders, with nothing written outside the panorama. Below the stitchers, `cudaBlend_test` compares a canvas the blend wrote with one `copy_roi_batched()` filled from the flat blend, byte for byte, for two, three and N images, float and half, three and four channels, alpha and one to six levels, both workspaces.

`cudaBlend_test` checks that extents change no output bit for 2/3/N images, RGB/RGBA, float/half and standard/compact contexts at one, two and six levels. At two and six levels every image takes each of six extents in turn: three with odd and even edges, a single pixel, one that overhangs the image and one that misses it. It also checks that a level is written inside its halved extent and nowhere else, and that a compact context leaves every image but the first as it found it.
