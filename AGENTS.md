# Repository Guidelines

## Worktrees
- Start new work in a Git worktree that is a sibling of this checkout, never inside it: `git worktree add -b <task> ../hm-cupano-<task>`.
- If this checkout is already a worktree, keep the work here rather than nesting another one. Check with `[ "$(git rev-parse --git-dir)" != "$(git rev-parse --git-common-dir)" ]`.
- Leave the primary checkout (usually on `master`) unmodified; use it to fetch, compare revisions and review. An explicit instruction to work elsewhere wins.
- There is no `.bazelignore` here, so a worktree anywhere under the repository root adds a second set of `BUILD.bazel` files to `//...` and breaks `bazelisk build //...`.
- Bazel keys its output base on the workspace path, so each worktree builds cold and keeps its own `bazel-*` symlinks.
- Place the worktree under `src/` next to the other checkouts, not in `/tmp`: a worktree whose parent repository directory disappears leaves a dead `gitdir:` pointer and an unusable tree.
- Remove the worktree once its branch merges (`git worktree remove ../hm-cupano-<task>`), and run `git worktree prune` if the directory was deleted by hand, otherwise the stale entry keeps its branch locked.

## Project Structure & Modules
- `src/`: C++/CUDA sources
  - `cuda/`: CUDA kernels and headers
  - `pano/`: panorama logic and public library targets
  - `utils/`: OpenGL/IO helpers
  - `stable/`: stabilization code
- `tests/`: runnable sample/test binaries (Bazel `cc_binary`) and GTest targets under `src/*`.
- `scripts/`: setup and tooling (e.g., `install_bazelisk.sh`, `create_control_points.py`).
- Bazel files: `MODULE.bazel` (Bazel 9; `.bazelversion` pins the release), `BUILD.bazel` files under dirs.
- Other: `assets/` sample images, `.clang-format` style, root `Makefile` for common Bazel workflows.

## Inbclusiveness
- Changes in any of cudaPano, cudaPano3, or cudaPanoN (or any of its dependent code and/or kernels) should be propagated to the other two (all three) in order to keep them all in lock-step.  This includes all changes, including but not limited to, structural, mathematical, or performance and kernel fusing).


## Build, Test, Run
- Install Bazelisk: `./scripts/install_bazelisk.sh` (Linux x86_64/aarch64).
- Debug build all: `make debug` (or `make bld`).
- Optimized build: `make perf`.
- Clean: `make clean` (or `make expunge` for a full clean).
- Specific targets: `bazelisk build //src/pano:cuda_pano`.
- GTest targets: `bazelisk test //src/pano:cudaPano3_test //src/cuda:cudaBlend3_test`.
- Stitching demo (after build): `./bazel-bin/tests/test_cuda_blend --show --perf --output=out.png --directory=<data_dir>` or `./laplacian_blend.sh <data_dir>`.

## Coding Style & Conventions
- Language: C++17 (most), CUDA C++14 in kernels.
- Formatting: enforce `.clang-format` (2-space indent, 120 cols, include sorting, left-aligned `*`). Run `clang-format -i` on touched files.
- Includes: use Bazel `include_prefix` paths (e.g., `#include <cupano/pano/cudaPano.h>`).
- Naming: follow existing patterns (camelCase for files like `cudaBlendShow.cpp`, `_test.cpp` for tests, Bazel targets `snake_case`).

## Testing Guidelines
- Framework: GoogleTest for `cc_test` under `src/*`.
- Test files: name `*_test.cpp` colocated with code (e.g., `src/cuda/cudaBlend3_test.cpp`).
- Run: `bazelisk test //src/...` or execute binaries in `tests/` from `bazel-bin/tests/` with flags.
- The FPGA tests under `src/fpga` are tagged `manual`: `//src/...` neither builds nor runs them, and a failure there does not hold a change to anything else. A change under `src/fpga` runs them by name, with the line in `src/fpga/README.md`. The FPGA libraries are not tagged and still build with `//src/...`.
- Visual checks: include output image diffs when relevant.

## Commit & PR Guidelines
- Commits: present tense, concise scope prefix (`cuda:`, `pano:`, `utils:`), e.g., `cuda: optimize laplacian blend path`.
- PRs: describe motivation, key changes, performance impact; link issues; include commands used to build/test and sample outputs (images if visual).
- CI expectation: all Bazel builds/tests pass for both x86_64 (`--cpu=k8`) and aarch64 when applicable.

### Task -> PR review cycle
These rules are shared with `hstream`; keep them in sync with that repository's `AGENTS.md`.

- Implementation completion: after implementing and validating a change, commit it, open or update a
  ready-for-review PR, and complete the review/fix cycle below without waiting for a separate request.
  Apply this to every repository changed. Leave PRs open for review; do not merge unless requested.
  An explicit instruction to keep work local or skip PRs/reviews overrides this default.
- PR default: open normal (ready-for-review) PRs. Only open draft PRs when explicitly requested.
- Review cycle: after opening a PR, ask two reviewer subagents to review the current PR in parallel
  when the subagent tool is available. Spawn them from your own agent type, at the highest reasoning
  effort that type offers. Never launch another vendor's agent to review: its quota belongs to a tool
  the running agent is not, and spending it is not yours to decide. Address actionable findings, then
  ask another two reviewers of the same kind to review the updated PR. Repeat this review/fix cycle
  until reviewers report no necessary fixes or only non-blocking suggestions remain; if reviewers or
  tools are unavailable or repeatedly stall, document that limitation and the completed validation
  instead of blocking indefinitely. Summarize each round's findings, fixes, and remaining risks in the
  PR or handoff. Documentation-only and code-comment-only fixes, the commit message and the PR
  description among them, do not need another review round and can be applied directly. When review
  cycles are complete, add the comment "Review cycles complete" to the PR.
- Dependency repins: PRs or follow-up updates that only change dependency commit pins do not require a
  new review cycle. This exemption also applies in related repositories. Keep the required build/test
  validation and record the dependency revisions in the PR.
- Whenever referencing a PR, always write out its full URL visibly, including in progress updates and
  final responses. A PR number or linked label alone is insufficient.
- Companion PR links must be informational: use `Related PR:` or `Companion PR:` followed by the full
  URL. Never introduce them with GitHub closing keywords (`close`/`closes`/`closed`, `fix`/`fixes`/`fixed`,
  `resolve`/`resolves`/`resolved`), even with punctuation: `fix:` can close the referenced PR when the
  containing PR merges. Reserve closing directives for targets explicitly intended to close. Before
  publishing, updating or merging a PR, check its title, description and commit/squash/merge messages
  for accidental closing directives; companion PRs must remain open for their own merge.
- No AI attribution anywhere a PR is visible: titles, descriptions, commit messages, and PR comments.
  Drop generated-by footers, `Co-Authored-By` lines naming a model, and any mention of assistants,
  agents, or subagent reviews. Describe the change and how it was checked, not what produced it.
- Write like a person, not a manual. Short, direct sentences about this code and what it does; concrete
  numbers and file names over general principles. Skip the marketing adjectives, the tidy bullet triples,
  the bold section labels on every line, and the summary paragraph that repeats what was just said.
- Visual changes: include clearly labeled before-and-after images in the PR description. Host them
  externally (for example, in a Gist); never commit image files or add them to this repository's Git tree.
- Related repositories: changes needed in `hstream`, `HockeyMON` and `jetson-utils` may be made in their
  respective repositories and submitted as PRs. If a repository is a fork, target `master` in the user's
  fork; otherwise, target `master` in that repository. Apply the same review/fix iteration requirements
  to each PR. Those review cycles may run in parallel with continued work here.

## Environment & Dependencies
- Requires NVIDIA CUDA toolkit/driver and OpenCV dev headers (`/usr/include` by default).
- External tools for config: Hugin/Enblend (`sudo apt-get install hugin hugin-tools enblend`).
- Generate control points: `python scripts/create_control_points.py <left.mp4> <right.mp4>` before running demos.

## Blend modes
- `CudaStitchPano`, `CudaStitchPano3` and `CudaStitchPanoN` take a `BlendSettings` (`src/pano/blendMode.h`) where they used to take `int num_levels`. It converts implicitly from `int`, so existing callers keep compiling and keep the convention that `0` means a hard seam. `BlendSettings::Alpha(fraction)` selects a feathered crossfade instead of the Laplacian pyramid.
- Alpha mode is level 0 of the Laplacian blend run once at full resolution: same kernels, same mask layout, no pyramid and no per-frame scratch (the N path keeps one device pointer table built at construction). The feathered weight field is built on the CPU at construction by `src/pano/featherMask.h` and mirrored in `cupano/feather.py`; with the default exact distance transform the two agree bit for bit or to a float or two (the script takes 2e-7), verified by `scripts/compare_feather_parity.py --all` rather than by construction. OpenCV's exact distance transform is not reproducible run to run, and its `cv::divide` is not correctly rounded in every build (4.8 on aarch64) where numpy's is, so bit-identity is not something either side can promise.
- The weight field needs a signed distance, not `distanceTransform(label == i)` — the seam labels are a total partition, so an unsigned distance normalizes back to a hard seam. The crossfade radius is capped **per pixel** at `min{ max(2*coverage_i, 2*outside_i - 1) : coverage_i > 0 }`, the widest radius under which every camera either has the depth to survive its own taper or is too far away to reach; a global cap collapses to zero on real rigs, "covered by >= 2 cameras" is wrong for N > 2, and testing reach against the *requested* radius is circular and collapses a 400 px seam to 4 px. The field is normalized on the host, because only `BatchedBlendKernelN` normalizes unconditionally, and a pixel's only contributor is set to exactly one afterwards: `cv::divide` is not exact in every OpenCV build (4.8 on aarch64), and the two- and three-image kernels and their lone-tap tables compare a weight with one. See `docs/alpha-blend-mode.md`.
- A full-canvas alpha blend, and a one-level Laplacian, do not remap first. `cudaBatchedAlphaBlendRemapped{,3,N}` hand the blend kernel each camera as a `RemapSource`, and `remapped_pixel()` (`cudaUtils.cuh`) fetches pixels through the maps exactly as `BatchedRemapKernelExOffset` would have stored them; a change to how a remap kernel treats unmapped or out-of-frame entries has to be made there too. Where one camera has all the weight the kernel reads a lone-tap table instead (`cudaLoneTaps()`, one `int` per canvas pixel, built at construction): which camera and which frame pixel. Same bytes as remap-then-blend; `blendRemapped_test` takes the table away from a second stitcher and compares. A stitcher builds the table (`cudaBlendLoneTaps`, four bytes per canvas pixel) only for a soft blend of the whole canvas whose pixel types have a pair (`kStitcherAlphaBlendRemaps`) and whose maps `upload_lone_taps()` can read as they are uploaded, and a frame takes the route when the table exists and its own pixel type is in `kAlphaBlendRemaps`. Minimized blends, other pairs and the Vulkan backend remap first and build no table; a blend that was asked to minimize and found no region to counts as whole-canvas in all three stitchers. A stitcher the device refuses the table, or whose maps the uploader cannot read, also remaps first: its status stays ok, the refusal leaves no CUDA error behind unless one was already pending, and unless it is quiet it prints one line (`note_missing_tap_table()`). All three constructors ask the device for the table last, after scratch buffers and remap maps whose allocations they do not check and after a pyramid's levels (below), so that a device with room for all but the table refuses the table. A canvas `process()` allocates for a caller that hands it none still comes after the table.
- The route writes the canvas where the canvas can take the result (`blend_converts_to()`, `is_flat_like()`, a borrowed canvas included); otherwise it stages the result in the first scratch buffer (`cudaFull1`, `cudaFull0`, `cudaBlendOut`) and copies, except into a borrowed canvas that is a view of that buffer in another shape (a seam image that is not the canvas's size), which is returned as it is. Only a frame that staged or borrowed sets `blend_wrote_scratch`, and with N cameras only in a compact workspace, where `cudaBlendOut` is the first remap buffer. Nothing else in the workspace is written, except by a compact pyramid (below).
- Such a stitcher keeps no remapped frame, so the two-camera pyramid dump also takes the frames: `dump_soft_blend_pyramid(image1, image2, directory, stream)` sets the table and the blend context aside, remaps and blends once in a context of its own, and puts both back, also when it fails. For the scratch buffers that dump is a process call: an output borrowed from the workspace is overwritten. The dump without frames refuses on a stitcher that has remapped nothing, and after a dump with frames until another frame has been remapped (`scratch_holds_dumped_frames`).
- A hard seam, and the hard baseline under a minimized blend, read a lone-tap table of the seam map in place of the map and the remap maps. `upload_hard_seam_taps()` builds it at construction, in a stitcher with a hard seam or a minimized blend that engages (four bytes a canvas pixel on the device, and five more on the host until the constructor returns), and `batched_remap_hard_seam_taps()` reads the tap and then the frame pixel, one launch for two to eight cameras. Same bytes as `batched_remap_hard_seam_kernel_2()`, `..._n()` and the three-camera hard seams, which stay as the fallback for frames wider or higher than 16384 (`hard_seam_taps_cover()`), a canvas that is not the table's width and height (`hard_seam_taps_fit()`; both are checked on every call), N-camera stitchers of one camera or more than eight, stitchers whose seam map or remap maps `upload_hard_seam_taps()` cannot read as they are uploaded, whose seam map is not the canvas's size (`hard_seam_taps_would_fit()`) or whose table the device has no memory for (unless built quiet, such a stitcher prints one line saying it goes without and why, `note_missing_tap_table()`), and the Vulkan backend (`kHardSeamTaps`); a change to what those kernels write has to be made in both. All three constructors ask the device for this table last, after the seam map, a minimized blend's scratch buffers and the remap maps, `CudaMat`s whose allocations they do not check, so that a device with room for those and not the table refuses the table. On the frame route, what a stitcher allocates after construction still comes after the table: a canvas `process()` allocates for a caller that hands it none. A minimized Laplacian's pyramid levels are asked for at construction, before the table (below). The two-camera `dump_soft_blend_pyramid()`, a diagnostic and not a frame, allocates after construction as well: the pyramids it rebuilds and, where it is handed frames, a canvas and a blend context of its own. A kernel that takes one `CudaSurface` out of a parameter table by a run-time index uses `pick_surface()` (`cudaUtils.cuh`): assigning the struct whole under `if (i == camera)` can put the entire table on every thread's stack. See `docs/hard-seam.md`.
- A Laplacian of more than one level does not remap first either. `cudaBatchedLaplacianBlendRemapped{,3,N}` and `...RemappedToCanvas{,3,N}` build level 1 with `FusedBatchedDownsampleRemappedKernel{,3,N}`, which averages each 2x2 block through `remapped_pixel()`, and produce level 0 with `FusedBatchedLaplacianBlendReconstructRemappedKernel{,3,N}` (standard workspace) or `FusedBatchedLaplacianBlendRemappedKernel{,3,N}` (compact), which read the lone-tap table and the one frame pixel it names. Level 1 is the bytes the flat downsample makes of the remapped buffers; every level above 1 is built, and every level above 0 blended, by the flat code. The two- and three-camera kernels share their pixel functions with the flat kernels; the N kernels have copies, because a shared body changed the code of the flat N kernels that carry the Orin launch bounds. `FusedBatchedDownsampleRemappedKernelN` repeats the body of `FusedBatchedDownsampleKernelN`, and `upsample_taps_n()`, `laplacian_pixel_n()` and `blend_laplacian_pixel_n_remapped()` between them repeat `blend_laplacian_pixel_n()`. Change each with the flat code it repeats; `cudaBlend_test` holds the two to the same bytes. A two- or three-camera context serves flat calls or gathered ones, not both, and a compact gathered context blends level 0 into the scratch buffer the caller passes. The stitchers pass the first one, so a compact pyramid writes it on every frame, wherever the result goes, and sets `blend_wrote_scratch` on every frame. A stitcher on this route keeps no remapped frames either, so its pyramid dump has to be given them: `dump_soft_blend_pyramid(image1, image2, directory, stream)`. See `docs/laplacian-throughput.md`.
- A stitcher with a Laplacian asks the device for the pyramid's levels at construction, before either tap table (`allocate_levels_ahead()`, `cudaMat.h`), where the first frame used to allocate them (one level has none, and the N context its table of level pointers): a table given at construction and a level refused at the first frame would stop a device that has room for the pyramid and not for both, and that device has to lose the table instead. It calls `allocateLevels()` of the blend context, which the first blend calls too and which leaves alone a buffer that is there, so buffers, sizes and `allocation_size` are unchanged and the first frame allocates nothing. The levels are asked for in the default stream's order, so it then waits for that stream: the dependency a first frame on another stream needs. Keep it in all three constructors and ahead of both tables. A level refused at construction is cleared from the CUDA error state and left to the first frame, which asks again and returns the error. `cudaBatchedLaplacianBlendOptimized3` keeps other buffers and refuses a context whose levels were asked for ahead until a reference blend has run on it, and one that blends cameras through their maps for good. A context holds to the channel count its levels were sized for, whether a request ahead, a reference blend or the optimized blender sized them: a blend at another returns `cudaErrorInvalidValue`, and so does `cudaMaterializeLaplacianPyramids()`. The three-camera and N contexts lower their level count to what the image has room for when the levels are sized (`levelsThatFit()`), and a first blend that was not asked ahead reads the lowered count: a compact context it lowers to one level takes no scratch buffer. The order ends with the constructor: a canvas `process()` allocates for a caller that hands it none still comes after the tables, and a device with room for the table and then none for that canvas fails the frame.

## Low-memory panorama paths
- `CudaStitchPano`, `CudaStitchPano3`, and `CudaStitchPanoN` accept opt-in `compact_workspace=false`. It reuses writable remap scratch through Gaussian, Laplacian, blend, and reconstruction lifetimes without changing precision, dimensions, pyramid levels, or arithmetic.
- Low-level blend contexts expose `reuseInputs`; callers must refill writable input storage before each call and serialize context use. Intermediate pyramids no longer retain their original meanings; diagnostic display/dump entry points reject compact mode.
- A null panorama output requests managed allocation. With equal pipeline/compute pixel types and full-canvas soft blending, compact mode or the trailing `process(..., borrow_workspace_output=true)` request borrows workspace output; the returned `CudaMat` is a non-owning view valid until the next process call or stitcher destruction (the two-camera pyramid dump that takes frames counts as a process call). Consume on the same stream; do not retain across reloads. Hard seams, minimized blending and mixed pixel types return owned output; explicitly supplied canvases take precedence. Standard workspace keeps owned output by default. The three-camera borrow flag follows `fused` and supports both remap routes.
- Under the same conditions an owned or supplied canvas of the panorama's size with unpadded rows (`is_flat_like()`) is written by the blend directly, with no copy from the workspace; a padded canvas, or one of another size, blends in scratch and copies. The remap scratch the blend would have written (`cudaFull1`, `cudaFull0`, or `cudaFull[0]` in a compact N workspace) is then left clean, except by a compact Laplacian blend of more than one level, which still runs in place over the first image and its pyramid; `blend_wrote_scratch` tells the next frame whether to clear it.
- A `uchar4` canvas over `float3`/`float4`/`half3` compute that is exactly the panorama's size is also written by the blend (`blend_converts_to()`): the last kernel casts each pixel as the copy would have and stores it through the `...ToCanvas` blend entry points, padded rows or not. Any other canvas size and minimized blending keep the scratch-then-copy route. A compact Laplacian blend of more than one level still writes the first camera's scratch on this route. CUDA/HIP sources only; the Vulkan mirror has no such entry points, so the stitchers reach them behind `kBlendConvertsTo`. The blend kernels are built and tested for `half4` too, but no stitcher with `uchar4` inputs links over `half4` yet (there is no `uchar4`-to-`half4` remap), and the three-camera one links over `float4` and `half3` only.
- A canvas of another size is only right for full-canvas soft blending. A hard seam, and the hard-seam baseline a minimized blend lays under its ROI, read each canvas pixel's seam label at `y * canvas_width + x` from a label map of the panorama's size, so they need a canvas of the panorama's width and height (padded rows are fine). The lone-tap table that stands in for the label map is read only into such a canvas (`hard_seam_taps_fit()`); any other is rendered from the label map and gets the bytes it got before there was a table. `process()` checks the canvas's batch size and nothing else.
- Blend contexts take per-image `imageExtents`. The stitchers pass each camera's remap footprint, and the Gaussian levels are built only inside it; the level buffers are zeroed once, by the first blend, and the reference blenders write them nowhere else. A compact context is the exception for its first image only: it blends and reconstructs in place over that image and its pyramid, so those levels are built whole and that scratch buffer is the one the stitchers clear between frames (`blend_wrote_scratch`). It only reads the other images. With one level it has no pyramid and only reads the first image too: the blend writes its output and nothing else, and the stitchers skip the clear after a one-level blend that wrote the canvas. `cudaBatchedLaplacianBlendOptimized3` ignores the extents and writes every level whole, so a context it has run on builds whole levels from then on.
- The separate optimized three-image low-level blend API rejects compact contexts. The panorama fused remap route uses the supported reference blender. CUDA half4 hard/fused remap instantiations support half4 panorama linkage for all camera counts.

- Packed `CudaMat<Rgb10A2>` inputs fuse RGB10 unpacking into remapping for half4 panoramas across 2/3/N cameras. Existing half4 inputs retain the staged path; three-camera `fused` keeps its original route semantics. `CudaMat::owns_memory()` identifies reusable owned output versus borrowed workspace scratch. See `docs/low-memory-stitching.md`.
