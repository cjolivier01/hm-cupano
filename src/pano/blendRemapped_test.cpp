#include <cupano/gpu/gpu_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

#include "cupano/cuda/cudaRemap.h"
#include "cupano/pano/cudaPano.h"
#include "cupano/pano/cudaPano3.h"
#include "cupano/pano/cudaPanoN.h"

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
#include <dlfcn.h>

namespace pointer_upload {
std::atomic<void*> destination{nullptr};
std::atomic<unsigned> attempts{0};
std::atomic<bool> fail_once{false};
struct Watch {
  explicit Watch(void* pointer) {
    attempts = 0;
    fail_once = true;
    destination = pointer;
  }
  ~Watch() {
    destination = nullptr;
  }
};
} // namespace pointer_upload

extern "C" __attribute__((visibility("default"))) cudaError_t
cudaMemcpyAsync(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
#if GPU_BACKEND_HIP
  const char* symbol = "hipMemcpyAsync";
#else
  const char* symbol = "cudaMemcpyAsync";
#endif
  static const auto real = reinterpret_cast<cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t)>(
      dlsym(RTLD_NEXT, symbol));
  if (destination && destination == pointer_upload::destination.load() && kind == cudaMemcpyHostToDevice) {
    ++pointer_upload::attempts;
    if (pointer_upload::fail_once.exchange(false))
      return cudaErrorInvalidValue;
  }
  return real(destination, source, bytes, kind, stream);
}
#endif

#if GPU_BACKEND_CUDA
#include <limits>
#include <unordered_map>

// The requests for device memory that are made while a stitcher is built, in order, and a device
// that has only so much to give them. cudaMallocAsync() and cudaFreeAsync() are
// defined in this executable, where every lookup finds them ahead of the runtime's, and hand each
// call on to the runtime. Nothing is recorded and nothing refused but while a test has a Watch,
// so the other tests get the runtime's calls as they are.
namespace device_requests {
struct Request {
  void* pointer; // What the device gave, or null where it was refused.
  size_t bytes;
  size_t held; // What the requests watched held before this one.
  bool ordered; // Pyramid requests; immediately-ready storage uses the explicit legacy stream.
};
struct State {
  std::mutex mutex;
  bool watching = false;
  size_t limit = 0, held = 0;
  // The first request, counted from the start of the watch, from which no ordered one is given.
  size_t no_levels_from = 0;
  std::vector<Request> journal;
  std::unordered_map<void*, size_t> given;
};
inline State& state() {
  static State s;
  return s;
}
template <typename F>
F runtimes(const char* name) {
  return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
}
// A request the limit turns down goes to the runtime with a size no device has. The refusal is
// then the runtime's own, and is recorded as the thread's last error as a full device's is.
template <typename Call>
cudaError_t request(void** pointer, size_t bytes, bool ordered, const Call& call) {
  State& s = state();
  bool refuse = false;
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    refuse = s.watching &&
        (bytes > s.limit || s.held > s.limit - bytes || (ordered && s.journal.size() >= s.no_levels_from));
  }
  const cudaError_t status = call(refuse ? size_t{1} << 60 : bytes);
  std::lock_guard<std::mutex> lock(s.mutex);
  if (s.watching) {
    const bool given = status == cudaSuccess && pointer && *pointer;
    s.journal.push_back(Request{given ? *pointer : nullptr, bytes, s.held, ordered});
    if (given) {
      s.given[*pointer] = bytes;
      s.held += bytes;
    }
  }
  return status;
}
inline void released(void* pointer) {
  State& s = state();
  std::lock_guard<std::mutex> lock(s.mutex);
  const auto it = s.given.find(pointer);
  if (it != s.given.end()) {
    s.held -= it->second;
    s.given.erase(it);
  }
}
// A device with no room for another level of a pyramid and room for anything else: from the
// `first`-th request of a watch on, every ordered request is refused. A constructor stops asking
// for levels at the first one it is refused, so with `first` the place of a level in the journal
// of an unlimited watch, a stitcher is built with the levels before that one, without the rest,
// and with whatever it asks for after them.
struct NoLevelsFrom {
  size_t first;
};
// Records the requests made while it lives. It lets them hold no more than `limit` bytes at a
// time, or refuses the levels a NoLevelsFrom names.
class Watch {
 public:
  explicit Watch(size_t limit = std::numeric_limits<size_t>::max())
      : Watch(limit, std::numeric_limits<size_t>::max()) {}
  explicit Watch(NoLevelsFrom levels) : Watch(std::numeric_limits<size_t>::max(), levels.first) {}
  ~Watch() {
    std::lock_guard<std::mutex> lock(state().mutex);
    state().watching = false;
  }
  std::vector<Request> journal() const {
    std::lock_guard<std::mutex> lock(state().mutex);
    return state().journal;
  }
  size_t held() const {
    std::lock_guard<std::mutex> lock(state().mutex);
    return state().held;
  }

 private:
  Watch(size_t limit, size_t no_levels_from) {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.journal.clear();
    s.given.clear();
    s.held = 0;
    s.limit = limit;
    s.no_levels_from = no_levels_from;
    s.watching = true;
  }
};
} // namespace device_requests

extern "C" {

__attribute__((visibility("default"))) cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t hStream) {
  static const auto real = device_requests::runtimes<cudaError_t (*)(void**, size_t, cudaStream_t)>("cudaMallocAsync");
  return device_requests::request(
      devPtr, size, hStream != cudaStreamLegacy, [&](size_t bytes) { return real(devPtr, bytes, hStream); });
}

__attribute__((visibility("default"))) cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t hStream) {
  static const auto real = device_requests::runtimes<cudaError_t (*)(void*, cudaStream_t)>("cudaFreeAsync");
  device_requests::released(devPtr);
  return real(devPtr, hStream);
}
}
#endif

// A lone-tap table stands in for the remap maps on two routes. A soft blend of the whole canvas -
// alpha, or a Laplacian of any depth - reads each camera through it, and a hard seam, alone or as
// the baseline under a minimized blend, reads nothing else. These tests take the table away from
// a second stitcher, which sends the same frames down the route that goes by the maps: remap each
// camera into a buffer and blend the buffers, or look the seam map and the maps up at every
// pixel. The two must write the same bytes.
namespace {
using namespace hm;
using namespace hm::pano;

constexpr int kBatch = 2;

// What a blend context's first blend latched of the extents it had been told by then: where each
// camera's level 0 is built from then on, which is what bounds the kernels, the size of the
// blend's buffers, and whether the context blends in place over the first camera's levels (a
// compact workspace), which are then built whole. No blend yet, no extents.
struct Latched {
  std::vector<ImageExtent> level0;
  cv::Size size;
  bool in_place = false;
};
template <class Context>
Latched latched_by(const Context& context) {
  Latched latched;
  for (const auto& levels : context.levelExtents)
    if (!levels.empty())
      latched.level0.push_back(levels[0]);
  latched.size = cv::Size(context.imageWidth, context.imageHeight);
  latched.in_place = context.reuseInputs;
  return latched;
}

using Taps = std::unique_ptr<CudaMat<int>>;

// A stitcher whose table can be reached, and with it what a frame can leave in the workspace:
// the buffer a result is staged in or borrowed from, then the others the remaps fill, the flag
// that says a blend wrote one of the buffers the remaps fill, and the flag that says no frame has
// remapped yet.
template <typename P, typename C>
struct Pano2 : cuda::CudaStitchPano<P, C> {
  using cuda::CudaStitchPano<P, C>::CudaStitchPano;
  using Pipeline = P;
  using Compute = C;
  Taps& blend_taps() {
    return this->stitch_context_->cudaBlendLoneTaps;
  }
  Taps& hard_seam_taps() {
    return this->stitch_context_->cudaHardSeamTaps;
  }
  const CudaMat<unsigned char>* hard_seam_map() const {
    return this->stitch_context_->cudaBlendHardSeam.get();
  }
  // The size of the soft-seam mask, which is the size of the blend's lone-tap table.
  cv::Size soft_seam_size() const {
    const auto& mask = this->stitch_context_->cudaBlendSoftSeam;
    return mask ? cv::Size(mask->width(), mask->height()) : cv::Size();
  }
  std::vector<CudaMat<C>*> workspace() {
    return {this->stitch_context_->cudaFull1.get(), this->stitch_context_->cudaFull2.get()};
  }
  bool stages_in_a_remap_buffer() {
    return true;
  }
  bool& blend_wrote_scratch() {
    return this->stitch_context_->blend_wrote_scratch;
  }
  bool scratch_needs_clear() {
    return this->stitch_context_->scratch_needs_clear;
  }
  // Of the blend context: the bytes of its pyramid's levels, whether they have been asked for,
  // and whether it has blended a frame.
  std::tuple<size_t, bool, bool> pyramid() const {
    const auto& context = *this->stitch_context_->laplacian_blend_context;
    return {context.allocation_size, context.allocatedChannels != 0, context.initialized};
  }
  // Where the blend context was told each camera can be non-zero, what its first blend latched of
  // that, and where the blend's buffers sit on the canvas: its corner, or the corner of the region
  // a minimized blend is over.
  std::vector<ImageExtent> image_extents() const {
    const auto& extents = this->stitch_context_->laplacian_blend_context->imageExtents;
    return {extents.begin(), extents.end()};
  }
  Latched latched_extents() const {
    return latched_by(*this->stitch_context_->laplacian_blend_context);
  }
  cv::Point blend_origin() const {
    return this->minimizes_blend() ? this->blend_roi_canvas().tl() : cv::Point(0, 0);
  }
  // A blend context belongs to one route, so a stitcher sent down the other needs another.
  void swap_blend_context(Pano2& other) {
    std::swap(this->stitch_context_->laplacian_blend_context, other.stitch_context_->laplacian_blend_context);
  }
};
template <typename P, typename C>
struct Pano3 : cuda::CudaStitchPano3<P, C> {
  using cuda::CudaStitchPano3<P, C>::CudaStitchPano3;
  using Pipeline = P;
  using Compute = C;
  Taps& blend_taps() {
    return this->stitch_context_->cudaBlendLoneTaps;
  }
  Taps& hard_seam_taps() {
    return this->stitch_context_->cudaHardSeamTaps;
  }
  const CudaMat<unsigned char>* hard_seam_map() const {
    return this->stitch_context_->cudaBlendHardSeam.get();
  }
  // The size of the soft-seam mask, which is the size of the blend's lone-tap table.
  cv::Size soft_seam_size() const {
    const auto& mask = this->stitch_context_->cudaBlendSoftSeam;
    return mask ? cv::Size(mask->width(), mask->height()) : cv::Size();
  }
  std::vector<CudaMat<C>*> workspace() {
    return {
        this->stitch_context_->cudaFull0.get(),
        this->stitch_context_->cudaFull1.get(),
        this->stitch_context_->cudaFull2.get()};
  }
  bool stages_in_a_remap_buffer() {
    return true;
  }
  bool& blend_wrote_scratch() {
    return this->stitch_context_->blend_wrote_scratch;
  }
  bool scratch_needs_clear() {
    return this->stitch_context_->scratch_needs_clear;
  }
  // Of the blend context: the bytes of its pyramid's levels, whether they have been asked for,
  // and whether it has blended a frame.
  std::tuple<size_t, bool, bool> pyramid() const {
    const auto& context = *this->stitch_context_->laplacian_blend_context;
    return {context.allocation_size, context.allocatedChannels != 0, context.initialized};
  }
  // Where the blend context was told each camera can be non-zero, what its first blend latched of
  // that, and where the blend's buffers sit on the canvas: its corner, or the corner of the region
  // a minimized blend is over.
  std::vector<ImageExtent> image_extents() const {
    const auto& extents = this->stitch_context_->laplacian_blend_context->imageExtents;
    return {extents.begin(), extents.end()};
  }
  Latched latched_extents() const {
    return latched_by(*this->stitch_context_->laplacian_blend_context);
  }
  cv::Point blend_origin() const {
    return this->minimizes_blend() ? this->blend_roi_canvas().tl() : cv::Point(0, 0);
  }
  // The levels of the blend's pyramid, which are fewer than it was asked for where the canvas
  // has no room for them.
  int pyramid_levels() const {
    return this->stitch_context_->laplacian_blend_context->numLevels;
  }
  // A blend context belongs to one route, so a stitcher sent down the other needs another.
  void swap_blend_context(Pano3& other) {
    std::swap(this->stitch_context_->laplacian_blend_context, other.stitch_context_->laplacian_blend_context);
  }
};
template <typename P, typename C>
struct PanoN : cuda::CudaStitchPanoN<P, C> {
  using cuda::CudaStitchPanoN<P, C>::CudaStitchPanoN;
  using Pipeline = P;
  using Compute = C;
  void* blend_inputs() {
    return this->stitch_context_->d_blend_inputs.get();
  }
  Taps& blend_taps() {
    return this->stitch_context_->cudaBlendLoneTaps;
  }
  Taps& hard_seam_taps() {
    return this->stitch_context_->cudaHardSeamTaps;
  }
  const CudaMat<unsigned char>* hard_seam_map() const {
    return this->stitch_context_->cudaBlendHardSeam.get();
  }
  // The size of the soft-seam mask, which is the size of the blend's lone-tap table. The mask is
  // a bare device array here, and the constructor holds it to the size of the blend's buffers.
  cv::Size soft_seam_size() const {
    const auto& out = this->stitch_context_->cudaBlendOut;
    return out ? cv::Size(out->width(), out->height()) : cv::Size();
  }
  // cudaBlendOut is the first camera's remap buffer in a compact workspace, and a buffer of its
  // own otherwise.
  std::vector<CudaMat<C>*> workspace() {
    std::vector<CudaMat<C>*> buffers = {this->stitch_context_->cudaBlendOut.get()};
    for (const auto& full : this->stitch_context_->cudaFull) {
      if (!full || full->data() != buffers[0]->data())
        buffers.push_back(full.get());
    }
    return buffers;
  }
  bool stages_in_a_remap_buffer() {
    return this->stitch_context_->cudaBlendOut->data() == this->stitch_context_->cudaFull[0]->data();
  }
  bool& blend_wrote_scratch() {
    return this->stitch_context_->blend_wrote_scratch;
  }
  bool scratch_needs_clear() {
    return this->stitch_context_->scratch_needs_clear;
  }
  // Of the blend context: the bytes of its pyramid's levels, whether they have been asked for,
  // and whether it has blended a frame.
  std::tuple<size_t, bool, bool> pyramid() const {
    return std::visit(
        [](const auto& context) -> std::tuple<size_t, bool, bool> {
          if constexpr (std::is_same_v<std::decay_t<decltype(context)>, std::monostate>)
            return {0, false, false};
          else
            return {context.allocation_size, context.allocatedChannels != 0, context.initialized};
        },
        this->stitch_context_->laplacian_blend_context);
  }
  // Where the blend context was told each camera can be non-zero, what its first blend latched of
  // that, and where the blend's buffers sit on the canvas: its corner, or the corner of the region
  // a minimized blend is over.
  std::vector<ImageExtent> image_extents() const {
    return std::visit(
        [](const auto& context) -> std::vector<ImageExtent> {
          if constexpr (std::is_same_v<std::decay_t<decltype(context)>, std::monostate>)
            return {};
          else
            return {context.imageExtents.begin(), context.imageExtents.end()};
        },
        this->stitch_context_->laplacian_blend_context);
  }
  Latched latched_extents() const {
    return std::visit(
        [](const auto& context) -> Latched {
          if constexpr (std::is_same_v<std::decay_t<decltype(context)>, std::monostate>)
            return {};
          else
            return latched_by(context);
        },
        this->stitch_context_->laplacian_blend_context);
  }
  cv::Point blend_origin() const {
    return this->minimizes_blend() ? this->blend_roi_canvas().tl() : cv::Point(0, 0);
  }
  // The levels of the blend's pyramid, which are fewer than it was asked for where the canvas
  // has no room for them.
  int pyramid_levels() const {
    return std::visit(
        [](const auto& context) {
          if constexpr (std::is_same_v<std::decay_t<decltype(context)>, std::monostate>)
            return 0;
          else
            return context.numLevels;
        },
        this->stitch_context_->laplacian_blend_context);
  }
  // The N-camera blend context takes either route's calls.
  void swap_blend_context(PanoN&) {}
};

// A camera of a rig: its frame, its remap grid, and where the grid sits on the canvas.
struct Camera {
  int frame_w, frame_h, grid_w, grid_h, x, y;
};
// Camera i of the rig most of these tests use. No two neighbours share a frame size, a grid size
// or a height on the canvas, so a kernel that reads one camera with another's geometry reads the
// wrong pixel.
Camera camera(int i) {
  return {53 + 4 * (i % 4), 37 + 3 * (i % 3), 64 + 6 * (i % 2), 40 + 2 * (i % 3), 30 * i, 2 * (i % 3)};
}

struct Rig {
  std::vector<Camera> cameras;
  ControlMasksN masks;
};

// Maps that are nothing like the identity: neighbouring canvas pixels come from frame positions
// far apart, about one entry in thirty points a column or a row outside the frame, and as many
// again are unmapped where the canvas column is one of `unmapped_columns`. The first camera owns
// the canvas columns up to `first_seam`, each one after it the next `seam_step` and the last one
// the rest, all of them the whole height of the canvas.
Rig rig_of(std::vector<Camera> cameras, int first_seam, int seam_step, cv::Range unmapped_columns) {
  Rig rig;
  ControlMasksN& m = rig.masks;
  const int n = static_cast<int>(cameras.size());
  int canvas_w = 0, canvas_h = 0;
  for (int i = 0; i < n; ++i) {
    const Camera c = cameras[i];
    cv::Mat mx(c.grid_h, c.grid_w, CV_16U), my(c.grid_h, c.grid_w, CV_16U);
    for (int y = 0; y < c.grid_h; ++y)
      for (int x = 0; x < c.grid_w; ++x) {
        const int k = 7 * x + 13 * y + 5 * i;
        int sx = (5 * x + 3 * y + i) % c.frame_w, sy = (7 * y + 2 * x + i) % c.frame_h;
        if (k % 29 == 0) {
          if (c.x + x >= unmapped_columns.start && c.x + x < unmapped_columns.end)
            sx = sy = 65535;
        } else if (k % 31 == 0) {
          sx = c.frame_w + k % 3;
        } else if (k % 37 == 0) {
          sy = c.frame_h + k % 2;
        }
        mx.at<uint16_t>(y, x) = static_cast<uint16_t>(sx);
        my.at<uint16_t>(y, x) = static_cast<uint16_t>(sy);
      }
    m.img_col.push_back(mx);
    m.img_row.push_back(my);
    m.positions.push_back(SpatialTiff{static_cast<float>(c.x), static_cast<float>(c.y)});
    canvas_w = std::max(canvas_w, c.x + c.grid_w);
    canvas_h = std::max(canvas_h, c.y + c.grid_h);
  }
  m.whole_seam_mask_indexed = cv::Mat(canvas_h, canvas_w, CV_8U);
  for (int x = 0; x < canvas_w; ++x)
    m.whole_seam_mask_indexed.col(x).setTo(x < first_seam ? 0 : std::min(n - 1, (x - first_seam) / seam_step + 1));
  rig.cameras = std::move(cameras);
  return rig;
}

// Each camera's columns lie inside its grid but run past the top and bottom of it, and an entry
// anywhere can be unmapped.
Rig warped_rig(int n) {
  std::vector<Camera> cameras;
  for (int i = 0; i < n; ++i)
    cameras.push_back(camera(i));
  return rig_of(std::move(cameras), 45, 30, cv::Range(0, INT_MAX));
}

// A rig a minimized blend takes. Such a blend writes the seams and 128 columns either side of
// them, wants that to be under nine tenths of the canvas, and wants every pixel outside it mapped
// by the camera that owns it. So the seams are eight columns apart in the middle of a canvas 520
// wide, the first and last cameras' grids cover everything outside that region, and unmapped
// entries stay inside it. The cameras between keep grids that stop short of the top and bottom.
Rig minimized_rig(int n, cv::Range unmapped_columns = cv::Range(225, 295)) {
  std::vector<Camera> cameras;
  for (int i = 0; i < n; ++i) {
    Camera c = camera(i);
    if (i == 0 || i == n - 1) {
      c.grid_w = 300;
      c.grid_h = 48;
      c.x = i == 0 ? 0 : 220;
      c.y = 0;
    } else {
      c.grid_w = 110;
      c.x = 200 + 4 * i;
    }
    cameras.push_back(c);
  }
  return rig_of(std::move(cameras), 236, 8, unmapped_columns);
}

// The same rig with unmapped entries outside that region as well. The hard baseline would leave
// holes there, so no blend minimizes over it.
Rig holed_rig(int n) {
  return minimized_rig(n, cv::Range(0, INT_MAX));
}

// A rig a minimized blend takes whose seams are near the right edge: eight columns apart from
// column 440 of a canvas 520 wide, so the 128 columns such a blend writes either side of them
// run to that edge. The first camera's grid covers everything left of what the blend writes, and
// unmapped entries stay inside it.
Rig edge_seam_rig(int n) {
  std::vector<Camera> cameras;
  for (int i = 0; i < n; ++i) {
    Camera c = camera(i);
    if (i == 0 || i == n - 1) {
      c.grid_w = i == 0 ? 450 : 100;
      c.grid_h = 48;
      c.x = i == 0 ? 0 : 420;
      c.y = 0;
    } else {
      c.x = 425 + 4 * i;
    }
    cameras.push_back(c);
  }
  return rig_of(std::move(cameras), 440, 8, cv::Range(320, 500));
}

// One camera's frame is past what a tap can address: the first camera's a column too wide, or
// the last camera's a row too high. The maps are the warped rig's, made for frames a tap can
// address, but for one column of that camera's grid, among the pixels it owns, which maps to the
// column or the row only the larger frame has. A table has no tap for such an entry: under any
// frame it serves, the entry is outside the frame.
enum class Oversize { kFirstWider, kLastHigher };
constexpr const char* kOversizeNames[] = {"the first camera's frame too wide", "the last camera's frame too high"};
Rig oversize_rig(int n, Oversize which) {
  Rig rig = warped_rig(n);
  if (which == Oversize::kFirstWider) {
    Camera& first = rig.cameras[0];
    for (int y = 0; y < first.grid_h; ++y) {
      rig.masks.img_col[0].at<uint16_t>(y, 7) = static_cast<uint16_t>(kLoneTapCoordLimit);
      rig.masks.img_row[0].at<uint16_t>(y, 7) = static_cast<uint16_t>(y % first.frame_h);
    }
    first.frame_w = kLoneTapCoordLimit + 1;
  } else {
    Camera& last = rig.cameras[n - 1];
    const int column = last.grid_w - 9;
    for (int y = 0; y < last.grid_h; ++y) {
      rig.masks.img_col[n - 1].at<uint16_t>(y, column) = static_cast<uint16_t>(y % last.frame_w);
      rig.masks.img_row[n - 1].at<uint16_t>(y, column) = static_cast<uint16_t>(kLoneTapCoordLimit);
    }
    last.frame_h = kLoneTapCoordLimit + 1;
  }
  return rig;
}

ControlMasks two_camera_masks(const ControlMasksN& mn) {
  ControlMasks m;
  m.img1_col = mn.img_col[0];
  m.img1_row = mn.img_row[0];
  m.img2_col = mn.img_col[1];
  m.img2_row = mn.img_row[1];
  m.positions = mn.positions;
  // Label 1 is image 1.
  m.whole_seam_mask_image = 1 - mn.whole_seam_mask_indexed;
  return m;
}
ControlMasks3 three_camera_masks(const ControlMasksN& mn) {
  ControlMasks3 m;
  m.img0_col = mn.img_col[0];
  m.img0_row = mn.img_row[0];
  m.img1_col = mn.img_col[1];
  m.img1_row = mn.img_row[1];
  m.img2_col = mn.img_col[2];
  m.img2_row = mn.img_row[2];
  m.positions = mn.positions;
  m.whole_seam_mask_image = mn.whole_seam_mask_indexed;
  return m;
}

// A frame pixel of each input type from a number: colours over the type's range, and where the
// type has an alpha, one pixel in eleven transparent. A floating-point pixel has a negative zero
// for its first colour one time in seven and for its second one time in five: a blend that takes
// a lone camera's pixel stores a positive zero there, whichever way it reads the camera.
void set_pixel(unsigned k, uchar4& p) {
  p.x = static_cast<unsigned char>(k * 7);
  p.y = static_cast<unsigned char>(k * 13 + 5);
  p.z = static_cast<unsigned char>(k * 29 + 11);
  p.w = k % 11 == 0 ? 0 : 255;
}
void set_pixel(unsigned k, float4& p) {
  p.x = k % 7 == 3 ? -0.0f : static_cast<float>(k % 1021) * 0.25f;
  p.y = k % 5 == 2 ? -0.0f : static_cast<float>((k * 3) % 1019) * 0.25f;
  p.z = static_cast<float>((k * 7) % 1013) * 0.25f;
  p.w = k % 11 == 0 ? 0.0f : 255.0f;
}
void set_pixel(unsigned k, half4& p) {
  float4 f;
  set_pixel(k, f);
  p = {__float2half(f.x), __float2half(f.y), __float2half(f.z), __float2half(f.w)};
}
void set_pixel(unsigned k, Rgb10A2& p) {
  p.value = k * 2654435761u;
}

// A frame pixel of any type as bits rather than as a colour. A hard seam copies pixels, so it has
// to hand back whatever it is given: bytes from a hash, and one pixel in seven a pattern that
// arithmetic would not leave alone. Read as floats those are a negative zero, a quiet and a
// signalling NaN with payloads, an infinity and denormals; read as halves, the same kinds; read
// as bytes, alphas that are neither 0 nor 255.
template <typename T>
void set_bits(unsigned k, T& p) {
  static constexpr uint32_t kPatterns[] = {
      0x80000000u, // A float -0. Halves +0 and -0.
      0x00008000u, // A float denormal. Halves -0 and +0.
      0x7FC00001u, // A float quiet NaN. A half denormal and a half quiet NaN.
      0x7F807D01u, // A float signalling NaN. A half signalling NaN and a half quiet NaN.
      0xFF800000u, // A float -infinity. A half +0 and a half NaN with its sign set.
      0xFC007C00u, // Halves +infinity and -infinity.
      0x00000001u}; // A float denormal. A half denormal and a half +0.
  const bool pattern = k % 7 == 3;
  const uint32_t bits = kPatterns[(k / 7) % std::size(kPatterns)];
  unsigned char bytes[sizeof(T)];
  for (size_t j = 0; j < sizeof(T); ++j)
    bytes[j] = static_cast<unsigned char>(
        pattern ? bits >> (8 * (j % 4)) : (k * 2654435761u + static_cast<unsigned>(j) * 40503u) >> 11);
  std::memcpy(&p, bytes, sizeof(T));
}
// A type with no colours above is handed to a hard seam only, and gets bits either way.
template <typename T>
void set_pixel(unsigned k, T& p) {
  set_bits(k, p);
}

// What a test's frames hold: colours for a blend, which does arithmetic on them, and bits for a
// hard seam.
enum class Fill { kColours, kBits };

// Camera i's images for one process() call, two of them, in rows longer than the frame is wide
// by an amount that depends on the camera.
int row_length(const Camera& c, int i) {
  return c.frame_w + 3 + i;
}
template <typename T>
std::vector<T> host_frames(const Camera& c, int i, int frame, Fill fill = Fill::kColours) {
  const int row = row_length(c, i);
  std::vector<T> host(static_cast<size_t>(row) * c.frame_h * kBatch);
  for (int b = 0; b < kBatch; ++b)
    for (int y = 0; y < c.frame_h; ++y)
      for (int x = 0; x < c.frame_w; ++x) {
        const unsigned k = static_cast<unsigned>(((frame * 8 + i) * kBatch + b) * 4099 + y * 131 + x);
        T& pixel = host[(static_cast<size_t>(b) * c.frame_h + y) * row + x];
        if (fill == Fill::kBits)
          set_bits(k, pixel);
        else
          set_pixel(k, pixel);
      }
  return host;
}

// Whether a blend that takes this pixel alone has a negative zero to make positive.
bool is_negative_zero(float v) {
  return v == 0.0f && std::signbit(v);
}
bool has_negative_zero(const float4& p) {
  return p.w != 0.0f && (is_negative_zero(p.x) || is_negative_zero(p.y));
}
bool has_negative_zero(const half4& p) {
  return has_negative_zero(float4{__half2float(p.x), __half2float(p.y), __half2float(p.z), __half2float(p.w)});
}

// How many of a table's taps name such a pixel in the images of frame 0.
template <typename T>
size_t taps_on_negative_zeros(const CudaMat<int>& table, const std::vector<Camera>& cameras) {
  std::vector<int> taps(table.size() / sizeof(int));
  EXPECT_EQ(cudaSuccess, cudaMemcpy(taps.data(), table.data(), table.size(), cudaMemcpyDeviceToHost));
  std::vector<std::vector<T>> frames;
  for (int i = 0; i < static_cast<int>(cameras.size()); ++i)
    frames.push_back(host_frames<T>(cameras[i], i, 0));
  size_t count = 0;
  for (const int tap : taps) {
    if (tap == kNoLoneTap)
      continue;
    const int i = lone_tap_camera(tap), x = lone_tap_x(tap), y = lone_tap_y(tap);
    if (i >= static_cast<int>(cameras.size()) || x >= cameras[i].frame_w || y >= cameras[i].frame_h)
      continue;
    for (int b = 0; b < kBatch; ++b)
      count += has_negative_zero(
          frames[i][(static_cast<size_t>(b) * cameras[i].frame_h + y) * row_length(cameras[i], i) + x]);
  }
  return count;
}

// A rig's frames for one process() call.
template <typename T>
struct Frames {
  std::vector<std::unique_ptr<CudaMat<T>>> storage, views;
  std::vector<const CudaMat<T>*> ptrs;
  void fill(const std::vector<Camera>& cameras, int frame, Fill fill = Fill::kColours) {
    for (int i = 0; i < static_cast<int>(cameras.size()); ++i) {
      const Camera& c = cameras[i];
      const int row = row_length(c, i);
      const std::vector<T> host = host_frames<T>(c, i, frame, fill);
      storage.push_back(std::make_unique<CudaMat<T>>(kBatch, row, c.frame_h));
      ASSERT_EQ(
          cudaSuccess,
          cudaMemcpy(storage.back()->data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
      views.push_back(
          std::make_unique<CudaMat<T>>(
              SurfaceInfo{c.frame_w, c.frame_h, static_cast<int>(row * sizeof(T)), storage.back()->data()}, kBatch));
      ptrs.push_back(views.back().get());
    }
    // Pageable H2D may only be staged on return. Nonblocking consumers cannot
    // rely on a later allocation to finish these default-stream uploads.
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cudaStream_t{}));
  }
};

// A canvas for a stitcher to write, holding nothing a stitcher writes: what is still there
// afterwards was not written.
template <class Pano>
std::unique_ptr<CudaMat<typename Pano::Pipeline>> dirty_canvas(const Pano& pano) {
  auto canvas = std::make_unique<CudaMat<typename Pano::Pipeline>>(kBatch, pano.canvas_width(), pano.canvas_height());
  EXPECT_EQ(cudaSuccess, cudaMemset(canvas->data(), 0xA5, canvas->size()));
  return canvas;
}

// The same, of any size.
template <class Pano>
std::unique_ptr<CudaMat<typename Pano::Pipeline>> dirty_canvas(const Pano&, int width, int height) {
  auto canvas = std::make_unique<CudaMat<typename Pano::Pipeline>>(kBatch, width, height);
  EXPECT_EQ(cudaSuccess, cudaMemset(canvas->data(), 0xA5, canvas->size()));
  return canvas;
}

// A canvas larger than the panorama, which no blend writes directly: the result is staged in the
// stitcher's scratch and copied.
template <class Pano>
std::unique_ptr<CudaMat<typename Pano::Pipeline>> larger_canvas(const Pano& pano) {
  auto canvas =
      std::make_unique<CudaMat<typename Pano::Pipeline>>(kBatch, pano.canvas_width() + 3, pano.canvas_height() + 2);
  EXPECT_EQ(cudaSuccess, cudaMemset(canvas->data(), 0xA5, canvas->size()));
  return canvas;
}

// What the frames of a comparison hold. A blend's are colours. A hard seam's are bits, unless its
// stitchers minimize a blend: the blend reads the same frames, does arithmetic on them, and its
// Laplacian kernels report every alpha that is neither 0 nor 255.
template <class Pano>
Fill frames_for(const Pano& pano, bool hard_seam) {
  return hard_seam && !pano.minimizes_blend() ? Fill::kBits : Fill::kColours;
}

// Three frames through each of two stitchers, so the second and third start from whatever the
// first left in the scratch. `run` is (stitcher, inputs, stream, canvas) -> the stitcher's
// process(). A blend's stitchers allocate their canvases, and with `hard_seam` the canvases are
// handed in dirty.
template <typename T_input, class Pano, class Run>
void expect_the_same_bytes(
    Pano& first,
    Pano& second,
    const std::vector<Camera>& cameras,
    Run run,
    bool hard_seam = false,
    unsigned stream_flags = 0) {
  ASSERT_TRUE(first.status().ok()) << first.status().message();
  ASSERT_TRUE(second.status().ok()) << second.status().message();
  cudaStream_t stream;
  ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, stream_flags));
  for (int frame = 0; frame < 3; ++frame) {
    Frames<T_input> inputs;
    inputs.fill(cameras, frame, frames_for(first, hard_seam));
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto new_result = run(first, inputs.ptrs, stream, hard_seam ? dirty_canvas(first) : nullptr);
    auto old_result = run(second, inputs.ptrs, stream, hard_seam ? dirty_canvas(second) : nullptr);
    ASSERT_TRUE(new_result.ok()) << new_result.status().message();
    ASSERT_TRUE(old_result.ok()) << old_result.status().message();
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    auto a = new_result.ConsumeValueOrDie(), b = old_result.ConsumeValueOrDie();
    ASSERT_EQ(a->size(), b->size());
    std::vector<unsigned char> ah(a->size()), bh(b->size());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(ah.data(), a->data(), ah.size(), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(bh.data(), b->data(), bh.size(), cudaMemcpyDeviceToHost));
    EXPECT_EQ(ah, bh) << "frame=" << frame;
    // Two blank canvases would agree as well.
    EXPECT_GT(
        std::count_if(bh.begin(), bh.end(), [](unsigned char v) { return v != 0; }), static_cast<long>(bh.size() / 4));
  }
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// The same with `table`, the lone-tap table under test, taken away from the second stitcher.
template <typename T_input, class Pano, class Run>
void expect_the_same_bytes_without(
    Taps& (Pano::*table)(),
    Pano& with_table,
    Pano& without,
    const std::vector<Camera>& cameras,
    Run run,
    bool hard_seam = false) {
  ASSERT_TRUE(with_table.status().ok()) << with_table.status().message();
  ASSERT_TRUE(without.status().ok()) << without.status().message();
  // Without the table in the first there is nothing to compare, and with it in the second the
  // comparison is of a route with itself.
  ASSERT_TRUE((with_table.*table)() != nullptr);
  ASSERT_TRUE((without.*table)() != nullptr);
  if (table == &Pano::hard_seam_taps) {
    // A hard seam reads its table only into a canvas of the table's size (hard_seam_taps_fit()).
    // With one of another size both stitchers go by the seam map, and the comparison is of that
    // route with itself as well.
    ASSERT_EQ(with_table.canvas_width(), (with_table.*table)()->width());
    ASSERT_EQ(with_table.canvas_height(), (with_table.*table)()->height());
  }
  if constexpr (std::is_same_v<T_input, float4> || std::is_same_v<T_input, half4>) {
    // Frames of colours hold negative zeros. A blend makes a lone camera's positive on either
    // route and a hard seam copies them on either, and the comparison says so only if lone taps
    // land on some. Frames of bits hold one, or a pattern as awkward, at one pixel in seven.
    if (frames_for(with_table, hard_seam) == Fill::kColours)
      EXPECT_GT(taps_on_negative_zeros<T_input>(*(with_table.*table)(), cameras), 0u);
  }
  (without.*table)().reset();
  expect_the_same_bytes<T_input>(with_table, without, cameras, run, hard_seam);
  if (table == &Pano::blend_taps) {
    // A stitcher that has its table and remaps first all the same writes these bytes too. A frame
    // that remaps clears the scratch the first time and says so; one that reads the cameras
    // through their maps has no scratch to clear. So the first stitcher is still waiting to and
    // the second is not.
    EXPECT_TRUE(with_table.scratch_needs_clear()) << "the stitcher with a table remapped a frame";
    EXPECT_FALSE(without.scratch_needs_clear()) << "the stitcher without a table remapped no frame";
  } else {
    // The hard seam's table is no reason to remap or not to: with it or without, a hard seam
    // leaves the scratch alone and a minimized blend remaps its region.
    EXPECT_EQ(with_table.scratch_needs_clear(), without.scratch_needs_clear());
  }
}

const auto run_two = [](auto& pano, const auto& inputs, cudaStream_t stream, auto canvas) {
  return pano.process(*inputs[0], *inputs[1], stream, std::move(canvas));
};
// Both remap routes of the three-camera stitcher.
auto run_three(bool fused) {
  return [fused](auto& pano, const auto& inputs, cudaStream_t stream, auto canvas) {
    return pano.process(*inputs[0], *inputs[1], *inputs[2], stream, std::move(canvas), fused);
  };
}
// And one after the other: the route is an argument of process(), so a stitcher can be asked for
// either from one frame to the next. The two stitchers of a comparison get each frame in turn,
// and the route changes once both have had it.
auto run_three_alternating() {
  return [calls = 0](auto& pano, const auto& inputs, cudaStream_t stream, auto canvas) mutable {
    const bool fused = (calls++ / 2) % 2 == 1;
    return pano.process(*inputs[0], *inputs[1], *inputs[2], stream, std::move(canvas), fused);
  };
}
const auto run_n = [](auto& pano, const auto& inputs, cudaStream_t stream, auto canvas) {
  return pano.process(inputs, stream, std::move(canvas));
};

//------------------------------------------------------------------------------
// The soft blends
//------------------------------------------------------------------------------

// The blends that are one pass over the canvas.
const std::vector<std::pair<const char*, BlendSettings>>& single_pass_blends() {
  static const std::vector<std::pair<const char*, BlendSettings>> blends = {
      {"alpha 0.2", BlendSettings::Alpha(0.2f)},
      {"alpha 1", BlendSettings::Alpha(1.0f)},
      {"one level", BlendSettings(1)}};
  return blends;
}

// Those and pyramids: of two levels, where the level the cameras are averaged into is the one
// that is blended, and of more.
const std::vector<std::pair<const char*, BlendSettings>>& soft_blends() {
  static const std::vector<std::pair<const char*, BlendSettings>> blends = [] {
    auto all = single_pass_blends();
    all.emplace_back("two levels", BlendSettings(2));
    all.emplace_back("four levels", BlendSettings(4));
    return all;
  }();
  return blends;
}

// A pair that left kAlphaBlendRemaps would send both stitchers of a comparison down the route
// that remaps first, so it stops these tests from building instead.
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
#define EXPECT_THE_BLEND_REMAPS(T_input, C) \
  static_assert(kAlphaBlendRemaps<T_input, C>, "this pair was expected to read the cameras through their maps")
#else
#define EXPECT_THE_BLEND_REMAPS(T_input, C) static_assert(true, "")
#endif

// The three-camera stitcher is not compiled for 8-bit frames over float3: its fused remap has no
// such kernel. A test that runs the three stitchers side by side leaves it out for that pair.
template <typename P, typename C>
constexpr bool kThreeCamerasLink = !(std::is_same_v<P, uchar4> && std::is_same_v<C, float3>);

template <typename P, typename C, typename T_input>
void check_two_cameras() {
  EXPECT_THE_BLEND_REMAPS(T_input, C);
  const Rig rig = warped_rig(2);
  const ControlMasks m = two_camera_masks(rig.masks);
  for (const auto& [name, blend] : soft_blends())
    for (bool compact : {false, true}) {
      SCOPED_TRACE(::testing::Message() << name << (compact ? ", compact" : ", standard"));
      Pano2<P, C> a(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact),
          b(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact);
      expect_the_same_bytes_without<T_input>(&Pano2<P, C>::blend_taps, a, b, rig.cameras, run_two);
    }
}

// Both remap routes: the reference one gives a pixel that maps outside its frame an opaque
// alpha, the fused one leaves it transparent, and the blend has to follow whichever it replaces.
template <typename P, typename C, typename T_input>
void check_three_cameras() {
  EXPECT_THE_BLEND_REMAPS(T_input, C);
  const Rig rig = warped_rig(3);
  const ControlMasks3 m = three_camera_masks(rig.masks);
  for (const auto& [name, blend] : soft_blends())
    for (bool compact : {false, true}) {
      for (bool fused : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << name << (fused ? ", fused remap" : ", reference remap")
                                 << (compact ? ", compact" : ", standard"));
        Pano3<P, C> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
            b(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact);
        expect_the_same_bytes_without<T_input>(&Pano3<P, C>::blend_taps, a, b, rig.cameras, run_three(fused));
      }
      SCOPED_TRACE(::testing::Message() << name << ", alternating remaps" << (compact ? ", compact" : ", standard"));
      Pano3<P, C> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
          b(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact);
      expect_the_same_bytes_without<T_input>(&Pano3<P, C>::blend_taps, a, b, rig.cameras, run_three_alternating());
    }
}

template <typename P, typename C, typename T_input>
void check_n_cameras(std::initializer_list<int> counts) {
  EXPECT_THE_BLEND_REMAPS(T_input, C);
  for (int n : counts) {
    const Rig rig = warped_rig(n);
    for (const auto& [name, blend] : soft_blends())
      for (bool compact : {false, true}) {
        SCOPED_TRACE(::testing::Message() << n << " cameras, " << name << (compact ? ", compact" : ", standard"));
        PanoN<P, C> a(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact),
            b(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact);
        expect_the_same_bytes_without<T_input>(&PanoN<P, C>::blend_taps, a, b, rig.cameras, run_n);
      }
  }
}

// The pixel types hstream builds, packed 10-bit input included, and the other pairs the blend
// reads through the maps; see kAlphaBlendRemaps.
TEST(BlendRemappedTest, TwoCamerasGetTheRemapFirstBytes) {
  check_two_cameras<uchar4, float4, uchar4>();
  check_two_cameras<uchar4, half3, uchar4>();
  check_two_cameras<uchar4, float3, uchar4>();
  check_two_cameras<half4, half4, half4>();
  check_two_cameras<half4, half4, Rgb10A2>();
  check_two_cameras<float4, float4, float4>();
}
// No <uchar4, float3>: the three-camera fused remap is not compiled for it.
TEST(BlendRemappedTest, ThreeCamerasGetTheRemapFirstBytes) {
  check_three_cameras<uchar4, float4, uchar4>();
  check_three_cameras<uchar4, half3, uchar4>();
  check_three_cameras<half4, half4, half4>();
  check_three_cameras<half4, half4, Rgb10A2>();
  check_three_cameras<float4, float4, float4>();
}
// Every camera count the N-camera stitcher has a blend for with the 8-bit and the packed inputs
// hstream feeds it, and four of them with the rest.
TEST(BlendRemappedTest, NCamerasGetTheRemapFirstBytes) {
  check_n_cameras<uchar4, float4, uchar4>({2, 3, 4, 5, 6, 7, 8});
  check_n_cameras<half4, half4, Rgb10A2>({2, 3, 4, 5, 6, 7, 8});
  check_n_cameras<uchar4, half3, uchar4>({2, 3, 5, 8});
  check_n_cameras<uchar4, float3, uchar4>({2, 3, 5, 8});
  check_n_cameras<half4, half4, half4>({2, 3, 5, 8});
  check_n_cameras<float4, float4, float4>({2, 3, 5, 8});
}

// A pyramid deeper than its canvas has room for. The three- and N-camera blend contexts build the
// levels that fit and no more (levelsThatFit()), and the two-camera one has no such limit. The
// rig's canvas is 48 rows, which is seven levels, and these stitchers are asked for nine.
template <typename P, typename C, typename T_input>
void check_a_pyramid_its_canvas_lowers() {
  EXPECT_THE_BLEND_REMAPS(T_input, C);
  const BlendSettings blend(9);
  for (bool compact : {false, true}) {
    for (bool fused : {false, true}) {
      SCOPED_TRACE(
          ::testing::Message() << "three cameras" << (fused ? ", fused remap" : ", reference remap")
                               << (compact ? ", compact" : ", standard"));
      const Rig rig = warped_rig(3);
      const ControlMasks3 m = three_camera_masks(rig.masks);
      Pano3<P, C> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
          b(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact);
      expect_the_same_bytes_without<T_input>(&Pano3<P, C>::blend_taps, a, b, rig.cameras, run_three(fused));
      EXPECT_EQ(7, a.pyramid_levels());
      EXPECT_EQ(7, b.pyramid_levels());
    }
    for (int n : {4, 7}) {
      SCOPED_TRACE(::testing::Message() << n << " cameras" << (compact ? ", compact" : ", standard"));
      const Rig rig = warped_rig(n);
      PanoN<P, C> a(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact),
          b(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact);
      expect_the_same_bytes_without<T_input>(&PanoN<P, C>::blend_taps, a, b, rig.cameras, run_n);
      EXPECT_EQ(7, a.pyramid_levels());
      EXPECT_EQ(7, b.pyramid_levels());
    }
  }
}
TEST(BlendRemappedTest, APyramidItsCanvasLowersGetsTheRemapFirstBytes) {
  check_a_pyramid_its_canvas_lowers<uchar4, float4, uchar4>();
  check_a_pyramid_its_canvas_lowers<uchar4, half3, uchar4>();
  check_a_pyramid_its_canvas_lowers<half4, half4, Rgb10A2>();
}

// max_output_width scales the maps, the seam and the positions before anything is built from
// them. The table has to come from the scaled ones, which are what the blend is handed.
template <class Pano, class Run>
void expect_the_same_bytes_scaled(Pano& a, Pano& b, const Rig& rig, int full_width, Run run) {
  ASSERT_TRUE(a.status().ok()) << a.status().message();
  ASSERT_LT(a.canvas_width(), full_width) << "the panorama was meant to be scaled down";
  expect_the_same_bytes_without<uchar4>(&Pano::blend_taps, a, b, rig.cameras, run);
}
TEST(BlendRemappedTest, AScaledPanoramaGetsTheRemapFirstBytes) {
  using P = uchar4;
  using C = float4;
  for (const auto& [name, blend] : soft_blends()) {
    SCOPED_TRACE(name);
    {
      SCOPED_TRACE("two cameras");
      const Rig rig = warped_rig(2);
      const ControlMasks m = two_camera_masks(rig.masks);
      const int full = static_cast<int>(m.canvas_width()), narrower = full * 3 / 4;
      Pano2<P, C> a(kBatch, blend, m, true, /*minimize_blend=*/false, narrower),
          b(kBatch, blend, m, true, /*minimize_blend=*/false, narrower);
      expect_the_same_bytes_scaled(a, b, rig, full, run_two);
    }
    for (bool fused : {false, true}) {
      SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
      const Rig rig = warped_rig(3);
      const ControlMasks3 m = three_camera_masks(rig.masks);
      const int full = static_cast<int>(m.canvas_width()), narrower = full * 3 / 4;
      Pano3<P, C> a(kBatch, blend, m, true, narrower, /*minimize_blend=*/false),
          b(kBatch, blend, m, true, narrower, /*minimize_blend=*/false);
      expect_the_same_bytes_scaled(a, b, rig, full, run_three(fused));
    }
    {
      SCOPED_TRACE("four cameras");
      const Rig rig = warped_rig(4);
      const int full = static_cast<int>(rig.masks.canvas_width()), narrower = full * 3 / 4;
      PanoN<P, C> a(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, narrower),
          b(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, narrower);
      expect_the_same_bytes_scaled(a, b, rig, full, run_n);
    }
  }
}

// A gathered compact workspace retains one canvas-sized image, regardless of
// camera count. Removing the optional table must still restore the full fallback
// workspace and produce the same pixels, including repeated packed input frames.
template <class Pano, class Run>
void expect_compact_storage(Pano& gathered, Pano& fallback, const Rig& rig, Run run) {
  ASSERT_TRUE(gathered.status().ok());
  ASSERT_TRUE(fallback.status().ok());
  ASSERT_TRUE(gathered.blend_taps());
  const auto count = [](Pano& pano) {
    const auto buffers = pano.workspace();
    return std::count_if(buffers.begin(), buffers.end(), [](const auto* buffer) { return buffer != nullptr; });
  };
  EXPECT_EQ(count(gathered), 1);
  EXPECT_EQ(count(fallback), 1);
  fallback.blend_taps().reset();
  // Restoration must order device pointer updates before a caller stream that
  // has no implicit dependency on the default stream.
  expect_the_same_bytes<Rgb10A2>(gathered, fallback, rig.cameras, run, false, cudaStreamNonBlocking);
  EXPECT_EQ(count(gathered), 1);
  EXPECT_EQ(count(fallback), rig.cameras.size());
}
TEST(BlendRemappedTest, CompactGatherRetainsOnlyOutputScratchAndRestoresFallback) {
  using P = half4;
  for (const auto& [name, blend] : soft_blends()) {
    SCOPED_TRACE(name);
    {
      const Rig rig = warped_rig(2);
      const auto masks = two_camera_masks(rig.masks);
      Pano2<P, P> gathered(kBatch, blend, masks, true, false, 0, true),
          fallback(kBatch, blend, masks, true, false, 0, true);
      expect_compact_storage(gathered, fallback, rig, run_two);
    }
    for (bool fused : {false, true}) {
      const Rig rig = warped_rig(3);
      const auto masks = three_camera_masks(rig.masks);
      Pano3<P, P> gathered(kBatch, blend, masks, true, 0, false, true),
          fallback(kBatch, blend, masks, true, 0, false, true);
      expect_compact_storage(gathered, fallback, rig, run_three(fused));
    }
    for (int cameras = 2; cameras <= 8; ++cameras) {
      const Rig rig = warped_rig(cameras);
      PanoN<P, P> gathered(kBatch, blend, rig.masks, false, true, 0, true),
          fallback(kBatch, blend, rig.masks, false, true, 0, true);
      expect_compact_storage(gathered, fallback, rig, run_n);
    }
  }
}

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(BlendRemappedTest, RestoredAlphaPointersRetryARefusedUpload) {
  using P = half4;
  const Rig rig = warped_rig(4);
  PanoN<P, P> gathered(kBatch, BlendSettings::Alpha(0.2f), rig.masks, false, true, 0, true),
      fallback(kBatch, BlendSettings::Alpha(0.2f), rig.masks, false, true, 0, true);
  ASSERT_TRUE(fallback.status().ok());
  ASSERT_TRUE(fallback.blend_taps());
  ASSERT_NE(fallback.blend_inputs(), nullptr);
  fallback.blend_taps().reset();
  Frames<Rgb10A2> inputs;
  inputs.fill(rig.cameras, 0);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  pointer_upload::Watch watch(fallback.blend_inputs());
  const auto refused = run_n(fallback, inputs.ptrs, nullptr, nullptr);
  ASSERT_FALSE(refused.ok());
  ASSERT_EQ(pointer_upload::attempts.load(), 1);
  expect_the_same_bytes<Rgb10A2>(gathered, fallback, rig.cameras, run_n, false, cudaStreamNonBlocking);
  EXPECT_EQ(pointer_upload::attempts.load(), 2) << "A failed pointer refresh must be retried exactly once";
}
#endif

// None of the comparisons above says anything about a stitcher that never reads its table: one
// that remaps first writes the same bytes. A table that sends every pixel of the canvas to one
// pixel of the first camera has to change them.
template <typename T_input, class Pano, class Run>
void expect_other_bytes_from_another_table(Pano& changed, Pano& without, const std::vector<Camera>& cameras, Run run) {
  ASSERT_TRUE(changed.status().ok()) << changed.status().message();
  ASSERT_TRUE(without.status().ok()) << without.status().message();
  ASSERT_TRUE(changed.blend_taps() != nullptr);
  ASSERT_TRUE(without.blend_taps() != nullptr);
  // Pixel (1, 0), which neither image of the batch has transparent.
  const cv::Size table(changed.blend_taps()->width(), changed.blend_taps()->height());
  changed.blend_taps() = std::make_unique<CudaMat<int>>(cv::Mat(table, CV_32S, cv::Scalar(lone_tap(0, 1, 0))));
  without.blend_taps().reset();
  Frames<T_input> inputs;
  inputs.fill(cameras, 0);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto new_result = run(changed, inputs.ptrs, nullptr, nullptr);
  auto old_result = run(without, inputs.ptrs, nullptr, nullptr);
  ASSERT_TRUE(new_result.ok()) << new_result.status().message();
  ASSERT_TRUE(old_result.ok()) << old_result.status().message();
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  auto a = new_result.ConsumeValueOrDie(), b = old_result.ConsumeValueOrDie();
  ASSERT_EQ(a->size(), b->size());
  std::vector<unsigned char> ah(a->size()), bh(b->size());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(ah.data(), a->data(), ah.size(), cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaMemcpy(bh.data(), b->data(), bh.size(), cudaMemcpyDeviceToHost));
  EXPECT_TRUE(ah != bh) << "the canvas is the one a stitcher without a table writes";
}

template <typename P, typename C, typename T_input>
void check_the_blends_read_their_tables() {
  for (const auto& [name, blend] : soft_blends())
    for (bool compact : {false, true}) {
      SCOPED_TRACE(::testing::Message() << name << (compact ? ", compact" : ", standard"));
      {
        SCOPED_TRACE("two cameras");
        const Rig rig = warped_rig(2);
        const ControlMasks m = two_camera_masks(rig.masks);
        Pano2<P, C> a(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact),
            b(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact);
        expect_other_bytes_from_another_table<T_input>(a, b, rig.cameras, run_two);
      }
      if constexpr (kThreeCamerasLink<P, C>) {
        for (bool fused : {false, true}) {
          SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
          const Rig rig = warped_rig(3);
          const ControlMasks3 m = three_camera_masks(rig.masks);
          Pano3<P, C> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
              b(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact);
          expect_other_bytes_from_another_table<T_input>(a, b, rig.cameras, run_three(fused));
        }
      }
      {
        SCOPED_TRACE("four cameras");
        const Rig rig = warped_rig(4);
        PanoN<P, C> a(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact),
            b(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact);
        expect_other_bytes_from_another_table<T_input>(a, b, rig.cameras, run_n);
      }
    }
}
TEST(BlendRemappedTest, TheStitchersReadTheirTables) {
  check_the_blends_read_their_tables<uchar4, float4, uchar4>();
  check_the_blends_read_their_tables<uchar4, half3, uchar4>();
  check_the_blends_read_their_tables<uchar4, float3, uchar4>();
  check_the_blends_read_their_tables<half4, half4, half4>();
  check_the_blends_read_their_tables<half4, half4, Rgb10A2>();
  check_the_blends_read_their_tables<float4, float4, float4>();
}

// A blend that stages its result in the remap scratch has to say so. A frame that remaps first
// clears the first camera's buffer outside its grid only when it is told a blend wrote there,
// and otherwise blends what the earlier frame left: where the camera that owns a pixel has
// nothing, the blend falls back on the other cameras' buffers.
//
// No stitcher goes from one route to the other by itself. The pyramid dump sends one down the
// route that remaps for a frame, and this does what the dump does, by hand: the table is set
// aside, and the blend context with it, because a context belongs to one route. So the frames
// are one that remaps into a canvas the blend writes directly, which leaves the scratch clean,
// one that reads the cameras through their maps into a canvas it cannot write, and one that
// remaps again. A second stitcher remaps all three.
template <typename T_input, class Pano, class Run>
void expect_a_staged_blend_is_cleared_away(
    Pano& switched,
    Pano& remap_first,
    Pano& spare,
    const std::vector<Camera>& cameras,
    Run run) {
  for (Pano* pano : {&switched, &remap_first, &spare})
    ASSERT_TRUE(pano->status().ok()) << pano->status().message();
  ASSERT_TRUE(switched.blend_taps() != nullptr);
  ASSERT_TRUE(remap_first.blend_taps() != nullptr);
  remap_first.blend_taps().reset();
  // The table while the stitcher remaps. The spare stitcher holds the context of the route the
  // stitcher is not on, and blends nothing.
  Taps table = std::move(switched.blend_taps());
  for (int frame = 0; frame < 3; ++frame) {
    Frames<T_input> inputs;
    inputs.fill(cameras, frame);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    if (frame > 0) {
      std::swap(table, switched.blend_taps());
      switched.swap_blend_context(spare);
    }
    const bool staged = frame == 1;
    ASSERT_EQ(staged, switched.blend_taps() != nullptr);
    auto new_result = run(switched, inputs.ptrs, nullptr, staged ? larger_canvas(switched) : dirty_canvas(switched));
    auto old_result =
        run(remap_first, inputs.ptrs, nullptr, staged ? larger_canvas(remap_first) : dirty_canvas(remap_first));
    ASSERT_TRUE(new_result.ok()) << new_result.status().message();
    ASSERT_TRUE(old_result.ok()) << old_result.status().message();
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    auto a = new_result.ConsumeValueOrDie(), b = old_result.ConsumeValueOrDie();
    ASSERT_EQ(a->size(), b->size());
    std::vector<unsigned char> ah(a->size()), bh(b->size());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(ah.data(), a->data(), ah.size(), cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(bh.data(), b->data(), bh.size(), cudaMemcpyDeviceToHost));
    EXPECT_EQ(ah, bh) << "frame=" << frame;
  }
}

template <typename P, typename C, typename T_input>
void check_staged_blends_are_cleared_away() {
  for (const auto& [name, blend] : soft_blends())
    for (bool compact : {false, true}) {
      SCOPED_TRACE(::testing::Message() << name << (compact ? ", compact" : ", standard"));
      {
        SCOPED_TRACE("two cameras");
        const Rig rig = warped_rig(2);
        const ControlMasks m = two_camera_masks(rig.masks);
        Pano2<P, C> a(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact),
            b(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact),
            c(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact);
        expect_a_staged_blend_is_cleared_away<T_input>(a, b, c, rig.cameras, run_two);
      }
      if constexpr (kThreeCamerasLink<P, C>) {
        for (bool fused : {false, true}) {
          SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
          const Rig rig = warped_rig(3);
          const ControlMasks3 m = three_camera_masks(rig.masks);
          Pano3<P, C> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
              b(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
              c(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact);
          expect_a_staged_blend_is_cleared_away<T_input>(a, b, c, rig.cameras, run_three(fused));
        }
      }
      {
        SCOPED_TRACE("four cameras");
        const Rig rig = warped_rig(4);
        PanoN<P, C> a(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact),
            b(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact),
            c(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact);
        expect_a_staged_blend_is_cleared_away<T_input>(a, b, c, rig.cameras, run_n);
      }
    }
}
TEST(BlendRemappedTest, AStagedBlendIsClearedAwayBeforeARemap) {
  check_staged_blends_are_cleared_away<uchar4, float4, uchar4>();
  check_staged_blends_are_cleared_away<uchar4, half3, uchar4>();
  check_staged_blends_are_cleared_away<uchar4, float3, uchar4>();
  check_staged_blends_are_cleared_away<half4, half4, half4>();
  check_staged_blends_are_cleared_away<half4, half4, Rgb10A2>();
  check_staged_blends_are_cleared_away<float4, float4, float4>();
}

//------------------------------------------------------------------------------
// Where the result goes
//------------------------------------------------------------------------------

// A canvas the size of the panorama whose rows are longer than their pixels. The blend can
// convert into one a pixel at a time, but cannot write it as the flat buffer its workspace is.
template <class Pano>
std::unique_ptr<CudaMat<typename Pano::Pipeline>> padded_canvas(
    const Pano& pano,
    std::vector<std::unique_ptr<CudaMat<unsigned char>>>& rows) {
  using P = typename Pano::Pipeline;
  const int pitch = (pano.canvas_width() + 5) * static_cast<int>(sizeof(P));
  rows.push_back(std::make_unique<CudaMat<unsigned char>>(kBatch, pitch, pano.canvas_height()));
  EXPECT_EQ(cudaSuccess, cudaMemset(rows.back()->data(), 0xA5, rows.back()->size()));
  return std::make_unique<CudaMat<P>>(
      SurfaceInfo{pano.canvas_width(), pano.canvas_height(), pitch, rows.back()->data()}, kBatch);
}

template <typename T>
std::vector<unsigned char> bytes_of(const CudaMat<T>& mat) {
  std::vector<unsigned char> bytes(mat.size());
  EXPECT_EQ(cudaSuccess, cudaMemcpy(bytes.data(), mat.data(), bytes.size(), cudaMemcpyDeviceToHost));
  return bytes;
}

// process() with no canvas and the request to borrow the workspace's.
const auto borrow_two = [](auto& pano, const auto& inputs, cudaStream_t stream) {
  return pano.process(*inputs[0], *inputs[1], stream, nullptr, /*borrow_workspace_output=*/true);
};
auto borrow_three(bool fused) {
  return [fused](auto& pano, const auto& inputs, cudaStream_t stream) {
    return pano.process(*inputs[0], *inputs[1], *inputs[2], stream, nullptr, fused, /*borrow_workspace_output=*/true);
  };
}
const auto borrow_n = [](auto& pano, const auto& inputs, cudaStream_t stream) {
  return pano.process(inputs, stream, nullptr, /*borrow_workspace_output=*/true);
};

// The canvases a caller can ask for. One the blend can write takes the result directly and the
// workspace is left alone: a canvas of the workspace's own pixel type and shape, or an 8-bit one
// the size of the panorama, its rows padded or not. A canvas borrowed from the workspace is the
// staging buffer itself. Any other gets a copy of a result staged in that buffer. Only for those
// two has the blend written a buffer, and the stitcher has to say so when it is one the remaps
// fill, and only then. A compact pyramid is the exception: it blends its first level in that
// buffer (`in_place`) wherever the result goes, and says so after every frame. A compact workspace
// of the pipeline's own type lends that buffer to a caller that passes no canvas, so the one
// canvas a blend writes directly there is a canvas the caller brings.
enum class Canvas { kAllocated, kBorrowed, kPadded, kLarger, kBrought };
constexpr const char* kCanvasNames[] = {"allocated", "borrowed", "padded", "larger", "brought"};

// Frames through a stitcher that reads the cameras through their maps and one that remaps first,
// each canvas after each canvas, itself included. Before each frame the first stitcher's
// workspace is filled with a byte no frame leaves everywhere, so a buffer that still holds it was
// not written - and, the canvases being the same, not read either. So what that stitcher returns
// cannot depend on the frame before, and the one that remaps first, which meets each frame with
// its scratch as each kind of frame leaves it, has to return the same. `run` is as above and
// `borrow` one of the three above.
template <typename T_input, class Pano, class Run, class Borrow>
void expect_the_result_goes_where_the_canvas_can_take_it(
    Pano& remapped,
    Pano& remap_first,
    const std::vector<Camera>& cameras,
    bool compact,
    bool in_place,
    Run run,
    Borrow borrow) {
  constexpr bool kSameType = std::is_same_v<typename Pano::Pipeline, typename Pano::Compute>;
  ASSERT_TRUE(remapped.status().ok()) << remapped.status().message();
  ASSERT_TRUE(remap_first.status().ok()) << remap_first.status().message();
  ASSERT_TRUE(remapped.blend_taps() != nullptr);
  ASSERT_TRUE(remap_first.blend_taps() != nullptr);
  remap_first.blend_taps().reset();
  int frame = 0;
  constexpr Canvas A = Canvas::kAllocated, B = Canvas::kBorrowed, P = Canvas::kPadded, L = Canvas::kLarger;
  // All sixteen ordered pairs, in seventeen frames, and then the canvas the caller brings where
  // no canvas at all means a borrowed one.
  std::vector<Canvas> kinds = {A, A, B, A, P, A, L, B, B, P, B, L, P, P, L, L, A};
  if (kSameType && compact)
    kinds.push_back(Canvas::kBrought);
  for (const Canvas kind : kinds) {
    SCOPED_TRACE(::testing::Message() << kCanvasNames[static_cast<int>(kind)] << " canvas");
    Frames<T_input> inputs;
    inputs.fill(cameras, frame++);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    for (auto* buffer : remapped.workspace())
      if (buffer)
        ASSERT_EQ(cudaSuccess, cudaMemset(buffer->data(), 0x5A, buffer->size()));
    remapped.blend_wrote_scratch() = false;
    std::vector<std::unique_ptr<CudaMat<unsigned char>>> rows;
    const auto process = [&](Pano& pano) {
      switch (kind) {
        case Canvas::kAllocated:
          return run(pano, inputs.ptrs, nullptr, nullptr);
        case Canvas::kBorrowed:
          return borrow(pano, inputs.ptrs, nullptr);
        case Canvas::kPadded:
          return run(pano, inputs.ptrs, nullptr, padded_canvas(pano, rows));
        case Canvas::kBrought:
          return run(pano, inputs.ptrs, nullptr, dirty_canvas(pano));
        default:
          return run(pano, inputs.ptrs, nullptr, larger_canvas(pano));
      }
    };
    auto new_result = process(remapped);
    auto old_result = process(remap_first);
    ASSERT_TRUE(new_result.ok()) << new_result.status().message();
    ASSERT_TRUE(old_result.ok()) << old_result.status().message();
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    const auto a = new_result.ConsumeValueOrDie(), b = old_result.ConsumeValueOrDie();
    ASSERT_EQ(a->size(), b->size());
    EXPECT_TRUE(bytes_of(*a) == bytes_of(*b)) << "the canvas is not the one a stitcher that remaps first writes";

    const bool borrowed = kSameType && (kind == Canvas::kBorrowed || (kind == Canvas::kAllocated && compact));
    const bool staged = kind == Canvas::kLarger || (kSameType && kind == Canvas::kPadded);
    if (kind != Canvas::kPadded && kind != Canvas::kLarger)
      EXPECT_EQ(!borrowed, a->owns_memory());
    const auto workspace = remapped.workspace();
    for (size_t i = 0; i < workspace.size(); ++i) {
      if (!workspace[i]) {
        EXPECT_TRUE(compact && i > 0);
        continue;
      }
      const std::vector<unsigned char> bytes = bytes_of(*workspace[i]);
      const bool untouched = std::all_of(bytes.begin(), bytes.end(), [](unsigned char v) { return v == 0x5A; });
      EXPECT_EQ(!(i == 0 && (borrowed || staged || in_place)), untouched) << "workspace buffer " << i;
    }
    EXPECT_EQ(
        in_place || ((borrowed || staged) && remapped.stages_in_a_remap_buffer()), remapped.blend_wrote_scratch());
  }
}

template <typename P, typename C, typename T_input>
void check_the_result_goes_where_the_canvas_can_take_it() {
  for (const auto& [name, blend] : soft_blends())
    for (bool compact : {false, true}) {
      SCOPED_TRACE(::testing::Message() << name << (compact ? ", compact" : ", standard"));
      const bool in_place = compact && blend.mode == BlendMode::kLaplacian && blend.num_levels > 1;
      {
        SCOPED_TRACE("two cameras");
        const Rig rig = warped_rig(2);
        const ControlMasks m = two_camera_masks(rig.masks);
        Pano2<P, C> a(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact),
            b(kBatch, blend, m, true, /*minimize_blend=*/false, 0, compact);
        expect_the_result_goes_where_the_canvas_can_take_it<T_input>(
            a, b, rig.cameras, compact, in_place, run_two, borrow_two);
      }
      if constexpr (kThreeCamerasLink<P, C>) {
        for (bool fused : {false, true}) {
          SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
          const Rig rig = warped_rig(3);
          const ControlMasks3 m = three_camera_masks(rig.masks);
          Pano3<P, C> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact),
              b(kBatch, blend, m, true, 0, /*minimize_blend=*/false, compact);
          expect_the_result_goes_where_the_canvas_can_take_it<T_input>(
              a, b, rig.cameras, compact, in_place, run_three(fused), borrow_three(fused));
        }
      }
      {
        SCOPED_TRACE("four cameras");
        const Rig rig = warped_rig(4);
        PanoN<P, C> a(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact),
            b(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, compact);
        expect_the_result_goes_where_the_canvas_can_take_it<T_input>(
            a, b, rig.cameras, compact, in_place, run_n, borrow_n);
      }
    }
}
TEST(BlendRemappedTest, TheResultGoesWhereTheCanvasCanTakeIt) {
  check_the_result_goes_where_the_canvas_can_take_it<uchar4, float4, uchar4>();
  check_the_result_goes_where_the_canvas_can_take_it<uchar4, half3, uchar4>();
  check_the_result_goes_where_the_canvas_can_take_it<uchar4, float3, uchar4>();
  check_the_result_goes_where_the_canvas_can_take_it<half4, half4, half4>();
  check_the_result_goes_where_the_canvas_can_take_it<half4, half4, Rgb10A2>();
  check_the_result_goes_where_the_canvas_can_take_it<float4, float4, float4>();
}

// A canvas borrowed from the workspace is a view of the buffer the blend stages its result in,
// and over a seam image that is not the canvas's size the view does not have that buffer's
// shape. The route that remaps first returns such a view as it is, and so must this one: copying
// the buffer onto a view of itself moves every row after the first. Over a seam image wider than
// the canvas the view lies inside the buffer, so its bytes can be compared. The three-camera
// stitcher takes such an image from masks filled in memory. The two-camera one pads a narrower
// image and asserts against a wider one, so it gets here only where assertions are compiled
// out. The N-camera one pads a narrower image too and refuses a wider one, after an assertion of
// its own, so its staging buffer always has the canvas's shape.
ControlMasksN with_a_wider_seam_image(ControlMasksN masks, int last_label) {
  const cv::Mat seam = masks.whole_seam_mask_indexed;
  cv::Mat wider(seam.rows, seam.cols + 6, CV_8U, cv::Scalar(last_label));
  seam.copyTo(wider(cv::Rect(0, 0, seam.cols, seam.rows)));
  masks.whole_seam_mask_indexed = wider;
  return masks;
}
// What the test is about: the canvas a frame came back in is a view of the buffer the result is
// staged in, and that buffer is wider than it.
template <class Pano, class Result>
void expect_a_view_of_a_wider_buffer(Pano& pano, const Result& result) {
  if (!result.ok())
    return;
  const auto& canvas = *result.ValueOrDie();
  const auto& staged = *pano.workspace()[0];
  EXPECT_FALSE(canvas.owns_memory());
  EXPECT_EQ(static_cast<const void*>(canvas.data_raw()), static_cast<const void*>(staged.data_raw()));
  EXPECT_LT(canvas.width(), staged.width());
}
TEST(BlendRemappedTest, ABorrowedCanvasOfAnotherShapeIsReturnedAsItIs) {
  for (const auto& [name, blend] : soft_blends()) {
    for (bool fused : {false, true}) {
      SCOPED_TRACE(::testing::Message() << name << (fused ? ", three cameras, fused remap" : ", three cameras"));
      const Rig rig = warped_rig(3);
      const ControlMasks3 m = three_camera_masks(with_a_wider_seam_image(rig.masks, 2));
      Pano3<float4, float4> a(kBatch, blend, m, true, 0, /*minimize_blend=*/false),
          b(kBatch, blend, m, true, 0, /*minimize_blend=*/false);
      expect_the_same_bytes_without<float4>(
          &Pano3<float4, float4>::blend_taps,
          a,
          b,
          rig.cameras,
          [fused](auto& pano, const auto& inputs, cudaStream_t stream, auto) {
            auto result = borrow_three(fused)(pano, inputs, stream);
            expect_a_view_of_a_wider_buffer(pano, result);
            return result;
          });
    }
#ifdef NDEBUG
    {
      SCOPED_TRACE(::testing::Message() << name << ", two cameras");
      const Rig rig = warped_rig(2);
      const ControlMasks m = two_camera_masks(with_a_wider_seam_image(rig.masks, 1));
      Pano2<float4, float4> a(kBatch, blend, m, true, /*minimize_blend=*/false),
          b(kBatch, blend, m, true, /*minimize_blend=*/false);
      expect_the_same_bytes_without<float4>(
          &Pano2<float4, float4>::blend_taps,
          a,
          b,
          rig.cameras,
          [](auto& pano, const auto& inputs, cudaStream_t stream, auto) {
            auto result = borrow_two(pano, inputs, stream);
            expect_a_view_of_a_wider_buffer(pano, result);
            return result;
          });
    }
#endif
  }
}

// The line a stitcher that goes without a tap table prints unless it is built quiet
// (note_missing_tap_table()), whole. `line` is how it starts, which names the stitcher and the
// table. `table` is the size of the table it goes without, at four bytes a pixel: the size of
// the mask or the seam map the table would have been built over.
//
// A stitcher that asked for its table and did not get one puts that down to the device or its
// maps, and its frames take a slower route to the same bytes. One whose seam map is not the
// canvas's size did not ask: it gives that as the reason and says how its frames read the map,
// which is more than slower.
constexpr char kNotGiven[] =
    "the device did not give it, or this stitcher's maps cannot give one; frames take the "
    "slower route that needs none";
constexpr char kSeamMapOfAnotherSize[] = "the seam map is that size and the canvas is not";
constexpr char kReadByTheCanvas[] =
    "frames take the older route, which reads the seam map by the canvas's width and height";
std::string no_table_line(const char* line, cv::Size table, bool asked) {
  ::testing::Message whole;
  whole << line << " (" << table.width << "x" << table.height << ", "
        << 4 * static_cast<size_t>(table.width) * table.height << " bytes): ";
  if (asked)
    whole << kNotGiven;
  else
    whole << kSeamMapOfAnotherSize << ", so no canvas of this stitcher's would read it; " << kReadByTheCanvas;
  return (whole << "\n").GetString();
}

// That line in `out`, which is what a constructor printed. The line of a stitcher that asked for
// its table has nothing to say of a seam map's size, or of how frames read one.
void expect_the_line(const std::string& out, const char* line, cv::Size table, bool asked) {
  const std::string whole = no_table_line(line, table, asked);
  EXPECT_NE(out.find(whole), std::string::npos) << "\"" << whole << "\" in what was printed: \"" << out << "\"";
  if (asked)
    for (const char* of_a_seam_map : {kSeamMapOfAnotherSize, kReadByTheCanvas})
      EXPECT_EQ(out.find(of_a_seam_map), std::string::npos)
          << "\"" << of_a_seam_map << "\" in what was printed: \"" << out << "\"";
}

// The table is built from the maps as a stitcher uploads them: CV_16U, a camera's two the same
// size, each one run of rows. Any others get no table, and nothing is thrown: a stitcher without
// a table remaps first, which is what it did with such maps before there were tables.
TEST(BlendRemappedTest, NoTableFromMapsThatAreNotAsUploaded) {
  const Rig rig = warped_rig(3);
  cv::Mat mask;
  two_camera_masks(rig.masks).whole_seam_mask_image.convertTo(mask, CV_32F);
  const std::vector<cv::Mat> xs = {rig.masks.img_col[0], rig.masks.img_col[1]};
  const std::vector<cv::Mat> ys = {rig.masks.img_row[0], rig.masks.img_row[1]};
  const std::vector<cv::Point> positions = {
      cv::Point(rig.cameras[0].x, rig.cameras[0].y), cv::Point(rig.cameras[1].x, rig.cameras[1].y)};
  const auto table = [&](const std::vector<cv::Mat>& x, const std::vector<cv::Mat>& y, std::vector<cv::Point> at) {
    Taps taps;
    EXPECT_NO_THROW(taps = upload_lone_taps(mask, cudaLoneCameraMap, x, y, at));
    return taps;
  };
  ASSERT_TRUE(table(xs, ys, positions) != nullptr);

  // Each stand-in is at least the size of the map it replaces, so a table built from one all the
  // same would read inside it. A view of a wider image, whose rows are not one run of memory:
  const auto view_of = [](const cv::Mat& map) {
    cv::Mat wide(map.rows + 3, map.cols + 6, CV_16U, cv::Scalar(4321));
    const cv::Rect inside(2, 1, map.cols, map.rows);
    map.copyTo(wide(inside));
    return cv::Mat(wide(inside));
  };
  const auto taller = [](const cv::Mat& map) {
    cv::Mat out(map.rows + 1, map.cols, CV_16U, cv::Scalar(0));
    map.copyTo(out.rowRange(0, map.rows));
    return out;
  };
  const auto as_float = [](const cv::Mat& map) {
    cv::Mat out;
    map.convertTo(out, CV_32F);
    return out;
  };
  ASSERT_FALSE(view_of(xs[0]).isContinuous());
  const std::vector<std::pair<const char*, std::function<cv::Mat(const cv::Mat&)>>> changes = {
      {"a view", view_of}, {"another size", taller}, {"another element type", as_float}};
  for (const auto& [what, change] : changes)
    for (int camera = 0; camera < 2; ++camera)
      for (bool rows : {false, true}) {
        SCOPED_TRACE(::testing::Message() << what << ", camera " << camera << (rows ? ", row map" : ", column map"));
        std::vector<cv::Mat> x = xs, y = ys;
        cv::Mat& map = (rows ? y : x)[camera];
        map = change(map);
        EXPECT_TRUE(table(x, y, positions) == nullptr);
      }
  // A list longer than the others.
  std::vector<cv::Mat> more_x = xs, more_y = ys;
  more_x.push_back(rig.masks.img_col[2]);
  more_y.push_back(rig.masks.img_row[2]);
  std::vector<cv::Point> more_positions = positions;
  more_positions.emplace_back(rig.cameras[2].x, rig.cameras[2].y);
  EXPECT_TRUE(table(xs, more_y, positions) == nullptr);
  EXPECT_TRUE(table(xs, ys, more_positions) == nullptr);
  EXPECT_TRUE(table(more_x, more_y, positions) == nullptr);

  // A canvas with no pixels has nothing to allocate, and a table without memory is no table: a
  // stitcher that kept one would take the tap route and read through a null pointer.
  Taps of_nothing;
  EXPECT_NO_THROW(of_nothing = upload_lone_taps(cv::Mat(), cudaLoneCameraMap, xs, ys, positions));
  EXPECT_TRUE(of_nothing == nullptr);

  // Nor is a table the device will not take: 2^40 taps are four tebibytes. The refused allocation
  // must not stay behind as this thread's last CUDA error either. The stitcher that then remaps
  // first would find it at the end of its first remap and report it as that frame's.
  int no_tap = kNoLoneTap;
  (void)cudaGetLastError();
  EXPECT_TRUE(hm::detail::upload_tap_table(&no_tap, 1 << 20, 1 << 20) == nullptr);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  // An error that was already pending is not the uploader's to clear: the constructors ask for
  // their scratch and their maps before the table and read none of the results. One stays
  // pending, with the code of whichever call failed last.
  void* refused = nullptr;
  EXPECT_NE(hm::gpu::allocate_device_ready(&refused, size_t{1} << 42), cudaSuccess);
  EXPECT_TRUE(hm::detail::upload_tap_table(&no_tap, 1 << 20, 1 << 20) == nullptr);
  EXPECT_NE(cudaGetLastError(), cudaSuccess);

  // A stitcher over such maps is built as it was before, without a table and without an exception.
  // Unless it is built quiet it says that it goes without: its status is ok and its frames come
  // out the same, so nothing else tells them from frames that take half as long. Every Laplacian
  // that would have read the table says so, a pyramid as well as one level. Alpha is not asked:
  // it builds its weights from the maps before any table, and refuses a camera whose two maps
  // differ in size. Each of the builders below gives back the size of its stitcher's mask, which
  // is the size of the table it went without.
  const auto expect_no_table = [](auto& pano) {
    EXPECT_TRUE(pano.status().ok()) << pano.status().message();
    EXPECT_TRUE(pano.blend_taps() == nullptr);
    return pano.soft_seam_size();
  };
  const auto printed = [](const auto& build, bool quiet) {
    testing::internal::CaptureStdout();
    try {
      build(quiet);
    } catch (...) {
      ADD_FAILURE() << "the constructor threw";
    }
    const std::string out = testing::internal::GetCapturedStdout();
    // googletest prints an expectation that fails as it fails, which is into the capture.
    if (::testing::Test::HasFailure())
      std::cout << out;
    return out;
  };
  // Whether what a constructor printed names `what`. The text goes with the check, so that the one that fails shows
  // what was printed instead.
  const auto expect_says = [&](const auto& build, bool quiet, const char* what, bool expected) {
    const std::string out = printed(build, quiet);
    EXPECT_EQ(out.find(what) != std::string::npos, expected)
        << "\"" << what << "\" in what was printed: \"" << out << "\"";
  };
  // The line whole, from a stitcher that was not built quiet, with the size of its own mask.
  const auto expect_it_says_so = [&](const auto& build, const char* line) {
    cv::Size mask;
    const std::string out = printed([&](bool quiet) { mask = build(quiet); }, /*quiet=*/false);
    expect_the_line(out, line, mask, /*asked=*/true);
  };
  int laplacians = 0;
  for (const auto& named : soft_blends()) {
    const BlendSettings& blend = named.second;
    if (blend.mode != BlendMode::kLaplacian)
      continue;
    ++laplacians;
    SCOPED_TRACE(named.first);
    const auto two = [&](bool quiet) {
      ControlMasks m = two_camera_masks(warped_rig(2).masks);
      m.img2_row = taller(m.img2_row);
      Pano2<uchar4, float4> pano(kBatch, blend, m, quiet, /*minimize_blend=*/false);
      return expect_no_table(pano);
    };
    const auto three = [&](bool quiet) {
      ControlMasks3 m = three_camera_masks(rig.masks);
      m.img1_row = taller(m.img1_row);
      Pano3<uchar4, float4> pano(kBatch, blend, m, quiet, 0, /*minimize_blend=*/false);
      return expect_no_table(pano);
    };
    const auto four = [&](bool quiet) {
      ControlMasksN m = warped_rig(4).masks;
      m.img_row[3] = taller(m.img_row[3]);
      PanoN<uchar4, float4> pano(kBatch, blend, m, /*minimize_blend=*/false, quiet);
      return expect_no_table(pano);
    };
    // And ones that do get their tables, which have nothing to say about it.
    const auto two_with_a_table = [&](bool quiet) {
      Pano2<uchar4, float4> pano(kBatch, blend, two_camera_masks(warped_rig(2).masks), quiet, false);
      EXPECT_TRUE(pano.blend_taps() != nullptr);
    };
    const auto three_with_a_table = [&](bool quiet) {
      Pano3<uchar4, float4> pano(kBatch, blend, three_camera_masks(rig.masks), quiet, 0, /*minimize_blend=*/false);
      EXPECT_TRUE(pano.blend_taps() != nullptr);
    };
    const auto four_with_a_table = [&](bool quiet) {
      PanoN<uchar4, float4> pano(kBatch, blend, warped_rig(4).masks, /*minimize_blend=*/false, quiet);
      EXPECT_TRUE(pano.blend_taps() != nullptr);
    };
    expect_it_says_so(two, "CudaStitchPano: no lone-tap table");
    expect_it_says_so(three, "CudaStitchPano3: no lone-tap table");
    expect_it_says_so(four, "CudaStitchPanoN: no lone-tap table");
    expect_says(two, true, "lone-tap", false);
    expect_says(three, true, "lone-tap", false);
    expect_says(four, true, "lone-tap", false);
    expect_says(two_with_a_table, false, "lone-tap", false);
    expect_says(three_with_a_table, false, "lone-tap", false);
    expect_says(four_with_a_table, false, "lone-tap", false);
  }
  // One level, and pyramids.
  EXPECT_GE(laplacians, 3);
}

// A pyramid's levels are asked for when the stitcher is built, as its tap tables are, and ahead
// of them (allocate_levels_ahead()): left to the first frame, a level would be refused by a
// device that had just given a table the stitcher could have gone without. So the levels are all
// there before the first frame and no frame asks for more, on either route and under a blend
// that minimizes. `run` is as for expect_the_same_bytes(), and `in_context` whether the frames
// blend in the context at all: one level over the whole canvas is a single pass that does not.
//
// Whichever route blends in the context first tells it where each camera can be non-zero: the
// camera's grid, where the blend's buffers put it. A context told nothing builds every level
// whole, which changes no byte and costs the time the extents are there to save. It has to be
// told before its first blend, which latches what it knows then (levelExtents) and builds within
// that from then on: told later, the context takes the grids, since they lie inside the whole
// image it latched, and goes on building every level whole. So what was latched is looked at as
// well as what was told, and after the first frame as well as the second.
template <class Pano>
void expect_the_extents_are_the_grids(const Pano& pano, const std::vector<Camera>& cameras) {
  const auto corners = [](const ImageExtent& e) { return std::make_tuple(e.x0, e.y0, e.x1, e.y1); };
  const std::vector<ImageExtent> told = pano.image_extents();
  const Latched latched = pano.latched_extents();
  const cv::Point origin = pano.blend_origin();
  EXPECT_EQ(pano.minimizes_blend(), origin != cv::Point(0, 0));
  ASSERT_EQ(told.size(), cameras.size());
  ASSERT_EQ(latched.level0.size(), cameras.size());
  const ImageExtent whole{0, 0, latched.size.width, latched.size.height};
  size_t cut = 0;
  for (size_t i = 0; i < cameras.size(); ++i) {
    const Camera& c = cameras[i];
    const int x = c.x - origin.x, y = c.y - origin.y;
    const ImageExtent grid{x, y, x + c.grid_w, y + c.grid_h};
    EXPECT_EQ(corners(told[i]), corners(grid)) << "camera " << i;
    // A compact workspace blends in place over the first camera's levels and builds them whole.
    const bool built_whole = latched.in_place && i == 0;
    const ImageExtent built = built_whole ? whole : clip_extent(grid, whole.x1, whole.y1);
    EXPECT_EQ(corners(latched.level0[i]), corners(built)) << "camera " << i << ", as latched";
    cut += !built_whole && corners(built) != corners(whole);
  }
  // Over the whole canvas some camera's levels are cut short, or what was latched would say
  // nothing that a context told nothing would not. The region of a blend that minimizes can lie
  // inside every grid.
  if (!pano.minimizes_blend())
    EXPECT_GT(cut, 0u);
}

template <class Pano, class Run>
void expect_the_pyramid_is_there_before_the_first_frame(
    Pano& pano,
    const std::vector<Camera>& cameras,
    int levels,
    bool in_context,
    Run run) {
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  size_t bytes;
  bool asked, blended;
  std::tie(bytes, asked, blended) = pano.pyramid();
  EXPECT_FALSE(blended);
  // Every context is asked. One level is blended straight into the output, and its context keeps
  // no level: the N-camera one has its table of level pointers, which is not counted here.
  EXPECT_TRUE(asked);
  EXPECT_EQ(levels > 1, bytes > 0);
  for (int frame = 0; frame < 2; ++frame) {
    Frames<typename Pano::Pipeline> inputs;
    inputs.fill(cameras, frame);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto result = run(pano, inputs.ptrs, nullptr, std::unique_ptr<CudaMat<typename Pano::Pipeline>>());
    ASSERT_TRUE(result.ok()) << result.status().message();
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    EXPECT_EQ(pano.pyramid(), std::make_tuple(bytes, true, in_context)) << "frame=" << frame;
    if (in_context) {
      SCOPED_TRACE(::testing::Message() << "after frame " << frame);
      expect_the_extents_are_the_grids(pano, cameras);
    }
  }
}

#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(BlendRemappedTest, APyramidsLevelsAreAskedForAtConstruction) {
  using P = uchar4;
  using C = float4;
  // With its table, with the table taken away, and under a blend that minimizes, which has none.
  enum class Route { kGathers, kRemapsFirst, kMinimizes };
  constexpr const char* kRouteNames[] = {"", ", no table", ", minimized"};
  for (int levels : {1, 2, 4})
    for (bool compact : {false, true})
      for (const Route route : {Route::kGathers, Route::kRemapsFirst, Route::kMinimizes}) {
        SCOPED_TRACE(
            ::testing::Message() << levels << " levels" << (compact ? ", compact" : ", standard")
                                 << kRouteNames[static_cast<int>(route)]);
        const BlendSettings blend(levels);
        const bool minimize = route == Route::kMinimizes;
        const bool in_context = levels > 1 || route != Route::kGathers;
        const auto a_rig = [&](int n) { return minimize ? minimized_rig(n) : warped_rig(n); };
        const auto prepare = [&](auto& pano) {
          ASSERT_EQ(minimize, pano.minimizes_blend());
          ASSERT_EQ(!minimize, pano.blend_taps() != nullptr);
          if (route == Route::kRemapsFirst)
            pano.blend_taps().reset();
        };
        {
          SCOPED_TRACE("two cameras");
          const Rig rig = a_rig(2);
          Pano2<P, C> pano(kBatch, blend, two_camera_masks(rig.masks), true, minimize, 0, compact);
          prepare(pano);
          expect_the_pyramid_is_there_before_the_first_frame(pano, rig.cameras, levels, in_context, run_two);
        }
        for (bool fused : {false, true}) {
          SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
          const Rig rig = a_rig(3);
          Pano3<P, C> pano(kBatch, blend, three_camera_masks(rig.masks), true, 0, minimize, compact);
          prepare(pano);
          expect_the_pyramid_is_there_before_the_first_frame(pano, rig.cameras, levels, in_context, run_three(fused));
        }
        {
          SCOPED_TRACE("four cameras");
          const Rig rig = a_rig(4);
          PanoN<P, C> pano(kBatch, blend, rig.masks, minimize, true, 0, compact);
          prepare(pano);
          expect_the_pyramid_is_there_before_the_first_frame(pano, rig.cameras, levels, in_context, run_n);
        }
      }
}
#endif

// A level the device refuses while a stitcher is built is left to the first frame, which asks
// again and returns the error. Like a refused table, the refusal must not stay behind as this
// thread's last CUDA error, where the first frame's remap would find it and report it as its
// own, and an error that was already pending is not the constructor's to clear. Level 1 of an
// image 2^20 pixels square is four tebibytes.
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
TEST(BlendRemappedTest, ARefusedLevelIsLeftToTheFirstFrame) {
  constexpr int kSide = 1 << 20, kChannels = 4;
  float* d_small = nullptr;
  ASSERT_EQ(cudaSuccess, hm::gpu::allocate_device_ready(&d_small, 64 * sizeof(float)));
  const auto check = [&](auto& context, auto& pending, const auto& blend) {
    (void)cudaGetLastError();
    allocate_levels_ahead(context, kChannels);
    EXPECT_EQ(context.allocation_size, 0u);
    EXPECT_FALSE(context.initialized);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    // The first frame asks again and returns what the device says to that. Nothing is launched
    // before the levels are there, so the images can be any size.
    const cudaError_t refusal = context.allocateLevels(kChannels);
    EXPECT_NE(refusal, cudaSuccess);
    EXPECT_NE(refusal, cudaErrorInvalidValue);
    // The blend reports the refusal on stderr. That is kept out of this test's log, where "out of
    // memory" reads as a device that was full.
    testing::internal::CaptureStderr();
    const cudaError_t returned = blend(context);
    testing::internal::GetCapturedStderr();
    EXPECT_EQ(returned, refusal);
    EXPECT_EQ(context.allocation_size, 0u);
    EXPECT_FALSE(context.initialized);
    (void)cudaGetLastError();

    void* refused = nullptr;
    EXPECT_NE(hm::gpu::allocate_device_ready(&refused, size_t{1} << 42), cudaSuccess);
    allocate_levels_ahead(pending, kChannels);
    EXPECT_NE(cudaGetLastError(), cudaSuccess);
  };
  {
    SCOPED_TRACE("two images");
    CudaBatchLaplacianBlendContext<float> context(kSide, kSide, 2, 1), pending(kSide, kSide, 2, 1);
    check(context, pending, [&](auto& c) {
      return cudaBatchedLaplacianBlendWithContext<float, float>(d_small, d_small, d_small, d_small, c, kChannels, 0);
    });
  }
  {
    SCOPED_TRACE("three images");
    CudaBatchLaplacianBlendContext3<float> context(kSide, kSide, 2, 1), pending(kSide, kSide, 2, 1);
    check(context, pending, [&](auto& c) {
      return cudaBatchedLaplacianBlendWithContext3<float, float>(
          d_small, d_small, d_small, d_small, d_small, c, kChannels, 0);
    });
  }
  {
    SCOPED_TRACE("N images");
    CudaBatchLaplacianBlendContextN<float, 2> context(kSide, kSide, 2, 1), pending(kSide, kSide, 2, 1);
    const std::vector<const float*> images = {d_small, d_small};
    check(context, pending, [&](auto& c) {
      return cudaBatchedLaplacianBlendWithContextN<float, float, 2, 4>(images, d_small, d_small, c, 0);
    });
  }
  EXPECT_EQ(cudaSuccess, hm::gpu::free_device_ready(d_small));
}
#endif

#if GPU_BACKEND_CUDA
// The order a constructor asks the device in, and what the order is for. With a device that gives
// everything, the tap table is the last request and every level of the pyramid comes before it:
// a blend context uses the caller stream; ready allocations use the explicit legacy stream,
// which tells the two apart. Then the same stitcher is built on a device half a table short of all
// that. It is refused the table and nothing else, says so, has its whole pyramid and stitches
// the bytes of the first, by the route that needs no table. Asked for the other way round, the
// table would be given and a level refused. `make` is (quiet) -> a stitcher, `table_of` its
// table, and `line` what it prints when it goes without.
template <class Make, class TableOf, class Run>
void expect_a_device_short_of_the_table_keeps_the_pyramid(
    const Make& make,
    const TableOf& table_of,
    const std::string& line,
    const std::vector<Camera>& cameras,
    Run run) {
  using Request = device_requests::Request;
  std::vector<Request> asked;
  size_t held = 0;
  decltype(make(true)) whole, short_of;
  {
    device_requests::Watch watch;
    whole = make(/*quiet=*/true);
    asked = watch.journal();
    // The constructor can release unused remap scratch after the table succeeds.
    // Refuse only the table at the construction peak, not an earlier required image.
    for (const auto& request : asked)
      held = std::max(held, request.held + request.bytes);
  }
  ASSERT_TRUE(whole->status().ok()) << whole->status().message();
  ASSERT_TRUE(table_of(*whole) != nullptr);
  const void* const table = table_of(*whole)->data();
  ASSERT_FALSE(asked.empty());
  EXPECT_EQ(asked.back().pointer, table) << "the table is not the last thing the constructor asked for";
  const auto at = std::find_if(asked.begin(), asked.end(), [&](const Request& r) { return r.pointer == table; });
  ASSERT_TRUE(at != asked.end());
  const auto is_a_level = [](const Request& r) { return r.ordered; };
  EXPECT_GT(std::count_if(asked.begin(), at, is_a_level), 0);
  EXPECT_EQ(std::count_if(at, asked.end(), is_a_level), 0) << "a level was asked for after the table";
  const auto pyramid = whole->pyramid();
  EXPECT_GT(std::get<0>(pyramid), 0u);

  std::string printed;
  {
    device_requests::Watch watch(held - at->bytes / 2);
    testing::internal::CaptureStdout();
    short_of = make(/*quiet=*/false);
    printed = testing::internal::GetCapturedStdout();
    asked = watch.journal();
  }
  ASSERT_TRUE(short_of->status().ok()) << short_of->status().message();
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_TRUE(table_of(*short_of) == nullptr) << "the device gave the table";
  EXPECT_EQ(short_of->pyramid(), pyramid) << "the device refused a level";
  EXPECT_EQ(std::count_if(asked.begin(), asked.end(), [](const Request& r) { return r.pointer == nullptr; }), 1);
  EXPECT_NE(printed.find(line), std::string::npos) << "\"" << line << "\" in what was printed: \"" << printed << "\"";
  expect_the_same_bytes<uchar4>(*short_of, *whole, cameras, run);
}

// A device that refuses a level in the middle of a pyramid while a stitcher is built, and gives
// it everything else: the levels before that one and the table, which is asked for after them.
// The constructor does not report it, prints nothing and leaves no error behind, and the
// stitcher comes up with part of its pyramid. The first frame asks for the rest, buffer by
// buffer: the level that was refused has some of its buffers and not the others. On a device
// that has room by then the stitcher gets them, in a frame that reads the cameras through the
// table where the blend is over the whole canvas, and blends the bytes of one that never went
// short. On a device that still has none it is refused again and returns that. What comes after
// such a frame is the stitcher's own and older than the levels. The two- and three-camera
// stitchers keep the first error a frame returns and return it for every frame from then on.
// The N-camera stitcher keeps none: each frame asks again. `make` is () -> a stitcher, built
// quiet, and `gathers` whether its frames read the cameras through a lone-tap table.
template <class Make, class Run>
void expect_a_refused_level_fails_the_first_frame(
    const Make& make,
    const std::vector<Camera>& cameras,
    Run run,
    bool gathers,
    bool keeps_the_error) {
  using Request = device_requests::Request;
  std::vector<Request> asked;
  decltype(make()) whole, relieved, refused;
  {
    device_requests::Watch watch;
    whole = make();
    asked = watch.journal();
  }
  ASSERT_TRUE(whole->status().ok()) << whole->status().message();
  ASSERT_EQ(gathers, whole->blend_taps() != nullptr);
  const size_t whole_pyramid = std::get<0>(whole->pyramid());
  // The level in the middle of the ones the constructor asks for.
  std::vector<size_t> levels;
  for (size_t i = 0; i < asked.size(); ++i) {
    if (asked[i].ordered)
      levels.push_back(i);
  }
  ASSERT_GE(levels.size(), 3u);
  const device_requests::NoLevelsFrom no_more{levels[levels.size() / 2]};
  const auto refusals = [](const std::vector<Request>& journal) {
    return std::count_if(journal.begin(), journal.end(), [](const Request& r) { return r.pointer == nullptr; });
  };
  {
    device_requests::Watch watch(no_more);
    relieved = make();
    asked = watch.journal();
  }
  ASSERT_TRUE(relieved->status().ok()) << relieved->status().message();
  // One request refused: some of the pyramid, none of the levels after it, and the table.
  EXPECT_EQ(refusals(asked), 1);
  EXPECT_GT(std::get<0>(relieved->pyramid()), 0u);
  EXPECT_LT(std::get<0>(relieved->pyramid()), whole_pyramid);
  EXPECT_EQ(gathers, relieved->blend_taps() != nullptr);
  expect_the_same_bytes<uchar4>(*relieved, *whole, cameras, run);
  EXPECT_EQ(std::get<0>(relieved->pyramid()), whole_pyramid) << "the frames did not ask for the rest";
  // The frame that asked for the rest went by the table where there is one: nothing remapped.
  EXPECT_EQ(relieved->scratch_needs_clear(), gathers);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  // The frames and the canvas are the caller's, and are there before the device goes short.
  Frames<uchar4> inputs;
  inputs.fill(cameras, 0);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto canvas = dirty_canvas(*whole);
  {
    device_requests::Watch watch(no_more);
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    refused = make();
    const std::string printed = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    ASSERT_TRUE(refused->status().ok()) << refused->status().message();
    EXPECT_EQ(printed, "");
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_GT(std::get<0>(refused->pyramid()), 0u);
    EXPECT_LT(std::get<0>(refused->pyramid()), whole_pyramid);
    EXPECT_EQ(gathers, refused->blend_taps() != nullptr);
    EXPECT_FALSE(std::get<2>(refused->pyramid()));
    const size_t part = std::get<0>(refused->pyramid());
    // The blend reports the refusal on stderr, which is kept out of this test's log: "out of
    // memory" reads there as a device that was full.
    testing::internal::CaptureStderr();
    auto result = run(*refused, inputs.ptrs, nullptr, std::move(canvas));
    testing::internal::GetCapturedStderr();
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), cudaErrorMemoryAllocation);
    EXPECT_FALSE(std::get<2>(refused->pyramid()));
    EXPECT_EQ(std::get<0>(refused->pyramid()), part);
  }
  // The error is the caller's to clear, as after any call that failed.
  (void)cudaGetLastError();
  if (keeps_the_error) {
    EXPECT_EQ(refused->status().code(), cudaErrorMemoryAllocation);
    auto result = run(*refused, inputs.ptrs, nullptr, dirty_canvas(*whole));
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), cudaErrorMemoryAllocation);
    EXPECT_FALSE(std::get<2>(refused->pyramid())) << "the frame was blended";
    return;
  }
  EXPECT_TRUE(refused->status().ok()) << refused->status().message();
  expect_the_same_bytes<uchar4>(*refused, *whole, cameras, run);
  EXPECT_EQ(std::get<0>(refused->pyramid()), whole_pyramid);
}

TEST(BlendRemappedTest, ADeviceShortOfATableKeepsThePyramid) {
  using P = uchar4;
  using C = float4;
  for (int levels : {2, 4})
    for (bool compact : {false, true})
      // A blend of the whole canvas has the lone-tap table. One that minimizes has the hard
      // seam's, for the baseline it lays under its region.
      for (bool minimize : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << levels << " levels" << (compact ? ", compact" : ", standard")
                                 << (minimize ? ", minimized" : ""));
        const BlendSettings blend(levels);
        const auto a_rig = [&](int n) { return minimize ? minimized_rig(n) : warped_rig(n); };
        const auto table_of = [&](auto& pano) { return (minimize ? pano.hard_seam_taps() : pano.blend_taps()).get(); };
        const std::string table = minimize ? ": no hard-seam tap table" : ": no lone-tap table";
        {
          SCOPED_TRACE("two cameras");
          const Rig rig = a_rig(2);
          const ControlMasks m = two_camera_masks(rig.masks);
          expect_a_device_short_of_the_table_keeps_the_pyramid(
              [&](bool quiet) { return std::make_unique<Pano2<P, C>>(kBatch, blend, m, quiet, minimize, 0, compact); },
              table_of,
              "CudaStitchPano" + table,
              rig.cameras,
              run_two);
        }
        {
          SCOPED_TRACE("three cameras");
          const Rig rig = a_rig(3);
          const ControlMasks3 m = three_camera_masks(rig.masks);
          expect_a_device_short_of_the_table_keeps_the_pyramid(
              [&](bool quiet) { return std::make_unique<Pano3<P, C>>(kBatch, blend, m, quiet, 0, minimize, compact); },
              table_of,
              "CudaStitchPano3" + table,
              rig.cameras,
              run_three(false));
        }
        {
          SCOPED_TRACE("four cameras");
          const Rig rig = a_rig(4);
          expect_a_device_short_of_the_table_keeps_the_pyramid(
              [&](bool quiet) {
                return std::make_unique<PanoN<P, C>>(kBatch, blend, rig.masks, minimize, quiet, 0, compact);
              },
              table_of,
              "CudaStitchPanoN" + table,
              rig.cameras,
              run_n);
        }
      }
}

TEST(BlendRemappedTest, AStitcherRefusedALevelFailsItsFirstFrame) {
  using P = uchar4;
  using C = float4;
  const BlendSettings blend(4);
  for (bool compact : {false, true})
    for (bool minimize : {false, true}) {
      SCOPED_TRACE(::testing::Message() << (compact ? "compact" : "standard") << (minimize ? ", minimized" : ""));
      const auto a_rig = [&](int n) { return minimize ? minimized_rig(n) : warped_rig(n); };
      {
        SCOPED_TRACE("two cameras");
        const Rig rig = a_rig(2);
        const ControlMasks m = two_camera_masks(rig.masks);
        expect_a_refused_level_fails_the_first_frame(
            [&]() { return std::make_unique<Pano2<P, C>>(kBatch, blend, m, true, minimize, 0, compact); },
            rig.cameras,
            run_two,
            /*gathers=*/!minimize,
            /*keeps_the_error=*/true);
      }
      for (bool fused : {false, true}) {
        SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
        const Rig rig = a_rig(3);
        const ControlMasks3 m = three_camera_masks(rig.masks);
        expect_a_refused_level_fails_the_first_frame(
            [&]() { return std::make_unique<Pano3<P, C>>(kBatch, blend, m, true, 0, minimize, compact); },
            rig.cameras,
            run_three(fused),
            /*gathers=*/!minimize,
            /*keeps_the_error=*/true);
      }
      {
        SCOPED_TRACE("four cameras");
        const Rig rig = a_rig(4);
        expect_a_refused_level_fails_the_first_frame(
            [&]() { return std::make_unique<PanoN<P, C>>(kBatch, blend, rig.masks, minimize, true, 0, compact); },
            rig.cameras,
            run_n,
            /*gathers=*/!minimize,
            /*keeps_the_error=*/false);
      }
    }
}
#endif

// The levels are asked for in the default stream's order, and a frame uses them on a stream of
// its own. A blend context frees its levels in the default stream's order, behind its last
// blend, and memory freed there can be handed out again at once. So the request is followed by a
// wait for the default stream: what that stream was waiting for is over before the constructor
// returns, and a frame on any stream may touch the levels. Here it waits for a stream that is
// held up until another thread lets it go.
#if GPU_BACKEND_CUDA
struct Gate {
  std::mutex mutex;
  std::condition_variable opened;
  bool open = false;
};

void CUDART_CB wait_at_the_gate(void* data) {
  Gate& gate = *static_cast<Gate*>(data);
  std::unique_lock<std::mutex> lock(gate.mutex);
  gate.opened.wait(lock, [&] { return gate.open; });
}

TEST(BlendRemappedTest, LevelsAskedForAheadWaitForTheDefaultStream) {
  cudaStream_t held = nullptr;
  cudaEvent_t passed = nullptr;
  ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&held, cudaStreamNonBlocking));
  ASSERT_EQ(cudaSuccess, cudaEventCreateWithFlags(&passed, cudaEventDisableTiming));
  Gate gate;
  std::atomic<bool> let_go{false};
  const auto open_the_gate = [&] {
    let_go = true;
    {
      std::lock_guard<std::mutex> lock(gate.mutex);
      gate.open = true;
    }
    gate.opened.notify_all();
  };
  std::thread opener;
  // On every way out of this test the gate is opened, the opener joined and the held stream
  // drained before `gate` goes. A host function left waiting at a gate that is gone would hold
  // the default stream up for every test after this one, which would hang where this one failed.
  struct Finally {
    std::function<void()> then;
    ~Finally() {
      then();
    }
  } finally{[&] {
    open_the_gate();
    if (opener.joinable())
      opener.join();
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(held));
    EXPECT_EQ(cudaSuccess, cudaEventDestroy(passed));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(held));
  }};
  ASSERT_EQ(cudaSuccess, cudaLaunchHostFunc(held, wait_at_the_gate, &gate));
  EXPECT_EQ(cudaSuccess, cudaEventRecord(passed, held));
  // As a context's cleanup makes the default stream wait for the context's last blend.
  EXPECT_EQ(cudaSuccess, cudaStreamWaitEvent(nullptr, passed, 0));
  opener = std::thread([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    open_the_gate();
  });
  CudaBatchLaplacianBlendContext<float> context(64, 48, 3, 1);
  allocate_levels_ahead(context, 4);
  EXPECT_TRUE(let_go.load()) << "the levels were handed back while the default stream was still waiting";
  EXPECT_GT(context.allocation_size, 0u);
}
#endif

// A table with no tap in it blends the same bytes, only slower, so nothing above tells a
// stitcher that built one from a stitcher that built the right one. The tap camera `i` of a rig
// has for a canvas pixel is its map entry there, where the pixel is on its grid and the entry is
// a position a tap holds.
int tap_of(const Rig& rig, int i, int x, int y) {
  const Camera& c = rig.cameras[i];
  const int rx = x - c.x, ry = y - c.y;
  if (rx < 0 || ry < 0 || rx >= c.grid_w || ry >= c.grid_h)
    return kNoLoneTap;
  const int sx = rig.masks.img_col[i].at<uint16_t>(ry, rx), sy = rig.masks.img_row[i].at<uint16_t>(ry, rx);
  return sx < kLoneTapCoordLimit && sy < kLoneTapCoordLimit ? lone_tap(i, sx, sy) : kNoLoneTap;
}

// Under a one-level blend the mask is the seam, so the table is known whole: at every pixel the
// tap of the camera the seam gives it to. A crossfade has taps only outside its bands, and gives
// a pixel its seam camera does not cover to one that does; whichever camera a tap names there,
// it is that camera's tap for the pixel, and there are some.
template <class Pano>
void expect_the_cameras_taps(Pano& pano, const Rig& rig, const BlendSettings& blend) {
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  ASSERT_TRUE(pano.blend_taps() != nullptr);
  const cv::Mat& seam = rig.masks.whole_seam_mask_indexed;
  const CudaMat<int>& table = *pano.blend_taps();
  ASSERT_EQ(table.width(), seam.cols);
  ASSERT_EQ(table.height(), seam.rows);
  ASSERT_EQ(table.size(), seam.total() * sizeof(int));
  std::vector<int> taps(seam.total());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(taps.data(), table.data(), table.size(), cudaMemcpyDeviceToHost));
  size_t tapped = 0, untapped = 0;
  for (int y = 0; y < seam.rows; ++y)
    for (int x = 0; x < seam.cols; ++x) {
      const int tap = taps[static_cast<size_t>(y) * seam.cols + x];
      tapped += tap != kNoLoneTap;
      untapped += tap == kNoLoneTap;
      if (blend.mode == BlendMode::kLaplacian) {
        ASSERT_EQ(tap, tap_of(rig, seam.at<uchar>(y, x), x, y)) << "x=" << x << " y=" << y;
      } else if (tap != kNoLoneTap) {
        ASSERT_LT(lone_tap_camera(tap), static_cast<int>(rig.cameras.size())) << "x=" << x << " y=" << y;
        ASSERT_EQ(tap, tap_of(rig, lone_tap_camera(tap), x, y)) << "x=" << x << " y=" << y;
      }
    }
  // The rig has pixels of both kinds: under the seam most have a tap, under a crossfade some.
  EXPECT_GT(tapped, blend.mode == BlendMode::kLaplacian ? seam.total() / 2 : 0u);
  EXPECT_GT(untapped, 0u);
}

template <typename P, typename C>
void check_the_tables_hold_the_cameras_taps() {
  for (const auto& [name, blend] : single_pass_blends()) {
    SCOPED_TRACE(name);
    {
      SCOPED_TRACE("two cameras");
      const Rig rig = warped_rig(2);
      Pano2<P, C> pano(kBatch, blend, two_camera_masks(rig.masks), true, /*minimize_blend=*/false);
      expect_the_cameras_taps(pano, rig, blend);
    }
    {
      SCOPED_TRACE("three cameras");
      const Rig rig = warped_rig(3);
      Pano3<P, C> pano(kBatch, blend, three_camera_masks(rig.masks), true, 0, /*minimize_blend=*/false);
      expect_the_cameras_taps(pano, rig, blend);
    }
    {
      SCOPED_TRACE("four cameras");
      const Rig rig = warped_rig(4);
      PanoN<P, C> pano(kBatch, blend, rig.masks, /*minimize_blend=*/false, true);
      expect_the_cameras_taps(pano, rig, blend);
    }
  }
}
TEST(BlendRemappedTest, ATableHoldsTheLoneCamerasMapEntries) {
  check_the_tables_hold_the_cameras_taps<uchar4, float4>();
  check_the_tables_hold_the_cameras_taps<half4, half4>();
}

//------------------------------------------------------------------------------
// Which stitchers have a table
//------------------------------------------------------------------------------

// A blend that minimizes remaps each camera's part of the seam region into buffers the size of
// that region, and nothing there reads a camera through its maps: such a stitcher builds no
// table. One asked to minimize over a rig it cannot minimize over blends the whole canvas, and
// has to read the cameras the way a stitcher that was never asked does. `make` is (rig, minimize)
// -> a stitcher of `n` cameras.
template <class Make, class Run>
void expect_a_table_unless_the_blend_minimizes(int n, Make make, Run run) {
  {
    const Rig rig = minimized_rig(n);
    const auto minimized = make(rig, true), whole = make(rig, false);
    ASSERT_TRUE(minimized->status().ok()) << minimized->status().message();
    ASSERT_TRUE(whole->status().ok()) << whole->status().message();
    ASSERT_TRUE(minimized->minimizes_blend()) << "this rig was meant to be one a blend minimizes over";
    EXPECT_TRUE(minimized->blend_taps() == nullptr);
    EXPECT_TRUE(whole->blend_taps() != nullptr);
  }
  const Rig rig = warped_rig(n);
  const auto asked = make(rig, true), remap_first = make(rig, true);
  ASSERT_TRUE(asked->status().ok()) << asked->status().message();
  ASSERT_FALSE(asked->minimizes_blend()) << "this rig was meant to be one no blend minimizes over";
  using Pano = typename decltype(asked)::element_type;
  expect_the_same_bytes_without<uchar4>(&Pano::blend_taps, *asked, *remap_first, rig.cameras, run);
}
TEST(BlendRemappedTest, OnlyABlendOfTheWholeCanvasHasATable) {
  const std::vector<std::pair<const char*, BlendSettings>> blends = {
      {"alpha 0.2", BlendSettings::Alpha(0.2f)}, {"one level", BlendSettings(1)}, {"three levels", BlendSettings(3)}};
  for (const auto& named : blends) {
    SCOPED_TRACE(named.first);
    const BlendSettings blend = named.second;
    {
      SCOPED_TRACE("two cameras");
      const auto make = [blend](const Rig& rig, bool minimize) {
        return std::make_unique<Pano2<uchar4, float4>>(
            kBatch, blend, two_camera_masks(rig.masks), true, minimize, 0, false);
      };
      expect_a_table_unless_the_blend_minimizes(2, make, run_two);
    }
    for (bool fused : {false, true}) {
      SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
      const auto make = [blend](const Rig& rig, bool minimize) {
        return std::make_unique<Pano3<uchar4, float4>>(
            kBatch, blend, three_camera_masks(rig.masks), true, 0, minimize, false);
      };
      expect_a_table_unless_the_blend_minimizes(3, make, run_three(fused));
    }
    {
      SCOPED_TRACE("four cameras");
      const auto make = [blend](const Rig& rig, bool minimize) {
        return std::make_unique<PanoN<uchar4, float4>>(kBatch, blend, rig.masks, minimize, true, 0, false);
      };
      expect_a_table_unless_the_blend_minimizes(4, make, run_n);
    }
  }
}

// The table is four bytes a canvas pixel, and only a blend that reads the cameras through their
// maps looks at it. A stitcher that is handed no frames such a blend can read - its pipeline's
// own, or packed RGB10 where the pipeline is half4 - builds none.
#if GPU_BACKEND_CUDA || GPU_BACKEND_HIP
static_assert(
    kStitcherAlphaBlendRemaps<uchar4, float3> && kStitcherAlphaBlendRemaps<uchar4, float4> &&
        kStitcherAlphaBlendRemaps<uchar4, half3> && kStitcherAlphaBlendRemaps<float4, float4> &&
        kStitcherAlphaBlendRemaps<half4, half4>,
    "a stitcher whose frames the blend can read through their maps has to build the table");
#endif
static_assert(
    !kStitcherAlphaBlendRemaps<uchar3, uchar3> && !kStitcherAlphaBlendRemaps<uchar3, float3> &&
        !kStitcherAlphaBlendRemaps<float3, float3> && !kStitcherAlphaBlendRemaps<float4, float3> &&
        !kStitcherAlphaBlendRemaps<half4, half3> && !kStitcherAlphaBlendRemaps<half4, float4> &&
        !kStitcherAlphaBlendRemaps<uchar4, half4>,
    "a stitcher none of whose frames the blend can read through their maps has no use for the table");
TEST(BlendRemappedTest, NoTableForFramesTheBlendCannotReadThroughTheMaps) {
  for (const auto& [name, blend] : soft_blends()) {
    SCOPED_TRACE(name);
    const Rig two = warped_rig(2), three = warped_rig(3), four = warped_rig(4);
    Pano2<uchar3, float3> a(kBatch, blend, two_camera_masks(two.masks), true, /*minimize_blend=*/false);
    Pano3<uchar3, float3> b(kBatch, blend, three_camera_masks(three.masks), true, 0, /*minimize_blend=*/false);
    PanoN<uchar3, float3> c(kBatch, blend, four.masks, /*minimize_blend=*/false, true);
    ASSERT_TRUE(a.status().ok()) << a.status().message();
    ASSERT_TRUE(b.status().ok()) << b.status().message();
    ASSERT_TRUE(c.status().ok()) << c.status().message();
    EXPECT_TRUE(a.blend_taps() == nullptr);
    EXPECT_TRUE(b.blend_taps() == nullptr);
    EXPECT_TRUE(c.blend_taps() == nullptr);
  }
}

//------------------------------------------------------------------------------
// The hard seam
//------------------------------------------------------------------------------

template <typename T>
using OnDevice = std::unique_ptr<T, cuda::CudaFreeDeleter<T>>;
template <typename T>
OnDevice<T> on_device(const std::vector<T>& host) {
  T* device = nullptr;
  EXPECT_EQ(cudaSuccess, hm::gpu::allocate_device_ready(reinterpret_cast<void**>(&device), host.size() * sizeof(T)));
  EXPECT_EQ(cudaSuccess, cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return OnDevice<T>(device);
}

// What a kernel that goes by the maps takes of a rig besides the frames.
struct DeviceRig {
  std::vector<std::unique_ptr<CudaMat<uint16_t>>> map_x, map_y;
  std::unique_ptr<CudaMat<unsigned char>> labels;
};

// The tapped kernel against one that reads the seam map and the maps, over frames of bits, into
// canvases that start out as neither's output and have rows longer than the canvas is wide.
// `map_kernel` is (frames, device rig, canvas) -> that kernel, launched and finished.
template <typename T, typename T_out, class MapKernel>
void expect_the_map_kernels_bytes(
    const Rig& rig,
    const cv::Mat& labels,
    const std::vector<unsigned char>& camera_labels,
    T deflt,
    MapKernel map_kernel) {
  // The stitchers take the tapped route for the pairs kHardSeamTaps names. Those have to be the
  // pairs the kernel is compiled for, which are the ones launched here.
  EXPECT_TRUE((kHardSeamTaps<T, T_out>));
  const int n = static_cast<int>(rig.cameras.size());
  std::vector<OnDevice<T>> storage;
  std::vector<CudaSurface<T>> frames;
  std::vector<cv::Point> positions;
  DeviceRig device;
  for (int i = 0; i < n; ++i) {
    const Camera& c = rig.cameras[i];
    storage.push_back(on_device(host_frames<T>(c, i, 0, Fill::kBits)));
    frames.push_back(
        CudaSurface<T>{
            storage.back().get(),
            static_cast<uint32_t>(c.frame_w),
            static_cast<uint32_t>(c.frame_h),
            static_cast<uint32_t>(row_length(c, i) * sizeof(T))});
    positions.emplace_back(c.x, c.y);
    device.map_x.push_back(std::make_unique<CudaMat<uint16_t>>(rig.masks.img_col[i]));
    device.map_y.push_back(std::make_unique<CudaMat<uint16_t>>(rig.masks.img_row[i]));
  }
  device.labels = std::make_unique<CudaMat<unsigned char>>(labels);
  const Taps taps = upload_hard_seam_taps(labels, camera_labels, rig.masks.img_col, rig.masks.img_row, positions);
  ASSERT_NE(nullptr, taps);

  const int row = labels.cols + 5;
  const std::vector<unsigned char> untouched(static_cast<size_t>(row) * labels.rows * kBatch * sizeof(T_out), 0xA5);
  const OnDevice<unsigned char> tapped = on_device(untouched), mapped = on_device(untouched);
  const auto canvas = [&](const OnDevice<unsigned char>& buffer) {
    return CudaSurface<T_out>{
        reinterpret_cast<T_out*>(buffer.get()),
        static_cast<uint32_t>(labels.cols),
        static_cast<uint32_t>(labels.rows),
        static_cast<uint32_t>(row * sizeof(T_out))};
  };
  const cudaError_t launched =
      batched_remap_hard_seam_taps<T, T_out>(frames.data(), n, deflt, taps->data(), canvas(tapped), kBatch, nullptr);
  ASSERT_EQ(cudaSuccess, launched);
  ASSERT_EQ(cudaSuccess, map_kernel(frames, device, canvas(mapped)));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  std::vector<unsigned char> a(untouched.size()), b(untouched.size());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(a.data(), tapped.get(), a.size(), cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaMemcpy(b.data(), mapped.get(), b.size(), cudaMemcpyDeviceToHost));
  EXPECT_EQ(a, b);

  // Two canvases of the default would agree as well, and so would two with no default in them.
  std::vector<unsigned char> blank(sizeof(T_out), 0);
  if constexpr (std::is_same_v<T, T_out>)
    std::memcpy(blank.data(), &deflt, sizeof(T));
  long frame_pixels = 0;
  const long pixels = static_cast<long>(kBatch) * labels.rows * labels.cols;
  for (int image = 0; image < kBatch; ++image)
    for (int y = 0; y < labels.rows; ++y)
      for (int x = 0; x < labels.cols; ++x) {
        const size_t at = ((static_cast<size_t>(image) * labels.rows + y) * row + x) * sizeof(T_out);
        frame_pixels += std::memcmp(&a[at], blank.data(), sizeof(T_out)) != 0;
      }
  EXPECT_GT(frame_pixels, pixels / 4);
  EXPECT_LT(frame_pixels, pixels - pixels / 16);
}

// One pixel in twenty-three gets a label no camera owns.
template <class Relabel>
cv::Mat seam_labels(const Rig& rig, Relabel relabel) {
  cv::Mat labels = rig.masks.whole_seam_mask_indexed.clone();
  for (int y = 0; y < labels.rows; ++y)
    for (int x = 0; x < labels.cols; ++x) {
      unsigned char& label = labels.at<unsigned char>(y, x);
      label = relabel(label, (3 * x + 5 * y) % 23 == 0, x);
    }
  return labels;
}

// Against the two-camera kernel: labels that are not the cameras' numbers, and a default pixel
// that is not zero, and is a signalling NaN where the type has floats. With the same label twice,
// the first camera owns it.
template <typename T, typename T_out = T>
void check_against_the_two_camera_kernel(std::array<unsigned char, 2> camera_labels = {7, 3}) {
  const Rig rig = warped_rig(2);
  const cv::Mat labels = seam_labels(rig, [&](unsigned char camera, bool stray, int) {
    return stray ? static_cast<unsigned char>(9) : camera_labels[camera];
  });
  T deflt;
  set_bits(24u, deflt);
  expect_the_map_kernels_bytes<T, T_out>(
      rig,
      labels,
      {camera_labels[0], camera_labels[1]},
      deflt,
      [&](const std::vector<CudaSurface<T>>& frames, const DeviceRig& device, CudaSurface<T_out> canvas) {
        HardSeamSource<T> sources[2];
        for (int i = 0; i < 2; ++i) {
          const Camera& c = rig.cameras[i];
          sources[i] = HardSeamSource<T>{
              frames[i],
              device.map_x[i]->data(),
              device.map_y[i]->data(),
              c.x,
              c.y,
              c.grid_w,
              c.grid_h,
              camera_labels[i]};
        }
        return batched_remap_hard_seam_kernel_2<T, T_out>(
            sources[0], sources[1], deflt, device.labels->data(), canvas, kBatch, nullptr);
      });
}

// Against the N-camera kernel, whose cameras own their numbers and whose default is black, for
// every number of cameras a tap can name.
template <typename T, typename T_out = T>
void check_against_the_n_camera_kernel() {
  for (int n = 2; n <= kLoneTapCameraLimit; ++n) {
    SCOPED_TRACE(::testing::Message() << n << " cameras");
    const Rig rig = warped_rig(n);
    const cv::Mat labels = seam_labels(rig, [&](unsigned char camera, bool stray, int x) {
      return stray ? static_cast<unsigned char>(x % 2 ? n : 200) : camera;
    });
    std::vector<unsigned char> camera_labels(n);
    std::iota(camera_labels.begin(), camera_labels.end(), static_cast<unsigned char>(0));
    expect_the_map_kernels_bytes<T, T_out>(
        rig,
        labels,
        camera_labels,
        T{},
        [&](const std::vector<CudaSurface<T>>& frames, const DeviceRig& device, CudaSurface<T_out> canvas) {
          std::vector<const unsigned short*> map_x, map_y;
          std::vector<int2> offsets, sizes;
          for (int i = 0; i < n; ++i) {
            const Camera& c = rig.cameras[i];
            map_x.push_back(device.map_x[i]->data());
            map_y.push_back(device.map_y[i]->data());
            offsets.push_back(int2{c.x, c.y});
            sizes.push_back(int2{c.grid_w, c.grid_h});
          }
          const auto d_frames = on_device(frames);
          const auto d_map_x = on_device(map_x), d_map_y = on_device(map_y);
          const auto d_offsets = on_device(offsets), d_sizes = on_device(sizes);
          const cudaError_t launched = batched_remap_hard_seam_kernel_n<T, T_out>(
              d_frames.get(),
              d_map_x.get(),
              d_map_y.get(),
              d_offsets.get(),
              d_sizes.get(),
              n,
              device.labels->data(),
              canvas,
              kBatch,
              nullptr);
          // The kernel reads those arrays, and they go when this returns.
          const cudaError_t finished = cudaDeviceSynchronize();
          return launched != cudaSuccess ? launched : finished;
        });
  }
}

// Every pixel type either kernel is compiled for; see kHardSeamTaps.
TEST(HardSeamTapsTest, TheTappedKernelWritesTheTwoCameraKernelsBytes) {
  check_against_the_two_camera_kernel<uchar3>();
  check_against_the_two_camera_kernel<uchar4>();
  check_against_the_two_camera_kernel<float3>();
  check_against_the_two_camera_kernel<float4>();
  check_against_the_two_camera_kernel<half4>();
  check_against_the_two_camera_kernel<float1>();
  check_against_the_two_camera_kernel<uchar1>();
  check_against_the_two_camera_kernel<__half>();
  check_against_the_two_camera_kernel<Rgb10A2, half4>();
  check_against_the_two_camera_kernel<uchar4>({7, 7});
}
TEST(HardSeamTapsTest, TheTappedKernelWritesTheNCameraKernelsBytes) {
  check_against_the_n_camera_kernel<uchar3>();
  check_against_the_n_camera_kernel<uchar4>();
  check_against_the_n_camera_kernel<float3>();
  check_against_the_n_camera_kernel<float4>();
  check_against_the_n_camera_kernel<half4>();
  check_against_the_n_camera_kernel<Rgb10A2, half4>();
}

TEST(HardSeamTapsTest, NoTapsForCamerasOrFramesATapCannotName) {
  const std::vector<CudaSurface<uchar4>> small(kLoneTapCameraLimit + 1, CudaSurface<uchar4>{nullptr, 8, 8, 32});
  EXPECT_FALSE(hard_seam_taps_cover(small.data(), 1));
  EXPECT_TRUE(hard_seam_taps_cover(small.data(), 2));
  EXPECT_TRUE(hard_seam_taps_cover(small.data(), kLoneTapCameraLimit));
  EXPECT_FALSE(hard_seam_taps_cover(small.data(), kLoneTapCameraLimit + 1));
  // Every one of the frames asked about counts, the last as much as the first, in width and in
  // height, and the frame after them does not.
  for (int n : {2, 3, kLoneTapCameraLimit}) {
    for (int i = 0; i < n; ++i) {
      SCOPED_TRACE(::testing::Message() << "frame " << i << " of " << n);
      std::vector<CudaSurface<uchar4>> frames = small;
      frames[i].width = frames[i].height = kLoneTapCoordLimit;
      EXPECT_TRUE(hard_seam_taps_cover(frames.data(), n));
      frames[i].width = kLoneTapCoordLimit + 1;
      EXPECT_FALSE(hard_seam_taps_cover(frames.data(), n));
      frames[i].width = 8;
      frames[i].height = kLoneTapCoordLimit + 1;
      EXPECT_FALSE(hard_seam_taps_cover(frames.data(), n));
    }
    std::vector<CudaSurface<uchar4>> frames = small;
    frames[n].width = frames[n].height = kLoneTapCoordLimit + 1;
    EXPECT_TRUE(hard_seam_taps_cover(frames.data(), n)) << "the frame after the " << n << " asked about was looked at";
  }

  // The kernel does not launch over frames it cannot serve.
  std::vector<CudaSurface<uchar4>> frames = small;
  frames[1].height = kLoneTapCoordLimit + 1;
  const OnDevice<int> taps = on_device(std::vector<int>(64, kNoLoneTap));
  const OnDevice<uchar4> canvas = on_device(std::vector<uchar4>(64));
  const CudaSurface<uchar4> dest{canvas.get(), 8, 8, 32};
  EXPECT_EQ(
      cudaErrorInvalidValue,
      batched_remap_hard_seam_taps<uchar4>(frames.data(), 2, uchar4{}, taps.get(), dest, 1, nullptr));
  EXPECT_EQ(
      cudaErrorInvalidValue,
      batched_remap_hard_seam_taps<uchar4>(frames.data() + 2, 1, uchar4{}, taps.get(), dest, 1, nullptr));
  // Nor without frames or without a table. With both it does, and a table of no taps reads no
  // frame.
  EXPECT_EQ(
      cudaErrorInvalidValue, batched_remap_hard_seam_taps<uchar4>(nullptr, 2, uchar4{}, taps.get(), dest, 1, nullptr));
  EXPECT_EQ(
      cudaErrorInvalidValue,
      batched_remap_hard_seam_taps<uchar4>(frames.data() + 2, 2, uchar4{}, nullptr, dest, 1, nullptr));
  EXPECT_EQ(
      cudaSuccess, batched_remap_hard_seam_taps<uchar4>(frames.data() + 2, 2, uchar4{}, taps.get(), dest, 1, nullptr));
  EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());

  // And there is a table for the numbers of cameras the kernel takes and for no other.
  const cv::Mat labels = cv::Mat::zeros(8, 8, CV_8U);
  for (int n : {1, 2, kLoneTapCameraLimit, kLoneTapCameraLimit + 1}) {
    const std::vector<cv::Mat> maps(n, cv::Mat::zeros(8, 8, CV_16U));
    std::vector<unsigned char> camera_labels(n);
    std::iota(camera_labels.begin(), camera_labels.end(), static_cast<unsigned char>(0));
    const Taps table = upload_hard_seam_taps(labels, camera_labels, maps, maps, std::vector<cv::Point>(n));
    EXPECT_EQ(hard_seam_taps_cover(small.data(), n), table != nullptr) << n << " cameras";
  }
}

// Like the blend's table (NoTableFromMapsThatAreNotAsUploaded), this one is built from what a
// stitcher uploads: a CV_8U seam map in one run of rows, a label a camera and the maps as they
// are there. Anything else gets no table, and nothing is thrown: a stitcher without one renders
// the seam from the seam map and the maps, which is what it did before there were tables.
TEST(HardSeamTapsTest, NoTableFromASeamMapOrMapsThatAreNotAsUploaded) {
  const cv::Mat labels = cv::Mat::zeros(8, 8, CV_8U);
  const std::vector<cv::Mat> maps(2, cv::Mat::zeros(8, 8, CV_16U));
  const std::vector<unsigned char> owners = {0, 1};
  const auto table = [&](const cv::Mat& seam, const std::vector<unsigned char>& owned, const std::vector<cv::Mat>& y) {
    Taps taps;
    EXPECT_NO_THROW(taps = upload_hard_seam_taps(seam, owned, maps, y, std::vector<cv::Point>(2)));
    return taps;
  };
  ASSERT_TRUE(table(labels, owners, maps) != nullptr);
  // A seam map of another element type, a label more than there are maps, a row map of another
  // size.
  EXPECT_TRUE(table(cv::Mat::zeros(8, 8, CV_16U), owners, maps) == nullptr);
  EXPECT_TRUE(table(labels, {0, 1, 2}, maps) == nullptr);
  EXPECT_TRUE(table(labels, owners, {maps[0], cv::Mat::zeros(9, 8, CV_16U)}) == nullptr);
  // A seam map that is a view of a wider one. The table would follow its rows, and the uploader
  // copies the bytes from its first pixel on as one run, which holds the parent's other columns.
  const cv::Mat wider = cv::Mat::zeros(8, 12, CV_8U);
  const cv::Mat view = wider(cv::Rect(2, 0, 8, 8));
  ASSERT_FALSE(view.isContinuous());
  EXPECT_TRUE(table(view, owners, maps) == nullptr);
  EXPECT_TRUE(table(view.clone(), owners, maps) != nullptr);
}

// A hard seam, and the blends that leave everything outside the seam region to one. The canvases
// are handed in dirty: the kernels that go by the maps write every pixel or come after a clear,
// and the tapped one has to write every pixel. A hard seam's frames hold bits: both routes copy
// a pixel, so a negative zero, a NaN's payload and an alpha of 127 have to come out as they went
// in. A minimized blend's frames stay colours, because the blend reads them as well.
struct SeamCase {
  const char* name;
  BlendSettings blend;
  bool minimize;
};
const std::vector<SeamCase>& hard_seam_cases() {
  static const std::vector<SeamCase> cases = {
      {"hard seam", BlendSettings(0), false},
      {"minimized alpha", BlendSettings::Alpha(0.2f), true},
      {"minimized, one level", BlendSettings(1), true},
      {"minimized, three levels", BlendSettings(3), true}};
  return cases;
}
Rig rig_for(const SeamCase& seam, int n) {
  return seam.minimize ? minimized_rig(n) : warped_rig(n);
}

template <typename P, typename C, typename T_input>
void check_two_camera_hard_seams() {
  for (const SeamCase& seam : hard_seam_cases())
    for (bool compact : {false, true}) {
      SCOPED_TRACE(::testing::Message() << seam.name << (compact ? ", compact" : ", standard"));
      const Rig rig = rig_for(seam, 2);
      const ControlMasks m = two_camera_masks(rig.masks);
      Pano2<P, C> a(kBatch, seam.blend, m, true, seam.minimize, 0, compact),
          b(kBatch, seam.blend, m, true, seam.minimize, 0, compact);
      // A rig the blend would not minimize over has no baseline to compare.
      ASSERT_EQ(seam.minimize, a.minimizes_blend());
      expect_the_same_bytes_without<T_input>(&Pano2<P, C>::hard_seam_taps, a, b, rig.cameras, run_two, true);
    }
}

// Both remap routes: the reference one used to clear the canvas and launch once a camera, the
// fused one is a kernel of its own.
template <typename P, typename C, typename T_input>
void check_three_camera_hard_seams() {
  for (const SeamCase& seam : hard_seam_cases())
    for (bool fused : {false, true})
      for (bool compact : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << seam.name << (fused ? ", fused remap" : ", reference remap")
                                 << (compact ? ", compact" : ", standard"));
        const Rig rig = rig_for(seam, 3);
        const ControlMasks3 m = three_camera_masks(rig.masks);
        Pano3<P, C> a(kBatch, seam.blend, m, true, 0, seam.minimize, compact),
            b(kBatch, seam.blend, m, true, 0, seam.minimize, compact);
        ASSERT_EQ(seam.minimize, a.minimizes_blend());
        expect_the_same_bytes_without<T_input>(&Pano3<P, C>::hard_seam_taps, a, b, rig.cameras, run_three(fused), true);
      }
}

template <typename P, typename C, typename T_input>
void check_n_camera_hard_seams() {
  for (int n : {2, 3, 8})
    for (const SeamCase& seam : hard_seam_cases())
      for (bool compact : {false, true}) {
        SCOPED_TRACE(::testing::Message() << n << " cameras, " << seam.name << (compact ? ", compact" : ", standard"));
        const Rig rig = rig_for(seam, n);
        PanoN<P, C> a(kBatch, seam.blend, rig.masks, seam.minimize, true, 0, compact),
            b(kBatch, seam.blend, rig.masks, seam.minimize, true, 0, compact);
        ASSERT_EQ(seam.minimize, a.minimizes_blend());
        expect_the_same_bytes_without<T_input>(&PanoN<P, C>::hard_seam_taps, a, b, rig.cameras, run_n, true);
      }
}

TEST(HardSeamTapsTest, TwoCamerasGetTheSeamMapsBytes) {
  check_two_camera_hard_seams<uchar4, float4, uchar4>();
  check_two_camera_hard_seams<uchar4, half3, uchar4>();
  check_two_camera_hard_seams<half4, half4, half4>();
  check_two_camera_hard_seams<half4, half4, Rgb10A2>();
  check_two_camera_hard_seams<float4, float4, float4>();
}
TEST(HardSeamTapsTest, ThreeCamerasGetTheSeamMapsBytes) {
  check_three_camera_hard_seams<uchar4, float4, uchar4>();
  check_three_camera_hard_seams<uchar4, half3, uchar4>();
  check_three_camera_hard_seams<half4, half4, half4>();
  check_three_camera_hard_seams<half4, half4, Rgb10A2>();
  check_three_camera_hard_seams<float4, float4, float4>();
}
TEST(HardSeamTapsTest, NCamerasGetTheSeamMapsBytes) {
  check_n_camera_hard_seams<uchar4, float4, uchar4>();
  check_n_camera_hard_seams<uchar4, half3, uchar4>();
  check_n_camera_hard_seams<half4, half4, half4>();
  check_n_camera_hard_seams<half4, half4, Rgb10A2>();
  check_n_camera_hard_seams<float4, float4, float4>();
}

// A blend asked to minimize over a rig it cannot minimize over blends the whole canvas, and then
// nothing renders a hard baseline. Such a stitcher keeps neither the seam map nor its table, and
// stitches what one that was never asked to minimize does. A blend is refused in two ways: its
// region comes out as most of the canvas, or it comes out small and the hard baseline would leave
// holes outside it.
template <class Pano, class Run>
void expect_no_hard_seam_without_a_baseline(Pano& asked, Pano& plain, const std::vector<Camera>& cameras, Run run) {
  ASSERT_TRUE(asked.status().ok()) << asked.status().message();
  ASSERT_FALSE(asked.minimizes_blend());
  EXPECT_EQ(nullptr, asked.hard_seam_taps());
  EXPECT_EQ(nullptr, asked.hard_seam_map());
  expect_the_same_bytes<uchar4>(asked, plain, cameras, run);
}
TEST(HardSeamTapsTest, ABlendThatDoesNotMinimizeKeepsNoHardSeam) {
  for (bool holed : {false, true})
    for (const BlendSettings& blend : {BlendSettings::Alpha(0.2f), BlendSettings(3)}) {
      SCOPED_TRACE(
          ::testing::Message() << (holed ? "holes outside the region, " : "a region too large, ")
                               << (blend.mode == BlendMode::kAlpha ? "alpha" : "three levels"));
      const auto refused_rig = [&](int n) { return holed ? holed_rig(n) : warped_rig(n); };
      {
        SCOPED_TRACE("two cameras");
        const Rig rig = refused_rig(2);
        const ControlMasks m = two_camera_masks(rig.masks);
        Pano2<uchar4, float4> asked(kBatch, blend, m, true, /*minimize_blend=*/true, 0, false),
            plain(kBatch, blend, m, true, /*minimize_blend=*/false, 0, false);
        expect_no_hard_seam_without_a_baseline(asked, plain, rig.cameras, run_two);
      }
      for (bool fused : {false, true}) {
        SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
        const Rig rig = refused_rig(3);
        const ControlMasks3 m = three_camera_masks(rig.masks);
        Pano3<uchar4, float4> asked(kBatch, blend, m, true, 0, /*minimize_blend=*/true, false),
            plain(kBatch, blend, m, true, 0, /*minimize_blend=*/false, false);
        expect_no_hard_seam_without_a_baseline(asked, plain, rig.cameras, run_three(fused));
      }
      {
        SCOPED_TRACE("N cameras");
        const Rig rig = refused_rig(4);
        PanoN<uchar4, float4> asked(kBatch, blend, rig.masks, /*minimize_blend=*/true, true, 0, false),
            plain(kBatch, blend, rig.masks, /*minimize_blend=*/false, true, 0, false);
        expect_no_hard_seam_without_a_baseline(asked, plain, rig.cameras, run_n);
      }
    }
}

// None of the comparisons above says anything about a stitcher that never reads its table: two
// that both go by the seam map agree as well. So a stitcher is handed a table that names no
// camera anywhere, and has to leave black wherever the hard seam is all there is: the whole
// canvas, or under a minimized blend everything outside the region the blend writes.
template <typename T_input, class Pano, class Run>
void expect_black_from_an_empty_table(Pano& pano, const std::vector<Camera>& cameras, Run run) {
  using Pixel = typename Pano::Pipeline;
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  ASSERT_TRUE(pano.hard_seam_taps() != nullptr);
  const int width = pano.canvas_width(), height = pano.canvas_height();
  pano.hard_seam_taps() = std::make_unique<CudaMat<int>>(cv::Mat(height, width, CV_32S, cv::Scalar(kNoLoneTap)));
  // The blend's region has to leave a good part of the canvas to the hard seam.
  const cv::Rect blended = pano.minimizes_blend() ? pano.write_roi_canvas() : cv::Rect();
  ASSERT_LT(blended.area(), width * height * 3 / 4);
  Frames<T_input> inputs;
  inputs.fill(cameras, 0);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto result = run(pano, inputs.ptrs, nullptr, dirty_canvas(pano));
  ASSERT_TRUE(result.ok()) << result.status().message();
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  const auto canvas = result.ConsumeValueOrDie();
  ASSERT_EQ(static_cast<size_t>(kBatch) * width * height * sizeof(Pixel), canvas->size());
  std::vector<unsigned char> host(canvas->size());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(host.data(), canvas->data(), host.size(), cudaMemcpyDeviceToHost));
  long lit = 0;
  for (int image = 0; image < kBatch; ++image)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        const unsigned char* pixel = &host[((static_cast<size_t>(image) * height + y) * width + x) * sizeof(Pixel)];
        lit += !blended.contains(cv::Point(x, y)) &&
            std::any_of(pixel, pixel + sizeof(Pixel), [](unsigned char v) { return v != 0; });
      }
  EXPECT_EQ(0, lit);
}

// A hard seam, and the baseline of a minimized blend: the same render, reached another way.
const std::vector<SeamCase>& table_cases() {
  static const std::vector<SeamCase> cases = {
      {"hard seam", BlendSettings(0), false}, {"minimized alpha", BlendSettings::Alpha(0.2f), true}};
  return cases;
}

template <typename P, typename C, typename T_input>
void check_two_cameras_read_their_table() {
  for (const SeamCase& seam : table_cases()) {
    SCOPED_TRACE(seam.name);
    const Rig rig = rig_for(seam, 2);
    Pano2<P, C> pano(kBatch, seam.blend, two_camera_masks(rig.masks), true, seam.minimize, 0, false);
    ASSERT_EQ(seam.minimize, pano.minimizes_blend());
    expect_black_from_an_empty_table<T_input>(pano, rig.cameras, run_two);
  }
}
template <typename P, typename C, typename T_input>
void check_three_cameras_read_their_table(bool fused) {
  for (const SeamCase& seam : table_cases()) {
    SCOPED_TRACE(seam.name);
    const Rig rig = rig_for(seam, 3);
    Pano3<P, C> pano(kBatch, seam.blend, three_camera_masks(rig.masks), true, 0, seam.minimize, false);
    ASSERT_EQ(seam.minimize, pano.minimizes_blend());
    expect_black_from_an_empty_table<T_input>(pano, rig.cameras, run_three(fused));
  }
}
template <typename P, typename C, typename T_input>
void check_n_cameras_read_their_table() {
  for (const SeamCase& seam : table_cases()) {
    SCOPED_TRACE(seam.name);
    const Rig rig = rig_for(seam, 4);
    PanoN<P, C> pano(kBatch, seam.blend, rig.masks, seam.minimize, true, 0, false);
    ASSERT_EQ(seam.minimize, pano.minimizes_blend());
    expect_black_from_an_empty_table<T_input>(pano, rig.cameras, run_n);
  }
}

// One test a stitcher, and one for each remap route of the three-camera stitcher, over every
// pixel pair the tests above put through a stitcher. A pair kHardSeamTaps leaves out, or a
// stitcher that stops asking, fails the test of each stitcher it sends by the seam map.
TEST(HardSeamTapsTest, TwoCamerasReadTheirTable) {
  check_two_cameras_read_their_table<uchar4, float4, uchar4>();
  check_two_cameras_read_their_table<half4, half4, half4>();
  check_two_cameras_read_their_table<half4, half4, Rgb10A2>();
  check_two_cameras_read_their_table<float4, float4, float4>();
}
TEST(HardSeamTapsTest, ThreeCamerasReadTheirTableOnTheReferenceRoute) {
  check_three_cameras_read_their_table<uchar4, float4, uchar4>(false);
  check_three_cameras_read_their_table<half4, half4, half4>(false);
  check_three_cameras_read_their_table<half4, half4, Rgb10A2>(false);
  check_three_cameras_read_their_table<float4, float4, float4>(false);
}
TEST(HardSeamTapsTest, ThreeCamerasReadTheirTableOnTheFusedRoute) {
  check_three_cameras_read_their_table<uchar4, float4, uchar4>(true);
  check_three_cameras_read_their_table<half4, half4, half4>(true);
  check_three_cameras_read_their_table<half4, half4, Rgb10A2>(true);
  check_three_cameras_read_their_table<float4, float4, float4>(true);
}
TEST(HardSeamTapsTest, NCamerasReadTheirTable) {
  check_n_cameras_read_their_table<uchar4, float4, uchar4>();
  check_n_cameras_read_their_table<half4, half4, half4>();
  check_n_cameras_read_their_table<half4, half4, Rgb10A2>();
  check_n_cameras_read_their_table<float4, float4, float4>();
}

// The stitcher that still has its table has to notice the frame and go by the maps as well: from
// the table, the column that maps past what a tap can address would come out black. It has to
// notice whichever camera's frame it is, the last one's as much as the first's.
TEST(HardSeamTapsTest, FramesATapCannotAddressGoByTheMaps) {
  const BlendSettings hard_seam(0);
  for (const Oversize which : {Oversize::kFirstWider, Oversize::kLastHigher}) {
    SCOPED_TRACE(kOversizeNames[static_cast<int>(which)]);
    {
      SCOPED_TRACE("two cameras");
      const Rig rig = oversize_rig(2, which);
      const ControlMasks m = two_camera_masks(rig.masks);
      Pano2<uchar4, float4> a(kBatch, hard_seam, m, true, false, 0, false),
          b(kBatch, hard_seam, m, true, false, 0, false);
      expect_the_same_bytes_without<uchar4>(&Pano2<uchar4, float4>::hard_seam_taps, a, b, rig.cameras, run_two, true);
    }
    for (bool fused : {false, true}) {
      SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
      const Rig rig = oversize_rig(3, which);
      const ControlMasks3 m = three_camera_masks(rig.masks);
      Pano3<uchar4, float4> a(kBatch, hard_seam, m, true, 0, false, false),
          b(kBatch, hard_seam, m, true, 0, false, false);
      expect_the_same_bytes_without<uchar4>(
          &Pano3<uchar4, float4>::hard_seam_taps, a, b, rig.cameras, run_three(fused), true);
    }
    {
      SCOPED_TRACE("N cameras");
      const Rig rig = oversize_rig(4, which);
      PanoN<uchar4, float4> a(kBatch, hard_seam, rig.masks, false, true, 0, false),
          b(kBatch, hard_seam, rig.masks, false, true, 0, false);
      expect_the_same_bytes_without<uchar4>(&PanoN<uchar4, float4>::hard_seam_taps, a, b, rig.cameras, run_n, true);
    }
  }
}

// A rig whose seam map stops five columns and three rows short of the canvas.
Rig shorten(Rig rig) {
  cv::Mat& labels = rig.masks.whole_seam_mask_indexed;
  labels = labels(cv::Rect(0, 0, labels.cols - 5, labels.rows - 3)).clone();
  return rig;
}

// The seam map stops short of the canvas's right and bottom edges. The two- and N-camera
// stitchers stretch its last column and row over the rest before they upload it, and the table
// has to come from the stretched map: one built from the short map has other rows.
TEST(HardSeamTapsTest, ASeamMapShortOfTheCanvasIsStretchedFirst) {
  const BlendSettings hard_seam(0);
  {
    SCOPED_TRACE("two cameras");
    const Rig rig = shorten(warped_rig(2));
    const ControlMasks m = two_camera_masks(rig.masks);
    Pano2<uchar4, float4> a(kBatch, hard_seam, m, true, false, 0, false),
        b(kBatch, hard_seam, m, true, false, 0, false);
    ASSERT_EQ(m.whole_seam_mask_image.cols + 5, a.canvas_width());
    ASSERT_EQ(m.whole_seam_mask_image.rows + 3, a.canvas_height());
    expect_the_same_bytes_without<uchar4>(&Pano2<uchar4, float4>::hard_seam_taps, a, b, rig.cameras, run_two, true);
  }
  {
    SCOPED_TRACE("N cameras");
    const Rig rig = shorten(warped_rig(4));
    PanoN<uchar4, float4> a(kBatch, hard_seam, rig.masks, false, true, 0, false),
        b(kBatch, hard_seam, rig.masks, false, true, 0, false);
    ASSERT_EQ(rig.masks.whole_seam_mask_indexed.cols + 5, a.canvas_width());
    ASSERT_EQ(rig.masks.whole_seam_mask_indexed.rows + 3, a.canvas_height());
    expect_the_same_bytes_without<uchar4>(&PanoN<uchar4, float4>::hard_seam_taps, a, b, rig.cameras, run_n, true);
  }
}

// The line of a stitcher that did not ask for its table, whole, in what the constructor of `pano`
// printed. `line` is how it starts. The size and the bytes it gives are those of the seam map
// the stitcher kept, four bytes a pixel: the table that was not asked for, and not the canvas or
// the region of a blend that minimizes.
template <class Pano>
void expect_the_line_gives_the_seam_map(const Pano& pano, const char* line, const std::string& out) {
  const cv::Size seam_map(pano.hard_seam_map()->width(), pano.hard_seam_map()->height());
  expect_the_line(out, line, seam_map, /*asked=*/false);
}

// A seam map that is not the canvas's size gets no table. A table is the size of its seam map,
// and one of another size fits no canvas the stitcher allocates (hard_seam_taps_fit()): every
// frame would go by the seam map with four bytes a pixel on the device unread. The stitcher is
// built with its seam map and without a table, and unless it is built quiet it says so and says
// that the seam map's size is why.
//
// The seam map here is two rows higher than the canvas, or a column wider. The kernels that go by
// the seam map find a label by the canvas's width, so what they render of a larger map is the
// canvas-sized map its first bytes make: the higher map cut to the canvas, and the wider one
// sheared, row y starting y labels back in the row before. The stitcher over the larger map has
// to return the bytes of one over that map, which has its table.
//
// The three-camera stitcher uploads its seam map as it is handed. The other two stretch a smaller
// one to the canvas and assert that it is not larger, so only a build without assertions gets a
// larger one that far.
//
// The baseline under a blend that minimizes is rendered from the same seam map and gets its table
// at the same place. Two such cases are built here, and neither is handed a frame. One is the
// three-camera stitcher over a seam map two rows short of the canvas, which it keeps as it is:
// the kernels that go by the map would read labels past its end. The other is a seam map a
// column wider than the canvas. With the seams in the middle of the canvas no blend minimizes
// over such a map: the column beyond the canvas is outside what the blend writes, and no
// camera's grid has it. With the seams within 128 columns of the right edge, which is how far
// either side of them a blend writes, that column is inside what the blend writes, nothing asks
// a grid for it, and the blend minimizes: in the three-camera stitcher in any build, and in the
// other two where a larger map gets that far. The region that blend writes then ends a column
// past the canvas, where the copy into the canvas stops, and the baseline under it reads the map
// sheared, as above, while the blend's mask is cut from the map as it is.
TEST(HardSeamTapsTest, ASeamMapThatIsNotTheCanvasSizeGetsNoTable) {
  // The guard: a table would fit only over a seam map of the canvas's width and height. The last
  // two canvases have the seam map's area in another shape.
  const cv::Mat sized(30, 40, CV_8U);
  EXPECT_TRUE(hard_seam_taps_would_fit(sized, 40, 30));
  for (const cv::Size canvas :
       {cv::Size(39, 30), cv::Size(41, 30), cv::Size(40, 29), cv::Size(40, 31), cv::Size(30, 40), cv::Size(60, 20)})
    EXPECT_FALSE(hard_seam_taps_would_fit(sized, canvas.width, canvas.height)) << canvas;

  const BlendSettings hard_seam(0);
  struct Larger {
    const char* name;
    int rows, columns;
  };
  for (const Larger& by : {Larger{"two rows higher", 2, 0}, Larger{"a column wider", 0, 1}}) {
    SCOPED_TRACE(by.name);
    // The rig's seam map made larger, or the canvas-sized map the larger one is read as.
    const auto seam_map = [&by](const cv::Mat& labels, bool larger) {
      cv::Mat out;
      cv::copyMakeBorder(labels, out, 0, by.rows, 0, by.columns, cv::BORDER_REPLICATE);
      return larger ? out : cv::Mat(labels.rows, labels.cols, CV_8U, out.data).clone();
    };
    // `build(larger, quiet)` is a stitcher over the larger seam map, or over the map it is read as.
    const auto expect_no_table =
        [&by](const auto& build, const std::vector<Camera>& cameras, auto run, const char* line) {
          testing::internal::CaptureStdout();
          auto over_the_larger_map = build(/*larger=*/true, /*quiet=*/false);
          const std::string out = testing::internal::GetCapturedStdout();
          testing::internal::CaptureStdout();
          auto built_quiet = build(/*larger=*/true, /*quiet=*/true);
          const std::string quiet_out = testing::internal::GetCapturedStdout();
          EXPECT_EQ(quiet_out.find("tap table"), std::string::npos) << "printed: \"" << quiet_out << "\"";
          auto over_the_canvas = build(/*larger=*/false, /*quiet=*/true);
          for (auto* pano : {over_the_larger_map.get(), built_quiet.get(), over_the_canvas.get()})
            ASSERT_TRUE(pano->status().ok()) << pano->status().message();
          ASSERT_TRUE(over_the_larger_map->hard_seam_map() != nullptr);
          EXPECT_EQ(over_the_larger_map->canvas_width() + by.columns, over_the_larger_map->hard_seam_map()->width());
          EXPECT_EQ(over_the_larger_map->canvas_height() + by.rows, over_the_larger_map->hard_seam_map()->height());
          expect_the_line_gives_the_seam_map(*over_the_larger_map, line, out);
          EXPECT_TRUE(over_the_larger_map->hard_seam_taps() == nullptr);
          EXPECT_TRUE(built_quiet->hard_seam_taps() == nullptr);
          // With a table of another size in the stitcher over the canvas-sized map both would go by
          // the seam map, and the comparison would be of that route with itself.
          ASSERT_TRUE(over_the_canvas->hard_seam_taps() != nullptr);
          ASSERT_EQ(over_the_canvas->canvas_width(), over_the_canvas->hard_seam_taps()->width());
          ASSERT_EQ(over_the_canvas->canvas_height(), over_the_canvas->hard_seam_taps()->height());
          expect_the_same_bytes<uchar4>(*over_the_canvas, *over_the_larger_map, cameras, run, true);
        };
    {
      const Rig rig = warped_rig(3);
      const auto three = [&](bool larger, bool quiet) {
        ControlMasks3 m = three_camera_masks(rig.masks);
        m.whole_seam_mask_image = seam_map(m.whole_seam_mask_image, larger);
        return std::make_unique<Pano3<uchar4, float4>>(kBatch, hard_seam, m, quiet, 0, /*minimize_blend=*/false);
      };
      for (bool fused : {false, true}) {
        SCOPED_TRACE(fused ? "three cameras, fused" : "three cameras, reference");
        expect_no_table(three, rig.cameras, run_three(fused), "CudaStitchPano3: no hard-seam tap table");
      }
    }
#ifdef NDEBUG
    {
      SCOPED_TRACE("two cameras");
      const Rig rig = warped_rig(2);
      const auto two = [&](bool larger, bool quiet) {
        ControlMasks m = two_camera_masks(rig.masks);
        m.whole_seam_mask_image = seam_map(m.whole_seam_mask_image, larger);
        return std::make_unique<Pano2<uchar4, float4>>(kBatch, hard_seam, m, quiet, /*minimize_blend=*/false);
      };
      expect_no_table(two, rig.cameras, run_two, "CudaStitchPano: no hard-seam tap table");
    }
    {
      SCOPED_TRACE("N cameras");
      const Rig rig = warped_rig(4);
      const auto four = [&](bool larger, bool quiet) {
        ControlMasksN m = rig.masks;
        m.whole_seam_mask_indexed = seam_map(m.whole_seam_mask_indexed, larger);
        return std::make_unique<PanoN<uchar4, float4>>(kBatch, hard_seam, m, /*minimize_blend=*/false, quiet);
      };
      expect_no_table(four, rig.cameras, run_n, "CudaStitchPanoN: no hard-seam tap table");
    }
#endif
  }

  // Under a blend that minimizes. `build(resized, quiet)` is a stitcher over a seam map `columns`
  // wider and `rows` higher than the canvas, or over the canvas-sized one.
  const BlendSettings three_levels(3);
  const auto expect_no_table_under_a_blend = [](const auto& build, const char* line, int columns, int rows) {
    testing::internal::CaptureStdout();
    const auto over_the_resized_map = build(/*resized=*/true, /*quiet=*/false);
    const std::string out = testing::internal::GetCapturedStdout();
    testing::internal::CaptureStdout();
    const auto built_quiet = build(/*resized=*/true, /*quiet=*/true);
    const std::string quiet_out = testing::internal::GetCapturedStdout();
    EXPECT_EQ(quiet_out.find("tap table"), std::string::npos) << "printed: \"" << quiet_out << "\"";
    const auto over_the_canvas = build(/*resized=*/false, /*quiet=*/true);
    for (auto* pano : {over_the_resized_map.get(), built_quiet.get(), over_the_canvas.get()}) {
      ASSERT_TRUE(pano->status().ok()) << pano->status().message();
      ASSERT_TRUE(pano->minimizes_blend()) << "this rig was meant to be one a blend minimizes over";
      ASSERT_TRUE(pano->hard_seam_map() != nullptr);
    }
    EXPECT_EQ(over_the_resized_map->canvas_width() + columns, over_the_resized_map->hard_seam_map()->width());
    EXPECT_EQ(over_the_resized_map->canvas_height() + rows, over_the_resized_map->hard_seam_map()->height());
    expect_the_line_gives_the_seam_map(*over_the_resized_map, line, out);
    EXPECT_TRUE(over_the_resized_map->hard_seam_taps() == nullptr);
    EXPECT_TRUE(built_quiet->hard_seam_taps() == nullptr);
    // Over the canvas-sized map the same stitcher has its table, so the size is what kept it away.
    ASSERT_TRUE(over_the_canvas->hard_seam_taps() != nullptr);
    EXPECT_EQ(over_the_canvas->canvas_width(), over_the_canvas->hard_seam_taps()->width());
    EXPECT_EQ(over_the_canvas->canvas_height(), over_the_canvas->hard_seam_taps()->height());
  };
  {
    SCOPED_TRACE("three cameras, a minimized blend over a seam map two rows short");
    const Rig rig = minimized_rig(3);
    const auto three = [&](bool shorter, bool quiet) {
      ControlMasks3 m = three_camera_masks(rig.masks);
      if (shorter)
        m.whole_seam_mask_image = m.whole_seam_mask_image.rowRange(0, m.whole_seam_mask_image.rows - 2).clone();
      return std::make_unique<Pano3<uchar4, float4>>(kBatch, three_levels, m, quiet, 0, /*minimize_blend=*/true);
    };
    expect_no_table_under_a_blend(three, "CudaStitchPano3: no hard-seam tap table", 0, -2);
  }
  // The seam map with its last column once more, where it is to be a column wider.
  const auto wider = [](const cv::Mat& labels, bool by_a_column) {
    cv::Mat out;
    cv::copyMakeBorder(labels, out, 0, 0, 0, by_a_column ? 1 : 0, cv::BORDER_REPLICATE);
    return out;
  };
  {
    SCOPED_TRACE("three cameras, a minimized blend over a seam map a column wider");
    const Rig rig = edge_seam_rig(3);
    const auto three = [&](bool by_a_column, bool quiet) {
      ControlMasks3 m = three_camera_masks(rig.masks);
      m.whole_seam_mask_image = wider(m.whole_seam_mask_image, by_a_column);
      return std::make_unique<Pano3<uchar4, float4>>(kBatch, three_levels, m, quiet, 0, /*minimize_blend=*/true);
    };
    expect_no_table_under_a_blend(three, "CudaStitchPano3: no hard-seam tap table", 1, 0);
  }
#ifdef NDEBUG
  {
    SCOPED_TRACE("two cameras, a minimized blend over a seam map a column wider");
    const Rig rig = edge_seam_rig(2);
    const auto two = [&](bool by_a_column, bool quiet) {
      ControlMasks m = two_camera_masks(rig.masks);
      m.whole_seam_mask_image = wider(m.whole_seam_mask_image, by_a_column);
      return std::make_unique<Pano2<uchar4, float4>>(kBatch, three_levels, m, quiet, /*minimize_blend=*/true);
    };
    expect_no_table_under_a_blend(two, "CudaStitchPano: no hard-seam tap table", 1, 0);
  }
  {
    SCOPED_TRACE("N cameras, a minimized blend over a seam map a column wider");
    const Rig rig = edge_seam_rig(4);
    const auto four = [&](bool by_a_column, bool quiet) {
      ControlMasksN m = rig.masks;
      m.whole_seam_mask_indexed = wider(m.whole_seam_mask_indexed, by_a_column);
      return std::make_unique<PanoN<uchar4, float4>>(kBatch, three_levels, m, /*minimize_blend=*/true, quiet);
    };
    expect_no_table_under_a_blend(four, "CudaStitchPanoN: no hard-seam tap table", 1, 0);
  }
#endif
}

// The comparisons above are of one route with another. This one is with the canvas worked out
// here: each pixel from the camera its label names, through that camera's maps, and black where
// that gives no frame pixel. The images of a batch follow one another. The frames are bits, and
// the canvas has to hold them as the frames did.
template <typename T>
std::vector<T> host_hard_seam(const Rig& rig, int frame) {
  const cv::Mat& labels = rig.masks.whole_seam_mask_indexed;
  std::vector<T> canvas(static_cast<size_t>(kBatch) * labels.total(), T{});
  for (int i = 0; i < static_cast<int>(rig.cameras.size()); ++i) {
    const Camera& c = rig.cameras[i];
    const std::vector<T> frames = host_frames<T>(c, i, frame, Fill::kBits);
    for (int y = 0; y < c.grid_h; ++y)
      for (int x = 0; x < c.grid_w; ++x) {
        if (labels.at<unsigned char>(c.y + y, c.x + x) != i)
          continue;
        const int sx = rig.masks.img_col[i].at<uint16_t>(y, x), sy = rig.masks.img_row[i].at<uint16_t>(y, x);
        if (sx >= c.frame_w || sy >= c.frame_h)
          continue;
        for (int b = 0; b < kBatch; ++b)
          canvas[(static_cast<size_t>(b) * labels.rows + c.y + y) * labels.cols + c.x + x] =
              frames[(static_cast<size_t>(b) * c.frame_h + sy) * row_length(c, i) + sx];
      }
  }
  return canvas;
}

template <class Pano, class Run>
void expect_the_hosts_hard_seam(Pano& pano, const Rig& rig, Run run) {
  using Pixel = typename Pano::Pipeline;
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  for (int frame = 0; frame < 2; ++frame) {
    Frames<Pixel> inputs;
    inputs.fill(rig.cameras, frame, Fill::kBits);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto result = run(pano, inputs.ptrs, nullptr, dirty_canvas(pano));
    ASSERT_TRUE(result.ok()) << result.status().message();
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    const auto canvas = result.ConsumeValueOrDie();
    const std::vector<Pixel> expected = host_hard_seam<Pixel>(rig, frame);
    ASSERT_EQ(expected.size() * sizeof(Pixel), canvas->size());
    std::vector<Pixel> stitched(expected.size());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(stitched.data(), canvas->data(), canvas->size(), cudaMemcpyDeviceToHost));
    EXPECT_EQ(0, std::memcmp(stitched.data(), expected.data(), canvas->size())) << "frame=" << frame;
  }
}

// A tap numbers eight cameras and the kernel takes two or more, so an N-camera stitcher of one
// camera or of nine keeps no table and goes by the seam map.
template <typename P, typename C>
void check_the_hosts_hard_seam() {
  const BlendSettings hard_seam(0);
  {
    SCOPED_TRACE("two cameras");
    const Rig rig = warped_rig(2);
    Pano2<P, C> pano(kBatch, hard_seam, two_camera_masks(rig.masks), true, false, 0, false);
    expect_the_hosts_hard_seam(pano, rig, run_two);
  }
  for (bool fused : {false, true}) {
    SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
    const Rig rig = warped_rig(3);
    Pano3<P, C> pano(kBatch, hard_seam, three_camera_masks(rig.masks), true, 0, false, false);
    expect_the_hosts_hard_seam(pano, rig, run_three(fused));
  }
  for (int n : {1, 4, kLoneTapCameraLimit, kLoneTapCameraLimit + 1}) {
    SCOPED_TRACE(::testing::Message() << n << " cameras");
    const Rig rig = warped_rig(n);
    PanoN<P, C> pano(kBatch, hard_seam, rig.masks, false, true, 0, false);
    expect_the_hosts_hard_seam(pano, rig, run_n);
    EXPECT_EQ(n >= 2 && n <= kLoneTapCameraLimit, pano.hard_seam_taps() != nullptr);
  }
}
TEST(HardSeamTapsTest, TheCanvasIsTheOneWorkedOutOnTheHost) {
  check_the_hosts_hard_seam<uchar4, float4>();
  check_the_hosts_hard_seam<float4, float4>();
  check_the_hosts_hard_seam<half4, half4>();
}

// Asking a hard seam to minimize asks for nothing, since there is no blend to keep to a region.
// Such a stitcher is a hard seam like any other, over a rig a blend minimizes over and over one
// no blend does: it does not minimize, stitches the host's canvas, and reads its table to do so.
template <class Pano, class Run>
void expect_a_hard_seam_like_any_other(Pano& pano, const Rig& rig, Run run) {
  ASSERT_TRUE(pano.status().ok()) << pano.status().message();
  EXPECT_FALSE(pano.minimizes_blend());
  expect_the_hosts_hard_seam(pano, rig, run);
  expect_black_from_an_empty_table<typename Pano::Pipeline>(pano, rig.cameras, run);
}
TEST(HardSeamTapsTest, AHardSeamAskedToMinimizeIsAHardSeam) {
  const BlendSettings hard_seam(0);
  for (bool blends_minimize : {true, false}) {
    SCOPED_TRACE(blends_minimize ? "a rig a blend minimizes over" : "a rig no blend minimizes over");
    const auto a_rig = [&](int n) { return blends_minimize ? minimized_rig(n) : warped_rig(n); };
    {
      SCOPED_TRACE("two cameras");
      const Rig rig = a_rig(2);
      const ControlMasks m = two_camera_masks(rig.masks);
      Pano2<uchar4, float4> pano(kBatch, hard_seam, m, true, /*minimize_blend=*/true, 0, false);
      expect_a_hard_seam_like_any_other(pano, rig, run_two);
    }
    for (bool fused : {false, true}) {
      SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
      const Rig rig = a_rig(3);
      const ControlMasks3 m = three_camera_masks(rig.masks);
      Pano3<uchar4, float4> pano(kBatch, hard_seam, m, true, 0, /*minimize_blend=*/true, false);
      expect_a_hard_seam_like_any_other(pano, rig, run_three(fused));
    }
    {
      SCOPED_TRACE("N cameras");
      const Rig rig = a_rig(4);
      PanoN<uchar4, float4> pano(kBatch, hard_seam, rig.masks, /*minimize_blend=*/true, true, 0, false);
      expect_a_hard_seam_like_any_other(pano, rig, run_n);
    }
  }
}

// A stitcher over maps no table is built from (NoTableFromASeamMapOrMapsThatAreNotAsUploaded) is
// built as it was before there were tables: without one, without an exception, and with the seam
// map its hard seam, or the baseline of its minimized blend, then goes by. Unless it is built
// quiet it says that it goes without, as a stitcher without the blend's table does
// (NoTableFromMapsThatAreNotAsUploaded): its status is ok and its frames come out the same, only
// slower. One that has its table has nothing to say about it.
//
// The line is held whole (no_table_line()). Its reason is the device or the maps, with no word of
// a seam map of another size. Its size is that of the seam map the stitcher kept, which is the
// table's: under a blend that minimizes that is not the blend region's, and over a seam map that
// stops short of the canvas, which the two- and N-camera stitchers stretch
// (ASeamMapShortOfTheCanvasIsStretchedFirst), it is the stretched map's and not that of the map
// handed in.
//
// The map that is not as uploaded is a row map a row too tall. Where the blend minimizes it is
// the map of a camera that owns nothing outside what the blend writes: a blend does not minimize
// over a rig where a camera that owns pixels outside that region has maps of two sizes. With
// three cameras and with four that is a camera between the seams. With two, both cameras of the
// rig with its seam in the middle own such pixels, so the rig is the one with its seam by the
// right edge (edge_seam_rig()), where what the blend writes runs to that edge and the second
// camera owns nothing outside it. The N-camera stitcher takes its canvas height from the row
// maps, so its camera is one that stops short of the bottom of the canvas by more than that row.
TEST(HardSeamTapsTest, AStitcherOverMapsThatAreNotAsUploadedHasNoTable) {
  const auto taller = [](const cv::Mat& map) {
    cv::Mat out(map.rows + 1, map.cols, CV_16U, cv::Scalar(0));
    map.copyTo(out.rowRange(0, map.rows));
    return out;
  };
  // What a constructor prints, and where it is asked for the size of the seam map the stitcher
  // kept. The stitcher is looked at once the capture is over: a failure reported during it would
  // go where the constructor's output goes.
  const auto printed = [](const auto& build, const SeamCase& seam, bool table, bool quiet, cv::Size* kept = nullptr) {
    decltype(build(table, quiet)) pano;
    testing::internal::CaptureStdout();
    try {
      pano = build(table, quiet);
    } catch (...) {
    }
    const std::string out = testing::internal::GetCapturedStdout();
    if (!pano) {
      ADD_FAILURE() << "the constructor threw";
      return out;
    }
    EXPECT_TRUE(pano->status().ok()) << pano->status().message();
    EXPECT_EQ(seam.minimize, pano->minimizes_blend());
    EXPECT_EQ(table, pano->hard_seam_taps() != nullptr);
    EXPECT_TRUE(pano->hard_seam_map() != nullptr);
    if (kept && pano->hard_seam_map())
      *kept = cv::Size(pano->hard_seam_map()->width(), pano->hard_seam_map()->height());
    return out;
  };
  // Whether what a constructor printed names `what`. The text goes with the check, so that the
  // one that fails shows what was printed instead.
  const auto expect_says =
      [&](const auto& build, const SeamCase& seam, bool table, bool quiet, const char* what, bool expected) {
        const std::string out = printed(build, seam, table, quiet);
        EXPECT_EQ(out.find(what) != std::string::npos, expected)
            << "\"" << what << "\" in what was printed: \"" << out << "\"";
      };
  // The line whole, from a stitcher without its table that was not built quiet, with the size of
  // the seam map it kept, and nothing about a table from one that was built quiet or has its
  // table. Gives back that size.
  const auto expect_it_says_so = [&](const auto& build, const SeamCase& seam, const char* line) {
    cv::Size kept;
    const std::string out = printed(build, seam, /*table=*/false, /*quiet=*/false, &kept);
    expect_the_line(out, line, kept, /*asked=*/true);
    expect_says(build, seam, /*table=*/false, /*quiet=*/true, "tap table", false);
    expect_says(build, seam, /*table=*/true, /*quiet=*/false, "tap table", false);
    return kept;
  };
  const SeamCase hard_seam{"hard seam", BlendSettings(0), false};
  for (const SeamCase& seam : {hard_seam, SeamCase{"minimized, three levels", BlendSettings(3), true}}) {
    SCOPED_TRACE(seam.name);
    const Rig rig_of_two = seam.minimize ? edge_seam_rig(2) : warped_rig(2);
    const auto two = [&](bool table, bool quiet) {
      ControlMasks m = two_camera_masks(rig_of_two.masks);
      if (!table)
        m.img2_row = taller(m.img2_row);
      return std::make_unique<Pano2<uchar4, float4>>(kBatch, seam.blend, m, quiet, seam.minimize);
    };
    const auto three = [&](bool table, bool quiet) {
      ControlMasks3 m = three_camera_masks(rig_for(seam, 3).masks);
      if (!table)
        m.img1_row = taller(m.img1_row);
      return std::make_unique<Pano3<uchar4, float4>>(kBatch, seam.blend, m, quiet, 0, seam.minimize);
    };
    const auto four = [&](bool table, bool quiet) {
      ControlMasksN m = rig_for(seam, 4).masks;
      if (!table)
        m.img_row[1] = taller(m.img_row[1]);
      return std::make_unique<PanoN<uchar4, float4>>(kBatch, seam.blend, m, seam.minimize, quiet);
    };
    expect_it_says_so(two, seam, "CudaStitchPano: no hard-seam tap table");
    expect_it_says_so(three, seam, "CudaStitchPano3: no hard-seam tap table");
    expect_it_says_so(four, seam, "CudaStitchPanoN: no hard-seam tap table");
  }
  // Over a seam map that stops short of the canvas, where the map the two- and N-camera stitchers
  // keep is not the size of the one they are handed.
  {
    SCOPED_TRACE("a seam map short of the canvas");
    const Rig short_of_two = shorten(warped_rig(2)), short_of_four = shorten(warped_rig(4));
    const auto two = [&](bool table, bool quiet) {
      ControlMasks m = two_camera_masks(short_of_two.masks);
      if (!table)
        m.img2_row = taller(m.img2_row);
      return std::make_unique<Pano2<uchar4, float4>>(kBatch, hard_seam.blend, m, quiet, hard_seam.minimize);
    };
    const auto four = [&](bool table, bool quiet) {
      ControlMasksN m = short_of_four.masks;
      if (!table)
        m.img_row[1] = taller(m.img_row[1]);
      return std::make_unique<PanoN<uchar4, float4>>(kBatch, hard_seam.blend, m, hard_seam.minimize, quiet);
    };
    const cv::Size stretched_by(5, 3);
    EXPECT_EQ(
        short_of_two.masks.whole_seam_mask_indexed.size() + stretched_by,
        expect_it_says_so(two, hard_seam, "CudaStitchPano: no hard-seam tap table"));
    EXPECT_EQ(
        short_of_four.masks.whole_seam_mask_indexed.size() + stretched_by,
        expect_it_says_so(four, hard_seam, "CudaStitchPanoN: no hard-seam tap table"));
  }
  // An N-camera stitcher of one camera or of nine never has a table (a tap numbers eight cameras
  // and the kernel takes two or more), so it has none to go without and says nothing.
  for (int n : {1, kLoneTapCameraLimit + 1}) {
    SCOPED_TRACE(::testing::Message() << n << " cameras");
    const auto build = [&](bool, bool quiet) {
      return std::make_unique<PanoN<uchar4, float4>>(
          kBatch, hard_seam.blend, warped_rig(n).masks, /*minimize_blend=*/false, quiet);
    };
    expect_says(build, hard_seam, /*table=*/false, /*quiet=*/false, "tap table", false);
  }
}

//------------------------------------------------------------------------------
// The hard seam: what the table is not for
//------------------------------------------------------------------------------

// Three stitchers over one rig. The first keeps its table, the second has none, and the third
// has a table that names no camera anywhere, which leaves black wherever it is read. Where the
// table is not to be read all three have to return the same bytes, and the third says the most:
// read, its table would have left the canvas black.
template <class Pano>
void part_the_tables(Pano& kept, Pano& removed, Pano& emptied) {
  for (Pano* pano : {&kept, &removed, &emptied}) {
    ASSERT_TRUE(pano->status().ok()) << pano->status().message();
    ASSERT_TRUE(pano->hard_seam_taps() != nullptr);
    // A stitcher's table is the size of its panorama.
    ASSERT_EQ(pano->canvas_width(), pano->hard_seam_taps()->width());
    ASSERT_EQ(pano->canvas_height(), pano->hard_seam_taps()->height());
  }
  removed.hard_seam_taps().reset();
  emptied.hard_seam_taps() = std::make_unique<CudaMat<int>>(
      cv::Mat(emptied.canvas_height(), emptied.canvas_width(), CV_32S, cv::Scalar(kNoLoneTap)));
}

// The bytes a stitcher leaves in a canvas it is handed, or none where it fails.
template <class Pano, class Inputs, class Run>
std::vector<unsigned char> stitched_into(
    Pano& pano,
    const Inputs& inputs,
    Run run,
    std::unique_ptr<CudaMat<typename Pano::Pipeline>> canvas) {
  auto result = run(pano, inputs, nullptr, std::move(canvas));
  EXPECT_TRUE(result.ok()) << result.status().message();
  if (!result.ok())
    return {};
  EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
  return bytes_of(*result.ConsumeValueOrDie());
}

// Two blank canvases agree as well, so a comparison wants one of them to hold a picture.
bool holds_a_picture(const std::vector<unsigned char>& bytes) {
  return std::count_if(bytes.begin(), bytes.end(), [](unsigned char v) { return v != 0; }) >
      static_cast<long>(bytes.size() / 4);
}

// A canvas that is not the table's size. The table holds a tap for each pixel of the panorama and
// the kernel finds a pixel's tap by the canvas's own width, so on a canvas of another width it
// would read other pixels' taps and on one with more pixels it would read past the table. Such a
// canvas goes by the seam map and the remap maps (hard_seam_taps_fit()), as it did before there
// were tables.
//
// Three of them, which differ from the table in height alone, in width alone and in both. One has
// the panorama's width and a row more, which is what a caller whose surface height is rounded up
// hands in: it gets the panorama and black under it, the row being outside every camera's grid.
// For that row every route but the three-camera reference one reads its labels past the end of
// the seam map, as it did before there were tables: those kernels read a label for each canvas
// pixel before they look at a grid. The row is black whatever they read there, which is why the
// result can be held to. What the case shows is that the table is not read past its own end.
// One is a column narrower, and one a column wider and a row shorter. Those two are wrong under
// any kernel, since the seam map is read by the canvas's width as well, but it is the same wrong,
// and having no more pixels than the panorama they have every label they read inside the map.
template <typename T_input, class Pano, class Run>
void expect_another_canvas_goes_by_the_seam_map(
    Pano& kept,
    Pano& removed,
    Pano& emptied,
    const std::vector<Camera>& cameras,
    Run run) {
  using Pixel = typename Pano::Pipeline;
  part_the_tables(kept, removed, emptied);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  const int width = kept.canvas_width(), height = kept.canvas_height();
  struct Size {
    const char* name;
    int width, height;
  };
  const Size sizes[] = {
      {"a row more", width, height + 1},
      {"a column narrower", width - 1, height},
      {"a column wider and a row shorter", width + 1, height - 1}};
  ASSERT_LE(sizes[2].width * sizes[2].height, width * height);
  for (int frame = 0; frame < 2; ++frame) {
    SCOPED_TRACE(::testing::Message() << "frame " << frame);
    Frames<T_input> inputs;
    inputs.fill(cameras, frame, frames_for(kept, true));
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    // The panorama as the seam map renders it, in a canvas of its own size.
    const std::vector<unsigned char> panorama = stitched_into(removed, inputs.ptrs, run, dirty_canvas(removed));
    ASSERT_EQ(static_cast<size_t>(kBatch) * width * height * sizeof(Pixel), panorama.size());
    for (const Size& size : sizes) {
      SCOPED_TRACE(size.name);
      const auto into = [&](Pano& pano) {
        return stitched_into(pano, inputs.ptrs, run, dirty_canvas(pano, size.width, size.height));
      };
      const std::vector<unsigned char> with_table = into(kept), without = into(removed), with_no_taps = into(emptied);
      ASSERT_EQ(static_cast<size_t>(kBatch) * size.width * size.height * sizeof(Pixel), without.size());
      EXPECT_TRUE(holds_a_picture(without));
      EXPECT_TRUE(with_table == without) << "the stitcher with a table wrote other bytes than the seam map gives";
      EXPECT_TRUE(with_no_taps == without) << "a table was read for a canvas that is not its size";
      if (size.width != width)
        continue;
      const size_t row = static_cast<size_t>(width) * sizeof(Pixel);
      for (int image = 0; image < kBatch; ++image) {
        const unsigned char* rows = &without[static_cast<size_t>(image) * size.height * row];
        EXPECT_EQ(0, std::memcmp(rows, &panorama[static_cast<size_t>(image) * height * row], height * row))
            << "image " << image << " does not start with the panorama";
        EXPECT_TRUE(std::all_of(rows + height * row, rows + size.height * row, [](unsigned char v) { return v == 0; }))
            << "image " << image << " is not black under the panorama";
      }
    }
    // The route is chosen for each canvas. Handed one of the table's size again, the same
    // stitchers read their tables.
    EXPECT_TRUE(stitched_into(kept, inputs.ptrs, run, dirty_canvas(kept)) == panorama);
    EXPECT_FALSE(stitched_into(emptied, inputs.ptrs, run, dirty_canvas(emptied)) == panorama)
        << "the table of no taps was not read for a canvas of its size";
  }
}

// A canvas of the panorama's size whose rows are padded is the table's size, and the kernel
// addresses it a pixel at a time, so it is rendered from the table like any other: the stitcher
// with a table of no taps leaves it black. Pixel for pixel it holds what the seam map gives. The
// bytes between its rows are the caller's: the tapped kernel stores pixels and nothing else. Of
// the kernels that go by the seam map only the three-camera reference route writes them, with
// the clear that covers the whole buffer.
template <typename T_input, class Pano, class Run>
void expect_padded_rows_get_the_seam_maps_pixels(
    Pano& kept,
    Pano& removed,
    Pano& emptied,
    const std::vector<Camera>& cameras,
    Run run) {
  using Pixel = typename Pano::Pipeline;
  part_the_tables(kept, removed, emptied);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  const int width = kept.canvas_width(), height = kept.canvas_height();
  // Outside this the hard seam is all there is.
  const cv::Rect blended = kept.minimizes_blend() ? kept.write_roi_canvas() : cv::Rect();
  ASSERT_LT(blended.area(), width * height * 3 / 4);
  Frames<T_input> inputs;
  inputs.fill(cameras, 0, frames_for(kept, true));
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  std::vector<std::unique_ptr<CudaMat<unsigned char>>> rows;
  const auto into = [&](Pano& pano) { return stitched_into(pano, inputs.ptrs, run, padded_canvas(pano, rows)); };
  const std::vector<unsigned char> with_table = into(kept), without = into(removed), with_no_taps = into(emptied);
  const size_t pixels = static_cast<size_t>(width) * sizeof(Pixel), pitch = pixels + 5 * sizeof(Pixel);
  ASSERT_EQ(pitch * height * kBatch, with_table.size());
  ASSERT_EQ(with_table.size(), without.size());
  ASSERT_EQ(with_table.size(), with_no_taps.size());
  long other_pixels = 0, written_padding = 0, lit = 0, picture = 0;
  for (int image = 0; image < kBatch; ++image)
    for (int y = 0; y < height; ++y) {
      const size_t at = (static_cast<size_t>(image) * height + y) * pitch;
      other_pixels += std::memcmp(with_table.data() + at, without.data() + at, pixels) != 0;
      const unsigned char* row = with_table.data() + at;
      written_padding += std::any_of(row + pixels, row + pitch, [](unsigned char v) { return v != 0xA5; });
      picture += std::count_if(row, row + pixels, [](unsigned char v) { return v != 0; });
      for (int x = 0; x < width; ++x) {
        const unsigned char* pixel = &with_no_taps[at + x * sizeof(Pixel)];
        lit += !blended.contains(cv::Point(x, y)) &&
            std::any_of(pixel, pixel + sizeof(Pixel), [](unsigned char v) { return v != 0; });
      }
    }
  EXPECT_EQ(0, other_pixels) << "rows whose pixels are not the ones the seam map gives";
  EXPECT_EQ(0, written_padding) << "rows whose padding the tapped kernel wrote";
  EXPECT_EQ(0, lit) << "pixels a table of no taps should have left black";
  EXPECT_GT(picture, static_cast<long>(pixels * height * kBatch / 4));
}

// Each of those through every route: two cameras, three by the reference and the fused remap, and
// N, for a hard seam and for the baseline of a minimized blend.
template <typename P, typename C, class Expect>
void check_every_route(Expect expect) {
  for (const SeamCase& seam : table_cases()) {
    {
      SCOPED_TRACE(::testing::Message() << seam.name << ", two cameras");
      const Rig rig = rig_for(seam, 2);
      const ControlMasks m = two_camera_masks(rig.masks);
      Pano2<P, C> kept(kBatch, seam.blend, m, true, seam.minimize, 0, false),
          removed(kBatch, seam.blend, m, true, seam.minimize, 0, false),
          emptied(kBatch, seam.blend, m, true, seam.minimize, 0, false);
      ASSERT_EQ(seam.minimize, kept.minimizes_blend());
      expect(kept, removed, emptied, rig.cameras, run_two);
    }
    for (bool fused : {false, true}) {
      SCOPED_TRACE(
          ::testing::Message() << seam.name << ", three cameras, " << (fused ? "fused remap" : "reference remap"));
      const Rig rig = rig_for(seam, 3);
      const ControlMasks3 m = three_camera_masks(rig.masks);
      Pano3<P, C> kept(kBatch, seam.blend, m, true, 0, seam.minimize, false),
          removed(kBatch, seam.blend, m, true, 0, seam.minimize, false),
          emptied(kBatch, seam.blend, m, true, 0, seam.minimize, false);
      ASSERT_EQ(seam.minimize, kept.minimizes_blend());
      expect(kept, removed, emptied, rig.cameras, run_three(fused));
    }
    {
      SCOPED_TRACE(::testing::Message() << seam.name << ", four cameras");
      const Rig rig = rig_for(seam, 4);
      PanoN<P, C> kept(kBatch, seam.blend, rig.masks, seam.minimize, true, 0, false),
          removed(kBatch, seam.blend, rig.masks, seam.minimize, true, 0, false),
          emptied(kBatch, seam.blend, rig.masks, seam.minimize, true, 0, false);
      ASSERT_EQ(seam.minimize, kept.minimizes_blend());
      expect(kept, removed, emptied, rig.cameras, run_n);
    }
  }
}

template <typename P, typename C, typename T_input>
void check_other_canvases_go_by_the_seam_map() {
  check_every_route<P, C>([](auto& kept, auto& removed, auto& emptied, const auto& cameras, auto run) {
    expect_another_canvas_goes_by_the_seam_map<T_input>(kept, removed, emptied, cameras, run);
  });
}
TEST(HardSeamTapsTest, ACanvasThatIsNotTheTablesSizeGoesByTheSeamMap) {
  check_other_canvases_go_by_the_seam_map<uchar4, float4, uchar4>();
  check_other_canvases_go_by_the_seam_map<half4, half4, Rgb10A2>();
}

template <typename P, typename C, typename T_input>
void check_padded_rows() {
  check_every_route<P, C>([](auto& kept, auto& removed, auto& emptied, const auto& cameras, auto run) {
    expect_padded_rows_get_the_seam_maps_pixels<T_input>(kept, removed, emptied, cameras, run);
  });
}
TEST(HardSeamTapsTest, PaddedRowsAreRenderedFromTheTable) {
  check_padded_rows<uchar4, float4, uchar4>();
  check_padded_rows<float4, float4, float4>();
}

bool is_black(const std::vector<unsigned char>& bytes) {
  return std::all_of(bytes.begin(), bytes.end(), [](unsigned char v) { return v == 0; });
}

// Whether the frames are ones a tap can address is asked of each call, not of the stitcher: the
// one stitcher is handed frames inside the limit and then frames past it, and back. The first
// kind are rendered from the table, so a table of no taps leaves them black, and the second kind
// from the seam map, table or no table.
template <class Pano, class Run>
void expect_each_call_is_asked(Pano& kept, Pano& removed, Pano& emptied, const Rig& rig, Run run) {
  part_the_tables(kept, removed, emptied);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  // The rig's frames, and frames of the sizes its maps were made for.
  std::vector<Camera> small = rig.cameras;
  for (size_t i = 0; i < small.size(); ++i) {
    small[i].frame_w = camera(static_cast<int>(i)).frame_w;
    small[i].frame_h = camera(static_cast<int>(i)).frame_h;
  }
  for (int frame = 0; frame < 5; ++frame) {
    const bool oversize = frame % 2 == 1;
    SCOPED_TRACE(
        ::testing::Message() << "frame " << frame
                             << (oversize ? ", past what a tap can address" : ", frames a tap can address"));
    Frames<uchar4> inputs;
    inputs.fill(oversize ? rig.cameras : small, frame, Fill::kBits);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const auto into = [&](Pano& pano) { return stitched_into(pano, inputs.ptrs, run, dirty_canvas(pano)); };
    const std::vector<unsigned char> with_table = into(kept), without = into(removed), with_no_taps = into(emptied);
    EXPECT_TRUE(holds_a_picture(without));
    EXPECT_TRUE(with_table == without);
    if (oversize) {
      EXPECT_TRUE(with_no_taps == without) << "the table was read for frames it cannot serve";
    } else {
      EXPECT_TRUE(is_black(with_no_taps)) << "the table was not read for frames it serves";
    }
  }
}
TEST(HardSeamTapsTest, EachCallIsAskedWhetherATapCanAddressItsFrames) {
  const BlendSettings hard_seam(0);
  for (const Oversize which : {Oversize::kFirstWider, Oversize::kLastHigher}) {
    SCOPED_TRACE(kOversizeNames[static_cast<int>(which)]);
    {
      SCOPED_TRACE("two cameras");
      const Rig rig = oversize_rig(2, which);
      const ControlMasks m = two_camera_masks(rig.masks);
      Pano2<uchar4, float4> kept(kBatch, hard_seam, m, true, false, 0, false),
          removed(kBatch, hard_seam, m, true, false, 0, false), emptied(kBatch, hard_seam, m, true, false, 0, false);
      expect_each_call_is_asked(kept, removed, emptied, rig, run_two);
    }
    for (bool fused : {false, true}) {
      SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
      const Rig rig = oversize_rig(3, which);
      const ControlMasks3 m = three_camera_masks(rig.masks);
      Pano3<uchar4, float4> kept(kBatch, hard_seam, m, true, 0, false, false),
          removed(kBatch, hard_seam, m, true, 0, false, false), emptied(kBatch, hard_seam, m, true, 0, false, false);
      expect_each_call_is_asked(kept, removed, emptied, rig, run_three(fused));
    }
    {
      SCOPED_TRACE("N cameras");
      const Rig rig = oversize_rig(4, which);
      PanoN<uchar4, float4> kept(kBatch, hard_seam, rig.masks, false, true, 0, false),
          removed(kBatch, hard_seam, rig.masks, false, true, 0, false),
          emptied(kBatch, hard_seam, rig.masks, false, true, 0, false);
      expect_each_call_is_asked(kept, removed, emptied, rig, run_n);
    }
  }
}

// max_output_width scales the maps, the seam map and the positions before anything is built from
// them. The hard seam's table has to come from the scaled ones, as the blend's does
// (AScaledPanoramaGetsTheRemapFirstBytes), and be the scaled canvas's size, or the stitcher would
// go by the seam map for every frame and these comparisons would be of that route with itself.
template <class Pano, class Run>
void expect_the_seam_maps_bytes_scaled(Pano& a, Pano& b, Pano& emptied, const Rig& rig, int full_width, Run run) {
  ASSERT_TRUE(a.status().ok()) << a.status().message();
  ASSERT_LT(a.canvas_width(), full_width) << "the panorama was meant to be scaled down";
  ASSERT_TRUE(a.hard_seam_taps() != nullptr);
  EXPECT_EQ(a.canvas_width(), a.hard_seam_taps()->width());
  EXPECT_EQ(a.canvas_height(), a.hard_seam_taps()->height());
  expect_the_same_bytes_without<uchar4>(&Pano::hard_seam_taps, a, b, rig.cameras, run, true);
  expect_black_from_an_empty_table<uchar4>(emptied, rig.cameras, run);
}
TEST(HardSeamTapsTest, AScaledPanoramaGetsTheSeamMapsBytes) {
  using P = uchar4;
  using C = float4;
  const BlendSettings hard_seam(0);
  {
    SCOPED_TRACE("two cameras");
    const Rig rig = warped_rig(2);
    const ControlMasks m = two_camera_masks(rig.masks);
    const int full = static_cast<int>(m.canvas_width()), narrower = full * 3 / 4;
    Pano2<P, C> a(kBatch, hard_seam, m, true, /*minimize_blend=*/false, narrower),
        b(kBatch, hard_seam, m, true, /*minimize_blend=*/false, narrower),
        emptied(kBatch, hard_seam, m, true, /*minimize_blend=*/false, narrower);
    expect_the_seam_maps_bytes_scaled(a, b, emptied, rig, full, run_two);
  }
  for (bool fused : {false, true}) {
    SCOPED_TRACE(fused ? "three cameras, fused remap" : "three cameras, reference remap");
    const Rig rig = warped_rig(3);
    const ControlMasks3 m = three_camera_masks(rig.masks);
    const int full = static_cast<int>(m.canvas_width()), narrower = full * 3 / 4;
    Pano3<P, C> a(kBatch, hard_seam, m, true, narrower, /*minimize_blend=*/false),
        b(kBatch, hard_seam, m, true, narrower, /*minimize_blend=*/false),
        emptied(kBatch, hard_seam, m, true, narrower, /*minimize_blend=*/false);
    expect_the_seam_maps_bytes_scaled(a, b, emptied, rig, full, run_three(fused));
  }
  {
    SCOPED_TRACE("four cameras");
    const Rig rig = warped_rig(4);
    const int full = static_cast<int>(rig.masks.canvas_width()), narrower = full * 3 / 4;
    PanoN<P, C> a(kBatch, hard_seam, rig.masks, /*minimize_blend=*/false, true, narrower),
        b(kBatch, hard_seam, rig.masks, /*minimize_blend=*/false, true, narrower),
        emptied(kBatch, hard_seam, rig.masks, /*minimize_blend=*/false, true, narrower);
    expect_the_seam_maps_bytes_scaled(a, b, emptied, rig, full, run_n);
  }
}

//------------------------------------------------------------------------------
// The tapped kernel against its table
//------------------------------------------------------------------------------

// What the canvas holds for a frame pixel: the pixel itself, or for packed frames the half4 the
// remap kernels unpack one to (perform_cast<half4>(Rgb10A2), cudaUtils.cuh).
template <typename T_out, typename T>
T_out on_canvas(const T& pixel) {
  if constexpr (std::is_same_v<T, Rgb10A2>) {
    constexpr float scale = 255.0f / 1023.0f;
    return T_out{
        __float2half(static_cast<float>(pixel.value & 1023u) * scale),
        __float2half(static_cast<float>((pixel.value >> 10) & 1023u) * scale),
        __float2half(static_cast<float>((pixel.value >> 20) & 1023u) * scale),
        __float2half(255.0f)};
  } else {
    return pixel;
  }
}

// The comparisons with the other kernels take their tables from upload_hard_seam_taps(), which
// writes a tap only for a camera the launch has and a map entry a tap can hold, so there the
// kernel meets nothing else. Here the table is written by hand and the canvas is worked out from
// it and the frames alone: the pixel a tap names where it names one of the launch's cameras
// inside that camera's frame, and the default pixel for everything else - no tap, another word
// with its sign bit set, a camera the launch was not handed, a column or a row past that
// camera's frame, which another camera's larger frame may well have. Frames are passed for every
// camera a tap can number, whatever the launch is told it has, so a kernel that looked at one
// past its count would find a pixel there and show it. Every count from two to the limit is
// launched, which is every kernel compiled for the pair, and one launched in another's place has
// a camera too many or too few. The canvas's rows are padded and start out dirty.
template <typename T, typename T_out = T>
void check_against_the_table() {
  EXPECT_TRUE((kHardSeamTaps<T, T_out>));
  std::vector<Camera> cameras;
  std::vector<std::vector<T>> host;
  std::vector<OnDevice<T>> storage;
  std::vector<CudaSurface<T>> frames;
  for (int i = 0; i < kLoneTapCameraLimit; ++i) {
    const Camera c = camera(i);
    cameras.push_back(c);
    host.push_back(host_frames<T>(c, i, 0, Fill::kBits));
    storage.push_back(on_device(host.back()));
    frames.push_back(
        CudaSurface<T>{
            storage.back().get(),
            static_cast<uint32_t>(c.frame_w),
            static_cast<uint32_t>(c.frame_h),
            static_cast<uint32_t>(row_length(c, i) * sizeof(T))});
  }

  constexpr int kWidth = 67, kHeight = 31, kRow = kWidth + 5;
  std::vector<int> taps(kWidth * kHeight);
  for (int k = 0; k < kWidth * kHeight; ++k) {
    const int i = (5 * k + k / 11) % kLoneTapCameraLimit;
    const Camera& c = cameras[i];
    const int x = (37 * k) % c.frame_w, y = (53 * k) % c.frame_h;
    switch (k % 7) {
      case 0:
        taps[k] = kNoLoneTap;
        break;
      case 1:
        taps[k] = lone_tap(i, x, y) | INT_MIN;
        break;
      case 5:
        taps[k] = lone_tap(i, c.frame_w + k % 3, y);
        break;
      case 6:
        taps[k] = lone_tap(i, x, c.frame_h + k % 2);
        break;
      default:
        taps[k] = lone_tap(i, x, y);
    }
  }
  const OnDevice<int> d_taps = on_device(taps);

  T deflt;
  set_bits(24u, deflt);
  // remap_default<T_out>(deflt): the default itself, or transparent zero for packed frames.
  std::vector<unsigned char> blank(sizeof(T_out), 0);
  if constexpr (std::is_same_v<T, T_out>)
    std::memcpy(blank.data(), &deflt, sizeof(T));

  for (int n = 2; n <= kLoneTapCameraLimit; ++n) {
    SCOPED_TRACE(::testing::Message() << n << " cameras");
    const std::vector<unsigned char> untouched(static_cast<size_t>(kRow) * kHeight * kBatch * sizeof(T_out), 0xA5);
    const OnDevice<unsigned char> buffer = on_device(untouched);
    const CudaSurface<T_out> canvas{
        reinterpret_cast<T_out*>(buffer.get()),
        static_cast<uint32_t>(kWidth),
        static_cast<uint32_t>(kHeight),
        static_cast<uint32_t>(kRow * sizeof(T_out))};
    ASSERT_EQ(
        cudaSuccess,
        (batched_remap_hard_seam_taps<T, T_out>(frames.data(), n, deflt, d_taps.get(), canvas, kBatch, nullptr)));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    std::vector<unsigned char> stitched(untouched.size());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(stitched.data(), buffer.get(), stitched.size(), cudaMemcpyDeviceToHost));

    std::vector<unsigned char> expected = untouched;
    long from_frames = 0, cameras_not_handed = 0, wrong = 0;
    for (int image = 0; image < kBatch; ++image)
      for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x) {
          const size_t at = ((static_cast<size_t>(image) * kHeight + y) * kRow + x) * sizeof(T_out);
          std::memcpy(&expected[at], blank.data(), sizeof(T_out));
          const int tap = taps[y * kWidth + x];
          if (tap >= 0) {
            const int i = lone_tap_camera(tap), sx = lone_tap_x(tap), sy = lone_tap_y(tap);
            const bool inside = sx < cameras[i].frame_w && sy < cameras[i].frame_h;
            if (i >= n) {
              cameras_not_handed += inside;
            } else if (inside) {
              const T_out value = on_canvas<T_out>(
                  host[i][(static_cast<size_t>(image) * cameras[i].frame_h + sy) * row_length(cameras[i], i) + sx]);
              std::memcpy(&expected[at], &value, sizeof(T_out));
              ++from_frames;
            }
          }
          if (std::memcmp(&stitched[at], &expected[at], sizeof(T_out)) != 0 && wrong++ == 0)
            ADD_FAILURE() << "image " << image << ", pixel (" << x << ", " << y << "), tap " << tap;
        }
    EXPECT_EQ(0, wrong) << "pixels that are not what the table says";
    // The padding between the rows as well.
    EXPECT_TRUE(stitched == expected);
    // A table of one kind of entry would say little.
    const long pixels = static_cast<long>(kBatch) * kWidth * kHeight;
    EXPECT_GT(from_frames, pixels / 16);
    EXPECT_LT(from_frames, pixels * 3 / 4);
    if (n < kLoneTapCameraLimit) {
      EXPECT_GT(cameras_not_handed, pixels / 64);
    }
  }
}

// The nine pixel pairs the kernel is compiled for, at each of the seven camera counts.
TEST(HardSeamTapsTest, TheTappedKernelWritesWhatItsTableSays) {
  check_against_the_table<uchar3>();
  check_against_the_table<uchar4>();
  check_against_the_table<float3>();
  check_against_the_table<float4>();
  check_against_the_table<half4>();
  check_against_the_table<float1>();
  check_against_the_table<uchar1>();
  check_against_the_table<__half>();
  check_against_the_table<Rgb10A2, half4>();
}
} // namespace
