#pragma once

#include <cupano/gpu/gpu_runtime.h>
#include "cudaTypes.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

//------------------------------------------------------------------------------
// Resident blocks on Jetson Orin.
//
// The pyramid kernels are launched in 32x4-thread blocks, and an Orin SM (SM 8.7) has room for
// twelve of those: 1536 threads. Whether it holds twelve is down to registers. They are handed
// out a warp at a time in units of 256, from 16384 per quarter of an SM, which comes to twelve
// blocks up to 40 registers a thread, ten up to 48, nine up to 56 and eight up to 64.
//
// CUPANO_ORIN_LAUNCH_BOUNDS asks ptxas to stay within the 40. It gets there by spilling to the
// stack, and on Orin the extra resident blocks are worth more than the spills cost. An RTX 4090
// SM has the same limits (SM 8.9) but is not short of resident blocks at these image sizes: the
// bound measured between no change and 2% slower there. So it is compiled for SM 8.7 alone; no
// other architecture has been measured.
//
// The bound changes what ptxas generates even for a kernel that already fits, and not always
// for the better, so it goes only on a kernel that was timed with it.
//------------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 870
#define CUPANO_ORIN_LAUNCH_BOUNDS __launch_bounds__(128, 12)
#else
#define CUPANO_ORIN_LAUNCH_BOUNDS
#endif

namespace hm {
namespace cupano {
namespace cuda {

template <typename T, typename TLO, typename THI>
__device__ T clamp(const TLO& lo, const T& val, const THI& hi) {
  return val < T(lo) ? T(lo) : (val > T(hi) ? T(hi) : val);
}

//------------------------------------------------------------------------------
// Whole-pixel access for the interleaved scalar buffers the blend pyramids use.
//
// The pyramid buffers are flat `T[batch * H * W * CHANNELS]` arrays of a scalar `T`, so the
// natural way to write the kernels is one scalar load per channel. For a 4-channel pixel that
// costs four LDGs where the hardware can move the whole pixel in one: 16 bytes for float, 8 for
// __half, 4 for unsigned char. Reading through `Pixel<T, CHANNELS>` lets nvcc emit the single
// wide access instead, without changing which values are read or the order they are combined in,
// so results stay bit-identical.
//
// 3-channel pixels (12 and 6 bytes) have no such width and fall back to per-channel access.
//
// Alignment: every buffer involved comes from cudaMalloc/cudaMallocAsync (256-byte aligned) and is
// indexed as `(y * width + x) * CHANNELS`, so a pixel's byte offset is always a multiple of
// `sizeof(T) * CHANNELS`. The wide access is therefore always naturally aligned.
//------------------------------------------------------------------------------
template <typename T, int CHANNELS>
struct PixelVectorBytes {
  static constexpr int kBytes = static_cast<int>(sizeof(T)) * CHANNELS;
  static constexpr int value = (kBytes == 4 || kBytes == 8 || kBytes == 16) ? kBytes : 0;
};

template <typename T, int CHANNELS>
struct alignas(PixelVectorBytes<T, CHANNELS>::value ? PixelVectorBytes<T, CHANNELS>::value : alignof(T)) Pixel {
  T c[CHANNELS];

  __device__ __forceinline__ T& operator[](int i) {
    return c[i];
  }
  __device__ __forceinline__ const T& operator[](int i) const {
    return c[i];
  }
};

template <typename T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> load_pixel(const T* p) {
  if constexpr (PixelVectorBytes<T, CHANNELS>::value != 0) {
    return *reinterpret_cast<const Pixel<T, CHANNELS>*>(p);
  } else {
    Pixel<T, CHANNELS> out;
#pragma unroll
    for (int i = 0; i < CHANNELS; ++i)
      out.c[i] = p[i];
    return out;
  }
}

template <typename T, int CHANNELS>
__device__ __forceinline__ void store_pixel(T* p, const Pixel<T, CHANNELS>& v) {
  if constexpr (PixelVectorBytes<T, CHANNELS>::value != 0) {
    *reinterpret_cast<Pixel<T, CHANNELS>*>(p) = v;
  } else {
#pragma unroll
    for (int i = 0; i < CHANNELS; ++i)
      p[i] = v.c[i];
  }
}

template <typename F_dest, typename F, typename COMPUTE_F = float>
__device__ inline unsigned char round_to_uchar(const F& x) {
  COMPUTE_F x_rounded = static_cast<COMPUTE_F>(x) /* + 0.5f*/;
  if (x_rounded <= 0.0f) {
    return 0;
  }
  if (x_rounded >= 255.0f) {
    return 255;
  }
  return static_cast<F_dest>(static_cast<unsigned char>(x_rounded)); // Cast result to unsigned char
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"

template <typename T>
inline __device__ T max_of(const T& v1, const T& v2) {
  if constexpr (std::is_same<T, __half>::value) {
    return (T)std::max((float)v1, (float)v2);
  } else {
    return std::max(v1, v2);
  }
}

template <typename T>
inline __device__ bool is_zero(const T& v) {
  if constexpr (std::is_same<T, __half>::value) {
    return static_cast<float>(v) == 0.0f;
  } else {
    return v == static_cast<T>(0);
  }
}

// What a weighted sum makes of `value` when it is the only term: `1 * value` added to the +0.0
// that the zero-weight terms come to. That is `value` itself, except that -0.0 becomes +0.0.
// The one-hot shortcuts in the blend kernels use this so that skipping the sum cannot change a
// bit of its result.
template <typename T, typename F_T>
__device__ __forceinline__ T sole_term(const T& value) {
  return static_cast<T>(static_cast<F_T>(value) + static_cast<F_T>(0));
}

/// The pixel a camera that has all the weight contributes: each colour through sole_term(), and
/// its alpha as it is. The blend kernels' shortcuts write this out themselves; the lone-camera
/// shortcut of the kernels that gather their cameras returns it from here.
template <typename T, typename F_T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> sole_pixel(const Pixel<T, CHANNELS>& p) {
  Pixel<T, CHANNELS> out = p;
#pragma unroll
  for (int c = 0; c < (CHANNELS < 3 ? CHANNELS : 3); ++c) {
    out[c] = sole_term<T, F_T>(p[c]);
  }
  return out;
}

// Whether two pixels are the same bits. Not ==, which calls -0.0 and +0.0 equal and a NaN
// unequal to itself: this is the test for "storing `a` over `b` would change nothing".
template <typename T, int CHANNELS>
__device__ __forceinline__ bool same_bits(const Pixel<T, CHANNELS>& a, const Pixel<T, CHANNELS>& b) {
  bool same = true;
#pragma unroll
  for (int i = 0; i < CHANNELS; ++i) {
    if constexpr (sizeof(T) == 4) {
      uint32_t x, y;
      memcpy(&x, &a.c[i], sizeof(x));
      memcpy(&y, &b.c[i], sizeof(y));
      same = same && x == y;
    } else if constexpr (sizeof(T) == 2) {
      uint16_t x, y;
      memcpy(&x, &a.c[i], sizeof(x));
      memcpy(&y, &b.c[i], sizeof(y));
      same = same && x == y;
    } else {
      static_assert(sizeof(T) == 1, "same_bits() handles 1-, 2- and 4-byte scalars");
      uint8_t x, y;
      memcpy(&x, &a.c[i], sizeof(x));
      memcpy(&y, &b.c[i], sizeof(y));
      same = same && x == y;
    }
  }
  return same;
}

#pragma GCC diagnostic pop

// template <typename T_in, typename T_out>
// inline T_out __device__ cast_to(const T_in& in) {
//   return static_cast<T_out>(in);
// }

// template <>
// inline float3 __device__ cast_to(const uchar3& in) {
//   return float3{
//       .x = static_cast<float>(in.x),
//       .y = static_cast<float>(in.y),
//       .z = static_cast<float>(in.z),
//   };
// }

// template <>
// inline float4 __device__ cast_to(const uchar4& in) {
//   return float4{
//       .x = static_cast<float>(in.x),
//       .y = static_cast<float>(in.y),
//       .z = static_cast<float>(in.z),
//       .w = static_cast<float>(in.w)};
// }

#define DISALLOW_UNSIGNED_CHAR(_type$) \
  static_assert(!std::is_same<_type$, unsigned char>::value, "Error: unsigned char is not allowed for this function.")

template <typename T_dest, typename T_src>
__device__ inline T_dest perform_cast(const T_src& src) {
  // Make sure this isn't casting anything down to char without proper clamping
  static_assert(sizeof(T_dest) != 1 || sizeof(T_src) <= sizeof(T_dest));
  return static_cast<T_dest>(src);
}

template <>
__device__ inline half4 perform_cast(const Rgb10A2& src) {
  constexpr float scale = 255.0f / 1023.0f;
  return {
      __float2half(float(src.value & 1023u) * scale),
      __float2half(float((src.value >> 10) & 1023u) * scale),
      __float2half(float((src.value >> 20) & 1023u) * scale),
      __float2half(255.0f)};
}

// An invalid remap must stay transparent; it is not a valid packed black sample.
//
// Identical to perform_cast for every type pair but one: perform_cast<half4>(Rgb10A2) forces
// alpha to 255, because a packed sample carries no usable alpha bits and a *valid* one is opaque.
// That is exactly wrong for a pixel no camera maps to, hence the specialization below. Keep the
// two in step if perform_cast's alpha handling changes.
template <typename T_out, typename T_in>
__device__ inline T_out remap_default(const T_in& value) {
  return perform_cast<T_out>(value);
}
template <>
__device__ inline half4 remap_default(const Rgb10A2&) {
  return half4{};
}

#define DECLARE_PERFORM_CAST_UCHAR_3(_src$)                                                       \
  template <>                                                                                     \
  __device__ inline uchar3 perform_cast(const _src$& src) {                                       \
    uchar3 out;                                                                                   \
    out.x = static_cast<BaseScalar_t<uchar3>>(round_to_uchar<BaseScalar_t<uchar3>>(src.x));       \
    out.y = static_cast<BaseScalar_t<uchar3>>(round_to_uchar<BaseScalar_t<uchar3>>(src.y));       \
    out.z = static_cast<BaseScalar_t<uchar3>>(round_to_uchar<BaseScalar_t<uchar3>>(src.z));       \
    return out;                                                                                   \
  }

#define DECLARE_PERFORM_CAST_3(_src$, _dest$)                    \
  template <>                                                    \
  __device__ inline _dest$ perform_cast(const _src$& src) {      \
    DISALLOW_UNSIGNED_CHAR(_dest$);                              \
    _dest$ out;                                                  \
    out.x = static_cast<BaseScalar_t<_dest$>>(src.x);            \
    out.y = static_cast<BaseScalar_t<_dest$>>(src.y);            \
    out.z = static_cast<BaseScalar_t<_dest$>>(src.z);            \
    return out;                                                  \
  }

// #define DECLARE_PERFORM_CAST_H_TO_UCHAR3(_src$)                                              \
//   template <>                                                                                \
//   __device__ inline uchar3 perform_cast(const _src$& src) {                                  \
//     return uchar3{                                                                           \
//         .x = static_cast<BaseScalar_t<uchar3>>(round_to_uchar<BaseScalar_t<uchar3>>(src.x)), \
//         .y = static_cast<BaseScalar_t<uchar3>>(round_to_uchar<BaseScalar_t<uchar3>>(src.y)), \
//         .z = static_cast<BaseScalar_t<uchar3>>(round_to_uchar<BaseScalar_t<uchar3>>(src.z)), \
//     };                                                                                       \
//   }

#define DECLARE_PERFORM_CAST_UCHAR_4(_src$)                                                       \
  template <>                                                                                     \
  __device__ inline uchar4 perform_cast(const _src$& src) {                                       \
    uchar4 out;                                                                                   \
    out.x = static_cast<BaseScalar_t<uchar4>>(round_to_uchar<BaseScalar_t<uchar4>>(src.x));       \
    out.y = static_cast<BaseScalar_t<uchar4>>(round_to_uchar<BaseScalar_t<uchar4>>(src.y));       \
    out.z = static_cast<BaseScalar_t<uchar4>>(round_to_uchar<BaseScalar_t<uchar4>>(src.z));       \
    out.w = static_cast<BaseScalar_t<uchar4>>(round_to_uchar<BaseScalar_t<uchar4>>(src.w));       \
    return out;                                                                                   \
  }

#define DECLARE_PERFORM_CAST_4(_src$, _dest$)                    \
  template <>                                                    \
  __device__ inline _dest$ perform_cast(const _src$& src) {      \
    DISALLOW_UNSIGNED_CHAR(_dest$);                              \
    _dest$ out;                                                  \
    out.x = static_cast<BaseScalar_t<_dest$>>(src.x);            \
    out.y = static_cast<BaseScalar_t<_dest$>>(src.y);            \
    out.z = static_cast<BaseScalar_t<_dest$>>(src.z);            \
    out.w = static_cast<BaseScalar_t<_dest$>>(src.w);            \
    return out;                                                  \
  }

#define DECLARE_PERFORM_CAST_3_TO_4(_src$, _dest$)                                          \
  template <>                                                                               \
  __device__ inline _dest$ perform_cast(const _src$& src) {                                 \
    DISALLOW_UNSIGNED_CHAR(_dest$);                                                         \
    _dest$ out;                                                                             \
    out.x = static_cast<BaseScalar_t<_dest$>>(src.x);                                       \
    out.y = static_cast<BaseScalar_t<_dest$>>(src.y);                                       \
    out.z = static_cast<BaseScalar_t<_dest$>>(src.z);                                       \
    out.w = static_cast<BaseScalar_t<_dest$>>(static_cast<BaseScalar_t<_src$>>(255));       \
    return out;                                                                             \
  }

#define DECLARE_PERFORM_CAST_F3_TO_UCHAR_4(_src$)                                             \
  template <>                                                                                 \
  __device__ inline uchar4 perform_cast(const _src$& src) {                                   \
    uchar4 out;                                                                               \
    out.x = static_cast<BaseScalar_t<uchar4>>(round_to_uchar<BaseScalar_t<uchar4>>(src.x));   \
    out.y = static_cast<BaseScalar_t<uchar4>>(round_to_uchar<BaseScalar_t<uchar4>>(src.y));   \
    out.z = static_cast<BaseScalar_t<uchar4>>(round_to_uchar<BaseScalar_t<uchar4>>(src.z));   \
    out.w = 255;                                                                              \
    return out;                                                                               \
  }

#define DECLARE_PERFORM_CAST_UCHAR4_TO_3(_dest$)                \
  /* We simply discard the fourth channel (alpha) */            \
  template <>                                                   \
  __device__ inline _dest$ perform_cast(const uchar4& src) {    \
    _dest$ out;                                                 \
    out.x = static_cast<BaseScalar_t<_dest$>>(src.x);           \
    out.y = static_cast<BaseScalar_t<_dest$>>(src.y);           \
    out.z = static_cast<BaseScalar_t<_dest$>>(src.z);           \
    return out;                                                 \
  }

#define DECLARE_PERFORM_CAST_4_TO_3(_src$, _dest$)             \
  template <>                                                  \
  __device__ inline _dest$ perform_cast(const _src$& src) {    \
    _dest$ out;                                                \
    out.x = static_cast<BaseScalar_t<_dest$>>(src.x);          \
    out.y = static_cast<BaseScalar_t<_dest$>>(src.y);          \
    out.z = static_cast<BaseScalar_t<_dest$>>(src.z);          \
    return out;                                                \
  }

DECLARE_PERFORM_CAST_4_TO_3(float4, half3)
DECLARE_PERFORM_CAST_4_TO_3(float4, float3)
DECLARE_PERFORM_CAST_4_TO_3(half4, float3)
DECLARE_PERFORM_CAST_4_TO_3(half4, half3)

DECLARE_PERFORM_CAST_UCHAR_3(float4)
DECLARE_PERFORM_CAST_UCHAR_3(float3)
DECLARE_PERFORM_CAST_UCHAR_3(half3)
DECLARE_PERFORM_CAST_UCHAR_3(half4)

DECLARE_PERFORM_CAST_3_TO_4(uchar3, float4)
DECLARE_PERFORM_CAST_3_TO_4(uchar3, half4)
DECLARE_PERFORM_CAST_3_TO_4(float3, float4)
DECLARE_PERFORM_CAST_3_TO_4(float3, half4)
DECLARE_PERFORM_CAST_3_TO_4(half3, half4)

DECLARE_PERFORM_CAST_3(uchar3, float3)
DECLARE_PERFORM_CAST_3(uchar3, half3)

DECLARE_PERFORM_CAST_UCHAR_4(float4)
DECLARE_PERFORM_CAST_UCHAR_4(half4)

DECLARE_PERFORM_CAST_4(uchar4, float4)
DECLARE_PERFORM_CAST_4(uchar4, half4)

DECLARE_PERFORM_CAST_F3_TO_UCHAR_4(float3)
DECLARE_PERFORM_CAST_F3_TO_UCHAR_4(half3)

DECLARE_PERFORM_CAST_UCHAR4_TO_3(float3)
DECLARE_PERFORM_CAST_UCHAR4_TO_3(half3)

//------------------------------------------------------------------------------
// Results that go straight to a canvas.
//
// A soft blend ends with one kernel that produces the finished full-resolution pixel. That kernel
// can store it where every pyramid level lives, a flat buffer of the compute scalar, or - through
// store_pixel_as() - in the caller's canvas, a pitched surface of the pipeline's pixel type. The
// second saves the pass copy_roi_batched would otherwise make over every pixel to convert it.
//
// The conversion is perform_cast, the function that copy calls, applied to the pixel as it would
// have been stored: rounded to T first, then cast. So the canvas gets the same bytes either way.
//------------------------------------------------------------------------------

// The vector type a flat buffer of T holds when it has CHANNELS channels - the type the buffer's
// CudaMat is declared with, and so the one perform_cast is declared on.
template <typename T, int CHANNELS>
struct PixelVector;
template <>
struct PixelVector<float, 3> {
  using type = float3;
};
template <>
struct PixelVector<float, 4> {
  using type = float4;
};
template <>
struct PixelVector<__half, 3> {
  using type = half3;
};
template <>
struct PixelVector<__half, 4> {
  using type = half4;
};

template <typename T_out, typename T, int CHANNELS>
__device__ __forceinline__ void store_pixel_as(
    CudaSurface<T_out>& canvas,
    int b,
    int x,
    int y,
    const Pixel<T, CHANNELS>& v) {
  typename PixelVector<T, CHANNELS>::type pixel;
  pixel.x = v.c[0];
  pixel.y = v.c[1];
  pixel.z = v.c[2];
  if constexpr (CHANNELS == 4) {
    pixel.w = v.c[3];
  }
  *surface_ptr(canvas, b, x, y) = perform_cast<T_out>(pixel);
}

//------------------------------------------------------------------------------
// Images that are remapped as they are read.
//
// The alpha blend is one pass over the canvas, and outside the seam band it reads one camera per
// pixel. Remapping every camera into a buffer of its own first writes each of those buffers end
// to end and reads most of them back once. A blend kernel whose images are RemapSource instead
// of flat buffers gathers each pixel it needs through the camera's maps, and the buffers are
// never touched.
//------------------------------------------------------------------------------

// What a remap map holds for a pixel the camera does not cover. The maps come with it and the
// control-mask code keeps it through a resize (kUnmappedPositionValue in controlMasks*.cpp); the
// remap kernels only test for it.
constexpr int kUnmappedRemapPosition = 65535;

// A vector pixel, which is what a remap computes, as the Pixel a blend kernel works on.
template <typename T, int CHANNELS>
__device__ __forceinline__ Pixel<T, CHANNELS> as_pixel(const typename PixelVector<T, CHANNELS>::type& value) {
  Pixel<T, CHANNELS> pixel;
  pixel[0] = value.x;
  pixel[1] = value.y;
  pixel[2] = value.z;
  if constexpr (CHANNELS == 4) {
    pixel[3] = value.w;
  }
  return pixel;
}

// The pixel batched_remap_kernel_ex_offset() - or, with outsideAlpha 0, the three-camera fused
// remap - would have left at (x, y) of a buffer that was clear outside the camera's remap grid,
// called with a zero default pixel and with no_unmapped_write off. Every branch follows that
// kernel's, so a blend reads the same bits from here as from the buffer. Those two arguments are
// the ones this has no counterpart for: the colour stored for an entry outside the frame is
// T_in{} here, and an unmapped entry is always a transparent pixel, never whatever the buffer
// held. Both are what every stitcher passes to a soft blend's remap.
template <typename T, int CHANNELS, typename T_in>
__device__ __forceinline__ Pixel<T, CHANNELS> remapped_pixel(const RemapSource<T_in>& source, int b, int x, int y) {
  typename PixelVector<T, CHANNELS>::type value{};
  const int rx = x - source.offsetX;
  const int ry = y - source.offsetY;
  if (rx >= 0 && ry >= 0 && rx < source.remapW && ry < source.remapH) {
    const int mapIdx = ry * source.remapW + rx;
    const int srcX = static_cast<int>(source.mapX[mapIdx]);
    const int srcY = static_cast<int>(source.mapY[mapIdx]);
    if (srcX < static_cast<int>(source.src.width) && srcY < static_cast<int>(source.src.height)) {
      value = perform_cast<typename PixelVector<T, CHANNELS>::type>(*surface_ptr(source.src, b, srcX, srcY));
    } else {
      value = remap_default<typename PixelVector<T, CHANNELS>::type>(T_in{});
      if constexpr (CHANNELS == 4) {
        if (srcX == kUnmappedRemapPosition) {
          value.w = 0;
        } else {
          value.w = T(source.outsideAlpha);
        }
      }
    }
  }
  return as_pixel<T, CHANNELS>(value);
}

// `candidate` where `pick`, `current` where not, a field at a time. This is how a kernel takes
// the surface a run-time camera number names out of a table that is one of its parameters:
//
//   CudaSurface<T> src{};
//   for (int i = 0; i < N; ++i)  // unrolled
//     src = pick_surface(i == camera, table[i], src);
//
// Assigning the surface whole under `if (i == camera)` reads better and costs the table its
// place in parameter space. For some table sizes the compiler turns that run of ifs into a
// single read at an address it works out from the camera number, and a parameter read at a
// run-time address is first copied, all of it, into every thread's stack frame.
template <typename T>
__device__ __forceinline__ CudaSurface<T> pick_surface(
    bool pick,
    const CudaSurface<T> candidate,
    const CudaSurface<T> current) {
  CudaSurface<T> picked;
  picked.d_ptr = pick ? candidate.d_ptr : current.d_ptr;
  picked.width = pick ? candidate.width : current.width;
  picked.height = pick ? candidate.height : current.height;
  picked.pitch = pick ? candidate.pitch : current.pitch;
  return picked;
}

// The pixel a lone tap (kNoLoneTap, cudaTypes.h) names in the frames of the camera it names, and
// whether it names one inside them: remapped_pixel() for that camera would have read the same
// position from the maps and, inside the frame, returned this pixel. A tap that points outside
// leaves `pixel` alone, and so does every tap where `src` holds no frames.
template <typename T, int CHANNELS, typename T_in>
__device__ __forceinline__ bool lone_tap_pixel(
    const CudaSurface<T_in>& src,
    int tap,
    int b,
    Pixel<T, CHANNELS>& pixel) {
  const int srcX = lone_tap_x(tap);
  const int srcY = lone_tap_y(tap);
  if (srcX >= static_cast<int>(src.width) || srcY >= static_cast<int>(src.height)) {
    return false;
  }
  pixel =
      as_pixel<T, CHANNELS>(perform_cast<typename PixelVector<T, CHANNELS>::type>(*surface_ptr(src, b, srcX, srcY)));
  return true;
}

// The (input, compute) pixel types the alpha blend entry points that take RemapSource are compiled
// for, and the ones among them that can also write an 8-bit canvas. kAlphaBlendRemaps in
// cudaMat.h tells the stitchers which pairs these are and has to name the same ones. Each is a
// pair batched_remap_kernel_ex_offset() is compiled for. Three of its four-channel pairs are not
// here: (float4, float3) and (half4, half3), which no stitcher in the tree runs and which remap
// first if one does, and (uchar4, uchar4), whose compute type the blend kernels have no pixel for.
#define CUPANO_REMAPPED_ALPHA_PAIRS(X) \
  X(uchar4, float3)                    \
  X(uchar4, float4)                    \
  X(uchar4, half3)                     \
  X(float4, float4)                    \
  X(half4, half4)                      \
  X(Rgb10A2, half4)
#define CUPANO_REMAPPED_ALPHA_CANVAS_PAIRS(X) \
  X(uchar4, float3)                           \
  X(uchar4, float4)                           \
  X(uchar4, half3)

// Whether a camera can be read at all: frames, both maps and a grid that is not negative.
template <typename T_in>
inline bool remap_source_is_valid(const RemapSource<T_in>& source) {
  return source.src.d_ptr && source.mapX && source.mapY && source.remapW >= 0 && source.remapH >= 0;
}

// Kernels that can read either take their images as a template parameter: a pointer for flat
// buffers - or, with N of them, for a table of those - and RemapSource<T_in> or
// RemapSources<T_in, N> for cameras still to be remapped.
template <typename IN>
struct IsFlatInput {
  static constexpr bool value = false;
};
template <typename T>
struct IsFlatInput<T*> {
  static constexpr bool value = true;
};

// Such a kernel declares its images as NotDeduced<IN>::type, which keeps IN out of template
// argument deduction: a launch that does not name IN gets the default, flat buffers, whatever
// const its pointers carry. Deduced, `T*` and `const T*` arguments would each compile a copy of
// the kernel.
template <typename IN>
struct NotDeduced {
  using type = IN;
};

// The pixel type of the frames such cameras are read from.
template <typename IN>
struct RemapPixelOf;
template <typename T_in>
struct RemapPixelOf<RemapSource<T_in>> {
  using type = T_in;
};
template <typename T_in, int N_IMAGES>
struct RemapPixelOf<RemapSources<T_in, N_IMAGES>> {
  using type = T_in;
};

// Kernels that can do either take the output as a template parameter: `T*` for a flat buffer,
// CudaSurface<T_out> for a canvas.
template <typename OUT>
struct IsFlatOutput {
  static constexpr bool value = false;
};
template <typename T>
struct IsFlatOutput<T*> {
  static constexpr bool value = true;
};

// Whether a canvas is one a blend of `width` x `height` images can write: that size exactly, with
// rows at least a row of pixels apart.
template <typename T_out>
inline bool canvas_fits(const CudaSurface<T_out>& canvas, int width, int height) {
  return canvas.d_ptr && width > 0 && height > 0 && canvas.width == static_cast<std::uint32_t>(width) &&
      canvas.height == static_cast<std::uint32_t>(height) && canvas.pitch >= canvas.width * sizeof(T_out);
}

} // namespace cuda
} // namespace cupano
} // namespace hm
