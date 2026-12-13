#include <gtest/gtest.h>
#include <array>
#include <type_traits>
#include <vector>

#include "cupano/cuda/cudaTypes.h"

TEST(CudaTypes, BaseScalarMappings) {
  static_assert(std::is_same<BaseScalar_t<float3>, float>::value, "float3 -> float");
  static_assert(std::is_same<BaseScalar_t<uchar4>, unsigned char>::value, "uchar4 -> uchar");
  static_assert(std::is_same<BaseScalar_t<half4>, __half>::value, "half4 -> __half");
}

namespace {
void expect_extent(const ImageExtent& actual, int x0, int y0, int x1, int y1) {
  EXPECT_EQ(actual.x0, x0);
  EXPECT_EQ(actual.y0, y0);
  EXPECT_EQ(actual.x1, x1);
  EXPECT_EQ(actual.y1, y1);
}

struct Rect {
  int x, y, width, height;
};
} // namespace

TEST(CudaTypes, ExtentOfARectangleIsHalfOpen) {
  const ImageExtent extent = extent_of(Rect{3, 5, 10, 2});
  expect_extent(extent, 3, 5, 13, 7);
  EXPECT_TRUE(extent_contains(extent, 3, 5));
  EXPECT_TRUE(extent_contains(extent, 12, 6));
  EXPECT_FALSE(extent_contains(extent, 13, 6));
  EXPECT_FALSE(extent_contains(extent, 12, 7));
  EXPECT_FALSE(extent_contains(extent, 2, 5));
  EXPECT_FALSE(extent_contains(extent, 3, 4));
}

TEST(CudaTypes, ClippedExtentStaysInsideTheImage) {
  expect_extent(clip_extent(ImageExtent{-4, -2, 80, 50}, 67, 37), 0, 0, 67, 37);
  expect_extent(clip_extent(ImageExtent{5, 3, 40, 30}, 67, 37), 5, 3, 40, 30);
  expect_extent(clip_extent(ImageExtent{60, 30, 90, 60}, 67, 37), 60, 30, 67, 37);
  // One that misses the image, or has no area, comes back empty and contains nothing.
  for (const ImageExtent& outside :
       {ImageExtent{70, 3, 90, 30}, ImageExtent{5, 40, 40, 60}, ImageExtent{-9, -9, 0, 0}, ImageExtent{8, 8, 8, 20}}) {
    const ImageExtent clipped = clip_extent(outside, 67, 37);
    expect_extent(clipped, 0, 0, 0, 0);
    EXPECT_FALSE(extent_contains(clipped, 0, 0));
  }
}

// An extent lies within another when it crosses none of its edges. One with no pixels lies within
// anything, wherever its corners are.
TEST(CudaTypes, ExtentWithinAnotherMayTouchItsEdgesButNotCrossThem) {
  const ImageExtent outer{8, 6, 40, 30};
  EXPECT_TRUE(extent_within(outer, outer));
  EXPECT_TRUE(extent_within(ImageExtent{20, 10, 21, 11}, outer));
  // Each edge in by one, then each edge out by one.
  for (const ImageExtent& smaller :
       {ImageExtent{9, 6, 40, 30}, ImageExtent{8, 7, 40, 30}, ImageExtent{8, 6, 39, 30}, ImageExtent{8, 6, 40, 29}}) {
    EXPECT_TRUE(extent_within(smaller, outer));
  }
  for (const ImageExtent& larger :
       {ImageExtent{7, 6, 40, 30}, ImageExtent{8, 5, 40, 30}, ImageExtent{8, 6, 41, 30}, ImageExtent{8, 6, 40, 31}}) {
    EXPECT_FALSE(extent_within(larger, outer));
  }
  // What clip_extent() returns for a miss, then no width, no height, and each of them inverted;
  // all but the first have their corners outside.
  for (const ImageExtent& empty :
       {ImageExtent{0, 0, 0, 0},
        ImageExtent{50, 10, 50, 20},
        ImageExtent{10, 40, 20, 40},
        ImageExtent{60, 10, 50, 20},
        ImageExtent{10, 45, 20, 40}}) {
    EXPECT_TRUE(extent_within(empty, outer));
    EXPECT_TRUE(extent_within(empty, ImageExtent{0, 0, 0, 0}));
  }
  EXPECT_FALSE(extent_within(ImageExtent{0, 0, 1, 1}, ImageExtent{0, 0, 0, 0}));
  EXPECT_FALSE(extent_within(outer, ImageExtent{0, 0, 0, 0}));
}

// The check a blend makes on every call after the first: each image's extent, clipped to the
// image, against the level-0 extent its pyramid was built for.
TEST(CudaTypes, EveryImageHasToStayWithinItsLatchedExtent) {
  constexpr int width = 67, height = 37;
  const std::array<ImageExtent, 3> latched_from = {{{8, 6, 40, 30}, {-4, -2, 80, 50}, {31, 11, 32, 12}}};
  // Only level 0 is consulted; the level below it is here to be ignored.
  std::array<std::vector<ImageExtent>, 3> latched;
  for (size_t i = 0; i < latched.size(); ++i)
    latched[i] = {clip_extent(latched_from[i], width, height), ImageExtent{0, 0, 0, 0}};
  EXPECT_TRUE(extents_within_latched(latched_from, latched, width, height));

  for (size_t i = 0; i < latched_from.size(); ++i) {
    SCOPED_TRACE(testing::Message() << "image " << i);
    const ImageExtent was = clip_extent(latched_from[i], width, height);
    std::array<ImageExtent, 3> extents = latched_from;
    // A row shorter, and off the image altogether: neither has a pixel the levels were not built
    // for.
    for (const ImageExtent& allowed : {ImageExtent{was.x0, was.y0, was.x1, was.y1 - 1}, ImageExtent{70, 40, 90, 60}}) {
      extents[i] = allowed;
      EXPECT_TRUE(extents_within_latched(extents, latched, width, height));
    }
    // Each edge out by one. An edge the image itself ends at has nowhere to go: the extent is
    // clipped before it is compared.
    const std::array<ImageExtent, 4> grown = {
        {{was.x0 - 1, was.y0, was.x1, was.y1},
         {was.x0, was.y0 - 1, was.x1, was.y1},
         {was.x0, was.y0, was.x1 + 1, was.y1},
         {was.x0, was.y0, was.x1, was.y1 + 1}}};
    const std::array<bool, 4> has_room = {was.x0 > 0, was.y0 > 0, was.x1 < width, was.y1 < height};
    for (size_t edge = 0; edge < grown.size(); ++edge) {
      extents[i] = grown[edge];
      EXPECT_EQ(extents_within_latched(extents, latched, width, height), !has_room[edge]) << "edge " << edge;
    }
  }
}

// A pixel of the next level averages the 2x2 block at twice its coordinates, so the halved extent
// has to be exactly the pixels whose block reaches into the extent.
TEST(CudaTypes, HalvedExtentIsEveryBlockThatTouchesTheExtent) {
  constexpr int width = 13, height = 9;
  for (int x0 = 0; x0 <= width; ++x0) {
    for (int x1 = x0; x1 <= width; ++x1) {
      for (int y0 = 0; y0 <= height; ++y0) {
        for (int y1 = y0; y1 <= height; ++y1) {
          const ImageExtent extent = clip_extent(ImageExtent{x0, y0, x1, y1}, width, height);
          const ImageExtent half = halve_extent(extent);
          for (int y = 0; y < (height + 1) / 2; ++y) {
            for (int x = 0; x < (width + 1) / 2; ++x) {
              bool touches = false;
              for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx)
                  touches = touches || extent_contains(extent, 2 * x + dx, 2 * y + dy);
              ASSERT_EQ(extent_contains(half, x, y), touches)
                  << "extent [" << x0 << ", " << x1 << ") x [" << y0 << ", " << y1 << ") at " << x << ", " << y;
            }
          }
          ASSERT_LE(half.x1, (width + 1) / 2);
          ASSERT_LE(half.y1, (height + 1) / 2);
        }
      }
    }
  }
}
