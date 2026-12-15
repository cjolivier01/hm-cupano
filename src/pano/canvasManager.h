#pragma once

#include <opencv2/core/types.hpp>
#include <opencv2/opencv.hpp>

#include <vector>

namespace hm {
namespace pano {

/**
 * @brief Structure to hold basic canvas information for stitching or blending.
 *
 * This structure keeps track of a canvas size (width and height) and
 * the anchor positions within the canvas where images should be placed.
 */
struct CanvasInfo {
  /// The width of the overall canvas.
  int width{0};
  /// The height of the overall canvas.
  int height{0};
  /**
   * @brief A collection of top-left positions (as `cv::Point`) for placing images.
   *
   * Typically, `positions[0]` is the top-left corner where the first image
   * will be placed, and `positions[1]` is for the second image, etc.
   */
  std::vector<cv::Point> positions;
};

class CanvasManager {
 public:
  explicit CanvasManager(CanvasInfo canvas_info);

  // Replicate the right and bottom edges to cover the canvas.
  cv::Mat convertMaskMat(const cv::Mat& mask) const;

  constexpr int canvas_width() const {
    return canvas_info_.width;
  }
  constexpr int canvas_height() const {
    return canvas_info_.height;
  }
  constexpr const std::vector<cv::Point>& canvas_positions() const {
    return canvas_info_.positions;
  }

 private:
  CanvasInfo canvas_info_;
};

} // namespace pano
} // namespace hm
