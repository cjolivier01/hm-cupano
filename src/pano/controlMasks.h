#pragma once

#include <limits>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace hm {
namespace pano {

namespace detail {
inline bool remap_has_coverage(const cv::Mat& columns, const cv::Mat& rows) {
  if (columns.type() != CV_16UC1 || rows.type() != CV_16UC1 || columns.size() != rows.size())
    return false;
  constexpr uint16_t unmapped = std::numeric_limits<uint16_t>::max();
  for (int y = 0; y < columns.rows; ++y) {
    const auto* x_values = columns.ptr<uint16_t>(y);
    const auto* y_values = rows.ptr<uint16_t>(y);
    for (int x = 0; x < columns.cols; ++x) {
      if (x_values[x] != unmapped && y_values[x] != unmapped)
        return true;
    }
  }
  return false;
}

inline bool set_single_camera_seam(
    cv::Mat& seam,
    const std::vector<cv::Mat>& columns,
    const std::vector<cv::Mat>& rows,
    bool inverted = false) {
  if (seam.empty())
    return false;
  double minimum = 0, maximum = 0;
  cv::minMaxLoc(seam, &minimum, &maximum);
  const bool binary_grayscale = !inverted && columns.size() == 2 && minimum == 255;
  if (minimum != maximum || (minimum >= columns.size() && !binary_grayscale))
    return false;
  int owner = -1;
  for (size_t camera = 0; camera < columns.size(); ++camera) {
    if (!remap_has_coverage(columns[camera], rows[camera]))
      continue;
    if (owner >= 0)
      return false;
    owner = static_cast<int>(camera);
  }
  if (owner < 0)
    return false;
  seam.setTo(inverted ? 1 - owner : owner);
  return true;
}
} // namespace detail

/**
 * @brief Structure to store the spatial positions (in some coordinate system) of TIFF images.
 *
 * Typically used to store geospatial X/Y offsets in the case of GeoTIFF files.
 */
struct SpatialTiff {
  /// The X position in pixels (or another unit, depending on context).
  float xpos;
  /// The Y position in pixels (or another unit, depending on context).
  float ypos;
};

/**
 * @brief Holds reference images (like row/col images), a seam mask image, and their positions.
 *
 * The `ControlMasks` struct typically loads TIFF images that describe how to map
 * pixel coordinates (for example, as row/col transformations), plus a seam mask
 * image and position metadata for georeferencing or alignment.
 */
class ControlMasks {
 public:
  ControlMasks() = default;
  ControlMasks(std::string game_dir, int max_output_width = 0);

  /**
   * @brief Loads the required images and position data from a directory.
   *
   * @param game_dir The directory from which to load the images/masks.
   * @return true if all images loaded successfully, false otherwise.
   */
  bool load(std::string game_dir, int max_output_width = 0);

  bool is_valid() const;

  size_t canvas_width() const;

  size_t canvas_height() const;

  bool scale_to_max_output_width(int max_output_width);

  /// Column mapping for image1 (e.g., from row/col transformations).
  cv::Mat img1_col;
  /// Row mapping for image1.
  cv::Mat img1_row;
  /// Column mapping for image2.
  cv::Mat img2_col;
  /// Row mapping for image2.
  cv::Mat img2_row;

  /// A large seam mask that indicates where blending should happen.
  cv::Mat whole_seam_mask_image;
  /**
   * @brief Contains two `SpatialTiff` structures describing the positions of the two images.
   *
   * `positions[0]` corresponds to the first image, and `positions[1]` to the second.
   */
  std::vector<SpatialTiff> positions;
};

} // namespace pano
} // namespace hm
