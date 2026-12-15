#include "canvasManager.h"

#include <algorithm>
#include <cassert>
#include <utility>

namespace hm {
namespace pano {

CanvasManager::CanvasManager(CanvasInfo canvas_info) : canvas_info_(std::move(canvas_info)) {}

cv::Mat CanvasManager::convertMaskMat(const cv::Mat& mask) const {
  assert(mask.cols <= canvas_width() && mask.rows <= canvas_height());
  const int right = std::max(0, canvas_width() - mask.cols);
  const int bottom = std::max(0, canvas_height() - mask.rows);
  if (right == 0 && bottom == 0)
    return mask;
  cv::Mat padded;
  cv::copyMakeBorder(mask, padded, 0, bottom, 0, right, cv::BORDER_REPLICATE);
  return padded;
}

} // namespace pano
} // namespace hm
