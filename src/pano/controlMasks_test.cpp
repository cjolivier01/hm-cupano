#include "cupano/pano/canvasManager.h"
#include "cupano/pano/controlMasks.h"
#include "cupano/pano/controlMasks3.h"
#include "cupano/pano/controlMasksN.h"

#include <gtest/gtest.h>
#include <png.h>
#include <tiffio.h>
#include <unistd.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace hm::pano {
namespace {

constexpr uint16_t kUnmapped = 65535;

cv::Mat remap(int rows, int cols, uint16_t base) {
  cv::Mat out(rows, cols, CV_16U);
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      out.at<uint16_t>(y, x) = static_cast<uint16_t>(base + y * cols + x);
    }
  }
  return out;
}

bool write_tiff(const std::filesystem::path& path, uint32_t width, uint32_t height, float xpos, float ypos) {
  TIFF* tif = TIFFOpen(path.c_str(), "w");
  if (!tif) {
    return false;
  }
  TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width);
  TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height);
  TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
  TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
  TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
  TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
  TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
  TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, height);
  TIFFSetField(tif, TIFFTAG_XRESOLUTION, 1.0f);
  TIFFSetField(tif, TIFFTAG_YRESOLUTION, 1.0f);
  TIFFSetField(tif, TIFFTAG_XPOSITION, xpos);
  TIFFSetField(tif, TIFFTAG_YPOSITION, ypos);
  std::vector<uint8_t> row(width, 0);
  bool ok = true;
  for (uint32_t y = 0; y < height; ++y) {
    ok = TIFFWriteScanline(tif, row.data(), y, 0) >= 0 && ok;
  }
  TIFFClose(tif);
  return ok;
}

bool write_bad_tiff(const std::filesystem::path& path, uint32_t width, uint32_t height) {
  TIFF* tif = TIFFOpen(path.c_str(), "w");
  if (!tif) {
    return false;
  }
  TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width);
  TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height);
  TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
  TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
  TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
  TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
  TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
  TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, height);
  std::vector<uint8_t> row(width, 0);
  bool ok = true;
  for (uint32_t y = 0; y < height; ++y) {
    ok = TIFFWriteScanline(tif, row.data(), y, 0) >= 0 && ok;
  }
  TIFFClose(tif);
  return ok;
}

bool write_uint16_tiff_header_only(const std::filesystem::path& path, uint32_t width, uint32_t height) {
  TIFF* tif = TIFFOpen(path.c_str(), "w");
  if (!tif) {
    return false;
  }
  TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width);
  TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height);
  TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
  TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
  TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
  TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
  TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
  TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
  TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, height);
  TIFFClose(tif);
  return true;
}

bool write_control_masks_files(const std::filesystem::path& dir, bool valid_positions) {
  std::filesystem::create_directories(dir);
  const bool positions_ok = valid_positions
      ? (write_tiff(dir / "mapping_0000.tif", 8, 4, 0.0f, 0.0f) &&
         write_tiff(dir / "mapping_0001.tif", 8, 4, 8.0f, 0.0f))
      : (write_bad_tiff(dir / "mapping_0000.tif", 8, 4) && write_bad_tiff(dir / "mapping_0001.tif", 8, 4));
  if (!positions_ok) {
    return false;
  }
  cv::imwrite((dir / "mapping_0000_x.tif").string(), remap(4, 8, 10));
  cv::imwrite((dir / "mapping_0000_y.tif").string(), remap(4, 8, 100));
  cv::imwrite((dir / "mapping_0001_x.tif").string(), remap(4, 8, 200));
  cv::imwrite((dir / "mapping_0001_y.tif").string(), remap(4, 8, 300));
  cv::Mat seam(4, 16, CV_8U, cv::Scalar(0));
  seam.colRange(8, 16).setTo(255);
  return cv::imwrite((dir / "seam_file.png").string(), seam);
}

bool write_indexed_seam(const std::filesystem::path& seam_path, const cv::Mat& labels, int bits = 8) {
  FILE* fp = fopen(seam_path.c_str(), "wb");
  if (!fp) {
    return false;
  }
  png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info_ptr = png_ptr ? png_create_info_struct(png_ptr) : nullptr;
  if (!png_ptr || !info_ptr || setjmp(png_jmpbuf(png_ptr))) {
    if (png_ptr) {
      png_destroy_write_struct(&png_ptr, info_ptr ? &info_ptr : nullptr);
    }
    fclose(fp);
    return false;
  }
  png_init_io(png_ptr, fp);
  png_set_IHDR(
      png_ptr,
      info_ptr,
      labels.cols,
      labels.rows,
      bits,
      PNG_COLOR_TYPE_PALETTE,
      PNG_INTERLACE_NONE,
      PNG_COMPRESSION_TYPE_DEFAULT,
      PNG_FILTER_TYPE_DEFAULT);
  png_color palette[256] = {{0, 0, 0}, {127, 127, 127}, {255, 255, 255}};
  png_set_PLTE(png_ptr, info_ptr, palette, 1 << bits);
  png_write_info(png_ptr, info_ptr);
  if (bits < 8)
    png_set_packing(png_ptr);
  for (int y = 0; y < labels.rows; ++y) {
    png_write_row(png_ptr, labels.ptr<uint8_t>(y));
  }
  png_write_end(png_ptr, info_ptr);
  png_destroy_write_struct(&png_ptr, &info_ptr);
  fclose(fp);
  return true;
}

bool write_control_masks3_files(const std::filesystem::path& dir, std::optional<uint8_t> uniform = std::nullopt) {
  std::filesystem::create_directories(dir);
  if (!write_tiff(dir / "mapping_0000.tif", 8, 4, 0.0f, 0.0f) ||
      !write_tiff(dir / "mapping_0001.tif", 8, 4, 8.0f, 0.0f) ||
      !write_tiff(dir / "mapping_0002.tif", 8, 4, 16.0f, 0.0f)) {
    return false;
  }
  for (int index = 0; index < 3; ++index) {
    if (!cv::imwrite((dir / ("mapping_000" + std::to_string(index) + "_x.tif")).string(), remap(4, 8, 10)) ||
        !cv::imwrite((dir / ("mapping_000" + std::to_string(index) + "_y.tif")).string(), remap(4, 8, 100))) {
      return false;
    }
  }

  cv::Mat labels(4, 24, CV_8UC1);
  for (int x = 0; x < labels.cols; ++x)
    labels.col(x).setTo(uniform.value_or(static_cast<uint8_t>(x / 8)));
  return write_indexed_seam(dir / "seam_file.png", labels);
}

bool write_text_file(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
  return out.good();
}

TEST(ControlMasksTest, ScaleToMaxOutputWidthPreservesUnmappedSentinel) {
  ControlMasks masks;
  masks.img1_col = remap(8, 8, 10);
  masks.img1_row = remap(8, 8, 100);
  masks.img2_col = remap(8, 8, 200);
  masks.img2_row = remap(8, 8, 300);
  masks.img1_col.at<uint16_t>(7, 7) = kUnmapped;
  masks.img1_row.at<uint16_t>(7, 7) = kUnmapped;
  masks.img2_col.at<uint16_t>(7, 7) = kUnmapped;
  masks.img2_row.at<uint16_t>(7, 7) = kUnmapped;
  masks.whole_seam_mask_image = cv::Mat(8, 16, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_image.colRange(8, 16).setTo(1);
  masks.positions = {{0.0f, 0.0f}, {8.0f, 0.0f}};

  masks.scale_to_max_output_width(2);

  EXPECT_EQ(masks.canvas_width(), 2u);
  EXPECT_EQ(masks.canvas_height(), 1u);
  EXPECT_EQ(masks.img1_col.size(), cv::Size(1, 1));
  EXPECT_EQ(masks.img2_col.size(), cv::Size(1, 1));
  EXPECT_EQ(masks.positions[1].xpos, 1.0f);
  EXPECT_EQ(cv::countNonZero(masks.img1_col == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img1_row == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img2_col == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img2_row == kUnmapped), 1);
}

TEST(ControlMasksTest, ScaleToMaxOutputWidthRejectsCollapsedSeamClass) {
  ControlMasks masks;
  masks.img1_col = remap(4, 40, 10);
  masks.img1_row = remap(4, 40, 100);
  masks.img2_col = remap(4, 40, 200);
  masks.img2_row = remap(4, 40, 300);
  masks.whole_seam_mask_image = cv::Mat(4, 80, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_image.colRange(40, 80).setTo(1);
  masks.positions = {{0.0f, 0.0f}, {40.0f, 0.0f}};

  EXPECT_FALSE(masks.scale_to_max_output_width(1));
  EXPECT_FALSE(masks.is_valid());
}

TEST(ControlMasksTest, LoadsSingleContributingCameraAfterCropping) {
  const auto root =
      std::filesystem::temp_directory_path() / ("cupano-single-camera-crop-test-" + std::to_string(::getpid()));
  ASSERT_TRUE(write_control_masks_files(root, true));
  EXPECT_FALSE(ControlMasksN().load(root.string(), 257));
  const cv::Mat uniform(4, 16, CV_8UC1, cv::Scalar(255));
  ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), uniform));
  ControlMasks masks;
  EXPECT_FALSE(masks.load(root.string()));
  const cv::Mat unmapped(4, 8, CV_16UC1, cv::Scalar(std::numeric_limits<uint16_t>::max()));
  for (int missing_camera : {0, 1}) {
    ASSERT_TRUE(write_control_masks_files(root, true));
    for (const char* axis : {"_x.tif", "_y.tif"}) {
      const auto map = root / ("mapping_000" + std::to_string(missing_camera) + axis);
      ASSERT_TRUE(cv::imwrite(map.string(), unmapped));
    }
    cv::Mat nonbinary = uniform.clone();
    nonbinary.col(0).setTo(0);
    nonbinary.col(1).setTo(1);
    ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), nonbinary));
    EXPECT_FALSE(masks.load(root.string()));
    ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), uniform));
    ASSERT_TRUE(masks.load(root.string()));
    EXPECT_EQ(cv::countNonZero(masks.whole_seam_mask_image), missing_camera == 0 ? 0 : 64);
    cv::Mat wide_seam(4, 16, CV_16UC1, cv::Scalar(1));
    wide_seam.col(0).setTo(2);
    wide_seam.col(1).setTo(3);
    ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), wide_seam));
    EXPECT_FALSE(masks.load(root.string()));
    EXPECT_FALSE(ControlMasksN().load(root.string(), 2));
    const cv::Mat invalid_index(4, 16, CV_8UC1, cv::Scalar(255));
    ASSERT_TRUE(write_indexed_seam(root / "seam_file.png", invalid_index));
    EXPECT_FALSE(masks.load(root.string()));
    EXPECT_FALSE(ControlMasksN().load(root.string(), 2));
    const cv::Mat invalid_packed(4, 16, CV_8UC1, cv::Scalar(3));
    ASSERT_TRUE(write_indexed_seam(root / "seam_file.png", invalid_packed, 2));
    EXPECT_FALSE(masks.load(root.string()));
    EXPECT_FALSE(ControlMasksN().load(root.string(), 2));
    const cv::Mat indexed_seam(4, 16, CV_8UC1, cv::Scalar(1));
    ASSERT_TRUE(write_indexed_seam(root / "seam_file.png", indexed_seam, 2));
    ASSERT_TRUE(masks.load(root.string()));
    EXPECT_EQ(cv::countNonZero(masks.whole_seam_mask_image), missing_camera == 0 ? 0 : 64);
    ControlMasksN indexed;
    ASSERT_TRUE(indexed.load(root.string(), 2));
    EXPECT_EQ(indexed.whole_seam_mask_indexed.at<uint8_t>(0, 0), 1 - missing_camera);
    ASSERT_TRUE(indexed.scale_to_max_output_width(8));
    EXPECT_EQ(indexed.whole_seam_mask_indexed.at<uint8_t>(0, 0), 1 - missing_camera);
    ASSERT_TRUE(masks.scale_to_max_output_width(8));
    EXPECT_EQ(
        cv::countNonZero(masks.whole_seam_mask_image), missing_camera == 0 ? 0 : masks.whole_seam_mask_image.total());
  }
  std::filesystem::remove_all(root);
}

TEST(ControlMasks3Test, LoadsSingleContributingCameraAfterCropping) {
  const auto root =
      std::filesystem::temp_directory_path() / ("cupano-single-camera-crop3-test-" + std::to_string(::getpid()));
  ASSERT_TRUE(write_control_masks3_files(root, 0));
  ControlMasks3 masks;
  EXPECT_FALSE(masks.load(root.string()));
  const cv::Mat unmapped(4, 8, CV_16UC1, cv::Scalar(std::numeric_limits<uint16_t>::max()));
  for (int camera : {0, 1}) {
    for (const char* axis : {"_x.tif", "_y.tif"}) {
      const auto map = root / ("mapping_000" + std::to_string(camera) + axis);
      ASSERT_TRUE(cv::imwrite(map.string(), unmapped));
    }
  }
  ASSERT_TRUE(masks.load(root.string()));
  EXPECT_EQ(masks.whole_seam_mask_image.at<uint8_t>(0, 0), 2);
  ASSERT_TRUE(masks.scale_to_max_output_width(12));
  EXPECT_EQ(masks.whole_seam_mask_image.at<uint8_t>(0, 0), 2);
  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, FailedLoadClearsPreviousState) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks-test-" + std::to_string(::getpid()));
  const std::filesystem::path valid = root / "valid";
  const std::filesystem::path invalid = root / "invalid";
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks_files(valid, true));
  ASSERT_TRUE(write_control_masks_files(invalid, false));

  ControlMasks masks;
  EXPECT_TRUE(masks.load(valid.string()));
  EXPECT_TRUE(masks.is_valid());
  EXPECT_FALSE(masks.load(invalid.string()));
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, LoadRejectsCorruptSeamAndMismatchedRemapDimensions) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks-corrupt-test-" + std::to_string(::getpid()));
  const std::filesystem::path corrupt = root / "corrupt";
  const std::filesystem::path mismatch = root / "mismatch";
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks_files(corrupt, true));
  ASSERT_TRUE(write_text_file(corrupt / "seam_file.png", "not a png"));
  EXPECT_FALSE(ControlMasks(corrupt.string()).is_valid());

  ASSERT_TRUE(write_control_masks_files(mismatch, true));
  ASSERT_TRUE(cv::imwrite((mismatch / "mapping_0001_y.tif").string(), remap(400, 400, 300)));
  EXPECT_FALSE(ControlMasks(mismatch.string(), /*max_output_width=*/16).is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, LoadRejectsNonUint16Remaps) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks-u8-remap-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks_files(root, true));
  ASSERT_TRUE(write_bad_tiff(root / "mapping_0000_x.tif", 8, 4));

  ControlMasks masks(root.string());
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, LoadRejectsOversizedRemapHeaderBeforeDecode) {
  const std::filesystem::path root = std::filesystem::temp_directory_path() /
      ("cupano-control-masks-oversized-remap-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks_files(root, true));
  ASSERT_TRUE(write_uint16_tiff_header_only(root / "mapping_0000_x.tif", 65537, 1));

  ControlMasks masks(root.string());
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, LoadAcceptsFractionalPlacementAtCanvasBoundary) {
  const auto root =
      std::filesystem::temp_directory_path() / ("cupano-fractional-canvas-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks_files(root, true));
  ASSERT_TRUE(write_tiff(root / "mapping_0001.tif", 8, 4, std::nextafter(8.0f, 0.0f), 0.0f));

  ControlMasks masks(root.string());
  EXPECT_TRUE(masks.is_valid());
  EXPECT_EQ(masks.canvas_width(), 16u);
  std::filesystem::remove_all(root);
}

TEST(ControlMasks3Test, LoadAcceptsFractionalPlacementAtCanvasBoundary) {
  const auto root =
      std::filesystem::temp_directory_path() / ("cupano-fractional-canvas3-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(write_tiff(root / "mapping_0002.tif", 8, 4, std::nextafter(16.0f, 0.0f), 0.0f));

  ControlMasks3 masks(root.string());
  EXPECT_TRUE(masks.is_valid());
  EXPECT_EQ(masks.canvas_width(), 24u);
  std::filesystem::remove_all(root);
}

TEST(ControlMasksNTest, LoadAcceptsFractionalPlacementAtCanvasBoundary) {
  const auto root =
      std::filesystem::temp_directory_path() / ("cupano-fractional-canvas-n-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(write_tiff(root / "mapping_0002.tif", 8, 4, std::nextafter(16.0f, 0.0f), 0.0f));
  cv::Mat seam(4, 24, CV_8U, cv::Scalar(0));
  seam.colRange(8, 16).setTo(1);
  seam.colRange(16, 24).setTo(2);
  ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), seam));

  ControlMasksN masks(root.string(), 3);
  EXPECT_TRUE(masks.is_valid());
  EXPECT_EQ(masks.canvas_width(), 24u);
  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, LoadAcceptsWideRemapsAndCanvas) {
  const auto root = std::filesystem::temp_directory_path() / ("cupano-wide-canvas-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  for (int index = 0; index < 2; ++index) {
    const auto stem = "mapping_000" + std::to_string(index);
    ASSERT_TRUE(write_tiff(root / (stem + ".tif"), 32769, 1, index * 32767.0f, 0.0f));
    const cv::Mat mapping(1, 32769, CV_16U, cv::Scalar(0));
    ASSERT_TRUE(cv::imwrite((root / (stem + "_x.tif")).string(), mapping));
    ASSERT_TRUE(cv::imwrite((root / (stem + "_y.tif")).string(), mapping));
  }
  cv::Mat seam(1, 65536, CV_8U, cv::Scalar(0));
  seam.colRange(32768, 65536).setTo(255);
  ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), seam));

  ControlMasks masks(root.string());
  EXPECT_TRUE(masks.is_valid());
  EXPECT_EQ(masks.canvas_width(), 65536u);
  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, LoadRejectsPlacementRemapDimensionMismatch) {
  const std::filesystem::path root = std::filesystem::temp_directory_path() /
      ("cupano-control-masks-placement-mismatch-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks_files(root, true));
  ASSERT_TRUE(write_tiff(root / "mapping_0001.tif", 16, 4, 8.0f, 0.0f));

  ControlMasks masks(root.string());
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksNTest, LoadRejectsMismatchedRemapDimensionsBeforeDecode) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks-n-mismatch-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(cv::imwrite((root / "mapping_0002_y.tif").string(), remap(400, 400, 300)));
  cv::Mat seam(4, 24, CV_8U, cv::Scalar(0));
  seam.colRange(8, 16).setTo(1);
  seam.colRange(16, 24).setTo(2);
  ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), seam));

  ControlMasksN masks(root.string(), 3, /*max_output_width=*/24);
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksNTest, LoadRejectsNonUint16Remaps) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks-n-u8-remap-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(write_bad_tiff(root / "mapping_0001_x.tif", 8, 4));
  cv::Mat seam(4, 24, CV_8U, cv::Scalar(0));
  seam.colRange(8, 16).setTo(1);
  seam.colRange(16, 24).setTo(2);
  ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), seam));

  ControlMasksN masks(root.string(), 3);
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksNTest, LoadRejectsPlacementRemapDimensionMismatch) {
  const std::filesystem::path root = std::filesystem::temp_directory_path() /
      ("cupano-control-masks-n-placement-mismatch-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(write_tiff(root / "mapping_0002.tif", 16, 4, 16.0f, 0.0f));
  cv::Mat seam(4, 24, CV_8U, cv::Scalar(0));
  seam.colRange(8, 16).setTo(1);
  seam.colRange(16, 24).setTo(2);
  ASSERT_TRUE(cv::imwrite((root / "seam_file.png").string(), seam));

  ControlMasksN masks(root.string(), 3);
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasksTest, ScaleToMaxOutputWidthPreservesSparseUnmappedSentinel) {
  ControlMasks masks;
  masks.img1_col = remap(32, 32, 10);
  masks.img1_row = remap(32, 32, 100);
  masks.img2_col = remap(32, 32, 200);
  masks.img2_row = remap(32, 32, 300);
  masks.img1_col.at<uint16_t>(0, 0) = kUnmapped;
  masks.img1_row.at<uint16_t>(0, 0) = kUnmapped;
  masks.img2_col.at<uint16_t>(31, 31) = kUnmapped;
  masks.img2_row.at<uint16_t>(31, 31) = kUnmapped;
  masks.whole_seam_mask_image = cv::Mat(32, 64, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_image.colRange(32, 64).setTo(1);
  masks.positions = {{0.0f, 0.0f}, {32.0f, 0.0f}};

  masks.scale_to_max_output_width(2);

  EXPECT_EQ(masks.canvas_width(), 2u);
  EXPECT_EQ(masks.canvas_height(), 1u);
  EXPECT_EQ(cv::countNonZero(masks.img1_col == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img1_row == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img2_col == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img2_row == kUnmapped), 1);
}

TEST(ControlMasksTest, ScaleToMaxOutputWidthKeepsSeamAlignedWithRoundedCanvas) {
  ControlMasks masks;
  masks.img1_col = remap(7, 11, 10);
  masks.img1_row = remap(7, 11, 100);
  masks.img2_col = remap(7, 11, 200);
  masks.img2_row = remap(7, 11, 300);
  masks.whole_seam_mask_image = cv::Mat(7, 17, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_image.colRange(8, 17).setTo(1);
  masks.positions = {{0.0f, 0.0f}, {6.0f, 0.0f}};

  masks.scale_to_max_output_width(10);

  EXPECT_EQ(masks.canvas_width(), 10u);
  EXPECT_EQ(masks.whole_seam_mask_image.size(), cv::Size(10, static_cast<int>(masks.canvas_height())));
  EXPECT_EQ(masks.positions[1].xpos, 3.0f);
  EXPECT_EQ(masks.img1_col.cols, 7);
  EXPECT_EQ(masks.img2_col.cols, 7);
}

TEST(ControlMasksNTest, ScaleToMaxOutputWidthPreservesIndexedSeam) {
  ControlMasksN masks;
  masks.img_col = {remap(4, 8, 10), remap(4, 8, 100), remap(4, 8, 200)};
  masks.img_row = {remap(4, 8, 300), remap(4, 8, 400), remap(4, 8, 500)};
  masks.img_col[2].at<uint16_t>(3, 3) = kUnmapped;
  masks.img_row[2].at<uint16_t>(3, 3) = kUnmapped;
  masks.whole_seam_mask_indexed = cv::Mat(4, 20, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_indexed.colRange(8, 16).setTo(1);
  masks.whole_seam_mask_indexed.colRange(16, 20).setTo(2);
  masks.positions = {{0.0f, 0.0f}, {6.0f, 0.0f}, {12.0f, 0.0f}};

  masks.scale_to_max_output_width(10);

  EXPECT_EQ(masks.canvas_width(), 10u);
  EXPECT_EQ(masks.canvas_height(), 2u);
  EXPECT_EQ(masks.positions[1].xpos, 3.0f);
  EXPECT_EQ(masks.positions[2].xpos, 6.0f);
  EXPECT_EQ(cv::countNonZero(masks.img_col[2] == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img_row[2] == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.whole_seam_mask_indexed == 2), 4);
}

TEST(ControlMasksNTest, ScaleToMaxOutputWidthKeepsIndexedSeamAlignedWithRoundedCanvas) {
  ControlMasksN masks;
  masks.img_col = {remap(7, 11, 10), remap(7, 11, 100), remap(7, 11, 200)};
  masks.img_row = {remap(7, 11, 300), remap(7, 11, 400), remap(7, 11, 500)};
  masks.whole_seam_mask_indexed = cv::Mat(7, 23, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_indexed.colRange(8, 16).setTo(1);
  masks.whole_seam_mask_indexed.colRange(16, 23).setTo(2);
  masks.positions = {{0.0f, 0.0f}, {6.0f, 0.0f}, {12.0f, 0.0f}};

  masks.scale_to_max_output_width(13);

  EXPECT_EQ(masks.canvas_width(), 13u);
  EXPECT_EQ(masks.whole_seam_mask_indexed.size(), cv::Size(13, static_cast<int>(masks.canvas_height())));
  EXPECT_EQ(masks.positions[1].xpos, 3.0f);
  EXPECT_EQ(masks.positions[2].xpos, 6.0f);
}

TEST(ControlMasks3Test, ScaleToMaxOutputWidthPreservesSparseUnmappedSentinel) {
  ControlMasks3 masks;
  masks.img0_col = remap(4, 8, 10);
  masks.img0_row = remap(4, 8, 300);
  masks.img1_col = remap(4, 8, 100);
  masks.img1_row = remap(4, 8, 400);
  masks.img2_col = remap(4, 8, 200);
  masks.img2_row = remap(4, 8, 500);
  masks.img2_col.at<uint16_t>(3, 3) = kUnmapped;
  masks.img2_row.at<uint16_t>(3, 3) = kUnmapped;
  masks.whole_seam_mask_image = cv::Mat(4, 20, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_image.colRange(8, 16).setTo(1);
  masks.whole_seam_mask_image.colRange(16, 20).setTo(2);
  masks.positions = {{0.0f, 0.0f}, {6.0f, 0.0f}, {12.0f, 0.0f}};

  ASSERT_TRUE(masks.scale_to_max_output_width(10));

  EXPECT_EQ(masks.canvas_width(), 10u);
  EXPECT_EQ(masks.canvas_height(), 2u);
  EXPECT_EQ(masks.positions[1].xpos, 3.0f);
  EXPECT_EQ(masks.positions[2].xpos, 6.0f);
  EXPECT_EQ(cv::countNonZero(masks.img2_col == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.img2_row == kUnmapped), 1);
  EXPECT_EQ(cv::countNonZero(masks.whole_seam_mask_image == 2), 4);
}

TEST(ControlMasks3Test, ScaleToMaxOutputWidthKeepsIndexedSeamAlignedWithRoundedCanvas) {
  ControlMasks3 masks;
  masks.img0_col = remap(7, 11, 10);
  masks.img0_row = remap(7, 11, 300);
  masks.img1_col = remap(7, 11, 100);
  masks.img1_row = remap(7, 11, 400);
  masks.img2_col = remap(7, 11, 200);
  masks.img2_row = remap(7, 11, 500);
  masks.whole_seam_mask_image = cv::Mat(7, 23, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_image.colRange(8, 16).setTo(1);
  masks.whole_seam_mask_image.colRange(16, 23).setTo(2);
  masks.positions = {{0.0f, 0.0f}, {6.0f, 0.0f}, {12.0f, 0.0f}};

  ASSERT_TRUE(masks.scale_to_max_output_width(13));

  EXPECT_EQ(masks.canvas_width(), 13u);
  EXPECT_EQ(masks.whole_seam_mask_image.size(), cv::Size(13, static_cast<int>(masks.canvas_height())));
  EXPECT_EQ(masks.positions[1].xpos, 3.0f);
  EXPECT_EQ(masks.positions[2].xpos, 6.0f);
}

TEST(ControlMasksNTest, ScaleToMaxOutputWidthRejectsCollapsedSeamClass) {
  ControlMasksN masks;
  masks.img_col = {remap(4, 40, 10), remap(4, 40, 100), remap(4, 40, 200)};
  masks.img_row = {remap(4, 40, 300), remap(4, 40, 400), remap(4, 40, 500)};
  masks.whole_seam_mask_indexed = cv::Mat(4, 120, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_indexed.colRange(40, 80).setTo(1);
  masks.whole_seam_mask_indexed.colRange(80, 120).setTo(2);
  masks.positions = {{0.0f, 0.0f}, {40.0f, 0.0f}, {80.0f, 0.0f}};

  EXPECT_FALSE(masks.scale_to_max_output_width(2));
  EXPECT_FALSE(masks.is_valid());
}

TEST(ControlMasks3Test, ScaleToMaxOutputWidthRejectsCollapsedSeamClass) {
  ControlMasks3 masks;
  masks.img0_col = remap(4, 40, 10);
  masks.img0_row = remap(4, 40, 300);
  masks.img1_col = remap(4, 40, 100);
  masks.img1_row = remap(4, 40, 400);
  masks.img2_col = remap(4, 40, 200);
  masks.img2_row = remap(4, 40, 500);
  masks.whole_seam_mask_image = cv::Mat(4, 120, CV_8U, cv::Scalar(0));
  masks.whole_seam_mask_image.colRange(40, 80).setTo(1);
  masks.whole_seam_mask_image.colRange(80, 120).setTo(2);
  masks.positions = {{0.0f, 0.0f}, {40.0f, 0.0f}, {80.0f, 0.0f}};

  EXPECT_FALSE(masks.scale_to_max_output_width(2));
  EXPECT_FALSE(masks.is_valid());
}

TEST(ControlMasks3Test, LoadRejectsCorruptSeam) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks3-corrupt-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(write_text_file(root / "seam_file.png", "not a png"));

  ControlMasks3 masks(root.string());
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasks3Test, LoadAcceptsUnderCapAndRejectsNativeCanvasOverCap) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks3-cap-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));

  ControlMasks3 masks;
  EXPECT_TRUE(masks.load(root.string(), /*max_output_width=*/24));
  EXPECT_TRUE(masks.is_valid());
  EXPECT_EQ(masks.canvas_width(), 24u);

  EXPECT_FALSE(masks.load(root.string(), /*max_output_width=*/23));
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasks3Test, LoadRejectsMismatchedRemapDimensionsBeforeDecode) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks3-mismatch-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(cv::imwrite((root / "mapping_0002_y.tif").string(), remap(400, 400, 300)));
  ASSERT_TRUE(write_text_file(root / "seam_file.png", "not needed"));

  ControlMasks3 masks(root.string(), /*max_output_width=*/24);
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasks3Test, LoadRejectsNonUint16Remaps) {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / ("cupano-control-masks3-u8-remap-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(write_bad_tiff(root / "mapping_0002_x.tif", 8, 4));
  ASSERT_TRUE(write_text_file(root / "seam_file.png", "not needed"));

  ControlMasks3 masks(root.string());
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(ControlMasks3Test, LoadRejectsPlacementRemapDimensionMismatch) {
  const std::filesystem::path root = std::filesystem::temp_directory_path() /
      ("cupano-control-masks3-placement-mismatch-test-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  ASSERT_TRUE(write_control_masks3_files(root));
  ASSERT_TRUE(write_tiff(root / "mapping_0002.tif", 16, 4, 16.0f, 0.0f));
  ASSERT_TRUE(write_text_file(root / "seam_file.png", "not needed"));

  ControlMasks3 masks(root.string());
  EXPECT_FALSE(masks.is_valid());

  std::filesystem::remove_all(root);
}

TEST(CanvasManagerTest, MinimizeBlendClampsPaddingToScaledCanvas) {
  CanvasInfo canvas_info;
  canvas_info.width = 10;
  canvas_info.height = 4;
  canvas_info.positions = {{0, 0}, {3, 0}};
  CanvasManager manager(canvas_info, true);
  manager._remapper_1.width = 8;
  manager._remapper_1.height = 4;

  manager.updateMinimizeBlend(cv::Size(8, 4), cv::Size(7, 4));

  EXPECT_EQ(manager.overlap_padding(), 2);
  EXPECT_EQ(manager.remapped_image_roi_blend_1.x, 1);
  EXPECT_EQ(manager.remapped_image_roi_blend_1.width, 7);
  EXPECT_EQ(manager.remapped_image_roi_blend_2.width, 7);
}

TEST(CanvasManagerTest, MinimizeBlendFallsBackForReversedLayout) {
  CanvasInfo canvas_info;
  canvas_info.width = 12;
  canvas_info.height = 4;
  canvas_info.positions = {{4, 0}, {0, 0}};
  CanvasManager manager(canvas_info, true);
  manager._remapper_1.width = 8;
  manager._remapper_1.height = 4;

  manager.updateMinimizeBlend(cv::Size(8, 4), cv::Size(8, 4));

  EXPECT_FALSE(manager.minimize_blend());
  const cv::Mat mask(4, 12, CV_8U, cv::Scalar(0));
  EXPECT_EQ(manager.convertMaskMat(mask).size(), mask.size());
}

} // namespace
} // namespace hm::pano
