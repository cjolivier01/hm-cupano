
load("@rules_cc//cc:defs.bzl", "cc_library")

# The headers of a third-party library are system headers: -isystem, as before
# Bazel 9 made a target's `includes` plain -I.
package(features = ["system_include_paths"])

cc_library(
    name = "yaml-cpp",
    hdrs = glob(["include/yaml-cpp/**/*.h"]),
    srcs = glob(["src/**/*.h", "src/**/*.cpp"]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)
