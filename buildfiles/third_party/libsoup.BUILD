load("@rules_cc//cc:defs.bzl", "cc_library")

# The headers of an installed library are system headers: -isystem, as before
# Bazel 9 made a target's `includes` plain -I.
package(features = ["system_include_paths"])

config_setting(
    name = "aarch64-linux-gnu",
    constraint_values = ["@platforms//cpu:aarch64"],
)

config_setting(
    name = "x86_64-linux-gnu",
    constraint_values = ["@platforms//cpu:x86_64"],
)

cc_library(
    name = "libsoup",
    hdrs = glob([
        "include/libsoup-2.4/**/*.h",
        "include/nlohmann/**/*.h",
    ], allow_empty = True),
    includes = [
        "include/libsoup-2.4",
        "include/nlohmann",
    ],
    linkopts = select({
        ":aarch64-linux-gnu": ["-L/usr/lib/aarch64-linux-gnu"],
        ":x86_64-linux-gnu": ["-L/usr/lib/x86_64-linux-gnu"],
        "//conditions:default": [],
    }) + [
        "-lsoup-2.4",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@glib",
        "@json_glib",
    ],
)
