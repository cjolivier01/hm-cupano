SHELL := /bin/bash

TOPDIR := $(shell pwd)

UNAME_M := $(shell uname -m)
BAZEL_CPU_DEFAULT := $(if $(filter x86_64,$(UNAME_M)),k8,$(UNAME_M))
BAZEL_CPU ?= $(BAZEL_CPU_DEFAULT)

BAZELISK ?= bazelisk
BAZEL_TARGETS ?= //...
BAZEL_ARGS ?=

PYTHON ?= python3
BENCHMARK_SIZES ?= 512x256 1024x512 2048x1024
BENCHMARK_LEVELS ?= 0 1 6
BENCHMARK_CONFIGS ?= 2x 3x nx
BENCHMARK_N_IMAGES ?= 2 3 4
BENCHMARK_ITERATIONS ?= 100
BENCHMARK_WARMUP ?= 10
BENCHMARK_OUTPUT_JSON ?=
BENCHMARK_ARGS ?=

define run_default_build
source "$(TOPDIR)/toolchain_env.sh"; \
if ensure_cuda_env >/dev/null 2>&1; then \
	ensure_rocm_env >/dev/null 2>&1 || true; \
	ensure_cuda_bazel_archs; \
	exec $(BAZELISK) build --config=$(1) --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=cuda --cuda_archs=$${CUDA_BAZEL_ARCHS} $(BAZEL_ARGS) $(BAZEL_TARGETS); \
elif ensure_rocm_env >/dev/null 2>&1; then \
	ensure_cuda_env >/dev/null 2>&1 || true; \
	exec $(BAZELISK) build --config=$(1) --config=rocm --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=rocm $(BAZEL_ARGS) $(BAZEL_TARGETS); \
elif ensure_vulkan_env >/dev/null 2>&1; then \
	exec $(BAZELISK) build --config=$(1) --config=vulkan --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=vulkan $(BAZEL_ARGS) $(BAZEL_TARGETS); \
else \
	printf 'No CUDA, ROCm, or Vulkan toolkit detected.\n' >&2; \
	exit 1; \
fi
endef

define run_default_test
source "$(TOPDIR)/toolchain_env.sh"; \
if ensure_cuda_env >/dev/null 2>&1; then \
	ensure_rocm_env >/dev/null 2>&1 || true; \
	ensure_cuda_bazel_archs; \
	exec $(BAZELISK) test --config=$(1) --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=cuda --cuda_archs=$${CUDA_BAZEL_ARCHS} $(BAZEL_ARGS) $(BAZEL_TARGETS); \
elif ensure_rocm_env >/dev/null 2>&1; then \
	ensure_cuda_env >/dev/null 2>&1 || true; \
	exec $(BAZELISK) test --config=$(1) --config=rocm --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=rocm $(BAZEL_ARGS) $(BAZEL_TARGETS); \
elif ensure_vulkan_env >/dev/null 2>&1; then \
	exec $(BAZELISK) test --config=$(1) --config=vulkan --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=vulkan $(BAZEL_ARGS) $(BAZEL_TARGETS); \
else \
	printf 'No CUDA, ROCm, or Vulkan toolkit detected.\n' >&2; \
	exit 1; \
fi
endef

define run_pano_benchmark
$(PYTHON) "$(TOPDIR)/scripts/benchmark_pano.py" \
	--sizes $(1) \
	--levels $(BENCHMARK_LEVELS) \
	--configs $(BENCHMARK_CONFIGS) \
	--n-images $(BENCHMARK_N_IMAGES) \
	--iterations $(BENCHMARK_ITERATIONS) \
	--warmup $(BENCHMARK_WARMUP) \
	$(if $(BENCHMARK_OUTPUT_JSON),--output-json "$(BENCHMARK_OUTPUT_JSON)") \
	$(BENCHMARK_ARGS)
endef

all: print_targets

.PHONY: all print_targets perf debug bld cuda rocm vulkan test test-cuda test-rocm test-vulkan clean distclean expunge
.PHONY: benchmark benchmark-2x benchmark-3x benchmark-nx benchmark-4k benchmark-8k

perf:
	@$(call run_default_build,opt)

debug:
	@$(call run_default_build,debug)

bld: debug

cuda:
	@source "$(TOPDIR)/toolchain_env.sh"; ensure_cuda_env; ensure_rocm_env || true; ensure_cuda_bazel_archs; exec $(BAZELISK) build --config=opt --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=cuda --cuda_archs=$${CUDA_BAZEL_ARCHS} $(BAZEL_ARGS) $(BAZEL_TARGETS)

rocm:
	@source "$(TOPDIR)/toolchain_env.sh"; ensure_cuda_env || true; ensure_rocm_env; exec $(BAZELISK) build --config=opt --config=rocm --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=rocm $(BAZEL_ARGS) $(BAZEL_TARGETS)

vulkan:
	@source "$(TOPDIR)/toolchain_env.sh"; ensure_cuda_env || true; ensure_rocm_env || true; ensure_vulkan_env; exec $(BAZELISK) build --config=opt --config=vulkan --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=vulkan $(BAZEL_ARGS) $(BAZEL_TARGETS)

test:
	@$(call run_default_test,opt)

test-cuda:
	@source "$(TOPDIR)/toolchain_env.sh"; ensure_cuda_env; ensure_rocm_env || true; ensure_cuda_bazel_archs; exec $(BAZELISK) test --config=opt --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=cuda --cuda_archs=$${CUDA_BAZEL_ARCHS} $(BAZEL_ARGS) $(BAZEL_TARGETS)

test-rocm:
	@source "$(TOPDIR)/toolchain_env.sh"; ensure_cuda_env || true; ensure_rocm_env; exec $(BAZELISK) test --config=opt --config=rocm --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=rocm $(BAZEL_ARGS) $(BAZEL_TARGETS)

test-vulkan:
	@source "$(TOPDIR)/toolchain_env.sh"; ensure_cuda_env || true; ensure_rocm_env || true; ensure_vulkan_env; exec $(BAZELISK) test --config=opt --config=vulkan --cpu=$(BAZEL_CPU) --repo_env=GPU_BACKEND=vulkan $(BAZEL_ARGS) $(BAZEL_TARGETS)

benchmark benchmark-2x benchmark-3x benchmark-nx benchmark-4k benchmark-8k: \
	BAZEL_TARGETS = //tests:test_cuda_blend //tests:test_cuda_blend3 //tests:test_cuda_blend_n
benchmark benchmark-2x benchmark-3x benchmark-nx benchmark-4k benchmark-8k: perf

benchmark-2x: BENCHMARK_CONFIGS = 2x
benchmark-3x: BENCHMARK_CONFIGS = 3x
benchmark-nx: BENCHMARK_CONFIGS = nx

benchmark:
	@$(call run_pano_benchmark,$(BENCHMARK_SIZES))

benchmark-2x benchmark-3x benchmark-nx:
	@$(call run_pano_benchmark,$(BENCHMARK_SIZES))

benchmark-4k:
	@$(call run_pano_benchmark,3840x2160)

benchmark-8k:
	@$(call run_pano_benchmark,7680x4320)

clean:
	$(BAZELISK) clean

distclean expunge:
	$(BAZELISK) clean --expunge

print_targets:
	@printf '%s\n' \
		"Available make targets (run 'make <target>'):" \
		'' \
		'Build Outputs' \
		'-------------' \
		'all          Show this help text (same as print_targets).' \
		'perf         Build with the preferred installed backend (CUDA first, then ROCm).' \
		'cuda         Build with the CUDA backend.' \
		'rocm         Build with the HIP/ROCm backend.' \
		'vulkan      Build with the Vulkan backend.' \
		'debug        Debug build with the preferred installed backend.' \
		'bld          Alias for debug (matches legacy workflow).' \
		'' \
		'Developer Workflow' \
		'------------------' \
		'test         Run tests with the preferred installed backend.' \
		'test-cuda    Run tests with the CUDA backend.' \
		'test-rocm    Run tests with the HIP/ROCm backend.' \
		'test-vulkan Run tests with the Vulkan backend.' \
		'' \
		'Benchmarks' \
		'----------' \
		'benchmark    Run 2x, 3x, and Nx (N=2,3,4) C++/Python benchmarks.' \
		'benchmark-2x Run the standard sweep for two cameras.' \
		'benchmark-3x Run the standard sweep for three cameras.' \
		'benchmark-nx Run the standard N-camera sweep (N=2,3,4).' \
		'benchmark-4k Run all camera configurations with 3840x2160 inputs.' \
		'benchmark-8k Run all camera configurations with 7680x4320 inputs.' \
		'' \
		'Maintenance & Cleanup' \
		'---------------------' \
		'clean        bazel clean to drop cached outputs.' \
		'distclean    bazel clean --expunge (also aliased as expunge) for a fully fresh Bazel state.' \
		'expunge      Same as distclean; provided for convenience.' \
		'' \
		'Meta' \
		'----' \
		'print_targets  Shows this help text.' \
		'' \
		'Variables' \
		'---------' \
		'BAZEL_CPU     Override auto-detected CPU ("k8" on x86_64; otherwise uname -m).' \
		'BAZEL_TARGETS Override default build/test target set (default: //...).' \
		'BAZEL_ARGS    Extra flags passed through to bazelisk (e.g. BAZEL_ARGS=--test_output=errors).' \
		'CUDA_BAZEL_ARCHS Override detected rules_cuda arch list (e.g. sm_70;sm_80).' \
		'PYTHON        Python interpreter for benchmark targets (default: python3).' \
		'BENCHMARK_SIZES Override benchmark input sizes (default: 512x256 1024x512 2048x1024).' \
		'BENCHMARK_LEVELS Override blend levels (default: 0 1 6).' \
		'BENCHMARK_CONFIGS Override camera configurations (default: 2x 3x nx).' \
		'BENCHMARK_N_IMAGES Override N-camera counts (default: 2 3 4).' \
		'BENCHMARK_ITERATIONS Override Python iterations per point (default: 100).' \
		'BENCHMARK_WARMUP Override Python warm-up iterations per point (default: 10).' \
		'BENCHMARK_OUTPUT_JSON Write benchmark results to this JSON file when set.' \
		'BENCHMARK_ARGS Extra arguments passed to scripts/benchmark_pano.py.'
