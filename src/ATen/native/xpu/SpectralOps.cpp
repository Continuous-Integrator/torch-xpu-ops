/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#if defined(USE_ONEMKL_XPU)
#include <ATen/native/xpu/mkl/SpectralOps.h>
#else
#include <ATen/native/Resize.h>
#include <ATen/native/SpectralOpsUtils.h>
#include <ATen/ops/_fft_c2c_native.h>
#include <ATen/ops/_fft_c2r_native.h>
#include <ATen/ops/_fft_r2c_native.h>
#endif // USE_ONEMKL_XPU
#include <ATen/native/xpu/sycl/FFTKernelFunctor.h>
#include <c10/util/env.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_map>

namespace at::native {
namespace {

bool to_bool(std::string str) {
  static const std::unordered_map<std::string, bool> bool_map = {
      {"1", true},
      {"0", false},
      {"on", true},
      {"off", false},
      {"true", true},
      {"false", false}};

  std::transform(str.begin(), str.end(), str.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });

  auto it = bool_map.find(str);
  if (it != bool_map.end()) {
    return it->second;
  }
  return false;
}

bool use_sycl_spectral() {
  const bool enabled = [] {
    auto env = c10::utils::get_env("USE_SYCL_SPECTRAL");
    return env.has_value() && to_bool(*env);
  }();
  return enabled;
}

#if !defined(USE_ONEMKL_XPU)
// Without oneMKL, FFT ops fall back to ATen's CPU implementation
// (aten/src/ATen/native/mkl/SpectralOps.cpp), which neither supports
// Half/BFloat16/ComplexHalf nor short-circuits an empty dim list the way the
// XPU-native oneMKL path (mkl/SpectralOps.cpp) does. Reproduce both behaviors
// here: clone on an empty dim list, and otherwise promote low-precision
// inputs to float before crossing to the CPU.

// c2c/c2r historically normalize after the transform result has been cast
// back down to the caller's dtype; see the matching comment in
// mkl/SpectralOps.cpp. Applying the real normalization before the demote
// would normalize at the wider precision instead.
const Tensor& demote_and_normalize(
    Tensor& out,
    ScalarType orig_dtype,
    int64_t normalization,
    IntArrayRef dim) {
  auto norm_sizes = out.sizes();
  out = out.to(orig_dtype);
  return native::xpu::impl::_fft_apply_normalization(
      out, normalization, norm_sizes, dim);
}

Tensor fft_c2c_cpu_fallback(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool forward) {
  if (dim.empty()) {
    return self.clone();
  }
  const auto orig_dtype = self.scalar_type();
  auto promoted = native::xpu::impl::promote_fft_input(self);
  const bool needs_demote = promoted.scalar_type() != orig_dtype;
  auto out = native::_fft_c2c_mkl(
                 promoted.to(Device(at::kCPU)),
                 dim,
                 needs_demote ? static_cast<int64_t>(fft_norm_mode::none)
                              : normalization,
                 forward)
                 .to(Device(at::kXPU));
  if (needs_demote) {
    demote_and_normalize(out, orig_dtype, normalization, dim);
  }
  return out;
}

Tensor fft_c2r_cpu_fallback(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    int64_t last_dim_size) {
  if (dim.empty()) {
    return self.clone();
  }
  const auto orig_dtype = c10::toRealValueType(self.scalar_type());
  auto promoted = native::xpu::impl::promote_fft_input(self);
  const bool needs_demote =
      c10::toRealValueType(promoted.scalar_type()) != orig_dtype;
  auto out = native::_fft_c2r_mkl(
                 promoted.to(Device(at::kCPU)),
                 dim,
                 needs_demote ? static_cast<int64_t>(fft_norm_mode::none)
                              : normalization,
                 last_dim_size)
                 .to(Device(at::kXPU));
  if (needs_demote) {
    demote_and_normalize(out, orig_dtype, normalization, dim);
  }
  return out;
}

Tensor fft_r2c_cpu_fallback(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool onesided) {
  if (dim.empty()) {
    return self.clone();
  }
  const auto orig_dtype = self.scalar_type();
  auto promoted = native::xpu::impl::promote_fft_input(self);
  auto out = native::_fft_r2c_mkl(
                 promoted.to(Device(at::kCPU)), dim, normalization, onesided)
                 .to(Device(at::kXPU));
  // Matches the XPU-native oneMKL path: bfloat16 promotes to float and
  // reports a complex-float result, but half keeps reporting complex-half.
  if (orig_dtype == ScalarType::Half) {
    out = out.to(ScalarType::ComplexHalf);
  }
  return out;
}
#endif // !USE_ONEMKL_XPU

} // anonymous namespace

Tensor _fft_c2c_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool forward) {
  TORCH_CHECK(self.is_complex());

  if (use_sycl_spectral() &&
      native::xpu::_is_fft_size_supported_sycl(self, dim)) {
    return native::xpu::_fft_c2c_sycl(self, dim, normalization, forward);
  }
#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2c_mkl(self, dim, normalization, forward);
#else
  return fft_c2c_cpu_fallback(self, dim, normalization, forward);
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_c2c_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool forward,
    Tensor& out) {
  TORCH_CHECK(self.is_complex());

  if (use_sycl_spectral() &&
      native::xpu::_is_fft_size_supported_sycl(self, dim)) {
    return native::xpu::_fft_c2c_sycl_out(
        self, dim, normalization, forward, out);
  }
#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2c_mkl_out(self, dim, normalization, forward, out);
#else
  auto result = fft_c2c_cpu_fallback(self, dim, normalization, forward);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
#endif // USE_ONEMKL_XPU
}

Tensor _fft_c2r_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    int64_t last_dim_size) {
  TORCH_CHECK(self.is_complex());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2r_mkl(self, dim, normalization, last_dim_size);
#else
  return fft_c2r_cpu_fallback(self, dim, normalization, last_dim_size);
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_c2r_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    int64_t last_dim_size,
    Tensor& out) {
  TORCH_CHECK(self.is_complex());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2r_mkl_out(
      self, dim, normalization, last_dim_size, out);
#else
  auto result = fft_c2r_cpu_fallback(self, dim, normalization, last_dim_size);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
#endif // USE_ONEMKL_XPU
}

Tensor _fft_r2c_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool onesided) {
  TORCH_CHECK(self.is_floating_point());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_r2c_mkl(self, dim, normalization, onesided);
#else
  return fft_r2c_cpu_fallback(self, dim, normalization, onesided);
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_r2c_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool onesided,
    Tensor& out) {
  TORCH_CHECK(self.is_floating_point());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_r2c_mkl_out(self, dim, normalization, onesided, out);
#else
  auto result = fft_r2c_cpu_fallback(self, dim, normalization, onesided);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
#endif // USE_ONEMKL_XPU
}

} // namespace at::native
