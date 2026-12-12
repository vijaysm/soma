// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// soma/geom/egads.hpp without EGADSlite: every call says so.

#include <stdexcept>

#include "soma/geom/egads.hpp"

namespace soma::geom {

namespace {

[[noreturn]] void unavailable() {
  throw std::runtime_error("soma::geom: this SOMA was built without EGADSlite (configure with SOMA_ENABLE_EGADS=ON "
                           "and EGADS_ROOT)");
}

}  // namespace

bool egads_available() noexcept { return false; }

Model egads_model(std::span<const std::byte>) { unavailable(); }

Model load_egads(const Comm&, const std::string&, int) { unavailable(); }

}  // namespace soma::geom
