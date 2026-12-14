// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_GEOM_SHAPES_HPP_
#define SOMA_GEOM_SHAPES_HPP_

/// \file
/// Models of simple solids, made without a CAD kernel: for tests, for the
/// sphere SOMA's global meshes lie on, and as examples of filling ModelParts.
///
/// ```
///   const soma::geom::Model earth = soma::geom::sphere_model(6.37122e6);
///   const soma::geom::Model can = soma::geom::cylinder_model(1, 2, {.rational = true});
/// ```
///
/// Each is one body, its faces turned outwards (sense +1). With rational set,
/// the curved faces and edges are rational B-splines (quadratic arcs, Piegl
/// and Tiller 7.3) instead of the analytic kinds: the same point sets,
/// parameterised otherwise, so evaluators and projections can be checked
/// against each other.
///
/// ```
///   sphere    1 face (u the longitude, v the latitude), a seam edge used
///             twice and a degenerate edge at each pole
///   box       6 planar faces, 12 line edges, 8 nodes; no pcurves (each
///             face's (u, v) comes from projecting its edges)
///   cylinder  the side (a seam edge used twice, u around, v along the axis
///             z) and two planar caps on the circles at either end
/// ```

#include <array>

#include "soma/core/types.hpp"
#include "soma/geom/model.hpp"

namespace soma::geom {

struct ShapeOptions {
  std::array<Real, 3> center{};  ///< sphere: its centre; cylinder: its base's
  bool rational = false;         ///< curved geometry as rational B-splines
  Real tolerance = 0;            ///< of every node, edge and face
};

/// Throws std::invalid_argument for a radius not positive and finite.
Model sphere_model(Real radius, const ShapeOptions& options = {});

/// The box between lo and hi. Throws std::invalid_argument unless lo < hi
/// in every coordinate.
Model box_model(const std::array<Real, 3>& lo, const std::array<Real, 3>& hi, Real tolerance = 0);

/// A cylinder about z from the base centre up to height. Throws
/// std::invalid_argument for a radius or height not positive and finite.
Model cylinder_model(Real radius, Real height, const ShapeOptions& options = {});

}  // namespace soma::geom

#endif  // SOMA_GEOM_SHAPES_HPP_
