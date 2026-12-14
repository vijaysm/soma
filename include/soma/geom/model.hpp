// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_GEOM_MODEL_HPP_
#define SOMA_GEOM_MODEL_HPP_

/// \file
/// A boundary representation (B-rep) of solid or sheet geometry, held as flat
/// arrays so that every rank can hold a copy and a device can evaluate it:
///
/// ```
///   soma::geom::Model m = soma::geom::load_egads(comm, "wing.egads");  // or a shape
///   soma::geom::DeviceModel<Space> d(m);   // the same arrays in Space
///   auto p = soma::geom::face_point(d.view(), f, u, v);  // in a kernel
/// ```
///
/// Topology: nodes (points), edges (a curve between one or two nodes, over a
/// parameter range; degenerate edges, collapsed to a node, have no curve),
/// faces (a surface trimmed by loops of edge uses) and bodies (lists of
/// faces). Each loop entry ("use") names an edge, its sense in the loop and,
/// optionally, the pcurve: the edge as a curve in the face's (u, v).
///
/// Geometry: a table of curves (3D), pcurves (2D) and surfaces. Each record
/// has a kind, its space dimension, a parameter range and periodic flags, an
/// optional reference (another record it is built on) and its integers and
/// reals. The layouts are EGADS's, so that its geometry crosses over word for
/// word, and SOMA's evaluators (soma/geom/eval.hpp) follow its
/// parameterisations:
///
/// ```
///   kind          ints                                reals
///   line          -                                   p (dim), d (dim): p + t d
///   circle        -                                   c, x, y (dim each), r: c + r (cos t x + sin t y)
///   ellipse       -                                   c, x, y, a, b: c + a cos t x + b sin t y
///   parabola      -                                   c, x, y, f: c + t^2 / (4 f) x + t y
///   hyperbola     -                                   c, x, y, a, b: c + a cosh t x + b sinh t y
///   bspline_curve flag, degree, ncp, nknots           knots, points (dim each), weights if flag & 2
///   offset_curve  -   (ref: the curve)                3D: d (3), s: c + s (c' x d) / |c' x d|
///                                                     2D: s: c + s (c'_y, -c'_x) / |c'|
///   plane         -                                   o, x, y: o + u x + v y
///   sphere        -                                   c, x, y, r: c + r cos v (cos u x + sin u y) + r sin v z,
///                                                     z = x X y / |x X y| (negated, with r, for r < 0)
///   cylinder      -                                   c, x, y, z, r: c + r (cos u x + sin u y) + v z
///   cone          -                                   c, x, y, z, a, r: c + (r + v sin a)(cos u x + sin u y)
///                                                     + v cos a z
///   torus         -                                   c, x, y, z, R, r: c + (R + r cos v)(cos u x + sin u y)
///                                                     + r sin v z
///   revolution    -   (ref: the curve)                o, a: the curve at v turned by u about the axis
///                                                     through o along a (Rodrigues)
///   extrusion     -   (ref: the curve)                d: the curve at u plus v d
///   bspline_surface flag, du, nu, nku, dv, nv, nkv    u knots, v knots, points (u fastest), weights
///   offset_surface -  (ref: the surface)              s: S + s (S_u x S_v) / |S_u x S_v|
/// ```
///
/// A Model is checked when it is made (indices in range, sizes, degrees up to
/// max_degree, knots that do not fall) and derives what evaluation needs:
/// the trimming loops of each face as polygons in (u, v), the edges at each
/// node, the faces on each edge, which edges are seams and a box about every
/// node, edge and face.
/// Bytes (to_bytes, from_bytes) hold the parts alone; the derived arrays are
/// made again, the same, where they are read.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "soma/core/types.hpp"
#include "soma/parallel/comm.hpp"

namespace soma::geom {

/// The highest B-spline degree evaluators take (fixed-size work arrays on a device).
inline constexpr int max_degree = 15;

/// Points in each trimming polygon per edge use (one pcurve sampled evenly).
inline constexpr int trim_samples = 48;

enum class Kind : std::uint8_t {
  line = 0,
  circle = 1,
  ellipse = 2,
  parabola = 3,
  hyperbola = 4,
  bspline_curve = 5,
  offset_curve = 6,
  plane = 16,
  sphere = 17,
  cylinder = 18,
  cone = 19,
  torus = 20,
  revolution = 21,
  extrusion = 22,
  bspline_surface = 23,
  offset_surface = 24,
};

/// A surface kind (2 parameters) rather than a curve kind (1).
constexpr bool is_surface(Kind k) noexcept { return static_cast<std::uint8_t>(k) >= 16; }

/// B-spline flag bit: weights follow the points.
inline constexpr std::int32_t rational_flag = 2;

enum class EdgeType : std::uint8_t {
  two_nodes = 0,   ///< an open curve between two nodes
  one_node = 1,    ///< a closed curve, both ends at one node
  degenerate = 2,  ///< collapsed to a node (a pole); no curve
};

enum class BodyType : std::uint8_t { solid = 0, sheet = 1, wire = 2 };

/// The parts of a model: what a builder or an importer fills in, what bytes
/// hold. Indices are from 0; ranges are [first, last) through offsets.
struct ModelParts {
  /// Geometry records: the kind of each, and the rest below record by record.
  std::vector<Kind> geom_kind;
  std::vector<std::uint8_t> geom_dim;       ///< 2 (pcurve) or 3
  std::vector<std::int32_t> geom_ref;       ///< the record it is built on, or -1
  std::vector<Real> geom_range;             ///< 4 per record: t0 t1 (curves), u0 u1 v0 v1 (surfaces)
  std::vector<std::uint8_t> geom_periodic;  ///< bit 1: in t or u, bit 2: in v
  std::vector<std::int32_t> int_offsets{0}; ///< records + 1
  std::vector<std::int32_t> ints;
  std::vector<std::int32_t> real_offsets{0};  ///< records + 1
  std::vector<Real> reals;

  /// Nodes: three coordinates each.
  std::vector<Real> node_xyz;
  std::vector<Real> node_tol;

  /// Edges: the 3D curve record of each; -1 when degenerate.
  std::vector<std::int32_t> edge_curve;
  std::vector<EdgeType> edge_type;
  std::vector<std::int32_t> edge_nodes;  ///< 2 per edge, at t0 and t1 (the same node twice when closed)
  std::vector<Real> edge_range;          ///< 2 per edge: t0 < t1
  std::vector<Real> edge_tol;

  /// Faces (then their loops, then the edge uses of the loops): the surface record of each.
  std::vector<std::int32_t> face_surface;
  std::vector<std::int8_t> face_sense;     ///< +1: the face's normal is S_u x S_v; -1: its opposite
  std::vector<Real> face_range;            ///< 4 per face: u0 u1 v0 v1 of its trimmed region
  std::vector<Real> face_tol;
  std::vector<std::int32_t> face_loop_offsets{0};  ///< faces + 1
  std::vector<std::int8_t> loop_outer;              ///< +1 outer, -1 inner
  std::vector<std::int32_t> loop_use_offsets{0};    ///< loops + 1
  std::vector<std::int32_t> use_edge;
  std::vector<std::int8_t> use_sense;    ///< +1: along the edge's t
  std::vector<std::int32_t> use_pcurve;  ///< a 2D record, or -1: (u, v) by projecting the edge

  /// Bodies: the type of each.
  std::vector<BodyType> body_type;
  std::vector<std::int32_t> body_face_offsets{0};  ///< bodies + 1
  std::vector<std::int32_t> body_faces;

  /// Appends a geometry record; returns its index.
  std::int32_t add_geometry(Kind kind, int dim, std::span<const std::int32_t> ints, std::span<const Real> reals,
                            const std::array<Real, 4>& range, std::uint8_t periodic, std::int32_t ref = -1);
  std::int32_t add_node(const std::array<Real, 3>& xyz, Real tol = 0);
  /// t0 < t1; n0 the node at t0, n1 at t1. curve -1 makes the edge degenerate.
  std::int32_t add_edge(std::int32_t curve, std::int32_t n0, std::int32_t n1, Real t0, Real t1, Real tol = 0);
  /// One loop: the edges with their senses and pcurves (-1 for none).
  struct Use {
    std::int32_t edge = -1;
    std::int8_t sense = 1;
    std::int32_t pcurve = -1;
  };
  /// The first loop is the outer one; its (u, v) range is the face's.
  std::int32_t add_face(std::int32_t surface, int sense, const std::array<Real, 4>& uv_range,
                        const std::vector<std::vector<Use>>& loops, Real tol = 0);
  std::int32_t add_body(BodyType type, std::span<const std::int32_t> faces);
};

/// Derived arrays (see the file comment); made by Model, never by hand.
struct ModelDerived {
  std::vector<std::int32_t> loop_poly_offsets{0};  ///< loops + 1, in points
  std::vector<Real> loop_poly;                      ///< 2 per point: (u, v) around each loop
  std::vector<std::int32_t> node_edge_offsets{0};
  std::vector<std::int32_t> node_edges;
  std::vector<std::int32_t> edge_face_offsets{0};
  std::vector<std::int32_t> edge_faces;
  /// Per edge, 1 for a seam: an edge one face uses twice (a periodic
  /// surface's cut). Not a feature: vertices on it are the face's.
  std::vector<std::uint8_t> edge_seam;
  std::vector<Real> node_box;  ///< 6 per node: lo xyz, hi xyz
  std::vector<Real> edge_box;
  std::vector<Real> face_box;
  std::array<Real, 6> box{};   ///< about everything
};

/// The model: parts, checked, and what is derived from them. Immutable.
class Model {
 public:
  Model() = default;
  /// Checks the parts and derives the rest. Throws std::invalid_argument
  /// naming the first problem found.
  explicit Model(ModelParts parts);

  const ModelParts& parts() const noexcept { return parts_; }
  const ModelDerived& derived() const noexcept { return derived_; }

  std::int32_t num_geometry() const noexcept { return static_cast<std::int32_t>(parts_.geom_kind.size()); }
  std::int32_t num_nodes() const noexcept { return static_cast<std::int32_t>(parts_.node_tol.size()); }
  std::int32_t num_edges() const noexcept { return static_cast<std::int32_t>(parts_.edge_curve.size()); }
  std::int32_t num_faces() const noexcept { return static_cast<std::int32_t>(parts_.face_surface.size()); }
  std::int32_t num_loops() const noexcept { return static_cast<std::int32_t>(parts_.loop_outer.size()); }
  std::int32_t num_bodies() const noexcept { return static_cast<std::int32_t>(parts_.body_type.size()); }
  /// Entities of dimension d (0 nodes, 1 edges, 2 faces, 3 bodies).
  std::int32_t count(int d) const;
  /// The length of the diagonal of the box about the model.
  Real size() const noexcept;

 private:
  ModelParts parts_;
  ModelDerived derived_;
};

/// The model's parts as bytes: a header (magic, version), then each array.
/// Native byte order: read them on machines of the same order.
std::vector<std::byte> to_bytes(const Model& model);

/// Throws std::invalid_argument for bytes that are not a model of this version,
/// or whose parts Model refuses.
Model from_bytes(std::span<const std::byte> bytes);

/// 64-bit FNV-1a of to_bytes(model): equal on every rank holding the same model.
std::uint64_t digest(const Model& model);

/// Collective: the model of rank `root` on every rank, through one broadcast
/// of its bytes. Other ranks' `model` is ignored.
Model replicate(const Comm& comm, const Model& model, int root = 0);

}  // namespace soma::geom

#endif  // SOMA_GEOM_MODEL_HPP_
