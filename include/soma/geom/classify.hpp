// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_GEOM_CLASSIFY_HPP_
#define SOMA_GEOM_CLASSIFY_HPP_

/// \file
/// A mesh tied to a model: each vertex classified on the model entity it
/// lies on (a node, an edge, a face) with its parameters there, each cell of
/// a surface mesh on its face; vertices snapped back onto their entities
/// after refinement or smoothing moves them off:
///
/// ```
///   soma::geom::classify(comm, mesh, model);              // vertices and cells
///   auto fine = soma::refine_quads(comm, mesh, marks);    // cells keep their faces
///   fine.mesh.add_ghosts(comm, {1, 0});
///   soma::geom::complete(comm, fine.mesh, model);         // the new vertices, from their cells
///   soma::geom::DeviceModel<Space> d(model);
///   soma::geom::snap(comm, device_mesh, d);               // onto the model, in a kernel
///   soma::quality_smooth(comm, fine.mesh, {.fixed = soma::geom::fixed_vertices(fine.mesh)});
/// ```
///
/// Fields (each rank's copy of a vertex holds its owner's values):
///
/// ```
///   geom:entity  vertices, i32 x 2  (dimension, index) of the entity; (-1, -1): none
///                                   (the default, so refinement leaves new vertices so)
///   geom:param   vertices, f64 x 2  t on an edge, (u, v) on a face, (0, 0) on a node
///   geom:face    cells (dimension 2), i32 x 1: the face the cell lies on; children
///                                   take their parent's (refinement's default)
/// ```
///
/// classify finds the nearest entity, lowest dimension first: a node within
/// tolerance, else an edge within tolerance, else the nearest face (within
/// max_distance). Seams (an edge a face uses twice, where a periodic surface
/// is cut) are not features: vertices on them are classified on the face. A cell lies on the face its corners' entities have in
/// common, the one nearest its centroid where they share more than one. Each
/// vertex is decided from its coordinates alone, so every rank holding it
/// decides alike.
///
/// complete classifies the vertices refinement made (entity (-1, -1)) from
/// their cells, not their coordinates: a vertex whose cells all lie on one
/// face (and not on the mesh's skin) is on that face; otherwise on the
/// nearest model edge every one of those faces bounds (one of its own
/// face's, on the skin). A new vertex at the midpoint of a chord of a curved
/// model edge is nearer some face than the edge; its cells say where it
/// belongs.
///
/// snap moves classified vertices onto their entities: a node's point; on
/// an edge or a face the nearest point, Newton's method started from the
/// vertex's parameters, which it then updates. It runs in the mesh's memory
/// space, every vertex (ghosts and shared copies too) from its own values, so
/// copies agree.

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <Kokkos_Core.hpp>

#include "soma/core/mesh.hpp"
#include "soma/core/mesh_values.hpp"
#include "soma/geom/eval.hpp"
#include "soma/geom/model.hpp"
#include "soma/geom/model_view.hpp"
#include "soma/parallel/comm.hpp"

namespace soma::geom {

inline constexpr std::string_view entity_field = "geom:entity";
inline constexpr std::string_view param_field = "geom:param";
inline constexpr std::string_view face_field = "geom:face";
/// The mesh value attach() keeps a model in.
inline constexpr std::string_view model_value = "soma:brep";

struct ClassifyOptions {
  /// A vertex this near a node (or, failing that, an edge) is on it; the
  /// entity's own tolerance where larger. 0: 1e-7 times the model's size.
  Real tolerance = 0;
  /// Vertices farther than this from every face stay unclassified.
  Real max_distance = std::numeric_limits<Real>::infinity();
};

/// Owned counts and distances over every rank.
struct ClassifyReport {
  GO on_nodes = 0, on_edges = 0, on_faces = 0, unclassified = 0;
  /// The largest distance from a vertex classified here to its entity.
  Real max_distance = 0;
  /// Cells (dimension 2) whose corners' entities share no face: put on the
  /// face nearest their centroid.
  GO cells_across = 0;
};

/// Collective: classifies every vertex of the mesh, and every cell of a
/// mesh of dimension 2, replacing the fields of an earlier call. Throws
/// std::invalid_argument on every rank if a rank's mesh is of dimension 3,
/// has edits, or the options are negative or not numbers, or if the ranks'
/// models differ (by digest).
ClassifyReport classify(const Comm& comm, HostMesh& mesh, const Model& model, const ClassifyOptions& options = {});

/// Collective: classifies the vertices whose entity is (-1, -1) from their
/// cells' faces (see the file comment) and fills geom:param; the others keep
/// theirs. Throws std::invalid_argument on every rank if a rank's mesh is not
/// of dimension 2, has edits, has no geom:face or geom:entity, or, on more
/// than one rank, has no ghost layer through vertices; or if a cell's face
/// is not one of the model's.
ClassifyReport complete(const Comm& comm, HostMesh& mesh, const Model& model);

struct SnapOptions {
  /// false: evaluate at the parameters held, without Newton (vertices that
  /// did not move since their parameters were found).
  bool project = true;
};

struct SnapReport {
  Real max_move = 0;  ///< the farthest a vertex moved, over every rank
  GO failed = 0;      ///< owned vertices whose projection failed (left where they were)
  GO snapped = 0;     ///< owned vertices classified and placed
};

namespace detail {

/// Snaps vertices [0, n) of a mesh in MemSpace; returns (moved, failed) per
/// vertex: the distance moved, or -1 for a failure. Kernels in MemSpace's
/// default execution space.
template <class MemSpace>
View1<Real, MemSpace> snap_vertices(const ModelView<MemSpace>& g, const CoordView<MemSpace>& x,
                                    const View2<std::int32_t, MemSpace>& entity, const View2<Real, MemSpace>& param,
                                    LO n, bool project) {
  using Exec = typename MemSpace::execution_space;
  View1<Real, MemSpace> moved("soma::geom::snap.moved", static_cast<std::size_t>(n));
  Kokkos::parallel_for(
      "soma::geom::snap", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(const LO v) {
        const std::int32_t d = entity(v, 0), id = entity(v, 1);
        const Vec3 p{x(v, 0), x(v, 1), x(v, 2)};
        Vec3 q = p;
        Real t0 = param(v, 0), t1 = param(v, 1);
        bool ok = true;
        if (d == 0) {
          q = node_point(g, id);
        } else if (d == 1) {
          if (project) {
            const Projection r = project_edge(g, id, p, t0);
            ok = r.status != 2;
            q = r.x;
            t0 = r.t[0];
          } else {
            q = edge_point(g, id, t0).x;
          }
        } else if (d == 2) {
          if (project) {
            const Real guess[2] = {t0, t1};
            const Projection r = project_face(g, id, p, guess);
            ok = r.status != 2;
            q = r.x;
            t0 = r.t[0];
            t1 = r.t[1];
          } else {
            q = face_point(g, id, t0, t1).x;
          }
        } else {
          moved(v) = 0;
          return;
        }
        if (!ok || !(q.x == q.x && q.y == q.y && q.z == q.z)) {
          moved(v) = -1;
          return;
        }
        moved(v) = norm(q - p);
        x(v, 0) = q.x;
        x(v, 1) = q.y;
        x(v, 2) = q.z;
        param(v, 0) = t0;
        param(v, 1) = t1;
      });
  return moved;
}

}  // namespace detail

/// Collective: moves the classified vertices of the mesh onto the model (see
/// the file comment), in MemSpace. `model` must be the model the mesh was
/// classified on. Throws std::invalid_argument on every rank if a rank's
/// mesh has no geom:entity or geom:param.
template <class MemSpace>
SnapReport snap(const Comm& comm, Mesh<MemSpace>& mesh, const DeviceModel<MemSpace>& model,
                const SnapOptions& options = {}) {
  const bool has = mesh.fields().contains(entity_field) && mesh.fields().contains(param_field);
  if (comm.allreduce(has ? 0 : 1, Op::max) != 0) {
    throw std::invalid_argument("soma::geom::snap: a rank's mesh has no geom:entity or geom:param");
  }
  const auto entity = mesh.fields().template get<std::int32_t>(entity_field, 0).view();
  const auto param = mesh.fields().template get<Real>(param_field, 0).view();
  const LO n = mesh.count(0);
  const auto moved = detail::snap_vertices(model.view(), mesh.coords(), entity, param, n, options.project);
  const LO owned = mesh.segment_table(0).owned_end;
  Real most = 0, failed = 0, snapped = 0;
  using Exec = typename MemSpace::execution_space;
  Kokkos::parallel_reduce(
      "soma::geom::snap.report", Kokkos::RangePolicy<Exec>(0, n),
      KOKKOS_LAMBDA(const LO v, Real& m, Real& f, Real& s) {
        const Real d = moved(v);
        if (d > m) m = d;
        if (v < owned) {
          f += d < 0 ? 1 : 0;
          s += d >= 0 && entity(v, 0) >= 0 ? 1 : 0;
        }
      },
      Kokkos::Max<Real>(most), failed, snapped);
  SnapReport r;
  r.max_move = comm.allreduce(most, Op::max);
  r.failed = static_cast<GO>(comm.allreduce(failed, Op::sum));
  r.snapped = static_cast<GO>(comm.allreduce(snapped, Op::sum));
  return r;
}

/// Per vertex lid, 1 for a vertex on a node or an edge (or unclassified),
/// for QualitySmoothOptions::fixed: smoothing in a face's tangent plane
/// would move those off their curves. Throws std::invalid_argument if the
/// mesh has no geom:entity.
std::vector<std::uint8_t> fixed_vertices(const HostMesh& mesh);

/// Keeps the model with the mesh, as the mesh value soma:brep (its bytes):
/// mirrors, merges, migration and SOMA files carry it.
void attach(MeshValues& values, const Model& model);

/// The model attach() kept, if any. Throws as from_bytes throws.
std::optional<Model> attached(const MeshValues& values);

}  // namespace soma::geom

#endif  // SOMA_GEOM_CLASSIFY_HPP_
