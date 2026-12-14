// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#include "soma/geom/classify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "soma/algorithms/laplacian.hpp"
#include "soma/algorithms/vertex_graph.hpp"
#include "soma/parallel/halo_exchange.hpp"

namespace soma::geom {

namespace {

using Host = Kokkos::HostSpace;
using HostExec = Kokkos::DefaultHostExecutionSpace;

constexpr Real kInf = std::numeric_limits<Real>::infinity();

// The nearest entity to p, lowest dimension first (see classify.hpp).
struct Found {
  std::int32_t dim = -1, id = -1;
  Real t[2] = {0, 0};
  Real dist = kInf;
};

Found nearest(const ModelView<Host>& g, const Vec3& p, Real tol, Real max_distance) {
  Found out;
  // Nodes.
  for (std::int32_t n = 0; n < g.num_nodes; ++n) {
    const Real allowed = std::max(tol, g.node_tol(n));
    if (detail::box_distance(&g.node_box(6 * n), p) > allowed) continue;
    const Real d = norm(node_point(g, n) - p);
    if (d <= allowed && d < out.dist) out = {0, n, {0, 0}, d};
  }
  if (out.dim == 0) return out;
  // Edges.
  for (std::int32_t e = 0; e < g.num_edges; ++e) {
    if (g.edge_curve(e) < 0 || g.edge_seam(e) != 0) continue;
    const Real allowed = std::max(tol, g.edge_tol(e));
    if (detail::box_distance(&g.edge_box(6 * e), p) > std::min(allowed, out.dist)) continue;
    const Projection q = project_edge(g, e, p, detail::nan());
    if (q.status != 2 && q.dist <= allowed && q.dist < out.dist) out = {1, e, {q.t[0], 0}, q.dist};
  }
  if (out.dim == 1) return out;
  // Faces: the nearest.
  const Real nan2[2] = {detail::nan(), detail::nan()};
  for (std::int32_t f = 0; f < g.num_faces; ++f) {
    if (detail::box_distance(&g.face_box(6 * f), p) > std::min(out.dist, max_distance)) continue;
    const Projection q = project_face(g, f, p, nan2);
    if (q.status != 2 && q.dist <= max_distance && q.dist < out.dist) out = {2, f, {q.t[0], q.t[1]}, q.dist};
  }
  return out;
}

// Faces touching an entity: a face itself, an edge's faces, a node's edges' faces.
void star_faces(const ModelView<Host>& g, std::int32_t dim, std::int32_t id, std::vector<std::int32_t>& out) {
  out.clear();
  if (dim == 2) {
    out.push_back(id);
  } else if (dim == 1) {
    for (auto k = g.edge_face_offsets(id); k < g.edge_face_offsets(id + 1); ++k) out.push_back(g.edge_faces(k));
  } else if (dim == 0) {
    for (auto k = g.node_edge_offsets(id); k < g.node_edge_offsets(id + 1); ++k) {
      const std::int32_t e = g.node_edges(k);
      for (auto j = g.edge_face_offsets(e); j < g.edge_face_offsets(e + 1); ++j) out.push_back(g.edge_faces(j));
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
}

bool bounds(const ModelView<Host>& g, std::int32_t e, std::int32_t f) {
  for (auto k = g.edge_face_offsets(e); k < g.edge_face_offsets(e + 1); ++k) {
    if (g.edge_faces(k) == f) return true;
  }
  return false;
}

void refuse_unless(const Comm& comm, bool ok, const std::string& what) {
  if (comm.allreduce(ok ? 0 : 1, Op::max) != 0) throw std::invalid_argument(what);
}

template <class T>
Field<T, Host> fresh_field(HostMesh& mesh, std::string_view name, int dim, int ncomp, std::vector<T> dflt) {
  auto& reg = mesh.fields();
  // An earlier call's field of this name on this dimension goes first.
  while (reg.contains(name)) {
    FieldId id = invalid_field;
    try {
      id = reg.template get<T>(name, dim).id();
    } catch (const std::out_of_range&) {
      break;
    }
    reg.remove(id);
  }
  FieldOptions<T> o;
  o.default_value = std::move(dflt);
  return reg.template add_tag<T>(std::string(name), dim, ncomp, std::move(o));
}

ClassifyReport report(const Comm& comm, const HostMesh& mesh, const View2<std::int32_t, Host>& entity,
                      const std::vector<Real>& dist, GO across) {
  ClassifyReport r;
  std::array<Real, 5> c{0, 0, 0, 0, 0};
  Real most = 0;
  for (LO v = 0; v < mesh.segment_table(0).owned_end; ++v) {
    const std::int32_t d = entity(static_cast<std::size_t>(v), 0);
    c[static_cast<std::size_t>(d < 0 ? 3 : d)] += 1;
    if (d >= 0) most = std::max(most, dist[static_cast<std::size_t>(v)]);
  }
  c[4] = static_cast<Real>(across);
  comm.allreduce(std::span<Real>(c), Op::sum);
  r.on_nodes = static_cast<GO>(c[0]);
  r.on_edges = static_cast<GO>(c[1]);
  r.on_faces = static_cast<GO>(c[2]);
  r.unclassified = static_cast<GO>(c[3]);
  r.cells_across = static_cast<GO>(c[4]);
  r.max_distance = comm.allreduce(most, Op::max);
  return r;
}

}  // namespace

ClassifyReport classify(const Comm& comm, HostMesh& mesh, const Model& model, const ClassifyOptions& options) {
  const int dim = mesh.dim();
  const bool ok = dim >= 1 && dim <= 2 && !mesh.edited() && options.tolerance >= 0 &&
                  std::isfinite(options.tolerance) && options.max_distance >= 0;
  refuse_unless(comm, ok,
                "soma::geom::classify: a rank's mesh is not of dimension 1 or 2 or has edits, or its tolerance or "
                "max_distance is negative or not finite");
  const std::uint64_t mine = digest(model);
  // Both reductions on every rank, whatever the first shows.
  const std::uint64_t most = comm.allreduce(mine, Op::max), least = comm.allreduce(mine, Op::min);
  refuse_unless(comm, most == mine && least == mine, "soma::geom::classify: the ranks' models differ");
  const ModelView<Host> g = host_view(model);
  const Real tol = options.tolerance > 0 ? options.tolerance : 1e-7 * model.size();
  const LO n = mesh.count(0);
  auto entity = fresh_field<std::int32_t>(mesh, entity_field, 0, 2, {-1, -1}).view();
  auto param = fresh_field<Real>(mesh, param_field, 0, 2, {0, 0}).view();
  const auto x = mesh.coords();
  std::vector<Real> dist(static_cast<std::size_t>(n), 0);
  Real* dp = dist.data();
  const Real max_distance = options.max_distance;
  Kokkos::parallel_for(
      "soma::geom::classify", Kokkos::RangePolicy<HostExec>(0, n), [=](const LO v) {
        const auto i = static_cast<std::size_t>(v);
        const Found f = nearest(g, {x(v, 0), x(v, 1), x(v, 2)}, tol, max_distance);
        entity(i, 0) = f.dim;
        entity(i, 1) = f.id;
        param(i, 0) = f.t[0];
        param(i, 1) = f.t[1];
        dp[i] = f.dim >= 0 ? f.dist : 0;
      });
  GO across = 0;
  if (dim == 2) {
    const LO cells = mesh.count(2);
    auto face = fresh_field<std::int32_t>(mesh, face_field, 2, 1, {-1}).view();
    const auto m = mesh.view();
    std::vector<std::int32_t> common, star, both;
    const Real nan2[2] = {detail::nan(), detail::nan()};
    for (LO c = 0; c < cells; ++c) {
      common.clear();
      bool first = true;
      for (LO k = 0; k < m.num_vertices(2, c); ++k) {
        const auto v = static_cast<std::size_t>(m.vertex(2, c, k));
        if (entity(v, 0) < 0) continue;
        star_faces(g, entity(v, 0), entity(v, 1), star);
        if (first) {
          common = star;
          first = false;
        } else {
          both.clear();
          std::set_intersection(common.begin(), common.end(), star.begin(), star.end(), std::back_inserter(both));
          common.swap(both);
        }
      }
      // Where the corners share no face (or have none), every face is a candidate.
      const bool none = common.empty();
      if (none) {
        across += c < mesh.segment_table(2).owned_end && !first ? 1 : 0;
        for (std::int32_t f = 0; f < g.num_faces; ++f) common.push_back(f);
      }
      std::int32_t pick = common.front();
      if (common.size() > 1) {
        Vec3 centre;
        for (LO k = 0; k < m.num_vertices(2, c); ++k) {
          const LO v = m.vertex(2, c, k);
          centre = centre + Vec3{x(v, 0), x(v, 1), x(v, 2)};
        }
        centre = (Real{1} / m.num_vertices(2, c)) * centre;
        Real best = kInf;
        for (const std::int32_t f : common) {
          const Projection q = project_face(g, f, centre, nan2);
          if (q.status != 2 && q.dist < best) {
            best = q.dist;
            pick = f;
          }
        }
      }
      face(static_cast<std::size_t>(c), 0) = pick;
    }
  }
  return report(comm, mesh, entity, dist, across);
}

ClassifyReport complete(const Comm& comm, HostMesh& mesh, const Model& model) {
  const bool has = mesh.fields().contains(entity_field) && mesh.fields().contains(param_field) &&
                   mesh.fields().contains(face_field);
  const bool ghosts = comm.size() == 1 || (mesh.ghost_layers() >= 1 && mesh.ghost_bridge_dim() == 0);
  refuse_unless(comm, mesh.dim() == 2 && !mesh.edited() && has && ghosts,
                "soma::geom::complete: a rank's mesh is not of dimension 2, has edits, has no geom:entity, geom:param "
                "or geom:face, or, on more than one rank, has no ghost layer through vertices");
  const ModelView<Host> g = host_view(model);
  auto entity = mesh.fields().get<std::int32_t>(entity_field, 0).view();
  auto param = mesh.fields().get<Real>(param_field, 0).view();
  const auto face = mesh.fields().get<std::int32_t>(face_field, 2).view();
  bool faces_ok = true;
  for (LO c = 0; c < mesh.count(2); ++c) {
    const std::int32_t f = face(static_cast<std::size_t>(c), 0);
    faces_ok = faces_ok && f >= 0 && f < g.num_faces;
  }
  refuse_unless(comm, faces_ok, "soma::geom::complete: a cell's geom:face is not a face of the model");

  const soma::detail::VertexCells cells = soma::detail::vertex_cells(mesh);
  const std::vector<std::uint8_t> skin = soma::detail::skin(mesh);
  const LO owned = mesh.segment_table(0).owned_end;
  const auto x = mesh.coords();
  std::vector<Real> dist(static_cast<std::size_t>(mesh.count(0)), 0);
  std::vector<LO> todo;
  for (LO v = 0; v < owned; ++v) {
    if (entity(static_cast<std::size_t>(v), 0) < 0) todo.push_back(v);
  }
  const Real nan2[2] = {detail::nan(), detail::nan()};
  std::vector<std::int32_t> faces;
  for (const LO v : todo) {
    const auto i = static_cast<std::size_t>(v);
    faces.clear();
    for (Offset k = cells.offsets[i]; k < cells.offsets[i + 1]; ++k) {
      faces.push_back(face(static_cast<std::size_t>(cells.cells[static_cast<std::size_t>(k)]), 0));
    }
    std::sort(faces.begin(), faces.end());
    faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    if (faces.empty()) continue;
    const Vec3 p{x(v, 0), x(v, 1), x(v, 2)};
    Found best;
    if (faces.size() == 1 && skin[i] == 0) {
      const Projection q = project_face(g, faces[0], p, nan2);
      if (q.status != 2) best = {2, faces[0], {q.t[0], q.t[1]}, q.dist};
    } else {
      // The model edges every one of these faces bounds (on the skin: the
      // single face's edges); the nearest of them.
      for (std::int32_t e = 0; e < g.num_edges; ++e) {
        if (g.edge_curve(e) < 0 || g.edge_seam(e) != 0) continue;
        bool all = true;
        for (const auto f : faces) all = all && bounds(g, e, f);
        if (!all) continue;
        const Projection q = project_edge(g, e, p, detail::nan());
        if (q.status != 2 && q.dist < best.dist) best = {1, e, {q.t[0], 0}, q.dist};
      }
      // No edge shared by them all: the nearest of the faces.
      if (best.dim < 0) {
        for (const auto f : faces) {
          const Projection q = project_face(g, f, p, nan2);
          if (q.status != 2 && q.dist < best.dist) best = {2, f, {q.t[0], q.t[1]}, q.dist};
        }
      }
    }
    entity(i, 0) = best.dim;
    entity(i, 1) = best.id;
    param(i, 0) = best.t[0];
    param(i, 1) = best.t[1];
    dist[i] = best.dim >= 0 ? best.dist : 0;
  }
  if (comm.size() > 1) {
    const HaloExchange<Host> halo(comm, mesh, 0);
    halo.update(comm, entity);
    halo.update(comm, param);
  }
  return report(comm, mesh, entity, dist, 0);
}

std::vector<std::uint8_t> fixed_vertices(const HostMesh& mesh) {
  if (!mesh.fields().contains(entity_field)) {
    throw std::invalid_argument("soma::geom::fixed_vertices: the mesh has no geom:entity");
  }
  const auto entity = mesh.fields().get<std::int32_t>(entity_field, 0).view();
  std::vector<std::uint8_t> out(static_cast<std::size_t>(mesh.count(0)));
  for (std::size_t v = 0; v < out.size(); ++v) out[v] = entity(v, 0) == 2 ? 0 : 1;
  return out;
}

void attach(MeshValues& values, const Model& model) {
  const std::vector<std::byte> b = to_bytes(model);
  MeshValue v;
  v.type = DataType::u8;
  v.ncomp = 0;
  v.format.storage_class = 3;
  v.global_value = b;
  values.set(std::string(model_value), std::move(v));
}

std::optional<Model> attached(const MeshValues& values) {
  if (!values.contains(model_value)) return std::nullopt;
  const MeshValue& v = values.at(model_value);
  if (v.type != DataType::u8 || !v.global_value) {
    throw std::invalid_argument("soma::geom::attached: the mesh value soma:brep is not bytes");
  }
  return from_bytes(*v.global_value);
}

}  // namespace soma::geom
