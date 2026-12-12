// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// soma::geom on any number of ranks: a model replicated from one rank; box,
// cylinder and sphere surface meshes classified, refined, completed from
// their cells and snapped back onto the model, the same gid for gid and bit
// for bit as on one rank; snapping in the default execution space as on the
// host; smoothing with the model's edges held; a model kept with its mesh.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include "geom_meshes.hpp"
#include "refine_meshes.hpp"
#include "sphere_meshes.hpp"
#include "soma/algorithms/quality_smooth.hpp"
#include "soma/algorithms/refine.hpp"
#include "soma/geom/classify.hpp"
#include "soma/geom/eval.hpp"
#include "soma/geom/model.hpp"
#include "soma/geom/model_view.hpp"
#include "soma/geom/shapes.hpp"
#include "soma/parallel/comm.hpp"
#include "soma/parallel/ghosts.hpp"

using soma::Comm;
using soma::GO;
using soma::HostMesh;
using soma::LO;
using soma::Real;
using namespace soma::geom;
using refine_meshes::bits;
using refine_meshes::build;
using refine_meshes::Cells;
using refine_meshes::point;

namespace {

using Device = Kokkos::DefaultExecutionSpace::memory_space;
constexpr Real kR = 1.5, kH = 2.0;
constexpr int kNu = 16, kNv = 4, kRings = 2;

const Comm& world() {
  static const Comm c = Comm::world();
  return c;
}

// A vertex's classification and coordinates, as bits.
struct State {
  std::int32_t dim = -2, id = -2;
  std::array<std::uint64_t, 5> bits{};  // x y z, then the parameters
  friend bool operator==(const State&, const State&) = default;
};

std::map<GO, State> states(const HostMesh& m) {
  std::map<GO, State> out;
  const auto e = m.fields().get<std::int32_t>(entity_field, 0).view();
  const auto t = m.fields().get<Real>(param_field, 0).view();
  for (LO v = 0; v < m.count(0); ++v) {
    const auto p = point(m, v);
    const auto i = static_cast<std::size_t>(v);
    out[m.gid(0)(v)] = {e(i, 0), e(i, 1), {bits(p[0]), bits(p[1]), bits(p[2]), bits(t(i, 0)), bits(t(i, 1))}};
  }
  return out;
}

// Vertices here that differ from the one-rank result, over every rank.
Real differing(const Comm& c, const HostMesh& m, const std::map<GO, State>& serial) {
  Real n = 0;
  for (const auto& [gid, s] : states(m)) {
    const auto it = serial.find(gid);
    n += it != serial.end() && it->second == s ? 0 : 1;
  }
  return c.allreduce(n, soma::Op::sum);
}

// The distance of each classified vertex from its entity (re-projected),
// largest over every rank.
Real off_model(const Comm& c, const HostMesh& m, const Model& model) {
  const auto g = host_view(model);
  const auto e = m.fields().get<std::int32_t>(entity_field, 0).view();
  const auto t = m.fields().get<Real>(param_field, 0).view();
  Real worst = 0;
  for (LO v = 0; v < m.count(0); ++v) {
    const auto i = static_cast<std::size_t>(v);
    const auto p = point(m, v);
    const Vec3 x{p[0], p[1], p[2]};
    Real d = 0;
    if (e(i, 0) == 0) d = norm(node_point(g, e(i, 1)) - x);
    if (e(i, 0) == 1) d = norm(edge_point(g, e(i, 1), t(i, 0)).x - x);
    if (e(i, 0) == 2) d = norm(face_point(g, e(i, 1), t(i, 0), t(i, 1)).x - x);
    if (e(i, 0) < 0) d = std::numeric_limits<Real>::infinity();
    worst = std::max(worst, d);
  }
  return c.allreduce(worst, soma::Op::max);
}

std::vector<std::int8_t> all_marked(const HostMesh& m) {
  return std::vector<std::int8_t>(static_cast<std::size_t>(m.segment_table(2).owned_end), 1);
}

// classify, refine every cell into nine, ghost, complete and snap.
HostMesh refine_on_model(const Comm& c, const Cells& cells, int deal, const Model& model) {
  HostMesh mesh = build(c, cells, deal);
  classify(c, mesh, model);
  HostMesh fine = soma::refine_quads(c, mesh, all_marked(mesh)).mesh;
  if (c.size() > 1) fine.add_ghosts(c, soma::GhostOptions{1, 0});
  complete(c, fine, model);
  snap(c, fine, DeviceModel<Kokkos::HostSpace>(model));
  return fine;
}

}  // namespace

TEST(GeomParallel, ReplicateGivesEveryRankTheModel) {
  const Comm& c = world();
  for (int root = 0; root < std::min(c.size(), 3); ++root) {
    const Model mine = c.rank() == root ? cylinder_model(kR, kH, {.rational = true}) : Model();
    const Model all = replicate(c, mine, root);
    const std::uint64_t d = digest(all);
    EXPECT_EQ(c.allreduce(d, soma::Op::max), d);
    EXPECT_EQ(c.allreduce(d, soma::Op::min), d);
    EXPECT_EQ(d, digest(cylinder_model(kR, kH, {.rational = true})));
    EXPECT_EQ(all.num_faces(), 3);
  }
}

TEST(GeomParallel, ABoxSurfaceIsClassifiedAsOnOneRank) {
  const Comm& c = world();
  constexpr int n = 6;
  const Model box = box_model({0, 0, 0}, {1, 2, 3});
  const Cells cells = geom_meshes::box_surface({0, 0, 0}, {1, 2, 3}, n);
  HostMesh one = build(Comm::self(), cells, 2);
  classify(Comm::self(), one, box);
  const auto serial = states(one);
  for (const int deal : {0, 1}) {
    HostMesh mesh = build(c, cells, deal);
    const ClassifyReport r = classify(c, mesh, box);
    EXPECT_EQ(r.on_nodes, 8);
    EXPECT_EQ(r.on_edges, 12 * (n - 1));
    EXPECT_EQ(r.on_faces, 6 * (n - 1) * (n - 1));
    EXPECT_EQ(r.unclassified, 0);
    EXPECT_EQ(r.cells_across, 0);
    EXPECT_LT(r.max_distance, 1e-15);
    EXPECT_EQ(differing(c, mesh, serial), 0);
    // Cells were listed face by face, n^2 to a face, in the model's face order.
    const auto face = mesh.fields().get<std::int32_t>(face_field, 2).view();
    for (LO e = 0; e < mesh.count(2); ++e) {
      EXPECT_EQ(face(static_cast<std::size_t>(e), 0), (mesh.gid(2)(e) - 1) / (n * n));
    }
  }
}

TEST(GeomParallel, ACylinderSurfaceIsClassifiedAsOnOneRank) {
  const Comm& c = world();
  const Cells cells = geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings);
  for (const bool rational : {false, true}) {
    SCOPED_TRACE(rational ? "rational" : "analytic");
    const Model cyl = cylinder_model(kR, kH, {.rational = rational});
    HostMesh one = build(Comm::self(), cells, 2);
    classify(Comm::self(), one, cyl);
    const auto serial = states(one);
    HostMesh mesh = build(c, cells, 1);
    const ClassifyReport r = classify(c, mesh, cyl);
    const int m = kNu / 4;
    EXPECT_EQ(r.on_nodes, 2);
    // The seam is no feature: its vertices are the side's.
    EXPECT_EQ(r.on_edges, 2 * (kNu - 1));
    EXPECT_EQ(r.on_faces, kNu * (kNv - 1) + 2 * ((m + 1) * (m + 1) + (kRings - 1) * kNu));
    EXPECT_EQ(r.unclassified, 0);
    EXPECT_LT(r.max_distance, 1e-14);
    EXPECT_EQ(differing(c, mesh, serial), 0);
    // The side's cells come first, then the bottom cap's, then the top's.
    const GO side = kNu * kNv, cap = m * m + kRings * kNu;
    const auto face = mesh.fields().get<std::int32_t>(face_field, 2).view();
    for (LO e = 0; e < mesh.count(2); ++e) {
      const GO k = mesh.gid(2)(e) - 1;
      EXPECT_EQ(face(static_cast<std::size_t>(e), 0), k < side ? 0 : k < side + cap ? 1 : 2);
    }
  }
}

// The refined rims: classified by coordinates the chord points of a rim
// lie on its cap (no farther than 0 from it), so snapping would leave the
// rim a polygon; completed from their cells they lie on the circle.
TEST(GeomParallel, RefinedVerticesAreClassifiedFromTheirCells) {
  const Comm& c = world();
  const Model cyl = cylinder_model(kR, kH);
  const Cells cells = geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings);
  HostMesh mesh = build(c, cells, 0);
  classify(c, mesh, cyl);
  HostMesh fine = soma::refine_quads(c, mesh, all_marked(mesh)).mesh;
  if (c.size() > 1) fine.add_ghosts(c, soma::GhostOptions{1, 0});
  HostMesh by_coordinates = fine.clone();
  const ClassifyReport wrong = classify(c, by_coordinates, cyl);
  const ClassifyReport right = complete(c, fine, cyl);
  // Each rim's circle gets 2 new vertices per old edge: 3 nu on it, one the node.
  EXPECT_EQ(right.on_edges, 2 * (3 * kNu - 1));
  EXPECT_EQ(right.on_nodes, 2);
  EXPECT_EQ(right.unclassified, 0);
  EXPECT_LT(wrong.on_edges, right.on_edges);
  // Snapped, every vertex is on its entity; the rims' new vertices moved by
  // the chord's sagitta, r (1 - cos(pi / (3 nu))) at most.
  const SnapReport s = snap(c, fine, DeviceModel<Kokkos::HostSpace>(cyl));
  EXPECT_EQ(s.failed, 0);
  EXPECT_GT(s.max_move, 0);
  EXPECT_LE(s.max_move, kR * (1 - std::cos(std::numbers::pi / kNu)) * 1.01);
  EXPECT_LT(off_model(c, fine, cyl), 1e-14);
  const auto e = fine.fields().get<std::int32_t>(entity_field, 0).view();
  for (LO v = 0; v < fine.count(0); ++v) {
    const auto p = point(fine, v);
    if (e(static_cast<std::size_t>(v), 0) != 1) continue;
    // On a rim circle.
    EXPECT_NEAR(std::hypot(p[0], p[1]), kR, 1e-14);
    EXPECT_TRUE(p[2] == 0 || p[2] == kH) << p[2];
  }
}

TEST(GeomParallel, RefiningOnTheModelIsTheSameOnAnyNumberOfRanks) {
  const Comm& c = world();
  for (const bool rational : {false, true}) {
    SCOPED_TRACE(rational ? "rational" : "analytic");
    const Model cyl = cylinder_model(kR, kH, {.rational = rational});
    const Cells cells = geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings);
    const auto serial = states(refine_on_model(Comm::self(), cells, 2, cyl));
    for (const int deal : {0, 1}) {
      const HostMesh fine = refine_on_model(c, cells, deal, cyl);
      EXPECT_EQ(differing(c, fine, serial), 0);
      EXPECT_LT(off_model(c, fine, cyl), 1e-14);
    }
  }
}

// On the sphere the model's snap is refine_quads's own radial projection,
// within rounding.
TEST(GeomParallel, TheSphereModelSnapsAsTheSphereRadiusProjects) {
  const Comm& c = world();
  constexpr Real r = 6.37122e6;
  const Model earth = sphere_model(r);
  const Cells cells = geom_meshes::as_cells(soma::test::cubed_sphere(4, r, 0.1, 0.2));
  HostMesh mesh = build(c, cells, 0);
  const ClassifyReport k = classify(c, mesh, earth);
  EXPECT_EQ(k.on_faces, 6 * 4 * 4 + 2);  // a cubed sphere of ne = 4 has 6 ne^2 + 2 vertices
  const HostMesh radial = soma::refine_quads(c, mesh, all_marked(mesh), {.sphere_radius = r}).mesh;
  const HostMesh fine = refine_on_model(c, cells, 0, earth);
  std::map<GO, std::array<Real, 3>> want;
  for (LO v = 0; v < radial.count(0); ++v) want[radial.gid(0)(v)] = point(radial, v);
  Real worst = 0, missing = 0;
  for (LO v = 0; v < fine.segment_table(0).owned_end; ++v) {
    const auto it = want.find(fine.gid(0)(v));
    if (it == want.end()) {
      ++missing;
      continue;
    }
    const auto p = point(fine, v);
    worst = std::max(worst, std::hypot(p[0] - it->second[0], p[1] - it->second[1], p[2] - it->second[2]));
    EXPECT_NEAR(std::hypot(p[0], p[1], p[2]), r, 1e-15 * r);
  }
  EXPECT_EQ(c.allreduce(missing, soma::Op::sum), 0);
  EXPECT_LT(c.allreduce(worst, soma::Op::max), 1e-15 * r);
}

TEST(GeomParallel, SnappingInTheDefaultSpaceMatchesTheHost) {
  const Comm& c = world();
  const Model cyl = cylinder_model(kR, kH, {.rational = true});
  const Cells cells = geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings);
  HostMesh mesh = build(c, cells, 1);
  classify(c, mesh, cyl);
  HostMesh fine = soma::refine_quads(c, mesh, all_marked(mesh)).mesh;
  if (c.size() > 1) fine.add_ghosts(c, soma::GhostOptions{1, 0});
  complete(c, fine, cyl);
  soma::TransferOptions o;
  o.fields = {std::string(entity_field), std::string(param_field)};
  auto dev = fine.mirror<Device>(o);
  const SnapReport on_host = snap(c, fine, DeviceModel<Kokkos::HostSpace>(cyl));
  const SnapReport on_device = snap(c, dev, DeviceModel<Device>(cyl));
  EXPECT_EQ(on_device.failed, 0);
  EXPECT_EQ(on_device.snapped, on_host.snapped);
  const HostMesh back = dev.mirror<Kokkos::HostSpace>(o);
  const bool same = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Device>::accessible;
  Real worst = 0;
  for (LO v = 0; v < fine.count(0); ++v) {
    const auto a = point(fine, v), b = point(back, v);
    for (std::size_t k = 0; k < 3; ++k) {
      if (same) {
        EXPECT_EQ(bits(a[k]), bits(b[k]));
      } else {
        worst = std::max(worst, std::abs(a[k] - b[k]));
      }
    }
  }
  EXPECT_LT(c.allreduce(worst, soma::Op::max), 1e-13 * kR);
}

// Smoothing in each vertex's tangent plane, the model's edges held, leaves
// face vertices off a curved face; snapping puts them back, and the edges'
// vertices never moved.
TEST(GeomParallel, SmoothingHoldsTheEdgesAndSnappingRestoresTheFaces) {
  const Comm& c = world();
  const Model cyl = cylinder_model(kR, kH);
  const Cells cells = geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings);
  HostMesh fine = refine_on_model(c, cells, 0, cyl);
  const auto before = states(fine);
  const auto fixed = fixed_vertices(fine);
  soma::QualitySmoothOptions o;
  o.shape_sweeps = 5;
  o.angle_sweeps = 1;
  o.polish_sweeps = 1;
  o.fixed = fixed;
  soma::quality_smooth(c, fine, o);
  const auto e = fine.fields().get<std::int32_t>(entity_field, 0).view();
  Real held = 0;
  for (LO v = 0; v < fine.count(0); ++v) {
    if (e(static_cast<std::size_t>(v), 0) == 2) continue;
    const auto p = point(fine, v);
    const auto& s = before.at(fine.gid(0)(v));
    held += bits(p[0]) == s.bits[0] && bits(p[1]) == s.bits[1] && bits(p[2]) == s.bits[2] ? 0 : 1;
  }
  EXPECT_EQ(c.allreduce(held, soma::Op::sum), 0);
  const SnapReport s = snap(c, fine, DeviceModel<Kokkos::HostSpace>(cyl));
  EXPECT_EQ(s.failed, 0);
  EXPECT_LT(off_model(c, fine, cyl), 1e-14);
}

TEST(GeomParallel, AModelTravelsWithItsMesh) {
  const Comm& c = world();
  const Model cyl = cylinder_model(kR, kH, {.rational = true});
  HostMesh mesh = build(c, geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings), 0);
  EXPECT_FALSE(attached(mesh.values()).has_value());
  attach(mesh.values(), cyl);
  const HostMesh copy = mesh.clone();
  const auto back = attached(copy.values());
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(digest(*back), digest(cyl));
  const auto dev = mesh.mirror<Device>();
  EXPECT_EQ(digest(*attached(dev.values())), digest(cyl));
}

TEST(GeomParallel, RefusalsAreCollective) {
  const Comm& c = world();
  HostMesh mesh = build(c, geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings), 0);
  // Ranks with different models.
  const Model mine = c.rank() == 0 ? cylinder_model(kR, kH) : cylinder_model(kR, kH + (c.size() > 1 ? 1 : 0));
  if (c.size() > 1) {
    EXPECT_THROW(classify(c, mesh, mine), std::invalid_argument);
  }
  EXPECT_THROW(classify(c, mesh, cylinder_model(kR, kH), {.tolerance = -1}), std::invalid_argument);
  // complete needs a classified mesh, snap one with the fields.
  HostMesh bare = build(c, geom_meshes::cylinder_surface(kR, kH, kNu, kNv, kRings), 0);
  EXPECT_THROW(complete(c, bare, cylinder_model(kR, kH)), std::invalid_argument);
  EXPECT_THROW(snap(c, bare, DeviceModel<Kokkos::HostSpace>(cylinder_model(kR, kH))), std::invalid_argument);
}
