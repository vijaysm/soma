// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// side_table against a brute-force match of every side, on conforming boxes
// of each cell type, a box refined without conformity and hexes against tets.

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include "fem_box.hpp"
#include "soma/algorithms/conformity.hpp"
#include "soma/algorithms/refine.hpp"
#include "soma/algorithms/side_table.hpp"
#include "soma/algorithms/vertex_graph.hpp"
#include "soma/topology/sides.hpp"

namespace {

using fem_test::Comm;
using soma::LO;
using soma::Offset;
using soma::Topology;
using Key = soma::detail::SideTable::Key;

void check(const soma::HostMesh& mesh, const std::string& name) {
  SCOPED_TRACE(name);
  const int dim = mesh.dim();
  const soma::MeshView<Kokkos::HostSpace> m = mesh.view();
  const LO cells = m.count(dim);
  const soma::detail::SideTable t = soma::detail::side_table(mesh);

  // Brute force: every (cell, side) in order, and the slots of each key.
  std::vector<Key> keys;
  std::vector<LO> owner;
  std::map<Key, std::vector<Offset>> of;
  for (LO e = 0; e < cells; ++e) {
    ASSERT_EQ(t.slot(e, 0), static_cast<Offset>(keys.size()));
    for (int s = 0; s < soma::topology::side_count(m, dim, e, dim - 1); ++s) {
      const soma::topology::Side sd = soma::topology::side_of(m, dim, e, dim - 1, s);
      of[soma::detail::side_key(sd.v, sd.n)].push_back(static_cast<Offset>(keys.size()));
      keys.push_back(soma::detail::side_key(sd.v, sd.n));
      owner.push_back(e);
    }
  }
  ASSERT_EQ(t.slots(), static_cast<Offset>(keys.size()));
  std::vector<std::uint8_t> skin(static_cast<std::size_t>(m.count(0)), 0);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const auto slot = static_cast<Offset>(i);
    const auto& same = of[keys[i]];
    EXPECT_EQ(t.key[i], keys[i]);
    EXPECT_EQ(t.cell[i], owner[i]);
    EXPECT_EQ(t.count[i], static_cast<LO>(same.size()));
    EXPECT_EQ(t.once(slot), same.size() == 1);
    EXPECT_EQ(t.count_of(keys[i]), static_cast<LO>(same.size()));
    // The class's slots, ascending, from where it starts.
    for (std::size_t j = 0; j < same.size(); ++j) {
      EXPECT_EQ(t.order[static_cast<std::size_t>(t.klass[i]) + j], same[j]);
    }
    LO other = -1;
    for (const Offset k : same) {
      const LO c = owner[static_cast<std::size_t>(k)];
      if (c == owner[i]) continue;
      other = other == -1 ? c : -2;
    }
    EXPECT_EQ(t.other(slot, owner[i]), other);
    if (same.size() == 1) {
      for (const LO v : keys[i]) {
        if (v >= 0) skin[static_cast<std::size_t>(v)] = 1;
      }
    }
  }
  EXPECT_EQ(soma::detail::skin(mesh, t), skin);
  EXPECT_EQ(soma::detail::skin(mesh), skin);
  // Keys that no side has.
  EXPECT_EQ(t.count_of(Key{-1, -1, -1, -1}), 0);
  EXPECT_EQ(t.count_of(Key{m.count(0), -1, -1, -1}), 0);
  if (dim == 3) {
    const Key& k = keys.front();
    EXPECT_EQ(t.count_of(Key{k[0], k[1], -1, -1}), 0);  // an edge
  }
  // The overloads that take the table agree with those that build it.
  if (dim >= 2) {
    const auto a = soma::detail::nonconforming(mesh), b = soma::detail::nonconforming(mesh, t);
    EXPECT_EQ(a.hanging, b.hanging);
    EXPECT_EQ(a.split_quads, b.split_quads);
    EXPECT_EQ(a.vertices, b.vertices);
    const auto p = soma::detail::split_sides(mesh), q = soma::detail::split_sides(mesh, t);
    EXPECT_EQ(p.code, q.code);
    EXPECT_EQ(p.odd, q.odd);
    EXPECT_EQ(soma::detail::conforming_skin(mesh), soma::detail::conforming_skin(mesh, t));
  }
}

TEST(SideTable, MatchesBruteForce) {
  const Comm c = Comm::world();
  for (const Topology type : {Topology::tri, Topology::quad, Topology::tet, Topology::hex}) {
    soma::testing::BoxSpec spec;
    spec.element = type;
    spec.nx = 3;
    spec.ny = 4;
    spec.nz = type == Topology::tri || type == Topology::quad ? 1 : 2;
    soma::HostMesh mesh = fem_test::box_part(c, spec);
    check(mesh, std::string("box ") + std::to_string(static_cast<int>(type)));
    // Refined where x < 1/2 without conformity: hanging vertices.
    fem_test::Part part;
    part.layers = 0;
    mesh = fem_test::box_part(c, spec, part);
    const auto x = mesh.coords();
    const soma::MeshView<Kokkos::HostSpace> m = mesh.view();
    std::vector<std::int8_t> marks(static_cast<std::size_t>(mesh.segment_table(mesh.dim()).owned_end), 0);
    for (std::size_t e = 0; e < marks.size(); ++e) marks[e] = x(m.vertex(mesh.dim(), static_cast<LO>(e), 0), 0) < 0.5;
    mesh = soma::refine_marked(c, mesh, marks, {}).mesh;
    if (c.size() > 1) mesh.add_ghosts(c, soma::GhostOptions{type == Topology::tet ? 2 : 1, 0, false});
    check(mesh, std::string("refined ") + std::to_string(static_cast<int>(type)));
  }
  check(fem_test::hexes_against_tets(c, 4), "hexes against tets");
}

}  // namespace
