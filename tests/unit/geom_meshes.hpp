// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_TESTS_GEOM_MESHES_HPP_
#define SOMA_TESTS_GEOM_MESHES_HPP_

// Surface meshes of the shapes of soma/geom/shapes.hpp, as lists for
// refine_meshes::build: quads on the box's six faces, and on the cylinder's
// side and its two caps (an O-grid: a square of quads in the middle, rings
// of quads out to the circle the side shares). Cells turn outwards. Each
// vertex has one gid and one set of coordinates, however many faces hold it.

#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <vector>

#include "refine_meshes.hpp"
#include "soma/core/topology.hpp"
#include "soma/core/types.hpp"

namespace geom_meshes {

using refine_meshes::Cells;
using soma::GO;
using soma::Real;
using soma::Topology;

// The box between lo and hi, n quads along every edge of every face.
inline Cells box_surface(const std::array<Real, 3>& lo, const std::array<Real, 3>& hi, int n) {
  Cells g;
  g.dim = 2;
  const auto id = [&](int i, int j, int k) { return static_cast<GO>((k * (n + 1) + j) * (n + 1) + i + 1); };
  for (int k = 0; k <= n; ++k) {
    for (int j = 0; j <= n; ++j) {
      for (int i = 0; i <= n; ++i) {
        if (i != 0 && i != n && j != 0 && j != n && k != 0 && k != n) continue;
        const int t[3] = {i, j, k};
        g.vg.push_back(id(i, j, k));
        for (std::size_t a = 0; a < 3; ++a) g.xyz.push_back(lo[a] + (hi[a] - lo[a]) * t[a] / n);
      }
    }
  }
  for (int a = 0; a < 3; ++a) {
    for (const int side : {-1, 1}) {
      // (x, y) axes of the face with x X y outwards, as box_model takes them.
      const int b = (a + 1) % 3, c = (a + 2) % 3;
      const int xa = side > 0 ? b : c, ya = side > 0 ? c : b;
      for (int q = 0; q < n; ++q) {
        for (int p = 0; p < n; ++p) {
          std::array<GO, 4> corners{};
          const int du[4] = {0, 1, 1, 0}, dv[4] = {0, 0, 1, 1};
          for (int r = 0; r < 4; ++r) {
            int t[3];
            t[a] = side > 0 ? n : 0;
            t[xa] = p + du[r];
            t[ya] = q + dv[r];
            corners[static_cast<std::size_t>(r)] = id(t[0], t[1], t[2]);
          }
          g.cells.push_back({Topology::quad, {corners.begin(), corners.end()}});
        }
      }
    }
  }
  return g;
}

// The cylinder of radius r and height h about z from the origin: nu quads
// around (a multiple of 8), nv along, and `rings` rings of quads on each cap
// about a square of (nu / 4)^2 quads. The vertex at angle 0 of the bottom
// (top) circle is the model's node 0 (1).
inline Cells cylinder_surface(Real r, Real h, int nu, int nv, int rings) {
  Cells g;
  g.dim = 2;
  const int m = nu / 4;
  GO next = 1;
  std::vector<std::vector<GO>> side(static_cast<std::size_t>(nv) + 1, std::vector<GO>(static_cast<std::size_t>(nu)));
  for (int j = 0; j <= nv; ++j) {
    for (int i = 0; i < nu; ++i) {
      const Real t = 2 * std::numbers::pi * i / nu;
      side[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = next;
      g.vg.push_back(next++);
      g.xyz.insert(g.xyz.end(), {r * std::cos(t), r * std::sin(t), h * j / nv});
    }
  }
  for (int j = 0; j < nv; ++j) {
    for (int i = 0; i < nu; ++i) {
      const auto a = static_cast<std::size_t>(i), b = static_cast<std::size_t>((i + 1) % nu);
      const auto lo = static_cast<std::size_t>(j), hi = lo + 1;
      g.cells.push_back({Topology::quad, {side[lo][a], side[lo][b], side[hi][b], side[hi][a]}});
    }
  }
  // The caps. The square of half-width s, its boundary walked counter-
  // clockwise from (s, 0) so that point k faces the circle's point k.
  const Real s = r / 3;
  for (const int top : {0, 1}) {
    const Real z = top != 0 ? h : 0;
    std::map<std::pair<int, int>, GO> lattice;  // (i, j) in [0, m]^2 -> gid
    for (int j = 0; j <= m; ++j) {
      for (int i = 0; i <= m; ++i) {
        lattice[{i, j}] = next;
        g.vg.push_back(next++);
        g.xyz.insert(g.xyz.end(), {-s + 2 * s * i / m, -s + 2 * s * j / m, z});
      }
    }
    std::vector<std::pair<int, int>> walk;
    for (int j = m / 2; j < m; ++j) walk.emplace_back(m, j);
    for (int i = m; i > 0; --i) walk.emplace_back(i, m);
    for (int j = m; j > 0; --j) walk.emplace_back(0, j);
    for (int i = 0; i < m; ++i) walk.emplace_back(i, 0);
    for (int j = 0; j < m / 2; ++j) walk.emplace_back(m, j);
    // Ring l = 0 is the square's boundary, l = rings the circle.
    std::vector<std::vector<GO>> ring(static_cast<std::size_t>(rings) + 1, std::vector<GO>(static_cast<std::size_t>(nu)));
    for (int k = 0; k < nu; ++k) {
      const auto kk = static_cast<std::size_t>(k);
      ring[0][kk] = lattice.at(walk[kk]);
      ring[static_cast<std::size_t>(rings)][kk] = side[top != 0 ? static_cast<std::size_t>(nv) : 0][kk];
      const auto [wi, wj] = walk[kk];
      const Real sx = -s + 2 * s * wi / m, sy = -s + 2 * s * wj / m;
      const Real t = 2 * std::numbers::pi * k / nu;
      for (int l = 1; l < rings; ++l) {
        const Real lam = static_cast<Real>(l) / rings;
        ring[static_cast<std::size_t>(l)][kk] = next;
        g.vg.push_back(next++);
        g.xyz.insert(g.xyz.end(), {(1 - lam) * sx + lam * r * std::cos(t), (1 - lam) * sy + lam * r * std::sin(t), z});
      }
    }
    // Quads counter-clockwise about +z; the bottom cap's turned over.
    const auto add = [&](std::vector<GO> c) {
      if (top == 0) std::swap(c[1], c[3]);
      g.cells.push_back({Topology::quad, std::move(c)});
    };
    for (int j = 0; j < m; ++j) {
      for (int i = 0; i < m; ++i) {
        add({lattice.at({i, j}), lattice.at({i + 1, j}), lattice.at({i + 1, j + 1}), lattice.at({i, j + 1})});
      }
    }
    for (int l = 0; l < rings; ++l) {
      for (int k = 0; k < nu; ++k) {
        const auto a = static_cast<std::size_t>(k), b = static_cast<std::size_t>((k + 1) % nu);
        const auto in = static_cast<std::size_t>(l), out = in + 1;
        add({ring[in][a], ring[out][a], ring[out][b], ring[in][b]});
      }
    }
  }
  return g;
}

// The cubed sphere's cells (sphere_meshes.hpp) in the form build takes.
template <class Sphere>
Cells as_cells(const Sphere& s) {
  Cells g;
  g.dim = 2;
  g.vg = s.vg;
  g.xyz = s.xyz;
  for (const auto& c : s.cells) g.cells.push_back({c.size() == 4 ? Topology::quad : s.type, c});
  return g;
}

}  // namespace geom_meshes

#endif  // SOMA_TESTS_GEOM_MESHES_HPP_
