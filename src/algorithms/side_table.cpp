// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#include "soma/algorithms/side_table.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "soma/core/mesh_view.hpp"
#include "soma/topology/sides.hpp"

namespace soma::detail {

namespace {

using HostExec = Kokkos::DefaultHostExecutionSpace;
using Range = Kokkos::RangePolicy<HostExec, Kokkos::IndexType<LO>>;
using Slots = Kokkos::RangePolicy<HostExec, Kokkos::IndexType<Offset>>;
using Dynamic = Kokkos::RangePolicy<HostExec, Kokkos::IndexType<LO>, Kokkos::Schedule<Kokkos::Dynamic>>;

}  // namespace

SideTable::Key side_key(const LO* v, int n) {
  n = std::min(n, 4);
  SideTable::Key k{-1, -1, -1, -1};
  std::copy(v, v + n, k.begin());
  std::sort(k.begin(), k.begin() + n);
  return k;
}

LO SideTable::count_of(const Key& k) const {
  if (k[0] < 0 || static_cast<std::size_t>(k[0]) + 1 >= start.size()) return 0;
  const auto v = static_cast<std::size_t>(k[0]);
  const auto first_at = order.begin() + start[v], last_at = order.begin() + start[v + 1];
  const auto less = [&](Offset s, const Key& q) { return key[static_cast<std::size_t>(s)] < q; };
  const auto lo = std::lower_bound(first_at, last_at, k, less);
  if (lo == last_at || key[static_cast<std::size_t>(*lo)] != k) return 0;
  return count[static_cast<std::size_t>(*lo)];
}

LO SideTable::other(Offset slot, LO e) const {
  const auto i = static_cast<std::size_t>(slot);
  LO found = -1;
  for (Offset at = klass[i]; at < klass[i] + count[i]; ++at) {
    const LO c = cell[static_cast<std::size_t>(order[static_cast<std::size_t>(at)])];
    if (c == e) continue;
    if (found != -1) return -2;
    found = c;
  }
  return found;
}

SideTable side_table(const Mesh<Kokkos::HostSpace>& mesh) {
  SideTable t;
  const int dim = mesh.dim();
  const MeshView<Kokkos::HostSpace> m = mesh.view();
  const LO cells = dim >= 1 ? m.count(dim) : 0, nv = m.count(0);
  const auto nc = static_cast<std::size_t>(cells), nvs = static_cast<std::size_t>(nv);
  // A 1D cell's sides are its corners.
  const auto sides = [&](LO e) {
    return dim == 1 ? static_cast<int>(m.num_vertices(1, e)) : topology::side_count(m, dim, e, dim - 1);
  };
  t.first.assign(nc + 1, 0);
  // Counted in 64 bits first: every slot must fit Offset.
  std::int64_t total = 0;
  Kokkos::parallel_reduce(
      "soma::side_table::count", Range(0, cells), [&](const LO e, std::int64_t& n) { n += sides(e); }, total);
  if (total > std::numeric_limits<Offset>::max()) {
    throw std::overflow_error("soma::side_table: the cells' sides overflow Offset; build with SOMA_OFFSET_64");
  }
  Kokkos::parallel_scan("soma::side_table::first", Range(0, cells), [&](const LO e, Offset& sum, const bool last) {
    sum += sides(e);
    if (last) t.first[static_cast<std::size_t>(e) + 1] = sum;
  });
  HostExec().fence();
  const auto ns = static_cast<std::size_t>(t.first[nc]);
  t.cell.resize(ns);
  t.key.resize(ns);
  std::vector<Offset> fill(nvs, 0);  // per least corner: its slots, then where the next goes
  Kokkos::parallel_for("soma::side_table::keys", Range(0, cells), [&](const LO e) {
    for (int s = 0; s < sides(e); ++s) {
      const auto i = static_cast<std::size_t>(t.first[static_cast<std::size_t>(e)] + s);
      if (dim == 1) {
        const LO v = m.vertex(1, e, s);
        t.key[i] = side_key(&v, 1);
      } else {
        const topology::Side sd = topology::side_of(m, dim, e, dim - 1, s);
        t.key[i] = side_key(sd.v, sd.n);
      }
      t.cell[i] = e;
      Kokkos::atomic_inc(&fill[static_cast<std::size_t>(t.key[i][0])]);
    }
  });
  HostExec().fence();
  t.start.assign(nvs + 1, 0);
  for (std::size_t v = 0; v < nvs; ++v) {
    t.start[v + 1] = t.start[v] + fill[v];
    fill[v] = t.start[v];
  }
  t.order.resize(ns);
  Kokkos::parallel_for("soma::side_table::order", Slots(0, static_cast<Offset>(ns)), [&](const Offset s) {
    const auto v = static_cast<std::size_t>(t.key[static_cast<std::size_t>(s)][0]);
    t.order[static_cast<std::size_t>(Kokkos::atomic_fetch_add(&fill[v], Offset{1}))] = s;
  });
  HostExec().fence();
  // Each least corner's slots by key, then slot: the same order however the
  // threads filled them.
  t.klass.resize(ns);
  t.count.resize(ns);
  Kokkos::parallel_for("soma::side_table::classes", Dynamic(0, nv), [&](const LO v) {
    const auto vi = static_cast<std::size_t>(v);
    const auto at = [&](Offset k) { return t.order[static_cast<std::size_t>(k)]; };
    std::sort(t.order.begin() + t.start[vi], t.order.begin() + t.start[vi + 1], [&](Offset a, Offset b) {
      const auto& ka = t.key[static_cast<std::size_t>(a)];
      const auto& kb = t.key[static_cast<std::size_t>(b)];
      return ka != kb ? ka < kb : a < b;
    });
    for (Offset lo = t.start[vi], hi = lo; lo < t.start[vi + 1]; lo = hi) {
      const auto& k = t.key[static_cast<std::size_t>(at(lo))];
      while (hi < t.start[vi + 1] && t.key[static_cast<std::size_t>(at(hi))] == k) ++hi;
      for (Offset j = lo; j < hi; ++j) {
        t.klass[static_cast<std::size_t>(at(j))] = lo;
        t.count[static_cast<std::size_t>(at(j))] = static_cast<LO>(hi - lo);
      }
    }
  });
  HostExec().fence();
  return t;
}

}  // namespace soma::detail
