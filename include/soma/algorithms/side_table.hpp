// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_ALGORITHMS_SIDE_TABLE_HPP_
#define SOMA_ALGORITHMS_SIDE_TABLE_HPP_

/// \file
/// Every side of dimension dim - 1 of every cell a rank holds, matched by its
/// corners: which sides one cell alone has (the skin, and the sides between
/// coarse and fine cells), and the cell across each other side. Built once,
/// in parallel on the host, for FemSpace's and FvSpace's setup.

#include <array>
#include <cstddef>
#include <vector>

#include <Kokkos_Core.hpp>

#include "soma/core/mesh.hpp"
#include "soma/core/types.hpp"

namespace soma::detail {

/// Host only, not collective. A slot is a (cell, side) pair, numbered cell by
/// cell in side order; a class is the slots of one key (a side's corners,
/// sorted). All the results are deterministic: none depends on the number of
/// threads.
struct SideTable {
  using Key = std::array<LO, 4>;  ///< a side's corners, sorted, -1 padded

  std::vector<Offset> first;  ///< per cell + 1: its first slot
  std::vector<LO> cell;       ///< per slot: its cell
  std::vector<Key> key;       ///< per slot
  std::vector<Offset> start;  ///< per vertex + 1: its slots in `order`, by least corner
  std::vector<Offset> order;  ///< slots by least corner, then key, then slot
  std::vector<Offset> klass;  ///< per slot: where its class starts in `order`
  std::vector<LO> count;      ///< per slot: the slots in its class

  [[nodiscard]] Offset slot(LO e, int s) const { return first[static_cast<std::size_t>(e)] + s; }
  [[nodiscard]] Offset slots() const { return static_cast<Offset>(key.size()); }
  /// One cell's side alone has this key.
  [[nodiscard]] bool once(Offset slot) const { return count[static_cast<std::size_t>(slot)] == 1; }
  /// The slots of key k, 0 for none.
  [[nodiscard]] LO count_of(const Key& k) const;
  /// The other cell with the side of `slot` than e: -1 for none, -2 for more
  /// than one.
  [[nodiscard]] LO other(Offset slot, LO e) const;
};

/// The sides of the cells of `mesh` (points for dim 1).
SideTable side_table(const Mesh<Kokkos::HostSpace>& mesh);

/// The key of a side of corners v[0, n): the first n <= 4 of them, sorted.
SideTable::Key side_key(const LO* v, int n);

}  // namespace soma::detail

#endif  // SOMA_ALGORITHMS_SIDE_TABLE_HPP_
