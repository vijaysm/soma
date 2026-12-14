// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#include "soma/geom/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "soma/geom/eval.hpp"
#include "soma/geom/model_view.hpp"

namespace soma::geom {

std::int32_t ModelParts::add_geometry(Kind kind, int dim, std::span<const std::int32_t> iv, std::span<const Real> rv,
                                      const std::array<Real, 4>& range, std::uint8_t periodic, std::int32_t ref) {
  geom_kind.push_back(kind);
  geom_dim.push_back(static_cast<std::uint8_t>(dim));
  geom_ref.push_back(ref);
  geom_range.insert(geom_range.end(), range.begin(), range.end());
  geom_periodic.push_back(periodic);
  ints.insert(ints.end(), iv.begin(), iv.end());
  int_offsets.push_back(static_cast<std::int32_t>(ints.size()));
  reals.insert(reals.end(), rv.begin(), rv.end());
  real_offsets.push_back(static_cast<std::int32_t>(reals.size()));
  return static_cast<std::int32_t>(geom_kind.size()) - 1;
}

std::int32_t ModelParts::add_node(const std::array<Real, 3>& xyz, Real tol) {
  node_xyz.insert(node_xyz.end(), xyz.begin(), xyz.end());
  node_tol.push_back(tol);
  return static_cast<std::int32_t>(node_tol.size()) - 1;
}

std::int32_t ModelParts::add_edge(std::int32_t curve, std::int32_t n0, std::int32_t n1, Real t0, Real t1, Real tol) {
  edge_curve.push_back(curve);
  edge_type.push_back(curve < 0 ? EdgeType::degenerate : n0 == n1 ? EdgeType::one_node : EdgeType::two_nodes);
  edge_nodes.insert(edge_nodes.end(), {n0, n1});
  edge_range.insert(edge_range.end(), {t0, t1});
  edge_tol.push_back(tol);
  return static_cast<std::int32_t>(edge_curve.size()) - 1;
}

std::int32_t ModelParts::add_face(std::int32_t surface, int sense, const std::array<Real, 4>& uv_range,
                                  const std::vector<std::vector<Use>>& loops, Real tol) {
  face_surface.push_back(surface);
  face_sense.push_back(static_cast<std::int8_t>(sense));
  face_range.insert(face_range.end(), uv_range.begin(), uv_range.end());
  face_tol.push_back(tol);
  for (std::size_t l = 0; l < loops.size(); ++l) {
    loop_outer.push_back(l == 0 ? 1 : -1);
    for (const Use& u : loops[l]) {
      use_edge.push_back(u.edge);
      use_sense.push_back(u.sense);
      use_pcurve.push_back(u.pcurve);
    }
    loop_use_offsets.push_back(static_cast<std::int32_t>(use_edge.size()));
  }
  face_loop_offsets.push_back(static_cast<std::int32_t>(loop_outer.size()));
  return static_cast<std::int32_t>(face_surface.size()) - 1;
}

std::int32_t ModelParts::add_body(BodyType type, std::span<const std::int32_t> faces) {
  body_type.push_back(type);
  body_faces.insert(body_faces.end(), faces.begin(), faces.end());
  body_face_offsets.push_back(static_cast<std::int32_t>(body_faces.size()));
  return static_cast<std::int32_t>(body_type.size()) - 1;
}

namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("soma::geom::Model: " + what); }

template <class T>
void need(const std::vector<T>& v, std::size_t n, const char* name) {
  if (v.size() != n) {
    refuse(std::string(name) + " has " + std::to_string(v.size()) + " entries, not " + std::to_string(n));
  }
}

// offsets: size n + 1, from 0, never falling, ending at `total`.
void need_offsets(const std::vector<std::int32_t>& o, std::size_t n, std::size_t total, const char* name) {
  need(o, n + 1, name);
  if (o.front() != 0 || static_cast<std::size_t>(o.back()) != total) refuse(std::string(name) + " do not span their array");
  for (std::size_t i = 0; i + 1 < o.size(); ++i) {
    if (o[i + 1] < o[i]) refuse(std::string(name) + " fall at " + std::to_string(i));
  }
}

bool finite(std::span<const Real> v) {
  return std::all_of(v.begin(), v.end(), [](Real x) { return std::isfinite(x); });
}

bool is_curve_kind(Kind k) {
  return k == Kind::line || k == Kind::circle || k == Kind::ellipse || k == Kind::parabola || k == Kind::hyperbola ||
         k == Kind::bspline_curve || k == Kind::offset_curve;
}

bool is_surface_kind(Kind k) {
  switch (k) {
    case Kind::plane:
    case Kind::sphere:
    case Kind::cylinder:
    case Kind::cone:
    case Kind::torus:
    case Kind::revolution:
    case Kind::extrusion:
    case Kind::bspline_surface:
    case Kind::offset_surface:
      return true;
    default:
      return false;
  }
}

void check_knots(std::span<const Real> k, int degree, int ncp, const std::string& who) {
  if (degree < 1 || degree > max_degree) {
    refuse(who + ": degree " + std::to_string(degree) + " is not in [1, " + std::to_string(max_degree) + "]");
  }
  if (ncp <= degree) refuse(who + ": fewer control points than degree + 1");
  if (static_cast<int>(k.size()) != ncp + degree + 1) refuse(who + ": knots are not points + degree + 1");
  for (std::size_t i = 0; i + 1 < k.size(); ++i) {
    if (!(k[i + 1] >= k[i])) refuse(who + ": knots fall");
  }
  if (!(k[static_cast<std::size_t>(ncp)] > k[static_cast<std::size_t>(degree)])) refuse(who + ": an empty knot range");
}

void check_geometry(const ModelParts& p) {
  const std::size_t n = p.geom_kind.size();
  need(p.geom_dim, n, "geom_dim");
  need(p.geom_ref, n, "geom_ref");
  need(p.geom_range, 4 * n, "geom_range");
  need(p.geom_periodic, n, "geom_periodic");
  need_offsets(p.int_offsets, n, p.ints.size(), "int_offsets");
  need_offsets(p.real_offsets, n, p.reals.size(), "real_offsets");
  if (!finite(p.reals) || !finite(p.geom_range)) refuse("a geometry real is not finite");
  for (std::size_t g = 0; g < n; ++g) {
    const std::string who = "geometry " + std::to_string(g);
    const Kind k = p.geom_kind[g];
    const int dim = p.geom_dim[g];
    if (!is_curve_kind(k) && !is_surface_kind(k)) refuse(who + ": an unknown kind");
    if (dim != 2 && dim != 3) refuse(who + ": dimension not 2 or 3");
    if (is_surface_kind(k) && dim != 3) refuse(who + ": a surface of dimension 2");
    const std::span<const std::int32_t> iv(p.ints.data() + p.int_offsets[g],
                                           static_cast<std::size_t>(p.int_offsets[g + 1] - p.int_offsets[g]));
    const std::span<const Real> rv(p.reals.data() + p.real_offsets[g],
                                   static_cast<std::size_t>(p.real_offsets[g + 1] - p.real_offsets[g]));
    const std::int32_t ref = p.geom_ref[g];
    const bool refers = k == Kind::offset_curve || k == Kind::revolution || k == Kind::extrusion ||
                        k == Kind::offset_surface;
    if (refers != (ref >= 0)) refuse(who + ": a reference where none belongs, or none where one does");
    if (ref >= static_cast<std::int32_t>(n)) refuse(who + ": its reference is out of range");
    if (ref >= 0) {
      const Kind rk = p.geom_kind[static_cast<std::size_t>(ref)];
      const int rd = p.geom_dim[static_cast<std::size_t>(ref)];
      const bool ok = (k == Kind::offset_curve && is_curve_kind(rk) && rk != Kind::offset_curve && rd == dim) ||
                      ((k == Kind::revolution || k == Kind::extrusion) && is_curve_kind(rk) && rd == 3) ||
                      (k == Kind::offset_surface && is_surface_kind(rk) && rk != Kind::offset_surface);
      if (!ok) refuse(who + ": its reference is of the wrong kind");
    }
    std::size_t reals = 0;
    const std::size_t d = static_cast<std::size_t>(dim);
    switch (k) {
      case Kind::line: reals = 2 * d; break;
      case Kind::circle: reals = 3 * d + 1; break;
      case Kind::ellipse: reals = 3 * d + 2; break;
      case Kind::parabola: reals = 3 * d + 1; break;
      case Kind::hyperbola: reals = 3 * d + 2; break;
      case Kind::offset_curve: reals = dim == 3 ? 4 : 1; break;
      case Kind::plane: reals = 9; break;
      case Kind::sphere: reals = 10; break;
      case Kind::cylinder: reals = 13; break;
      case Kind::cone: reals = 14; break;
      case Kind::torus: reals = 14; break;
      case Kind::revolution: reals = 6; break;
      case Kind::extrusion: reals = 3; break;
      case Kind::offset_surface: reals = 1; break;
      case Kind::bspline_curve: {
        if (iv.size() != 4) refuse(who + ": a B-spline curve needs 4 integers");
        const bool rational = (iv[0] & rational_flag) != 0;
        if (iv[3] < 0 || iv[2] < 0) refuse(who + ": negative counts");
        check_knots(rv.first(std::min(rv.size(), static_cast<std::size_t>(iv[3]))), iv[1], iv[2], who);
        reals = static_cast<std::size_t>(iv[3]) + d * static_cast<std::size_t>(iv[2]) +
                (rational ? static_cast<std::size_t>(iv[2]) : 0);
        if (rational) {
          for (std::size_t i = reals - static_cast<std::size_t>(iv[2]); i < reals && i < rv.size(); ++i) {
            if (!(rv[i] > 0)) refuse(who + ": a weight is not positive");
          }
        }
        break;
      }
      case Kind::bspline_surface: {
        if (iv.size() != 7) refuse(who + ": a B-spline surface needs 7 integers");
        const bool rational = (iv[0] & rational_flag) != 0;
        for (const auto c : iv) {
          if (c < 0) refuse(who + ": negative counts");
        }
        const auto nku = static_cast<std::size_t>(iv[3]), nkv = static_cast<std::size_t>(iv[6]);
        if (rv.size() < nku + nkv) refuse(who + ": too few reals for its knots");
        check_knots(rv.first(nku), iv[1], iv[2], who + " (u)");
        check_knots(rv.subspan(nku, nkv), iv[4], iv[5], who + " (v)");
        const auto ncp = static_cast<std::size_t>(iv[2]) * static_cast<std::size_t>(iv[5]);
        reals = nku + nkv + 3 * ncp + (rational ? ncp : 0);
        if (rational && rv.size() == reals) {
          for (std::size_t i = reals - ncp; i < reals; ++i) {
            if (!(rv[i] > 0)) refuse(who + ": a weight is not positive");
          }
        }
        break;
      }
    }
    if (k != Kind::bspline_curve && k != Kind::bspline_surface && !iv.empty()) refuse(who + ": integers where none belong");
    if (rv.size() != reals) {
      refuse(who + ": " + std::to_string(rv.size()) + " reals, not " + std::to_string(reals));
    }
    const Real* r = p.geom_range.data() + 4 * g;
    if (!(r[1] >= r[0]) || (is_surface_kind(k) && !(r[3] >= r[2]))) refuse(who + ": a range that falls");
  }
}

void check_topology(const ModelParts& p) {
  const auto ng = static_cast<std::int32_t>(p.geom_kind.size());
  const auto geom_is = [&](std::int32_t g, bool surface, int dim) {
    return g >= 0 && g < ng && is_surface_kind(p.geom_kind[static_cast<std::size_t>(g)]) == surface &&
           p.geom_dim[static_cast<std::size_t>(g)] == dim;
  };
  const std::size_t nn = p.node_tol.size();
  need(p.node_xyz, 3 * nn, "node_xyz");
  if (!finite(p.node_xyz) || !finite(p.node_tol)) refuse("a node coordinate or tolerance is not finite");
  const std::size_t ne = p.edge_curve.size();
  need(p.edge_type, ne, "edge_type");
  need(p.edge_nodes, 2 * ne, "edge_nodes");
  need(p.edge_range, 2 * ne, "edge_range");
  need(p.edge_tol, ne, "edge_tol");
  if (!finite(p.edge_range) || !finite(p.edge_tol)) refuse("an edge range or tolerance is not finite");
  for (std::size_t e = 0; e < ne; ++e) {
    const std::string who = "edge " + std::to_string(e);
    const std::int32_t c = p.edge_curve[e];
    if (p.edge_type[e] == EdgeType::degenerate ? c != -1 : !geom_is(c, false, 3)) {
      refuse(who + ": its curve is not a 3D curve (or a degenerate edge has one)");
    }
    for (int k = 0; k < 2; ++k) {
      const auto n = p.edge_nodes[2 * e + static_cast<std::size_t>(k)];
      if (n < 0 || static_cast<std::size_t>(n) >= nn) refuse(who + ": a node out of range");
    }
    if (!(p.edge_range[2 * e + 1] >= p.edge_range[2 * e])) refuse(who + ": its range falls");
  }
  const std::size_t nf = p.face_surface.size();
  need(p.face_sense, nf, "face_sense");
  need(p.face_range, 4 * nf, "face_range");
  need(p.face_tol, nf, "face_tol");
  if (!finite(p.face_range) || !finite(p.face_tol)) refuse("a face range or tolerance is not finite");
  const std::size_t nl = p.loop_outer.size();
  need_offsets(p.face_loop_offsets, nf, nl, "face_loop_offsets");
  const std::size_t nu = p.use_edge.size();
  need_offsets(p.loop_use_offsets, nl, nu, "loop_use_offsets");
  need(p.use_sense, nu, "use_sense");
  need(p.use_pcurve, nu, "use_pcurve");
  for (std::size_t f = 0; f < nf; ++f) {
    const std::string who = "face " + std::to_string(f);
    if (!geom_is(p.face_surface[f], true, 3)) refuse(who + ": its surface is not a surface");
    if (p.face_sense[f] != 1 && p.face_sense[f] != -1) refuse(who + ": its sense is not +1 or -1");
    if (p.face_loop_offsets[f + 1] == p.face_loop_offsets[f]) refuse(who + ": no loop");
  }
  for (std::size_t l = 0; l < nl; ++l) {
    if (p.loop_outer[l] != 1 && p.loop_outer[l] != -1) refuse("loop " + std::to_string(l) + ": not outer or inner");
  }
  for (std::size_t k = 0; k < nu; ++k) {
    const std::string who = "edge use " + std::to_string(k);
    if (p.use_edge[k] < 0 || static_cast<std::size_t>(p.use_edge[k]) >= ne) refuse(who + ": an edge out of range");
    if (p.use_sense[k] != 1 && p.use_sense[k] != -1) refuse(who + ": its sense is not +1 or -1");
    if (p.use_pcurve[k] != -1 && !geom_is(p.use_pcurve[k], false, 2)) refuse(who + ": its pcurve is not a 2D curve");
  }
  const std::size_t nb = p.body_type.size();
  need_offsets(p.body_face_offsets, nb, p.body_faces.size(), "body_face_offsets");
  for (const auto f : p.body_faces) {
    if (f < 0 || static_cast<std::size_t>(f) >= nf) refuse("a body's face is out of range");
  }
}

// CSR of the transpose of a relation given as (from, to) pairs, each pair once.
void transpose(std::vector<std::pair<std::int32_t, std::int32_t>> pairs, std::size_t n,
               std::vector<std::int32_t>& offsets, std::vector<std::int32_t>& targets) {
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  offsets.assign(n + 1, 0);
  for (const auto& [a, b] : pairs) ++offsets[static_cast<std::size_t>(a) + 1];
  for (std::size_t i = 0; i < n; ++i) offsets[i + 1] += offsets[i];
  targets.resize(pairs.size());
  for (std::size_t i = 0; i < pairs.size(); ++i) targets[i] = pairs[i].second;
}

template <class Vec>
auto as_view(const Vec& v) {
  using T = std::remove_cvref_t<decltype(*v.data())>;
  if constexpr (std::is_enum_v<T>) {
    return UView1<std::uint8_t, Kokkos::HostSpace>(reinterpret_cast<const std::uint8_t*>(v.data()), v.size());
  } else {
    return UView1<T, Kokkos::HostSpace>(v.data(), v.size());
  }
}

// The parts as host views, without copies; the derived views left empty.
ModelView<Kokkos::HostSpace> parts_view(const ModelParts& p) {
  ModelView<Kokkos::HostSpace> m;
  m.num_geometry = static_cast<std::int32_t>(p.geom_kind.size());
  m.num_nodes = static_cast<std::int32_t>(p.node_tol.size());
  m.num_edges = static_cast<std::int32_t>(p.edge_curve.size());
  m.num_faces = static_cast<std::int32_t>(p.face_surface.size());
  m.num_loops = static_cast<std::int32_t>(p.loop_outer.size());
  m.num_bodies = static_cast<std::int32_t>(p.body_type.size());
  m.geom_kind = as_view(p.geom_kind);
  m.geom_dim = as_view(p.geom_dim);
  m.geom_periodic = as_view(p.geom_periodic);
  m.geom_ref = as_view(p.geom_ref);
  m.int_offsets = as_view(p.int_offsets);
  m.ints = as_view(p.ints);
  m.real_offsets = as_view(p.real_offsets);
  m.geom_range = as_view(p.geom_range);
  m.reals = as_view(p.reals);
  m.node_xyz = as_view(p.node_xyz);
  m.node_tol = as_view(p.node_tol);
  m.edge_curve = as_view(p.edge_curve);
  m.edge_nodes = as_view(p.edge_nodes);
  m.edge_type = as_view(p.edge_type);
  m.edge_range = as_view(p.edge_range);
  m.edge_tol = as_view(p.edge_tol);
  m.face_surface = as_view(p.face_surface);
  m.face_loop_offsets = as_view(p.face_loop_offsets);
  m.loop_use_offsets = as_view(p.loop_use_offsets);
  m.use_edge = as_view(p.use_edge);
  m.use_pcurve = as_view(p.use_pcurve);
  m.face_sense = as_view(p.face_sense);
  m.loop_outer = as_view(p.loop_outer);
  m.use_sense = as_view(p.use_sense);
  m.face_range = as_view(p.face_range);
  m.face_tol = as_view(p.face_tol);
  m.body_face_offsets = as_view(p.body_face_offsets);
  m.body_faces = as_view(p.body_faces);
  return m;
}

struct Box {
  std::array<Real, 6> b{std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::infinity(),
                        std::numeric_limits<Real>::infinity(), -std::numeric_limits<Real>::infinity(),
                        -std::numeric_limits<Real>::infinity(), -std::numeric_limits<Real>::infinity()};
  void add(const Vec3& p) {
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(p[c])) continue;
      b[static_cast<std::size_t>(c)] = std::min(b[static_cast<std::size_t>(c)], p[c]);
      b[static_cast<std::size_t>(c) + 3] = std::max(b[static_cast<std::size_t>(c) + 3], p[c]);
    }
  }
  // Widened by a fraction of its diagonal and by tol: sampled boxes are not
  // conservative between their samples.
  void pad(Real fraction, Real tol) {
    Real d2 = 0;
    for (std::size_t c = 0; c < 3; ++c) d2 += (b[c + 3] - b[c]) * (b[c + 3] - b[c]);
    const Real w = fraction * std::sqrt(d2) + tol;
    for (std::size_t c = 0; c < 3; ++c) {
      b[c] -= w;
      b[c + 3] += w;
    }
  }
  void into(std::vector<Real>& out) const { out.insert(out.end(), b.begin(), b.end()); }
};

constexpr Real box_pad = 0.02;
constexpr int box_samples = 32;

ModelDerived derive(const ModelParts& p) {
  ModelDerived d;
  // The parts alone, as views: enough to evaluate geometry.
  const ModelView<Kokkos::HostSpace> m = parts_view(p);

  // Trimming polygons, loop by loop.
  const std::size_t nl = p.loop_outer.size();
  for (std::size_t f = 0; f < p.face_surface.size(); ++f) {
    for (auto l = p.face_loop_offsets[f]; l < p.face_loop_offsets[f + 1]; ++l) {
      Real guess[2] = {detail::nan(), detail::nan()};
      for (auto k = p.loop_use_offsets[static_cast<std::size_t>(l)]; k < p.loop_use_offsets[static_cast<std::size_t>(l) + 1];
           ++k) {
        const auto ku = static_cast<std::size_t>(k);
        const std::int32_t e = p.use_edge[ku];
        const auto eu = static_cast<std::size_t>(e);
        const Real t0 = p.edge_range[2 * eu], t1 = p.edge_range[2 * eu + 1];
        const std::int32_t pc = p.use_pcurve[ku];
        if (pc < 0 && p.edge_curve[eu] < 0) continue;  // a pole with no pcurve: no extent in 3D to project
        for (int i = 0; i < trim_samples; ++i) {
          const Real a = static_cast<Real>(i) / trim_samples;
          const Real t = p.use_sense[ku] > 0 ? t0 + (t1 - t0) * a : t1 - (t1 - t0) * a;
          Real uv[2];
          if (pc >= 0) {
            const CurvePoint c = curve_point(m, pc, t);
            uv[0] = c.x.x;
            uv[1] = c.x.y;
          } else {
            edge_uv(m, static_cast<std::int32_t>(f), e, t, guess, uv);
          }
          d.loop_poly.insert(d.loop_poly.end(), {uv[0], uv[1]});
          guess[0] = uv[0];
          guess[1] = uv[1];
        }
      }
      d.loop_poly_offsets.push_back(static_cast<std::int32_t>(d.loop_poly.size() / 2));
    }
  }
  if (d.loop_poly_offsets.size() != nl + 1) refuse("internal: trimming polygons for every loop");
  if (!finite(d.loop_poly)) refuse("a trimming polygon point is not finite (a pcurve or projection failed)");

  // Edges at each node, faces on each edge.
  std::vector<std::pair<std::int32_t, std::int32_t>> ne, ef;
  for (std::size_t e = 0; e < p.edge_curve.size(); ++e) {
    for (int k = 0; k < 2; ++k) ne.emplace_back(p.edge_nodes[2 * e + static_cast<std::size_t>(k)], static_cast<std::int32_t>(e));
  }
  transpose(std::move(ne), p.node_tol.size(), d.node_edge_offsets, d.node_edges);
  for (std::size_t f = 0; f < p.face_surface.size(); ++f) {
    for (auto l = p.face_loop_offsets[f]; l < p.face_loop_offsets[f + 1]; ++l) {
      for (auto k = p.loop_use_offsets[static_cast<std::size_t>(l)]; k < p.loop_use_offsets[static_cast<std::size_t>(l) + 1];
           ++k) {
        ef.emplace_back(p.use_edge[static_cast<std::size_t>(k)], static_cast<std::int32_t>(f));
      }
    }
  }
  // A seam: one face, using the edge twice.
  d.edge_seam.assign(p.edge_curve.size(), 0);
  {
    std::vector<int> uses(p.edge_curve.size(), 0);
    for (const auto& [e, f] : ef) ++uses[static_cast<std::size_t>(e)];
    transpose(std::move(ef), p.edge_curve.size(), d.edge_face_offsets, d.edge_faces);
    for (std::size_t e = 0; e < p.edge_curve.size(); ++e) {
      const bool one_face = d.edge_face_offsets[e + 1] - d.edge_face_offsets[e] == 1;
      d.edge_seam[e] = one_face && uses[e] == 2 ? 1 : 0;
    }
  }

  // Boxes.
  Box all;
  for (std::size_t n = 0; n < p.node_tol.size(); ++n) {
    Box b;
    const Vec3 x{p.node_xyz[3 * n], p.node_xyz[3 * n + 1], p.node_xyz[3 * n + 2]};
    b.add(x);
    b.pad(0, p.node_tol[n]);
    b.into(d.node_box);
    all.add(x);
  }
  for (std::size_t e = 0; e < p.edge_curve.size(); ++e) {
    Box b;
    for (int k = 0; k < 2; ++k) {
      const auto n = static_cast<std::size_t>(p.edge_nodes[2 * e + static_cast<std::size_t>(k)]);
      b.add({p.node_xyz[3 * n], p.node_xyz[3 * n + 1], p.node_xyz[3 * n + 2]});
    }
    if (p.edge_curve[e] >= 0) {
      const Real t0 = p.edge_range[2 * e], t1 = p.edge_range[2 * e + 1];
      for (int i = 0; i <= box_samples; ++i) b.add(curve_point(m, p.edge_curve[e], t0 + (t1 - t0) * i / box_samples).x);
    }
    b.pad(box_pad, p.edge_tol[e]);
    b.into(d.edge_box);
    all.add({b.b[0], b.b[1], b.b[2]});
    all.add({b.b[3], b.b[4], b.b[5]});
  }
  for (std::size_t f = 0; f < p.face_surface.size(); ++f) {
    Box b;
    const Real* r = p.face_range.data() + 4 * f;
    for (int j = 0; j <= box_samples; ++j) {
      for (int i = 0; i <= box_samples; ++i) {
        b.add(surface_point(m, p.face_surface[f], r[0] + (r[1] - r[0]) * i / box_samples,
                            r[2] + (r[3] - r[2]) * j / box_samples)
                  .x);
      }
    }
    b.pad(box_pad, p.face_tol[f]);
    b.into(d.face_box);
    all.add({b.b[0], b.b[1], b.b[2]});
    all.add({b.b[3], b.b[4], b.b[5]});
  }
  if (p.node_tol.empty() && p.edge_curve.empty() && p.face_surface.empty()) {
    all.b = {0, 0, 0, 0, 0, 0};
  }
  d.box = all.b;
  return d;
}

}  // namespace

Model::Model(ModelParts parts) : parts_(std::move(parts)) {
  check_geometry(parts_);
  check_topology(parts_);
  derived_ = derive(parts_);
}

std::int32_t Model::count(int d) const {
  switch (d) {
    case 0: return num_nodes();
    case 1: return num_edges();
    case 2: return num_faces();
    case 3: return num_bodies();
    default: throw std::out_of_range("soma::geom::Model::count: dimension " + std::to_string(d) + " is not in [0, 3]");
  }
}

Real Model::size() const noexcept {
  const auto& b = derived_.box;
  return std::sqrt((b[3] - b[0]) * (b[3] - b[0]) + (b[4] - b[1]) * (b[4] - b[1]) + (b[5] - b[2]) * (b[5] - b[2]));
}

ModelView<Kokkos::HostSpace> host_view(const Model& model) {
  const auto& d = model.derived();
  ModelView<Kokkos::HostSpace> m = parts_view(model.parts());
  m.loop_poly_offsets = as_view(d.loop_poly_offsets);
  m.loop_poly = as_view(d.loop_poly);
  m.node_edge_offsets = as_view(d.node_edge_offsets);
  m.node_edges = as_view(d.node_edges);
  m.edge_face_offsets = as_view(d.edge_face_offsets);
  m.edge_faces = as_view(d.edge_faces);
  m.edge_seam = as_view(d.edge_seam);
  m.node_box = as_view(d.node_box);
  m.edge_box = as_view(d.edge_box);
  m.face_box = as_view(d.face_box);
  return m;
}

// ---------------------------------------------------------------------------
// Bytes.

namespace {

constexpr char magic[8] = {'S', 'O', 'M', 'A', 'G', 'E', 'O', 'M'};
constexpr std::uint32_t version = 1;

class Writer {
 public:
  template <class T>
  void raw(const T& v) {
    const auto* b = reinterpret_cast<const std::byte*>(&v);
    out.insert(out.end(), b, b + sizeof(T));
  }
  template <class T>
  void array(const std::vector<T>& v) {
    raw(static_cast<std::uint64_t>(v.size()));
    const auto* b = reinterpret_cast<const std::byte*>(v.data());
    out.insert(out.end(), b, b + v.size() * sizeof(T));
  }
  std::vector<std::byte> out;
};

class Reader {
 public:
  explicit Reader(std::span<const std::byte> in) : in_(in) {}
  template <class T>
  T raw() {
    T v;
    take(&v, sizeof(T));
    return v;
  }
  template <class T>
  void array(std::vector<T>& v) {
    const auto n = raw<std::uint64_t>();
    if (n > (in_.size() - at_) / sizeof(T)) throw std::invalid_argument("soma::geom::from_bytes: cut short");
    v.resize(static_cast<std::size_t>(n));
    take(v.data(), v.size() * sizeof(T));
  }
  [[nodiscard]] bool done() const { return at_ == in_.size(); }

 private:
  void take(void* to, std::size_t n) {
    if (n > in_.size() - at_) throw std::invalid_argument("soma::geom::from_bytes: cut short");
    if (n > 0) std::memcpy(to, in_.data() + at_, n);
    at_ += n;
  }
  std::span<const std::byte> in_;
  std::size_t at_ = 0;
};

// Every part, in one order for writing and reading.
template <class Io, class Parts>
void each_part(Io& io, Parts& p) {
  io.array(p.geom_kind);
  io.array(p.geom_dim);
  io.array(p.geom_ref);
  io.array(p.geom_range);
  io.array(p.geom_periodic);
  io.array(p.int_offsets);
  io.array(p.ints);
  io.array(p.real_offsets);
  io.array(p.reals);
  io.array(p.node_xyz);
  io.array(p.node_tol);
  io.array(p.edge_curve);
  io.array(p.edge_type);
  io.array(p.edge_nodes);
  io.array(p.edge_range);
  io.array(p.edge_tol);
  io.array(p.face_surface);
  io.array(p.face_sense);
  io.array(p.face_range);
  io.array(p.face_tol);
  io.array(p.face_loop_offsets);
  io.array(p.loop_outer);
  io.array(p.loop_use_offsets);
  io.array(p.use_edge);
  io.array(p.use_sense);
  io.array(p.use_pcurve);
  io.array(p.body_type);
  io.array(p.body_face_offsets);
  io.array(p.body_faces);
}

}  // namespace

std::vector<std::byte> to_bytes(const Model& model) {
  Writer w;
  for (const char c : magic) w.raw(c);
  w.raw(version);
  each_part(w, model.parts());
  return std::move(w.out);
}

Model from_bytes(std::span<const std::byte> bytes) {
  Reader r(bytes);
  for (const char c : magic) {
    if (r.raw<char>() != c) throw std::invalid_argument("soma::geom::from_bytes: not a SOMA geometry model");
  }
  if (r.raw<std::uint32_t>() != version) throw std::invalid_argument("soma::geom::from_bytes: an unknown version");
  ModelParts p;
  each_part(r, p);
  if (!r.done()) throw std::invalid_argument("soma::geom::from_bytes: bytes left over");
  for (const auto k : p.geom_kind) {
    if (!is_curve_kind(k) && !is_surface_kind(k)) throw std::invalid_argument("soma::geom::from_bytes: an unknown kind");
  }
  for (const auto t : p.edge_type) {
    if (static_cast<std::uint8_t>(t) > 2) throw std::invalid_argument("soma::geom::from_bytes: an unknown edge type");
  }
  for (const auto t : p.body_type) {
    if (static_cast<std::uint8_t>(t) > 2) throw std::invalid_argument("soma::geom::from_bytes: an unknown body type");
  }
  return Model(std::move(p));
}

std::uint64_t digest(const Model& model) {
  std::uint64_t h = 0xcbf29ce484222325ULL;
  for (const std::byte b : to_bytes(model)) {
    h ^= static_cast<std::uint64_t>(b);
    h *= 0x100000001b3ULL;
  }
  return h;
}

Model replicate(const Comm& comm, const Model& model, int root) {
  std::vector<std::byte> bytes;
  if (comm.rank() == root) bytes = to_bytes(model);
  std::uint64_t n = bytes.size();
  comm.bcast(std::span<std::uint64_t>(&n, 1), root);
  bytes.resize(static_cast<std::size_t>(n));
  comm.bcast_bytes(std::span<std::byte>(bytes), root);
  if (comm.rank() == root) return model;
  return from_bytes(bytes);
}

}  // namespace soma::geom
