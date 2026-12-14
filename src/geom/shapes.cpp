// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#include "soma/geom/shapes.hpp"

#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace soma::geom {

namespace {

using V3 = std::array<Real, 3>;
using Use = ModelParts::Use;

constexpr Real pi = std::numbers::pi;
const Real s2 = std::sqrt(Real{2}) / 2;

V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }

// The quadratic rational full circle (Piegl and Tiller, 7.3): nine points of
// the unit square's corners and mid-sides, knots at quarters.
const std::array<std::array<Real, 2>, 9> circle_cp{
    {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}, {1, 0}}};
const std::array<Real, 9> circle_w{1, s2, 1, s2, 1, s2, 1, s2, 1};
const std::vector<Real> circle_knots{0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1};

std::int32_t line(ModelParts& p, std::span<const Real> point, std::span<const Real> dir, Real t0, Real t1) {
  std::vector<Real> r(point.begin(), point.end());
  r.insert(r.end(), dir.begin(), dir.end());
  return p.add_geometry(Kind::line, static_cast<int>(point.size()), {}, r, {t0, t1, 0, 0}, 0);
}

std::int32_t line2(ModelParts& p, Real px, Real py, Real dx, Real dy, Real t0, Real t1) {
  const Real pt[2] = {px, py}, d[2] = {dx, dy};
  return line(p, pt, d, t0, t1);
}

// Circle c + r (cos t x + sin t y) in dim coordinates.
std::int32_t circle(ModelParts& p, std::span<const Real> c, std::span<const Real> x, std::span<const Real> y, Real r) {
  std::vector<Real> v(c.begin(), c.end());
  v.insert(v.end(), x.begin(), x.end());
  v.insert(v.end(), y.begin(), y.end());
  v.push_back(r);
  return p.add_geometry(Kind::circle, static_cast<int>(c.size()), {}, v, {0, 2 * pi, 0, 0}, 1);
}

// The rational circle c + r (a x + b y), (a, b) the unit circle's points, in
// dim coordinates; t in [0, 1].
std::int32_t nurbs_circle(ModelParts& p, std::span<const Real> c, std::span<const Real> x, std::span<const Real> y,
                          Real r) {
  const auto dim = c.size();
  std::vector<Real> v = circle_knots;
  for (const auto& q : circle_cp) {
    for (std::size_t k = 0; k < dim; ++k) v.push_back(c[k] + r * (q[0] * x[k] + q[1] * y[k]));
  }
  v.insert(v.end(), circle_w.begin(), circle_w.end());
  const std::int32_t iv[4] = {rational_flag, 2, 9, 12};
  return p.add_geometry(Kind::bspline_curve, static_cast<int>(dim), iv, v, {0, 1, 0, 0}, 1);
}

void check_positive(Real x, const char* who, const char* what) {
  if (!(x > 0) || !std::isfinite(x)) {
    throw std::invalid_argument(std::string(who) + ": the " + what + " must be positive and finite");
  }
}

}  // namespace

Model sphere_model(Real radius, const ShapeOptions& o) {
  check_positive(radius, "soma::geom::sphere_model", "radius");
  const V3 c = o.center;
  const Real tol = o.tolerance;
  ModelParts p;
  const std::int32_t south = p.add_node(add(c, {0, 0, -radius}), tol);
  const std::int32_t north = p.add_node(add(c, {0, 0, radius}), tol);
  // The profile, south to north through +x: (rho, z) and weights.
  const std::array<std::array<Real, 2>, 5> prof{{{0, -radius}, {radius, -radius}, {radius, 0}, {radius, radius}, {0, radius}}};
  const std::array<Real, 5> prof_w{1, s2, 1, s2, 1};
  const std::vector<Real> prof_knots{0, 0, 0, 0.5, 0.5, 1, 1, 1};
  std::int32_t surface = 0, seam = 0;
  Real u1 = 2 * pi, v0 = -pi / 2, v1 = pi / 2;
  if (!o.rational) {
    const Real s[10] = {c[0], c[1], c[2], 1, 0, 0, 0, 1, 0, radius};
    surface = p.add_geometry(Kind::sphere, 3, {}, s, {0, 2 * pi, -pi / 2, pi / 2}, 1);
    const Real x[3] = {1, 0, 0}, z[3] = {0, 0, 1};
    seam = circle(p, c, x, z, radius);
  } else {
    u1 = 1;
    v0 = 0;
    v1 = 1;
    std::vector<Real> r = circle_knots;
    r.insert(r.end(), prof_knots.begin(), prof_knots.end());
    std::vector<Real> w;
    for (std::size_t j = 0; j < prof.size(); ++j) {
      for (std::size_t i = 0; i < circle_cp.size(); ++i) {
        r.insert(r.end(), {c[0] + prof[j][0] * circle_cp[i][0], c[1] + prof[j][0] * circle_cp[i][1], c[2] + prof[j][1]});
        w.push_back(circle_w[i] * prof_w[j]);
      }
    }
    r.insert(r.end(), w.begin(), w.end());
    const std::int32_t iv[7] = {rational_flag, 2, 9, 12, 2, 5, 8};
    surface = p.add_geometry(Kind::bspline_surface, 3, iv, r, {0, 1, 0, 1}, 1);
    std::vector<Real> m = prof_knots;
    for (const auto& q : prof) m.insert(m.end(), {c[0] + q[0], c[1], c[2] + q[1]});
    m.insert(m.end(), prof_w.begin(), prof_w.end());
    const std::int32_t mv[4] = {rational_flag, 2, 5, 8};
    seam = p.add_geometry(Kind::bspline_curve, 3, mv, m, {0, 1, 0, 0}, 0);
  }
  const std::int32_t e_seam = p.add_edge(seam, south, north, v0, v1, tol);
  const std::int32_t e_south = p.add_edge(-1, south, south, 0, u1, tol);
  const std::int32_t e_north = p.add_edge(-1, north, north, 0, u1, tol);
  const std::int32_t pc_south = line2(p, 0, v0, 1, 0, 0, u1);
  const std::int32_t pc_east = line2(p, u1, 0, 0, 1, v0, v1);
  const std::int32_t pc_north = line2(p, 0, v1, 1, 0, 0, u1);
  const std::int32_t pc_west = line2(p, 0, 0, 0, 1, v0, v1);
  const std::int32_t f = p.add_face(surface, 1, {0, u1, v0, v1},
                                    {{{e_south, 1, pc_south}, {e_seam, 1, pc_east}, {e_north, -1, pc_north},
                                      {e_seam, -1, pc_west}}},
                                    tol);
  const std::int32_t faces[1] = {f};
  p.add_body(BodyType::solid, faces);
  return Model(std::move(p));
}

Model box_model(const std::array<Real, 3>& lo, const std::array<Real, 3>& hi, Real tol) {
  for (std::size_t k = 0; k < 3; ++k) {
    if (!(lo[k] < hi[k]) || !std::isfinite(lo[k]) || !std::isfinite(hi[k])) {
      throw std::invalid_argument("soma::geom::box_model: lo must be below hi in every coordinate");
    }
  }
  ModelParts p;
  // Node i + 2 j + 4 k at (lo or hi in x, y, z).
  std::array<V3, 8> at{};
  for (int n = 0; n < 8; ++n) {
    at[static_cast<std::size_t>(n)] = {n & 1 ? hi[0] : lo[0], n & 2 ? hi[1] : lo[1], n & 4 ? hi[2] : lo[2]};
    p.add_node(at[static_cast<std::size_t>(n)], tol);
  }
  // Edges along each axis, from the lower node to the upper.
  std::map<std::pair<int, int>, std::int32_t> edge;
  for (int a = 0; a < 3; ++a) {
    for (int n = 0; n < 8; ++n) {
      if ((n >> a) & 1) continue;
      const int m = n | (1 << a);
      Real d[3] = {0, 0, 0};
      d[a] = 1;
      const auto& from = at[static_cast<std::size_t>(n)];
      const Real len = hi[static_cast<std::size_t>(a)] - lo[static_cast<std::size_t>(a)];
      const std::int32_t g = line(p, from, d, 0, len);
      edge[{n, m}] = p.add_edge(g, n, m, 0, len, tol);
    }
  }
  std::vector<std::int32_t> faces;
  for (int a = 0; a < 3; ++a) {
    for (const int side : {-1, 1}) {
      // (x, y) axes so that x X y is the outward normal.
      const int b = (a + 1) % 3, c = (a + 2) % 3;
      const int xa = side > 0 ? b : c, ya = side > 0 ? c : b;
      Real x[3] = {0, 0, 0}, y[3] = {0, 0, 0};
      x[xa] = 1;
      y[ya] = 1;
      V3 o = lo;
      if (side > 0) o[static_cast<std::size_t>(a)] = hi[static_cast<std::size_t>(a)];
      const Real lx = hi[static_cast<std::size_t>(xa)] - lo[static_cast<std::size_t>(xa)];
      const Real ly = hi[static_cast<std::size_t>(ya)] - lo[static_cast<std::size_t>(ya)];
      const Real s[9] = {o[0], o[1], o[2], x[0], x[1], x[2], y[0], y[1], y[2]};
      const std::int32_t g = p.add_geometry(Kind::plane, 3, {}, s, {0, lx, 0, ly}, 0);
      // The face's corners in (u, v) order (0,0), (lx,0), (lx,ly), (0,ly), as nodes.
      const int base = side > 0 ? 1 << a : 0;
      const int corner[4] = {base, base | (1 << xa), base | (1 << xa) | (1 << ya), base | (1 << ya)};
      std::vector<Use> loop;
      for (int i = 0; i < 4; ++i) {
        const int n = corner[i], m = corner[(i + 1) % 4];
        const auto it = edge.find({std::min(n, m), std::max(n, m)});
        loop.push_back({it->second, static_cast<std::int8_t>(n < m ? 1 : -1), -1});
      }
      faces.push_back(p.add_face(g, 1, {0, lx, 0, ly}, {loop}, tol));
    }
  }
  p.add_body(BodyType::solid, faces);
  return Model(std::move(p));
}

Model cylinder_model(Real radius, Real height, const ShapeOptions& o) {
  check_positive(radius, "soma::geom::cylinder_model", "radius");
  check_positive(height, "soma::geom::cylinder_model", "height");
  const V3 c = o.center, top = add(c, {0, 0, height});
  const Real tol = o.tolerance;
  ModelParts p;
  const std::int32_t n0 = p.add_node(add(c, {radius, 0, 0}), tol);
  const std::int32_t n1 = p.add_node(add(top, {radius, 0, 0}), tol);
  const Real X[3] = {1, 0, 0}, Y[3] = {0, 1, 0};
  std::int32_t side = 0, bottom = 0, upper = 0;
  Real u1 = 2 * pi;
  if (!o.rational) {
    const Real s[13] = {c[0], c[1], c[2], 1, 0, 0, 0, 1, 0, 0, 0, 1, radius};
    side = p.add_geometry(Kind::cylinder, 3, {}, s, {0, 2 * pi, 0, height}, 1);
    bottom = circle(p, c, X, Y, radius);
    upper = circle(p, top, X, Y, radius);
  } else {
    u1 = 1;
    std::vector<Real> r = circle_knots;
    r.insert(r.end(), {0, 0, height, height});
    std::vector<Real> w;
    for (int j = 0; j < 2; ++j) {
      for (std::size_t i = 0; i < circle_cp.size(); ++i) {
        r.insert(r.end(), {c[0] + radius * circle_cp[i][0], c[1] + radius * circle_cp[i][1], c[2] + j * height});
        w.push_back(circle_w[i]);
      }
    }
    r.insert(r.end(), w.begin(), w.end());
    const std::int32_t iv[7] = {rational_flag, 2, 9, 12, 1, 2, 4};
    side = p.add_geometry(Kind::bspline_surface, 3, iv, r, {0, 1, 0, height}, 1);
    bottom = nurbs_circle(p, c, X, Y, radius);
    upper = nurbs_circle(p, top, X, Y, radius);
  }
  const Real Z[3] = {0, 0, 1};
  const std::int32_t seam_g = line(p, std::span<const Real>(p.node_xyz.data(), 3), Z, 0, height);
  const std::int32_t e_bottom = p.add_edge(bottom, n0, n0, 0, u1, tol);
  const std::int32_t e_top = p.add_edge(upper, n1, n1, 0, u1, tol);
  const std::int32_t e_seam = p.add_edge(seam_g, n0, n1, 0, height, tol);
  const std::int32_t pc_b = line2(p, 0, 0, 1, 0, 0, u1);
  const std::int32_t pc_e = line2(p, u1, 0, 0, 1, 0, height);
  const std::int32_t pc_t = line2(p, 0, height, 1, 0, 0, u1);
  const std::int32_t pc_w = line2(p, 0, 0, 0, 1, 0, height);
  std::vector<std::int32_t> faces;
  faces.push_back(p.add_face(side, 1, {0, u1, 0, height},
                             {{{e_bottom, 1, pc_b}, {e_seam, 1, pc_e}, {e_top, -1, pc_t}, {e_seam, -1, pc_w}}}, tol));
  // Caps: the bottom one seen from below, (u, v) = (x, -y) about the centre.
  const Real o2[2] = {0, 0}, x2[2] = {1, 0}, yd[2] = {0, -1}, yu[2] = {0, 1};
  const Real sb[9] = {c[0], c[1], c[2], 1, 0, 0, 0, -1, 0};
  const Real st[9] = {top[0], top[1], top[2], 1, 0, 0, 0, 1, 0};
  const std::int32_t pb = p.add_geometry(Kind::plane, 3, {}, sb, {-radius, radius, -radius, radius}, 0);
  const std::int32_t pt = p.add_geometry(Kind::plane, 3, {}, st, {-radius, radius, -radius, radius}, 0);
  const std::int32_t pcb = o.rational ? nurbs_circle(p, o2, x2, yd, radius) : circle(p, o2, x2, yd, radius);
  const std::int32_t pct = o.rational ? nurbs_circle(p, o2, x2, yu, radius) : circle(p, o2, x2, yu, radius);
  faces.push_back(p.add_face(pb, 1, {-radius, radius, -radius, radius}, {{{e_bottom, -1, pcb}}}, tol));
  faces.push_back(p.add_face(pt, 1, {-radius, radius, -radius, radius}, {{{e_top, 1, pct}}}, tol));
  p.add_body(BodyType::solid, faces);
  return Model(std::move(p));
}

}  // namespace soma::geom
