// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_GEOM_EVAL_HPP_
#define SOMA_GEOM_EVAL_HPP_

/// \file
/// Evaluation and inverse evaluation of a model's geometry, callable in host
/// code and in kernels alike (every function is KOKKOS_INLINE_FUNCTION and
/// takes a ModelView by value or reference):
///
/// ```
///   const auto g = model.view();                         // DeviceModel
///   soma::geom::SurfacePoint s = soma::geom::face_point(g, f, u, v);    // S, S_u, ..., S_vv
///   soma::geom::Projection q = soma::geom::project_face(g, f, x, guess); // (u, v), point, distance
/// ```
///
/// Curves give the point and its first two derivatives in t, surfaces the
/// point and its derivatives in (u, v) to second order. B-splines follow
/// Piegl and Tiller (The NURBS Book, algorithms A2.1, A2.3, A3.2, A3.6, A4.2,
/// A4.4); the analytic kinds the layouts of soma/geom/model.hpp. Offset
/// curves and surfaces have exact points and first derivatives; their second
/// derivatives are central differences of the first.
///
/// Inverse evaluation is a damped Newton method on half the squared distance
/// (Levenberg-Marquardt where the Hessian is not positive definite, at a
/// sphere's poles, say), from a guess, inside the parameter range or wrapped
/// into it where the geometry is periodic. Without a guess (a NaN), it starts
/// from the nearest of a fixed grid of seeds. Results are deterministic: the
/// same inputs give the same bits in any space whose compiler rounds alike
/// (a SOMA_REPRODUCIBLE build).
///
/// A face's trimmed region is tested on the polygons Model derives from its
/// loops (trim_samples points per edge use): exact for faces bounded by lines
/// in (u, v), within the polygons' chords otherwise.

#include <cstdint>

#include <Kokkos_Core.hpp>

#include "soma/core/types.hpp"
#include "soma/geom/model.hpp"
#include "soma/geom/model_view.hpp"

namespace soma::geom {

struct Vec3 {
  Real x = 0, y = 0, z = 0;
  KOKKOS_INLINE_FUNCTION Real operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
KOKKOS_INLINE_FUNCTION Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
KOKKOS_INLINE_FUNCTION Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
KOKKOS_INLINE_FUNCTION Vec3 operator*(Real s, const Vec3& a) { return {s * a.x, s * a.y, s * a.z}; }
KOKKOS_INLINE_FUNCTION Real dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
KOKKOS_INLINE_FUNCTION Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
KOKKOS_INLINE_FUNCTION Real norm(const Vec3& a) { return Kokkos::sqrt(dot(a, a)); }

/// A curve's point and derivatives in t (z = 0 for a pcurve).
struct CurvePoint {
  Vec3 x, d1, d2;
};

/// A surface's point and derivatives: S, S_u, S_v, S_uu, S_uv, S_vv.
struct SurfacePoint {
  Vec3 x, su, sv, suu, suv, svv;
};

/// The result of an inverse evaluation. status: 0 converged, 1 stopped at
/// the iteration limit (the best point found), 2 failed (no finite point).
struct Projection {
  Real t[2] = {0, 0};  ///< t, or (u, v)
  Vec3 x;              ///< the point found
  Real dist = 0;       ///< from the point asked
  int status = 2;
  std::int32_t edge = -1;  ///< project_face: the edge whose point it is, if on the boundary
};

namespace detail {

KOKKOS_INLINE_FUNCTION Real nan() { return Kokkos::Experimental::quiet_NaN<Real>::value; }

/// x wrapped into [lo, lo + period).
KOKKOS_INLINE_FUNCTION Real wrap(Real x, Real lo, Real period) {
  return x - period * Kokkos::floor((x - lo) / period);
}

KOKKOS_INLINE_FUNCTION Real clamp(Real x, Real lo, Real hi) { return x < lo ? lo : x > hi ? hi : x; }

/// A1 of Piegl and Tiller (A2.1): the knot span holding t, in [p, n - 1].
KOKKOS_INLINE_FUNCTION int find_span(int n, int p, Real t, const Real* knots) {
  if (t >= knots[n]) {
    int s = n - 1;
    while (s > p && knots[s] == knots[s + 1]) --s;
    return s;
  }
  if (t <= knots[p]) {
    int s = p;
    while (s < n - 1 && knots[s] == knots[s + 1]) ++s;
    return s;
  }
  int lo = p, hi = n;
  int mid = (lo + hi) / 2;
  while (t < knots[mid] || t >= knots[mid + 1]) {
    if (t < knots[mid]) {
      hi = mid;
    } else {
      lo = mid;
    }
    mid = (lo + hi) / 2;
  }
  return mid;
}

/// A2.3: the non-zero basis functions at t and their derivatives up to nd
/// (<= 2): ders[k][j], k the order, j from 0 to p.
KOKKOS_INLINE_FUNCTION void basis_ders(int span, Real t, int p, const Real* knots, int nd,
                                       Real (&ders)[3][max_degree + 1]) {
  Real ndu[max_degree + 1][max_degree + 1];
  Real left[max_degree + 1], right[max_degree + 1];
  ndu[0][0] = 1;
  for (int j = 1; j <= p; ++j) {
    left[j] = t - knots[span + 1 - j];
    right[j] = knots[span + j] - t;
    Real saved = 0;
    for (int r = 0; r < j; ++r) {
      ndu[j][r] = right[r + 1] + left[j - r];
      const Real temp = ndu[r][j - 1] / ndu[j][r];
      ndu[r][j] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    ndu[j][j] = saved;
  }
  for (int j = 0; j <= p; ++j) ders[0][j] = ndu[j][p];
  for (int k = 1; k <= 2; ++k) {
    for (int j = 0; j <= p; ++j) ders[k][j] = 0;
  }
  Real a[2][max_degree + 1];
  for (int r = 0; r <= p; ++r) {
    int s1 = 0, s2 = 1;
    a[0][0] = 1;
    for (int k = 1; k <= nd && k <= p; ++k) {
      Real d = 0;
      const int rk = r - k, pk = p - k;
      if (r >= k) {
        a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
        d = a[s2][0] * ndu[rk][pk];
      }
      const int j1 = rk >= -1 ? 1 : -rk;
      const int j2 = r - 1 <= pk ? k - 1 : p - r;
      for (int j = j1; j <= j2; ++j) {
        a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
        d += a[s2][j] * ndu[rk + j][pk];
      }
      if (r <= pk) {
        a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
        d += a[s2][k] * ndu[r][pk];
      }
      ders[k][r] = d;
      const int tmp = s1;
      s1 = s2;
      s2 = tmp;
    }
  }
  int r = p;
  for (int k = 1; k <= nd && k <= p; ++k) {
    for (int j = 0; j <= p; ++j) ders[k][j] *= r;
    r *= p - k;
  }
}

/// A B-spline curve in `dim` (2 or 3) coordinates: A3.2, rational by A4.2.
KOKKOS_INLINE_FUNCTION CurvePoint bspline_curve(const std::int32_t* iv, const Real* rv, int dim, Real t) {
  const int flag = iv[0], p = iv[1], n = iv[2];
  const Real* knots = rv;
  const Real* cp = rv + iv[3];
  const Real* w = cp + dim * n;
  const bool rational = (flag & rational_flag) != 0;
  t = clamp(t, knots[p], knots[n]);
  const int span = find_span(n, p, t, knots);
  Real N[3][max_degree + 1];
  basis_ders(span, t, p, knots, 2, N);
  // Homogeneous derivatives: A[k] (points times weight), W[k].
  Real A[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, W[3] = {0, 0, 0};
  for (int k = 0; k <= 2; ++k) {
    for (int j = 0; j <= p; ++j) {
      const int i = span - p + j;
      const Real wi = rational ? w[i] : Real{1};
      for (int c = 0; c < dim; ++c) A[k][c] += N[k][j] * wi * cp[dim * i + c];
      W[k] += N[k][j] * wi;
    }
  }
  Real C[3][3];
  if (rational) {
    for (int c = 0; c < 3; ++c) {
      C[0][c] = A[0][c] / W[0];
      C[1][c] = (A[1][c] - W[1] * C[0][c]) / W[0];
      C[2][c] = (A[2][c] - 2 * W[1] * C[1][c] - W[2] * C[0][c]) / W[0];
    }
  } else {
    for (int k = 0; k < 3; ++k) {
      for (int c = 0; c < 3; ++c) C[k][c] = A[k][c];
    }
  }
  return {{C[0][0], C[0][1], C[0][2]}, {C[1][0], C[1][1], C[1][2]}, {C[2][0], C[2][1], C[2][2]}};
}

/// A B-spline surface: A3.6, rational by A4.4.
KOKKOS_INLINE_FUNCTION SurfacePoint bspline_surface(const std::int32_t* iv, const Real* rv, Real u, Real v) {
  const int flag = iv[0], pu = iv[1], nu = iv[2], nku = iv[3], pv = iv[4], nv = iv[5], nkv = iv[6];
  const Real* ku = rv;
  const Real* kv = rv + nku;
  const Real* cp = kv + nkv;
  const Real* w = cp + 3 * nu * nv;
  const bool rational = (flag & rational_flag) != 0;
  u = clamp(u, ku[pu], ku[nu]);
  v = clamp(v, kv[pv], kv[nv]);
  const int su = find_span(nu, pu, u, ku), sv = find_span(nv, pv, v, kv);
  Real Nu[3][max_degree + 1], Nv[3][max_degree + 1];
  basis_ders(su, u, pu, ku, 2, Nu);
  basis_ders(sv, v, pv, kv, 2, Nv);
  // Homogeneous derivatives A[k][l] (k in u, l in v, k + l <= 2) and W[k][l].
  Real A[3][3][3] = {}, W[3][3] = {};
  for (int l = 0; l <= pv; ++l) {
    const int j = sv - pv + l;
    for (int m = 0; m <= pu; ++m) {
      const int i = su - pu + m;
      const int q = i + nu * j;
      const Real wq = rational ? w[q] : Real{1};
      const Real P[3] = {wq * cp[3 * q], wq * cp[3 * q + 1], wq * cp[3 * q + 2]};
      for (int k = 0; k <= 2; ++k) {
        for (int d = 0; d + k <= 2; ++d) {
          const Real b = Nu[k][m] * Nv[d][l];
          for (int c = 0; c < 3; ++c) A[k][d][c] += b * P[c];
          W[k][d] += b * wq;
        }
      }
    }
  }
  Real S[3][3][3];
  if (rational) {
    // A4.4 with derivatives up to order 2.
    const Real bin[3][3] = {{1, 0, 0}, {1, 1, 0}, {1, 2, 1}};
    for (int k = 0; k <= 2; ++k) {
      for (int l = 0; l + k <= 2; ++l) {
        for (int c = 0; c < 3; ++c) {
          Real val = A[k][l][c];
          for (int j = 1; j <= l; ++j) val -= bin[l][j] * W[0][j] * S[k][l - j][c];
          for (int i = 1; i <= k; ++i) {
            val -= bin[k][i] * W[i][0] * S[k - i][l][c];
            Real v2 = 0;
            for (int j = 1; j <= l; ++j) v2 += bin[l][j] * W[i][j] * S[k - i][l - j][c];
            val -= bin[k][i] * v2;
          }
          S[k][l][c] = val / W[0][0];
        }
      }
    }
  } else {
    for (int k = 0; k <= 2; ++k) {
      for (int l = 0; l + k <= 2; ++l) {
        for (int c = 0; c < 3; ++c) S[k][l][c] = A[k][l][c];
      }
    }
  }
  const auto at = [&](int k, int l) { return Vec3{S[k][l][0], S[k][l][1], S[k][l][2]}; };
  return {at(0, 0), at(1, 0), at(0, 1), at(2, 0), at(1, 1), at(0, 2)};
}

/// c + a x + b y, in dim coordinates of reals laid out c, x, y.
KOKKOS_INLINE_FUNCTION Vec3 in_frame(const Real* r, int dim, Real a, Real b, bool with_centre) {
  Real o[3] = {0, 0, 0};
  for (int c = 0; c < dim; ++c) o[c] = (with_centre ? r[c] : Real{0}) + a * r[dim + c] + b * r[2 * dim + c];
  return {o[0], o[1], o[2]};
}

/// The curve kinds other than offset_curve.
template <class M>
KOKKOS_INLINE_FUNCTION CurvePoint base_curve(const ModelView<M>& m, std::int32_t g, Real t) {
  const int dim = m.geom_dim(g);
  const Real* r = m.real_data(g);
  switch (m.kind(g)) {
    case Kind::line: {
      Vec3 p{r[0], r[1], dim == 3 ? r[2] : Real{0}};
      const Vec3 d{r[dim], r[dim + 1], dim == 3 ? r[dim + 2] : Real{0}};
      return {p + t * d, d, {}};
    }
    case Kind::circle:
    case Kind::ellipse: {
      const Real a = r[3 * dim], b = m.kind(g) == Kind::circle ? a : r[3 * dim + 1];
      const Real c = Kokkos::cos(t), s = Kokkos::sin(t);
      return {in_frame(r, dim, a * c, b * s, true), in_frame(r, dim, -a * s, b * c, false),
              in_frame(r, dim, -a * c, -b * s, false)};
    }
    case Kind::parabola: {
      const Real f = r[3 * dim];
      return {in_frame(r, dim, t * t / (4 * f), t, true), in_frame(r, dim, t / (2 * f), 1, false),
              in_frame(r, dim, 1 / (2 * f), 0, false)};
    }
    case Kind::hyperbola: {
      const Real a = r[3 * dim], b = r[3 * dim + 1];
      const Real ch = Kokkos::cosh(t), sh = Kokkos::sinh(t);
      return {in_frame(r, dim, a * ch, b * sh, true), in_frame(r, dim, a * sh, b * ch, false),
              in_frame(r, dim, a * ch, b * sh, false)};
    }
    case Kind::bspline_curve:
      return bspline_curve(m.int_data(g), r, dim, t);
    default:
      return {{nan(), nan(), nan()}, {}, {}};
  }
}

/// Position and first derivative of an offset curve of `base` at t.
template <class M>
KOKKOS_INLINE_FUNCTION void offset_curve_d1(const ModelView<M>& m, std::int32_t g, Real t, Vec3& x, Vec3& d1) {
  const std::int32_t base = m.geom_ref(g);
  const CurvePoint c = base_curve(m, base, t);
  const Real* r = m.real_data(g);
  if (m.geom_dim(g) == 3) {
    const Vec3 d{r[0], r[1], r[2]};
    const Real s = r[3];
    const Vec3 n = cross(c.d1, d), dn = cross(c.d2, d);
    const Real ln = norm(n);
    const Vec3 nh = (1 / ln) * n;
    x = c.x + s * nh;
    d1 = c.d1 + (s / ln) * (dn - dot(nh, dn) * nh);
  } else {
    const Real s = r[0];
    const Vec3 n{c.d1.y, -c.d1.x, 0}, dn{c.d2.y, -c.d2.x, 0};
    const Real ln = norm(n);
    const Vec3 nh = (1 / ln) * n;
    x = c.x + s * nh;
    d1 = c.d1 + (s / ln) * (dn - dot(nh, dn) * nh);
  }
}

/// The surface kinds other than offset_surface.
template <class M>
KOKKOS_INLINE_FUNCTION SurfacePoint base_surface(const ModelView<M>& m, std::int32_t g, Real u, Real v);

}  // namespace detail

/// Curve or pcurve record g at t.
template <class M>
KOKKOS_INLINE_FUNCTION CurvePoint curve_point(const ModelView<M>& m, std::int32_t g, Real t) {
  if (m.kind(g) != Kind::offset_curve) return detail::base_curve(m, g, t);
  CurvePoint out;
  detail::offset_curve_d1(m, g, t, out.x, out.d1);
  const Real span = m.geom_range(4 * g + 1) - m.geom_range(4 * g);
  const Real h = 1e-6 * (span > 0 && span < 1e300 ? span : Real{1});
  Vec3 xa, xb, da, db;
  detail::offset_curve_d1(m, g, t + h, xa, da);
  detail::offset_curve_d1(m, g, t - h, xb, db);
  out.d2 = (1 / (2 * h)) * (da - db);
  return out;
}

namespace detail {

/// Rodrigues: w turned by angle u about the unit axis a, and its first two
/// derivatives in u.
KOKKOS_INLINE_FUNCTION void turn(const Vec3& a, const Vec3& w, Real u, Vec3& r, Vec3& ru, Vec3& ruu) {
  const Real c = Kokkos::cos(u), s = Kokkos::sin(u);
  const Vec3 axw = cross(a, w);
  const Real aw = dot(a, w);
  r = c * w + s * axw + (aw * (1 - c)) * a;
  ru = (-s) * w + c * axw + (aw * s) * a;
  ruu = (-c) * w - s * axw + (aw * c) * a;
}

template <class M>
KOKKOS_INLINE_FUNCTION SurfacePoint base_surface(const ModelView<M>& m, std::int32_t g, Real u, Real v) {
  const Real* r = m.real_data(g);
  const auto frame = [&](int at) {
    struct F {
      Vec3 c, x, y, z;
    };
    return F{{r[0], r[1], r[2]}, {r[3], r[4], r[5]}, {r[6], r[7], r[8]}, {r[at], r[at + 1], r[at + 2]}};
  };
  // Local coordinates (a, b, h) of a point and its derivatives mapped by the frame.
  const auto place = [](const auto& f, const Real (&d)[18]) {
    SurfacePoint s;
    Vec3* out[6] = {&s.x, &s.su, &s.sv, &s.suu, &s.suv, &s.svv};
    for (int k = 0; k < 6; ++k) {
      *out[k] = d[3 * k] * f.x + d[3 * k + 1] * f.y + d[3 * k + 2] * f.z;
    }
    s.x = s.x + f.c;
    return s;
  };
  switch (m.kind(g)) {
    case Kind::plane: {
      const Vec3 o{r[0], r[1], r[2]}, x{r[3], r[4], r[5]}, y{r[6], r[7], r[8]};
      return {o + u * x + v * y, x, y, {}, {}, {}};
    }
    case Kind::sphere: {
      auto f = frame(0);
      Real rad = r[9];
      Vec3 z = cross(f.x, f.y);
      Real lz = norm(z);
      if (rad < 0) {
        lz = -lz;
        rad = -rad;
      }
      f.z = (1 / lz) * z;
      const Real cu = Kokkos::cos(u), su = Kokkos::sin(u), cv = Kokkos::cos(v), sv = Kokkos::sin(v);
      const Real d[18] = {rad * cu * cv,  rad * su * cv,  rad * sv,       -rad * su * cv, rad * cu * cv,
                          0,              -rad * cu * sv, -rad * su * sv, rad * cv,       -rad * cu * cv,
                          -rad * su * cv, 0,              rad * su * sv,  -rad * cu * sv, 0,
                          -rad * cu * cv, -rad * su * cv, -rad * sv};
      return place(f, d);
    }
    case Kind::cylinder: {
      const auto f = frame(9);
      const Real rad = r[12], cu = Kokkos::cos(u), su = Kokkos::sin(u);
      const Real d[18] = {rad * cu, rad * su, v, -rad * su, rad * cu, 0, 0, 0, 1, -rad * cu, -rad * su, 0,
                          0,        0,        0, 0,         0,        0};
      return place(f, d);
    }
    case Kind::cone: {
      const auto f = frame(9);
      const Real a = r[12], sa = Kokkos::sin(a), ca = Kokkos::cos(a), rad = r[13] + v * sa;
      const Real cu = Kokkos::cos(u), su = Kokkos::sin(u);
      const Real d[18] = {rad * cu, rad * su,  v * ca, -rad * su, rad * cu, 0, sa * cu, sa * su, ca,
                          -rad * cu, -rad * su, 0,     -sa * su,  sa * cu,  0, 0,       0,       0};
      return place(f, d);
    }
    case Kind::torus: {
      const auto f = frame(9);
      const Real big = r[12], small = r[13];
      const Real cu = Kokkos::cos(u), su = Kokkos::sin(u), cv = Kokkos::cos(v), sv = Kokkos::sin(v);
      const Real rad = big + small * cv;
      const Real d[18] = {rad * cu,           rad * su,           small * sv,          -rad * su,
                          rad * cu,           0,                  -small * sv * cu,    -small * sv * su,
                          small * cv,         -rad * cu,          -rad * su,           0,
                          small * sv * su,    -small * sv * cu,   0,                   -small * cv * cu,
                          -small * cv * su,   -small * sv};
      return place(f, d);
    }
    case Kind::revolution: {
      const CurvePoint c = curve_point(m, m.geom_ref(g), v);
      const Vec3 o{r[0], r[1], r[2]}, a{r[3], r[4], r[5]};
      Vec3 p, pu, puu, t, tu, tuu, q, qu, quu;
      turn(a, c.x - o, u, p, pu, puu);
      turn(a, c.d1, u, t, tu, tuu);
      turn(a, c.d2, u, q, qu, quu);
      return {o + p, pu, t, puu, tu, q};
    }
    case Kind::extrusion: {
      const CurvePoint c = curve_point(m, m.geom_ref(g), u);
      const Vec3 d{r[0], r[1], r[2]};
      return {c.x + v * d, c.d1, d, c.d2, {}, {}};
    }
    case Kind::bspline_surface:
      return bspline_surface(m.int_data(g), r, u, v);
    default: {
      const Vec3 bad{nan(), nan(), nan()};
      return {bad, bad, bad, bad, bad, bad};
    }
  }
}

/// Position and first derivatives of an offset surface.
template <class M>
KOKKOS_INLINE_FUNCTION void offset_surface_d1(const ModelView<M>& m, std::int32_t g, Real u, Real v, Vec3& x,
                                              Vec3& xu, Vec3& xv) {
  const SurfacePoint s = base_surface(m, m.geom_ref(g), u, v);
  const Real d = m.real_data(g)[0];
  const Vec3 n = cross(s.su, s.sv);
  const Real ln = norm(n);
  const Vec3 nh = (1 / ln) * n;
  const Vec3 nu = cross(s.suu, s.sv) + cross(s.su, s.suv), nv = cross(s.suv, s.sv) + cross(s.su, s.svv);
  x = s.x + d * nh;
  xu = s.su + (d / ln) * (nu - dot(nh, nu) * nh);
  xv = s.sv + (d / ln) * (nv - dot(nh, nv) * nh);
}

}  // namespace detail

/// Surface record g at (u, v).
template <class M>
KOKKOS_INLINE_FUNCTION SurfacePoint surface_point(const ModelView<M>& m, std::int32_t g, Real u, Real v) {
  if (m.kind(g) != Kind::offset_surface) return detail::base_surface(m, g, u, v);
  SurfacePoint s;
  detail::offset_surface_d1(m, g, u, v, s.x, s.su, s.sv);
  const Real hu = 1e-6 * (1 + Kokkos::fabs(u)), hv = 1e-6 * (1 + Kokkos::fabs(v));
  Vec3 x, au, av, bu, bv;
  detail::offset_surface_d1(m, g, u + hu, v, x, au, av);
  detail::offset_surface_d1(m, g, u - hu, v, x, bu, bv);
  s.suu = (1 / (2 * hu)) * (au - bu);
  const Vec3 suv_a = (1 / (2 * hu)) * (av - bv);
  detail::offset_surface_d1(m, g, u, v + hv, x, au, av);
  detail::offset_surface_d1(m, g, u, v - hv, x, bu, bv);
  s.svv = (1 / (2 * hv)) * (av - bv);
  s.suv = 0.5 * (suv_a + (1 / (2 * hv)) * (au - bu));
  return s;
}

template <class M>
KOKKOS_INLINE_FUNCTION Vec3 node_point(const ModelView<M>& m, std::int32_t n) {
  return {m.node_xyz(3 * n), m.node_xyz(3 * n + 1), m.node_xyz(3 * n + 2)};
}

/// Edge e at t: its curve, or its node (zero derivatives) when degenerate.
template <class M>
KOKKOS_INLINE_FUNCTION CurvePoint edge_point(const ModelView<M>& m, std::int32_t e, Real t) {
  const std::int32_t c = m.edge_curve(e);
  if (c < 0) return {node_point(m, m.edge_nodes(2 * e)), {}, {}};
  return curve_point(m, c, t);
}

/// Face f's surface at (u, v), its derivatives as the surface has them (the
/// face's sense does not turn them; face_normal does).
template <class M>
KOKKOS_INLINE_FUNCTION SurfacePoint face_point(const ModelView<M>& m, std::int32_t f, Real u, Real v) {
  return surface_point(m, m.face_surface(f), u, v);
}

/// The face's outward unit normal at (u, v): S_u x S_v times its sense; zero
/// where that vanishes (a pole).
template <class M>
KOKKOS_INLINE_FUNCTION Vec3 face_normal(const ModelView<M>& m, std::int32_t f, Real u, Real v) {
  const SurfacePoint s = face_point(m, f, u, v);
  const Vec3 n = cross(s.su, s.sv);
  const Real l = norm(n);
  if (!(l > 0)) return {};
  return (m.face_sense(f) / l) * n;
}

/// Principal curvatures k[0] >= k[1] of face f at (u, v), positive where the
/// face bends away from its normal (a sphere's outer face: 1 / r both); 0
/// where the normal vanishes.
template <class M>
KOKKOS_INLINE_FUNCTION void face_curvature(const ModelView<M>& m, std::int32_t f, Real u, Real v, Real (&k)[2]) {
  const SurfacePoint s = face_point(m, f, u, v);
  const Vec3 n = cross(s.su, s.sv);
  const Real l = norm(n);
  k[0] = k[1] = 0;
  if (!(l > 0)) return;
  // Normal into the face's outside; curvature positive for a convex outside: -(S_ij . n).
  const Vec3 nh = (-m.face_sense(f) / l) * n;
  const Real E = dot(s.su, s.su), F = dot(s.su, s.sv), G = dot(s.sv, s.sv);
  const Real L = dot(s.suu, nh), Mm = dot(s.suv, nh), N = dot(s.svv, nh);
  const Real den = E * G - F * F;
  const Real K = (L * N - Mm * Mm) / den, H = (E * N - 2 * F * Mm + G * L) / (2 * den);
  const Real disc = Kokkos::sqrt(H * H - K > 0 ? H * H - K : Real{0});
  k[0] = H + disc;
  k[1] = H - disc;
}

namespace detail {

KOKKOS_INLINE_FUNCTION Real box_distance(const Real* b, const Vec3& p) {
  Real d2 = 0;
  for (int c = 0; c < 3; ++c) {
    const Real x = p[c];
    const Real e = x < b[c] ? b[c] - x : x > b[3 + c] ? x - b[3 + c] : Real{0};
    d2 += e * e;
  }
  return Kokkos::sqrt(d2);
}

/// How far |x - p|^2 = f may rise from rounding alone: x - p cancels to
/// within a few ulps of |x| + |p| (= scale), and f carries that relative to
/// sqrt(f).
KOKKOS_INLINE_FUNCTION Real slack(Real f, Real scale) {
  return 16 * Kokkos::Experimental::epsilon<Real>::value * scale * (Kokkos::sqrt(f) + scale * 1e-16);
}

/// Newton on f(t) = |C(t) - p|^2 / 2 over [t0, t1] (wrapped there if
/// periodic), from t.
template <class M>
KOKKOS_INLINE_FUNCTION Projection newton_curve(const ModelView<M>& m, std::int32_t g, const Vec3& p, Real t, Real t0,
                                               Real t1, bool periodic) {
  Projection out;
  const Real period = t1 - t0;
  const auto fold = [&](Real x) { return periodic ? wrap(x, t0, period) : clamp(x, t0, t1); };
  t = fold(t);
  CurvePoint c = curve_point(m, g, t);
  Vec3 r = c.x - p;
  Real f = dot(r, r);
  const Real scale = norm(p) + norm(c.x) + 1;
  constexpr int max_iter = 60;
  out.status = 1;
  for (int it = 0; it < max_iter; ++it) {
    const Real g1 = dot(c.d1, r);
    Real h = dot(c.d1, c.d1) + dot(c.d2, r);
    const Real gn = dot(c.d1, c.d1);
    if (!(h > 0)) h = gn > 0 ? gn : Real{1};
    Real step = -g1 / h;
    if (!(Kokkos::fabs(step) * Kokkos::sqrt(gn) > 4e-16 * scale)) {
      out.status = 0;
      break;
    }
    bool moved = false;
    for (int half = 0; half < 40; ++half, step *= 0.5) {
      const Real tn = fold(t + step);
      const CurvePoint cn = curve_point(m, g, tn);
      const Vec3 rn = cn.x - p;
      const Real fn = dot(rn, rn);
      // Lower, or as low within rounding and nearer orthogonal: the distance
      // squared cannot see the last digits of the foot point, the gradient can.
      const Real gn1 = dot(cn.d1, rn);
      if (fn < f || (fn <= f + slack(f, scale) && gn1 * gn1 < g1 * g1)) {
        t = tn;
        c = cn;
        r = rn;
        f = fn;
        moved = true;
        break;
      }
    }
    if (!moved) {
      out.status = 0;
      break;
    }
  }
  out.t[0] = t;
  out.x = c.x;
  out.dist = Kokkos::sqrt(f);
  if (!(out.dist == out.dist)) out.status = 2;
  return out;
}

/// Newton (Levenberg-Marquardt where needed) on |S(u, v) - p|^2 / 2 over the
/// range r (u0 u1 v0 v1), wrapped in the periodic directions (bits of per).
template <class M>
KOKKOS_INLINE_FUNCTION Projection newton_surface(const ModelView<M>& m, std::int32_t g, const Vec3& p, Real u, Real v,
                                                 const Real (&r)[4], int per) {
  Projection out;
  const auto fold_u = [&](Real x) { return (per & 1) != 0 ? wrap(x, r[0], r[1] - r[0]) : clamp(x, r[0], r[1]); };
  const auto fold_v = [&](Real x) { return (per & 2) != 0 ? wrap(x, r[2], r[3] - r[2]) : clamp(x, r[2], r[3]); };
  u = fold_u(u);
  v = fold_v(v);
  SurfacePoint s = surface_point(m, g, u, v);
  Vec3 d = s.x - p;
  Real f = dot(d, d);
  const Real scale = norm(p) + norm(s.x) + 1;
  constexpr int max_iter = 60;
  out.status = 1;
  for (int it = 0; it < max_iter; ++it) {
    const Real gu = dot(s.su, d), gv = dot(s.sv, d);
    const Real juu = dot(s.su, s.su), juv = dot(s.su, s.sv), jvv = dot(s.sv, s.sv);
    Real a = juu + dot(s.suu, d), b = juv + dot(s.suv, d), c = jvv + dot(s.svv, d);
    if (!(a > 0 && a * c - b * b > 0)) {
      a = juu;
      b = juv;
      c = jvv;
    }
    // Levenberg-Marquardt: a small multiple of the trace keeps it definite at poles.
    const Real mu = 1e-12 * (juu + jvv) + 1e-300;
    a += mu;
    c += mu;
    const Real det = a * c - b * b;
    Real du = -(c * gu - b * gv) / det, dv = -(a * gv - b * gu) / det;
    if (!(du == du) || !(dv == dv)) break;
    const Real move = Kokkos::sqrt(juu * du * du + 2 * juv * du * dv + jvv * dv * dv);
    if (!(move > 4e-16 * scale)) {
      out.status = 0;
      break;
    }
    bool moved = false;
    for (int half = 0; half < 40; ++half, du *= 0.5, dv *= 0.5) {
      const Real un = fold_u(u + du), vn = fold_v(v + dv);
      const SurfacePoint sn = surface_point(m, g, un, vn);
      const Vec3 dn = sn.x - p;
      const Real fn = dot(dn, dn);
      const Real gnu = dot(sn.su, dn), gnv = dot(sn.sv, dn);
      if (fn < f || (fn <= f + slack(f, scale) && gnu * gnu + gnv * gnv < gu * gu + gv * gv)) {
        u = un;
        v = vn;
        s = sn;
        d = dn;
        f = fn;
        moved = true;
        break;
      }
    }
    if (!moved) {
      out.status = 0;
      break;
    }
  }
  out.t[0] = u;
  out.t[1] = v;
  out.x = s.x;
  out.dist = Kokkos::sqrt(f);
  if (!(out.dist == out.dist)) out.status = 2;
  return out;
}

}  // namespace detail

/// The point of edge e nearest p, its t in the edge's range. guess: a t to
/// start from, or NaN to start from the nearest of 16 seeds (and the ends).
template <class M>
KOKKOS_INLINE_FUNCTION Projection project_edge(const ModelView<M>& m, std::int32_t e, const Vec3& p, Real guess) {
  const Real t0 = m.edge_range(2 * e), t1 = m.edge_range(2 * e + 1);
  const std::int32_t c = m.edge_curve(e);
  Projection out;
  if (c < 0) {
    out.x = node_point(m, m.edge_nodes(2 * e));
    out.t[0] = t0;
    out.dist = norm(out.x - p);
    out.status = 0;
    return out;
  }
  // A closed edge spans its curve's period: wrap within it.
  const bool periodic = (m.geom_periodic(c) & 1) != 0 &&
                        Kokkos::fabs((t1 - t0) - (m.geom_range(4 * c + 1) - m.geom_range(4 * c))) <=
                            1e-12 * (1 + Kokkos::fabs(t1 - t0));
  if (!(guess == guess)) {
    constexpr int seeds = 16;
    Real best = 0, bt = t0;
    for (int i = 0; i <= seeds; ++i) {
      const Real t = t0 + (t1 - t0) * i / seeds;
      const Vec3 q = curve_point(m, c, t).x - p;
      const Real dd = dot(q, q);
      if (i == 0 || dd < best) {
        best = dd;
        bt = t;
      }
    }
    guess = bt;
  }
  out = detail::newton_curve(m, c, p, guess, t0, t1, periodic);
  return out;
}

/// Whether (u, v) lies in face f's trimmed region (even-odd over its loops'
/// polygons), u and v first wrapped into the face's range where its surface
/// is periodic.
template <class M>
KOKKOS_INLINE_FUNCTION bool in_face(const ModelView<M>& m, std::int32_t f, Real u, Real v) {
  const std::int32_t s = m.face_surface(f);
  const int per = m.geom_periodic(s);
  const Real u0 = m.face_range(4 * f), v0 = m.face_range(4 * f + 2);
  if ((per & 1) != 0) u = detail::wrap(u, u0 - 1e-9 * (1 + Kokkos::fabs(u0)), m.geom_range(4 * s + 1) - m.geom_range(4 * s));
  if ((per & 2) != 0) v = detail::wrap(v, v0 - 1e-9 * (1 + Kokkos::fabs(v0)), m.geom_range(4 * s + 3) - m.geom_range(4 * s + 2));
  bool inside = false;
  for (std::int32_t l = m.face_loop_offsets(f); l < m.face_loop_offsets(f + 1); ++l) {
    const std::int32_t a = m.loop_poly_offsets(l), b = m.loop_poly_offsets(l + 1);
    for (std::int32_t i = a; i < b; ++i) {
      const std::int32_t j = i + 1 < b ? i + 1 : a;
      const Real ui = m.loop_poly(2 * i), vi = m.loop_poly(2 * i + 1);
      const Real uj = m.loop_poly(2 * j), vj = m.loop_poly(2 * j + 1);
      if ((vi > v) != (vj > v)) {
        const Real x = ui + (v - vi) * (uj - ui) / (vj - vi);
        if (u < x) inside = !inside;
      }
    }
  }
  return inside;
}

/// The point of face f nearest p. guess: (u, v) to start from, or NaN in
/// guess[0] to start from the nearest of the centres of an 8 x 8 grid
/// over the face's range. Off the trimmed region, the nearest point of the face's
/// edges (Projection::edge names the edge; t holds the (u, v) on the face,
/// found by projecting that point onto the surface).
template <class M>
KOKKOS_INLINE_FUNCTION Projection project_face(const ModelView<M>& m, std::int32_t f, const Vec3& p,
                                               const Real (&guess)[2]) {
  const std::int32_t s = m.face_surface(f);
  const int per = m.geom_periodic(s);
  Real r[4] = {m.face_range(4 * f), m.face_range(4 * f + 1), m.face_range(4 * f + 2), m.face_range(4 * f + 3)};
  // Periodic directions wrap over the surface's period, from the face's lower bound.
  if ((per & 1) != 0) r[1] = r[0] + (m.geom_range(4 * s + 1) - m.geom_range(4 * s));
  if ((per & 2) != 0) r[3] = r[2] + (m.geom_range(4 * s + 3) - m.geom_range(4 * s + 2));
  Real u = guess[0], v = guess[1];
  if (!(u == u)) {
    // Seeds at the centres of an 8 x 8 grid: never on the range's edges,
    // where a pole or a seam would leave Newton nowhere to turn.
    constexpr int seeds = 8;
    Real best = 0;
    for (int j = 0; j < seeds; ++j) {
      for (int i = 0; i < seeds; ++i) {
        const Real a = m.face_range(4 * f) + (m.face_range(4 * f + 1) - m.face_range(4 * f)) * (i + 0.5) / seeds;
        const Real b = m.face_range(4 * f + 2) + (m.face_range(4 * f + 3) - m.face_range(4 * f + 2)) * (j + 0.5) / seeds;
        const Vec3 q = surface_point(m, s, a, b).x - p;
        const Real dd = dot(q, q);
        if ((i == 0 && j == 0) || dd < best) {
          best = dd;
          u = a;
          v = b;
        }
      }
    }
  }
  Projection out = detail::newton_surface(m, s, p, u, v, r, per);
  if (out.status != 2 && in_face(m, f, out.t[0], out.t[1])) return out;
  // The nearest boundary point.
  Projection best;
  best.status = 2;
  for (std::int32_t l = m.face_loop_offsets(f); l < m.face_loop_offsets(f + 1); ++l) {
    for (std::int32_t k = m.loop_use_offsets(l); k < m.loop_use_offsets(l + 1); ++k) {
      const std::int32_t e = m.use_edge(k);
      const Projection q = project_edge(m, e, p, detail::nan());
      if (q.status != 2 && (best.status == 2 || q.dist < best.dist)) {
        best = q;
        best.edge = e;
      }
    }
  }
  if (best.status == 2) return out;
  const Projection on = detail::newton_surface(m, s, best.x, out.t[0], out.t[1], r, per);
  best.t[1] = on.t[1];
  best.t[0] = on.t[0];
  return best;
}

/// The (u, v) on face f of edge e's point at t: through the pcurve of e's
/// first use in f where it has one, else by projecting the point onto the
/// surface from `guess` (NaN: from seeds).
template <class M>
KOKKOS_INLINE_FUNCTION void edge_uv(const ModelView<M>& m, std::int32_t f, std::int32_t e, Real t,
                                    const Real (&guess)[2], Real (&uv)[2]) {
  for (std::int32_t l = m.face_loop_offsets(f); l < m.face_loop_offsets(f + 1); ++l) {
    for (std::int32_t k = m.loop_use_offsets(l); k < m.loop_use_offsets(l + 1); ++k) {
      if (m.use_edge(k) != e || m.use_pcurve(k) < 0) continue;
      const CurvePoint c = curve_point(m, m.use_pcurve(k), t);
      uv[0] = c.x.x;
      uv[1] = c.x.y;
      return;
    }
  }
  const Vec3 x = edge_point(m, e, t).x;
  const std::int32_t s = m.face_surface(f);
  const int per = m.geom_periodic(s);
  Real r[4] = {m.face_range(4 * f), m.face_range(4 * f + 1), m.face_range(4 * f + 2), m.face_range(4 * f + 3)};
  if ((per & 1) != 0) r[1] = r[0] + (m.geom_range(4 * s + 1) - m.geom_range(4 * s));
  if ((per & 2) != 0) r[3] = r[2] + (m.geom_range(4 * s + 3) - m.geom_range(4 * s + 2));
  Real u = guess[0], v = guess[1];
  if (!(u == u)) {
    u = 0.5 * (r[0] + r[1]);
    v = 0.5 * (r[2] + r[3]);
    Real best = -1;
    for (int j = 0; j < 8; ++j) {
      for (int i = 0; i < 8; ++i) {
        const Real a = r[0] + (m.face_range(4 * f + 1) - r[0]) * (i + 0.5) / 8;
        const Real b = r[2] + (m.face_range(4 * f + 3) - r[2]) * (j + 0.5) / 8;
        const Vec3 q = surface_point(m, s, a, b).x - x;
        if (best < 0 || dot(q, q) < best) {
          best = dot(q, q);
          u = a;
          v = b;
        }
      }
    }
  }
  const Projection q = detail::newton_surface(m, s, x, u, v, r, per);
  uv[0] = q.t[0];
  uv[1] = q.t[1];
}

}  // namespace soma::geom

#endif  // SOMA_GEOM_EVAL_HPP_
