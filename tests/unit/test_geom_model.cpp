// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// soma::geom on one rank: every geometry kind against closed forms and
// identities that hold exactly (an extruded circle is a cylinder, an offset
// sphere a sphere, a rational quadratic arc a circle), derivatives against
// central differences, curvatures, inverse evaluation against closed-form
// foot points, trimming, the models' bytes, refusals; and the same
// evaluations in the default execution space against the host's.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include "soma/geom/eval.hpp"
#include "soma/geom/model.hpp"
#include "soma/geom/model_view.hpp"
#include "soma/geom/shapes.hpp"

using soma::Real;
using soma::View2;
using namespace soma::geom;

namespace {

constexpr Real pi = std::numbers::pi;
const Real nan_ = std::numeric_limits<Real>::quiet_NaN();
using Device = Kokkos::DefaultExecutionSpace::memory_space;

Real dist(const Vec3& a, const Vec3& b) { return norm(a - b); }

// One model holding a record of every kind (and no topology), each named by
// its index in Records.
struct Records {
  ModelParts p;
  std::int32_t circle3, circle2, line3, ellipse3, parabola3, hyperbola3, nurbs_circle3, offset3, offset2;
  std::int32_t plane, sphere, cylinder, cone, torus, extruded, revolved_line, revolved_slant, nurbs_cylinder;
  std::int32_t offset_sphere, bspline_patch;
};

const Real kR = 1.7, kH = 2.5, kAngle = 0.3;
const std::array<Real, 3> kC{0.4, -0.2, 0.9};

// The quadratic rational full circle of radius r about c in the xy plane, t in [0, 1].
std::vector<Real> nurbs_circle_reals(Real r, const std::array<Real, 3>& c, int dim) {
  const Real w = std::sqrt(Real{2}) / 2;
  const Real cp[9][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}, {1, 0}};
  std::vector<Real> v{0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1};
  for (const auto& q : cp) {
    v.insert(v.end(), {c[0] + r * q[0], c[1] + r * q[1]});
    if (dim == 3) v.push_back(c[2]);
  }
  for (int i = 0; i < 9; ++i) v.push_back(i % 2 == 0 ? 1 : w);
  return v;
}

Records records() {
  Records r;
  auto& p = r.p;
  const std::array<Real, 4> none{0, 1, 0, 1};
  const auto add = [&](Kind k, int dim, std::vector<Real> reals, std::vector<std::int32_t> ints = {},
                       std::int32_t ref = -1) { return p.add_geometry(k, dim, ints, reals, none, 0, ref); };
  r.circle3 = add(Kind::circle, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0, kR});
  r.circle2 = add(Kind::circle, 2, {kC[0], kC[1], 1, 0, 0, 1, kR});
  r.line3 = add(Kind::line, 3, {kC[0] + kR, kC[1], kC[2], 0, 0, 1});
  r.ellipse3 = add(Kind::ellipse, 3, {kC[0], kC[1], kC[2], 0, 1, 0, 0, 0, 1, 2.0, 0.5});
  r.parabola3 = add(Kind::parabola, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0, 0.75});
  r.hyperbola3 = add(Kind::hyperbola, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0, 1.2, 0.8});
  r.nurbs_circle3 = add(Kind::bspline_curve, 3, nurbs_circle_reals(kR, kC, 3), {rational_flag, 2, 9, 12});
  r.offset3 = add(Kind::offset_curve, 3, {0, 0, 1, 0.3}, {}, r.circle3);
  r.offset2 = add(Kind::offset_curve, 2, {0.3}, {}, r.circle2);
  r.plane = add(Kind::plane, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0});
  r.sphere = add(Kind::sphere, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0, kR});
  r.cylinder = add(Kind::cylinder, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0, 0, 0, 1, kR});
  r.cone = add(Kind::cone, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0, 0, 0, 1, kAngle, kR});
  r.torus = add(Kind::torus, 3, {kC[0], kC[1], kC[2], 1, 0, 0, 0, 1, 0, 0, 0, 1, 2.0, 0.6});
  r.extruded = add(Kind::extrusion, 3, {0, 0, 1}, {}, r.circle3);
  r.revolved_line = add(Kind::revolution, 3, {kC[0], kC[1], kC[2], 0, 0, 1}, {}, r.line3);
  // The line from the cone's base circle up its slant.
  const std::int32_t slant =
      add(Kind::line, 3, {kC[0] + kR, kC[1], kC[2], std::sin(kAngle), 0, std::cos(kAngle)});
  r.revolved_slant = add(Kind::revolution, 3, {kC[0], kC[1], kC[2], 0, 0, 1}, {}, slant);
  {
    std::vector<Real> v{0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1, 0, 0, kH, kH};
    const auto ring = nurbs_circle_reals(kR, kC, 3);
    std::vector<Real> pts(ring.begin() + 12, ring.begin() + 12 + 27), w(ring.begin() + 39, ring.end());
    v.insert(v.end(), pts.begin(), pts.end());
    for (std::size_t i = 0; i < 9; ++i) v.insert(v.end(), {pts[3 * i], pts[3 * i + 1], pts[3 * i + 2] + kH});
    v.insert(v.end(), w.begin(), w.end());
    v.insert(v.end(), w.begin(), w.end());
    r.nurbs_cylinder = add(Kind::bspline_surface, 3, v, {rational_flag, 2, 9, 12, 1, 2, 4});
  }
  r.offset_sphere = add(Kind::offset_surface, 3, {0.25}, {}, r.sphere);
  {
    // A bicubic patch, not rational: z a smooth function of the control net.
    std::vector<Real> v{0, 0, 0, 0, 0.4, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};
    for (int j = 0; j < 4; ++j) {
      for (int i = 0; i < 5; ++i) v.insert(v.end(), {0.25 * i, 0.3 * j, 0.1 * std::sin(1.0 + i * j)});
    }
    r.bspline_patch = add(Kind::bspline_surface, 3, v, {0, 3, 5, 9, 3, 4, 8});
  }
  return r;
}

// Every evaluation below needs a Model, which needs no topology.
struct Fixture {
  Records r = records();
  Model model{r.p};
  ModelView<Kokkos::HostSpace> g = host_view(model);
};

Vec3 C() { return {kC[0], kC[1], kC[2]}; }

}  // namespace

TEST(GeomEval, CurvesMatchTheirClosedForms) {
  const Fixture f;
  for (int i = 0; i <= 40; ++i) {
    const Real t = -3 + 0.17 * i;
    const Real c = std::cos(t), s = std::sin(t);
    EXPECT_LT(dist(curve_point(f.g, f.r.circle3, t).x, C() + Vec3{kR * c, kR * s, 0}), 1e-15);
    const CurvePoint c2 = curve_point(f.g, f.r.circle2, t);
    EXPECT_LT(dist(c2.x, Vec3{kC[0] + kR * c, kC[1] + kR * s, 0}), 1e-15);
    EXPECT_LT(dist(curve_point(f.g, f.r.ellipse3, t).x, C() + Vec3{0, 2.0 * c, 0.5 * s}), 1e-15);
    EXPECT_LT(dist(curve_point(f.g, f.r.parabola3, t).x, C() + Vec3{t * t / 3.0, t, 0}), 1e-14);
    EXPECT_LT(dist(curve_point(f.g, f.r.hyperbola3, t).x, C() + Vec3{1.2 * std::cosh(t), 0.8 * std::sinh(t), 0}),
              1e-13);
    // Offsets of a circle outwards are circles of the larger radius (Su x d
    // and (c'_y, -c'_x) both point out for a counter-clockwise circle).
    EXPECT_LT(dist(curve_point(f.g, f.r.offset3, t).x, C() + Vec3{(kR + 0.3) * c, (kR + 0.3) * s, 0}), 1e-15);
    EXPECT_LT(dist(curve_point(f.g, f.r.offset2, t).x, Vec3{kC[0] + (kR + 0.3) * c, kC[1] + (kR + 0.3) * s, 0}),
              1e-15);
  }
}

TEST(GeomEval, TheRationalCircleIsACircle) {
  const Fixture f;
  for (int i = 0; i <= 200; ++i) {
    const Real t = i / 200.0;
    const CurvePoint c = curve_point(f.g, f.r.nurbs_circle3, t);
    EXPECT_NEAR(dist(c.x, C()), kR, 1e-15 * kR);
    EXPECT_NEAR(c.x.z, kC[2], 1e-15);
    // Its tangent is perpendicular to its radius; it turns counter-clockwise.
    EXPECT_NEAR(dot(c.d1, c.x - C()), 0, 1e-13);
    EXPECT_GT(cross(c.x - C(), c.d1).z, 0);
  }
}

TEST(GeomEval, SurfacesMatchTheirClosedFormsAndEachOther) {
  const Fixture f;
  for (int i = 0; i <= 12; ++i) {
    for (int j = 0; j <= 12; ++j) {
      const Real u = -3 + 0.5 * i, v = -1.4 + 0.23 * j;
      const Real cu = std::cos(u), su = std::sin(u), cv = std::cos(v), sv = std::sin(v);
      EXPECT_LT(dist(surface_point(f.g, f.r.plane, u, v).x, C() + Vec3{u, v, 0}), 1e-15);
      EXPECT_LT(dist(surface_point(f.g, f.r.sphere, u, v).x, C() + Vec3{kR * cv * cu, kR * cv * su, kR * sv}), 2e-15);
      EXPECT_LT(dist(surface_point(f.g, f.r.cylinder, u, v).x, C() + Vec3{kR * cu, kR * su, v}), 1e-15);
      const Real rc = kR + v * std::sin(kAngle);
      EXPECT_LT(dist(surface_point(f.g, f.r.cone, u, v).x, C() + Vec3{rc * cu, rc * su, v * std::cos(kAngle)}),
                2e-15);
      const Real rt = 2.0 + 0.6 * cv;
      EXPECT_LT(dist(surface_point(f.g, f.r.torus, u, v).x, C() + Vec3{rt * cu, rt * su, 0.6 * sv}), 2e-15);
      // An extruded circle is the cylinder, the revolved vertical line too
      // (its v the line's t), the revolved slant the cone.
      const SurfacePoint ext = surface_point(f.g, f.r.extruded, u, v);
      const SurfacePoint cyl = surface_point(f.g, f.r.cylinder, u, v);
      const SurfacePoint rev = surface_point(f.g, f.r.revolved_line, u, v);
      const SurfacePoint slant = surface_point(f.g, f.r.revolved_slant, u, v);
      const SurfacePoint cone = surface_point(f.g, f.r.cone, u, v);
      const Vec3 a[6] = {ext.x, ext.su, ext.sv, ext.suu, ext.suv, ext.svv};
      const Vec3 b[6] = {cyl.x, cyl.su, cyl.sv, cyl.suu, cyl.suv, cyl.svv};
      const Vec3 c[6] = {rev.x, rev.su, rev.sv, rev.suu, rev.suv, rev.svv};
      const Vec3 d[6] = {slant.x, slant.su, slant.sv, slant.suu, slant.suv, slant.svv};
      const Vec3 e[6] = {cone.x, cone.su, cone.sv, cone.suu, cone.suv, cone.svv};
      for (int k = 0; k < 6; ++k) {
        EXPECT_LT(dist(a[k], b[k]), 4e-15) << "extrusion, derivative " << k;
        EXPECT_LT(dist(c[k], b[k]), 4e-15) << "revolution of a line, derivative " << k;
        EXPECT_LT(dist(d[k], e[k]), 8e-15) << "revolution of a slant, derivative " << k;
      }
      // The sphere offset outwards is the sphere of the larger radius.
      EXPECT_NEAR(dist(surface_point(f.g, f.r.offset_sphere, u, v).x, C()), kR + 0.25, 4e-15);
    }
  }
}

TEST(GeomEval, TheRationalCylinderIsTheCylinder) {
  const Fixture f;
  for (int i = 0; i <= 40; ++i) {
    for (int j = 0; j <= 4; ++j) {
      const Real u = i / 40.0, v = kH * j / 4;
      const SurfacePoint s = surface_point(f.g, f.r.nurbs_cylinder, u, v);
      const Vec3 rad = s.x - C();
      EXPECT_NEAR(std::hypot(rad.x, rad.y), kR, 2e-15 * kR);
      EXPECT_NEAR(rad.z, v, 4e-15);
      // S_u x S_v points out, as the analytic cylinder's does.
      EXPECT_GT(dot(cross(s.su, s.sv), Vec3{rad.x, rad.y, 0}), 0);
    }
  }
}

// Central differences of each record's own derivatives, away from knots
// (the rational arcs are only C0 in their parameter at the quarter knots).
TEST(GeomEval, DerivativesMatchCentralDifferences) {
  const Fixture f;
  const Real h = 1e-6;
  const auto rel = [](const Vec3& a, const Vec3& b) { return norm(a - b) / (1 + norm(b)); };
  for (const std::int32_t c : {f.r.circle3, f.r.ellipse3, f.r.parabola3, f.r.hyperbola3, f.r.nurbs_circle3,
                               f.r.offset3, f.r.circle2, f.r.offset2}) {
    for (const Real t : {0.11, 0.37, 0.61, 0.87}) {
      const CurvePoint p = curve_point(f.g, c, t), a = curve_point(f.g, c, t + h), b = curve_point(f.g, c, t - h);
      EXPECT_LT(rel(p.d1, (1 / (2 * h)) * (a.x - b.x)), 1e-8) << "curve " << c << " t " << t;
      EXPECT_LT(rel(p.d2, (1 / (2 * h)) * (a.d1 - b.d1)), 1e-6) << "curve " << c << " t " << t;
    }
  }
  for (const std::int32_t s : {f.r.plane, f.r.sphere, f.r.cylinder, f.r.cone, f.r.torus, f.r.extruded,
                               f.r.revolved_line, f.r.revolved_slant, f.r.nurbs_cylinder, f.r.offset_sphere,
                               f.r.bspline_patch}) {
    for (const auto& [u, v] : {std::array<Real, 2>{0.13, 0.21}, {0.37, 0.66}, {0.61, 0.42}, {0.87, 0.93}}) {
      const SurfacePoint p = surface_point(f.g, s, u, v);
      const SurfacePoint pu = surface_point(f.g, s, u + h, v), mu = surface_point(f.g, s, u - h, v);
      const SurfacePoint pv = surface_point(f.g, s, u, v + h), mv = surface_point(f.g, s, u, v - h);
      const Real loose = s == f.r.offset_sphere ? 1e-4 : 1e-6;  // its second derivatives are differences
      EXPECT_LT(rel(p.su, (1 / (2 * h)) * (pu.x - mu.x)), 1e-8) << "surface " << s;
      EXPECT_LT(rel(p.sv, (1 / (2 * h)) * (pv.x - mv.x)), 1e-8) << "surface " << s;
      EXPECT_LT(rel(p.suu, (1 / (2 * h)) * (pu.su - mu.su)), loose) << "surface " << s;
      EXPECT_LT(rel(p.suv, (1 / (2 * h)) * (pv.su - mv.su)), loose) << "surface " << s;
      EXPECT_LT(rel(p.svv, (1 / (2 * h)) * (pv.sv - mv.sv)), loose) << "surface " << s;
    }
  }
}

TEST(GeomEval, PrincipalCurvatures) {
  const Model sphere = sphere_model(kR);
  const Model cyl = cylinder_model(kR, kH);
  const auto gs = host_view(sphere), gc = host_view(cyl);
  Real k[2];
  face_curvature(gs, 0, 0.7, 0.3, k);
  EXPECT_NEAR(k[0], 1 / kR, 1e-14);
  EXPECT_NEAR(k[1], 1 / kR, 1e-14);
  face_curvature(gc, 0, 0.7, 0.3, k);
  EXPECT_NEAR(k[0], 1 / kR, 1e-14);
  EXPECT_NEAR(k[1], 0, 1e-14);
  face_curvature(gc, 2, 0.2, 0.1, k);  // the flat top
  EXPECT_NEAR(k[0], 0, 1e-15);
  EXPECT_NEAR(k[1], 0, 1e-15);
  // The torus: 1 / r about its tube everywhere; across it 1 / (R + r) on the
  // outer equator, -1 / (R - r) on the inner.
  ModelParts p;
  const Real t[14] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 2.0, 0.6};
  const std::int32_t s = p.add_geometry(Kind::torus, 3, {}, t, {0, 2 * pi, 0, 2 * pi}, 3);
  const std::int32_t pc = p.add_geometry(Kind::line, 2, {}, std::array<Real, 4>{0, 0, 1, 0}, {0, 1, 0, 0}, 0);
  const std::int32_t n = p.add_node({2.6, 0, 0});
  const std::int32_t e = p.add_edge(-1, n, n, 0, 2 * pi);
  p.add_face(s, 1, {0, 2 * pi, 0, 2 * pi}, {{{e, 1, pc}}});
  const Model torus(p);
  face_curvature(host_view(torus), 0, 0.4, 0, k);
  EXPECT_NEAR(k[0], 1 / 0.6, 1e-13);
  EXPECT_NEAR(k[1], 1 / 2.6, 1e-13);
  face_curvature(host_view(torus), 0, 0.4, pi, k);
  EXPECT_NEAR(k[0], 1 / 0.6, 1e-13);
  EXPECT_NEAR(k[1], -1 / 1.4, 1e-13);
}

// Points off the sphere and the cylinder project onto their closed-form foot
// points, from seeds or a poor guess, analytic and rational alike.
TEST(GeomEval, ProjectionFindsTheFootPoint) {
  for (const bool rational : {false, true}) {
    SCOPED_TRACE(rational ? "rational" : "analytic");
    const Model sphere = sphere_model(kR, {.center = kC, .rational = rational});
    const Model cyl = cylinder_model(kR, kH, {.center = kC, .rational = rational});
    const auto gs = host_view(sphere), gc = host_view(cyl);
    Real worst = 0;
    for (int k = 0; k < 400; ++k) {
      const Real th = 0.37 * k, ph = 1.5 * std::sin(0.11 * k), off = 0.4 * std::sin(1.0 * k);
      const Vec3 dir{std::cos(th) * std::cos(ph), std::sin(th) * std::cos(ph), std::sin(ph)};
      const Real guess[2] = {nan_, nan_};
      const Projection q = project_face(gs, 0, C() + (kR + off) * dir, guess);
      EXPECT_EQ(q.status == 2, false);
      worst = std::max(worst, dist(q.x, C() + kR * dir));
      EXPECT_NEAR(q.dist, std::abs(off), 1e-14);
      // The side of the cylinder, from a guess a quarter turn away.
      const Real z = kH * (0.5 + 0.45 * std::sin(0.7 * k));
      const Vec3 radial{std::cos(th), std::sin(th), 0};
      const Real start[2] = {rational ? q.t[0] + 0.25 : th + pi / 2, 0.5 * kH};
      const Projection c = project_face(gc, 0, C() + Vec3{0, 0, z} + (kR + off) * radial, start);
      worst = std::max(worst, dist(c.x, C() + Vec3{0, 0, z} + kR * radial));
    }
    EXPECT_LT(worst, 1e-14 * kR);
  }
}

// Off the trimmed region the nearest point is on the boundary: a point
// beyond the top cap's rim lands on its circle.
TEST(GeomEval, ProjectionOntoATrimmedFaceStopsAtItsEdges) {
  const Model cyl = cylinder_model(kR, kH, {.center = kC});
  const auto g = host_view(cyl);
  const Real guess[2] = {nan_, nan_};
  for (int k = 0; k < 50; ++k) {
    const Real th = 0.53 * k;
    const Vec3 rim = C() + Vec3{kR * std::cos(th), kR * std::sin(th), kH};
    const Projection q = project_face(g, 2, C() + Vec3{2 * kR * std::cos(th), 2 * kR * std::sin(th), kH + 0.5}, guess);
    EXPECT_GE(q.edge, 0);
    EXPECT_LT(dist(q.x, rim), 1e-14 * kR);
    // Inside the rim it is the point straight below.
    const Vec3 in = C() + Vec3{0.5 * kR * std::cos(th), 0.5 * kR * std::sin(th), kH + 0.5};
    const Projection r = project_face(g, 2, in, guess);
    EXPECT_EQ(r.edge, -1);
    EXPECT_LT(dist(r.x, in - Vec3{0, 0, 0.5}), 1e-15);
  }
}

TEST(GeomEval, InFaceFollowsTheTrimmingLoops) {
  const Model box = box_model({0, 0, 0}, {1, 2, 3});
  const auto b = host_view(box);
  for (std::int32_t f = 0; f < box.num_faces(); ++f) {
    const Real* r = &b.face_range(4 * f);
    for (int i = -2; i <= 12; ++i) {
      for (int j = -2; j <= 12; ++j) {
        const Real u = r[0] + (r[1] - r[0]) * (i + 0.5) / 10, v = r[2] + (r[3] - r[2]) * (j + 0.5) / 10;
        EXPECT_EQ(in_face(b, f, u, v), i >= 0 && i < 10 && j >= 0 && j < 10) << "face " << f << " " << i << " " << j;
      }
    }
  }
  // The caps' disks: inside the circle, less the polygon's chords.
  const Model cyl = cylinder_model(kR, kH);
  const auto c = host_view(cyl);
  const Real chord = kR * (1 - std::cos(pi / trim_samples));
  for (int i = 0; i < 400; ++i) {
    const Real x = kR * 1.2 * std::sin(0.71 * i), y = kR * 1.2 * std::cos(1.37 * i);
    const Real r = std::hypot(x, y);
    if (std::abs(r - kR) <= chord) continue;
    EXPECT_EQ(in_face(c, 1, x, y), r < kR);
    EXPECT_EQ(in_face(c, 2, x, y), r < kR);
  }
  // The side, wrapped in u: any u is in, v outside [0, h] is not.
  for (int i = -20; i <= 20; ++i) {
    EXPECT_TRUE(in_face(c, 0, 0.9 * i, 0.5 * kH));
    EXPECT_FALSE(in_face(c, 0, 0.9 * i, -0.1));
    EXPECT_FALSE(in_face(c, 0, 0.9 * i, kH + 0.1));
  }
}

TEST(GeomModel, BytesRoundTrip) {
  for (const Model& m : {sphere_model(2, {.rational = true}), box_model({0, 0, 0}, {1, 1, 1}), cylinder_model(1, 2)}) {
    const auto b = to_bytes(m);
    const Model back = from_bytes(b);
    EXPECT_EQ(digest(back), digest(m));
    EXPECT_EQ(to_bytes(back), b);
    EXPECT_EQ(back.derived().loop_poly, m.derived().loop_poly);
    EXPECT_EQ(back.derived().face_box, m.derived().face_box);
    // Cut short, or with a byte of its header changed, it is refused.
    EXPECT_THROW((void)from_bytes(std::span(b).first(b.size() - 1)), std::invalid_argument);
    auto bad = b;
    bad[0] = std::byte{'X'};
    EXPECT_THROW((void)from_bytes(bad), std::invalid_argument);
  }
}

TEST(GeomModel, BadPartsAreRefused) {
  const auto refused = [](auto&& change) {
    ModelParts p = cylinder_model(1, 2).parts();
    change(p);
    EXPECT_THROW((void)Model(p), std::invalid_argument);
  };
  refused([](ModelParts& p) { p.geom_dim[0] = 4; });
  refused([](ModelParts& p) { p.reals.pop_back(); });
  refused([](ModelParts& p) { p.edge_nodes[0] = 99; });
  refused([](ModelParts& p) { p.use_edge[0] = -1; });
  refused([](ModelParts& p) { p.face_sense[0] = 0; });
  refused([](ModelParts& p) { p.use_pcurve[0] = p.face_surface[0]; });  // a surface as a pcurve
  refused([](ModelParts& p) { p.reals[0] = std::numeric_limits<Real>::infinity(); });
  refused([](ModelParts& p) { p.body_faces[0] = 7; });
  // A B-spline whose knots fall, or of too high a degree.
  ModelParts p;
  const std::vector<Real> falling{0, 0, 1, 0.5, 1, 1, 0, 0, 1, 0, 2, 0, 3, 0};
  EXPECT_NO_THROW(p.add_geometry(Kind::bspline_curve, 2, std::array<std::int32_t, 4>{0, 1, 4, 6}, falling, {0, 1, 0, 0}, 0));
  EXPECT_THROW((void)Model(p), std::invalid_argument);
  ModelParts q;
  std::vector<Real> high(2 * (max_degree + 2) + 2 * (max_degree + 2), 0);
  for (int i = 0; i < max_degree + 2; ++i) high[static_cast<std::size_t>(max_degree + 2 + i)] = 1;
  q.add_geometry(Kind::bspline_curve, 2, std::array<std::int32_t, 4>{0, max_degree + 1, max_degree + 2, 2 * (max_degree + 2)},
                 high, {0, 1, 0, 0}, 0);
  EXPECT_THROW((void)Model(q), std::invalid_argument);
  EXPECT_THROW((void)sphere_model(-1), std::invalid_argument);
  EXPECT_THROW((void)box_model({0, 0, 0}, {1, 0, 1}), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The same evaluations in the default execution space.

namespace {

// Per sample i: the point and five derivatives of surface s at (u_i, v_i),
// then the projection of p_i onto face f from seeds: 18 + 5 reals.
template <class M>
void evaluate_batch(const ModelView<M>& g, std::int32_t s, std::int32_t f, const View2<Real, M>& in,
                    const View2<Real, M>& out) {
  using Exec = typename M::execution_space;
  Kokkos::parallel_for(
      "test_geom.batch", Kokkos::RangePolicy<Exec>(0, static_cast<int>(in.extent(0))), KOKKOS_LAMBDA(const int i) {
        const SurfacePoint sp = surface_point(g, s, in(i, 0), in(i, 1));
        const Vec3 all[6] = {sp.x, sp.su, sp.sv, sp.suu, sp.suv, sp.svv};
        for (int k = 0; k < 6; ++k) {
          out(i, 3 * k) = all[k].x;
          out(i, 3 * k + 1) = all[k].y;
          out(i, 3 * k + 2) = all[k].z;
        }
        const Real guess[2] = {Kokkos::Experimental::quiet_NaN<Real>::value, 0};
        const Projection q = project_face(g, f, Vec3{in(i, 2), in(i, 3), in(i, 4)}, guess);
        out(i, 18) = q.t[0];
        out(i, 19) = q.t[1];
        out(i, 20) = q.x.x;
        out(i, 21) = q.x.y;
        out(i, 22) = q.x.z;
      });
  Kokkos::fence();
}

void compare_spaces(const Model& model, std::int32_t s, std::int32_t f) {
  constexpr int n = 257;
  View2<Real, Kokkos::HostSpace> in("in", n, 5), host_out("host", n, 23);
  const auto& p = model.parts();
  const Real* r = p.face_range.data() + 4 * f;
  for (int i = 0; i < n; ++i) {
    in(i, 0) = r[0] + (r[1] - r[0]) * std::fmod(0.618 * i, 1.0);
    in(i, 1) = r[2] + (r[3] - r[2]) * std::fmod(0.414 * i, 1.0);
    const auto& b = model.derived().box;
    for (int k = 0; k < 3; ++k) {
      in(i, 2 + k) = b[static_cast<std::size_t>(k)] +
                     (b[static_cast<std::size_t>(k) + 3] - b[static_cast<std::size_t>(k)]) * std::fmod(0.37 * (i + 7 * k), 1.0);
    }
  }
  evaluate_batch(host_view(model), s, f, in, host_out);
  const DeviceModel<Device> dm(model);
  const auto din = soma::detail::mirror_and_copy<Device>(in);
  View2<Real, Device> dout("device", n, 23);
  evaluate_batch(dm.view(), s, f, din, dout);
  const auto back = soma::detail::mirror_and_copy<Kokkos::HostSpace>(dout);
  // The same code: bit for bit on a host backend; on a GPU within rounding
  // (its sin, cos and sqrt need not round as the host's library does, even
  // in a SOMA_REPRODUCIBLE build).
  const bool same = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Device>::accessible;
  Real worst = 0;
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < 23; ++k) {
      if (same) {
        EXPECT_EQ(back(i, k), host_out(i, k)) << "sample " << i << " value " << k;
      } else {
        worst = std::max(worst, std::abs(back(i, k) - host_out(i, k)) / (1 + std::abs(host_out(i, k))));
      }
    }
  }
  EXPECT_LT(worst, 1e-10);
}

}  // namespace

TEST(GeomDevice, EvaluationAndProjectionMatchTheHost) {
  for (const bool rational : {false, true}) {
    const Model sphere = sphere_model(kR, {.center = kC, .rational = rational});
    compare_spaces(sphere, sphere.parts().face_surface[0], 0);
    const Model cyl = cylinder_model(kR, kH, {.center = kC, .rational = rational});
    for (std::int32_t f = 0; f < 3; ++f) compare_spaces(cyl, cyl.parts().face_surface[static_cast<std::size_t>(f)], f);
  }
  // The other surface kinds, each as a face trimmed to the unit square in (u, v).
  const Fixture fx;
  for (const std::int32_t s : {fx.r.torus, fx.r.cone, fx.r.revolved_slant, fx.r.bspline_patch, fx.r.offset_sphere}) {
    ModelParts p = fx.r.p;
    const std::int32_t pc = p.add_geometry(Kind::line, 2, {}, std::array<Real, 4>{0, 0, 1, 0}, {0, 1, 0, 0}, 0);
    const std::int32_t pd = p.add_geometry(Kind::line, 2, {}, std::array<Real, 4>{1, 0, 0, 1}, {0, 1, 0, 0}, 0);
    const std::int32_t pe = p.add_geometry(Kind::line, 2, {}, std::array<Real, 4>{1, 1, -1, 0}, {0, 1, 0, 0}, 0);
    const std::int32_t pf = p.add_geometry(Kind::line, 2, {}, std::array<Real, 4>{0, 1, 0, -1}, {0, 1, 0, 0}, 0);
    const std::int32_t n = p.add_node({0, 0, 0});
    const std::int32_t e = p.add_edge(-1, n, n, 0, 1);
    p.add_face(s, 1, {0, 1, 0, 1}, {{{e, 1, pc}, {e, 1, pd}, {e, 1, pe}, {e, 1, pf}}});
    const Model m(p);
    compare_spaces(m, s, 0);
  }
}
