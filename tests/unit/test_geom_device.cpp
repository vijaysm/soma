// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// soma::geom in the default execution space against the host, built only
// where Kokkos has a GPU backend: evaluation and projection of every kind
// (one rank: one device), and snapping a distributed mesh (several ranks:
// several devices). The host's own checks are test_geom_model's and
// test_geom_parallel's; this file only asks whether the device agrees.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include "geom_meshes.hpp"
#include "refine_meshes.hpp"
#include "soma/algorithms/refine.hpp"
#include "soma/geom/classify.hpp"
#include "soma/geom/eval.hpp"
#include "soma/geom/model.hpp"
#include "soma/geom/model_view.hpp"
#include "soma/geom/shapes.hpp"
#include "soma/parallel/comm.hpp"
#include "soma/parallel/ghosts.hpp"

using soma::Comm;
using soma::HostMesh;
using soma::LO;
using soma::Real;
using soma::View2;
using namespace soma::geom;
using refine_meshes::bits;
using refine_meshes::build;
using refine_meshes::Cells;
using refine_meshes::point;

namespace {

using Device = Kokkos::DefaultExecutionSpace::memory_space;

constexpr Real pi = std::numbers::pi;
const Real nan_ = std::numeric_limits<Real>::quiet_NaN();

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


}  // namespace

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

namespace {

constexpr Real kCylR = 1.5, kCylH = 2.0;

const Comm& world() {
  static const Comm c = Comm::world();
  return c;
}

std::vector<std::int8_t> all_marked(const HostMesh& m) {
  return std::vector<std::int8_t>(static_cast<std::size_t>(m.segment_table(2).owned_end), 1);
}

}  // namespace

TEST(GeomDevice, SnappingADistributedMeshMatchesTheHost) {
  const Comm& c = world();
  const Model cyl = cylinder_model(kCylR, kCylH, {.rational = true});
  const Cells cells = geom_meshes::cylinder_surface(kCylR, kCylH, 16, 4, 2);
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
  EXPECT_LT(c.allreduce(worst, soma::Op::max), 1e-13 * kCylR);
}

