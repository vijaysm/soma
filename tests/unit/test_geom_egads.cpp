// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// soma::geom against EGADSlite on real CAD models: SOMA's evaluators (its
// own code) against EGADSlite's at every face and edge; projections against
// the points they were made from; EGADS's tessellations classified as EGADS
// classifies their vertices; tessellations refined, completed and snapped
// onto the model, checked by EGADSlite itself, the same on any number of
// ranks. The models (.egadslite streams) come from SOMA_EGADS_TEST_DIR;
// without it the tests are skipped.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include "refine_meshes.hpp"
#include "soma/algorithms/refine.hpp"
#include "soma/geom/classify.hpp"
#include "soma/geom/egads.hpp"
#include "soma/geom/eval.hpp"
#include "soma/parallel/comm.hpp"
#include "soma/parallel/ghosts.hpp"

#if SOMA_EGADS_LITE_PREFIX
#include "egads_lite.h"
#define EGL(f) EGlite_##f
#else
#include "egads.h"
#define EGL(f) EG_##f
#endif

using soma::Comm;
using soma::GO;
using soma::HostMesh;
using soma::LO;
using soma::Real;
using namespace soma::geom;
using refine_meshes::bits;
using refine_meshes::Cells;
using refine_meshes::point;

namespace {

const Comm& world() {
  static const Comm c = Comm::world();
  return c;
}

// The models, by file name, single-body ones first.
const std::vector<std::string> kSingle = {"box", "cylinder", "cylinder_example", "sphere_example", "cone_example",
                                          "Nozzle_example", "complex"};
const std::vector<std::string> kMulti = {"multisolids_v2", "sphere_and_nozzle_tryB"};

std::string path_of(const std::string& name) {
  return std::string(SOMA_EGADS_TEST_DIR) + "/" + name + ".egadslite";
}

#define SKIP_WITHOUT_MODELS()                                                                   \
  if (std::string(SOMA_EGADS_TEST_DIR).empty()) GTEST_SKIP() << "SOMA_EGADS_TEST_DIR is not set"

std::vector<char> read(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  std::vector<char> b(static_cast<std::size_t>(f.tellg()));
  f.seekg(0);
  f.read(b.data(), static_cast<std::streamsize>(b.size()));
  return b;
}

// The same model in EGADSlite, its bodies' faces and edges in the order SOMA numbers them.
class Reference {
 public:
  explicit Reference(const std::string& path) : bytes_(read(path)) {
    EGL(open)(&ctx_);
    EXPECT_EQ(EGL(importModel)(ctx_, bytes_.size(), bytes_.data(), &model_), EGADS_SUCCESS);
    ego geom = nullptr;
    int oc = 0, mt = 0, n = 0;
    ego* bodies = nullptr;
    int* senses = nullptr;
    EGL(getTopology)(model_, &geom, &oc, &mt, nullptr, &n, &bodies, &senses);
    bodies_.assign(bodies, bodies + n);
    for (const ego b : bodies_) {
      for (const int oclass : {NODE, EDGE, FACE}) {
        int k = 0;
        ego* list = nullptr;
        EGL(getBodyTopos)(b, nullptr, oclass, &k, &list);
        auto& to = oclass == NODE ? nodes : oclass == EDGE ? edges : faces;
        to.insert(to.end(), list, list + k);
        EGL(free)(list);
      }
    }
  }
  Reference(const Reference&) = delete;
  Reference& operator=(const Reference&) = delete;
  ~Reference() { EGL(close)(ctx_); }
  [[nodiscard]] ego body(int i) const { return bodies_[static_cast<std::size_t>(i)]; }

  std::vector<ego> nodes, edges, faces;

 private:
  std::vector<char> bytes_;
  ego ctx_ = nullptr, model_ = nullptr;
  std::vector<ego> bodies_;
};

Vec3 at(const double* r) { return {r[0], r[1], r[2]}; }

// EGADS's tessellation of body 0 as a SOMA mesh: its global vertices, its
// triangles face by face (EGADS's face index of each in `face`), and what
// EGADS says each vertex lies on (ptype, pindex, from 1).
struct Tessellation {
  Cells cells;
  std::vector<int> face, ptype, pindex;
};

Tessellation tessellate(const Reference& ref, const Model& model) {
  Tessellation out;
  out.cells.dim = 2;
  ego tess = nullptr;
  const Real size = model.size();
  double params[3] = {0.08 * size, 0.002 * size, 15};
  EXPECT_EQ(EGL(makeTessBody)(ref.body(0), params, &tess), EGADS_SUCCESS);
  ego body = nullptr;
  int state = 0, np = 0;
  EGL(statusTessBody)(tess, &body, &state, &np);
  for (int g = 1; g <= np; ++g) {
    int pt = 0, pi = 0;
    double xyz[3];
    EGL(getGlobal)(tess, g, &pt, &pi, xyz);
    out.cells.vg.push_back(g);
    out.cells.xyz.insert(out.cells.xyz.end(), {xyz[0], xyz[1], xyz[2]});
    out.ptype.push_back(pt);
    out.pindex.push_back(pi);
  }
  for (int f = 1; f <= model.num_faces() && f <= static_cast<int>(ref.faces.size()); ++f) {
    int len = 0, ntri = 0;
    const double *xyz = nullptr, *uv = nullptr;
    const int *pt = nullptr, *pi = nullptr, *tris = nullptr, *tric = nullptr;
    if (EGL(getTessFace)(tess, f, &len, &xyz, &uv, &pt, &pi, &ntri, &tris, &tric) != EGADS_SUCCESS) continue;
    for (int t = 0; t < ntri; ++t) {
      std::vector<GO> c;
      for (int k = 0; k < 3; ++k) {
        int g = 0;
        EGL(localToGlobal)(tess, f, tris[3 * t + k], &g);
        c.push_back(g);
      }
      out.cells.cells.push_back({soma::Topology::tri, c});
      out.face.push_back(f);
    }
  }
  return out;
}

// What EGADS's vertex record means in SOMA's classification: seams are the
// face's, degenerate edges their node.
std::pair<int, int> expected(const Tessellation& t, std::size_t v, const ModelView<Kokkos::HostSpace>& g,
                             const std::map<int, int>& face_of_edge_vertex) {
  const int pt = t.ptype[v], pi = t.pindex[v];
  if (pt == 0) return {0, pi - 1};
  if (pt > 0) {
    const int e = pi - 1;
    if (g.edge_curve(e) < 0) return {0, g.edge_nodes(2 * e)};
    if (g.edge_seam(e) != 0) return {2, face_of_edge_vertex.at(static_cast<int>(v))};
    return {1, e};
  }
  return {2, pi - 1};
}

}  // namespace

TEST(GeomEgads, ModelsEvaluateAsEgadsliteDoes) {
  SKIP_WITHOUT_MODELS();
  const Comm& c = world();
  ASSERT_TRUE(egads_available());
  std::vector<std::string> all = kSingle;
  all.insert(all.end(), kMulti.begin(), kMulti.end());
  for (const auto& name : all) {
    SCOPED_TRACE(name);
    const Model model = load_egads(c, path_of(name));
    const std::uint64_t d = digest(model);
    EXPECT_EQ(c.allreduce(d, soma::Op::max), d);
    EXPECT_EQ(c.allreduce(d, soma::Op::min), d);
    const Reference ref(path_of(name));
    ASSERT_EQ(static_cast<std::size_t>(model.num_faces()), ref.faces.size());
    ASSERT_EQ(static_cast<std::size_t>(model.num_edges()), ref.edges.size());
    ASSERT_EQ(static_cast<std::size_t>(model.num_nodes()), ref.nodes.size());
    const auto g = host_view(model);
    Real worst = 0;
    for (std::int32_t f = 0; f < model.num_faces(); ++f) {
      const Real* r = &g.face_range(4 * f);
      for (int i = 0; i <= 8; ++i) {
        for (int j = 0; j <= 8; ++j) {
          double uv[2] = {r[0] + (r[1] - r[0]) * i / 8, r[2] + (r[3] - r[2]) * j / 8}, res[18];
          ASSERT_EQ(EGL(evaluate)(ref.faces[static_cast<std::size_t>(f)], uv, res), EGADS_SUCCESS);
          const SurfacePoint s = face_point(g, f, uv[0], uv[1]);
          const Vec3 mine[6] = {s.x, s.su, s.sv, s.suu, s.suv, s.svv};
          for (int k = 0; k < 6; ++k) worst = std::max(worst, norm(mine[k] - at(res + 3 * k)) / (1 + norm(at(res + 3 * k))));
        }
      }
    }
    for (std::int32_t e = 0; e < model.num_edges(); ++e) {
      if (g.edge_curve(e) < 0) continue;
      for (int i = 0; i <= 16; ++i) {
        double t = g.edge_range(2 * e) + (g.edge_range(2 * e + 1) - g.edge_range(2 * e)) * i / 16, res[9];
        ASSERT_EQ(EGL(evaluate)(ref.edges[static_cast<std::size_t>(e)], &t, res), EGADS_SUCCESS);
        const CurvePoint p = edge_point(g, e, t);
        const Vec3 mine[3] = {p.x, p.d1, p.d2};
        for (int k = 0; k < 3; ++k) worst = std::max(worst, norm(mine[k] - at(res + 3 * k)) / (1 + norm(at(res + 3 * k))));
      }
    }
    for (std::int32_t n = 0; n < model.num_nodes(); ++n) {
      EXPECT_EQ(norm(node_point(g, n) - Vec3{g.node_xyz(3 * n), g.node_xyz(3 * n + 1), g.node_xyz(3 * n + 2)}), 0);
    }
    EXPECT_LT(worst, 1e-11);
  }
}

// A point a little off a face, along its normal, from inside its trimmed
// region, projects back to where it came from; EGADSlite's inverse
// evaluation finds a point no nearer.
TEST(GeomEgads, ProjectionReturnsPointsToTheirFaces) {
  SKIP_WITHOUT_MODELS();
  const Comm& c = world();
  for (const auto& name : kSingle) {
    SCOPED_TRACE(name);
    const Model model = load_egads(c, path_of(name));
    const Reference ref(path_of(name));
    const auto g = host_view(model);
    const Real size = model.size(), off = 1e-4 * size;
    Real worst = 0, behind = 0;
    int tried = 0;
    for (std::int32_t f = 0; f < model.num_faces(); ++f) {
      const Real* r = &g.face_range(4 * f);
      for (int i = 1; i < 6; ++i) {
        for (int j = 1; j < 6; ++j) {
          const Real u = r[0] + (r[1] - r[0]) * i / 6, v = r[2] + (r[3] - r[2]) * j / 6;
          if (!in_face(g, f, u, v)) continue;
          const SurfacePoint s = face_point(g, f, u, v);
          const Vec3 n = face_normal(g, f, u, v);
          if (norm(n) == 0) continue;
          // Far enough inside that the foot point is not on the boundary.
          bool inside = true;
          for (int k = 0; k < 8 && inside; ++k) {
            const Real a = 0.02 * std::cos(k * 0.785), b = 0.02 * std::sin(k * 0.785);
            inside = in_face(g, f, u + a * (r[1] - r[0]), v + b * (r[3] - r[2]));
          }
          if (!inside) continue;
          ++tried;
          const Vec3 p = s.x + off * n;
          const Real guess[2] = {std::numeric_limits<Real>::quiet_NaN(), 0};
          const Projection q = project_face(g, f, p, guess);
          worst = std::max(worst, norm(q.x - s.x) / size);
          double xyz[3] = {p.x, p.y, p.z}, puv[2], res[3];
          if (EGL(invEvaluate)(ref.faces[static_cast<std::size_t>(f)], xyz, puv, res) == EGADS_SUCCESS) {
            behind = std::max(behind, (q.dist - norm(at(res) - p)) / size);
          }
        }
      }
    }
    EXPECT_GT(tried, 0);
    EXPECT_LT(worst, 1e-10);
    EXPECT_LT(behind, 1e-12);
  }
}

// Each vertex of EGADS's tessellation is classified where EGADS put it (a
// seam's vertices on their face, a pole on its node), each triangle on the
// face EGADS made it for.
TEST(GeomEgads, TessellationsAreClassifiedAsEgadsPlacedThem) {
  SKIP_WITHOUT_MODELS();
  const Comm& c = world();
  for (const auto& name : kSingle) {
    SCOPED_TRACE(name);
    const Model model = load_egads(c, path_of(name));
    const Reference ref(path_of(name));
    const Tessellation t = tessellate(ref, model);
    const auto g = host_view(model);
    // A seam vertex's face: the face of any triangle holding it.
    std::map<int, int> face_of;
    for (std::size_t k = 0; k < t.cells.cells.size(); ++k) {
      for (const GO v : t.cells.cells[k].second) face_of[static_cast<int>(v - 1)] = t.face[k] - 1;
    }
    HostMesh mesh = refine_meshes::build(c, t.cells, 0);
    const ClassifyReport r = classify(c, mesh, model);
    EXPECT_EQ(r.unclassified, 0);
    if (c.rank() == 0) {
      std::printf("%s: %lld triangles; vertices on %lld nodes, %lld edges, %lld faces\n", name.c_str(),
                  static_cast<long long>(t.cells.cells.size()), static_cast<long long>(r.on_nodes),
                  static_cast<long long>(r.on_edges), static_cast<long long>(r.on_faces));
    }
    const auto e = mesh.fields().get<std::int32_t>(entity_field, 0).view();
    Real wrong = 0;
    for (LO v = 0; v < mesh.count(0); ++v) {
      const auto i = static_cast<std::size_t>(v);
      const auto [dim, id] = expected(t, static_cast<std::size_t>(mesh.gid(0)(v) - 1), g, face_of);
      const bool same = e(i, 0) == dim && e(i, 1) == id;
      if (!same) {
        ADD_FAILURE() << "vertex " << mesh.gid(0)(v) << ": SOMA (" << e(i, 0) << ", " << e(i, 1) << "), EGADS (" << dim
                      << ", " << id << ")";
      }
      wrong += same ? 0 : 1;
    }
    EXPECT_EQ(c.allreduce(wrong, soma::Op::sum), 0);
    const auto face = mesh.fields().get<std::int32_t>(face_field, 2).view();
    Real wrong_cells = 0;
    for (LO k = 0; k < mesh.count(2); ++k) {
      wrong_cells += face(static_cast<std::size_t>(k), 0) == t.face[static_cast<std::size_t>(mesh.gid(2)(k) - 1)] - 1 ? 0 : 1;
    }
    EXPECT_EQ(c.allreduce(wrong_cells, soma::Op::sum), 0);
  }
}

// Refined twice, completed and snapped, every vertex lies on its entity as
// EGADSlite evaluates it, a face's (u, v) inside the face by EGADSlite's own
// test (of a fifth of them), and the mesh is the one-rank mesh bit for bit.
TEST(GeomEgads, RefinedTessellationsSnapOntoTheModel) {
  SKIP_WITHOUT_MODELS();
  const Comm& c = world();
  for (const auto& name : kSingle) {
    SCOPED_TRACE(name);
    const Model model = load_egads(c, path_of(name));
    const Reference ref(path_of(name));
    const Tessellation t = tessellate(ref, model);
    const DeviceModel<Kokkos::HostSpace> dm(model);
    const auto run = [&](const Comm& comm, int deal) {
      HostMesh mesh = refine_meshes::build(comm, t.cells, deal);
      classify(comm, mesh, model);
      for (int level = 0; level < 2; ++level) {
        mesh = soma::refine_uniform(comm, mesh).mesh;
        if (comm.size() > 1) mesh.add_ghosts(comm, soma::GhostOptions{1, 0});
        const ClassifyReport r = complete(comm, mesh, model);
        EXPECT_EQ(r.unclassified, 0);
        const SnapReport s = snap(comm, mesh, dm);
        EXPECT_EQ(s.failed, 0);
      }
      return mesh;
    };
    const HostMesh one = run(Comm::self(), 2);
    std::map<GO, std::array<std::uint64_t, 3>> serial;
    for (LO v = 0; v < one.count(0); ++v) {
      const auto p = point(one, v);
      serial[one.gid(0)(v)] = {bits(p[0]), bits(p[1]), bits(p[2])};
    }
    const HostMesh mesh = run(c, 0);
    const auto e = mesh.fields().get<std::int32_t>(entity_field, 0).view();
    const auto par = mesh.fields().get<Real>(param_field, 0).view();
    const Real size = model.size();
    Real worst = 0, outside = 0, differ = 0;
    for (LO v = 0; v < mesh.count(0); ++v) {
      const auto i = static_cast<std::size_t>(v);
      const auto p = point(mesh, v);
      const auto it = serial.find(mesh.gid(0)(v));
      differ += it != serial.end() && it->second == std::array<std::uint64_t, 3>{bits(p[0]), bits(p[1]), bits(p[2])} ? 0 : 1;
      double res[18];
      if (e(i, 0) == 2) {
        double uv[2] = {par(i, 0), par(i, 1)};
        const ego f = ref.faces[static_cast<std::size_t>(e(i, 1))];
        EGL(evaluate)(f, uv, res);
        // EGADSlite's own trimming test (slow: one vertex in five).
        if (mesh.gid(0)(v) % 5 == 0) outside += EGL(inFace)(f, uv) == EGADS_OUTSIDE ? 1 : 0;
      } else if (e(i, 0) == 1) {
        double tt = par(i, 0);
        EGL(evaluate)(ref.edges[static_cast<std::size_t>(e(i, 1))], &tt, res);
      } else {
        const auto n = static_cast<std::size_t>(3 * e(i, 1));
        res[0] = model.parts().node_xyz[n];
        res[1] = model.parts().node_xyz[n + 1];
        res[2] = model.parts().node_xyz[n + 2];
      }
      worst = std::max(worst, std::hypot(p[0] - res[0], p[1] - res[1], p[2] - res[2]) / size);
    }
    EXPECT_EQ(c.allreduce(differ, soma::Op::sum), 0);
    EXPECT_LT(c.allreduce(worst, soma::Op::max), 1e-12);
    EXPECT_EQ(c.allreduce(outside, soma::Op::sum), 0);
  }
}
