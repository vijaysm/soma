// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// The sets of the geometry pages (docs/geometry). Each makes the calls the
// page describes, on the meshes test_geom_parallel and test_geom_egads use,
// checks what those tests check, and writes JSON for figures_geom.py: rank r
// writes part<r>.json with its owned vertices and cells, rank 0 model.json
// with the model's edges and nodes (and faces sampled where a figure draws
// them).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "../../tests/unit/geom_meshes.hpp"
#include "../../tests/unit/refine_meshes.hpp"
#include "figure_data.hpp"
#include "soma/algorithms/refine.hpp"
#include "soma/geom/classify.hpp"
#include "soma/geom/egads.hpp"
#include "soma/geom/eval.hpp"
#include "soma/geom/shapes.hpp"
#include "soma/parallel/comm.hpp"
#include "soma/parallel/ghosts.hpp"

#if SOMA_ENABLE_EGADS
#if SOMA_EGADS_LITE_PREFIX
#include "egads_lite.h"
#define FIG_EGL(f) EGlite_##f
#else
#include "egads.h"
#define FIG_EGL(f) EG_##f
#endif
#endif

namespace figures {

namespace {

using soma::GO;
using soma::HostMesh;
using soma::LO;
using soma::Real;
namespace geom = soma::geom;

std::string num(double x) {
  char s[32];
  std::snprintf(s, sizeof s, "%.9g", x);
  return s;
}

std::string xyz(const geom::Vec3& p) { return "[" + num(p.x) + ", " + num(p.y) + ", " + num(p.z) + "]"; }

std::string xyz(const std::array<Real, 3>& p) { return "[" + num(p[0]) + ", " + num(p[1]) + ", " + num(p[2]) + "]"; }

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream f(path);
  f << text << "\n";
  require(static_cast<bool>(f), "cannot write " + path.string());
}

// The model's edges as polylines (64 points), its seams flagged, and its nodes.
std::string edges_json(const geom::Model& model) {
  const auto g = geom::host_view(model);
  std::string s = "\"edges\": [";
  for (std::int32_t e = 0; e < model.num_edges(); ++e) {
    if (g.edge_curve(e) < 0) continue;
    std::string line = "[";
    for (int i = 0; i <= 64; ++i) {
      const Real t = g.edge_range(2 * e) + (g.edge_range(2 * e + 1) - g.edge_range(2 * e)) * i / 64;
      line += (i ? ", " : "") + xyz(geom::edge_point(g, e, t).x);
    }
    s += std::string(s.back() == '[' ? "" : ",\n  ") + "{\"id\": " + std::to_string(e) +
         ", \"seam\": " + (g.edge_seam(e) ? "true" : "false") + ", \"points\": " + line + "]}";
  }
  s += "],\n\"nodes\": [";
  for (std::int32_t n = 0; n < model.num_nodes(); ++n) s += (n ? ", " : "") + xyz(geom::node_point(g, n));
  return s + "]";
}

// The owned vertices and cells of a surface mesh: coordinates, the vertex's
// (dimension, index) and, per cell, its corners, its face and this rank.
std::string mesh_json(const soma::Comm& comm, const HostMesh& mesh, const std::string& key) {
  const auto m = mesh.view();
  const auto x = mesh.coords();
  const auto e = mesh.fields().get<std::int32_t>(geom::entity_field, 0).view();
  const auto f = mesh.fields().get<std::int32_t>(geom::face_field, 2).view();
  std::string s = "\"" + key + "\": {\"vertices\": [";
  for (LO v = 0; v < mesh.segment_table(0).owned_end; ++v) {
    s += std::string(v ? ",\n  " : "") + "[" + num(x(v, 0)) + ", " + num(x(v, 1)) + ", " + num(x(v, 2)) + ", " +
         std::to_string(e(static_cast<std::size_t>(v), 0)) + ", " + std::to_string(e(static_cast<std::size_t>(v), 1)) +
         "]";
  }
  s += "],\n\"cells\": [";
  for (LO c = 0; c < mesh.segment_table(2).owned_end; ++c) {
    std::string corners = "[";
    for (LO k = 0; k < m.num_vertices(2, c); ++k) {
      const LO v = m.vertex(2, c, k);
      corners += (k ? ", [" : "[") + num(x(v, 0)) + ", " + num(x(v, 1)) + ", " + num(x(v, 2)) + "]";
    }
    s += std::string(c ? ",\n  " : "") + "{\"face\": " + std::to_string(f(static_cast<std::size_t>(c), 0)) +
         ", \"rank\": " + std::to_string(comm.rank()) + ", \"corners\": " + corners + "]}";
  }
  return s + "]}";
}

// geommodel: the cylinder of radius 1.5 and height 2: its faces sampled (the
// side on a 32 x 6 grid in (u, v), the caps on polar grids), its edges and
// nodes, and the trimming polygons of the side and the top cap in (u, v).
void set_model(const soma::Comm& comm, const fs::path& out) {
  const geom::Model cyl = geom::cylinder_model(1.5, 2.0);
  const auto g = geom::host_view(cyl);
  require(cyl.num_faces() == 3 && cyl.num_edges() == 3 && cyl.num_nodes() == 2, "geommodel: 3 faces, 3 edges, 2 nodes");
  require(g.edge_seam(2) == 1 && g.edge_seam(0) == 0, "geommodel: the side's line is a seam, the circles are not");
  std::string faces = "\"faces\": [";
  for (std::int32_t f = 0; f < 3; ++f) {
    std::string quads;
    constexpr int nu = 32, nv = 6;
    for (int j = 0; j < nv; ++j) {
      for (int i = 0; i < nu; ++i) {
        std::string q = "[";
        for (const auto& [a, b] : {std::array{i, j}, {i + 1, j}, {i + 1, j + 1}, {i, j + 1}}) {
          Real u = 0, v = 0;
          if (f == 0) {
            u = 2 * std::numbers::pi * a / nu;
            v = 2.0 * b / nv;
          } else {
            // Polar on the cap: its (u, v) is (x, -y) on the bottom, (x, y) on the top.
            const Real r = 1.5 * b / nv, t = 2 * std::numbers::pi * a / nu;
            u = r * std::cos(t);
            v = (f == 1 ? -1 : 1) * r * std::sin(t);
          }
          q += (q.size() > 1 ? ", " : "") + xyz(geom::face_point(g, f, u, v).x);
        }
        quads += (quads.empty() ? "" : ", ") + q + "]";
      }
    }
    faces += std::string(f ? ",\n  " : "") + "[" + quads + "]";
  }
  faces += "]";
  std::string loops = "\"loops\": {";
  const auto& d = cyl.derived();
  for (const std::int32_t f : {0, 2}) {
    const std::int32_t l = cyl.parts().face_loop_offsets[static_cast<std::size_t>(f)];
    std::string poly = "[";
    for (auto k = d.loop_poly_offsets[static_cast<std::size_t>(l)]; k < d.loop_poly_offsets[static_cast<std::size_t>(l) + 1];
         ++k) {
      poly += std::string(poly.size() > 1 ? ", " : "") + "[" + num(d.loop_poly[2 * static_cast<std::size_t>(k)]) + ", " +
              num(d.loop_poly[2 * static_cast<std::size_t>(k) + 1]) + "]";
    }
    loops += std::string(f ? ", " : "") + "\"" + std::to_string(f) + "\": " + poly + "]";
  }
  loops += "}";
  write_json(comm, out / "model.json", "{" + faces + ",\n" + edges_json(cyl) + ",\n" + loops + "}");
}

// geomcylinder: the cylinder's surface mesh (16 quads around, 4 along, O-grid
// caps of 2 rings) on 4 ranks, classified; refined into nine per cell,
// classified again by coordinates (a copy) and completed from its cells; then
// snapped. part<r>.json: the coarse mesh, the refined mesh as classified both
// ways, and the snapped mesh.
void set_cylinder(const soma::Comm& comm, const fs::path& out) {
  const geom::Model cyl = geom::cylinder_model(1.5, 2.0);
  const auto cells = geom_meshes::cylinder_surface(1.5, 2.0, 16, 4, 2);
  HostMesh mesh = refine_meshes::build(comm, cells, 1);
  const geom::ClassifyReport k = geom::classify(comm, mesh, cyl);
  require(k.on_nodes == 2 && k.on_edges == 30 && k.unclassified == 0, "geomcylinder: 2 nodes, 30 rim vertices");
  std::vector<std::int8_t> marks(static_cast<std::size_t>(mesh.segment_table(2).owned_end), 1);
  HostMesh fine = soma::refine_quads(comm, mesh, marks).mesh;
  fine.add_ghosts(comm, soma::GhostOptions{1, 0});
  HostMesh by_coordinates = fine.clone();
  const geom::ClassifyReport wrong = geom::classify(comm, by_coordinates, cyl);
  const geom::ClassifyReport right = geom::complete(comm, fine, cyl);
  require(right.on_edges == 2 * (3 * 16 - 1) && wrong.on_edges < right.on_edges,
          "geomcylinder: completion puts every rim vertex on its circle, coordinates do not");
  const std::string refined = mesh_json(comm, fine, "completed");
  const geom::SnapReport s = geom::snap(comm, fine, geom::DeviceModel<Kokkos::HostSpace>(cyl));
  require(s.failed == 0 && s.max_move > 0, "geomcylinder: every vertex snapped");
  write_text(out / ("part" + std::to_string(comm.rank()) + ".json"),
             "{" + mesh_json(comm, mesh, "coarse") + ",\n" + mesh_json(comm, by_coordinates, "by_coordinates") +
                 ",\n" + refined + ",\n" + mesh_json(comm, fine, "snapped") + "}");
  write_json(comm, out / "model.json",
             "{" + edges_json(cyl) + ", \"max_move\": " + num(s.max_move) + ", \"wrong_edges\": " +
                 std::to_string(wrong.on_edges) + ", \"right_edges\": " + std::to_string(right.on_edges) + "}");
}

#if SOMA_ENABLE_EGADS
// The kind of each face's surface, by name, for the figures' colours.
std::string kinds_json(const geom::Model& model) {
  std::string s = "\"face_kinds\": [";
  for (std::int32_t f = 0; f < model.num_faces(); ++f) {
    const auto k = model.parts().geom_kind[static_cast<std::size_t>(model.parts().face_surface[static_cast<std::size_t>(f)])];
    const char* name = "other";
    switch (k) {
      case geom::Kind::plane: name = "plane"; break;
      case geom::Kind::cylinder: name = "cylinder"; break;
      case geom::Kind::cone: name = "cone"; break;
      case geom::Kind::sphere: name = "sphere"; break;
      case geom::Kind::torus: name = "torus"; break;
      case geom::Kind::bspline_surface: name = "B-spline"; break;
      case geom::Kind::revolution: name = "revolution"; break;
      case geom::Kind::extrusion: name = "extrusion"; break;
      default: break;
    }
    s += std::string(f ? ", " : "") + "\"" + name + "\"";
  }
  return s + "]";
}

std::vector<char> read_bytes(const fs::path& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(f), "cannot read " + p.string());
  std::vector<char> b(static_cast<std::size_t>(f.tellg()));
  f.seekg(0);
  f.read(b.data(), static_cast<std::streamsize>(b.size()));
  return b;
}

// EGADS's tessellation of body 0 (as test_geom_egads makes it) as cells.
refine_meshes::Cells tessellate(ego body, Real size) {
  refine_meshes::Cells out;
  out.dim = 2;
  ego tess = nullptr;
  double params[3] = {0.08 * size, 0.002 * size, 15};
  require(FIG_EGL(makeTessBody)(body, params, &tess) == EGADS_SUCCESS, "EGADS tessellates the body");
  ego b = nullptr;
  int state = 0, np = 0;
  FIG_EGL(statusTessBody)(tess, &b, &state, &np);
  for (int i = 1; i <= np; ++i) {
    int pt = 0, pi = 0;
    double p[3];
    FIG_EGL(getGlobal)(tess, i, &pt, &pi, p);
    out.vg.push_back(i);
    out.xyz.insert(out.xyz.end(), {p[0], p[1], p[2]});
  }
  int nf = 0;
  ego* faces = nullptr;
  FIG_EGL(getBodyTopos)(body, nullptr, FACE, &nf, &faces);
  FIG_EGL(free)(faces);
  for (int f = 1; f <= nf; ++f) {
    int len = 0, ntri = 0;
    const double *x = nullptr, *uv = nullptr;
    const int *pt = nullptr, *pi = nullptr, *tris = nullptr, *tric = nullptr;
    if (FIG_EGL(getTessFace)(tess, f, &len, &x, &uv, &pt, &pi, &ntri, &tris, &tric) != EGADS_SUCCESS) continue;
    for (int t = 0; t < ntri; ++t) {
      std::vector<GO> c;
      for (int q = 0; q < 3; ++q) {
        int gi = 0;
        FIG_EGL(localToGlobal)(tess, f, tris[3 * t + q], &gi);
        c.push_back(gi);
      }
      out.cells.push_back({soma::Topology::tri, c});
    }
  }
  return out;
}

// geomegads: on 4 ranks, the nozzle and the 64-face part, each EGADS's
// tessellation classified, refined once, completed and snapped
// (part<r>.json); and for nine models, the largest relative difference of
// SOMA's evaluation from EGADSlite's on each face and edge (agreement.json).
void set_egads(const soma::Comm& comm, const fs::path& out) {
  const fs::path dir = SOMA_EGADS_TEST_DIR;
  require(!dir.empty(), "geomegads: SOMA_EGADS_TEST_DIR names the EGADSlite models");
  std::string parts = "{", models = "{";
  for (const std::string name : {"Nozzle_example", "complex"}) {
    const geom::Model model = geom::load_egads(comm, (dir / (name + ".egadslite")).string());
    const auto bytes = read_bytes(dir / (name + ".egadslite"));
    ego ctx = nullptr, top = nullptr;
    FIG_EGL(open)(&ctx);
    require(FIG_EGL(importModel)(ctx, bytes.size(), bytes.data(), &top) == EGADS_SUCCESS, "EGADSlite imports " + name);
    ego geomref = nullptr;
    int oc = 0, mt = 0, nb = 0;
    ego* bodies = nullptr;
    int* senses = nullptr;
    FIG_EGL(getTopology)(top, &geomref, &oc, &mt, nullptr, &nb, &bodies, &senses);
    const auto cells = tessellate(bodies[0], model.size());
    FIG_EGL(close)(ctx);
    HostMesh mesh = refine_meshes::build(comm, cells, 0);
    const geom::ClassifyReport k = geom::classify(comm, mesh, model);
    require(k.unclassified == 0, "geomegads: every vertex of " + name + " classified");
    HostMesh fine = soma::refine_uniform(comm, mesh).mesh;
    fine.add_ghosts(comm, soma::GhostOptions{1, 0});
    const geom::ClassifyReport r = geom::complete(comm, fine, model);
    require(r.unclassified == 0, "geomegads: every new vertex of " + name + " classified");
    const geom::SnapReport s = geom::snap(comm, fine, geom::DeviceModel<Kokkos::HostSpace>(model));
    require(s.failed == 0, "geomegads: every vertex of " + name + " snapped");
    parts += std::string(parts.size() > 1 ? ",\n" : "") + "\"" + name + "\": {" + mesh_json(comm, fine, "snapped") + "}";
    models += std::string(models.size() > 1 ? ",\n" : "") + "\"" + name + "\": {" + edges_json(model) + ", " +
              kinds_json(model) + ", \"max_move\": " + num(s.max_move) + ", \"size\": " + num(model.size()) + "}";
  }
  write_text(out / ("part" + std::to_string(comm.rank()) + ".json"), parts + "}");
  write_json(comm, out / "model.json", models + "}");

  // Agreement with EGADSlite: per face (9 x 9 points, the point and five
  // derivatives) and per edge (17 points, three), each the largest
  // |SOMA - EGADSlite| / (1 + |EGADSlite|).
  std::string agree = "{";
  for (const std::string name : {"box", "cylinder", "cylinder_example", "sphere_example", "cone_example",
                                 "Nozzle_example", "complex", "multisolids_v2", "sphere_and_nozzle_tryB"}) {
    const geom::Model model = geom::load_egads(comm, (dir / (name + ".egadslite")).string());
    const auto g = geom::host_view(model);
    const auto bytes = read_bytes(dir / (name + ".egadslite"));
    ego ctx = nullptr, top = nullptr;
    FIG_EGL(open)(&ctx);
    FIG_EGL(importModel)(ctx, bytes.size(), bytes.data(), &top);
    ego geomref = nullptr;
    int oc = 0, mt = 0, nb = 0;
    ego* bodies = nullptr;
    int* senses = nullptr;
    FIG_EGL(getTopology)(top, &geomref, &oc, &mt, nullptr, &nb, &bodies, &senses);
    std::vector<ego> faces, edges;
    for (int b = 0; b < nb; ++b) {
      for (const int oclass : {EDGE, FACE}) {
        int n = 0;
        ego* list = nullptr;
        FIG_EGL(getBodyTopos)(bodies[b], nullptr, oclass, &n, &list);
        (oclass == FACE ? faces : edges).insert((oclass == FACE ? faces : edges).end(), list, list + n);
        FIG_EGL(free)(list);
      }
    }
    const auto rel = [](const geom::Vec3& a, const double* r) {
      const geom::Vec3 b{r[0], r[1], r[2]};
      return geom::norm(a - b) / (1 + geom::norm(b));
    };
    std::string fe = "[", ee = "[";
    Real worst = 0;
    for (std::int32_t f = 0; f < model.num_faces(); ++f) {
      Real w = 0;
      const Real* rg = &g.face_range(4 * f);
      for (int i = 0; i <= 8; ++i) {
        for (int j = 0; j <= 8; ++j) {
          double uv[2] = {rg[0] + (rg[1] - rg[0]) * i / 8, rg[2] + (rg[3] - rg[2]) * j / 8}, res[18];
          FIG_EGL(evaluate)(faces[static_cast<std::size_t>(f)], uv, res);
          const geom::SurfacePoint sp = geom::face_point(g, f, uv[0], uv[1]);
          const geom::Vec3 mine[6] = {sp.x, sp.su, sp.sv, sp.suu, sp.suv, sp.svv};
          for (int q = 0; q < 6; ++q) w = std::max(w, rel(mine[q], res + 3 * q));
        }
      }
      worst = std::max(worst, w);
      fe += (f ? ", " : "") + num(w);
    }
    for (std::int32_t e = 0; e < model.num_edges(); ++e) {
      if (g.edge_curve(e) < 0) continue;
      Real w = 0;
      for (int i = 0; i <= 16; ++i) {
        double t = g.edge_range(2 * e) + (g.edge_range(2 * e + 1) - g.edge_range(2 * e)) * i / 16, res[9];
        FIG_EGL(evaluate)(edges[static_cast<std::size_t>(e)], &t, res);
        const geom::CurvePoint cp = geom::edge_point(g, e, t);
        const geom::Vec3 mine[3] = {cp.x, cp.d1, cp.d2};
        for (int q = 0; q < 3; ++q) w = std::max(w, rel(mine[q], res + 3 * q));
      }
      worst = std::max(worst, w);
      ee += (ee.size() > 1 ? ", " : "") + num(w);
    }
    FIG_EGL(close)(ctx);
    require(worst < 1e-11, "geomegads: " + name + " evaluates as EGADSlite does, to 1e-11");
    agree += std::string(agree.size() > 1 ? ",\n" : "") + "\"" + name + "\": {\"faces\": " + fe + "], \"edges\": " +
             ee + "], \"counts\": [" + std::to_string(model.num_nodes()) + ", " + std::to_string(model.num_edges()) +
             ", " + std::to_string(model.num_faces()) + "]}";
  }
  write_json(comm, out / "agreement.json", agree + "}");
}
#endif

}  // namespace

void add_geometry_sets(Sets& sets) {
  sets["geommodel"] = {1, set_model};
  sets["geomcylinder"] = {4, set_cylinder};
#if SOMA_ENABLE_EGADS
  // Only with models to draw: SOMA_EGADS_TEST_DIR set at configure time.
  if (sizeof(SOMA_EGADS_TEST_DIR) > 1) sets["geomegads"] = {4, set_egads};
#endif
}

}  // namespace figures
