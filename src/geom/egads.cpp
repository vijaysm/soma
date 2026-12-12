// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// EGADSlite models into soma::geom::Model (soma/geom/egads.hpp). EGADSlite
// comes in two spellings: ESP's own (EG_ functions, egads.h) and PETSc's copy
// (EGlite_ functions, egads_lite.h, so that it links beside full EGADS);
// SOMA_EGADS_LITE_PREFIX picks the second.

#include "soma/geom/egads.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if SOMA_EGADS_LITE_PREFIX
#include "egads_lite.h"
#define SOMA_EGL(f) EGlite_##f
#else
#include "egads.h"
#define SOMA_EGL(f) EG_##f
#endif

namespace soma::geom {

namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("soma::geom::egads_model: " + what); }

void check(int status, const char* call) {
  if (status != EGADS_SUCCESS) refuse(std::string(call) + " returned " + std::to_string(status));
}

// An EGADSlite context, closed (with everything in it) when it goes.
class Context {
 public:
  Context() { check(SOMA_EGL(open)(&ctx_), "open"); }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  ~Context() { SOMA_EGL(close)(ctx_); }
  [[nodiscard]] ego get() const { return ctx_; }

 private:
  ego ctx_ = nullptr;
};

struct Topology {
  ego geom = nullptr;
  int oclass = 0, mtype = 0;
  std::array<double, 4> data{};
  std::vector<ego> children;
  std::vector<int> senses;
};

Topology topology(ego o) {
  Topology t;
  int n = 0;
  ego* ch = nullptr;
  int* s = nullptr;
  check(SOMA_EGL(getTopology)(o, &t.geom, &t.oclass, &t.mtype, t.data.data(), &n, &ch, &s), "getTopology");
  // A loop on a surface lists its pcurves after its edges.
  const int listed = t.oclass == LOOP && t.geom != nullptr ? 2 * n : n;
  t.children.assign(ch, ch + listed);
  if (s != nullptr && t.oclass != NODE && t.oclass != EDGE) t.senses.assign(s, s + n);
  return t;
}

class Importer {
 public:
  explicit Importer(ModelParts& p) : p_(p) {}

  // The record of a curve, pcurve or surface: trimmed ones are what they trim.
  std::int32_t geometry(ego g) {
    if (const auto it = done_.find(g); it != done_.end()) return it->second;
    int oclass = 0, mtype = 0, per = 0;
    ego ref = nullptr;
    int* iv = nullptr;
    double* rv = nullptr;
    check(SOMA_EGL(getGeometry)(g, &oclass, &mtype, &ref, &iv, &rv), "getGeometry");
    std::array<double, 4> range{};
    check(SOMA_EGL(getRange)(g, range.data(), &per), "getRange");
    const int dim = oclass == PCURVE ? 2 : 3;
    const bool surface = oclass == SURFACE;
    std::vector<std::int32_t> ints;
    std::vector<Real> reals;
    Kind kind = Kind::line;
    std::int32_t r = -1;
    const auto take = [&](std::size_t n) { reals.assign(rv, rv + n); };
    const auto name = [&] {
      return std::string(surface ? "surface" : dim == 2 ? "pcurve" : "curve") + " of type " + std::to_string(mtype);
    };
    std::int32_t out = -1;
    if (mtype == TRIMMED) {
      out = geometry(ref);
    } else if (!surface) {
      const auto d = static_cast<std::size_t>(dim);
      switch (mtype) {
        case LINE: kind = Kind::line; take(2 * d); break;
        case CIRCLE: kind = Kind::circle; take(3 * d + 1); break;
        case ELLIPSE: kind = Kind::ellipse; take(3 * d + 2); break;
        case PARABOLA: kind = Kind::parabola; take(3 * d + 1); break;
        case HYPERBOLA: kind = Kind::hyperbola; take(3 * d + 2); break;
        case OFFSET: kind = Kind::offset_curve; r = geometry(ref); take(dim == 3 ? 4 : 1); break;
        case BSPLINE: {
          kind = Kind::bspline_curve;
          ints.assign(iv, iv + 4);
          const auto ncp = static_cast<std::size_t>(iv[2]);
          take(static_cast<std::size_t>(iv[3]) + d * ncp + ((iv[0] & 2) != 0 ? ncp : 0));
          break;
        }
        case BEZIER: {
          // One Bezier segment: the B-spline of its points, knots 0 and 1.
          kind = Kind::bspline_curve;
          const int deg = iv[1], ncp = iv[2];
          if (ncp != deg + 1) refuse(name() + " with more than one segment");
          ints = {iv[0] & 2, deg, ncp, 2 * ncp};
          reals.assign(static_cast<std::size_t>(ncp), 0.0);
          reals.insert(reals.end(), static_cast<std::size_t>(ncp), 1.0);
          const std::size_t n = d * static_cast<std::size_t>(ncp) + ((iv[0] & 2) != 0 ? static_cast<std::size_t>(ncp) : 0);
          reals.insert(reals.end(), rv, rv + n);
          break;
        }
        default: refuse(name() + ", which SOMA does not evaluate");
      }
    } else {
      switch (mtype) {
        case PLANE: kind = Kind::plane; take(9); break;
        case SPHERICAL: kind = Kind::sphere; take(10); break;
        case CYLINDRICAL: kind = Kind::cylinder; take(13); break;
        case CONICAL: kind = Kind::cone; take(14); break;
        case TOROIDAL: kind = Kind::torus; take(14); break;
        case REVOLUTION: kind = Kind::revolution; r = geometry(ref); take(6); break;
        case EXTRUSION: kind = Kind::extrusion; r = geometry(ref); take(3); break;
        case OFFSET: kind = Kind::offset_surface; r = geometry(ref); take(1); break;
        case BSPLINE: {
          kind = Kind::bspline_surface;
          ints.assign(iv, iv + 7);
          const auto ncp = static_cast<std::size_t>(iv[2]) * static_cast<std::size_t>(iv[5]);
          take(static_cast<std::size_t>(iv[3]) + static_cast<std::size_t>(iv[6]) + 3 * ncp +
               ((iv[0] & 2) != 0 ? ncp : 0));
          break;
        }
        case BEZIER: {
          kind = Kind::bspline_surface;
          const int du = iv[1], nu = iv[2], dv = iv[3], nv = iv[4];
          if (nu != du + 1 || nv != dv + 1) refuse(name() + " with more than one segment");
          ints = {iv[0] & 2, du, nu, 2 * nu, dv, nv, 2 * nv};
          for (const int n : {nu, nv}) {
            reals.insert(reals.end(), static_cast<std::size_t>(n), 0.0);
            reals.insert(reals.end(), static_cast<std::size_t>(n), 1.0);
          }
          const auto ncp = static_cast<std::size_t>(nu) * static_cast<std::size_t>(nv);
          reals.insert(reals.end(), rv, rv + 3 * ncp + ((iv[0] & 2) != 0 ? ncp : 0));
          break;
        }
        default: refuse(name() + ", which SOMA does not evaluate");
      }
    }
    if (iv != nullptr) SOMA_EGL(free)(iv);
    if (rv != nullptr) SOMA_EGL(free)(rv);
    if (out < 0) {
      // EGADS's periodic flags: bit 1 in u (or t), bit 2 in v.
      out = p_.add_geometry(kind, dim, ints, reals, range, static_cast<std::uint8_t>(per & 3), r);
    }
    done_[g] = out;
    return out;
  }

  void body(ego b) {
    int n = 0;
    ego* list = nullptr;
    const auto all = [&](int oclass) {
      check(SOMA_EGL(getBodyTopos)(b, nullptr, oclass, &n, &list), "getBodyTopos");
      std::vector<ego> out(list, list + n);
      SOMA_EGL(free)(list);
      return out;
    };
    const std::vector<ego> nodes = all(NODE), edges = all(EDGE), faces = all(FACE);
    std::map<ego, std::int32_t> node_of, edge_of;
    for (const ego nd : nodes) {
      const Topology t = topology(nd);
      double tol = 0;
      check(SOMA_EGL(getTolerance)(nd, &tol), "getTolerance");
      node_of[nd] = p_.add_node({t.data[0], t.data[1], t.data[2]}, tol);
    }
    for (const ego ed : edges) {
      const Topology t = topology(ed);
      double tol = 0;
      check(SOMA_EGL(getTolerance)(ed, &tol), "getTolerance");
      const std::int32_t n0 = node_of.at(t.children.at(0));
      const std::int32_t n1 = t.children.size() > 1 ? node_of.at(t.children[1]) : n0;
      const std::int32_t c = t.mtype == DEGENERATE ? -1 : geometry(t.geom);
      edge_of[ed] = p_.add_edge(c, n0, n1, t.data[0], t.data[1], tol);
    }
    std::vector<std::int32_t> mine;
    for (const ego fc : faces) {
      const Topology t = topology(fc);
      double tol = 0;
      check(SOMA_EGL(getTolerance)(fc, &tol), "getTolerance");
      const std::int32_t s = geometry(t.geom);
      std::vector<std::vector<ModelParts::Use>> loops;
      for (std::size_t l = 0; l < t.children.size(); ++l) {
        const Topology lt = topology(t.children[l]);
        const std::size_t n_uses = lt.senses.size();
        std::vector<ModelParts::Use> uses;
        for (std::size_t k = 0; k < n_uses; ++k) {
          const std::int32_t pc = lt.geom != nullptr ? geometry(lt.children[n_uses + k]) : -1;
          uses.push_back({edge_of.at(lt.children[k]), static_cast<std::int8_t>(lt.senses[k]), pc});
        }
        // The outer loop first.
        const bool outer = l < t.senses.size() && t.senses[l] > 0;
        if (outer) {
          loops.insert(loops.begin(), std::move(uses));
        } else {
          loops.push_back(std::move(uses));
        }
      }
      mine.push_back(p_.add_face(s, t.mtype == SREVERSE ? -1 : 1, {t.data[0], t.data[1], t.data[2], t.data[3]},
                                 loops, tol));
    }
    int oclass = 0, mtype = 0;
    ego top = nullptr, prev = nullptr, next = nullptr;
    check(SOMA_EGL(getInfo)(b, &oclass, &mtype, &top, &prev, &next), "getInfo");
    const BodyType type = mtype == SOLIDBODY ? BodyType::solid : mtype == WIREBODY ? BodyType::wire : BodyType::sheet;
    p_.add_body(type, mine);
  }

 private:
  ModelParts& p_;
  std::map<ego, std::int32_t> done_;
};

}  // namespace

bool egads_available() noexcept { return true; }

Model egads_model(std::span<const std::byte> stream) {
  Context ctx;
  ego model = nullptr;
  check(SOMA_EGL(importModel)(ctx.get(), stream.size(), reinterpret_cast<const char*>(stream.data()), &model),
        "importModel");
  const Topology t = topology(model);
  ModelParts p;
  Importer in(p);
  for (const ego b : t.children) in.body(b);
  return Model(std::move(p));
}

Model load_egads(const Comm& comm, const std::string& path, int root) {
  std::vector<std::byte> bytes;
  std::int64_t n = -1;
  if (comm.rank() == root) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (f) {
      const auto size = static_cast<std::size_t>(f.tellg());
      bytes.resize(size);
      f.seekg(0);
      if (f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) {
        n = static_cast<std::int64_t>(size);
      }
    }
  }
  comm.bcast(std::span<std::int64_t>(&n, 1), root);
  if (n < 0) throw std::runtime_error("soma::geom::load_egads: cannot read " + path);
  bytes.resize(static_cast<std::size_t>(n));
  comm.bcast_bytes(std::span<std::byte>(bytes), root);
  return egads_model(bytes);
}

}  // namespace soma::geom
