// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

// SOMA's solvers across the execution spaces of the build: the host parallel
// backend and the device. Each rank builds its own n^3 hex box (no MPI
// communication inside a workflow, as bench_backends) and runs:
//
//   fem_space            FemSpace's construction: the element and vertex tables
//   assemble.<mode>      the Laplacian, gathered, atomic or colored
//   load                 the right-hand side of f = 1
//   cg                   Jacobi-preconditioned CG, a fixed number of iterations
//   cg_exact             the same with exact (reproducible) sums
//   fv_setup             FvSpace's construction and the normal fluxes of a swirl
//   fv_step              upwind finite-volume steps
//
// ns_per_op is per element, per row and iteration for CG, per element and step
// for fv_step. The spaces compute the same quantities and must agree: to a
// relative 1e-6 (contraction rounds the host and the device apart, and CG
// carries it through its iterations), and bit for bit for cg_exact and
// fv_step in a SOMA_REPRODUCIBLE=ON build. A disagreement exits 2.
//
//   bench_solvers [--json] [--repeats N] [--iterations N] [--steps N] [n...]

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "harness.hpp"
#include "soma/algorithms/cg.hpp"
#include "soma/algorithms/csr.hpp"
#include "soma/algorithms/fem_space.hpp"
#include "soma/algorithms/fv.hpp"
#include "soma/config.hpp"
#include "soma/core/mesh.hpp"
#include "soma/core/transfer.hpp"
#include "soma/parallel/comm.hpp"
#include "soma/parallel/ghosts.hpp"
#include "soma/runtime/scope_guard.hpp"
#include "soma/testing/box_mesh.hpp"

namespace soma::bench {

struct One {
  KOKKOS_INLINE_FUNCTION Real operator()(Real, Real, Real) const { return 1; }
};

// A rigid rotation about the box's vertical centre line.
struct Swirl {
  KOKKOS_INLINE_FUNCTION Kokkos::Array<Real, 3> operator()(Real x, Real y, Real) const {
    constexpr Real omega = 2 * 3.14159265358979323846;
    return {-omega * (y - Real{0.5}), omega * (x - Real{0.5}), 0};
  }
};

// The checksum the spaces must agree on: the first n entries, or their
// absolute values, added on the host in index order (the same order, and so
// the same bits, whichever space computed them).
template <class MemSpace>
Real sum(const View1<const Real, MemSpace>& v, LO n, bool absolute = false) {
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, v);
  Real total = 0;
  for (LO i = 0; i < n; ++i) total += absolute ? std::abs(h(i)) : h(i);
  return total;
}

struct Result {
  Result(std::string w, std::string s) : workflow(std::move(w)), space(std::move(s)) {}
  std::string workflow;
  std::string space;
  Real value = 0;      // what the spaces must agree on
  bool exact = false;  // bit for bit in a reproducible build
  Timing timing;
};

struct Settings {
  int iterations = 100;
  int steps = 20;
};

template <class Exec>
void run_space(Runner& runner, const Comm& self, const HostMesh& host, const Settings& s,
               std::vector<Result>& results) {
  using M = typename Exec::memory_space;
  const std::string space = Exec::name();
  const std::int64_t ne = host.count(host.dim());
  const Mesh<M> mesh = host.mirror_view<M>(TransferOptions::everything());
  Kokkos::fence();
  const auto none = [] {};

  std::optional<FemSpace<M>> fem;
  {
    Result r("fem_space", space);
    r.timing = runner.run("solvers", r.workflow, space, ne, none, [&] {
      fem.reset();
      fem.emplace(self, mesh, Assembly::gather);
      Kokkos::fence();
    });
    r.value = static_cast<Real>(fem->rows());
    results.push_back(r);
  }
  std::optional<CsrMatrix<M>> a;
  for (const Assembly mode : {Assembly::gather, Assembly::atomic, Assembly::colored}) {
    const char* name = mode == Assembly::gather ? "gather" : mode == Assembly::atomic ? "atomic" : "colored";
    std::optional<FemSpace<M>> other;
    if (mode != Assembly::gather) other.emplace(self, mesh, mode);
    const FemSpace<M>& f = mode == Assembly::gather ? *fem : *other;
    std::optional<CsrMatrix<M>> k;
    Result r(std::string("assemble.") + name, space);
    r.timing = runner.run("solvers", r.workflow, space, ne, none, [&] {
      k.reset();
      k.emplace(f.laplacian(self));
      Kokkos::fence();
    });
    // The entries of a Laplacian sum to about zero; their sizes do not.
    r.value = sum<M>(View1<const Real, M>(k->values), static_cast<LO>(k->values.extent(0)), true);
    results.push_back(r);
    if (mode == Assembly::gather) a = std::move(k);
  }
  View1<Real, M> b;
  {
    Result r("load", space);
    r.timing = runner.run("solvers", r.workflow, space, ne, none, [&] {
      b = fem->load(self, One{});
      Kokkos::fence();
    });
    r.value = sum<M>(View1<const Real, M>(b), fem->rows());
    results.push_back(r);
  }
  const auto zero = fem->vector();
  apply_dirichlet(*a, b, fem->boundary(), View1<const Real, M>(zero));
  for (const bool exact : {false, true}) {
    CgOptions options;
    options.rtol = 0;
    options.atol = 0;
    options.max_iterations = s.iterations;
    options.reproducible = exact;
    auto u = fem->vector();
    Result r(exact ? "cg_exact" : "cg", space);
    r.exact = exact;
    r.timing = runner.run(
        "solvers", r.workflow, space, static_cast<std::int64_t>(fem->rows()) * s.iterations,
        [&] { Kokkos::deep_copy(u, Real{0}); },
        [&] {
          cg(self, *fem, *a, View1<const Real, M>(b), u, options);
          Kokkos::fence();
        });
    r.value = sum<M>(View1<const Real, M>(u), fem->rows());
    results.push_back(r);
  }

  std::optional<FvSpace<M>> fv;
  View1<Real, M> phi;
  {
    Result r("fv_setup", space);
    r.timing = runner.run("solvers", r.workflow, space, ne, none, [&] {
      fv.reset();
      fv.emplace(self, mesh, FvScheme::upwind);
      phi = fv->normal_flux(Swirl{});
      Kokkos::fence();
    });
    r.value = sum<M>(View1<const Real, M>(phi), static_cast<LO>(phi.extent(0)));
    results.push_back(r);
  }
  {
    const View1<const Real, M> fluxes(phi);
    const Real dt = Real{0.5} * fv->max_dt(self, fluxes);
    auto c = fv->vector();
    // The tracer every repeat starts from, set on the host so that every space
    // starts alike: a copy even where c is host memory, which the steps change.
    const auto start = Kokkos::create_mirror(Kokkos::HostSpace{}, c);
    for (std::size_t e = 0; e < start.extent(0); ++e) start(e) = static_cast<Real>(e % 7) / 7;
    Result r("fv_step", space);
    r.exact = true;
    r.timing = runner.run(
        "solvers", r.workflow, space, ne * s.steps, [&] { Kokkos::deep_copy(c, start); },
        [&] {
          for (int n = 0; n < s.steps; ++n) fv->step(self, fluxes, c, dt);
          Kokkos::fence();
        });
    r.value = sum<M>(View1<const Real, M>(c), static_cast<LO>(fv->rows()));
    results.push_back(r);
  }
}

// Returns false when two spaces disagree.
bool report(const Comm& comm, const std::string& mesh, const std::vector<Result>& results,
            const std::string& base, Runner& runner, bool json) {
  bool ok = true;
  std::map<std::string, std::vector<const Result*>> by_workflow;
  std::vector<std::string> order;
  for (const Result& r : results) {
    if (by_workflow[r.workflow].empty()) order.push_back(r.workflow);
    by_workflow[r.workflow].push_back(&r);
  }
  for (const std::string& w : order) {
    const auto& rows = by_workflow[w];
    const Result* first = rows.front();
    for (const Result* r : rows) {
      if (!json && r != first && first->space == base) runner.compare(first->timing, r->timing, base + "/" + r->space);
      const bool bitwise = SOMA_REPRODUCIBLE_BUILD && r->exact;
      const Real scale = std::max(std::abs(first->value), Real{1e-300});
      const bool same = bitwise ? r->value == first->value
                                : std::abs(r->value - first->value) <= Real{1e-6} * scale;
      if (!same || !std::isfinite(r->value)) {
        ok = false;
        if (comm.rank() == 0) {
          std::cerr.precision(17);
          std::cerr << "[bench] " << mesh << " " << w << ": " << first->space << " " << first->value << " but "
                    << r->space << " " << r->value << (bitwise ? " (bit for bit expected)" : "") << "\n";
        }
      }
    }
  }
  return ok;
}

bool run_mesh(const Comm& comm, const std::string& name, const HostMesh& host, int repeats, bool json,
              const Settings& s) {
  Runner runner(comm, make_environment(comm, name, repeats), json);
  if (!json) print_environment(comm, make_environment(comm, name, repeats));
  const Comm self = Comm::self();
  using HostExec = Kokkos::DefaultHostExecutionSpace;
  using DevExec = Kokkos::DefaultExecutionSpace;
  std::vector<Result> results;
  run_space<HostExec>(runner, self, host, s, results);
  if constexpr (!std::is_same_v<DevExec, HostExec>) run_space<DevExec>(runner, self, host, s, results);
  return report(comm, name, results, HostExec::name(), runner, json);
}

}  // namespace soma::bench

int main(int argc, char** argv) {
  const soma::ScopeGuard guard(argc, argv);
  const soma::Comm comm = soma::Comm::world();
  bool json = false;
  int repeats = 5;
  soma::bench::Settings settings;
  std::vector<int> sizes;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--json") {
      json = true;
    } else if (a == "--repeats" && i + 1 < argc) {
      repeats = std::atoi(argv[++i]);
    } else if (a == "--iterations" && i + 1 < argc) {
      settings.iterations = std::atoi(argv[++i]);
    } else if (a == "--steps" && i + 1 < argc) {
      settings.steps = std::atoi(argv[++i]);
    } else if (std::atoi(a.c_str()) > 0) {
      sizes.push_back(std::atoi(a.c_str()));
    } else if (a.rfind("--kokkos-", 0) != 0) {
      if (comm.rank() == 0) std::cerr << "bench_solvers: unknown argument " << a << "\n";
      return 1;
    }
  }
  if (repeats < 1 || settings.iterations < 1 || settings.steps < 1) {
    if (comm.rank() == 0) std::cerr << "bench_solvers: --repeats, --iterations and --steps take a count >= 1\n";
    return 1;
  }
  if (sizes.empty()) sizes = {32, 64};
  bool ok = true;
  for (const int n : sizes) {
    soma::testing::BoxSpec spec;
    spec.nx = spec.ny = spec.nz = n;
    spec.element = soma::Topology::hex;
    spec.ordering = soma::Ordering::type_major_sfc;
    soma::HostMesh host = soma::testing::box_mesh(spec);
    host.add_ghosts(soma::Comm::self(), soma::GhostOptions{1, 0, false});
    ok = soma::bench::run_mesh(comm, "hex_" + std::to_string(n), host, repeats, json, settings) && ok;
  }
  return ok ? 0 : 2;
}
