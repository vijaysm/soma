// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_GEOM_MODEL_VIEW_HPP_
#define SOMA_GEOM_MODEL_VIEW_HPP_

/// \file
/// A model's arrays in one memory space: DeviceModel owns them, ModelView is
/// the handle kernels copy (unmanaged views, as MeshView):
///
/// ```
///   const soma::geom::DeviceModel<Kokkos::DefaultExecutionSpace::memory_space> d(model);
///   const auto g = d.view();
///   Kokkos::parallel_for(n, KOKKOS_LAMBDA(int i) { ... soma::geom::face_point(g, f, u, v) ... });
/// ```
///
/// host_view(model) wraps a Model's own vectors, without copying, for the
/// host evaluators; it is valid while the model lives.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>

#include "soma/core/types.hpp"
#include "soma/core/view_types.hpp"
#include "soma/geom/model.hpp"

namespace soma::geom {

template <class MemSpace>
struct ModelView {
  template <class T>
  using V = UView1<T, MemSpace>;

  std::int32_t num_geometry = 0, num_nodes = 0, num_edges = 0, num_faces = 0, num_loops = 0, num_bodies = 0;

  V<std::uint8_t> geom_kind, geom_dim, geom_periodic;
  V<std::int32_t> geom_ref, int_offsets, ints, real_offsets;
  V<Real> geom_range, reals;

  V<Real> node_xyz, node_tol;

  V<std::int32_t> edge_curve, edge_nodes;
  V<std::uint8_t> edge_type;
  V<Real> edge_range, edge_tol;

  V<std::int32_t> face_surface, face_loop_offsets, loop_use_offsets, use_edge, use_pcurve;
  V<std::int8_t> face_sense, loop_outer, use_sense;
  V<Real> face_range, face_tol;

  V<std::int32_t> body_face_offsets, body_faces;

  V<std::int32_t> loop_poly_offsets, node_edge_offsets, node_edges, edge_face_offsets, edge_faces;
  V<std::uint8_t> edge_seam;
  V<Real> loop_poly, node_box, edge_box, face_box;

  KOKKOS_INLINE_FUNCTION Kind kind(std::int32_t g) const { return static_cast<Kind>(geom_kind(g)); }
  KOKKOS_INLINE_FUNCTION const std::int32_t* int_data(std::int32_t g) const { return ints.data() + int_offsets(g); }
  KOKKOS_INLINE_FUNCTION const Real* real_data(std::int32_t g) const { return reals.data() + real_offsets(g); }
};

/// The model's vectors seen as host views, without copies. Valid while
/// `model` lives and is not moved.
ModelView<Kokkos::HostSpace> host_view(const Model& model);

/// The model's arrays copied into MemSpace.
template <class MemSpace>
class DeviceModel {
 public:
  DeviceModel() = default;
  explicit DeviceModel(const Model& model) {
    const auto& p = model.parts();
    const auto& d = model.derived();
    v_.num_geometry = model.num_geometry();
    v_.num_nodes = model.num_nodes();
    v_.num_edges = model.num_edges();
    v_.num_faces = model.num_faces();
    v_.num_loops = model.num_loops();
    v_.num_bodies = model.num_bodies();
    v_.geom_kind = put(p.geom_kind, "geom_kind");
    v_.geom_dim = put(p.geom_dim, "geom_dim");
    v_.geom_periodic = put(p.geom_periodic, "geom_periodic");
    v_.geom_ref = put(p.geom_ref, "geom_ref");
    v_.int_offsets = put(p.int_offsets, "int_offsets");
    v_.ints = put(p.ints, "ints");
    v_.real_offsets = put(p.real_offsets, "real_offsets");
    v_.geom_range = put(p.geom_range, "geom_range");
    v_.reals = put(p.reals, "reals");
    v_.node_xyz = put(p.node_xyz, "node_xyz");
    v_.node_tol = put(p.node_tol, "node_tol");
    v_.edge_curve = put(p.edge_curve, "edge_curve");
    v_.edge_nodes = put(p.edge_nodes, "edge_nodes");
    v_.edge_type = put(p.edge_type, "edge_type");
    v_.edge_range = put(p.edge_range, "edge_range");
    v_.edge_tol = put(p.edge_tol, "edge_tol");
    v_.face_surface = put(p.face_surface, "face_surface");
    v_.face_loop_offsets = put(p.face_loop_offsets, "face_loop_offsets");
    v_.loop_use_offsets = put(p.loop_use_offsets, "loop_use_offsets");
    v_.use_edge = put(p.use_edge, "use_edge");
    v_.use_pcurve = put(p.use_pcurve, "use_pcurve");
    v_.face_sense = put(p.face_sense, "face_sense");
    v_.loop_outer = put(p.loop_outer, "loop_outer");
    v_.use_sense = put(p.use_sense, "use_sense");
    v_.face_range = put(p.face_range, "face_range");
    v_.face_tol = put(p.face_tol, "face_tol");
    v_.body_face_offsets = put(p.body_face_offsets, "body_face_offsets");
    v_.body_faces = put(p.body_faces, "body_faces");
    v_.loop_poly_offsets = put(d.loop_poly_offsets, "loop_poly_offsets");
    v_.loop_poly = put(d.loop_poly, "loop_poly");
    v_.node_edge_offsets = put(d.node_edge_offsets, "node_edge_offsets");
    v_.node_edges = put(d.node_edges, "node_edges");
    v_.edge_face_offsets = put(d.edge_face_offsets, "edge_face_offsets");
    v_.edge_faces = put(d.edge_faces, "edge_faces");
    v_.edge_seam = put(d.edge_seam, "edge_seam");
    v_.node_box = put(d.node_box, "node_box");
    v_.edge_box = put(d.edge_box, "edge_box");
    v_.face_box = put(d.face_box, "face_box");
  }

  /// Valid while this DeviceModel (or a copy of it) lives.
  const ModelView<MemSpace>& view() const noexcept { return v_; }

 private:
  /// An array of the model copied into MemSpace; the view's unmanaged handle
  /// aliases it, and owned_ keeps it.
  template <class T>
  UView1<T, MemSpace> put(const std::vector<T>& h, const char* name) {
    View1<T, MemSpace> out(Kokkos::view_alloc(std::string("soma::geom::") + name, Kokkos::WithoutInitializing),
                           h.size());
    if (!h.empty()) {
      const Kokkos::View<const T*, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          src(h.data(), h.size());
      Kokkos::deep_copy(out, src);
    }
    owned_.push_back(std::make_shared<View1<T, MemSpace>>(out));
    return UView1<T, MemSpace>(out.data(), out.extent(0));
  }
  /// Enumerations travel as their underlying bytes.
  template <class E>
    requires std::is_enum_v<E>
  UView1<std::uint8_t, MemSpace> put(const std::vector<E>& h, const char* name) {
    std::vector<std::uint8_t> b(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) b[i] = static_cast<std::uint8_t>(h[i]);
    return put(b, name);
  }

  std::vector<std::shared_ptr<void>> owned_;
  ModelView<MemSpace> v_{};
};

}  // namespace soma::geom

#endif  // SOMA_GEOM_MODEL_VIEW_HPP_
