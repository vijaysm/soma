// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022-2026, Vijay Mahadevan.

#ifndef SOMA_GEOM_EGADS_HPP_
#define SOMA_GEOM_EGADS_HPP_

/// \file
/// Models from EGADS (the Engineering Sketch Pad's geometry kernel, by
/// Haimes and Dannenhoffer) through EGADSlite, its read-only, OpenCASCADE-free
/// library: a model exported by EG_exportModel (a .egadslite file, or a
/// stream refine or PETSc keeps) becomes a soma::geom::Model, its geometry
/// word for word:
///
/// ```
///   const soma::geom::Model wing = soma::geom::load_egads(comm, "wing.egadslite");
/// ```
///
/// STEP, IGES and native .egads files need full EGADS (with OpenCASCADE) to
/// export first: EG_loadModel then EG_exportModel, once, on one machine.
///
/// Every body of the model is kept, its nodes, edges, faces and geometry
/// numbered body after body (EG_indexBodyTopo order within each). Trimmed
/// curves and surfaces become what they trim (the topology holds the
/// ranges); Bezier curves and surfaces become B-splines with the same points;
/// each face's outer loop comes first; entity tolerances are EGADS's.
///
/// Built only with SOMA_ENABLE_EGADS (EGADSlite from EGADS_ROOT); without it
/// these throw std::runtime_error.

#include <cstddef>
#include <span>
#include <string>

#include "soma/geom/model.hpp"
#include "soma/parallel/comm.hpp"

namespace soma::geom {

/// Whether this SOMA was built with EGADSlite.
bool egads_available() noexcept;

/// The model of an EGADSlite stream. Throws std::invalid_argument for a
/// stream EGADSlite cannot import or geometry SOMA does not evaluate (it
/// names the entity and kind).
Model egads_model(std::span<const std::byte> stream);

/// Collective: rank root reads the file, one broadcast gives every rank its
/// bytes, each rank imports them. Throws std::runtime_error on every rank if
/// root cannot read the file, and as egads_model.
Model load_egads(const Comm& comm, const std::string& path, int root = 0);

}  // namespace soma::geom

#endif  // SOMA_GEOM_EGADS_HPP_
