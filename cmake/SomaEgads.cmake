# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2022-2026, Vijay Mahadevan.

# Finds EGADSlite for soma/geom/egads.hpp. Point EGADS_ROOT (or ESP_ROOT) at
# a directory with include/ and lib/ holding EGADSlite's header and library.
# Two spellings exist: ESP's own (egads.h, EG_ functions) and PETSc's copy
# (egads_lite.h, EGlite_ functions); SOMA_EGADS_LITE_PREFIX records which.
set(_soma_egads_hints ${EGADS_ROOT} $ENV{EGADS_ROOT} ${ESP_ROOT} $ENV{ESP_ROOT})
find_path(SOMA_EGADS_INCLUDE_DIR NAMES egads_lite.h egads.h HINTS ${_soma_egads_hints} PATH_SUFFIXES include)
find_library(SOMA_EGADSLITE_LIBRARY NAMES egadslite HINTS ${_soma_egads_hints} PATH_SUFFIXES lib)
if(NOT SOMA_EGADS_INCLUDE_DIR OR NOT SOMA_EGADSLITE_LIBRARY)
  message(FATAL_ERROR "SOMA_ENABLE_EGADS=ON but EGADSlite was not found (header ${SOMA_EGADS_INCLUDE_DIR}, "
    "library ${SOMA_EGADSLITE_LIBRARY}): set EGADS_ROOT to a directory with include/ and lib/")
endif()
if(EXISTS "${SOMA_EGADS_INCLUDE_DIR}/egads_lite.h")
  set(SOMA_EGADS_LITE_PREFIX 1)
else()
  set(SOMA_EGADS_LITE_PREFIX 0)
endif()
if(NOT TARGET soma::egadslite)
  add_library(soma::egadslite UNKNOWN IMPORTED GLOBAL)
  set_target_properties(soma::egadslite PROPERTIES
    IMPORTED_LOCATION "${SOMA_EGADSLITE_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SOMA_EGADS_INCLUDE_DIR}"
    INTERFACE_COMPILE_DEFINITIONS "SOMA_EGADS_LITE_PREFIX=${SOMA_EGADS_LITE_PREFIX}")
endif()
message(STATUS "SOMA: EGADSlite ${SOMA_EGADSLITE_LIBRARY} (EGlite_ names: ${SOMA_EGADS_LITE_PREFIX})")
unset(_soma_egads_hints)
