# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2022-2026, Vijay Mahadevan.

# Example programs, one per algorithm; they read and write meshes, so they
# need HDF5, and compute in Kokkos's default execution space: on the GPU of a
# GPU build. With tests on, each runs on a bundled mesh, and with MPI at
# several ranks too: two on the host, one for each GPU otherwise.
add_executable(laplacian_smooth laplacian_smooth.cpp)
target_link_libraries(laplacian_smooth PRIVATE soma soma_warnings)
soma_target_kokkos_sources(laplacian_smooth)
add_executable(poisson poisson.cpp)
target_link_libraries(poisson PRIVATE soma soma_warnings)
soma_target_kokkos_sources(poisson)
add_executable(advect advect.cpp)
target_link_libraries(advect PRIVATE soma soma_warnings)
soma_target_kokkos_sources(advect)
add_executable(remap remap.cpp)
target_link_libraries(remap PRIVATE soma soma_warnings)
soma_target_kokkos_sources(remap)
add_executable(refine refine.cpp)
target_link_libraries(refine PRIVATE soma soma_warnings)
soma_target_kokkos_sources(refine)
add_executable(regional_refine regional_refine.cpp)
target_link_libraries(regional_refine PRIVATE soma soma_warnings)
soma_target_kokkos_sources(regional_refine)
# The example's own arithmetic rounds as Python's: no fused multiply-adds (pipeline_arith.cpp only).
# The Fortran pipeline links it too, for its digests and printing.
add_library(pipeline_arith OBJECT pipeline_arith.cpp)
target_link_libraries(pipeline_arith PRIVATE soma_warnings)
target_compile_options(pipeline_arith PRIVATE
  "$<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>"
  "$<$<CXX_COMPILER_ID:Clang,AppleClang,GNU,IntelLLVM>:-ffp-contract=off>"
  "$<$<CXX_COMPILER_ID:Intel>:-fp-model=precise;-no-fma>"
  "$<$<CXX_COMPILER_ID:NVHPC,PGI>:-Mnofma>")
add_executable(pipeline pipeline.cpp)
target_link_libraries(pipeline PRIVATE soma soma_warnings pipeline_arith)
soma_target_kokkos_sources(pipeline)

# The GPUs the tests may use, SOMA_TEST_GPUS: a count, or AUTO for those the
# vendor's tool lists on this node (one, said aloud, when it cannot tell).
function(soma_example_test_gpus out)
  set(_n "${SOMA_TEST_GPUS}")
  if(_n MATCHES "^[1-9][0-9]*$")
    set(${out} ${_n} PARENT_SCOPE)
    return()
  endif()
  string(TOUPPER "${_n}" _mode)
  if(NOT _mode STREQUAL "AUTO")
    message(FATAL_ERROR "SOMA_TEST_GPUS must be AUTO or a count of GPUs, 1 or more (got '${SOMA_TEST_GPUS}')")
  endif()
  set(_n 0)
  if(SOMA_KOKKOS_GPU_BACKEND STREQUAL "CUDA")
    find_program(SOMA_NVIDIA_SMI nvidia-smi)
    mark_as_advanced(SOMA_NVIDIA_SMI)
    if(SOMA_NVIDIA_SMI)
      execute_process(COMMAND ${SOMA_NVIDIA_SMI} --query-gpu=index --format=csv,noheader
        OUTPUT_VARIABLE _listed RESULT_VARIABLE _status ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(_status EQUAL 0 AND NOT _listed STREQUAL "")
        string(REGEX MATCHALL "[^\n]+" _lines "${_listed}")
        list(LENGTH _lines _n)
      endif()
    endif()
  endif()
  if(_n EQUAL 0)
    message(STATUS "SOMA: cannot count the ${SOMA_KOKKOS_GPU_BACKEND} GPUs of this node; the example tests "
      "use one (set SOMA_TEST_GPUS to the number there are)")
    set(_n 1)
  endif()
  set(${out} ${_n} PARENT_SCOPE)
endfunction()

if(SOMA_ENABLE_TESTS)
  set(in "${PROJECT_SOURCE_DIR}/data/64bricks_1khex.h5m")
  # Ranks of the MPI runs (0: none). On the host, two. On GPUs, one rank for
  # each: none on a single GPU, where the plain runs below are already one
  # rank on that one device, and N on N GPUs, each rank of a node on a device
  # of its own (Kokkos's default; MPIEXEC_PREFLAGS place the ranks on nodes).
  set(ranks 0)
  if(SOMA_ENABLE_MPI)
    if(SOMA_KOKKOS_HAS_GPU)
      soma_example_test_gpus(gpus)
      if(gpus GREATER 1)
        set(ranks ${gpus})
      endif()
      message(STATUS "SOMA: example tests on ${gpus} ${SOMA_KOKKOS_GPU_BACKEND} GPU(s), one MPI rank each")
    else()
      set(ranks 2)
    endif()
  endif()
  set(launch ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS})

  add_test(NAME example_laplacian_smooth
    COMMAND laplacian_smooth --iterations 5 ${in} ${CMAKE_CURRENT_BINARY_DIR}/smoothed.vtk)
  if(ranks)
    add_test(NAME example_laplacian_smooth.np${ranks}
      COMMAND ${launch} $<TARGET_FILE:laplacian_smooth> ${MPIEXEC_POSTFLAGS} --iterations 5 --tolerance 1e-9 ${in}
              ${CMAKE_CURRENT_BINARY_DIR}/smoothed_np${ranks}.soma)
    set_tests_properties(example_laplacian_smooth.np${ranks} PROPERTIES TIMEOUT 60 PROCESSORS ${ranks})
  endif()
  # Both runs give the solution's largest value, whatever the ranks and assembly.
  add_test(NAME example_poisson COMMAND poisson ${in} ${CMAKE_CURRENT_BINARY_DIR}/poisson.vtk)
  set_tests_properties(example_poisson PROPERTIES PASS_REGULAR_EXPRESSION "max u 9[.]090723e-01")
  if(ranks)
    add_test(NAME example_poisson.np${ranks}
      COMMAND ${launch} $<TARGET_FILE:poisson> ${MPIEXEC_POSTFLAGS} --assembly colored ${in}
              ${CMAKE_CURRENT_BINARY_DIR}/poisson_np${ranks}.soma)
    set_tests_properties(example_poisson.np${ranks} PROPERTIES TIMEOUT 60 PROCESSORS ${ranks}
      PASS_REGULAR_EXPRESSION "max u 9[.]090723e-01")
  endif()
  # Reproducible, both runs give the same totals to the last digit: those of
  # a host build, which a GPU matches for certain only in a build that keeps
  # arithmetic as written (SOMA_REPRODUCIBLE=ON); the last three digits are
  # left open otherwise. Upwind in the rotation that crosses the walls keeps
  # its results bit for bit.
  if(SOMA_KOKKOS_HAS_GPU AND NOT SOMA_REPRODUCIBLE_BUILD)
    set(advected_upwind "total 6[.]948772654115[0-9]+e-01 before, 4[.]446464981696[0-9]+e-01 after")
    set(confined_totals "total 2[.]061703740944[0-9]+e-01 before, 2[.]061703740944[0-9]+e-01 after")
  else()
    set(advected_upwind "total 6[.]948772654115442e-01 before, 4[.]446464981696669e-01 after")
    set(confined_totals "total 2[.]061703740944819e-01 before, 2[.]061703740944818e-01 after")
  endif()
  add_test(NAME example_advect.upwind
    COMMAND advect --soma-reproducible --scheme upwind --flow rigid ${in} ${CMAKE_CURRENT_BINARY_DIR}/advect_upwind.vtk)
  set_tests_properties(example_advect.upwind PROPERTIES PASS_REGULAR_EXPRESSION "${advected_upwind}")
  # Bounded in the confined flow: nothing crosses the walls, so the total stays to rounding. The least u, at
  # rounding level, is not pinned.
  string(CONCAT advected "bounded, confined flow, 100 steps of 1[.]592e-02 in [A-Za-z]+; ${confined_totals}; "
               "u in [[][-+.0-9e]+, 1[.]199141e-01[]]")
  add_test(NAME example_advect COMMAND advect --soma-reproducible ${in} ${CMAKE_CURRENT_BINARY_DIR}/advect.vtk)
  set_tests_properties(example_advect PROPERTIES PASS_REGULAR_EXPRESSION "${advected}")
  if(ranks)
    add_test(NAME example_advect.np${ranks}
      COMMAND ${launch} $<TARGET_FILE:advect> ${MPIEXEC_POSTFLAGS} --soma-reproducible ${in}
              ${CMAKE_CURRENT_BINARY_DIR}/advect_np${ranks}.soma)
    set_tests_properties(example_advect.np${ranks} PROPERTIES TIMEOUT 60 PROCESSORS ${ranks}
      PASS_REGULAR_EXPRESSION "${advected}")
  endif()
  # The grid covers the source mesh: the total comes through, on any ranks.
  set(plane "${PROJECT_SOURCE_DIR}/data/hybrid_3quad_1tri.h5m")
  set(remapped "total 2[.]7464101622e[+]01 on the source, 2[.]7464101622e[+]01 on the grid")
  add_test(NAME example_remap COMMAND remap ${plane} ${CMAKE_CURRENT_BINARY_DIR}/remap.vtk)
  set_tests_properties(example_remap PROPERTIES PASS_REGULAR_EXPRESSION "${remapped}")
  if(SOMA_ENABLE_MPI)
    add_test(NAME example_remap.np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:remap> ${MPIEXEC_POSTFLAGS} ${plane} ${CMAKE_CURRENT_BINARY_DIR}/remap_np2.soma)
    set_tests_properties(example_remap.np2 PROPERTIES TIMEOUT 60 PROCESSORS 2 PASS_REGULAR_EXPRESSION "${remapped}")
  endif()
  # And bricks onto tets.
  add_test(NAME example_remap3d COMMAND remap --n 12 ${in} ${CMAKE_CURRENT_BINARY_DIR}/remap3d.vtk)
  set_tests_properties(example_remap3d PROPERTIES
    PASS_REGULAR_EXPRESSION "total 1[.]2894214008e[+]02 on the source, 1[.]2894214008e[+]02 on the grid")
  # Refinement: 12^3 bricks into 24^3, the same on two ranks; the plane mesh twice.
  set(error "linear field error ([0-9][.][0-9]e-1[4-9]|0[.]0e[+]00)")
  set(refined "cells 1728 -> 13824, vertices 2197 -> 15625, 0 hanging; ${error}")
  add_test(NAME example_refine COMMAND refine ${in} ${CMAKE_CURRENT_BINARY_DIR}/refined.vtk)
  set_tests_properties(example_refine PROPERTIES PASS_REGULAR_EXPRESSION "${refined}")
  if(SOMA_ENABLE_MPI)
    add_test(NAME example_refine.np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:refine> ${MPIEXEC_POSTFLAGS} ${in} ${CMAKE_CURRENT_BINARY_DIR}/refined_np2.soma)
    set_tests_properties(example_refine.np2 PROPERTIES TIMEOUT 60 PROCESSORS 2 PASS_REGULAR_EXPRESSION "${refined}")
  endif()
  add_test(NAME example_refine_plane COMMAND refine --levels 2 ${plane} ${CMAKE_CURRENT_BINARY_DIR}/refined2.vtk)
  set_tests_properties(example_refine_plane PROPERTIES
    PASS_REGULAR_EXPRESSION "cells 64 -> 1024, vertices 75 -> 969, 0 hanging; ${error}")
  # Marked refinement towards a corner: with hanging vertices, and conforming, on one and two ranks alike.
  add_test(NAME example_refine_marked
    COMMAND refine --levels 3 --marked 0.5 ${plane} ${CMAKE_CURRENT_BINARY_DIR}/marked.vtk)
  set_tests_properties(example_refine_marked PROPERTIES
    PASS_REGULAR_EXPRESSION "cells 64 -> 730, vertices 75 -> 751, 35 hanging; ${error}")
  set(conformed "cells 1728 -> 39998, vertices 2197 -> 29419, 0 hanging; ${error}")
  add_test(NAME example_refine_conforming
    COMMAND refine --levels 2 --marked 0.4 --conforming ${in} ${CMAKE_CURRENT_BINARY_DIR}/conforming.vtk)
  set_tests_properties(example_refine_conforming PROPERTIES PASS_REGULAR_EXPRESSION "${conformed}")
  if(SOMA_ENABLE_MPI)
    add_test(NAME example_refine_conforming.np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:refine> ${MPIEXEC_POSTFLAGS} --levels 2 --marked 0.4 --conforming ${in}
              ${CMAKE_CURRENT_BINARY_DIR}/conforming_np2.soma)
    set_tests_properties(example_refine_conforming.np2 PROPERTIES TIMEOUT 60 PROCESSORS 2
                         PASS_REGULAR_EXPRESSION "${conformed}")
  endif()
  # (No semicolon in a pattern: CMake would split it into several, any of which passes.)
  # A regionally refined cubed sphere: CONUS, one pass at ne4 to 300 km, on one and two ranks alike; a box
  # across the antimeridian; the saved mesh read back needs no further pass.
  set(regional "passes 1. cells 96 -> 252. radius 6.37122e[+]06\n[^#]*\noptimized [^#]*finest cells' mean size")
  add_test(NAME example_regional_refine
    COMMAND regional_refine --ne 4 --km 300 --smooth 3 --save ${CMAKE_CURRENT_BINARY_DIR}/regional.soma
            ${CMAKE_CURRENT_BINARY_DIR}/regional)
  set_tests_properties(example_regional_refine PROPERTIES PASS_REGULAR_EXPRESSION "${regional}[^#]*saved "
                       FIXTURES_SETUP regional_mesh)
  add_test(NAME example_regional_refine_again
    COMMAND regional_refine --mesh ${CMAKE_CURRENT_BINARY_DIR}/regional.soma --km 300 --smooth 0
            ${CMAKE_CURRENT_BINARY_DIR}/regional_again)
  set_tests_properties(example_regional_refine_again PROPERTIES PASS_REGULAR_EXPRESSION
                       "passes 0. cells 252 -> 252[^#]*finest cells' mean size"
                       FIXTURES_REQUIRED regional_mesh)
  add_test(NAME example_regional_refine_antimeridian
    COMMAND regional_refine --ne 4 --km 300 --smooth 3 --box -20,20,170,-170
            ${CMAKE_CURRENT_BINARY_DIR}/regional_dateline)
  set_tests_properties(example_regional_refine_antimeridian PROPERTIES PASS_REGULAR_EXPRESSION
                       "passes 1. cells 96 -> 184[^#]*finest cells' mean size")
  # Boxes round every longitude: an Arctic cap, and the whole sphere (no cell outside).
  add_test(NAME example_regional_refine_arctic
    COMMAND regional_refine --ne 4 --km 300 --smooth 0 --box 60,90,-180,180 ${CMAKE_CURRENT_BINARY_DIR}/regional_arctic)
  set_tests_properties(example_regional_refine_arctic PROPERTIES PASS_REGULAR_EXPRESSION
                       "passes 1. cells 96 -> 320[^#]*finest cells' mean size")
  add_test(NAME example_regional_refine_everywhere
    COMMAND regional_refine --ne 4 --km 300 --smooth 0 --box -90,90,-180,180 ${CMAKE_CURRENT_BINARY_DIR}/regional_all)
  set_tests_properties(example_regional_refine_everywhere PROPERTIES PASS_REGULAR_EXPRESSION
                       "passes 1. cells 96 -> 864. [^#]*cells marked: 96[^#]*outside: none[^#]*finest cells' mean size")
  # Two levels (ne4 to 100 km): the band of level-1 cells between them is at least --transition cells wide.
  add_test(NAME example_regional_refine_bands
    COMMAND regional_refine --ne 4 --km 100 --smooth 0 ${CMAKE_CURRENT_BINARY_DIR}/regional_bands)
  set_tests_properties(example_regional_refine_bands PROPERTIES PASS_REGULAR_EXPRESSION
                       "bands: 5\n[^#]*finest cells' mean size")
  add_test(NAME example_regional_refine_transition1
    COMMAND regional_refine --ne 4 --km 100 --smooth 0 --transition 1 ${CMAKE_CURRENT_BINARY_DIR}/regional_t1)
  set_tests_properties(example_regional_refine_transition1 PROPERTIES PASS_REGULAR_EXPRESSION
                       "bands: [1-9]\n[^#]*finest cells' mean size")
  # No growth before measuring: the band is one cell, and one rerun widens it; with no reruns, a warning.
  add_test(NAME example_regional_refine_rerun
    COMMAND regional_refine --ne 4 --km 100 --smooth 0 --grow 0 ${CMAKE_CURRENT_BINARY_DIR}/regional_rerun)
  set_tests_properties(example_regional_refine_rerun PROPERTIES PASS_REGULAR_EXPRESSION
                       "bands: 3\nreruns: 1\n[^#]*finest cells' mean size")
  add_test(NAME example_regional_refine_bands_capped
    COMMAND regional_refine --ne 4 --km 100 --smooth 0 --grow 0 --reruns 0 ${CMAKE_CURRENT_BINARY_DIR}/regional_capped)
  set_tests_properties(example_regional_refine_bands_capped PROPERTIES PASS_REGULAR_EXPRESSION
                       "bands: 1\nreruns: 0\nwarning: bands under 3 cells after 0 reruns\n[^#]*finest cells' mean size")
  # CONUS: its edges (-125 and -66) lie on grid meridians of the cubed sphere, so cells touch them; the input
  # radius must not decide which (rounding slivers are no overlap).
  foreach(r 6.37122e6 1)
    add_test(NAME example_regional_refine_conus_r${r}
      COMMAND regional_refine --radius ${r} --smooth 0 --optimize 0,0,0 ${CMAKE_CURRENT_BINARY_DIR}/regional_conus_${r})
    set_tests_properties(example_regional_refine_conus_r${r} PROPERTIES PASS_REGULAR_EXPRESSION
                         "passes 2. cells 5400 -> 23576. [^#]*finest cells' mean size")
  endforeach()
  # --max-cells stops before a pass that would pass it.
  add_test(NAME example_regional_refine_max_cells
    COMMAND regional_refine --ne 4 --km 100 --smooth 0 --max-cells 500 ${CMAKE_CURRENT_BINARY_DIR}/regional_max)
  set_tests_properties(example_regional_refine_max_cells PROPERTIES PASS_REGULAR_EXPRESSION
                       "pass 2 would make more than [0-9]+ cells [(]--max-cells 500[)]")
  # A box reaching the pole marks the cells round it: one holding the pole (ne5), four meeting at it (ne4).
  add_test(NAME example_regional_refine_pole_cell
    COMMAND regional_refine --ne 5 --km 300 --smooth 0 --box 85,90,-180,180
            ${CMAKE_CURRENT_BINARY_DIR}/regional_pole5)
  set_tests_properties(example_regional_refine_pole_cell PROPERTIES PASS_REGULAR_EXPRESSION
                       "cells marked: 1\n[^#]*finest cells' mean size")
  add_test(NAME example_regional_refine_pole_vertex
    COMMAND regional_refine --ne 4 --km 300 --smooth 0 --box 85,90,-180,180
            ${CMAKE_CURRENT_BINARY_DIR}/regional_pole4)
  set_tests_properties(example_regional_refine_pole_vertex PROPERTIES PASS_REGULAR_EXPRESSION
                       "cells marked: 4\n[^#]*finest cells' mean size")
  # The saved mesh is written back at the Earth's radius.
  add_test(NAME example_regional_refine_earth_radius_out
    COMMAND regional_refine --mesh ${CMAKE_CURRENT_BINARY_DIR}/regional.soma --km 300 --smooth 0
            ${CMAKE_CURRENT_BINARY_DIR}/regional_radius)
  set_tests_properties(example_regional_refine_earth_radius_out PROPERTIES PASS_REGULAR_EXPRESSION
                       "radius 6.37122e[+]06\ncells marked[^#]*finest cells' mean size" FIXTURES_REQUIRED regional_mesh)
  # A mesh on the unit sphere: spacing is measured as on the Earth, so it refines as the Earth-sized one does.
  add_test(NAME example_regional_refine_unit_sphere
    COMMAND regional_refine --ne 4 --radius 1 --km 300 --smooth 0 ${CMAKE_CURRENT_BINARY_DIR}/regional_unit)
  set_tests_properties(example_regional_refine_unit_sphere PROPERTIES PASS_REGULAR_EXPRESSION
                       "passes 1. cells 96 -> 252. radius 1 [(]spacing as on the Earth[)][^#]*finest cells' mean size")
  # Each level smoothed before the next pass cuts it, the last smoothing near level changes only, the area ratio
  # bounded by the mesh's own: the pass and final optimizer lines.
  string(CONCAT pass_optimized "pass 1: [0-9]+ cells[^#]*\n  optimized: [0-9]+,[0-9]+,[0-9]+ sweeps, [0-9]+ vertices free"
         "[^#]*[(]bound [0-9.]+[)][^#]*pass 2: [^#]*optimizer: [^#]*vertices free, area ratio [^#]*[(]bound ")
  add_test(NAME example_regional_refine_pass_optimize
    COMMAND regional_refine --ne 4 --km 100 --pass-optimize 5,2,2 --final-rings 2 --area-ratio keep --format none
            ${CMAKE_CURRENT_BINARY_DIR}/regional_pass_optimize)
  set_tests_properties(example_regional_refine_pass_optimize PROPERTIES PASS_REGULAR_EXPRESSION "${pass_optimized}")
  if(SOMA_ENABLE_MPI)
    add_test(NAME example_regional_refine_pass_optimize.np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:regional_refine> ${MPIEXEC_POSTFLAGS} --ne 4 --km 100 --pass-optimize 5,2,2 --final-rings 2
              --area-ratio keep --format none ${CMAKE_CURRENT_BINARY_DIR}/regional_pass_optimize_np2)
    set_tests_properties(example_regional_refine_pass_optimize.np2 PROPERTIES TIMEOUT 60 PROCESSORS 2
                         PASS_REGULAR_EXPRESSION "${pass_optimized}")
  endif()
  if(SOMA_ENABLE_MPI)
    add_test(NAME example_regional_refine.np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:regional_refine> ${MPIEXEC_POSTFLAGS} --ne 4 --km 300 --smooth 3
              ${CMAKE_CURRENT_BINARY_DIR}/regional_np2)
    set_tests_properties(example_regional_refine.np2 PROPERTIES TIMEOUT 60 PROCESSORS 2
                         PASS_REGULAR_EXPRESSION "${regional}")
    # Cluster runs: SOMA files written by every rank, one copy of the mesh, the times and memory printed; the
    # optimized mesh read back needs no pass.
    add_test(NAME example_regional_refine_soma.np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:regional_refine> ${MPIEXEC_POSTFLAGS} --ne 4 --km 100 --smooth 3 --format soma
              --no-neighbours ${CMAKE_CURRENT_BINARY_DIR}/regional_soma)
    string(CONCAT soma_out "pass 2: [0-9]+ cells[^#]*\noptimized [^#]*regional_soma_optimized.soma\n"
           "time [(]s[)] on 2 ranks: [^#]*peak memory [0-9]+ MB[^#]*finest cells' mean size")
    set_tests_properties(example_regional_refine_soma.np2 PROPERTIES TIMEOUT 60 PROCESSORS 2
                         FIXTURES_SETUP regional_soma PASS_REGULAR_EXPRESSION "${soma_out}")
    add_test(NAME example_regional_refine_soma_again
      COMMAND regional_refine --mesh ${CMAKE_CURRENT_BINARY_DIR}/regional_soma_optimized.soma --km 100 --smooth 0
              --optimize 0,0,0 --format none ${CMAKE_CURRENT_BINARY_DIR}/regional_soma_again)
    set_tests_properties(example_regional_refine_soma_again PROPERTIES FIXTURES_REQUIRED regional_soma
                         PASS_REGULAR_EXPRESSION "passes 0[^#]*finest cells' mean size")
    add_test(NAME example_regional_refine_bands.np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:regional_refine> ${MPIEXEC_POSTFLAGS} --ne 4 --km 100 --smooth 0
              ${CMAKE_CURRENT_BINARY_DIR}/regional_bands_np2)
    set_tests_properties(example_regional_refine_bands.np2 PROPERTIES TIMEOUT 60 PROCESSORS 2
                         PASS_REGULAR_EXPRESSION
                                              "passes 2. cells 96 -> 1000. [^#]*bands: 5\n[^#]*finest cells' mean size")
  endif()
endif()
