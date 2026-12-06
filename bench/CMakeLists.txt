# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2022-2026, Vijay Mahadevan.

# bench_backends and bench_solvers compare SOMA's execution spaces with each
# other and need nothing but Kokkos. The MOAB comparisons need SOMA_ENABLE_MOAB_REFERENCE.

# Reconfigured when HEAD, its branch or the index changes, so the tag the
# binaries carry follows the commit and the dirty state.
find_package(Git QUIET)
set(SOMA_GIT_DESCRIBE "unknown")
if(Git_FOUND)
  set(_soma_git_dir "${PROJECT_SOURCE_DIR}/.git")
  if(EXISTS "${_soma_git_dir}/HEAD")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${_soma_git_dir}/HEAD" "${_soma_git_dir}/index")
    file(READ "${_soma_git_dir}/HEAD" _soma_head)
    string(STRIP "${_soma_head}" _soma_head)
    if(_soma_head MATCHES "^ref: (.*)$" AND EXISTS "${_soma_git_dir}/${CMAKE_MATCH_1}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${_soma_git_dir}/${CMAKE_MATCH_1}")
    endif()
  endif()
  execute_process(COMMAND ${GIT_EXECUTABLE} describe --always --dirty
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE _soma_git OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _soma_git_rc ERROR_QUIET)
  if(_soma_git_rc EQUAL 0 AND _soma_git)
    set(SOMA_GIT_DESCRIBE "${_soma_git}")
  endif()
endif()

# soma_add_bench(<name> <source> [LIBS ...])
function(soma_add_bench name source)
  cmake_parse_arguments(B "" "" "LIBS" ${ARGN})
  add_executable(${name} ${source})
  soma_target_kokkos_sources(${name})
  target_link_libraries(${name} PRIVATE soma soma_warnings ${B_LIBS})
  target_compile_definitions(${name} PRIVATE
    SOMA_BENCH_DATA_DIR="${PROJECT_SOURCE_DIR}/data"
    SOMA_BENCH_LARGE_DATA_DIR="${SOMA_LARGE_DATA_DIR}"
    SOMA_BENCH_BUILD_TYPE="$<IF:$<CONFIG:>,unset,$<CONFIG>>"
    SOMA_BENCH_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    SOMA_BENCH_GIT="${SOMA_GIT_DESCRIBE}")
endfunction()

soma_add_bench(bench_backends bench_backends.cpp)
soma_add_bench(bench_solvers bench_solvers.cpp)

if(SOMA_ENABLE_MOAB_REFERENCE)
  soma_add_bench(bench_adjacency bench_adjacency.cpp LIBS ${SOMA_MOAB_TARGET})
  target_include_directories(bench_adjacency PRIVATE ${PROJECT_SOURCE_DIR}/tests/reference)
  if(SOMA_ENABLE_HDF5)
    soma_add_bench(bench_h5m_read bench_h5m_read.cpp LIBS ${SOMA_MOAB_TARGET})
    soma_add_bench(bench_h5m_write bench_h5m_write.cpp LIBS ${SOMA_MOAB_TARGET})
    if(SOMA_ENABLE_MOAB_COMPAT)
      soma_add_bench(bench_edit bench_edit.cpp LIBS soma_compat ${SOMA_MOAB_TARGET})
    endif()
  endif()
  if(SOMA_ENABLE_MPI AND SOMA_ENABLE_HDF5)
    soma_add_bench(bench_parallel bench_parallel.cpp LIBS ${SOMA_MOAB_TARGET})
    target_include_directories(bench_parallel PRIVATE ${PROJECT_SOURCE_DIR}/tests/unit)
  endif()
  if(SOMA_ENABLE_MPI)
    soma_add_bench(bench_transport bench_transport.cpp LIBS ${SOMA_MOAB_TARGET})
    soma_add_bench(bench_merge bench_merge.cpp LIBS ${SOMA_MOAB_TARGET})
  endif()
endif()

if(SOMA_ENABLE_TESTS)
  # Keeps the benchmark compiling and its spaces agreeing in every verified
  # configuration; the sizes are too small to measure anything.
  function(soma_bench_smoke exe)
    string(REPLACE "bench_" "" _short "${exe}")
    if(SOMA_ENABLE_MPI)
      add_test(NAME bench.${_short}.smoke
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:${exe}> ${MPIEXEC_POSTFLAGS} ${ARGN})
    else()
      add_test(NAME bench.${_short}.smoke COMMAND ${exe} ${ARGN})
    endif()
    set_tests_properties(bench.${_short}.smoke PROPERTIES TIMEOUT 120)
  endfunction()
  soma_bench_smoke(bench_backends --hex 4 --quad 8 --tri 8 --repeats 1)
  soma_bench_smoke(bench_solvers 4 --repeats 1 --iterations 10 --steps 2)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME bench.compare.selftest
      COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/tests/bench)
  endif()
endif()
