#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2022-2026, Vijay Mahadevan.
#
# Builds the dependencies of the CPU build and test workflow (.github/workflows/build.yml) into
# PREFIX: Kokkos with the OpenMP and Serial backends, and a parallel HDF5 1.14 with deflate
# (Ubuntu 24.04's HDF5 is 1.10, older than SOMA needs). Each source archive is checked against
# the SHA-256 its project publishes. The same script builds them for a local run of the workflow.
#
#   .github/ci/build-deps.sh PREFIX [JOBS]
set -euo pipefail

prefix=$(realpath -m "${1:?usage: build-deps.sh PREFIX [JOBS]}")
jobs=${2:-$(nproc)}
kokkos_version=5.1.0
kokkos_sha256=7bdbdfc88033ed7d940c7940ed8919e1f2b78a9656c69276beb76ad45c41ec4e
hdf5_version=1.14.6
hdf5_sha256=e4defbac30f50d64e1556374aa49e574417c9e72c6b1de7a4ff88c4b1bea6e9b

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fetch() {  # url sha256 -> unpacked in $work
  local url=$1 sum=$2 file="$work/$(basename "$1")"
  curl -sSfL --retry 3 --max-time 600 -o "$file" "$url"
  echo "$sum  $file" | sha256sum -c -
  tar -xzf "$file" -C "$work"
}

fetch "https://github.com/kokkos/kokkos/releases/download/${kokkos_version}/kokkos-${kokkos_version}.tar.gz" \
  "$kokkos_sha256"
cmake -S "$work/kokkos-${kokkos_version}" -B "$work/kokkos-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DCMAKE_INSTALL_PREFIX="$prefix/kokkos" \
  -DKokkos_ENABLE_OPENMP=ON -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_TESTS=OFF -DKokkos_ENABLE_EXAMPLES=OFF
cmake --build "$work/kokkos-build" -j "$jobs"
cmake --install "$work/kokkos-build"

fetch "https://github.com/HDFGroup/hdf5/releases/download/hdf5_${hdf5_version}/hdf5-${hdf5_version}.tar.gz" \
  "$hdf5_sha256"
CC=mpicc cmake -S "$work/hdf5-${hdf5_version}" -B "$work/hdf5-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix/hdf5" \
  -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF -DBUILD_TESTING=OFF -DHDF5_ENABLE_PARALLEL=ON -DHDF5_ENABLE_Z_LIB_SUPPORT=ON \
  -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_CPP_LIB=OFF \
  -DHDF5_BUILD_HL_LIB=OFF
cmake --build "$work/hdf5-build" -j "$jobs"
cmake --install "$work/hdf5-build"
