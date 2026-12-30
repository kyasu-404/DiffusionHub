#!/bin/sh
set -eu
src=$1
build=$2
lib=$build/ggml/src
c++ -std=c++17 -I"$src/ggml/include" "$(dirname "$0")/conv.cpp" \
    "$lib/libggml-cpu.a" "$lib/libggml-base.a" -pthread -fopenmp -o "$build/test-conv"
"$build/test-conv"
