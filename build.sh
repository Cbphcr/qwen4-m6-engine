#!/bin/sh
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$DIR/build"
clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Wno-unused-parameter \
  -I"$DIR/src" \
  -framework Foundation -framework Metal \
  "$DIR/src/gguf.cpp" \
  "$DIR/src/tokenizer.cpp" \
  "$DIR/src/ple_prefetch.cpp" \
  "$DIR/src/repacker.cpp" \
  "$DIR/src/metal4_ctx.mm" \
  "$DIR/src/qwen4_engine.cpp" \
  "$DIR/src/http_server.cpp" \
  "$DIR/src/main.cpp" \
  -o "$DIR/build/qwen4-m6-engine"
ls -lh "$DIR/build/qwen4-m6-engine"
