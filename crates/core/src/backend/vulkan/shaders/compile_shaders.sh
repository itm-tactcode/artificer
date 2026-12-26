#!/usr/bin/env bash
# Regenerate the SPIR-V files of the experimental Vulkan compute backend (Phase 1) from the
# GLSL 450 compute shaders next to this script, then validate each one for Vulkan 1.3.
# Needs glslangValidator (or glslc) and spirv-val. The compiled .spv files are committed, so a
# normal build with --features vulkan needs neither tool.
set -euo pipefail
cd "$(dirname "$0")"
for src in matvec_f32 matmul_f32 matvec_q8_0 matvec_q4_k matvec_q6_k rmsnorm silu silu_mul rope; do
  if command -v glslc >/dev/null 2>&1; then
    glslc --target-env=vulkan1.3 -O -I. "$src.comp" -o "$src.spv"
  else
    glslangValidator -V --target-env vulkan1.3 -I. "$src.comp" -o "$src.spv"
  fi
  spirv-val --target-env vulkan1.3 "$src.spv"
  echo "ok $src.spv"
done
