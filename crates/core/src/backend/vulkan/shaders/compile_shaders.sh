#!/usr/bin/env bash
# Regenerate the SPIR-V files of the experimental Vulkan compute backend from the
# GLSL 450 compute shaders next to this script, then validate each one for Vulkan 1.3.
# Needs glslangValidator (or glslc) and spirv-val. The compiled .spv files are committed, so a
# normal build with --features vulkan needs neither tool.
set -euo pipefail
cd "$(dirname "$0")"
for src in matvec_f32 matmul_f32 matvec_f16 matmul_f16 matvec_q8_0 matvec_q4_k matvec_q6_k \
  matvec_q4_1 matvec_q5_0 matvec_q5_1 matvec_q2_k matvec_q3_k matvec_q5_k \
  matmul_q8_0 matmul_q4_k matmul_q6_k matmul_q4_1 matmul_q5_0 matmul_q5_1 matmul_q2_k matmul_q3_k matmul_q5_k \
  rmsnorm silu silu_mul rope add f32_to_f16 matmul_coop_f16 \
  copy_row attn_scores softmax_rows attn_values scale rope_rows matvec_q4_0 matmul_q4_0 quant_to_f16 pack_rows; do
  if command -v glslc >/dev/null 2>&1; then
    glslc --target-env=vulkan1.3 -O -I. "$src.comp" -o "$src.spv"
  else
    glslangValidator -V --target-env vulkan1.3 -I. "$src.comp" -o "$src.spv"
  fi
  spirv-val --target-env vulkan1.3 "$src.spv"
  echo "ok $src.spv"
done
