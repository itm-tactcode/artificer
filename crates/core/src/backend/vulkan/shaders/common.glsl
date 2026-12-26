// Shared helpers for the Vulkan compute shaders (included by the other shaders).
// Buffers are arrays of 32-bit words; quantized blocks are read byte by byte, so block
// sizes that are not a multiple of 4 (Q8_0: 34 bytes, Q6_K: 210 bytes) are fine.

uint load_u8(uint b) {
    return (weights[b >> 2u] >> ((b & 3u) * 8u)) & 0xffu;
}

uint load_u16(uint b) {
    return load_u8(b) | (load_u8(b + 1u) << 8u);
}

int load_i8(uint b) {
    uint v = load_u8(b);
    return v >= 128u ? int(v) - 256 : int(v);
}

float load_f16(uint b) {
    return unpackHalf2x16(load_u16(b)).x;
}
