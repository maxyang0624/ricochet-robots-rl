/* What the standalone page runs: SlideNet from ricochet/model.py, and the exact solver.
 *
 * Every cell's 64 new numbers are a weighted sum of 13 cells of the layer before: its 3x3
 * neighbourhood, and the 4 cells where a slide would end. That sum is nearly all the
 * work, so `mix` is the part that has to be fast. */
#include <stdint.h>
#include <wasm_simd128.h>

#include "../../ricochet/fast_solver.c"

enum { N = 16, CELLS = 256, CH = 64, BLOCKS = 4, ROBOTS = 4, NEAR = 9, ENDS = 4, PLANES = 7, HIDDEN = 128 };
#define EXPORT __attribute__((used, visibility("default")))
#define INLINE static inline __attribute__((always_inline))

/* out[4 cells][CH] = bias + sum over `from` sources and CH inputs of weight * input.
 * Weights are laid out [CH / 8][source][input][8 outputs]. */
INLINE void mix(const float *w, const float *bias, const float *const *in, int from, float *out) {
    for (int o = 0; o < CH; o += 8) {
        v128_t a0 = wasm_v128_load(bias + o), a1 = wasm_v128_load(bias + o + 4);
        v128_t b0 = a0, b1 = a1, c0 = a0, c1 = a1, d0 = a0, d1 = a1;
        for (int s = 0; s < from; s++) {
            const float *p = in[4 * s], *q = in[4 * s + 1], *r = in[4 * s + 2], *t = in[4 * s + 3];
            for (int i = 0; i < CH; i++, w += 8) {
                v128_t w0 = wasm_v128_load(w), w1 = wasm_v128_load(w + 4), x;
#define ADD(low, high, cell) x = wasm_v128_load32_splat(cell + i); \
    low = wasm_f32x4_add(low, wasm_f32x4_mul(w0, x)); high = wasm_f32x4_add(high, wasm_f32x4_mul(w1, x));
                ADD(a0, a1, p) ADD(b0, b1, q) ADD(c0, c1, r) ADD(d0, d1, t)
            }
        }
        wasm_v128_store(out + o, a0); wasm_v128_store(out + o + 4, a1);
        wasm_v128_store(out + CH + o, b0); wasm_v128_store(out + CH + o + 4, b1);
        wasm_v128_store(out + 2 * CH + o, c0); wasm_v128_store(out + 2 * CH + o + 4, c1);
        wasm_v128_store(out + 3 * CH + o, d0); wasm_v128_store(out + 3 * CH + o + 4, d1);
    }
}

INLINE void normalise(const float *x, const float *scale, const float *shift, float *y) {
    for (int c = 0; c < CELLS; c++, x += CH, y += CH) {
        float mean = 0, spread = 0;
        for (int i = 0; i < CH; i++) mean += x[i];
        mean /= CH;
        for (int i = 0; i < CH; i++) spread += (x[i] - mean) * (x[i] - mean);
        float by = 1 / __builtin_sqrtf(spread / CH + 1e-5f);
        for (int i = 0; i < CH; i++) y[i] = (x[i] - mean) * by * scale[i] + shift[i];
    }
}

/* Two layers with one output. Weights: [input][HIDDEN], bias, [HIDDEN], bias. */
INLINE float judge(const float *w, const float *const *parts, int count, float *sum) {
    const float *bias = w + count * CH * HIDDEN, *last = bias + HIDDEN;
    for (int h = 0; h < HIDDEN; h++) sum[h] = bias[h];
    for (int p = 0; p < count; p++) for (int i = 0; i < CH; i++, w += HIDDEN) {
        float x = parts[p][i];
        for (int h = 0; h < HIDDEN; h++) sum[h] += w[h] * x;
    }
    float out = last[HIDDEN];
    for (int h = 0; h < HIDDEN; h++) if (sum[h] > 0) out += sum[h] * last[h];
    return out;
}

/* walls: a byte per cell, bit d for direction d. out: a score per action, then the value.
 * w: the weights in the order that build.py writes them. scratch: 256 KB of memory. */
EXPORT void evaluate(const float *w, const uint8_t *walls, const uint8_t *robots, int target, float *out, float *scratch) {
    float *x = scratch, *y = x + CELLS * CH, *z = y + CELLS * CH;
    float none[CH] = {0}, whole[CH] = {0}, best[CH] = {0}, sum[HIDDEN];
    const float *in[4 * (NEAR + ENDS)];
    int end[CELLS * 4];

    for (int c = 0; c < CELLS; c++) for (int d = 0; d < 4; d++) { /* where does each slide end? */
        int at = c, by = d == 0 ? -N : d == 1 ? N : d == 2 ? -1 : 1;
        while (!(walls[at] >> d & 1)) {
            int next = at + by;
            if (next == robots[0] || next == robots[1] || next == robots[2] || next == robots[3]) break;
            at = next;
        }
        end[c * 4 + d] = at;
    }

    /* First layer, [neighbour][plane][CH]. Planes: 4 walls, blue, the blockers, the star. */
    const float *bias = w + NEAR * PLANES * CH;
    for (int c = 0; c < CELLS; c++) {
        float *to = x + c * CH;
        for (int i = 0; i < CH; i++) to[i] = bias[i];
        for (int k = 0; k < NEAR; k++) {
            int row = c / N + k / 3 - 1, col = c % N + k % 3 - 1, from = row * N + col;
            if (row < 0 || row >= N || col < 0 || col >= N) continue;
            int on = walls[from] | (from == robots[0]) << 4 | (from == target) << 6;
            on |= (from == robots[1] || from == robots[2] || from == robots[3]) << 5;
            for (int p = 0; p < PLANES; p++) if (on >> p & 1) {
                const float *add = w + (k * PLANES + p) * CH;
                for (int i = 0; i < CH; i++) to[i] += add[i];
            }
        }
    }
    w = bias + CH;

    for (int b = 0; b < BLOCKS; b++) {
        normalise(x, w, w + CH, y);
        w += 2 * CH;
        const float *mix_bias = w + (NEAR + ENDS) * CH * CH, *last = mix_bias + CH, *last_bias = last + CH * CH;
        for (int c = 0; c < CELLS; c += 4) {
            for (int j = 0; j < 4; j++) {
                int row = (c + j) / N, col = (c + j) % N;
                for (int k = 0; k < NEAR; k++) {
                    int r = row + k / 3 - 1, q = col + k % 3 - 1;
                    in[4 * k + j] = r < 0 || r >= N || q < 0 || q >= N ? none : y + (r * N + q) * CH;
                }
                for (int d = 0; d < ENDS; d++) in[4 * (NEAR + d) + j] = y + end[(c + j) * 4 + d] * CH;
            }
            float *mid = z + c * CH;
            mix(w, mix_bias, in, NEAR + ENDS, mid);
            for (int i = 0; i < 4 * CH; i++) mid[i] = mid[i] > 0 ? mid[i] : 0;
        }
        for (int c = 0; c < CELLS; c += 4) {
            float add[4 * CH];
            for (int j = 0; j < 4; j++) in[j] = z + (c + j) * CH;
            mix(last, last_bias, in, 1, add);
            for (int i = 0; i < 4 * CH; i++) x[c * CH + i] += add[i];
        }
        w = last_bias + CH;
    }

    normalise(x, w, w + CH, y);
    w += 2 * CH;
    for (int i = 0; i < CELLS * CH; i++) y[i] = y[i] > 0 ? y[i] : 0;
    for (int c = 0; c < CELLS; c++) for (int i = 0; i < CH; i++) whole[i] += y[c * CH + i] / CELLS;
    const float *blue = y + robots[0] * CH, *star = y + target * CH;
    for (int r = 0; r < ROBOTS; r++) for (int d = 0; d < 4; d++) {
        const float *land = y + end[robots[r] * 4 + d] * CH;
        const float *parts[] = {land, y + robots[r] * CH, blue, star, whole};
        for (int i = 0; i < CH; i++) best[i] = land[i] > best[i] ? land[i] : best[i];
        out[r * 4 + d] = judge(w, parts, 5, sum);
    }
    w += 5 * CH * HIDDEN + HIDDEN + HIDDEN + 1;
    const float *parts[] = {blue, star, whole, best};
    out[4 * ROBOTS] = judge(w, parts, 4, sum);
}

/* The exact solver, for one puzzle. walls: [cell][direction], one byte each. Memory from
 * `free_from` on is used as needed. Returns what `solve` in fast_solver.c returns. */
EXPORT int shortest(const uint8_t *walls, const uint8_t *robots, int target, int max_moves, int max_positions,
                    uint8_t *path, size_t free_from) {
    next_free = free_from;
    Memory m = {0};
    m.bits = 12;
    m.table = calloc((size_t)1 << m.bits, sizeof(Entry));
    int examined;
    return solve(&m, walls, robots, target, ROBOTS, ROBOTS, N, max_moves, max_positions, path, &examined);
}
