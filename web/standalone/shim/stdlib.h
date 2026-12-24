/* The library functions that ricochet/fast_solver.c needs, for the browser. Memory is
 * handed out but never taken back: the page starts afresh for every puzzle. */
#pragma once
typedef __SIZE_TYPE__ size_t;
#define memset __builtin_memset
#define memcpy __builtin_memcpy
#define free(memory) ((void)(memory))

static size_t next_free;

static void *calloc(size_t count, size_t each) {
    size_t at = (next_free + 15) & ~(size_t)15, have = __builtin_wasm_memory_size(0) << 16;
    next_free = at + count * each;
    if (next_free > have) __builtin_wasm_memory_grow(0, (next_free - have + 65535) >> 16);
    return memset((void *)at, 0, count * each);
}

/* Only used to double a full list, so half of the new size is worth copying. */
static void *realloc(void *old, size_t size) {
    void *bigger = calloc(1, size);
    return old ? memcpy(bigger, old, size / 2) : bigger;
}
