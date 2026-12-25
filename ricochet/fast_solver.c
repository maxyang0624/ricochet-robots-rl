/* Exact shortest solutions on boards up to 16x16, for up to 4 robots, or 8 when built
 * with -DWIDE. That needs twice the memory, because a position takes one byte per robot.
 *
 * A* search. The estimate for robot 0 is the number of moves it would need if it
 * could stop anywhere along a slide, which is never too high, so the first solution
 * found is a shortest one. The other robots only act as blockers, so positions that
 * differ just by swapping them count as one.
 */
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { UP, DOWN, LEFT, RIGHT };
enum { MAX_PATH = 32, FAR = 100 };

#ifdef WIDE
typedef uint64_t Key;
enum { MOST = 8 };
#define SPREAD 11400714819323198485u
#else
typedef uint32_t Key;
enum { MOST = 4 };
#define SPREAD 2654435769u
#endif

typedef struct { Key key, parent; uint8_t g, action, used; } Entry;
typedef struct { Key *items; int size, room; } Bucket;
typedef struct { Entry *table; int bits, count; Bucket bucket[2 * MAX_PATH]; } Memory;

static Entry *find(Entry *table, int bits, Key key) {
    uint32_t mask = (1u << bits) - 1, i = (Key)(key * SPREAD) >> (8 * sizeof(Key) - bits);
    while (table[i].used && table[i].key != key) i = (i + 1) & mask;
    return &table[i];
}

static void grow(Memory *m) {
    Entry *bigger = calloc((size_t)1 << (m->bits + 1), sizeof(Entry));
    for (size_t i = 0; i < (size_t)1 << m->bits; i++)
        if (m->table[i].used) *find(bigger, m->bits + 1, m->table[i].key) = m->table[i];
    free(m->table);
    m->table = bigger;
    m->bits++;
}

static void push(Bucket *b, Key key) {
    if (b->size == b->room) b->items = realloc(b->items, (b->room = b->room ? 2 * b->room : 256) * sizeof(Key));
    b->items[b->size++] = key;
}

static Key pack(const uint8_t *cell, int robots) {
    Key key = cell[0];
    uint8_t c[MOST];
    for (int i = 1; i < robots; i++) { /* keep the blockers sorted */
        int j = i;
        for (; j > 1 && c[j - 1] > cell[i]; j--) c[j] = c[j - 1];
        c[j] = cell[i];
    }
    for (int i = 1; i < robots; i++) key |= (Key)c[i] << (8 * i);
    return key;
}

static void unpack(Key key, uint8_t *cell, int robots) {
    for (int i = 0; i < robots; i++) cell[i] = key >> (8 * i);
}

static int slide(const uint8_t *end, const uint8_t *cell, int robots, int who, int d, int n) {
    int from = cell[who], to = end[from * 4 + d];
    for (int i = 0; i < robots; i++) {
        int o = cell[i];
        if (i == who) continue;
        if (d == RIGHT && o > from && o <= to) to = o - 1;
        if (d == LEFT && o < from && o >= to) to = o + 1;
        if (d == DOWN && o % n == from % n && o > from && o <= to) to = o - n;
        if (d == UP && o % n == from % n && o < from && o >= to) to = o + n;
    }
    return to;
}

/* Length of a shortest solution; -1 if it needs over max_moves; -2 if max_positions ran out. */
static int solve(Memory *m, const uint8_t *walls, const uint8_t *start, int target, int robots, int movers, int n,
                 int max_moves, int max_positions, uint8_t *path, int *examined) {
    static const int step[4] = {0, 0, -1, 1};
    uint8_t end[1024], cell[MOST], after[MOST];
    int need[256], queue[256], head = 0, tail = 0, cells = n * n;
    for (int c = 0; c < cells; c++) for (int d = 0; d < 4; d++) {
        int e = c, by = d == UP ? -n : d == DOWN ? n : step[d];
        while (!walls[e * 4 + d]) e += by;
        end[c * 4 + d] = e;
    }
    for (int c = 0; c < cells; c++) need[c] = FAR;
    need[target] = 0;
    queue[tail++] = target;
    while (head < tail) {
        int c = queue[head++];
        for (int d = 0; d < 4; d++) {
            int by = d == UP ? -n : d == DOWN ? n : step[d];
            for (int e = c; e != end[c * 4 + d];) {
                e += by;
                if (need[e] == FAR) { need[e] = need[c] + 1; queue[tail++] = e; }
            }
        }
    }
    for (int f = 0; f < 2 * MAX_PATH; f++) m->bucket[f].size = 0;
    memset(m->table, 0, sizeof(Entry) << m->bits);
    m->count = 1;
    *examined = 0;
    if (need[start[0]] > max_moves) return -1;
    Key key = pack(start, robots);
    *find(m->table, m->bits, key) = (Entry){key, key, 0, 0, 1};
    push(&m->bucket[need[start[0]]], key);
    for (int f = 0; f <= max_moves; f++) while (m->bucket[f].size) {
        key = m->bucket[f].items[--m->bucket[f].size];
        Entry at = *find(m->table, m->bits, key);
        unpack(key, cell, robots);
        if (at.g + need[cell[0]] != f) continue; /* a shorter way here was found later */
        ++*examined;
        if (cell[0] == target) {
            Key trail[MAX_PATH];
            uint8_t action[MAX_PATH], real[MOST];
            for (int i = at.g; i > 0; i--) {
                Entry *e = find(m->table, m->bits, key);
                action[i - 1] = e->action;
                key = trail[i - 1] = e->parent;
            }
            memcpy(real, start, robots);
            for (int i = 0; i < at.g; i++) { /* undo the sorting: which real robot moved? */
                int who = 0, d = action[i] % 4;
                unpack(trail[i], cell, robots);
                while (real[who] != cell[action[i] / 4]) who++;
                path[i] = who * 4 + d;
                real[who] = slide(end, real, robots, who, d, n);
            }
            return at.g;
        }
        for (int who = 0; who < movers; who++) for (int d = 0; d < 4; d++) {
            int to = slide(end, cell, robots, who, d, n);
            if (to == cell[who]) continue;
            memcpy(after, cell, MOST);
            after[who] = to;
            int g = at.g + 1, total = g + need[after[0]];
            if (total > max_moves) continue;
            Key next = pack(after, robots);
            Entry *e = find(m->table, m->bits, next);
            if (e->used && e->g <= g) continue;
            if (!e->used) m->count++;
            *e = (Entry){next, key, g, who * 4 + d, 1};
            push(&m->bucket[total], next);
            if (m->count > max_positions) return -2;
            if (m->count * 2 > 1 << m->bits) grow(m);
        }
    }
    return -1;
}

/* walls [board, cell, direction]; board, target [puzzle]; robots [puzzle, robot];
 * movers: how many robots may move (1 means robot 0 only).
 * Writes length and examined [puzzle], and path [puzzle, MAX_PATH]. */
void solve_many(const uint8_t *walls, const int64_t *board, const uint8_t *robots, const uint8_t *target,
                int64_t count, int n_robots, int movers, int n, int max_moves, int max_positions, int threads,
                int32_t *length, int32_t *examined, uint8_t *path) {
#pragma omp parallel num_threads(threads)
    {
        Memory m = {0};
        m.bits = 12;
        m.table = calloc((size_t)1 << m.bits, sizeof(Entry));
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < count; i++) {
            if (m.bits > 16) { /* clearing a big table for every small puzzle would be slow */
                free(m.table);
                m.bits = 12;
                m.table = calloc((size_t)1 << m.bits, sizeof(Entry));
            }
            length[i] = solve(&m, walls + board[i] * n * n * 4, robots + i * n_robots, target[i], n_robots, movers, n,
                              max_moves, max_positions, path + i * MAX_PATH, &examined[i]);
        }
        free(m.table);
        for (int f = 0; f < 2 * MAX_PATH; f++) free(m.bucket[f].items);
    }
}
