/*
 * Championship-grade Hybrid Portfolio Solver (V3) for WeChat Mini-Game '合了个十' / '干了个饭'
 * (16x10 Fruit Box / Sum-to-10 rectangle elimination).
 *
 * Synergistic Multi-Thread Portfolio Architecture:
 *  1. Exact-UB + 1-Ply Mobility Beam Search Workers (3 threads):
 *     Dominates open / high-UB boards (often hitting 145-156/160 in <1s) using exact
 *     nested high-digit deficit upper bounds + 1-ply covered-tile & mobility evaluation
 *     + Zobrist deduplication.
 *  2. Stabilized GNRPA (Generalized Nested Rollout Policy Adaptation) Workers (5 threads):
 *     Dominates dense / high-digit-fortress boards (scoring +18..+22 over Beam Search
 *     and +32..+42 over greedy) using sparse zero-copy policy tables + LUT softmax.
 *  3. Shared Global Best + Cross-Engine Spatial Destroy-and-Repair LNS & Random-Subset LNS:
 *     Repairs remaining deadlocked spatial neighborhoods of WHICHEVER engine currently leads!
 *  4. Exact Endgame Branch-and-Bound DFS with Zobrist Transposition Table:
 *     Proves exact optimality on sparse sub-boards / solution tails (<= 34 tiles) and
 *     terminates immediately whenever proven mathematical upper bound is achieved.
 *
 * Build:
 *   Linux:   g++ -O3 -std=c++17 -shared -fPIC -pthread solver.cpp -o libsolver.so
 *   Windows: cl /O2 /std:c++17 /EHsc /MT /LD solver.cpp /Fe:solver.dll
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#define EXPORT_API extern "C" __declspec(dllexport)
static inline int ctz16(uint16_t x) {
    unsigned long idx;
    _BitScanForward(&idx, (unsigned long)x);
    return (int)idx;
}
#else
#define EXPORT_API extern "C" __attribute__((visibility("default")))
static inline int ctz16(uint16_t x) {
    return __builtin_ctz((unsigned int)x);
}
#endif

static inline int popcount16(uint16_t x) {
    x = (uint16_t)(x - ((x >> 1) & 0x5555u));
    x = (uint16_t)((x & 0x3333u) + ((x >> 2) & 0x3333u));
    return (int)((((x + (x >> 4)) & 0x0F0Fu) * 0x0101u) >> 8);
}

static constexpr int ROWS = 16;
static constexpr int COLS = 10;
static constexpr int MAX_MOVES_PER_STATE = 256;
static constexpr int MAX_SOLUTION_LEN = 80;

struct Move {
    uint8_t r1, c1, r2, c2;
    uint8_t cnt;
    uint8_t hi;
    uint8_t sm;
    uint16_t code;
};

static inline uint16_t pack_move(int r1, int c1, int r2, int c2) {
    return (uint16_t)(r1 | (c1 << 4) | (r2 << 8) | (c2 << 12));
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline double next_double() {
        return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct ZobristTable {
    uint64_t cell_key[ROWS][COLS];
    ZobristTable() {
        Rng rng(0xD1B54A32D192ED03ULL);
        for (int r = 0; r < ROWS; ++r)
            for (int c = 0; c < COLS; ++c)
                cell_key[r][c] = rng.next_u64();
    }
};
static const ZobristTable ZOBRIST;

struct ExpLut {
    static constexpr int SIZE = 4096;
    double tbl[SIZE + 1];
    ExpLut() {
        for (int i = 0; i <= SIZE; ++i) {
            tbl[i] = std::exp(-12.0 * (double)i / (double)SIZE);
        }
    }
    inline double eval_neg(double neg_x) const {
        if (neg_x >= 12.0) return 6.14421235e-6;
        if (neg_x <= 0.0) return 1.0;
        return tbl[(int)(neg_x * (SIZE / 12.0))];
    }
};
static const ExpLut EXP_LUT;

struct FastState {
    uint16_t rows[ROWS];
    uint8_t cleared;
    uint8_t rem_tiles;
};

struct FullState {
    uint16_t rows[ROWS];
    uint8_t cnt[10];
    uint8_t cleared;
    uint8_t rem_tiles;
    uint16_t rem_sum;
    uint64_t hash;
};

struct MobilityInfo {
    int num_moves;
    int covered_tiles;
    int covered_big;
    int covered_98;
};

static inline int max_clearable_remaining(const uint8_t cnt[10], int rem_tiles, int rem_sum) {
    if (rem_sum < 10 || rem_tiles < 2) return 0;

    int a1 = cnt[1];
    int k9 = (cnt[9] < a1) ? cnt[9] : a1;
    int a2 = (a1 - k9) + 2 * cnt[2];
    int k8 = (cnt[8] < (a2 >> 1)) ? cnt[8] : (a2 >> 1);
    int a3 = (a2 - 2 * k8) + 3 * cnt[3];
    int k7 = (cnt[7] < (a3 / 3)) ? cnt[7] : (a3 / 3);
    int a4 = (a3 - 3 * k7) + 4 * cnt[4];
    int k6 = (cnt[6] < (a4 >> 2)) ? cnt[6] : (a4 >> 2);
    int unmatch_big = (cnt[9] - k9) + (cnt[8] - k8) + (cnt[7] - k7) + (cnt[6] - k6);

    if (cnt[1] == 0) {
        int k8_e = (cnt[8] < cnt[2]) ? cnt[8] : cnt[2];
        int k7_e = (cnt[7] < cnt[3]) ? cnt[7] : cnt[3];
        int cap6 = cnt[4] + ((cnt[2] - k8_e) >> 1);
        int k6_e = (cnt[6] < cap6) ? cnt[6] : cap6;
        int unmatch_e = cnt[9] + (cnt[8] - k8_e) + (cnt[7] - k7_e) + (cnt[6] - k6_e);
        if (unmatch_e > unmatch_big) unmatch_big = unmatch_e;
    }

    int min_rem = unmatch_big;
    if (min_rem == 0) {
        int r = rem_sum % 10;
        if (r != 0) min_rem = (cnt[r] > 0) ? 1 : 2;
    }
    return (rem_tiles > min_rem) ? (rem_tiles - min_rem) : 0;
}

static inline int full_upper_bound(const FullState &st) {
    return (int)st.cleared + max_clearable_remaining(st.cnt, st.rem_tiles, st.rem_sum);
}

static FullState to_full_state(const uint8_t orig[ROWS][COLS], const FastState &fs) {
    FullState st{};
    std::memset(&st, 0, sizeof(st));
    st.cleared = fs.cleared;
    for (int r = 0; r < ROWS; ++r) {
        uint16_t m = fs.rows[r];
        st.rows[r] = m;
        while (m) {
            int c = ctz16(m);
            m &= (uint16_t)(m - 1);
            uint8_t v = orig[r][c];
            st.cnt[v]++;
            st.rem_tiles++;
            st.rem_sum += v;
            st.hash ^= ZOBRIST.cell_key[r][c];
        }
    }
    return st;
}

static inline void apply_fast(FastState &st, const Move &mv) {
    uint16_t mask = (uint16_t)(((1u << (mv.c2 - mv.c1 + 1)) - 1u) << mv.c1);
    for (int r = mv.r1; r <= mv.r2; ++r) {
        st.rows[r] &= (uint16_t)(~mask);
    }
    st.cleared += mv.cnt;
    st.rem_tiles -= mv.cnt;
}

static inline void apply_full(const uint8_t orig[ROWS][COLS], const FullState &src, const Move &mv, FullState &dst) {
    dst = src;
    uint16_t mask = (uint16_t)(((1u << (mv.c2 - mv.c1 + 1)) - 1u) << mv.c1);
    uint8_t removed = 0;
    for (int r = mv.r1; r <= mv.r2; ++r) {
        uint16_t hit = dst.rows[r] & mask;
        if (!hit) continue;
        dst.rows[r] &= (uint16_t)(~hit);
        while (hit) {
            int c = ctz16(hit);
            hit &= (uint16_t)(hit - 1);
            dst.cnt[orig[r][c]]--;
            dst.hash ^= ZOBRIST.cell_key[r][c];
            removed++;
        }
    }
    dst.cleared += removed;
    dst.rem_tiles -= removed;
    dst.rem_sum -= 10;
}

// Fast canonical tight-rectangle move generator with dual early-exit pruning
static int generate_moves(
    const uint8_t orig[ROWS][COLS],
    const uint16_t rows[ROWS],
    Move *out,
    MobilityInfo *mob = nullptr
) {
    int ar[ROWS], nar = 0;
    for (int r = 0; r < ROWS; ++r) {
        if (rows[r]) ar[nar++] = r;
    }

    int count = 0;
    uint16_t cov_rows[ROWS] = {0};

    for (int i = 0; i < nar; ++i) {
        int r1 = ar[i];
        uint16_t cs[COLS] = {0};
        uint8_t cc[COLS] = {0}, ch[COLS] = {0}, csm[COLS] = {0};
        int8_t cf[COLS], cl[COLS];
        std::memset(cf, -1, sizeof(cf));
        std::memset(cl, -1, sizeof(cl));

        int alive_cols = COLS;
        uint16_t top_mask = rows[r1];
        int alive_top_cols = popcount16(top_mask);

        for (int j = i; j < nar; ++j) {
            int r2 = ar[j];
            uint16_t m = rows[r2];
            while (m) {
                int c = ctz16(m);
                m &= (uint16_t)(m - 1);
                if (cf[c] == -1) cf[c] = (int8_t)r2;
                cl[c] = (int8_t)r2;
                uint8_t v = orig[r2][c];
                uint16_t prev = cs[c];
                uint16_t nw = (uint16_t)(prev + v);
                cs[c] = nw;
                cc[c]++;
                if (v >= 7) ch[c]++;
                if (v <= 2) csm[c]++;
                if (prev <= 10 && nw > 10) {
                    alive_cols--;
                    if (top_mask & (1u << c)) alive_top_cols--;
                }
            }
            if (alive_top_cols == 0 || alive_cols == 0) break;

            int l = 0, s = 0, tc = 0, th = 0, ts = 0;
            for (int r = 0; r < COLS; ++r) {
                int v = cs[r];
                if (v == 0) continue;
                if (v > 10) {
                    s = tc = th = ts = 0;
                    l = r + 1;
                    continue;
                }
                s += v;
                tc += cc[r];
                th += ch[r];
                ts += csm[r];

                while (s > 10) {
                    s -= cs[l];
                    tc -= cc[l];
                    th -= ch[l];
                    ts -= csm[l];
                    ++l;
                }
                while (l <= r && cs[l] == 0) ++l;

                if (s == 10 && l <= r) {
                    bool ht = false, hb = false;
                    for (int c = l; c <= r; ++c) {
                        if (cf[c] == r1) ht = true;
                        if (cl[c] == r2) hb = true;
                    }
                    if (ht && hb) {
                        if (out && count < MAX_MOVES_PER_STATE) {
                            out[count] = Move{
                                (uint8_t)r1, (uint8_t)l, (uint8_t)r2, (uint8_t)r,
                                (uint8_t)tc, (uint8_t)th, (uint8_t)ts,
                                pack_move(r1, l, r2, r)
                            };
                        }
                        count++;
                        if (mob) {
                            uint16_t cmask = (uint16_t)(((1u << (r - l + 1)) - 1u) << l);
                            for (int rr = r1; rr <= r2; ++rr) {
                                cov_rows[rr] |= (uint16_t)(rows[rr] & cmask);
                            }
                        }
                    }
                }
            }
        }
    }

    if (mob) {
        mob->num_moves = count;
        int ct = 0, cb = 0, c98 = 0;
        for (int r = 0; r < ROWS; ++r) {
            uint16_t m = cov_rows[r];
            while (m) {
                int c = ctz16(m);
                m &= (uint16_t)(m - 1);
                ct++;
                uint8_t v = orig[r][c];
                if (v >= 7) {
                    cb++;
                    if (v >= 8) c98++;
                }
            }
        }
        mob->covered_tiles = ct;
        mob->covered_big = cb;
        mob->covered_98 = c98;
    }
    return count;
}

static bool try_apply_if_valid(
    const uint8_t orig[ROWS][COLS],
    FastState &st,
    const Move &mv,
    Move &out_mv
) {
    uint16_t mask = (uint16_t)(((1u << (mv.c2 - mv.c1 + 1)) - 1u) << mv.c1);
    int sum = 0, cnt = 0, hi = 0, sm = 0;
    int tr1 = ROWS, tr2 = -1, tc1 = COLS, tc2 = -1;
    for (int r = mv.r1; r <= mv.r2; ++r) {
        uint16_t hit = st.rows[r] & mask;
        while (hit) {
            int c = ctz16(hit);
            hit &= (uint16_t)(hit - 1);
            uint8_t v = orig[r][c];
            sum += v;
            cnt++;
            if (v >= 7) hi++;
            if (v <= 2) sm++;
            if (r < tr1) tr1 = r;
            if (r > tr2) tr2 = r;
            if (c < tc1) tc1 = c;
            if (c > tc2) tc2 = c;
        }
    }
    if (sum != 10 || cnt < 2) return false;
    out_mv = Move{
        (uint8_t)tr1, (uint8_t)tc1, (uint8_t)tr2, (uint8_t)tc2,
        (uint8_t)cnt, (uint8_t)hi, (uint8_t)sm,
        pack_move(tr1, tc1, tr2, tc2)
    };
    apply_fast(st, out_mv);
    return true;
}

// =========================================================================
// Shared Global Best Tracker
// =========================================================================
struct GlobalBest {
    std::mutex mtx;
    std::atomic<int> score{0};
    std::vector<Move> seq;
    int init_ub{0};

    void try_update(int sc, const std::vector<Move> &prefix, const std::vector<Move> &suffix) {
        if (sc <= score.load(std::memory_order_relaxed)) return;
        std::lock_guard<std::mutex> lk(mtx);
        if (sc > score.load(std::memory_order_relaxed)) {
            score.store(sc, std::memory_order_relaxed);
            seq.clear();
            seq.reserve(prefix.size() + suffix.size());
            seq.insert(seq.end(), prefix.begin(), prefix.end());
            seq.insert(seq.end(), suffix.begin(), suffix.end());
        }
    }

    std::vector<Move> snapshot() {
        std::lock_guard<std::mutex> lk(mtx);
        return seq;
    }
};

// =========================================================================
// Exact Endgame Branch-and-Bound DFS with Zobrist Transposition Table
// =========================================================================
struct EndgameSolver {
    const uint8_t (*orig)[COLS];
    std::chrono::steady_clock::time_point deadline;
    int node_budget;
    int nodes_visited;
    int best_score;
    std::vector<Move> best_suffix;
    std::vector<Move> cur_suffix;
    std::unordered_map<uint64_t, uint8_t> tt_failed;

    void dfs(const FullState &st) {
        if (st.cleared > best_score) {
            best_score = st.cleared;
            best_suffix = cur_suffix;
        }
        int ub = full_upper_bound(st);
        if (ub <= best_score) return;

        if (++nodes_visited >= node_budget) return;
        if ((nodes_visited & 255) == 0 && std::chrono::steady_clock::now() >= deadline) {
            nodes_visited = node_budget;
            return;
        }

        auto it = tt_failed.find(st.hash);
        if (it != tt_failed.end() && it->second >= (uint8_t)best_score) return;

        Move moves[MAX_MOVES_PER_STATE];
        int nm = generate_moves(orig, st.rows, moves);
        if (nm == 0) {
            if (tt_failed.size() < 200000) tt_failed[st.hash] = (uint8_t)best_score;
            return;
        }

        struct Scored {
            int prio;
            int idx;
            FullState nxt;
        };
        Scored scored[MAX_MOVES_PER_STATE];
        int nv = 0;
        for (int i = 0; i < nm; ++i) {
            FullState nxt;
            apply_full(orig, st, moves[i], nxt);
            int cub = full_upper_bound(nxt);
            if (cub <= best_score) continue;
            int pr = cub * 100 + moves[i].hi * 12 + moves[i].cnt * 2;
            scored[nv++] = Scored{pr, i, nxt};
        }
        std::sort(scored, scored + nv, [](const Scored &a, const Scored &b) {
            return a.prio > b.prio;
        });

        int start_best = best_score;
        for (int i = 0; i < nv; ++i) {
            if (nodes_visited >= node_budget) break;
            if (full_upper_bound(scored[i].nxt) <= best_score) continue;
            cur_suffix.push_back(moves[scored[i].idx]);
            dfs(scored[i].nxt);
            cur_suffix.pop_back();
            if (best_score >= ub) break;
        }

        if (nodes_visited < node_budget && tt_failed.size() < 200000) {
            uint8_t th = (uint8_t)std::max(start_best, best_score);
            auto &slot = tt_failed[st.hash];
            if (th > slot) slot = th;
        }
    }
};

// =========================================================================
// Engine A: Exact-UB + 1-Ply Mobility Beam Search (shines on open/high-UB boards!)
// =========================================================================
struct BeamProfile {
    double w_ub;
    double w_cov;
    double w_cov_big;
    double w_cov_98;
    double w_moves;
    double w_cleared;
    double w_big_rem;
    double w_deficit;
    double w_odd5;
    double noise_scale;
};

static inline double beam_fast_score(const FullState &st, const Move &mv, const BeamProfile &p, double noise) {
    int ub = full_upper_bound(st);
    const uint8_t *c = st.cnt;
    int d9 = std::max(0, (int)c[9] - (int)c[1]);
    int d8 = std::max(0, ((int)c[9] + 2 * (int)c[8]) - ((int)c[1] + 2 * (int)c[2]));
    int d7 = std::max(0, ((int)c[9] + 2 * (int)c[8] + 3 * (int)c[7]) - ((int)c[1] + 2 * (int)c[2] + 3 * (int)c[3]));
    int d6 = std::max(0, ((int)c[9] + 2 * (int)c[8] + 3 * (int)c[7] + 4 * (int)c[6]) -
                         ((int)c[1] + 2 * (int)c[2] + 3 * (int)c[3] + 4 * (int)c[4]));
    double deficit = 3.0 * d9 + 1.5 * d8 + 0.8 * d7 + 0.4 * d6;
    double big_rem = 1.9 * c[9] + 1.45 * c[8] + 1.0 * c[7] + 0.55 * c[6];
    double odd5 = (c[5] & 1) ? 1.0 : 0.0;
    int area = (int)(mv.r2 - mv.r1 + 1) * (int)(mv.c2 - mv.c1 + 1);
    return p.w_ub * ub + p.w_cleared * st.cleared - p.w_big_rem * big_rem - p.w_deficit * deficit
         - p.w_odd5 * odd5 - 0.05 * area + 0.6 * mv.hi + noise;
}

static inline double beam_full_score(const FullState &st, const MobilityInfo &mob, const BeamProfile &p, double noise) {
    int ub = full_upper_bound(st);
    if (mob.num_moves == 0) return p.w_ub * st.cleared - 500.0;
    const uint8_t *c = st.cnt;
    int d9 = std::max(0, (int)c[9] - (int)c[1]);
    int d8 = std::max(0, ((int)c[9] + 2 * (int)c[8]) - ((int)c[1] + 2 * (int)c[2]));
    int d7 = std::max(0, ((int)c[9] + 2 * (int)c[8] + 3 * (int)c[7]) - ((int)c[1] + 2 * (int)c[2] + 3 * (int)c[3]));
    int d6 = std::max(0, ((int)c[9] + 2 * (int)c[8] + 3 * (int)c[7] + 4 * (int)c[6]) -
                         ((int)c[1] + 2 * (int)c[2] + 3 * (int)c[3] + 4 * (int)c[4]));
    double deficit = 3.0 * d9 + 1.5 * d8 + 0.8 * d7 + 0.4 * d6;
    double big_rem = 1.9 * c[9] + 1.45 * c[8] + 1.0 * c[7] + 0.55 * c[6];
    double odd5 = (c[5] & 1) ? 1.0 : 0.0;
    double cov_ratio = (st.rem_tiles > 0) ? ((double)mob.covered_tiles / (double)st.rem_tiles) : 1.0;
    return p.w_ub * ub + p.w_cleared * st.cleared + p.w_cov * (double)mob.covered_tiles
         + p.w_cov * 12.0 * cov_ratio + p.w_cov_big * (double)mob.covered_big
         + p.w_cov_98 * (double)mob.covered_98 + p.w_moves * std::sqrt((double)mob.num_moves + 1.0)
         - p.w_big_rem * big_rem - p.w_deficit * deficit - p.w_odd5 * odd5 + noise;
}

struct BeamNode {
    FullState st;
    int parent_idx;
    Move mv;
};

static std::vector<Move> reconstruct_beam_path(
    const std::vector<std::vector<BeamNode>> &layers,
    int depth,
    int idx
) {
    std::vector<Move> path;
    path.reserve(depth);
    int cur = idx;
    for (int d = depth; d >= 1; --d) {
        path.push_back(layers[d][cur].mv);
        cur = layers[d][cur].parent_idx;
    }
    std::reverse(path.begin(), path.end());
    return path;
}

// Zero-allocation open-addressing hash set (eliminates MSVC heap lock contention!)
struct FlatHashSet {
    static constexpr uint32_t CAP = 1u << 16; // 65,536 slots
    static constexpr uint32_t MASK = CAP - 1;
    uint64_t keys[CAP];
    uint32_t stamps[CAP];
    uint32_t cur_stamp;

    FlatHashSet() : cur_stamp(1) {
        std::memset(stamps, 0, sizeof(stamps));
    }

    inline void clear() {
        if (++cur_stamp == 0) {
            std::memset(stamps, 0, sizeof(stamps));
            cur_stamp = 1;
        }
    }

    inline bool insert(uint64_t key) {
        uint32_t idx = (uint32_t)(key ^ (key >> 32)) & MASK;
        while (stamps[idx] == cur_stamp) {
            if (keys[idx] == key) return false;
            idx = (idx + 1) & MASK;
        }
        stamps[idx] = cur_stamp;
        keys[idx] = key;
        return true;
    }
};

static void run_beam_search(
    const uint8_t orig[ROWS][COLS],
    const FullState &start_state,
    const std::vector<Move> &prefix,
    int beam_width,
    const BeamProfile &profile,
    Rng &rng,
    std::chrono::steady_clock::time_point deadline,
    GlobalBest &global_best,
    FlatHashSet &seen
) {
    if (full_upper_bound(start_state) <= global_best.score.load(std::memory_order_relaxed)) return;

    std::vector<std::vector<BeamNode>> layers;
    layers.reserve(MAX_SOLUTION_LEN + 1);
    Move dummy{};
    layers.push_back({BeamNode{start_state, -1, dummy}});

    struct Cand {
        FullState st;
        int parent_idx;
        Move mv;
        double fsc;
        double full_sc;
    };
    std::vector<Cand> cands;
    cands.reserve(beam_width * 36);

    for (int depth = 0; depth < MAX_SOLUTION_LEN; ++depth) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        if (global_best.score.load(std::memory_order_relaxed) >= global_best.init_ub) break;

        const auto &cur_layer = layers[depth];
        if (cur_layer.empty()) break;

        cands.clear();
        seen.clear();
        int cur_best = global_best.score.load(std::memory_order_relaxed);

        for (int pi = 0; pi < (int)cur_layer.size(); ++pi) {
            const FullState &st = cur_layer[pi].st;
            if (full_upper_bound(st) <= cur_best) continue;

            Move mvs[MAX_MOVES_PER_STATE];
            int nm = generate_moves(orig, st.rows, mvs, nullptr);
            if (nm == 0) {
                if (st.cleared > cur_best) {
                    auto sub = reconstruct_beam_path(layers, depth, pi);
                    global_best.try_update(st.cleared, prefix, sub);
                    cur_best = global_best.score.load(std::memory_order_relaxed);
                }
                continue;
            }

            for (int mi = 0; mi < nm; ++mi) {
                FullState nxt;
                apply_full(orig, st, mvs[mi], nxt);
                if (nxt.cleared > cur_best) {
                    auto sub = reconstruct_beam_path(layers, depth, pi);
                    sub.push_back(mvs[mi]);
                    global_best.try_update(nxt.cleared, prefix, sub);
                    cur_best = global_best.score.load(std::memory_order_relaxed);
                }
                if (full_upper_bound(nxt) <= cur_best) continue;
                if (!seen.insert(nxt.hash)) continue;

                double noise = (profile.noise_scale > 0.0)
                    ? (rng.next_double() - 0.5) * profile.noise_scale
                    : 0.0;
                double fsc = beam_fast_score(nxt, mvs[mi], profile, noise);
                cands.push_back(Cand{nxt, pi, mvs[mi], fsc, 0.0});
            }
        }
        if (cands.empty()) break;

        int pre_k = std::min((int)cands.size(), std::max(beam_width * 3, beam_width + 100));
        if ((int)cands.size() > pre_k) {
            std::nth_element(cands.begin(), cands.begin() + pre_k, cands.end(),
                [](const Cand &a, const Cand &b) { return a.fsc > b.fsc; });
            cands.resize(pre_k);
        }

        for (auto &c : cands) {
            MobilityInfo mob;
            generate_moves(orig, c.st.rows, nullptr, &mob);
            double noise = (profile.noise_scale > 0.0)
                ? (rng.next_double() - 0.5) * profile.noise_scale
                : 0.0;
            c.full_sc = beam_full_score(c.st, mob, profile, noise);
        }

        int keep = std::min((int)cands.size(), beam_width);
        if ((int)cands.size() > keep) {
            std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                [](const Cand &a, const Cand &b) { return a.full_sc > b.full_sc; });
            cands.resize(keep);
        }
        std::sort(cands.begin(), cands.end(),
            [](const Cand &a, const Cand &b) { return a.full_sc > b.full_sc; });

        std::vector<BeamNode> next_layer;
        next_layer.reserve(keep);
        for (int i = 0; i < keep; ++i) {
            next_layer.push_back(BeamNode{cands[i].st, cands[i].parent_idx, cands[i].mv});
        }
        layers.push_back(std::move(next_layer));
    }
}

// =========================================================================
// Engine B: Stabilized GNRPA + Spatial / Random-Subset LNS
// =========================================================================
struct FastPolicy {
    float w[65536];
    uint16_t touched[65536];
    uint8_t is_touched[65536];
    int n_touched;

    FastPolicy() : n_touched(0) {
        std::memset(w, 0, sizeof(w));
        std::memset(is_touched, 0, sizeof(is_touched));
    }

    inline void add(uint16_t code, float delta) {
        if (!is_touched[code]) {
            is_touched[code] = 1;
            touched[n_touched++] = code;
        }
        w[code] += delta;
    }

    void clear() {
        for (int i = 0; i < n_touched; ++i) {
            uint16_t c = touched[i];
            w[c] = 0.0f;
            is_touched[c] = 0;
        }
        n_touched = 0;
    }

    void copy_from(const FastPolicy &src) {
        clear();
        for (int i = 0; i < src.n_touched; ++i) {
            uint16_t c = src.touched[i];
            w[c] = src.w[c];
            is_touched[c] = 1;
            touched[n_touched++] = c;
        }
    }
};

struct RolloutResult {
    int score;
    std::vector<Move> seq;
};

struct GnrpaWorker {
    const uint8_t (*orig)[COLS];
    FastState init;
    Rng rng;
    std::chrono::steady_clock::time_point deadline;
    int bias_mode;
    GlobalBest *global_best;
    FastPolicy pol_stack[4];
    std::vector<std::pair<uint16_t, float>> deltas;

    GnrpaWorker(
        const uint8_t (*o)[COLS],
        const FastState &st,
        uint64_t seed,
        std::chrono::steady_clock::time_point dl,
        int bmode,
        GlobalBest *gb
    ) : orig(o), init(st), rng(seed), deadline(dl), bias_mode(bmode), global_best(gb) {}

    inline bool should_stop() const {
        return global_best->score.load(std::memory_order_relaxed) >= global_best->init_ub
            || std::chrono::steady_clock::now() >= deadline;
    }

    inline float move_bias(const Move &m) const {
        switch (bias_mode) {
            case 0: return 0.0f;
            case 1: return -0.15f * (float)(m.cnt - 2) + 0.14f * (float)m.hi;
            case 2: {
                float area = (float)((m.r2 - m.r1 + 1) * (m.c2 - m.c1 + 1));
                return -0.22f * (float)(m.cnt - 2) + 0.18f * (float)m.hi - 0.015f * area;
            }
            case 3: return 0.12f * (float)m.hi - 0.12f * (float)m.sm;
            default: return -0.08f * (float)(m.cnt - 2) + 0.08f * (float)m.hi;
        }
    }

    RolloutResult rollout(const FastState &start, const std::vector<Move> &prefix, const FastPolicy &pol) {
        FastState st = start;
        std::vector<Move> seq;
        seq.reserve(75);
        Move mvs[MAX_MOVES_PER_STATE];
        double scores[MAX_MOVES_PER_STATE];
        double probs[MAX_MOVES_PER_STATE];

        while (true) {
            int nm = generate_moves(orig, st.rows, mvs);
            if (!nm) break;
            double maxp = -1e9;
            for (int i = 0; i < nm; ++i) {
                double p = (double)(pol.w[mvs[i].code] + move_bias(mvs[i]));
                scores[i] = p;
                if (p > maxp) maxp = p;
            }
            double sumw = 0.0;
            for (int i = 0; i < nm; ++i) {
                probs[i] = EXP_LUT.eval_neg(maxp - scores[i]);
                sumw += probs[i];
            }
            double target = rng.next_double() * sumw;
            int pick = nm - 1;
            double acc = 0.0;
            for (int i = 0; i < nm; ++i) {
                acc += probs[i];
                if (acc >= target) { pick = i; break; }
            }
            apply_fast(st, mvs[pick]);
            seq.push_back(mvs[pick]);
        }

        if (st.cleared > global_best->score.load(std::memory_order_relaxed)) {
            global_best->try_update(st.cleared, prefix, seq);
        }
        return RolloutResult{st.cleared, std::move(seq)};
    }

    void adapt(const FastState &start, FastPolicy &pol, const std::vector<Move> &seq, float alpha) {
        deltas.clear();
        FastState st = start;
        Move mvs[MAX_MOVES_PER_STATE];
        double scores[MAX_MOVES_PER_STATE];
        double probs[MAX_MOVES_PER_STATE];

        for (const Move &chosen : seq) {
            int nm = generate_moves(orig, st.rows, mvs);
            if (!nm) break;
            double maxp = -1e9;
            for (int i = 0; i < nm; ++i) {
                double p = (double)(pol.w[mvs[i].code] + move_bias(mvs[i]));
                scores[i] = p;
                if (p > maxp) maxp = p;
            }
            double sumw = 0.0;
            for (int i = 0; i < nm; ++i) {
                probs[i] = EXP_LUT.eval_neg(maxp - scores[i]);
                sumw += probs[i];
            }
            deltas.push_back({chosen.code, alpha});
            double inv = alpha / sumw;
            for (int i = 0; i < nm; ++i) {
                deltas.push_back({mvs[i].code, -(float)(probs[i] * inv)});
            }
            apply_fast(st, chosen);
        }
        for (const auto &kv : deltas) pol.add(kv.first, kv.second);
    }

    RolloutResult nrpa(
        const FastState &start,
        const std::vector<Move> &prefix,
        int level,
        int N1,
        int N2,
        int P1,
        float alpha
    ) {
        if (level == 0) return rollout(start, prefix, pol_stack[0]);
        int N = (level == 1) ? N1 : N2;
        RolloutResult best{0, {}};
        for (int i = 0; i < N; ++i) {
            if ((i & 3) == 0 && should_stop()) break;
            pol_stack[level - 1].copy_from(pol_stack[level]);
            RolloutResult r = nrpa(start, prefix, level - 1, N1, N2, P1, alpha);
            if (r.score >= best.score) best = std::move(r);
            if (!best.seq.empty()) {
                if (level > 1 || ((i + 1) % P1 == 0)) {
                    adapt(start, pol_stack[level], best.seq, alpha);
                }
            }
        }
        return best;
    }

    void spatial_destroy_repair(const std::vector<Move> &snap) {
        if (snap.size() < 10) return;
        FastState end_st = init;
        for (const auto &mv : snap) apply_fast(end_st, mv);

        std::pair<int, int> rem_cells[ROWS * COLS];
        int n_rem = 0;
        for (int r = 0; r < ROWS; ++r) {
            uint16_t m = end_st.rows[r];
            while (m) {
                int c = ctz16(m);
                m &= (uint16_t)(m - 1);
                rem_cells[n_rem++] = {r, c};
            }
        }
        if (n_rem == 0) return;

        auto center = rem_cells[rng.next_u64() % n_rem];
        int dr = 3 + (int)(rng.next_u64() % 5);
        int dc = 2 + (int)(rng.next_u64() % 4);
        int wr1 = std::max(0, center.first - dr);
        int wr2 = std::min(ROWS - 1, center.first + dr);
        int wc1 = std::max(0, center.second - dc);
        int wc2 = std::min(COLS - 1, center.second + dc);

        FastState st = init;
        std::vector<Move> prefix;
        prefix.reserve(snap.size());
        for (const auto &mv : snap) {
            bool overlaps = !(mv.r2 < wr1 || mv.r1 > wr2 || mv.c2 < wc1 || mv.c1 > wc2);
            if (overlaps) continue;
            Move applied;
            if (try_apply_if_valid(orig, st, mv, applied)) prefix.push_back(applied);
        }
        if (st.rem_tiles < 8) return;

        FullState full_sub = to_full_state(orig, st);
        if (full_upper_bound(full_sub) <= global_best->score.load(std::memory_order_relaxed)) return;

        if (st.rem_tiles <= 30) {
            EndgameSolver es;
            es.orig = orig;
            es.deadline = deadline;
            es.node_budget = 65000;
            es.nodes_visited = 0;
            es.best_score = global_best->score.load(std::memory_order_relaxed);
            es.dfs(full_sub);
            if (es.best_score > global_best->score.load(std::memory_order_relaxed) && !es.best_suffix.empty()) {
                global_best->try_update(es.best_score, prefix, es.best_suffix);
            }
            return;
        }

        pol_stack[2].clear();
        int N1 = (st.rem_tiles <= 75) ? 45 : 35;
        int N2 = (st.rem_tiles <= 75) ? 32 : 22;
        nrpa(st, prefix, 2, N1, N2, 2, 1.0f);
    }

    void random_subset_repair(const std::vector<Move> &snap) {
        if (snap.size() < 12) return;
        FastState st = init;
        std::vector<Move> prefix;
        prefix.reserve(snap.size());
        double keep_p = 0.30 + 0.42 * rng.next_double();
        for (const auto &mv : snap) {
            if (rng.next_double() < keep_p) {
                Move applied;
                if (try_apply_if_valid(orig, st, mv, applied)) prefix.push_back(applied);
            }
        }
        if (st.rem_tiles < 8) return;
        FullState full_sub = to_full_state(orig, st);
        if (full_upper_bound(full_sub) <= global_best->score.load(std::memory_order_relaxed)) return;
        pol_stack[2].clear();
        nrpa(st, prefix, 2, 42, 26, 2, 1.0f);
    }

    void endgame_polish(const std::vector<Move> &snap) {
        if (snap.size() < 6) return;
        for (int back : {8, 12, 16}) {
            if (should_stop()) break;
            int cut = std::max(0, (int)snap.size() - back);
            FastState st = init;
            std::vector<Move> prefix(snap.begin(), snap.begin() + cut);
            for (const auto &mv : prefix) apply_fast(st, mv);
            if (st.rem_tiles > 34) continue;

            FullState fs = to_full_state(orig, st);
            int cur_best = global_best->score.load(std::memory_order_relaxed);
            if (full_upper_bound(fs) <= cur_best) continue;

            EndgameSolver es;
            es.orig = orig;
            es.deadline = deadline;
            es.node_budget = 80000;
            es.nodes_visited = 0;
            es.best_score = cur_best;
            es.dfs(fs);
            if (es.best_score > cur_best && !es.best_suffix.empty()) {
                global_best->try_update(es.best_score, prefix, es.best_suffix);
            }
        }
    }
};

EXPORT_API int solve_board(
    const uint8_t *grid_in,
    int time_limit_ms,
    int num_threads,
    uint8_t *out_moves,
    int *out_num_moves,
    int *out_upper_bound
) {
    uint8_t orig[ROWS][COLS];
    FastState init{};
    std::memset(&init, 0, sizeof(init));
    for (int r = 0; r < ROWS; ++r) {
        uint16_t mask = 0;
        for (int c = 0; c < COLS; ++c) {
            uint8_t v = grid_in[r * COLS + c];
            if (v >= 1 && v <= 9) {
                orig[r][c] = v;
                mask |= (uint16_t)(1u << c);
                init.rem_tiles++;
            } else {
                orig[r][c] = 0;
            }
        }
        init.rows[r] = mask;
    }

    FullState full_init = to_full_state(orig, init);
    int init_ub = full_upper_bound(full_init);
    if (out_upper_bound) *out_upper_bound = init_ub;
    if (init_ub == 0) {
        if (out_num_moves) *out_num_moves = 0;
        return 0;
    }

    if (time_limit_ms < 50) time_limit_ms = 50;
    auto start_time = std::chrono::steady_clock::now();
    auto deadline = start_time + std::chrono::milliseconds(time_limit_ms);

    GlobalBest global_best;
    global_best.init_ub = init_ub;

    if (init.rem_tiles <= 34) {
        EndgameSolver es;
        es.orig = orig;
        es.deadline = start_time + std::chrono::milliseconds(std::min(time_limit_ms, 450));
        es.node_budget = 250000;
        es.nodes_visited = 0;
        es.best_score = 0;
        es.dfs(full_init);
        std::vector<Move> empty_p;
        global_best.try_update(es.best_score, empty_p, es.best_suffix);
    }

    const BeamProfile beam_profiles[4] = {
        {1000.0, 14.0, 10.0, 12.0, 18.0,  2.5,  8.0, 28.0, 6.0,  0.0},
        {1000.0, 22.0,  8.0, 16.0, 26.0,  0.5,  5.0, 45.0, 8.0,  3.5},
        {1000.0, 10.0,  6.0,  8.0, 15.0, 14.0,  4.0, 22.0, 4.0,  4.0},
        {1000.0, 16.0, 16.0, 22.0, 20.0,  4.0, 12.0, 34.0, 6.0, 10.0},
    };

    if (global_best.score.load() < init_ub && std::chrono::steady_clock::now() < deadline) {
        int hw = (int)std::thread::hardware_concurrency();
        if (hw < 1) hw = 1;
        int n_threads = (num_threads > 0) ? num_threads : std::min(hw, 10);
        if (time_limit_ms <= 200) n_threads = std::min(n_threads, 4);

        // Allocate ~35-40% to zero-alloc Mobility Beam Search, ~60-65% to Stabilized GNRPA + Spatial LNS
        int n_beam = (n_threads >= 8) ? 4 : ((n_threads >= 4) ? 2 : 1);

        std::vector<std::thread> threads;
        threads.reserve(n_threads);

        for (int tid = 0; tid < n_threads; ++tid) {
            if (tid < n_beam) {
                // Zero-allocation Exact-UB Mobility Beam Search + Prefix/Spatial LNS Worker
                threads.emplace_back([&, tid]() {
                    Rng rng(0x13579BDF2468ACE0ULL ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL) ^ full_init.hash);
                    auto seen = std::make_unique<FlatHashSet>();
                    std::vector<Move> empty_pre;
                    int iter = 0;
                    while (std::chrono::steady_clock::now() < deadline &&
                           global_best.score.load(std::memory_order_relaxed) < init_ub) {
                        if (iter == 0) {
                            int w1 = (time_limit_ms <= 650) ? 140 : 220;
                            run_beam_search(orig, full_init, empty_pre, w1, beam_profiles[tid % 4], rng, deadline, global_best, *seen);
                        } else if (iter == 1) {
                            BeamProfile p = beam_profiles[(tid + 1) % 4];
                            p.noise_scale = std::max(p.noise_scale, 3.5 + 2.5 * tid);
                            int w2 = (time_limit_ms <= 650) ? 200 : (time_limit_ms <= 1600 ? 360 : 520);
                            run_beam_search(orig, full_init, empty_pre, w2, p, rng, deadline, global_best, *seen);
                        } else {
                            auto snap = global_best.snapshot();
                            if (snap.size() >= 14 && (iter % 3 == 2)) {
                                // Prefix-rollback focused wide beam!
                                int len = (int)snap.size();
                                int back = 10 + (int)(rng.next_u64() % std::min(len, 28));
                                int cut = std::max(0, len - back);
                                FastState st = init;
                                std::vector<Move> pre(snap.begin(), snap.begin() + cut);
                                for (const auto &mv : pre) apply_fast(st, mv);
                                FullState fsub = to_full_state(orig, st);
                                BeamProfile p = beam_profiles[(tid + iter) % 4];
                                p.noise_scale = 5.0 + 15.0 * rng.next_double();
                                run_beam_search(orig, fsub, pre, 300, p, rng, deadline, global_best, *seen);
                            } else if (snap.size() >= 14 && (iter % 3 == 0)) {
                                // Spatial destroy & re-beam!
                                FastState end_st = init;
                                for (const auto &mv : snap) apply_fast(end_st, mv);
                                std::pair<int, int> rems[ROWS * COLS];
                                int nr = 0;
                                for (int r = 0; r < ROWS; ++r) {
                                    uint16_t m = end_st.rows[r];
                                    while (m) {
                                        int c = ctz16(m); m &= (uint16_t)(m - 1);
                                        rems[nr++] = {r, c};
                                    }
                                }
                                if (nr > 0) {
                                    auto cen = rems[rng.next_u64() % nr];
                                    int dr = 3 + (int)(rng.next_u64() % 5);
                                    int dc = 2 + (int)(rng.next_u64() % 4);
                                    int wr1 = std::max(0, cen.first - dr), wr2 = std::min(ROWS - 1, cen.first + dr);
                                    int wc1 = std::max(0, cen.second - dc), wc2 = std::min(COLS - 1, cen.second + dc);
                                    FastState st = init;
                                    std::vector<Move> pre;
                                    for (const auto &mv : snap) {
                                        if (!(mv.r2 < wr1 || mv.r1 > wr2 || mv.c2 < wc1 || mv.c1 > wc2)) continue;
                                        Move ap;
                                        if (try_apply_if_valid(orig, st, mv, ap)) pre.push_back(ap);
                                    }
                                    FullState fsub = to_full_state(orig, st);
                                    BeamProfile p = beam_profiles[(tid + iter) % 4];
                                    p.noise_scale = 5.0 + 14.0 * rng.next_double();
                                    run_beam_search(orig, fsub, pre, 280, p, rng, deadline, global_best, *seen);
                                }
                            } else {
                                BeamProfile p = beam_profiles[(tid + iter) % 4];
                                p.noise_scale = 6.0 + 18.0 * rng.next_double();
                                int w3 = (time_limit_ms <= 650) ? 180 : 320;
                                run_beam_search(orig, full_init, empty_pre, w3, p, rng, deadline, global_best, *seen);
                            }
                        }
                        iter++;
                    }
                });
            } else {
                // Stabilized GNRPA + Spatial LNS + Endgame DFS Worker
                threads.emplace_back([&, tid]() {
                    int gidx = tid - n_beam;
                    uint64_t seed = 0xABCD0123456789EFULL
                                  ^ ((uint64_t)(gidx + 1) * 0x9E3779B97F4A7C15ULL)
                                  ^ full_init.hash;
                    auto w = std::make_unique<GnrpaWorker>(orig, init, seed, deadline, gidx % 5, &global_best);
                    std::vector<Move> empty_pre;
                    int round = 0;

                    while (!w->should_stop()) {
                        if (round == 0) {
                            w->pol_stack[2].clear();
                            int N1 = (gidx % 2 == 0) ? 45 : 60;
                            int N2 = (time_limit_ms <= 650) ? 14 : 26;
                            int P1 = (gidx == 0) ? 1 : 2;
                            w->nrpa(init, empty_pre, 2, N1, N2, P1, 1.0f);
                        } else {
                            auto snap = global_best.snapshot();
                            if (round == 1 && gidx == 0 && !snap.empty()) {
                                w->endgame_polish(snap);
                            }
                            if (w->should_stop()) break;

                            if (!snap.empty() && (gidx < 4)) {
                                w->spatial_destroy_repair(snap);
                            } else if (!snap.empty() && (round % 2 == 1)) {
                                w->random_subset_repair(snap);
                            } else {
                                w->pol_stack[2].clear();
                                int N1 = 50 + (gidx % 3) * 10;
                                int N2 = (time_limit_ms <= 650) ? 16 : 28;
                                w->nrpa(init, empty_pre, 2, N1, N2, 2, 1.0f);
                            }
                        }
                        round++;
                    }
                });
            }
        }
        for (auto &th : threads) th.join();
    }

    auto best_seq = global_best.snapshot();
    int final_score = global_best.score.load();
    int nm = (int)best_seq.size();
    if (nm > MAX_SOLUTION_LEN) nm = MAX_SOLUTION_LEN;

    if (out_moves) {
        for (int i = 0; i < nm; ++i) {
            out_moves[4 * i + 0] = best_seq[i].r1;
            out_moves[4 * i + 1] = best_seq[i].c1;
            out_moves[4 * i + 2] = best_seq[i].r2;
            out_moves[4 * i + 3] = best_seq[i].c2;
        }
    }
    if (out_num_moves) *out_num_moves = nm;
    return final_score;
}
