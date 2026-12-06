/*
 * Strategic Lookahead & Endgame C++17 Solver (V7) for '羊了个羊' (3-Match Layered Tile Game).
 *
 * V7 Grandmaster '动态待消区 (Clear Zone) vs 资源区 (Resource Zone)' Engine:
 *  1. Dynamic Tray-Gated Resource Conservation ("资源区不到万不得已不用"):
 *     - While deep Clear-Zone towers remain (conserve > 0):
 *         * Safe Tray (0..2):   Conserves shallow flat Resource cards (-48) & blind stacks (-36),
 *                               plus Virtual Resource Bank diversity bonus (+8/type) so untouched
 *                               Resource cards act as free wildcard slots outside the 7-slot tray.
 *                               Combined with Clear-Zone depth & unknown-peel rewards, deep 待消区
 *                               triples beat shallow 资源区 triples by >350 points!
 *         * Caution Tray (3):   Smoothly halves conservation cost (-24 shallow / -21 blind) to allow
 *                               high-leverage 2-Clear + 1-Resource combos.
 *         * Danger Tray (4..6): Unlocks Resource Bank immediately (0 shallow / -6 blind) so every
 *                               banked Resource card deploys at full power to rescue a tight tray!
 *         * Endgame (conserve -> 0): All Resource penalties vanish + Exact Clear-All DFS sweeps board!
 *     - Accurate Blind-Chimney Information Gain: popping a blind-stack top card credits its revealed
 *       hidden card underneath (unlike flat shallow cards, which have 0 cards underneath), preventing
 *       late-game blind-chimney traps while still strictly prioritizing deep central towers first.
 *  2. Proven Fog-of-War Deep-Peeling Core:
 *     - Gentle early-tray curve (0..3) enables surgical deep peeling; sharp cliff (4..6) protects life.
 *     - Zero-alloc Zobrist-deduplicated Wide Beam Search (256-card bitmask, O(1) blocker checks).
 *  3. Phase 1 Exact Clear-All DFS + Phase 3 Strategic Power-Up Timing (Move-Out -> Shuffle -> Undo),
 *     including endgame blind-stack Shuffle support (`n_known + n_unknown >= 2`).
 *
 * Build:
 *   Linux:   g++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC match3_solver.cpp -o libmatch3_solver.so
 *   Windows: cl /O2 /std:c++17 /EHsc /MT /LD match3_solver.cpp /Fe:match3_solver.dll
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#ifdef _MSC_VER
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C" __attribute__((visibility("default")))
#endif

static constexpr int MAX_CARDS = 256;
static constexpr int MAX_TYPES = 64;
static constexpr int TRAY_CAP = 7;
static constexpr int MAX_PLAN = 16;

// Dynamic Zones
static constexpr int ZONE_MAIN = 0;         // 待消区 (active deep tower(s) to dig down first!)
static constexpr int ZONE_BUFFER = 1;       // 移出暂存区
static constexpr int ZONE_BLIND_L = 2;      // 左盲盒资源区
static constexpr int ZONE_BLIND_R = 3;      // 右盲盒资源区
static constexpr int ZONE_SHALLOW_RES = 4;  // 动态浅层资源区

static inline bool is_blind_zone(uint8_t z) {
    return z == ZONE_BLIND_L || z == ZONE_BLIND_R;
}

// Actions
static constexpr int ACT_PROP_MOVE_OUT = -1;
static constexpr int ACT_PROP_SHUFFLE = -2;
static constexpr int ACT_PROP_UNDO = -3;
static constexpr int ACT_DEAD_END = -99;

// Props bitmask
static constexpr int PROP_MOVE_OUT = 1 << 0;
static constexpr int PROP_UNDO = 1 << 1;
static constexpr int PROP_SHUFFLE = 1 << 2;

struct BitMask256 {
    uint64_t w[4];

    inline void clear() { w[0] = w[1] = w[2] = w[3] = 0; }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[i >> 6] & (1ULL << (i & 63))) != 0; }
    inline bool intersects(const BitMask256 &o) const {
        return ((w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]) | (w[3] & o.w[3])) != 0;
    }
};

struct Zobrist {
    uint64_t card_key[MAX_CARDS];
    uint64_t tray_key[MAX_TYPES][4];
    Zobrist() {
        uint64_t s = 0x51A7B3C9D2E4F601ULL;
        auto nxt = [&]() -> uint64_t {
            uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < MAX_CARDS; ++i) card_key[i] = nxt();
        for (int t = 0; t < MAX_TYPES; ++t)
            for (int c = 0; c < 4; ++c)
                tray_key[t][c] = nxt();
    }
};
static const Zobrist ZOB;

struct FlatHashSet {
    static constexpr uint32_t CAP = 1u << 16;
    static constexpr uint32_t MASK = CAP - 1;
    uint64_t keys[CAP];
    uint32_t stamps[CAP];
    uint32_t cur_stamp;

    FlatHashSet() : cur_stamp(1) { std::memset(stamps, 0, sizeof(stamps)); }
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

struct Problem {
    int n_cards;
    int n_known;
    int n_unknown;
    int init_clear_known;
    uint8_t type[MAX_CARDS];
    uint8_t zone[MAX_CARDS];
    float depth_bonus[MAX_CARDS];
    BitMask256 blockers[MAX_CARDS];
    std::vector<int> unlocks[MAX_CARDS];
    int total_type_count[MAX_TYPES];
};

struct SearchState {
    BitMask256 alive;
    uint8_t tray_cnt[MAX_TYPES];
    uint8_t tray_size;
    uint8_t rem_known;
    uint8_t rem_clear_known;
    uint8_t triples_cleared;
    uint8_t buffer_used;
    uint8_t uncovered_unknowns;
    uint8_t unlocked_known;
    float depth_gain;
    float res_pen_accum;
    uint64_t hash;
};

static inline bool is_clickable(const Problem &prob, const SearchState &st, int id) {
    return st.alive.test(id) && !st.alive.intersects(prob.blockers[id]);
}

static inline bool apply_click(const Problem &prob, const SearchState &src, int id, SearchState &dst) {
    uint8_t t = prob.type[id];
    if (t == 0 || t >= MAX_TYPES) return false;

    uint8_t prev_tc = src.tray_cnt[t];
    int new_tray_size = (prev_tc == 2) ? (src.tray_size - 2) : (src.tray_size + 1);
    if (new_tray_size >= TRAY_CAP) return false;

    dst = src;
    dst.alive.reset(id);
    dst.rem_known--;
    dst.hash ^= ZOB.card_key[id];

    // Update tray & Zobrist hash
    dst.hash ^= ZOB.tray_key[t][prev_tc];
    if (prev_tc == 2) {
        dst.tray_cnt[t] = 0;
        dst.tray_size = (uint8_t)(src.tray_size - 2);
        dst.triples_cleared++;
        dst.hash ^= ZOB.tray_key[t][0];
    } else {
        dst.tray_cnt[t] = (uint8_t)(prev_tc + 1);
        dst.tray_size = (uint8_t)(src.tray_size + 1);
        dst.hash ^= ZOB.tray_key[t][prev_tc + 1];
    }

    // Dynamic Tray-Gated Clear-Zone vs Resource-Zone Economics ("资源区不到万不得已不用"!):
    //   - Safe tray (0..2):  strongly conserve SHALLOW_RES (-48) & BLIND (-36)
    //   - Caution tray (3):  halve conservation cost (-24 / -21) for 2-Clear + 1-Resource combos
    //   - Tight tray (4..6): unlock Resource Bank immediately (0 / -6) to rescue tray!
    uint8_t z = prob.zone[id];
    if (z == ZONE_MAIN) {
        dst.rem_clear_known--;
        dst.depth_gain += std::min(3.8f, prob.depth_bonus[id]);
    } else if (z == ZONE_SHALLOW_RES) {
        float sp = (src.tray_size <= 2) ? 48.0f : (src.tray_size == 3 ? 24.0f : 0.0f);
        dst.res_pen_accum += sp;
    } else if (is_blind_zone(z)) {
        float bp = (src.tray_size <= 2) ? 36.0f : (src.tray_size == 3 ? 21.0f : 6.0f);
        dst.res_pen_accum += bp;
    } else if (z == ZONE_BUFFER) {
        dst.buffer_used++;
    }

    // Count cards directly newly unblocked by removing `id`
    // (Note: flat SHALLOW_RES cards have empty unlocks[], whereas MAIN & BLIND cards reveal hidden cards!)
    for (int child : prob.unlocks[id]) {
        if (!dst.alive.test(child)) continue;
        if (!dst.alive.intersects(prob.blockers[child])) {
            if (prob.type[child] == 0) {
                dst.uncovered_unknowns++;
            } else {
                dst.unlocked_known++;
            }
        }
    }
    return true;
}

static double evaluate_state(const Problem &prob, const SearchState &st, int depth) {
    // Full clear of all remaining cards = GUARANTEED WIN!
    if (st.rem_known == 0 && prob.n_unknown == 0 && st.tray_size == 0) {
        return 100000.0 - 2.0 * depth;
    }

    uint8_t click_cnt[MAX_TYPES] = {0};
    uint8_t res_cnt[MAX_TYPES] = {0};
    uint8_t alive_cnt[MAX_TYPES] = {0};
    int num_clickable = 0;
    int num_clickable_main = 0;
    int max_type_seen = 0;

    for (int i = 0; i < prob.n_cards; ++i) {
        if (!st.alive.test(i)) continue;
        uint8_t t = prob.type[i];
        if (t == 0) continue;
        alive_cnt[t]++;
        if (t > max_type_seen) max_type_seen = t;
        if (!st.alive.intersects(prob.blockers[i])) {
            click_cnt[t]++;
            num_clickable++;
            if (prob.zone[i] == ZONE_MAIN) {
                num_clickable_main++;
            } else {
                res_cnt[t]++;
            }
        }
    }

    static const double TRAY_PEN[8] = {
        0.0, -5.0, -14.0, -32.0, -76.0, -175.0, -480.0, -100000.0
    };

    double score = 0.0;
    score += 235.0 * (double)st.triples_cleared;
    score += TRAY_PEN[st.tray_size];

    int singletons = 0;
    int pairs_in_tray = 0;
    int ready_triples = 0;
    int ready_pairs = 0;
    int res_type_diversity = 0;

    for (int t = 1; t < MAX_TYPES; ++t) {
        uint8_t tc = st.tray_cnt[t];
        uint8_t cc = click_cnt[t];
        uint8_t ac = alive_cnt[t];
        if (res_cnt[t] > 0) res_type_diversity++;
        if (tc == 0 && ac == 0) continue;

        if (tc == 2) {
            pairs_in_tray++;
            if (cc >= 1) {
                score += 62.0; // 3rd copy clickable RIGHT NOW!
                ready_triples++;
            } else if (ac >= 1) {
                score += 26.0; // 3rd copy visible 1 layer down
            } else if (prob.n_unknown == 0) {
                score -= 90.0; // impossible pair in full-info endgame
            } else {
                score -= 10.0;
            }
        } else if (tc == 1) {
            singletons++;
            if (cc >= 2) {
                score += 28.0;
                ready_triples++;
            } else if (ac >= 2) {
                score += 10.0;
            } else if (cc == 1) {
                score += 4.0;
            } else if (ac == 0) {
                score -= (prob.n_unknown == 0 ? 75.0 : 18.0);
            }
        } else {
            if (cc >= 3) ready_triples++;
            else if (cc == 2) ready_pairs++;
        }
    }

    score -= 22.0 * (double)singletons;
    if (pairs_in_tray >= 1 && st.tray_size <= 4) {
        score += 10.0 * (double)pairs_in_tray;
    }

    // Board mobility & future match richness
    score += 24.0 * (double)ready_triples;
    score += 8.0 * (double)ready_pairs;
    score += 2.2 * (double)num_clickable;
    score += 1.2 * (double)num_clickable_main;

    // Deep-stack peeling & fog-of-war hidden-card information gain
    score += 44.0 * (double)st.uncovered_unknowns;
    score += 24.0 * (double)st.unlocked_known;
    score += 22.0 * (double)st.depth_gain;

    // Dynamic Resource-Zone Conservation & Virtual Resource Bank Diversity Bonus
    double conserve = (prob.init_clear_known > 0 && st.rem_clear_known > 0)
        ? std::min(1.0, (double)st.rem_clear_known / 5.0 + 0.35)
        : 0.0;
    score -= conserve * (double)st.res_pen_accum;
    if (conserve > 0.0) {
        score += conserve * (8.0 * (double)res_type_diversity);
    }
    score += 20.0 * (double)st.buffer_used;

    // Dead-end penalty
    bool has_any_safe_click = false;
    if (st.tray_size < TRAY_CAP - 1) {
        has_any_safe_click = (num_clickable > 0);
    } else if (st.tray_size == TRAY_CAP - 1) {
        for (int t = 1; t <= max_type_seen; ++t) {
            if (st.tray_cnt[t] == 2 && click_cnt[t] >= 1) {
                has_any_safe_click = true;
                break;
            }
        }
    }
    if (!has_any_safe_click && st.rem_known > 0) {
        score -= 2500.0;
    }

    score += 4.0 * (double)(prob.n_known - st.rem_known);
    return score;
}

// =========================================================================
// Phase 1: Exact Clear-All DFS (for endgames / fully visible subgraphs)
// =========================================================================
struct ExactClearDfs {
    const Problem &prob;
    std::chrono::steady_clock::time_point deadline;
    int node_budget;
    int nodes;
    std::vector<int> cur_path;
    std::vector<int> win_path;
    std::unordered_map<uint64_t, uint8_t> dead_states;

    bool dfs(const SearchState &st) {
        if (st.rem_known == 0 && st.tray_size == 0) {
            win_path = cur_path;
            return true;
        }
        if (++nodes >= node_budget) return false;
        if ((nodes & 255) == 0 && std::chrono::steady_clock::now() >= deadline) {
            nodes = node_budget;
            return false;
        }
        if (dead_states.find(st.hash) != dead_states.end()) return false;

        struct Opt {
            int prio;
            int id;
        };
        Opt opts[MAX_CARDS];
        int n_opt = 0;

        for (int i = 0; i < prob.n_cards; ++i) {
            if (!is_clickable(prob, st, i)) continue;
            uint8_t t = prob.type[i];
            if (t == 0) continue;
            uint8_t tc = st.tray_cnt[t];
            if (tc < 2 && st.tray_size >= TRAY_CAP - 1) continue;

            int pr = 0;
            if (tc == 2) pr += 1000;
            else if (tc == 1) pr += 200;
            pr += (int)(prob.unlocks[i].size() * 25);
            pr += (int)(prob.depth_bonus[i] * 15.0f);
            if (prob.zone[i] == ZONE_MAIN) pr += 40;
            else if (prob.zone[i] == ZONE_BUFFER) pr += 25;
            else if (is_blind_zone(prob.zone[i])) pr -= 20;
            else pr -= 15;
            opts[n_opt++] = Opt{pr, i};
        }

        if (n_opt == 0) {
            if (dead_states.size() < 150000) dead_states[st.hash] = 1;
            return false;
        }

        std::sort(opts, opts + n_opt, [](const Opt &a, const Opt &b) { return a.prio > b.prio; });

        for (int k = 0; k < n_opt; ++k) {
            if (nodes >= node_budget) return false;
            SearchState nxt;
            if (!apply_click(prob, st, opts[k].id, nxt)) continue;
            cur_path.push_back(opts[k].id);
            if (dfs(nxt)) return true;
            cur_path.pop_back();
        }

        if (nodes < node_budget && dead_states.size() < 150000) {
            dead_states[st.hash] = 1;
        }
        return false;
    }
};

// =========================================================================
// Main Exported C API
// =========================================================================
EXPORT_API int solve_match3(
    int num_cards,
    const int *card_types,
    const int *card_zones,
    const float *card_depth_bonus,
    const int *blocker_offsets,
    const int *blocker_ids,
    int tray_len,
    const int *tray_types,
    int props_mask,
    int max_depth,
    int beam_width,
    int time_limit_ms,
    int *out_plan_cards,
    int *out_plan_len,
    float *out_score,
    int *out_can_clear_all
) {
    if (out_plan_len) *out_plan_len = 0;
    if (out_score) *out_score = -1e9f;
    if (out_can_clear_all) *out_can_clear_all = 0;

    if (num_cards <= 0) return ACT_DEAD_END;
    if (num_cards > MAX_CARDS) num_cards = MAX_CARDS;
    if (max_depth < 1) max_depth = 1;
    if (max_depth > MAX_PLAN) max_depth = MAX_PLAN;
    if (beam_width < 20) beam_width = 20;
    if (beam_width > 2000) beam_width = 2000;
    if (time_limit_ms < 5) time_limit_ms = 5;

    auto start_t = std::chrono::steady_clock::now();
    auto deadline = start_t + std::chrono::milliseconds(time_limit_ms);

    Problem prob{};
    prob.n_cards = num_cards;
    prob.n_known = 0;
    prob.n_unknown = 0;
    prob.init_clear_known = 0;
    std::memset(prob.total_type_count, 0, sizeof(prob.total_type_count));

    SearchState init{};
    std::memset(&init, 0, sizeof(init));
    init.alive.clear();
    init.hash = 0;

    for (int i = 0; i < num_cards; ++i) {
        int t = card_types[i];
        if (t < 0 || t >= MAX_TYPES) t = 0;
        prob.type[i] = (uint8_t)t;
        prob.zone[i] = (uint8_t)card_zones[i];
        prob.depth_bonus[i] = card_depth_bonus ? card_depth_bonus[i] : 0.0f;
        prob.blockers[i].clear();

        if (t > 0) {
            prob.n_known++;
            prob.total_type_count[t]++;
            if (prob.zone[i] == ZONE_MAIN) prob.init_clear_known++;
        } else {
            prob.n_unknown++;
        }

        init.alive.set(i);
        init.hash ^= ZOB.card_key[i];
    }
    init.rem_known = (uint8_t)prob.n_known;
    init.rem_clear_known = (uint8_t)prob.init_clear_known;

    if (blocker_offsets && blocker_ids) {
        for (int i = 0; i < num_cards; ++i) {
            int s = blocker_offsets[i];
            int e = blocker_offsets[i + 1];
            for (int k = s; k < e; ++k) {
                int b = blocker_ids[k];
                if (b >= 0 && b < num_cards && b != i) {
                    prob.blockers[i].set(b);
                    prob.unlocks[b].push_back(i);
                }
            }
        }
    }

    init.tray_size = 0;
    for (int i = 0; i < tray_len && i < TRAY_CAP; ++i) {
        int t = tray_types[i];
        if (t > 0 && t < MAX_TYPES) {
            init.tray_cnt[t]++;
            init.tray_size++;
        }
    }
    for (int t = 1; t < MAX_TYPES; ++t) {
        if (init.tray_cnt[t] > 0) {
            init.hash ^= ZOB.tray_key[t][init.tray_cnt[t]];
        }
    }

    if (init.tray_size >= TRAY_CAP) {
        return ACT_DEAD_END;
    }

    // Phase 1: Exact Clear-All DFS when board is small & fully visible
    if (prob.n_unknown == 0 && prob.n_known <= 48 && ((prob.n_known + init.tray_size) % 3 == 0)) {
        bool parity_ok = true;
        for (int t = 1; t < MAX_TYPES; ++t) {
            if ((prob.total_type_count[t] + init.tray_cnt[t]) % 3 != 0) {
                parity_ok = false;
                break;
            }
        }
        if (parity_ok) {
            ExactClearDfs edfs{
                prob,
                start_t + std::chrono::milliseconds(std::min(time_limit_ms / 2 + 5, 60)),
                45000,
                0,
                {},
                {},
                {}
            };
            if (edfs.dfs(init) && !edfs.win_path.empty()) {
                int plen = std::min((int)edfs.win_path.size(), MAX_PLAN);
                if (out_plan_cards) {
                    for (int i = 0; i < plen; ++i) out_plan_cards[i] = edfs.win_path[i];
                }
                if (out_plan_len) *out_plan_len = plen;
                if (out_score) *out_score = 100000.0f;
                if (out_can_clear_all) *out_can_clear_all = 1;
                return edfs.win_path[0];
            }
        }
    }

    // Phase 2: Wide Zobrist-Deduplicated Beam Search
    struct BeamNode {
        SearchState st;
        int parent_idx;
        int clicked_card;
        double eval;
    };

    std::vector<std::vector<BeamNode>> layers;
    layers.reserve(max_depth + 1);
    layers.push_back({BeamNode{init, -1, -1, evaluate_state(prob, init, 0)}});

    auto seen = std::make_unique<FlatHashSet>();
    std::vector<BeamNode> cands;
    cands.reserve(beam_width * 24);

    bool found_any_move = false;
    double best_eval = -1e18;
    int best_depth = 0;
    int best_idx = 0;

    int best_triples_in_horizon = 0;
    bool has_immediate_triple = false;

    for (int i = 0; i < prob.n_cards; ++i) {
        if (is_clickable(prob, init, i)) {
            uint8_t t = prob.type[i];
            if (t > 0 && init.tray_cnt[t] == 2) {
                has_immediate_triple = true;
                break;
            }
        }
    }

    for (int d = 0; d < max_depth; ++d) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        const auto &cur = layers[d];
        if (cur.empty()) break;

        cands.clear();
        seen->clear();

        for (int pi = 0; pi < (int)cur.size(); ++pi) {
            const SearchState &st = cur[pi].st;
            if (st.rem_known == 0) continue;

            for (int cid = 0; cid < prob.n_cards; ++cid) {
                if (!is_clickable(prob, st, cid)) continue;
                uint8_t t = prob.type[cid];
                if (t == 0) continue;

                SearchState nxt;
                if (!apply_click(prob, st, cid, nxt)) continue;
                if (!seen->insert(nxt.hash)) continue;

                double ev = evaluate_state(prob, nxt, d + 1);
                cands.push_back(BeamNode{nxt, pi, cid, ev});
                found_any_move = true;

                if (nxt.triples_cleared > best_triples_in_horizon) {
                    best_triples_in_horizon = nxt.triples_cleared;
                }
            }
        }

        if (cands.empty()) break;

        int keep = std::min((int)cands.size(), beam_width);
        if ((int)cands.size() > keep) {
            std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                [](const BeamNode &a, const BeamNode &b) { return a.eval > b.eval; });
            cands.resize(keep);
        }
        std::sort(cands.begin(), cands.end(),
            [](const BeamNode &a, const BeamNode &b) { return a.eval > b.eval; });

        layers.push_back(cands);

        const BeamNode &top = layers.back()[0];
        if (top.eval > best_eval || (d + 1 == max_depth && top.eval > best_eval - 5.0)) {
            best_eval = top.eval;
            best_depth = d + 1;
            best_idx = 0;
        }
        if (top.st.rem_known == 0 && prob.n_unknown == 0 && top.st.tray_size == 0) {
            best_eval = top.eval;
            best_depth = d + 1;
            best_idx = 0;
            if (out_can_clear_all) *out_can_clear_all = 1;
            break;
        }
    }

    std::vector<int> best_plan;
    if (found_any_move && best_depth > 0) {
        best_plan.reserve(best_depth);
        int cur_i = best_idx;
        for (int d = best_depth; d >= 1; --d) {
            best_plan.push_back(layers[d][cur_i].clicked_card);
            cur_i = layers[d][cur_i].parent_idx;
        }
        std::reverse(best_plan.begin(), best_plan.end());
    }

    // Phase 3: Strategic Power-Up Decision Logic
    bool can_move_out = (props_mask & PROP_MOVE_OUT) != 0;
    bool can_undo = (props_mask & PROP_UNDO) != 0;
    bool can_shuffle = (props_mask & PROP_SHUFFLE) != 0;

    if (init.tray_size >= TRAY_CAP - 1 && !has_immediate_triple) {
        if (can_move_out && init.tray_size >= 3) {
            if (out_score) *out_score = -200.0f;
            return ACT_PROP_MOVE_OUT;
        }
        if (can_shuffle && (prob.n_known + prob.n_unknown) >= 2) {
            if (out_score) *out_score = -250.0f;
            return ACT_PROP_SHUFFLE;
        }
        if (can_undo && init.tray_size >= 1) {
            if (out_score) *out_score = -300.0f;
            return ACT_PROP_UNDO;
        }
        return ACT_DEAD_END;
    }

    if (!found_any_move || best_plan.empty()) {
        if (can_move_out && init.tray_size >= 3) return ACT_PROP_MOVE_OUT;
        if (can_shuffle && (prob.n_known + prob.n_unknown) >= 2) return ACT_PROP_SHUFFLE;
        if (can_undo && init.tray_size >= 1) return ACT_PROP_UNDO;
        return ACT_DEAD_END;
    }

    if (init.tray_size == 5 && best_triples_in_horizon == 0) {
        if (!can_move_out && can_shuffle && (prob.n_known + prob.n_unknown) >= 4) {
            if (out_score) *out_score = -180.0f;
            return ACT_PROP_SHUFFLE;
        }
    }

    int plen = std::min((int)best_plan.size(), MAX_PLAN);
    if (out_plan_cards) {
        for (int i = 0; i < plen; ++i) out_plan_cards[i] = best_plan[i];
    }
    if (out_plan_len) *out_plan_len = plen;
    if (out_score) *out_score = (float)best_eval;
    return best_plan[0];
}
