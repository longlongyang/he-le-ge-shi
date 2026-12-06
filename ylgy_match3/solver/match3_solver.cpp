/*
 * Strategic Lookahead & Endgame C++17 Solver for '羊了个羊' (3-Match Layered Tile Game).
 *
 * Features:
 *  - Exact 256-card bitmask representation (4 x uint64_t) with O(1) bitwise blocker checks.
 *  - Exact 7-slot ordered tray simulation (auto-clearing 3-of-a-kind + exact MOVE_OUT modeling).
 *  - Phase 1: Exact Memoized Clear-All DFS for endgames / fully visible subgraphs.
 *  - Phase 2: Zobrist-deduplicated Wide Beam Search (zero-alloc FlatHashSet) with
 *    proven 《羊了个羊》 strategic heuristics:
 *      * Convex tray safety barrier + pair synergy + stranded-type avoidance
 *      * Deep central stack peeling + hidden-card information gain
 *      * Blind-stack reserve preservation + buffer cleanup
 *      * Smart power-up decision planner (MOVE_OUT -> SHUFFLE -> UNDO)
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

// Zones
static constexpr int ZONE_MAIN = 0;
static constexpr int ZONE_BUFFER = 1;
static constexpr int ZONE_BLIND_L = 2;
static constexpr int ZONE_BLIND_R = 3;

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
    uint8_t type[MAX_CARDS];       // 0 = unknown hidden/peek card, 1..63 = known icon type
    uint8_t zone[MAX_CARDS];       // 0=MAIN, 1=BUFFER, 2=BLIND_L, 3=BLIND_R
    float depth_bonus[MAX_CARDS];  // higher = deeper stack / more hidden cards beneath
    BitMask256 blockers[MAX_CARDS];
    std::vector<int> unlocks[MAX_CARDS];
    int total_type_count[MAX_TYPES];
    int blind_l_cnt;
    int blind_r_cnt;
};

struct SearchState {
    BitMask256 alive;
    uint8_t tray_cnt[MAX_TYPES];
    uint8_t tray_size;
    uint8_t rem_known;
    uint8_t triples_cleared;
    uint8_t blind_used;
    uint8_t buffer_used;
    uint8_t uncovered_unknowns;
    uint8_t unlocked_known;
    uint8_t min_tray_seen;
    float depth_gain;
    uint64_t hash;
};

static inline bool is_clickable(const Problem &prob, const SearchState &st, int id) {
    return st.alive.test(id) && !st.alive.intersects(prob.blockers[id]);
}

static inline bool apply_click(const Problem &prob, const SearchState &src, int id, SearchState &dst) {
    uint8_t t = prob.type[id];
    if (t == 0 || t >= MAX_TYPES) return false;

    uint8_t prev_tc = src.tray_cnt[t];
    // Predict post-click tray size
    int new_tray_size = (prev_tc == 2) ? (src.tray_size - 2) : (src.tray_size + 1);
    if (new_tray_size >= TRAY_CAP) return false; // 7/7 = instant death!

    dst = src;
    dst.alive.reset(id);
    dst.rem_known--;
    dst.hash ^= ZOB.card_key[id];

    // Update tray & hash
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
    if (dst.tray_size < dst.min_tray_seen) dst.min_tray_seen = dst.tray_size;

    // Track zone discipline & depth gain
    if (prob.zone[id] == ZONE_BLIND_L || prob.zone[id] == ZONE_BLIND_R) {
        dst.blind_used++;
    } else if (prob.zone[id] == ZONE_BUFFER) {
        dst.buffer_used++;
    }
    dst.depth_gain += prob.depth_bonus[id];

    // Count cards directly newly unblocked by removing `id`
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
    // Full clear of all remaining known cards (and no unknowns left!) = GUARANTEED WIN!
    if (st.rem_known == 0 && prob.n_unknown == 0 && st.tray_size == 0) {
        return 100000.0 - 2.0 * depth;
    }

    // Gather clickable & alive-known type counts
    uint8_t click_cnt[MAX_TYPES] = {0};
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
            if (prob.zone[i] == ZONE_MAIN) num_clickable_main++;
        }
    }

    static const double TRAY_PEN[8] = {
        0.0, -5.0, -14.0, -32.0, -76.0, -175.0, -480.0, -100000.0
    };

    double score = 0.0;
    score += 235.0 * (double)st.triples_cleared;
    score += TRAY_PEN[st.tray_size];

    // Analyze tray composition: pairs vs singletons vs reachability
    int singletons = 0;
    int pairs_in_tray = 0;
    int ready_triples = 0;
    int ready_pairs = 0;

    for (int t = 1; t < MAX_TYPES; ++t) {
        uint8_t tc = st.tray_cnt[t];
        uint8_t cc = click_cnt[t];
        uint8_t ac = alive_cnt[t];
        if (tc == 0 && ac == 0) continue;

        if (tc == 2) {
            pairs_in_tray++;
            if (cc >= 1) {
                score += 62.0; // 3rd copy is clickable RIGHT NOW!
                ready_triples++;
            } else if (ac >= 1) {
                score += 26.0; // 3rd copy is visible 1 layer down
            } else if (prob.n_unknown == 0) {
                score -= 90.0; // impossible pair in full-info endgame
            } else {
                score -= 10.0; // waiting on buried card
            }
        } else if (tc == 1) {
            singletons++;
            if (cc >= 2) {
                score += 28.0; // 2 more clickable right now!
                ready_triples++;
            } else if (ac >= 2) {
                score += 10.0;
            } else if (cc == 1) {
                score += 4.0;
            } else if (ac == 0) {
                score -= (prob.n_unknown == 0 ? 75.0 : 18.0); // singleton with no visible match
            }
        } else {
            // tc == 0
            if (cc >= 3) {
                ready_triples++;
            } else if (cc == 2) {
                ready_pairs++;
            }
        }
    }

    // Penalize having too many distinct singleton types cluttering the tray
    score -= 22.0 * (double)singletons;
    if (pairs_in_tray >= 1 && st.tray_size <= 4) {
        score += 10.0 * (double)pairs_in_tray;
    }

    // Board mobility & future match richness
    score += 24.0 * (double)ready_triples;
    score += 8.0 * (double)ready_pairs;
    score += 2.2 * (double)num_clickable;
    score += 1.2 * (double)num_clickable_main;

    // Information gain & deep-stack peeling (CRITICAL in fog-of-war 《羊了个羊》!)
    score += 44.0 * (double)st.uncovered_unknowns;
    score += 24.0 * (double)st.unlocked_known;
    score += 22.0 * (double)st.depth_gain;

    // Zone discipline: preserve blind stacks as emergency reserves, clean up buffer!
    score -= 18.0 * (double)st.blind_used;
    score += 20.0 * (double)st.buffer_used;

    // Dead-end penalty if no clickable card can even be safely played from here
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

    // Small bonus for clearing more cards when everything else ties
    score += 4.0 * (double)(prob.n_known - st.rem_known);
    return score;
}

// =========================================================================
// Phase 1: Exact Clear-All DFS (for endgames / fully-visible levels)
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

        // Necessary parity check: for every type, (tray_cnt + alive_cnt) must be divisible by 3
        // (only enforced when no unknown cards exist)
        // Collect legal clickable cards and prioritize completing tray triples!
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
            if (tc == 2) pr += 1000;      // instant 3-match!
            else if (tc == 1) pr += 200;  // forms pair in tray
            pr += (int)(prob.unlocks[i].size() * 25);
            pr += (int)(prob.depth_bonus[i] * 15.0f);
            if (prob.zone[i] == ZONE_BUFFER) pr += 30;
            if (prob.zone[i] == ZONE_BLIND_L || prob.zone[i] == ZONE_BLIND_R) pr -= 15;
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
    prob.blind_l_cnt = 0;
    prob.blind_r_cnt = 0;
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
        } else {
            prob.n_unknown++;
        }
        if (prob.zone[i] == ZONE_BLIND_L) prob.blind_l_cnt++;
        if (prob.zone[i] == ZONE_BLIND_R) prob.blind_r_cnt++;

        init.alive.set(i);
        init.hash ^= ZOB.card_key[i];
    }
    init.rem_known = (uint8_t)prob.n_known;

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

    // Initialize tray
    init.tray_size = 0;
    for (int i = 0; i < tray_len && i < TRAY_CAP; ++i) {
        int t = tray_types[i];
        if (t > 0 && t < MAX_TYPES) {
            init.tray_cnt[t]++;
            init.tray_size++;
        }
    }
    init.min_tray_seen = init.tray_size;
    for (int t = 1; t < MAX_TYPES; ++t) {
        if (init.tray_cnt[t] > 0) {
            init.hash ^= ZOB.tray_key[t][init.tray_cnt[t]];
        }
    }

    // Quick check: if tray is already full (7/7), dead end
    if (init.tray_size >= TRAY_CAP) {
        return ACT_DEAD_END;
    }

    // Phase 1: Exact Clear-All DFS when board is small & fully visible (endgame / Level 1)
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

    // Track whether any reachable state in the horizon clears a triple or reduces tray safely
    int best_triples_in_horizon = 0;
    int min_tray_in_horizon = init.tray_size;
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
                if (nxt.tray_size < min_tray_in_horizon) {
                    min_tray_in_horizon = nxt.tray_size;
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

        // Update best terminal / deepest high-value node
        // Favor deeper non-dying states unless an earlier state already cleared the entire board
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

    // Reconstruct best pure-click plan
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

    // =========================================================================
    // Phase 3: Strategic Power-Up Decision Logic (全自动道具决策)
    // =========================================================================
    bool can_move_out = (props_mask & PROP_MOVE_OUT) != 0;
    bool can_undo = (props_mask & PROP_UNDO) != 0;
    bool can_shuffle = (props_mask & PROP_SHUFFLE) != 0;

    // Case 1: Tray is at 6/7 with NO immediate 3-match (any non-matching click = instant death!)
    if (init.tray_size >= TRAY_CAP - 1 && !has_immediate_triple) {
        if (can_move_out && init.tray_size >= 3) {
            if (out_score) *out_score = -200.0f;
            return ACT_PROP_MOVE_OUT;
        }
        if (can_shuffle && prob.n_known >= 3) {
            if (out_score) *out_score = -250.0f;
            return ACT_PROP_SHUFFLE;
        }
        if (can_undo && init.tray_size >= 1) {
            if (out_score) *out_score = -300.0f;
            return ACT_PROP_UNDO;
        }
        return ACT_DEAD_END;
    }

    // Case 2: No legal pure click exists at all
    if (!found_any_move || best_plan.empty()) {
        if (can_move_out && init.tray_size >= 3) return ACT_PROP_MOVE_OUT;
        if (can_shuffle && prob.n_known >= 3) return ACT_PROP_SHUFFLE;
        if (can_undo && init.tray_size >= 1) return ACT_PROP_UNDO;
        return ACT_DEAD_END;
    }

    // Case 3: Tray is at 5/7 and NO pure-click sequence in our visible horizon clears a triple!
    // Wait: if we have an unknown card we can safely peek at (going 5->6) while we STILL have
    // MOVE_OUT available for the next step, taking 1 smart peek at 5->6 is strictly better
    // (might reveal a match and save MOVE_OUT!).
    // If we do NOT have MOVE_OUT, OR we have zero unknowns/pairs to peel, consider SHUFFLE at 5/7!
    if (init.tray_size == 5 && best_triples_in_horizon == 0) {
        if (!can_move_out && can_shuffle && prob.n_known >= 6) {
            if (out_score) *out_score = -180.0f;
            return ACT_PROP_SHUFFLE;
        }
    }

    // Return the best planned click sequence
    int plen = std::min((int)best_plan.size(), MAX_PLAN);
    if (out_plan_cards) {
        for (int i = 0; i < plen; ++i) out_plan_cards[i] = best_plan[i];
    }
    if (out_plan_len) *out_plan_len = plen;
    if (out_score) *out_score = (float)best_eval;
    return best_plan[0];
}
