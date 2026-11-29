// RL environment checks through the C ABI (docs/rl-training-plan.md Phase 1):
//   default: determinism (same seeds + actions on 1 vs N threads give the same world hashes and
//            rewards), mask consistency (a policy that only picks masked actions never has an
//            action rejected), and random-policy throughput.
//   --scripted N / --baseline N: win rate of the hand-scripted macro policy (src/rl/scripted.hpp),
//            which acts only through the action API, or of the built-in AI playing side 0.
// Options: --data DIR (default D2K_GAME_DATA_DIR), --map NAME, --difficulty D, --credits C, --house H,
//          --seed S and --envs N for the win-rate runs (evaluate.py's --seed/--envs give the same games).

#include "formats/io.hpp"
#include "rl/d2k_rl.h"
#include "rl/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace d2k;

struct Batch {
    d2k_spec spec{};
    std::vector<std::uint8_t> planes, masks, term, trunc, finalPlanes, entityMask, finalEntityMask;
    std::vector<float> scalars, rewards, info, finalScalars, entities, finalEntities;
    std::vector<std::int32_t> actions;
    d2k_buffers buf{};

    explicit Batch(const d2k_vec* v) {
        d2k_vec_spec(v, &spec);
        const std::size_t n = static_cast<std::size_t>(spec.num_envs);
        planes.resize(n * spec.planes * spec.obs_size * spec.obs_size);
        scalars.resize(n * spec.scalars);
        masks.resize(n * spec.mask_size);
        rewards.resize(n);
        term.resize(n);
        trunc.resize(n);
        info.resize(n * spec.info_size);
        actions.assign(n * spec.action_heads, 0);
        finalPlanes.resize(planes.size());
        finalScalars.resize(scalars.size());
        entities.resize(n * spec.max_entities * spec.entity_features);
        entityMask.resize(n * spec.max_entities);
        finalEntities.resize(entities.size());
        finalEntityMask.resize(entityMask.size());
        buf = {planes.data(), scalars.data(), masks.data(), rewards.data(), term.data(),
               trunc.data(), info.data(), finalPlanes.data(), finalScalars.data(), entities.data(),
               entityMask.data(), finalEntities.data(), finalEntityMask.data()};
    }
    const std::uint8_t* mask(int env) const { return masks.data() + static_cast<std::size_t>(env) * spec.mask_size; }
    const std::uint8_t* row(int env, int verb) const {
        return mask(env) + spec.verbs + verb * (spec.building_items + spec.unit_items + 2 * spec.cells + 2 * spec.max_entities);
    }
    std::int32_t* action(int env) { return actions.data() + static_cast<std::size_t>(env) * spec.action_heads; }
};

int pick(const std::uint8_t* m, int n, std::mt19937& rng) {
    int count = 0;
    for (int i = 0; i < n; ++i) count += m[i] != 0;
    if (count == 0) return 0;
    int k = static_cast<int>(rng() % static_cast<unsigned>(count));
    for (int i = 0; i < n; ++i)
        if (m[i] && k-- == 0) return i;
    return 0;
}

// Uniform over legal verbs, then uniform over each used head's legal entries.
void randomActions(Batch& b, std::vector<std::mt19937>& rngs) {
    const auto& s = b.spec;
    for (int e = 0; e < s.num_envs; ++e) {
        std::int32_t* a = b.action(e);
        a[0] = pick(b.mask(e), s.verbs, rngs[e]);
        const std::uint8_t* r = b.row(e, a[0]);
        a[1] = pick(r, s.building_items, rngs[e]);
        a[2] = pick(r + s.building_items, s.unit_items, rngs[e]);
        a[3] = pick(r + s.building_items + s.unit_items, s.cells, rngs[e]);
        a[4] = pick(r + s.building_items + s.unit_items + s.cells, s.cells, rngs[e]);
        const auto* target = r + s.building_items + s.unit_items + 2 * s.cells;
        a[5] = pick(target, s.max_entities, rngs[e]);
        const auto* select = target + s.max_entities;
        bool any = false;
        for (int j = 0; j < s.max_entities; ++j) {
            a[6 + j] = select[j] && (rngs[e]() & 1);
            any |= a[6 + j] != 0;
        }
        if (!any && std::any_of(select, select + s.max_entities, [](auto x) { return x != 0; }))
            a[6 + pick(select, s.max_entities, rngs[e])] = 1;
    }
}

struct Args {
    std::string data, map = "2PLAY10.MAP";
    int scripted = 0, baseline = 0, difficulty = 0, house = 0, envs = 24;
    std::uint32_t seed = 1;
    std::uint32_t credits = 5000;
    int scenario = 0, units = 10, opponent = 0, micro = 0;
    std::uint32_t maxTicks = 60000;
};

d2k_vec* create(const Args& a, int envs, int threads, const d2k_cfg& cfg) {
    d2k_vec* v = d2k_vec_create(a.data.c_str(), a.map.c_str(), envs, threads, &cfg);
    if (!v) {
        std::fprintf(stderr, "d2k_vec_create: %s\n", d2k_last_error());
        std::exit(1);
    }
    return v;
}

// ---------------------------------------------------------------------------------------
// Determinism + mask consistency.

struct RunResult {
    std::vector<std::uint64_t> hashes;
    double rewardSum = 0;
    int episodes = 0;
    double invalid = 0;
    int badFinal = 0;  // truncated episodes whose final observation is not at the time limit
};

RunResult runRandom(const Args& args, int envs, int threads, int steps) {
    d2k_cfg cfg;
    d2k_cfg_default(&cfg);
    cfg.max_ticks = 2400;  // short episodes so info (invalid-action counts) is reported
    cfg.difficulty = args.difficulty;
    cfg.scenario = args.scenario;
    cfg.battle_units = args.units;
    cfg.opponent = args.opponent;
    d2k_vec* v = create(args, envs, threads, cfg);
    Batch b(v);
    std::vector<std::mt19937> rngs;
    for (int e = 0; e < envs; ++e) rngs.emplace_back(1000u + static_cast<unsigned>(e));
    RunResult r;
    if (d2k_vec_reset(v, &b.buf) != 0) std::exit(1);
    for (int t = 0; t < steps; ++t) {
        randomActions(b, rngs);
        if (d2k_vec_step(v, b.actions.data(), &b.buf) != 0) {
            std::fprintf(stderr, "step: %s\n", d2k_last_error());
            std::exit(1);
        }
        for (int e = 0; e < envs; ++e) {
            r.rewardSum += b.rewards[e];
            if (b.term[e] || b.trunc[e]) {
                ++r.episodes;
                r.invalid += b.info[static_cast<std::size_t>(e) * b.spec.info_size + rl::info::kInvalidActions];
                // final_scalars holds the ended episode (tick at the limit), scalars the new one (tick 0).
                const std::size_t s = static_cast<std::size_t>(e) * b.spec.scalars + rl::scalar::kTick;
                if (b.trunc[e] && (b.finalScalars[s] < 1.0f || b.scalars[s] != 0.0f)) ++r.badFinal;
            }
        }
    }
    for (int e = 0; e < envs; ++e) r.hashes.push_back(d2k_vec_state_hash(v, e));
    d2k_vec_free(v);
    return r;
}

double throughput(const Args& args, int envs, int threads, int steps) {
    d2k_cfg cfg;
    d2k_cfg_default(&cfg);
    cfg.difficulty = args.difficulty;
    cfg.scenario = args.scenario;
    cfg.battle_units = args.units;
    cfg.opponent = args.opponent;
    cfg.max_ticks = args.maxTicks;
    d2k_vec* v = create(args, envs, threads, cfg);
    Batch b(v);
    std::vector<std::mt19937> rngs;
    for (int e = 0; e < envs; ++e) rngs.emplace_back(static_cast<unsigned>(e));
    d2k_vec_reset(v, &b.buf);
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < steps; ++t) {
        randomActions(b, rngs);
        d2k_vec_step(v, b.actions.data(), &b.buf);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    d2k_vec_free(v);
    return double(steps) * envs / s;
}

int winRate(const Args& args, int episodes, bool builtin) {
    d2k_cfg cfg;
    d2k_cfg_default(&cfg);
    cfg.difficulty = args.difficulty;
    cfg.credits = args.credits;
    cfg.house = args.house;
    cfg.builtin_agent = builtin;
    cfg.seed = args.seed;
    cfg.scenario = args.scenario;
    cfg.battle_units = args.units;
    cfg.opponent = args.opponent;
    cfg.max_ticks = args.maxTicks;
    const int envs = std::min(episodes, args.envs);
    d2k_vec* v = create(args, envs, 0, cfg);
    Batch b(v);
    d2k_scripted* policy = d2k_scripted_create(v);
    d2k_scripted_set_micro(policy, args.micro);
    d2k_vec_reset(v, &b.buf);
    // Every env slot plays the same number of episodes, all of which count (the first N episodes
    // to finish would over-represent short games, i.e. mostly wins).
    const int perSlot = (episodes + envs - 1) / envs;
    std::vector<int> played(static_cast<std::size_t>(envs), 0);
    int done = 0, won = 0, lost = 0, truncated = 0;
    double invalid = 0, ticks = 0, killed = 0, lostValue = 0, spice = 0;
    while (done < perSlot * envs) {
        if (!builtin) d2k_scripted_act(policy, &b.buf, b.actions.data());
        d2k_vec_step(v, b.actions.data(), &b.buf);
        for (int e = 0; e < envs; ++e) {
            if (!(b.term[e] || b.trunc[e]) || played[static_cast<std::size_t>(e)] >= perSlot) continue;
            ++played[static_cast<std::size_t>(e)];
            const float* in = b.info.data() + static_cast<std::size_t>(e) * b.spec.info_size;
            ++done;
            const float o = in[rl::info::kOutcome];
            won += o > 0;
            lost += o < 0;
            truncated += o == 0;
            invalid += in[rl::info::kInvalidActions];
            ticks += in[rl::info::kTicks];
            killed += in[rl::info::kValueKilled];
            lostValue += in[rl::info::kValueLost];
            spice += in[rl::info::kSpiceHarvested];
        }
    }
    d2k_scripted_free(policy);
    d2k_vec_free(v);
    std::printf("%s vs AI %s on %s (agent credits %u): won %d, lost %d, truncated %d of %d (win rate %.0f %%)\n",
                builtin ? "built-in AI baseline" : "scripted policy",
                args.difficulty == 0 ? "Easy" : args.difficulty == 1 ? "Normal" : "Hard", args.map.c_str(), args.credits, won,
                lost, truncated, done, 100.0 * won / done);
    std::printf("  per episode: %.0f ticks, spice %.0f, value killed %.0f, value lost %.0f, invalid actions %.1f\n",
                ticks / done, spice / done, killed / done, lostValue / done, invalid / done);
    return won;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
#ifdef D2K_GAME_DATA_DIR
    args.data = D2K_GAME_DATA_DIR;
#endif
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--data") args.data = v;
        else if (k == "--map") args.map = v;
        else if (k == "--scripted") args.scripted = std::atoi(v);
        else if (k == "--baseline") args.baseline = std::atoi(v);
        else if (k == "--difficulty") args.difficulty = std::atoi(v);
        else if (k == "--credits") args.credits = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        else if (k == "--house") args.house = std::atoi(v);
        else if (k == "--seed") args.seed = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        else if (k == "--envs") args.envs = std::atoi(v);
        else if (k == "--scenario") args.scenario = std::atoi(v);
        else if (k == "--units") args.units = std::atoi(v);
        else if (k == "--opponent") args.opponent = std::atoi(v);
        else if (k == "--max-ticks") args.maxTicks = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        else if (k == "--micro") {
            if (std::strcmp(v, "attackmove") == 0) args.micro = 0;
            else if (std::strcmp(v, "focus") == 0) args.micro = 1;
            else { std::fprintf(stderr, "invalid --micro: %s\n", v); return 1; }
        }
    }
    if (args.data.empty() || formats::findFileNoCase(args.data + "/bin", "Templates.bin").empty()) {
        std::printf("(game data not found: rl_env_test skipped)\n");
        return 0;
    }
    if (args.scripted > 0 || args.baseline > 0) {
        if (args.baseline > 0) winRate(args, args.baseline, true);
        if (args.scripted > 0) winRate(args, args.scripted, false);
        return 0;
    }

    int failures = 0;
    const RunResult one = runRandom(args, 12, 1, 600);
    const RunResult many = runRandom(args, 12, 12, 600);
    if (one.hashes != many.hashes || one.rewardSum != many.rewardSum) {
        std::printf("FAIL determinism: 1 thread vs 12 threads differ (reward %.6f vs %.6f)\n", one.rewardSum,
                    many.rewardSum);
        ++failures;
    } else {
        std::printf("determinism: 12 envs x 600 steps identical on 1 and 12 threads (%d episodes, reward sum %.4f)\n",
                    one.episodes, one.rewardSum);
    }
    if (one.episodes == 0 || one.invalid != 0) {
        std::printf("FAIL masks: %d episodes, %.0f masked actions rejected\n", one.episodes, one.invalid);
        ++failures;
    } else {
        std::printf("masks: every masked random action accepted (%d episodes)\n", one.episodes);
    }
    if (one.badFinal != 0) {
        std::printf("FAIL final observations: %d truncated episodes without their last observation\n", one.badFinal);
        ++failures;
    } else {
        std::printf("final observations: every truncated episode's last observation kept\n");
    }
    Args battle = args;
    battle.scenario = 1;
    battle.maxTicks = 3000;
    const RunResult battleOne = runRandom(battle, 12, 1, 600);
    const RunResult battleMany = runRandom(battle, 12, 12, 600);
    if (battleOne.hashes != battleMany.hashes || battleOne.rewardSum != battleMany.rewardSum ||
        battleOne.episodes == 0 || battleOne.invalid != 0 || battleOne.badFinal != 0) {
        std::printf("FAIL tank battle determinism or masks: %d episodes, %.0f rejected, %d bad final\n",
                    battleOne.episodes, battleOne.invalid, battleOne.badFinal);
        ++failures;
    } else {
        std::printf("tank battle: deterministic on 1 and 12 threads, no rejected actions (%d episodes)\n",
                    battleOne.episodes);
    }
    std::printf("tank battle throughput (random policy, 64 envs, 12 threads): %.0f steps/s\n",
                throughput(battle, 64, 12, 300));
    std::printf("throughput (random policy, 64 envs, 12 threads): %.0f steps/s\n", throughput(args, 64, 12, 1500));
    if (failures) return 1;
    std::printf("all rl env tests passed\n");
    return 0;
}
