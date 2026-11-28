// d2k_bench: headless skirmish throughput benchmark (docs/rl-training-plan.md, Phase 0).
// Built-in AI on both sides of a 1v1 skirmish, ticked to the end on a thread pool. Reports
// ticks/s, game lengths and outcomes, snapshot (saveWorldState/loadWorldState) cost and size,
// peak RSS, and checks that a repeated seed ends in the same state hash on another thread.

#include "game/savegame.hpp"
#include "rl/sim_data.hpp"

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace d2k;
using Clock = std::chrono::steady_clock;

struct Options {
    std::string data, map = "2PLAY10.MAP";
    int games = 24, threads = 0, difficulty = 1, house = 0, repeat = 1;
    std::uint32_t seed = 1, maxTicks = 60000, snapshotTick = 6000;
    std::uint32_t credits = 5000;  // side 0 (the skirmish "human"); the AI side gets 7000/10500/14000
};

struct GameResult {
    std::uint32_t seed = 0;
    std::uint32_t ticks = 0;
    int winner = -1;  // side 0 / 1, -1 = timeout, -2 = draw (nobody left)
    double constructMs = 0, tickSeconds = 0;
    int peakUnits = 0, peakBuildings = 0;
    std::size_t snapshotBytes = 0;
    double saveUs = 0, loadUs = 0;
    bool snapshotOk = true;
    std::uint64_t hash = 0;
    std::string error;
};

double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

int liveCount(const game::Side& s, bool units) {
    int n = 0;
    for (int i = units ? s.firstUnit : s.firstBuilding; i != -1; i = s.nextObject(i)) ++n;
    return n;
}

std::unique_ptr<game::World> makeWorld(const rl::SimRules& R, const rl::SimMap& M, const Options& o, std::uint32_t seed) {
    game::SkirmishSetup setup;
    setup.techPos = &R.techPos;
    setup.playerHouse = o.house;
    setup.aiPlayers = 1;
    setup.difficulty = o.difficulty;
    setup.startingCredits = o.credits;
    setup.seed = seed;
    auto w = std::make_unique<game::World>(M.map, M.mission, M.tileAtr, R.tileData, R.rules(), setup);
    w->setAiEnabled(0, true);  // the built-in AI plays the "human" side too
    return w;
}

GameResult runGame(const rl::SimRules& R, const rl::SimMap& M, const Options& o, std::uint32_t seed) {
    GameResult r;
    r.seed = seed;
    try {
        auto t0 = Clock::now();
        auto w = makeWorld(R, M, o, seed);
        r.constructMs = msSince(t0);
        t0 = Clock::now();
        auto ended = [&] { return w->gameOver() || w->gameEndState() != game::GameEnd::None; };
        while (!ended() && w->gameTicks() < o.maxTicks) {
            w->tick();
            w->clearMessages();
            const std::uint32_t t = w->gameTicks();
            if ((t & 255) == 0) {
                int u = 0, b = 0;
                for (int s = 0; s < 2; ++s) {
                    u += liveCount(w->sides()[s], true);
                    b += liveCount(w->sides()[s], false);
                }
                r.peakUnits = std::max(r.peakUnits, u);
                r.peakBuildings = std::max(r.peakBuildings, b);
            }
            if (t == o.snapshotTick) {
                const auto ts = Clock::now();
                const auto bytes = game::saveWorldState(*w);
                r.saveUs = msSince(ts) * 1000;
                r.snapshotBytes = bytes.size();
                auto copy = makeWorld(R, M, o, seed);
                const auto tl = Clock::now();
                game::loadWorldState(*copy, bytes);
                r.loadUs = msSince(tl) * 1000;
                r.snapshotOk = game::worldStateHash(*copy) == game::fnv1a64(bytes);
            }
        }
        r.tickSeconds = msSince(t0) / 1000;
        r.ticks = w->gameTicks();
        if (ended()) {
            const bool a = w->unitsExist(0) || w->buildingsExist(0), b = w->unitsExist(1) || w->buildingsExist(1);
            r.winner = a && !b ? 0 : b && !a ? 1 : -2;
        }
        r.hash = game::worldStateHash(*w);
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

void usage() {
    std::fprintf(stderr,
                 "usage: d2k_bench --data DIR [--map 2PLAY10.MAP] [--games 24] [--threads N] [--repeat 1]\n"
                 "                 [--seed 1] [--difficulty 0..2] [--house 0..2] [--credits 5000]\n"
                 "                 [--max-ticks 60000] [--snapshot-tick 6000]\n");
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) return false;
        const char* v = argv[++i];
        if (a == "--data") o.data = v;
        else if (a == "--map") o.map = v;
        else if (a == "--games") o.games = std::atoi(v);
        else if (a == "--threads") o.threads = std::atoi(v);
        else if (a == "--repeat") o.repeat = std::max(1, std::atoi(v));
        else if (a == "--seed") o.seed = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        else if (a == "--difficulty") o.difficulty = std::clamp(std::atoi(v), 0, 2);
        else if (a == "--house") o.house = std::clamp(std::atoi(v), 0, 2);
        else if (a == "--credits") o.credits = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        else if (a == "--max-ticks") o.maxTicks = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        else if (a == "--snapshot-tick") o.snapshotTick = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        else return false;
    }
    return !o.data.empty() && o.games > 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) {
        usage();
        return 2;
    }
    if (o.threads <= 0) o.threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    std::unique_ptr<rl::SimRules> rules;
    rl::SimMap map;
    try {
        const auto t0 = Clock::now();
        rules = rl::loadSimRules(o.data);
        map = rl::loadSimMap(*rules, o.map);
        std::printf("data loaded in %.1f ms; map %s %dx%d, tileset %s / %s\n", msSince(t0), o.map.c_str(), map.map.width,
                    map.map.height, map.mission.tileset.c_str(), map.mission.tileAttributes.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "d2k_bench: %s\n", e.what());
        return 1;
    }

    // Each seed `repeat` times; repeats are interleaved so they usually land on other threads.
    std::vector<std::uint32_t> seeds;
    for (int k = 0; k < o.repeat; ++k)
        for (int g = 0; g < o.games; ++g) seeds.push_back(o.seed + static_cast<std::uint32_t>(g));
    std::vector<GameResult> results(seeds.size());
    std::atomic<std::size_t> next{0};
    const auto t0 = Clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < o.threads; ++t)
        pool.emplace_back([&] {
            for (std::size_t i; (i = next.fetch_add(1)) < seeds.size();) results[i] = runGame(*rules, map, o, seeds[i]);
        });
    for (auto& th : pool) th.join();
    const double wall = msSince(t0) / 1000;

    std::uint64_t totalTicks = 0;
    double cpuTickSeconds = 0;
    int wins[2] = {0, 0}, timeouts = 0, draws = 0, errors = 0, snapshotBad = 0;
    std::map<std::uint32_t, std::uint64_t> hashBySeed;
    int hashMismatch = 0;
    std::printf("%6s %8s %7s %9s %8s %6s %6s %9s %8s %8s\n", "seed", "ticks", "winner", "ticks/s", "ctor_ms", "units",
                "bldgs", "snap_KB", "save_us", "load_us");
    for (const auto& r : results) {
        if (!r.error.empty()) {
            ++errors;
            std::printf("%6u ERROR %s\n", r.seed, r.error.c_str());
            continue;
        }
        totalTicks += r.ticks;
        cpuTickSeconds += r.tickSeconds;
        if (r.winner >= 0) ++wins[r.winner];
        else if (r.winner == -1) ++timeouts;
        else ++draws;
        if (!r.snapshotOk) ++snapshotBad;
        auto [it, fresh] = hashBySeed.emplace(r.seed, r.hash);
        if (!fresh && it->second != r.hash) ++hashMismatch;
        std::printf("%6u %8u %7s %9.0f %8.2f %6d %6d %9.1f %8.0f %8.0f\n", r.seed, r.ticks,
                    r.winner == 0 ? "side0" : r.winner == 1 ? "side1" : r.winner == -1 ? "timeout" : "draw",
                    r.tickSeconds > 0 ? r.ticks / r.tickSeconds : 0.0, r.constructMs, r.peakUnits, r.peakBuildings,
                    r.snapshotBytes / 1024.0, r.saveUs, r.loadUs);
    }
#ifdef _WIN32
    const double rssMb = 0;  // (not measured on Windows)
#else
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    const double rssMb = ru.ru_maxrss / (1024.0 * 1024.0);  // bytes on macOS
#else
    const double rssMb = ru.ru_maxrss / 1024.0;  // KiB on Linux
#endif
#endif
    const std::size_t done = results.size() - static_cast<std::size_t>(errors);
    std::printf("\ngames %zu (threads %d), wall %.2f s\n", results.size(), o.threads, wall);
    std::printf("outcomes: side0 %d, side1 %d, timeout %d, draw %d, errors %d\n", wins[0], wins[1], timeouts, draws, errors);
    std::printf("ticks: total %llu, mean/game %.0f\n", static_cast<unsigned long long>(totalTicks),
                done ? double(totalTicks) / double(done) : 0.0);
    std::printf("throughput: %.0f ticks/s aggregate, %.0f ticks/s per busy thread\n", totalTicks / wall,
                cpuTickSeconds > 0 ? totalTicks / cpuTickSeconds : 0.0);
    std::printf("snapshot round trips failed: %d; repeated-seed hash mismatches: %d\n", snapshotBad, hashMismatch);
    std::printf("peak RSS %.1f MB\n", rssMb);
    return errors || snapshotBad || hashMismatch ? 1 : 0;
}
