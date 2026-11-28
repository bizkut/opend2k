#include "rl/scripted.hpp"

#include <algorithm>

namespace d2k::rl {

ScriptedPolicy::ScriptedPolicy(const VecEnv& env)
    : T_(env.rules().templates.bin), envs_(env.numEnvs()), grid_(env.config().grid), cells_(env.cells()),
      obsSize_(env.config().obsSize), mapW_(env.map().map.width), mapH_(env.map().map.height), maskSize_(env.maskSize()),
      lastSent_(static_cast<std::size_t>(envs_), std::vector<int>(static_cast<std::size_t>(cells_), -1000)),
      step_(static_cast<std::size_t>(envs_), 0) {}

void ScriptedPolicy::act(const Buffers& obs, std::int32_t* actions) {
    for (int e = 0; e < envs_; ++e) actOne(obs, e, actions + static_cast<std::size_t>(e) * kActionHeads);
}

void ScriptedPolicy::actOne(const Buffers& obs, int e, std::int32_t* a) {
    const int G = grid_, C = cells_, S = obsSize_;
    const int A = kBuildingItems + kUnitItems + 2 * C;
    const std::size_t plane = static_cast<std::size_t>(S) * S;
    const std::uint8_t* vm = obs.masks + static_cast<std::size_t>(e) * maskSize_;
    const float* sc = obs.scalars + static_cast<std::size_t>(e) * kScalars;
    const std::uint8_t* planes = obs.planes + static_cast<std::size_t>(e) * kPlanes * plane;
    auto row = [&](int verb) { return vm + kVerbs + static_cast<std::size_t>(verb) * A; };
    auto src = [&](int verb) { return row(verb) + kBuildingItems + kUnitItems; };
    auto dst = [&](int verb) { return src(verb) + C; };

    if (sc[scalar::kTick] == 0.0f) {  // first decision of an episode
        step_[static_cast<std::size_t>(e)] = 0;
        std::fill(lastSent_[static_cast<std::size_t>(e)].begin(), lastSent_[static_cast<std::size_t>(e)].end(), -1000);
    }
    const int step = step_[static_cast<std::size_t>(e)]++;
    std::fill(a, a + kActionHeads, 0);

    auto cellCentre = [&](int c, double& x, double& y) {
        x = ((c % G) + 0.5) * mapW_ / G;
        y = ((c / G) + 0.5) * mapH_ / G;
    };
    double bx = mapW_ / 2.0, by = mapH_ / 2.0;
    {
        const std::uint8_t* p = planes + kPlaneOwnBuildingHealth * plane;
        double sx = 0, sy = 0;
        int n = 0;
        for (int y = 0; y < mapH_; ++y)
            for (int x = 0; x < mapW_; ++x)
                if (p[static_cast<std::size_t>(y) * S + x]) sx += x, sy += y, ++n;
        if (n) bx = sx / n, by = sy / n;
    }
    auto nearest = [&](const std::uint8_t* m, double tx, double ty) {
        int best = -1;
        double bd = 1e18;
        for (int c = 0; c < C; ++c) {
            if (!m[c]) continue;
            double x, y;
            cellCentre(c, x, y);
            const double d = (x - tx) * (x - tx) + (y - ty) * (y - ty);
            if (d < bd) bd = d, best = c;
        }
        return best;
    };
    auto groupCount = [&](int beh) {
        int n = 0;
        for (int t = 0; t < T_.buildingCount; ++t)
            if (T_.buildings[t].specialBehavior == beh)
                n = std::max(n, int(sc[scalar::kBuildingsPerGroup + T_.buildings[t].buildingGroup] * 10 + 0.5f));
        return n;
    };

    if (vm[kDeployMcv]) {
        a[0] = kDeployMcv;
        a[3] = nearest(src(kDeployMcv), bx, by);
        return;
    }
    if (vm[kPlaceBuilding]) {
        a[0] = kPlaceBuilding;
        a[4] = nearest(dst(kPlaceBuilding), bx, by);
        return;
    }
    if (vm[kBuildBuilding]) {
        const std::uint8_t* m = row(kBuildBuilding);
        const float power = sc[scalar::kPowerPercent] * 200.0f;
        const bool storageFull = sc[scalar::kSpice] > 0.8f * sc[scalar::kStorage];
        auto choose = [&](auto pred) {
            for (int t = 0; t < kBuildingItems; ++t)
                if (m[t] && pred(T_.buildings[t])) return t;
            return -1;
        };
        using BT = formats::BuildingTemplate;
        int t = -1;
        if (sc[scalar::kPowerDemand] > 0 && power < 130) t = choose([](const BT& x) { return x.powerConsumption < 0; });
        if (t < 0 && groupCount(4) < 2) t = choose([](const BT& x) { return x.specialBehavior == 4; });
        if (t < 0 && groupCount(7) < 1) t = choose([](const BT& x) { return x.specialBehavior == 7; });
        if (t < 0 && groupCount(8) < 1) t = choose([](const BT& x) { return x.specialBehavior == 8; });
        if (t < 0 && storageFull) t = choose([](const BT& x) { return x.specialBehavior == 5; });
        if (t < 0 && groupCount(4) < 3 && sc[scalar::kCredits] > 0.3f)
            t = choose([](const BT& x) { return x.specialBehavior == 4; });
        if (t >= 0) {
            a[0] = kBuildBuilding;
            a[1] = t;
            return;
        }
    }
    if (vm[kBuildUnit]) {
        const std::uint8_t* m = row(kBuildUnit) + kBuildingItems;
        int best = -1;
        for (int t = 0; t < kUnitItems; ++t) {
            if (!m[t]) continue;
            const auto& u = T_.units[t];
            if (u.primaryWeapon < 0 || u.specialBehavior != 0) continue;
            if (best < 0 || u.cost > T_.units[best].cost) best = t;
        }
        if (best >= 0) {
            a[0] = kBuildUnit;
            a[2] = best;
            return;
        }
    }
    if (vm[kRepair] && (step & 7) == 0) {
        a[0] = kRepair;
        a[3] = nearest(src(kRepair), bx, by);
        return;
    }
    int armed = 0;
    for (int t = 0; t < T_.unitCount; ++t)
        if (T_.units[t].primaryWeapon >= 0 && T_.units[t].specialBehavior == 0)
            armed += int(sc[scalar::kUnitsPerType + t] * 10 + 0.5f);
    if (vm[kSquadAttackMove] && armed >= 10) {
        const std::uint8_t* m = src(kSquadAttackMove);
        auto& sent = lastSent_[static_cast<std::size_t>(e)];
        const std::uint8_t* eb = planes + kPlaneEnemyBuildingHealth * plane;
        for (int c = 0; c < C; ++c) {
            if (!m[c] || step - sent[static_cast<std::size_t>(c)] < 40) continue;
            double sx, sy;
            cellCentre(c, sx, sy);
            double tx = mapW_ - 1 - bx, ty = mapH_ - 1 - by;  // the mirror of the own base
            double bd = 1e18;
            for (int y = 0; y < mapH_; ++y)
                for (int x = 0; x < mapW_; ++x)
                    if (eb[static_cast<std::size_t>(y) * S + x]) {
                        const double d = (x - sx) * (x - sx) + (y - sy) * (y - sy);
                        if (d < bd) bd = d, tx = x, ty = y;
                    }
            sent[static_cast<std::size_t>(c)] = step;
            a[0] = kSquadAttackMove;
            a[3] = c;
            a[4] = std::clamp(int(ty) * G / mapH_, 0, G - 1) * G + std::clamp(int(tx) * G / mapW_, 0, G - 1);
            return;
        }
    }
    a[0] = kNoop;
}

}  // namespace d2k::rl
