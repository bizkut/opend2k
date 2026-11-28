#include "rl/scripted.hpp"

#include <algorithm>

namespace d2k::rl {

ScriptedPolicy::ScriptedPolicy(const VecEnv& env)
    : T_(env.rules().templates.bin), envs_(env.numEnvs()), grid_(env.config().grid), cells_(env.cells()),
      obsSize_(env.config().obsSize), mapW_(env.map().map.width), mapH_(env.map().map.height), maskSize_(env.maskSize()) {}

void ScriptedPolicy::act(const Buffers& obs, std::int32_t* actions) {
    for (int e = 0; e < envs_; ++e) actOne(obs, e, actions + static_cast<std::size_t>(e) * kActionHeads);
}

void ScriptedPolicy::actOne(const Buffers& obs, int e, std::int32_t* a) {
    const int G = grid_, C = cells_, S = obsSize_;
    const int A = kBuildingItems + kUnitItems + 2 * C + 2 * kMaxEntities;
    const std::size_t plane = static_cast<std::size_t>(S) * S;
    const std::uint8_t* vm = obs.masks + static_cast<std::size_t>(e) * maskSize_;
    const float* sc = obs.scalars + static_cast<std::size_t>(e) * kScalars;
    const std::uint8_t* planes = obs.planes + static_cast<std::size_t>(e) * kPlanes * plane;
    const float* entities = obs.entities + static_cast<std::size_t>(e) * kMaxEntities * kEntityFeatures;
    auto row = [&](int verb) { return vm + kVerbs + static_cast<std::size_t>(verb) * A; };
    auto src = [&](int verb) { return row(verb) + kBuildingItems + kUnitItems; };
    auto dst = [&](int verb) { return src(verb) + C; };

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
    int armed = 0;
    for (int t = 0; t < T_.unitCount; ++t)
        if (T_.units[t].primaryWeapon >= 0 && T_.units[t].specialBehavior == 0)
            armed += int(sc[scalar::kUnitsPerType + t] * 10 + 0.5f);
    if (vm[kSelAttackMove] && armed >= 10) {
        const std::uint8_t* select = dst(kSelAttackMove) + C + kMaxEntities;
        auto inCell = [&](int j, int c) {
            const float* ent = entities + j * kEntityFeatures;
            int x = int(ent[entity::kX] * S + 0.5f), y = int(ent[entity::kY] * S + 0.5f);
            int ec = std::clamp(y * G / mapH_, 0, G - 1) * G + std::clamp(x * G / mapW_, 0, G - 1);
            return ec == c;
        };
        // Pacing from the observation: a cell's squad is sent again only once the order-recency
        // plane shows no order from that cell for kOrderRecencyMax decisions (255).
        const std::uint8_t* rec = planes + kPlaneOrderRecency * plane;
        const std::uint8_t* eb = planes + kPlaneEnemyBuildingHealth * plane;
        for (int c = 0; c < C; ++c) {
            const int x0 = (c % G) * mapW_ / G, y0 = (c / G) * mapH_ / G;
            bool present = false;
            for (int j = 0; j < kMaxEntities && !present; ++j) present = select[j] && inCell(j, c);
            if (!present || rec[static_cast<std::size_t>(y0) * S + x0] < 255) continue;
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
            a[0] = kSelAttackMove;
            for (int j = 0; j < kMaxEntities; ++j) if (select[j]) a[6 + j] = inCell(j, c);
            a[4] = std::clamp(int(ty) * G / mapH_, 0, G - 1) * G + std::clamp(int(tx) * G / mapW_, 0, G - 1);
            return;
        }
    }
    if (vm[kRepair] && sc[scalar::kCredits] > 0.2f) {  // repairs cost credits: only with > 2,000 to spare
        a[0] = kRepair;
        a[3] = nearest(src(kRepair), bx, by);
        return;
    }
    a[0] = kNoop;
}

}  // namespace d2k::rl
