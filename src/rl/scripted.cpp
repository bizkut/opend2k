#include "rl/scripted.hpp"

#include "game/world.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace d2k::rl {

ScriptedPolicy::ScriptedPolicy(const VecEnv& env)
    : T_(env.rules().templates.bin), envs_(env.numEnvs()), grid_(env.config().grid), cells_(env.cells()),
      obsSize_(env.config().obsSize), mapW_(env.map().map.width), mapH_(env.map().map.height), maskSize_(env.maskSize()),
      scenario_(env.config().scenario), microTargets_(static_cast<std::size_t>(env.numEnvs()), -1) {}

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

    if (scenario_ == 1) {
        const auto* emask = obs.entityMask + static_cast<std::size_t>(e) * kMaxEntities;
        float ox = 0, oy = 0, ex = 0, ey = 0;
        int own = 0, enemies = 0;
        for (int j = 0; j < kMaxEntities; ++j) if (emask[j]) {
            const float* f = entities + j * kEntityFeatures;
            if (f[entity::kOwn]) { ox += f[entity::kX]; oy += f[entity::kY]; ++own; }
            else { ex += f[entity::kX]; ey += f[entity::kY]; ++enemies; }
        }
        if (!own || !enemies) return;
        ox /= own; oy /= own; ex /= enemies; ey /= enemies;
        const int verb = micro_ == 1 ? kSelAttack : kSelAttackMove;
        if (!vm[verb]) return;
        const auto* targets = dst(verb) + C;
        const auto* select = targets + kMaxEntities;
        if (micro_ == 1) {
            int target = -1;
            float hp = 2.0f, dist = 1e9f;
            for (int j = 0; j < kMaxEntities; ++j) if (targets[j]) {
                const float* f = entities + j * kEntityFeatures;
                const float dx = f[entity::kX] - ox, dy = f[entity::kY] - oy, d = dx * dx + dy * dy;
                if (f[entity::kHealth] < hp || (f[entity::kHealth] == hp && d < dist)) {
                    target = j; hp = f[entity::kHealth]; dist = d;
                }
            }
            if (target < 0) return;
            bool idle = false;
            for (int j = 0; j < kMaxEntities; ++j) if (select[j]) {
                const float* f = entities + j * kEntityFeatures;
                idle |= !f[entity::kMoving] && !f[entity::kAttacking];
            }
            if (microTargets_[e] == target && !idle) return;
            microTargets_[e] = target;
            a[5] = target;
            for (int j = 0; j < kMaxEntities; ++j) a[6 + j] = select[j] != 0;
        } else {
            bool any = false;
            for (int j = 0; j < kMaxEntities; ++j) if (select[j]) {
                const float* f = entities + j * kEntityFeatures;
                if (!f[entity::kMoving] && !f[entity::kAttacking]) a[6 + j] = 1, any = true;
            }
            if (!any) return;
            const int x = std::clamp(int(ex * S) * G / mapW_, 0, G - 1);
            const int y = std::clamp(int(ey * S) * G / mapH_, 0, G - 1);
            a[4] = y * G + x;
        }
        a[0] = verb;
        return;
    }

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
    // An MCV that cannot deploy where it stands (a neighbour tile is not buildable or is occupied,
    // e.g. by the starting units) moves to the nearest other cell whose centre has a free
    // buildable 3x3 block, as the built-in AI's dealWithMcv does. Only while it stands still, so
    // the order is not repeated every decision. (Without this, 10 of 72 Harkonnen starts never
    // got a base: plan §12.8.)
    if (vm[kSelMove]) {
        const std::uint8_t* select = dst(kSelMove) + C + kMaxEntities;
        auto free3x3 = [&](int cx, int cy) {
            for (int y = cy - 1; y <= cy + 1; ++y)
                for (int x = cx - 1; x <= cx + 1; ++x) {
                    if (x < 0 || x >= mapW_ || y < 1 || y >= mapH_) return false;
                    const std::size_t i = static_cast<std::size_t>(y) * S + x;
                    if (!planes[kPlaneBuild * plane + i]) return false;
                    for (int p : {kPlaneOwnInfantry, kPlaneOwnVehicles, kPlaneOwnBuildingHealth, kPlaneEnemyInfantry,
                                  kPlaneEnemyVehicles, kPlaneEnemyBuildingHealth})
                        if (planes[p * plane + i]) return false;
                }
            return true;
        };
        for (int j = 0; j < kMaxEntities; ++j) {
            const float* ent = entities + static_cast<std::size_t>(j) * kEntityFeatures;
            const int type = int(ent[entity::kType] + 0.5f);
            if (!select[j] || type >= kUnitItems || T_.units[type].specialBehavior != game::behaviour::kMcv ||
                ent[entity::kCanDeploy] > 0.5f || ent[entity::kMoving] > 0.5f)
                continue;
            const double mx = ent[entity::kX] * S, my = ent[entity::kY] * S;
            const int own = std::clamp(int(my + 0.5) * G / mapH_, 0, G - 1) * G + std::clamp(int(mx + 0.5) * G / mapW_, 0, G - 1);
            int best = -1;
            double bd = 1e18;
            for (int c = 0; c < C; ++c) {
                if (c == own) continue;
                const int x0 = (c % G) * mapW_ / G, x1 = (c % G + 1) * mapW_ / G;
                const int y0 = (c / G) * mapH_ / G, y1 = (c / G + 1) * mapH_ / G;
                const int cx = (x0 + x1 - 1) / 2, cy = (y0 + y1 - 1) / 2;
                if (!free3x3(cx, cy)) continue;
                const double d = (cx - mx) * (cx - mx) + (cy - my) * (cy - my);
                if (d < bd) bd = d, best = c;
            }
            if (best < 0) break;
            a[0] = kSelMove;
            a[4] = best;
            a[6 + j] = 1;
            return;
        }
    }
    if (vm[kPlaceBuilding]) {
        a[0] = kPlaceBuilding;
        a[4] = nearest(dst(kPlaceBuilding), bx, by);
        return;
    }
    // Base defence: the visible armed enemy unit nearest the base centre, if within kDefendRadius
    // tiles, draws every armed unit that is neither moving nor fighting; the offensive waits
    // meanwhile. (Unarmed ones, e.g. harvesters on nearby spice, would stall the offensive.)
    // (Without it the base fell ~1k ticks after the first enemy arrived: plan §12.8.)
    const std::uint8_t* emask = obs.entityMask + static_cast<std::size_t>(e) * kMaxEntities;
    auto cellAt = [&](double x, double y) {
        return std::clamp(int(y + 0.5) * G / mapH_, 0, G - 1) * G + std::clamp(int(x + 0.5) * G / mapW_, 0, G - 1);
    };
    int threat = -1;
    if (sc[scalar::kOwnBuildings] > 0) {
        constexpr double kDefendRadius = 12;
        double td = kDefendRadius * kDefendRadius;
        for (int j = 0; j < kMaxEntities; ++j) {
            const float* ent = entities + static_cast<std::size_t>(j) * kEntityFeatures;
            if (!emask[j] || ent[entity::kOwn] > 0.5f || ent[entity::kIsBuilding] > 0.5f || ent[entity::kArmed] < 0.5f) continue;
            const int type = int(ent[entity::kType] + 0.5f);  // sandworms belong to no side and cannot be fought off
            if (type < kUnitItems && T_.units[type].specialBehavior == game::behaviour::kSandworm) continue;
            const double dx = ent[entity::kX] * S - bx, dy = ent[entity::kY] * S - by, d = dx * dx + dy * dy;
            if (d < td) td = d, threat = j;
        }
    }
    if (threat >= 0 && vm[kSelAttackMove]) {
        const std::uint8_t* select = dst(kSelAttackMove) + C + kMaxEntities;
        bool any = false;
        for (int j = 0; j < kMaxEntities; ++j) {
            const float* ent = entities + static_cast<std::size_t>(j) * kEntityFeatures;
            const bool idle = select[j] && ent[entity::kMoving] < 0.5f && ent[entity::kAttacking] < 0.5f;
            a[6 + j] = idle;
            any = any || idle;
        }
        if (any) {
            const float* t = entities + static_cast<std::size_t>(threat) * kEntityFeatures;
            a[0] = kSelAttackMove;
            a[4] = cellAt(t[entity::kX] * S, t[entity::kY] * S);
            return;
        }
        std::fill(a + 6, a + 6 + kMaxEntities, 0);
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
        // Harvesters first: two per refinery (up to 6), which also replaces lost ones. (The teacher
        // used to keep the two that came with its refineries; they died and income stopped.)
        const int harvesters = int(sc[scalar::kHarvesters] * 10 + 0.5f);
        if (harvesters < std::min(2 * groupCount(4), 6))
            for (int t = 0; t < kUnitItems && best < 0; ++t)
                if (m[t] && T_.units[t].specialBehavior == game::behaviour::kHarvester) best = t;
        if (best < 0)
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
    // Offensive, while no armed enemy threatens the base (plan §12.9). Idle armed units near the
    // base gather at a rally point on the enemy side of it; once kWave of them stand there, they
    // attack together. Idle units out in the field (after a fight) carry on attacking. (The v1/v2
    // teacher sent each map cell's units as soon as 10 existed, so they arrived in waves.)
    if (vm[kSelAttackMove] && threat < 0) {
        constexpr int kWave = 12;  // swept 8 / 12 / 16 on paired games (plan §12.9)
        constexpr double kRallyDist = 8, kRallyRadius = 5, kBaseRadius = 15;
        const std::uint8_t* selA = dst(kSelAttackMove) + C + kMaxEntities;
        const std::uint8_t* selM = vm[kSelMove] ? dst(kSelMove) + C + kMaxEntities : nullptr;
        const double mx = mapW_ - 1 - bx, my = mapH_ - 1 - by;  // the mirror of the own base
        const double ml = std::max(1.0, std::hypot(mx - bx, my - by));
        const double rx = bx + (mx - bx) * kRallyDist / ml, ry = by + (my - by) * kRallyDist / ml;
        // Target from (sx, sy): the nearest visible enemy building; with none in sight, the mirror
        // of the own base while it is unexplored, then the nearest shrouded tile (§12.8).
        auto target = [&](double sx, double sy) {
            const std::uint8_t* eb = planes + kPlaneEnemyBuildingHealth * plane;
            const std::uint8_t* shroud = planes + kPlaneShroud * plane;
            double tx = mx, ty = my, bd = 1e18;
            const bool mirrorHidden = shroud[static_cast<std::size_t>(int(my)) * S + int(mx)] != 0;
            for (const std::uint8_t* p : {eb, mirrorHidden ? nullptr : shroud}) {
                if (!p) break;
                for (int y = 0; y < mapH_; ++y)
                    for (int x = 0; x < mapW_; ++x)
                        if (p[static_cast<std::size_t>(y) * S + x]) {
                            const double d = (x - sx) * (x - sx) + (y - sy) * (y - sy);
                            if (d < bd) bd = d, tx = x, ty = y;
                        }
                if (bd < 1e18) break;
            }
            return cellAt(tx, ty);
        };
        enum Where { kNone, kRally, kField, kHome };
        std::array<Where, kMaxEntities> where{};
        int rally = 0, field = 0, home = 0;
        double fx = 0, fy = 0;
        for (int j = 0; j < kMaxEntities; ++j) {
            const float* ent = entities + static_cast<std::size_t>(j) * kEntityFeatures;
            if (!selA[j] || ent[entity::kMoving] > 0.5f || ent[entity::kAttacking] > 0.5f) continue;
            const double x = ent[entity::kX] * S, y = ent[entity::kY] * S;
            if (std::hypot(x - rx, y - ry) <= kRallyRadius) where[j] = kRally, ++rally;
            else if (std::hypot(x - bx, y - by) > kBaseRadius) where[j] = kField, ++field, fx += x, fy += y;
            else if (selM && selM[j]) where[j] = kHome, ++home;
        }
        auto order = [&](int verb, Where w, int dstCell) {
            a[0] = verb;
            a[4] = dstCell;
            for (int j = 0; j < kMaxEntities; ++j) a[6 + j] = where[j] == w;
        };
        if (rally >= kWave) return order(kSelAttackMove, kRally, target(rx, ry));
        if (field > 0) return order(kSelAttackMove, kField, target(fx / field, fy / field));
        if (home > 0) return order(kSelMove, kHome, cellAt(rx, ry));
    }
    if (vm[kRepair] && sc[scalar::kCredits] > 0.2f) {  // repairs cost credits: only with > 2,000 to spare
        a[0] = kRepair;
        a[3] = nearest(src(kRepair), bx, by);
        return;
    }
    a[0] = kNoop;
}

}  // namespace d2k::rl
