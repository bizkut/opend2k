#pragma once
// Hand-scripted macro policy over the RL action interface (docs/rl-training-plan.md §11): it reads
// only the observation (planes, scalars, masks) plus static template data and picks masked
// actions. Used as the Phase 1 acceptance check that the action API can win, as the expert for
// behaviour-cloning warm starts, and as a baseline.
//
// Priorities each decision: deploy the MCV; place a ready building; build power when below 130 %,
// two refineries, a light and a heavy factory, a silo when storage is nearly full, a third
// refinery when rich; the most expensive armed regular unit; repair now and then; with 10+ armed
// units, attack-move each squad cell (at most every 40 decisions per cell) towards the nearest
// visible enemy building, else the mirror of the own base.

#include "rl/env.hpp"

#include <cstdint>
#include <vector>

namespace d2k::rl {

class ScriptedPolicy {
public:
    explicit ScriptedPolicy(const VecEnv& env);
    // actions: int32 [N][kActionHeads] for the observation in `obs` (planes, scalars, masks).
    void act(const Buffers& obs, std::int32_t* actions);

private:
    void actOne(const Buffers& obs, int e, std::int32_t* a);

    const formats::TemplatesBin& T_;
    int envs_, grid_, cells_, obsSize_, mapW_, mapH_, maskSize_;
    std::vector<std::vector<int>> lastSent_;  // [env][cell] decision of the last attack order
    std::vector<int> step_;                   // decisions in the current episode
};

}  // namespace d2k::rl
