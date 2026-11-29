#pragma once
// Hand-scripted macro policy over the RL action interface (docs/rl-training-plan.md §11): a pure
// function of the observation (planes, scalars, masks) plus static template data - no hidden
// state, so a policy can imitate it exactly. Used as the Phase 1 acceptance check that the action
// API can win, as the expert for behaviour cloning, and as a baseline.
//
// Priorities each decision: deploy the MCV, or move an MCV that cannot deploy where it stands to
// the nearest cell with a free buildable 3x3 block; place a ready building; build power when below 130 %,
// two refineries, a light and a heavy factory, a silo when storage is nearly full, a third
// refinery when rich; the most expensive armed regular unit; repair a damaged building; with 10+
// armed units, attack-move each squad cell whose order-recency plane shows no order for
// kOrderRecencyMax decisions towards the nearest visible enemy building, else the mirror of the
// own base.

#include "rl/env.hpp"

#include <cstdint>

namespace d2k::rl {

class ScriptedPolicy {
public:
    explicit ScriptedPolicy(const VecEnv& env);
    // actions: int32 [N][kActionHeads] for the observation in `obs` (planes, scalars, masks).
    void act(const Buffers& obs, std::int32_t* actions);
    void setMicro(int mode) { micro_ = mode; }

private:
    void actOne(const Buffers& obs, int e, std::int32_t* a);

    const formats::TemplatesBin& T_;
    int envs_, grid_, cells_, obsSize_, mapW_, mapH_, maskSize_;
    int scenario_, micro_ = 0;
    std::vector<int> microTargets_;
};

}  // namespace d2k::rl
