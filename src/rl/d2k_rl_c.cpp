#include "rl/d2k_rl.h"

#include "rl/env.hpp"
#include "rl/scripted.hpp"

#include <algorithm>
#include <exception>
#include <string>
#include <thread>

using namespace d2k::rl;

struct d2k_vec {
    std::unique_ptr<VecEnv> env;
};

struct d2k_scripted {
    ScriptedPolicy policy;
};

namespace {

thread_local std::string lastError;

int32_t fail(const std::exception& e) {
    lastError = e.what();
    return -1;
}

Buffers buffersOf(const d2k_buffers* b) {
    return {b->planes, b->scalars, b->masks, b->rewards, b->terminated, b->truncated,
            b->info, b->final_planes, b->final_scalars, b->entities, b->entity_mask,
            b->final_entities, b->final_entity_mask};
}

}  // namespace

static_assert(D2K_RL_LAYOUT_VERSION == kLayoutVersion, "d2k_rl.h and env.hpp disagree on the layout version");

extern "C" {

void d2k_cfg_default(d2k_cfg* cfg) {
    const EnvConfig d;
    cfg->ticks_per_step = d.ticksPerStep;
    cfg->max_ticks = d.maxTicks;
    cfg->difficulty = d.difficulty;
    cfg->house = d.house;
    cfg->credits = d.credits;
    cfg->tech_level = d.techLevel;
    cfg->grid = d.grid;
    cfg->obs_size = d.obsSize;
    cfg->builtin_agent = d.builtinAgent;
    cfg->shaping = d.shaping;
    cfg->building_kill_bonus = d.buildingKillBonus;
    cfg->time_penalty = d.timePenalty;
    cfg->seed = d.seed;
    cfg->scenario = d.scenario;
    cfg->battle_units = d.battleUnits;
    cfg->opponent = d.opponent;
}

const char* d2k_last_error(void) { return lastError.c_str(); }

const char* d2k_engine_rev(void) { return engineRev(); }

d2k_vec* d2k_vec_create(const char* dataDir, const char* map, int32_t numEnvs, int32_t numThreads, const d2k_cfg* c) {
    try {
        d2k_cfg dc;
        if (!c) {
            d2k_cfg_default(&dc);
            c = &dc;
        }
        EnvConfig cfg;
        cfg.ticksPerStep = c->ticks_per_step;
        cfg.maxTicks = c->max_ticks;
        cfg.difficulty = c->difficulty;
        cfg.house = c->house;
        cfg.credits = c->credits;
        cfg.techLevel = c->tech_level;
        cfg.grid = c->grid;
        cfg.obsSize = c->obs_size;
        cfg.builtinAgent = c->builtin_agent != 0;
        cfg.shaping = c->shaping;
        cfg.buildingKillBonus = c->building_kill_bonus;
        cfg.timePenalty = c->time_penalty;
        cfg.seed = c->seed;
        cfg.scenario = c->scenario;
        cfg.battleUnits = c->battle_units;
        cfg.opponent = c->opponent;
        if (numThreads <= 0) numThreads = static_cast<int32_t>(std::max(1u, std::thread::hardware_concurrency()));
        auto v = std::make_unique<d2k_vec>();
        v->env = std::make_unique<VecEnv>(dataDir, map, numEnvs, numThreads, cfg);
        return v.release();
    } catch (const std::exception& e) {
        fail(e);
        return nullptr;
    }
}

void d2k_vec_free(d2k_vec* vec) { delete vec; }

void d2k_vec_spec(const d2k_vec* vec, d2k_spec* s) {
    const VecEnv& v = *vec->env;
    s->num_envs = v.numEnvs();
    s->verbs = kVerbs;
    s->building_items = kBuildingItems;
    s->unit_items = kUnitItems;
    s->grid = v.config().grid;
    s->cells = v.cells();
    s->action_heads = kActionHeads;
    s->planes = kPlanes;
    s->obs_size = v.config().obsSize;
    s->scalars = kScalars;
    s->mask_size = v.maskSize();
    s->info_size = kInfoSize;
    s->layout_version = kLayoutVersion;
    s->max_entities = kMaxEntities;
    s->entity_features = kEntityFeatures;
}

const char* d2k_vec_data_hash(const d2k_vec* vec) { return vec->env->dataHash().c_str(); }

int32_t d2k_vec_reset(d2k_vec* vec, const d2k_buffers* out) {
    try {
        if (!out || !out->entities || !out->entity_mask) throw std::invalid_argument("entities and entity_mask are required");
        vec->env->reset(buffersOf(out));
        return 0;
    } catch (const std::exception& e) {
        return fail(e);
    }
}

int32_t d2k_vec_step(d2k_vec* vec, const int32_t* actions, const d2k_buffers* out) {
    try {
        if (!out || !out->entities || !out->entity_mask) throw std::invalid_argument("entities and entity_mask are required");
        vec->env->step(actions, buffersOf(out));
        return 0;
    } catch (const std::exception& e) {
        return fail(e);
    }
}

void d2k_vec_set_shaping(d2k_vec* vec, float shaping) { vec->env->setShaping(shaping); }

uint64_t d2k_vec_state_hash(const d2k_vec* vec, int32_t env) { return vec->env->stateHash(env); }

d2k_scripted* d2k_scripted_create(const d2k_vec* vec) { return new d2k_scripted{ScriptedPolicy(*vec->env)}; }
void d2k_scripted_set_micro(d2k_scripted* p, int32_t mode) { p->policy.setMicro(mode); }

void d2k_scripted_act(d2k_scripted* p, const d2k_buffers* obs, int32_t* actions) {
    p->policy.act(buffersOf(obs), actions);
}

void d2k_scripted_free(d2k_scripted* p) { delete p; }

}  // extern "C"
