/* C ABI of the OpenD2K RL environment (libd2k_rl_c; docs/rl-training-plan.md §5).
 * Opaque vectorized environment over 1v1 skirmishes: the agent is side 0, the built-in AI side 1.
 * All buffers are caller-owned and contiguous; sizes come from d2k_vec_spec. Functions that can
 * fail return 0 on success, -1 on error (message: d2k_last_error, per thread). */
#ifndef D2K_RL_H
#define D2K_RL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Version of the observation / mask / action layout (planes, scalars, masks, action heads and
 * their meaning). Bump on any change that makes trained policies incompatible. */
#define D2K_RL_LAYOUT_VERSION 5

typedef struct d2k_cfg {
    int32_t ticks_per_step;   /* model ticks per decision (8) */
    uint32_t max_ticks;       /* truncation (60000) */
    int32_t difficulty;       /* built-in AI 0 easy, 1 normal, 2 hard */
    int32_t house;            /* agent house 0 Atreides, 1 Harkonnen, 2 Ordos; -1 random per episode */
    uint32_t credits;         /* agent starting credits (5000) */
    int32_t tech_level;       /* 7 */
    int32_t grid;             /* G: action grid G x G (16) */
    int32_t obs_size;         /* S: planes are S x S, >= map size (64) */
    int32_t builtin_agent;    /* 1: side 0 played by the built-in AI, actions ignored (baseline) */
    float shaping;            /* dense reward multiplier (1.0) */
    uint32_t seed;            /* episode seed = seed + env + num_envs * episode */
    float building_kill_bonus; /* per credit of opponent building value destroyed, not annealed (0) */
    float time_penalty;        /* per decision, not annealed (0) */
    int32_t scenario;         /* 0 skirmish, 1 tank battle */
    int32_t battle_units;     /* tanks per side (10) */
    int32_t opponent;         /* tank battle: 0 attack-move, 1 focus fire */
} d2k_cfg;

typedef struct d2k_spec {
    int32_t num_envs;
    int32_t verbs, building_items, unit_items, grid, cells;
    int32_t action_heads;      /* int32 actions per env */
    int32_t planes, obs_size;  /* uint8 planes [planes][obs_size][obs_size] per env */
    int32_t scalars;           /* float32 per env */
    int32_t mask_size;         /* verbs + verbs * (building + unit + 2*cells + 2*max_entities) */
    int32_t info_size;         /* float32 per env */
    int32_t layout_version;    /* D2K_RL_LAYOUT_VERSION of the library */
    int32_t max_entities, entity_features;
} d2k_spec;

typedef struct d2k_buffers {
    uint8_t* planes;
    float* scalars;
    uint8_t* masks;
    float* rewards;
    uint8_t* terminated;
    uint8_t* truncated;
    float* info;  /* return, length, outcome (1 won / -1 lost / 0 truncated), ticks, invalid actions,
                     spice harvested, value killed, value lost; set on the step an episode ends */
    /* Final observations are independently optional, written before auto-reset.
     * Rows of environments whose episode did not end are left alone. */
    uint8_t* final_planes;
    float* final_scalars;
    float* entities;             /* required: [N][max_entities][entity_features] */
    uint8_t* entity_mask;        /* required: [N][max_entities] */
    float* final_entities;       /* optional, same shape as entities */
    uint8_t* final_entity_mask;  /* optional, same shape as entity_mask */
} d2k_buffers;

typedef struct d2k_vec d2k_vec;

void d2k_cfg_default(d2k_cfg* cfg);
const char* d2k_last_error(void);
/* Simulation sources the library was built from: "game:<tree> formats:<tree>[+dirty]". */
const char* d2k_engine_rev(void);

/* num_threads <= 0: one per hardware thread (capped at num_envs). NULL on error. */
d2k_vec* d2k_vec_create(const char* data_dir, const char* map, int32_t num_envs, int32_t num_threads, const d2k_cfg* cfg);
void d2k_vec_free(d2k_vec* vec);
void d2k_vec_spec(const d2k_vec* vec, d2k_spec* spec);
/* SHA-256 (hex) over the game data the vec loaded (rules tables, DATA.R16, map, _SPAWN.MIS, TILEATR). */
const char* d2k_vec_data_hash(const d2k_vec* vec);
int32_t d2k_vec_reset(d2k_vec* vec, const d2k_buffers* out);
/* actions: int32 [num_envs][action_heads], per row
 * [verb, building, unit, src, dst, target, select_0 .. select_(max_entities-1)].
 * Episodes auto-reset. */
int32_t d2k_vec_step(d2k_vec* vec, const int32_t* actions, const d2k_buffers* out);
void d2k_vec_set_shaping(d2k_vec* vec, float shaping);
/* FNV-1a 64 of the env's world state (determinism checks). */
uint64_t d2k_vec_state_hash(const d2k_vec* vec, int32_t env);

/* Hand-scripted macro policy (src/rl/scripted.hpp): actions for the observation currently in
 * `obs` (planes, scalars, masks of the same vec). Baseline and behaviour-cloning expert. */
typedef struct d2k_scripted d2k_scripted;
d2k_scripted* d2k_scripted_create(const d2k_vec* vec);
/* Tank battle policy: 0 attack-move (default), 1 focus fire. */
void d2k_scripted_set_micro(d2k_scripted* policy, int32_t mode);
void d2k_scripted_act(d2k_scripted* policy, const d2k_buffers* obs, int32_t* actions);
void d2k_scripted_free(d2k_scripted* policy);

#ifdef __cplusplus
}
#endif

#endif /* D2K_RL_H */
