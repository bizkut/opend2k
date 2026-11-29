# RL Training Plan for OpenD2K

Status: **v1.56** (2026-11-29). This file is revised as work proceeds; the change log is at the bottom.

## Where we are
- **Teacher v3** (`src/rl/scripted.cpp`, §12.8-12.9). Hand-written; acts only through the agent's interface and observation. Held-out results (seed 940000001, 432 games, random house):

  | Setting | Teacher v3 | Built-in AI in our seat |
  |---|---|---|
  | Easy 10,500 | 98.8 % | 88.0 % |
  | Easy 5,000 | 70.6 % | 44.9 % |
  | Normal 10,500 | 65.3 % | 19.2 % |
  | Normal 7,500 | 30.3 % | 7.6 % |
  | Normal 6,250 | 22.7 % | 3.9 % |
  | Normal 5,000 | 23.8 % | 3.0 % |
  | Hard 10,500 | 13.2 % | 1.2 % |

- **Interface:** layout 5 (§12.7, §12.12-12.13). Entity list (128), per-unit verbs with unit selection and target pointer, and the teacher's rally, defence and attack-target inputs.
- **Copying curriculum on teacher v3** (`tools/rl/curriculum.py`, §12.10-12.14):
  - Stage 1 (Easy 10,500) **accepted by the owner at 93.3 % held-out** (gate 95.8 %), as `runs/v4_easy10500.pt`. The rest is late-game stalls from compounding error; DAgger made it worse (§12.14).
  - Stage 2 (Easy 5,000) **passed: 300 / 66 / 66 = 69.4 %** held-out vs teacher 70.6 % (`runs/v4_easy5000.pt`).
  - Stage 3 (Normal 10,500) **missed**: selection 51.6 / 47.5 / 50.0 / 51.4 / 52.8 / **55.6** / 54.6 %; `model_600` held-out 242 / 77 / 113 = 56.0 % vs teacher 65.3 % (gate 62.3 %). The gap is losses (77 vs 47) and time-limit games (113 vs 103).
  - Owner's decision: stop copying here, keep `model_600` (`runs/v4_normal10500_best.pt`), go to roadmap steps 3-4.
- **Tank battle (milestone 2, §12.11):** RL after copying focus fire wins **85.3 %** against 76.5 % for scripted focus fire (864 held-out battles), `runs/battle_rl_best.pt`. This is the first result beyond a hand-written player. Transfer to full games is untested; two scripted focus-fire rules made the full-game teacher worse.
- **Superseded:** the layout-2 copying curriculum on teacher v1 (stages 1-5, v1.31-v1.40). Paired result: level with teacher v1 except Normal 10,500 (+9) and 7,500 (+5); Easy 5,000 was 4.4 points behind.

## Roadmap (next steps in order)

| # | Step | Gate / decision point |
|---|---|---|
| 1 | ✅ Stage 1 accepted at 93.3 % held-out (owner decision, §12.14) | — |
| 2 | ✅ Copying stages 2-3; stage 3 missed and copying stopped there (owner) | Within 3 points of the teacher's held-out rate |
| 3 | ✅ `--bc-reg` cost in full games (Normal 10,500, same checkpoint, idle GPU): update 3.2 s without, 6.3 s with (the extra pass; ~2,050 vs ~1,150 steps/s). The battle-only 100× was not reproduced; no profiling needed | ≥ 1,000 steps/s ✅ |
| 4 | **Full-game PPO.** `ppo_n10500` from `v4_normal10500_best.pt` (`--total 20e6 --lr 1e-4 --ent 0.003 --bc-reg 0.5 --building-kill-bonus 1e-4 --time-penalty 1e-4`): selection 43.5 / 52.8 / 50.0 / 57.9 / 55.6 / 55.8 % for checkpoints 100-600, about the starting 55.6 %; time-limit games 72-124 of 432. Reward breakdown at checkpoint 600 (72 games, shaping 0.84): time-limit games total **+2.65** (spice alone +3.49) vs wins +3.29, losses −1.62, so stalling scores almost as high as winning. Likely explanation, not proven. Test: **`ppo_n10500b`** from `model_600` with `--anneal-shaping 2e6` (shaping to 0 over 2M steps), otherwise the same, 15M steps | Beat teacher v3 (65.3 %) on paired held-out games; the first "beyond the teacher" test in full games. Shaping test: time-limit games clearly below 106-123 |
| 5 | **Battle-skill transfer:** mix tank-battle episodes into full-game PPO, starting from the step-4 model plus battle training | Full-game win rate above step 4 without battles, paired games |
| 6 | Harder settings with PPO: Normal 5,000 (the original setup), then Hard 10,500 and Hard 5,000 | Beat the teacher and the built-in AI in our seat |
| 7 | Phase 4: other maps. Phase 5: self-play league (needs per-side fog) | §6 |

**Rules carried forward:**
- Every promotion is decided on held-out games, paired with the teacher on the same seeds.
- Teacher changes are validated on a seed they were not tuned on.
- Any teacher or layout change restarts copying.
- PPO watches `klmax`. One bad update wrecked a battle checkpoint (§12.11); add an early-stop rule if that recurs.

**Open risks:**
- Copying at ~2,000 steps/s makes each curriculum stage ~1 h.
- Teacher v3 was tuned on seed 930000001; the held-out numbers are the reference.
- Atreides is weakest at Normal 5,000 for both the teacher and the built-in AI.
- Full-game PPO previously settled ~4 points *below* copying (layout 2, §11). Step 4 may need the regulariser and the lower learning rate from the start.

Goal: train an agent that plays one side of a Dune 2000 skirmish through the deterministic C++ simulation (`d2k::game::World`). The first target is beating the built-in AI 1v1; self-play comes after that.

---

## 1. Language and engine decision

### 1.1 Rust or C++ for the agent API?

**Decision: the agent API is C++ next to the sim, exposed through a C ABI (`src/rl/d2k_rl.h`, shared library `libd2k_rl_c`). Python loads it with `ctypes` and trains with PyTorch.** Rust would not increase training speed. `ctypes` replaces the originally planned nanobind: there is one batched call per step, `ctypes` releases the GIL during the call, and it adds no build dependency.

| Option | Sim speed | Binding overhead | Effort / risk | Verdict |
|---|---|---|---|---|
| C++ env core + C ABI, `ctypes` from Python | native | ~0 with batched, zero-copy buffers | low: calls `World` directly | **chosen** |
| Rust env via `cxx`/`bindgen` over C ABI, PyO3 to Python | native (sim is still C++) | same as above, plus one extra layer | medium: second toolchain, `World` types re-declared on the FFI boundary | no gain |
| Rewrite the sim in Rust | unknown | n/a | very high: ~21.5k lines of reverse-engineered, bit-exact logic in `src/game` (largest: `ai.cpp` 2774, `mission_ext.cpp` 2551, `world.cpp` 1868); parity drift breaks savegame/hash determinism | rejected |
| GPU-vectorized env (JAX) | n/a | n/a | the sim (pathfinding, AI, pools of 1000 objects per side) can't be expressed as fixed-shape tensors | rejected |

Why the language of the API layer doesn't matter for speed:
- Per-step time is dominated by `World::tick()` × ticks per decision, plus neural-network inference. The binding call is nanoseconds when the API is batched.
- What does matter:
  1. **Batching**: one call steps N envs.
  2. **Zero-copy observations**: write straight into preallocated NumPy/torch buffers.
  3. **Thread-pool stepping** inside C++, with the Python GIL released.
  4. **A decision interval of K ticks** per agent step.
- Rust is only worth it if the *trainer* is also Rust (burn / tch-rs). That ecosystem lacks mature PPO with action masking, self-play leagues, and logging.

### 1.2 RL framework ("engine")

| Framework | Fit |
|---|---|
| **Own CleanRL-style PPO** (`tools/rl/train.py`) | **chosen**. The masks depend on the chosen verb (§3.2), which flat multi-discrete PPO libraries can't express; the C++ `VecEnv` already does the vectorization PufferLib would provide |
| PufferLib | dropped (see above) |
| Sample Factory (async APPO) | if a single machine ever needs async collection |
| RLlib / SB3 | too much overhead / too slow for this step rate |

Hardware (decided): **this Mac only**.
- 12 CPU cores step the envs; PyTorch on MPS runs a small CNN + MLP policy.
- With one machine, CPU sim time and GPU inference compete: N ≈ 2-4 envs per core, one batched inference per step.
- Keep the network small (< 5M params) so the MPS forward/backward pass stays below sim time.
- The env library is plain CMake C++20; moving to a Linux CUDA box later needs no code change.

---

## 2. What the engine already gives us (verified in code)

| Need | Existing support | Location |
|---|---|---|
| Sim without SDL | `d2k_core` static lib: "pure game logic + file formats, no SDL, no OS calls"; links Lua, LZMA, zlib only | `CMakeLists.txt:64-130` |
| Skirmish construction | `World(map, mission, tileAtr, tileData, Rules, const SkirmishSetup&)`; `SkirmishSetup{playerHouse, aiPlayers, techLevel, startingCredits, unitCount, worms, difficulty, seed, crates}` | `world.hpp:711-725, 797` |
| Step | `void World::tick()`: AI → mission/Lua → orders → `modelUpdate()` → production → `updateGameEnd()` | `world.cpp:724-764` |
| Determinism | MSVC LCG `Random` per `World` (`seed*0x343FD+0x269EC3`), integer maths, ordered pools | `random.hpp`, `world.hpp:5` |
| Snapshot / fast reset | `saveWorldState(const World&) → vector<uint8_t>`, `loadWorldState(World&, span)`, `worldStateHash()` | `savegame.hpp:157-164` |
| Shared read-only data | `Rules` holds pointers to templates/armour/speed/vars tables; many worlds can share one loaded copy | `world.hpp:580-593` |
| Outcome | `gameOver()`, `gameEndState()` (Won/Lost for `mySide`), `unitsExist(s)`, `buildingsExist(s)`; skirmish = elimination | `world.hpp:1136-1166`, `mission.cpp:271-300` |
| Stats for reward | `Side::{unitsBuilt, buildingsBuilt, unitsLost, buildingsLost, unitsKilled, buildingsKilled, spiceHarvested, unitsLostPerType[60], unitsExistPerType[60], buildingsExistPerGroup[100]}` | `world.hpp:453-465` |
| Economy query | `economy(side) → SideEconomy{credits, cash, spice, storage, power…}`, `unitCost`, `buildingCost` | `world.hpp:596-601, 1109-1110` |
| Legality / masks | `buildableBuildings/Units/upgradableBuildings(side)`, `canPlaceBuilding`, `canDeploy`, `starportUnits`, `QueueState` getters; every `order*()` returns `bool` | `world.hpp:1020-1095` |

### Gaps that must be closed

1. ~~**The game-data loader is in the SDL frontend.**~~ **Done (Phase 0).** `platform/game_data.cpp` includes `<SDL3/SDL.h>`, so `src/rl/sim_data.{hpp,cpp}` (`d2k_rl` library) now loads what a skirmish needs without SDL: `Templates.bin`, `SPEED`, `ARMOUR`, `TILEDATA`, `VARS`, `TECHPOS`, `BUILEXP`, `CIRCLES`, building-art sizes from `DATA.R16`, and per map its `.MAP` + `_SPAWN.MIS` + `TILEATR`. Original binaries only; Lua overlays are ignored. The MP tileset override and the building-art computation moved into `formats::applyMpTilesetOverride` and `game::buildingArtSizes`, which the frontend shares.
2. ~~**No per-side AI toggle.**~~ **Done.** `World::setAiEnabled(side, on)` / `aiEnabled(side)`. Turning a side on runs `ActivateAI`.
3. **Shroud covers only the local side.** `Cell::shroud` is the shroud of `mySide` only (`world.hpp:536, 1124`). The skirmish constructor fixes `mySide_ = 0`. → The agent plays side 0 against the built-in AI. Self-play needs a per-side visibility plane computed in the env layer (sight radius from templates).
4. **The built-in AI is omniscient.** `ai.cpp` never reads shroud (grep shows no hits). The baseline opponent therefore sees everything. We accept this (it matches the original game) and give the agent fog of war.
5. **Thread safety.**
   - ~~`AiController::p()` mutable `static sink[8]`~~ **Done**: it is now a per-controller member. Phase 0 verified that 24 repeated seeds on 12 threads give identical final `worldStateHash`.
   - `formats::luaOverlayEnabled()` is a mutable static (`lua_vm.cpp:19-22`). It is only read by the sim loader path, which never calls it.
6. **Unbounded message queue.** `messages_` is drained only by `clearMessages()`. → The env calls it every step.
7. **No kill-value or per-type building-loss counters.** → Compute them in the env by diffing (§4.2). The engine and savegame format stay untouched.

All engine changes keep the original behaviour: `game_test` and `formats_test` pass with the real data, including every save round trip.

---

## 3. Action space

### 3.1 What the game exposes (all queued, applied at the start of the next tick)

| Category | API (`World::`) |
|---|---|
| Unit movement / combat | `orderMove`, `orderStop`, `orderAttackUnit`, `orderAttackBuilding`, `orderAttackTile`, `orderAttackMove`, `orderGroupAttackMove`, `orderGuardSelected`, `orderRetreatSelected`, `smartOrder` |
| Unit utility | `orderDeploy` (MCV), `orderDockAtRefinery`, `orderRepairUnit` |
| Production | `orderBuildBuilding`, `orderCancelBuilding`, `orderBuildUnit`, `orderCancelUnit`, `orderUpgrade`, `orderCancelUpgrade`, `orderPlaceBuilding` |
| Base management | `orderSellBuilding`, `orderRepairBuilding`, `orderSetPrimary`, `orderSetRallyPoint` |
| Starport | `orderStarportPick`, `orderStarportUnpick`, `orderStarportPurchase`, `orderStarportCancel` |
| Palace powers | `orderSpecialWeapon(side, behaviour, x, y)` (Death Hand, Fremen, Saboteur, Ornithopter strike) |
| Turrets | `orderBuildingAttackUnit`, `orderBuildingAttackBuilding` |

Notes:
- Group orders read `Unit::selected`, which the UI writes directly. The env manages selection itself and never shares `selected` with a human.
- Harvesters harvest and return automatically; a move order onto spice re-targets them.
- The built-in AI pushes `World::Order` records into the same `orders_` queue (it is a `friend`), so agent and AI orders take identical paths.

### 3.2 Agent action design (v1: macro + squad control)

There is one decision every **K = 8 ticks** (0.32 s of game time at 25 ticks per game second; chosen in Phase 0, §10).

Each decision is a **masked, autoregressive action** `int32[5] = [verb, building, unit, src_cell, dst_cell]` (`src/rl/env.hpp`):

| Verb | Heads used | Effect |
|---|---|---|
| `noop` | — | nothing |
| `build_building` | building | `orderBuildBuilding` (also resumes a held building) |
| `place_building` | dst | `orderPlaceBuilding` of the ready building at the legal top-left tile of the cell nearest the base centre (`findBestBasePosition`) |
| `build_unit` | unit | `orderBuildUnit` |
| `upgrade` | building | `orderUpgrade` of that template's group |
| `squad_move` | src, dst | `orderMove` for every squad unit in src to the dst centre |
| `squad_attack_move` | src, dst | `orderAttackMove` for every armed squad unit in src |
| `deploy_mcv` | src | `orderDeploy` of an MCV in src that `canDeployMcv` |
| `sell` | src | `orderSellBuilding` of the most damaged own building in src |
| `repair` | src | `orderRepairBuilding` of the most damaged repairable own building in src |
| `special_weapon` | dst | `orderSpecialWeapon` of the first ready palace weapon at the dst centre |

- **Squad units**: own live units except harvesters, carryalls, frigates, worms and palace-weapon units. Harvesting stays automatic.
- **Verb-conditioned masks**: per env, `uint8[V]` for the verb, then for each verb one row `[building 100 | unit 60 | src G² | dst G²]`. A head whose row is all zero is unused by that verb.
  - **Build masks** need the item on the sidebar, a free queue (`canUnitBeBuilt`; the building queue is empty or holds that item), and credits ≥ cost.
  - **Placement**: per cell, the scan over the base bounds ± 6 tiles caches the nearest legal tile.
  - The masks and the C++ legality checks agree: Phase 1 recorded 0 rejected actions.
- Dropped from v1: `unit_class` head, cancel, retreat, starport, rally points, auto-place via the AI heuristic. Masked placement turned out sufficient (§11).

**v2**: per-unit control through an entity list and pointer heads, AlphaStar-style. Specified in §12 (Phase 4a).

---

## 4. Observations and rewards

### 4.1 Observation

Agent side 0 sees through its own shroud (`Cell::shroud`, `shrouded(x, y)`).

**Spatial planes**: native map size padded to `S × S`, S = 128. The 43 shipped multiplayer maps are at most 128×128; the 2-player maps run from 48×48 (`2PLAY7/8/10`) to 120×48, 86×86. Optionally pool to G×G for the policy. Channels (≈ 20):
- `terrain()` class
- spice amount (`Cell::spice()`)
- passable for ground (`canUnitUseSquare` mode 3)
- shroud
- own units: count and HP by class (4 classes)
- own buildings: type-group id embedding and HP
- visible enemy units by class
- visible enemy buildings
- own base bounds (`Side::baseMin/Max`)
- placement mask for the selected building type
- crates / blooms

**Scalar vector** (≈ 64):
- credits, cash, spice, storage; `powerOutput`, `powerDemand`, `powerPercent`
- tech level; game tick (normalized)
- building, unit and upgrade queue states (`type`, `fraction`, `ready`, `onHold`)
- own counts per unit type (`unitsExistPerType`) and per building group
- harvester and carryall counts; palace weapon readiness

**Masks**: one per action head (§3.2), returned with the observation.

Storage: preallocated contiguous `float32`/`uint8` buffers, `[num_envs, ...]`, written by C++.

### 4.2 Reward

All terms are computed per agent step from **deltas** of engine counters. Engine code is not changed.

| Term | Source | Weight (initial) |
|---|---|---|
| Win / loss | `gameOver()` + `gameEndState()` (side 0); self-play: elimination via `unitsExist/buildingsExist` | ±1.0 |
| Spice harvested | Δ`Side::spiceHarvested` (credited in `economy.cpp:534`) | +1e-4 per credit |
| Enemy value destroyed | the **opponent's (side 1) losses only**: Σ_type `unitCost(type) · Δside1.unitsLostPerType[type]` + building value from the env's diff of side 1's building pool. No attacker attribution: the engine keeps no per-killer counters, so side-1 losses to worms or crushing still count | +1e-4 per credit |
| Own value lost | same for own side | −1e-4 per credit |
| Low power | `powerPercent < 100` (a whole game of it ≈ −0.2) | −1e-4 per step |
| Finishing (optional, **not annealed**) | `building_kill_bonus` × opponent building value destroyed; `time_penalty` per decision (`train.py --building-kill-bonus 1e-4 --time-penalty 1e-4`; default 0) | +1e-4 per credit / −1e-4 per step |
| Truncation | tick ≥ T_max = 60,000 (40 game-min; built-in-AI games last 35k-100k ticks, §10) → done. **Treated as terminal in GAE** (no bootstrap: the auto-reset overwrites the final observation). Eval uses the score difference. Horizon ≈ 7,500 decisions → γ = 0.999, GAE λ = 0.95 | — |

- Shaping weights are annealed to 0 over training, leaving the sparse win/loss signal (this avoids reward hacking such as farming harvests instead of winning).
- Kills by worms and crushing are already credited by the engine (`movement.cpp:500-503`). Kills by special weapons are attributed through `attackerSide`.

---

## 5. Env API (C ABI, `src/rl/d2k_rl.h`) — implemented

```c
void      d2k_cfg_default(d2k_cfg*);   // ticks_per_step, max_ticks, difficulty, house, credits, tech_level,
                                       // grid, obs_size, builtin_agent, shaping, seed
d2k_vec*  d2k_vec_create(const char* data_dir, const char* map, int32_t num_envs, int32_t num_threads, const d2k_cfg*);
void      d2k_vec_spec(const d2k_vec*, d2k_spec*);       // sizes of every buffer
int32_t   d2k_vec_reset(d2k_vec*, const d2k_buffers*);   // planes, scalars, masks, rewards, terminated, truncated, info
int32_t   d2k_vec_step(d2k_vec*, const int32_t* actions /*[N][5]*/, const d2k_buffers*);
void      d2k_vec_set_shaping(d2k_vec*, float);          // anneal the dense reward terms
uint64_t  d2k_vec_state_hash(const d2k_vec*, int32_t env);
void      d2k_vec_free(d2k_vec*);
const char* d2k_last_error(void);
```

- **Episodes auto-reset.** On the step an episode ends, the buffers hold its reward, done flags and `info`, together with the first observation of the next episode.
- **Episode seeds** are `seed + env + N * episode`, so every run is reproducible.
- `builtin_agent = 1` lets the built-in AI play side 0 (the reference baseline).
- **Errors:** C++ exceptions become a return code of −1 plus a message from `d2k_last_error()`.
- **Data sharing:** one `SimRules` and `SimMap` are shared read-only by all worlds.
- **Determinism:** an episode is fully reproducible from `(seed, action log)`, checked with `worldStateHash`.
- Python: `tools/rl/d2k_rl/__init__.py` (`VecEnv`). NumPy arrays alias the C buffers; it provides `verb_mask` / `arg_masks` views and `random_actions()`.

---

## 6. Phases and acceptance

| Phase | Work | Acceptance |
|---|---|---|
| **0. Bench** ✅ | `d2k_rl` SDL-free loader; `d2k_bench` CLI: skirmish, built-in AI on both sides, tick to the end | Done: §10 |
| **1. Env core** ✅ | `src/rl/env.{hpp,cpp}` (`Env`, `VecEnv` thread pool), C ABI, `tests/rl_env_test.cpp` | Done: §11 |
| **2. Python** ✅ | `tools/rl` (uv project): `ctypes` `VecEnv`, `smoke.py` | Done: §11 |
| **3. Copy the teacher, then PPO vs AI** (running) | `tools/rl/train.py`, `curriculum.py`; teacher v3; copying curriculum on layout 4 (§12.9-12.12), then PPO (roadmap steps 3-4, 6) | Held-out, paired with the teacher: copying within 3 points; PPO above the teacher |
| **4. Generalize** | all MP maps, all 3 houses, randomized setup | Win rate vs Hard across maps |
| **4a. Entity interface (AlphaStar-style)** (milestones 1-2 done) | §12: entity list, unit-selection and target heads (layout 3-4); tank-battle scenario and battle RL (§12.11); transfer to full games (roadmap step 5) | §12.6; milestone 1 passed (86.8 % vs 87.5 %); battle RL 85.3 % vs scripted 76.5 % |
| **5. Self-play** | per-side visibility plane, AlphaStar-style league (main agent, past checkpoints, exploiters, built-in AI), Elo tracking | Monotone Elo; still beats built-in Hard |
| **6. Integrate (optional)** | Load an exported policy (ONNX → C++ inference) as an in-game AI option | Playable vs human in the SDL frontend |

## 7. Risks

| Risk | Mitigation |
|---|---|
| Tick throughput too low | Measured: ~1M ticks/s on 12 threads (§10), so the sim is not the bottleneck; NN inference on MPS is |
| Action space too large to explore | Masks, coarse grid, auto-place verb, economy-only curriculum stage |
| Omniscient built-in AI with no fog | Accepted; also report win rate vs AI with the agent given full vision, as an ablation |
| Reward hacking (spice farming) | Anneal shaping to 0; report sparse win rate only |
| Hidden global state breaking parallel determinism | Phase 1 cross-thread hash test; fall back to process-level parallelism |
| Game data licensing | Data is read from the user's own install; nothing is redistributed |
| Mac-only compute ceiling | Phase 0 numbers set the budget; profile sim vs inference share; fall back to larger K or smaller maps before adding hardware |

## 8. Decisions (review 1, 2026-11-28)

| Question | Decision |
|---|---|
| Opponent | Built-in AI first: Easy → Normal → Hard. Self-play stays Phase 5 |
| Hardware | This Mac only (12 cores, MPS) |
| Control scope v1 | Macro + squad orders on a coarse grid (masked multi-discrete, §3.2). Per-unit micro is v2 |
| Start map | `2PLAY10.MAP` (48×48), then the 64×64 2-player maps; Atreides vs Harkonnen |
| Movement | Original (`modernMovement` off) |

Still open: none.

## 9. Game data (resolved)

- Extracted from `Dune 2000 Gruntmods Edition 1.6.7.exe` with `./build/d2k --install-from <exe> --install-only`: 14003 files, 662 MB, 2.2 s.
- Data dir: `~/Library/Application Support/OpenD2K/Dune 2000/GameData/Dune 2000 Gruntmods Edition 1.6.7/Dune 2000/data` (`bin/`, `maps/`, `Missions/`, ...).
- Tests and the env use it via `-DD2K_TEST_DATA_DIR="<that path>"`.
- Multiplayer maps: 43 `<N>PLAY*.MAP` files (0-player 7, 2-player 14, 3-player 1, 4-player 10, 6-player 5, 8-player 6).

## 10. Phase 0 results (2026-11-28)

`d2k_bench`: built-in AI on both sides, 1v1, Normal unless noted, 12 threads, `--repeat 2` (each seed run twice on different threads), max 150k ticks.

| Map | Size | Mean ticks/game | Ticks/s per thread | Ticks/s, 12 threads | Snapshot size | Hash mismatches |
|---|---|---|---|---|---|---|
| 2PLAY10 | 48×48 | 35,484 | 123,250 | 1,053,741 | 307 KB | 0 |
| 2PLAY1 | 64×64 | 93,851 | 109,547 | 1,003,771 | 328 KB | 0 |
| 8PLAY1 | 128×128 | 64,516 | 114,237 | 978,308 | 473 KB | 0 |

- **Per-call cost:**
  - World construction: 0.15-1.2 ms.
  - `saveWorldState`: 21-26 ms.
  - `loadWorldState`: 0.3-0.8 ms.
  - → Reset by **constructing a new World**. Snapshots are only for branching/analysis (saving is the slow side).
- **Memory:** peak RSS 149-161 MB for 12 live worlds plus the shared data, so roughly 10 MB per world [inference].
- **Credit asymmetry (matters for the curriculum):**
  - The skirmish gives side 0 (the agent's side) 5,000 credits; the AI gets 7,000 / 10,500 / 14,000 on Easy / Normal / Hard (`world.cpp` skirmish constructor).
  - With the built-in AI on both sides on 2PLAY10: side 0 won **0/24** vs Normal at 5,000; **10/24** vs Normal at 10,500 (equal credits); **13/24** vs Easy at 5,000.
  - → The agent's starting credits are a curriculum knob (`d2k_cfg.credits`). The final target is the original 5,000-credit setup.
  - "The built-in AI playing side 0" is the reference baseline every agent result is compared against.
- **Budget:** at K = 8, the sim alone could supply ≈ 125k agent-steps/s; the Phase 2 target of ≥ 50k steps/s is bounded by policy inference.
- **Chosen parameters:** K = 8; N = 128 envs for training (§11); the model needs S = 4G. 2PLAY10 (48×48) uses S = 48, G = 12; 64×64 maps use S = 64, G = 16; 128×128 maps use S = 128, G = 32.

Reproduce (`$D` = the data dir from §9):
```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DD2K_BUILD_RL=ON -DD2K_TEST_DATA_DIR="$D"
cmake --build build --target d2k_bench
./build/d2k_bench --data "$D" --map 2PLAY10.MAP --games 12 --threads 12 --repeat 2 --max-ticks 150000 [--credits 10500] [--difficulty 0]
```

## 11. Phase 1-3 results (2026-11-28)

### Files

| Path | Role |
|---|---|
| `src/rl/env.{hpp,cpp}` | `Env` (one skirmish: action → orders, masks, observation, reward) and `VecEnv` (thread pool, auto-reset) |
| `src/rl/scripted.{hpp,cpp}` | hand-scripted macro policy over the action interface (baseline, BC expert) |
| `src/rl/d2k_rl.h`, `d2k_rl_c.cpp` | C ABI → `build/libd2k_rl_c.dylib` |
| `tests/rl_env_test.cpp` | ctest `rl_env_test`; `--scripted N` / `--baseline N` win rates |
| `tools/rl/` (uv project, Python 3.12, torch) | `d2k_rl` binding + `model.py`, `smoke.py`, `train.py`, `evaluate.py`; runs in `tools/rl/runs/` (git-ignored) |
| `src/game/world.hpp` | `canUnitBeBuilt` made public (mask computation) |

### Phase 1 acceptance (all met)

- **Determinism:** 12 envs × 600 steps of a random masked policy give identical world hashes and reward sums on 1 and 12 threads.
- **Mask consistency:** 0 rejected actions across 24 episodes of a random masked policy.
- **Regressions:** `game_test`, `formats_test` and `msvc_literal_check` still pass; all 4 ctest tests pass.
- **Throughput (C++, random policy, 64 envs, 12 threads):** 156-169k agent-steps/s.
- **Scripted policy vs AI Easy** on 2PLAY10 at the original 5,000 credits: **14/24 won (58 %)**, 9 lost, 1 truncated; 0 invalid actions.
  - The built-in AI playing side 0 under the same 60k-tick cap: 10/24 (42 %).
  - The action API is therefore sufficient to beat the built-in AI.

### Phase 2 acceptance (met)

`smoke.py`, 64 envs: **58,318 agent-steps/s** from Python with numpy-sampled random actions, 0 rejected actions.

### Phase 3 so far

- **Model** (`tools/rl/d2k_rl/model.py`):
  - A stride-4 patch convolution maps the S × S planes onto the G × G action grid. This requires **S = 4G**; the curriculum map 2PLAY10 uses **S = 48, G = 12**.
  - Then one residual 3×3 block, a scalar MLP, and autoregressive masked heads: verb → building / unit / src (FiLM on the cell features) → dst (conditioned on src).
  - Sampling uses plain tensor ops; `torch.distributions` was 3× slower on MPS.
- **Training throughput on MPS:** ≈ 7k agent-steps/s with N = 128, T = 64, 2 epochs, 4 minibatches. The bound is the PPO update (conv backward on MPS), not the sim. 50M steps ≈ 2 h.
- **Pure PPO from scratch** (vs Easy, agent credits 10,500, 2.7M steps): 0 wins.
  - Episodes got longer (600 → 2,500 decisions), so the agent learned to survive.
  - It harvested no spice: the deploy → power → refinery → place chain is not found by exploration in that budget.
- **Plan change:**
  - Phase 3 starts with **behaviour cloning of the scripted policy** (`train.py --bc-steps 3e6`): the expert acts, the loss is its actions' negative log-likelihood plus the value loss.
  - PPO then fine-tunes from that policy.
  - Run `easy_bc`: BC NLL fell from 5.4 to ~1.2 per decision.
- **BC result:** the BC policy at 2.5M steps (`easy_bc/model_300.pt`), sampled, vs AI Easy at 10,500 credits on held-out seeds: **31/48 won (65 %)**, 12k spice harvested per game.
- **Plain PPO after BC forgets.** Entropy bonus 0.01 with the long, nearly sparse return let the policy drift: entropy 1.3 → 2.4, win rate 0.9 (expert) → 0.18 within 1.5M steps.
- **Fix (now the default):**
  - Entropy coefficient 0.001.
  - A **DAgger-style expert regulariser**: the scripted policy labels every state the agent visits, and `bc_reg` × expert NLL is added to the PPO loss (`--bc-reg 0.5`, annealed to 0 over 20M steps).
  - Run `easy_ppo` (init from `easy_bc/model_300.pt`): rolling win rate 0.73-0.77 over the first 1.3M PPO steps; entropy stable at ~1.0.
  - 4k agent-steps/s, because the regulariser costs one extra forward pass.
- **Episode end fixed:** episodes now end when the frontend would end the game (`gameEndState() != None || gameOver()`). Before, they ended on `gameOver()` alone. The skirmish rules set `lose_` independently of `gameOver_`, so with a third side alive (sandworms) a wiped-out agent could run on to truncation and be logged as outcome 0 instead of a loss. On 2PLAY10 the bench and scripted results are unchanged. `easy_ppo` was resumed from its update-220 checkpoint on the fixed env.
- **`easy_ppo2`** (corrected rewards, v1.7; init `easy_bc/model_300.pt`): `model_100.pt` (0.8M PPO steps) vs AI Easy at 10,500 credits on 48 held-out seeds: **35 won, 7 lost, 6 truncated (73 %)**, up from 65 % for the BC model. Stage gate: 90 %.
- **Drift as the teacher fades** (`easy_ppo2`, gate log over 48 games each): 500/600 = 87.5 %, 700 = 83 %, 800 = 79 %.
  - The decline matched `bc_reg` 0.5 → 0.29. A larger sample on other seeds (144 games each) confirmed it: `model_600` **126 won, 8 lost, 10 truncated (88 %)**; `model_800` 120 / 8 / 16 (83 %). The drop is in time-limit games, not losses.
  - **Change:** `easy_ppo3` = `--init easy_ppo2/model_600 --bc-reg 0.5 --bc-reg-anneal 60e6 --anneal-shaping 60e6 --total 30e6`, so the teacher and shaping fade 3× slower.
  - The gate now evaluates on **144** held-out games (seeds from 910000001), because 48 games are too noisy (±6 points) to judge a 90 % threshold.
  - Fallback if `easy_ppo3` also plateaus below 90 %: accept `model_600` for the next stage and address the time-limit games through the reward (destroying the last enemy buildings) instead.
- **`easy_ppo3` plateau** (144 games each): the best was `model_1100` with **129 won, 3 lost, 12 truncated (89.6 %)**; the others ranged 75-89 %. Losses fell to 3-5, so time-limit games are now the only gap.
  - **Change:** `easy_ppo4` = `--init easy_ppo3/model_1100 --bc-reg 0.4 --bc-reg-anneal 60e6 --anneal-shaping 60e6 --building-kill-bonus 1e-4 --time-penalty 1e-4 --total 15e6`.
  - The two new terms are not annealed:
    - A typical finished game earns about +0.8 for buildings destroyed.
    - The time penalty costs about −0.25 for a 2,500-decision win and −0.75 when the game hits the limit, so finishing pays.
  - Evaluation is unaffected: `evaluate.py` scores win / loss / truncation only.
- **Stage 1 passed** (Easy at 10,500): `easy_ppo4/model_300` (2.5M fine-tune steps with the finishing reward) won **133, lost 6, truncated 5 of 144 (92.4 %)**. Time-limit games fell from 12 to 5. Saved as `runs/stage1_easy10500.pt`.
  - **Stage 2 (Easy at the original 5,000)** starts from it: the same model wins only **70 / 59 / 15 (49 %)** at 5,000 credits, so the starting-credit gap matters. For comparison: the scripted teacher 58 %, the built-in AI on side 0 42 % (48 games, §11).
  - Run `easy5k`: `--init stage1_easy10500.pt --credits 5000`, the same anneals and finishing reward, 30M steps; gated on 144 games.
  - **Stage-2 gate (revised):** at 5,000 credits the agent starts with less money than the Easy AI (7,000), so 90 % may not be reachable. Gates, on 144 games:
    - **pass** at ≥ 90 %;
    - **promote anyway** at ≥ 70 % (clearly above the scripted teacher's 58 % and the built-in AI's 42 % in the same seat) once the best result has not improved for 5 consecutive checkpoints.
  - If even 70 % is not reached by the end of the run, Normal is trained at the equal-credit setting (10,500) first, and 5,000-credit play is revisited after Normal.
  - **Diagnosis at 3.5M steps** (`easy5k/model_200`, 144 games: 55 won, 74 lost):

    | Outcome | Ticks p25 / p50 / p75 | Spice | Value killed | Value lost |
    |---|---|---|---|---|
    | Won | 18.5k / 20.6k / 27.2k | 10.3k | 14.5k | 10.7k |
    | Lost | 32.5k / 37.9k / 47.4k | 7.8k | 11.2k | 18.5k |

    - Losses are **late**: median 38k ticks ≈ 25 game-min, not early rushes. They are games where the agent's lower income (−25 % spice) lets the richer AI out-build it.
    - Wins come early, when the agent's attack lands before the AI's economy pulls ahead.
    - Training is flat (49 / 46 / 48 % at checkpoints 100-300). Entropy is 0.57 and the teacher weight 0.38, so the policy stays close to the teacher's plan, which itself wins only 58 % here.
  - **Revised (review):** lowering the teacher weight was the wrong lever.
    - The teacher, measured on 144 games at 5,000 credits, wins **84 / 42 / 18 (58 %)**, above the policy's 46-49 %, so here the anchor pulls the policy up, not down.
    - `easy_ppo2` drifted when `bc_reg` fell.
    - **New run `easy5k_bc`:** `--init stage1_easy10500.pt --credits 5000 --bc-steps 2e6`, i.e. 2M steps of pure behaviour cloning in the 5,000-credit setting, then PPO with `--bc-reg 0.5` (60M anneal) plus the finishing reward.
    - The `easy5k` run (flat at 46-49 %) is stopped. Its gate also alerts at ≥ 60 % (above the teacher).
- **Greedy vs sampled** (`evaluate.py --greedy`): the argmax policy wins **0/48** for both `easy_bc/model_300` and `easy_ppo2/model_100` (39-40 lost, 8-9 truncated).
  - The expert's choices depend on state the model cannot see (its per-cell attack timers, the every-8th-decision repair), so at most states the most likely single action is `noop` and the argmax agent stalls.
  - **The stage gates are judged on sampled play**, which is how the policy is trained and how it plays; greedy is reported only as a diagnostic.
- **Curriculum v2 (v1.18), based on reference win rates.** 144 games each on 2PLAY10, as side 0; the scripted teacher and the built-in AI play the agent's seat:

  | Opponent | Agent credits | Built-in AI in our seat | Scripted teacher | Agent so far |
  |---|---|---|---|---|
  | Easy | 10,500 | 86 / 90 / 87 % (Atreides / Harkonnen / Ordos) | 94 / 86 / 91 % | **92.4 %** Atreides (stage 1 passed) |
  | Easy | 5,000 | 42 % (48 games) | 58 % | 57 % (`easy5k_bc/model_800`, running) |
  | Normal | 10,500 | 17 % | 39 % | — |
  | Normal | 5,000 | 1 % | 9 % | — |
  | Hard | 10,500 | 1 % | 5 % | — |
  | Hard | 5,000 | 0 % | 1 % | — |

  **What it means:**
  - The old Phase 3 target (> 50 % vs Hard) is out of reach for this interface and recipe.
    - The original game's own AI, sitting in our seat, wins 0-1 % against Hard.
    - The teacher wins 1-5 % there, so copying it gives almost nothing to start from.
    - Pure PPO from scratch never discovered the economy (§11).
  - The credit jump 10,500 → 5,000 is a large difficulty step, about as big as Easy → Normal.

  **Stages:**

  | # | Opponent | Agent credits | Promote at (144 games) |
  |---|---|---|---|
  | 1 | Easy | 10,500 | ≥ 90 % ✅ |
  | 2 | Easy | 5,000 | ≥ 70 %, or ≥ teacher + 10 points (68 %) once flat for 5 checkpoints |
  | 3 | Normal | 10,500 | ≥ teacher + 15 (≥ 54 %) |
  | 4 | Normal | 7,500 → 5,000, credits lowered in steps of 1,250 as each step passes the same relative gate | ≥ teacher + 15 at each step |
  | 5 | Hard | 10,500 | ≥ 25 %, i.e. 5× the teacher; stretch goal ≥ 50 % |

  **Rules:**
  - Hard at 5,000 (the original setup) is no longer a Phase 3 gate. It moves to Phase 4a / 5 (per-unit control, memory, self-play), where the agent no longer depends on a teacher that loses.
  - **If a stage stalls** (no gain over 5 consecutive checkpoints, below its gate):
    - first, raise the teacher weight / add a BC phase in that setting, if the teacher beats the agent there;
    - otherwise lower the credits by one smaller step (half the gap);
    - if it still stalls, stop Phase 3 and start Phase 4a.
  - Every stage starts with `--init` from the previous stage's promoted model and keeps the finishing reward.
- **Stage 2 stall (`easy5k_bc`, 144 games each):**
  - After the BC phase: 42 / 42 / 53 / 43 / 51 / 45 / 53 / **57 (800)** / 49 / 39 / 42 / 44 / 50 % at checkpoints 100-1300. Five checkpoints past the best did not beat it, so the stall rule fires.
  - The teacher weight was still 0.43, so the decline is not the anneal drift seen in `easy_ppo2`.
  - **Remedy 1 (`easy5k_bc2`):** `--init easy5k_bc/model_800 --bc-steps 2e6 --bc-reg 1.0 --lr 1e-4 --total 25e6`, same anneals and finishing reward.
  - If it stalls below 68 %, the next step is lowering the credits (Easy at 7,750) per the stall rule.
- **Remedy 1 result (`easy5k_bc2`, 144 games each, checkpoints 100-1300):** 49 / 49 / 47 / 53 / 43 / 48 / 52 / **59.7 (800)** / 55 / 55 / 51 / 51 / 48 %.
  - The best checkpoint matched the teacher (58 %) but never reached the 68 % gate; the stall rule fired again.
  - Best saved as `runs/stage2_best_easy5000.pt`.
- **Credit step: Easy at 7,750** (144 games):

  | Player in our seat | Won | Lost | Time limit | Win rate |
  |---|---|---|---|---|
  | Built-in AI | 111 | 4 | 29 | 77 % |
  | Scripted teacher | 117 | 13 | 14 | 81 % |
  | Agent (`stage2_best_easy5000.pt`) | 95 | 30 | 19 | 66 % |

  - The agent trails both references whenever credits are tight.
  - **Correction (v1.21):** the "teacher 65 % at 10,500" figure used earlier was the BC *model*, not the teacher. Measured on 144 games, the teacher at Easy 10,500 wins 94 % as Atreides. So the agent has **never** beaten its teacher: 92.4 % vs 94 % at 10,500, 59.7 % vs 58 % at 5,000, 78.5 % vs 81 % at 7,750.
    - It tracks the teacher closely everywhere, which is what an imitation-limited policy looks like. The teacher's decisions depend on timers the model cannot see (§11 greedy finding).
    - Memory (Phase 4a's LSTM) is the direct test.
  - **Run `easy7750`:** `--init stage2_best_easy5000.pt --credits 7750 --bc-steps 2e6 --bc-reg 1.0 --lr 1e-4 --total 25e6`. Gate: ≥ 90 % (teacher + 10).
  - If this step also stalls below the teacher, the stall rule's last branch applies: Phase 3 stops and Phase 4a starts.
- **Stage 2b result (`easy7750`):** after the BC phase 76 / 75 / 76 / 74 / **78.5 (500)** / 75 / 74 / 74 / 77 / 76 %. Stall rule fired (best saved as `runs/stage2b_best_easy7750.pt`), so per the rules **Phase 3 ends and Phase 4a starts.**
- **Phase 4a, step 1: memory and all three houses** (owner's decision: train all houses).
  - **Env:**
    - `cfg.house = -1` picks the agent's house per episode from the episode seed (deterministic; opponents are already random).
    - The house is a one-hot in scalars 212-214 and in `info[8]`.
    - Not a layout bump: shapes are unchanged and the new fields were zeros, so earlier checkpoints still load.
  - **Model:** optional `LSTMCell` core (256) added residually through a zero-initialised projection, so a non-recurrent checkpoint starts with identical behaviour. `forward` returns the memory state; `forward_seq` replays a rollout.
  - **Trainer:** minibatches are groups of whole environments; each env's T = 64 sequence is replayed from its rollout-start memory. `--recurrent`, `--house -1`.
  - **Evaluation:** `evaluate.py` carries the memory, takes `--house`, and prints per-house win rates.
  - Checked that sequence replay reproduces the rollout log-probs exactly (max difference 0.0, 32 envs × 64 steps, both model kinds).
  - **Run `all_easy10500`:** `--recurrent --house -1 --init stage1_easy10500.pt --bc-steps 3e6 --bc-reg 1.0 --lr 1e-4`, finishing reward, 30M steps.
    - Gate: ≥ 90 % overall on 144 games (teacher average ≈ 90 %).
    - The real question is whether memory lets the agent beat its teacher for the first time; the per-house rates are compared with the teacher's 94 / 86 / 91 %.
  - The BC-phase KL diagnostic can show huge values: the Atreides-trained model gives some Harkonnen/Ordos expert actions log-prob ≈ −44, and exp of the change overflows the estimate. It is not used by the BC loss.
- **`all_easy10500` result (memory + all houses):**
  - The 144-game gate peaked at 87.5 % (`model_1600`, Harkonnen 88 % > teacher 86 %). Checkpoints 1700-2100 did not beat it, so the stall rule fired; stopped at 21M steps.
  - **On 432 games the same checkpoint is 79 %** (343 / 33 / 56): Atreides 83 %, Harkonnen 67 %, Ordos 88 %. The teacher on 432 random-house games is **90 %** (389 / 16 / 27), the built-in AI 88 %.
  - The 87.5 % was selection on noise (the best of 25 checkpoints at ±6 points). **Promotion now needs confirmation on 432 games.**
- **Imitation diagnosis** (`model_1600`, the teacher acting, 64 envs × 1,500 decisions):

  | Head | Times used | NLL | Argmax agrees with teacher |
  |---|---|---|---|
  | verb | 96,000 | 0.88 | 66.8 % |
  | building | 722 | 0.61 | 74.0 % |
  | unit | 1,634 | 0.00 | 100 % |
  | src | 25,767 | 1.01 | 64.0 % |
  | dst | 17,260 | 0.82 | 66.8 % |

  - Teacher verb mix: noop 70 %, attack-move 17.3 %, repair 9.4 %, build/place/unit ≈ 3 %.
  - **Cause:** two timers inside the teacher (§11 greedy finding).
    - Repair is tried only on every 8th decision.
    - Each cell's squad is sent at most every 40 decisions.

    The observation shows neither, so the noop/attack/repair choice (97 % of decisions) is unpredictable, and the memory did not learn 144 per-cell 40-step counters.
  - **What is learnable is learned:** the unit head is 100 %.
  - **Fix (proposed, Phase 4a step 2): make the teacher a function of what the agent can observe.**
    1. Repair whenever a repairable building exists (drop the every-8th-decision rule).
    2. A new observation plane, "decisions since a squad order was last issued from this cell" (clamped at 40, kept by the env for whoever acts), which the teacher's cooldown reads instead of its private counters.

    This is a layout change (planes 22 → 23, `D2K_RL_LAYOUT_VERSION` 2), so checkpoints restart from BC. Expected: argmax agreement close to 100 %, the agent ≈ the teacher, and PPO then has to go beyond it.
- **Phase 4a step 2 implemented: observable teacher (layout 2).**
  - New plane 22 `order_recency`: per action-grid cell, decisions since a squad order was last issued from it, clamped at 40 and scaled to 0..255. The env keeps it for whoever acts. `D2K_RL_LAYOUT_VERSION` = 2, so layout-1 checkpoints are refused.
  - Teacher (`scripted.cpp`) changes:
    - The per-cell attack cooldown reads that plane (no private counters).
    - Repair happens whenever a repairable building exists and credits > 2,000.
    - Repair is ranked **after** attacks: ranked first and unconditional, decaying buildings kept it repairing forever, and it won only 13 % (208 of 432 games to the time limit).
  - **New teacher vs AI Easy, random house, 432 games:**

    | Agent credits | Won / lost / time limit | Win rate | Old teacher |
    |---|---|---|---|
    | 10,500 | 392 / 15 / 25 | **91 %** | 90 % |
    | 7,750 | 347 / 54 / 31 | **80 %** | 81 % (Atreides) |
    | 5,000 | 281 / 112 / 39 | **65 %** | 58 % (Atreides) |

    The teacher is now a pure function of the observation, and no weaker.
  - **Run `all_v2`:** from scratch (new layout), non-recurrent (the teacher no longer has hidden state), `--house -1 --credits 10500 --bc-steps 4e6 --bc-reg 1.0`, finishing reward, 30M steps.
  - **Check after BC:** `tools/rl/imitation.py` (per-head NLL and argmax agreement with the teacher); the expectation is close to 100 % agreement.
  - The canary was re-baselined for layout 2 and the new teacher.
- **`all_v2` result:** copying alone 54-71 %; PPO lifted the 144-game gate to 84 % (`model_900`), then it stalled (900-1500).
  - On 432 games: **77 % sampled** (Atreides 73 / Harkonnen 82 / Ordos 76 %).
  - **Greedy: 30 %**, but split by house: Atreides 4 %, Harkonnen 2 %, Ordos 82 %.
- **Cause: the rare building head.** Agreement with the teacher was verb 99 %, src 97 %, unit 100 %, building ≈ 60 %, dst ≈ 50 %.
  - Traced Atreides games: the teacher builds template #35 (a factory) ~70× and 1,755 units. The greedy agent never picks #35; it builds power instead (562 vs 374) and produces 71 units.
  - Ordos' factory (#37) is learned, hence the house split. Sampling masks the defect by chance.
  - The building head is used on ~1 % of decisions, so a plain mean NLL gives it almost no weight.
- **Fix: head-balanced imitation loss** (`train.py: imitation_nll`). Each head's NLL is averaged over the decisions that use it, then the heads are summed. It is used for BC and for the `bc_reg` expert term.
  - **Run `all_v3`:** `--init all_v2/model_900 --bc-steps 3e6 --bc-reg 1.0`, otherwise as `all_v2`.
  - Acceptance: building / dst agreement well above 90 % (`imitation.py`), and greedy play winning for all three houses.
- **`all_v3` after balanced BC** (`model_300`): agreement verb 98.9 %, **building 98.9 %** (was ≈ 60 %), unit 100 %, src 99.7 %, **dst 67.9 %**.
  - Greedy on 144 games: 58 % (Atreides 42 / Harkonnen 80 / Ordos 48 %); before it was 30 % with Atreides 4 and Harkonnen 2 %. The factory defect is gone.
  - Sampled 144-game gate: 74 / 72 / **83** / 76 % (checkpoints 100-400).
- **Target head given distance / position inputs** (`model.py: dst_logits`).
  - The target head's 1×1 convolutions scored each cell from its own features plus a one-hot of the source cell, so it could not measure distance to the squad. It now also gets each cell's distance to the source cell and its x / y position (all / G).
  - `Policy.load_compatible` loads earlier checkpoints with the new input weights at zero. Checked: the loaded model's target logits equal the old model's exactly (max difference 0.0). `train.py --init`, `evaluate.py` and `imitation.py` use it.
  - **Run `all_v4`:** `--init all_v3/model_300 --bc-steps 3e6 --bc-reg 1.0`, otherwise as before.
  - **Results:**
    - `model_100` (still in BC): 144-game gate **92.4 %** (133 / 5 / 6). **On 432 games 85 %** (368 / 33 / 31; Atreides 83 / Harkonnen 82 / Ordos 90 %), the best confirmed agent so far; the teacher is at 91 %.
    - `model_300` agreement: verb 99.0 / building 99.1 / unit 100 / src 99.8 / **dst 68.9 %** (barely moved; NLL 0.80 → 0.74). Greedy on 144 games: **80 %** (Atreides 83 / Harkonnen 74 / Ordos 84 %), up from 58 %.
    - The target head is still the one imitation gap. A possible remaining cause is ties: the teacher's "nearest enemy building" is chosen per tile and then rounded to a cell. Next diagnosis: split dst agreement by case (visible enemy building vs mirror-of-base fallback).
    - **PPO degrades the copied policy again:** BC checkpoints 100-300 scored 92.4 / 88.2 / 87.5 %; the first PPO checkpoints 77.1 / 82.6 %, with losses 5-6 → 12-21 per 144 games, even at `bc_reg` 0.97. Every run so far shows this pattern; the best agents come straight out of BC.
- **Run `all_v5`:** longer BC, then cautious PPO.
  - `--init all_v4/model_300 --bc-steps 6e6`, then PPO with `--lr 5e-5 --clip 0.1 --epochs 1` (5× smaller steps, tighter trust region, one pass per batch), `bc_reg` 1.0, finishing reward.
  - Promotion only after a 432-game confirmation that beats the current best (85 %, `all_v4/model_100`).
- **`all_v5` results (432 games each):**

  | Checkpoint | Phase | Win rate | Atreides | Harkonnen | Ordos |
  |---|---|---|---|---|---|
  | 100 | BC | 86.3 % | | | |
  | 200 | BC | 88.4 % | | | |
  | 300 | BC | 87.0 % | | | |
  | 400 | BC | 85.6 % | | | |
  | 500 | BC | 87.0 % | | | |
  | **600** | BC | **88.7 %** (383 / 21 / 28) | 90 % | 81 % | 95 % |
  | 700 | BC | 87.7 % | | | |
  | 800 | PPO | 83.3 % | | | |
  | 900 | PPO | 79.9 % | | | |

  - Cautious PPO (lr 5e-5, clip 0.1, 1 epoch) still degrades the policy: losses 21 → 50 per 432 games.
  - Meanwhile the training-time rollouts reported 91 % won / 6 % lost, an **unexplained train/eval mismatch** to resolve before PPO results can be trusted.
  - The 144-game gate on seeds 910000001 read 7-9 points high twice (92.4 → 85, 95.1 → 86); the gate now evaluates 432 games on seeds 920000001 directly.
- **Stage 1 promoted (owner's decision):** `all_v5/model_600` → `runs/stage1_all_easy10500.pt`, 88.7 % vs the teacher's 91 % (the 90 % gate is waived: within 2.3 points of the teacher, which caps imitation). Run stopped.
- **Next:**
  1. Explain the train/eval mismatch.
  2. Diagnose Harkonnen (`imitation.py --house 1`).
  3. Then the next stage (Easy at 5,000, or Normal at 10,500 per curriculum v2).
- **Train/eval mismatch: correction (v1.30).** The v1.29 explanation was wrong.
  - In steady state every env slot plays an i.i.d. sequence of games, so the last 200 finished training games are an unbiased sample. The length weighting added to `train.py` in v1.29 over-weighted long games: `ppo_pure`'s log read 61 / 15 / 25 % while its checkpoints evaluate at 84-86 %. It is reverted.
  - The evaluator fix (a fixed number of games per slot) is still right but changes little: the first-N bias only arises when all slots start together and the evaluation stops early (`model_600`: 88.7 → 89 %).
  - **The real mismatch was mostly comparing different checkpoints.**
    - The 91 % training rate was logged at update ~1720, while the evaluations stopped at checkpoint 900 (80-81 %).
    - Evaluated directly, `all_v5/model_1700` is **85 %** (368 / 27 / 37; Atreides 87 / Harkonnen 80 / Ordos 88 %).
    - The remaining 85 % vs 91 % gap is training-time games played by slightly older policies plus ±2-3 points of noise on 200 games. Decisions use evaluation only.
  - **What holds:** cautious PPO dips (80 % at 900), recovers to about 85 %, and does not reach the BC model's 89 %.
- **Decision (owner): copying-only stages.** PPO after BC settled ~4 points below BC in every run, with or without reward shaping, so stages from 2 on use pure behaviour cloning of the teacher in each new setting (`--bc-steps = --total`). `ppo_pure` was stopped at 6M steps (84-86 %).
  - **Gate for copying-only stages:** within 3 points of the teacher in the same setting, on 432 unbiased games. Copying cannot exceed the teacher, so the v2 "teacher + N" gates no longer apply.
  - **Stage 2 run `bc_easy5000`:** `--init stage1_all_easy10500 --credits 5000 --house -1 --bc-steps 6e6 --total 6e6 --lr 5e-5`. Teacher at Easy 5,000: 65 % (432 games), so the gate is ≥ 62 %.
  - Baseline: the stage 1 model at 5,000 credits wins only **12 %** (51 / 343 / 38; Atreides 13 / Harkonnen 1 / Ordos 20 %) against the teacher's 65 %. Its play is tuned to the 10,500 start; the copying stage has to re-learn the teacher's lower-credit decisions.
  - **Result (432 games each, checkpoints 100-700):** **62.3** / 57.6 / 53.2 / 60.2 / 55.1 / 52.3 / 61.3 %. `model_100` (269 / 119 / 44; Atreides 56 / Harkonnen 59 / Ordos 70 %) passes the ≥ 62 % gate and is promoted as `runs/stage2_all_easy5000.pt`.
    - Longer copying did not help: the checkpoints scatter between 52 and 62 %, with Harkonnen the most variable (38-60 %).
  - **Stage 3 (Normal at 10,500):** teacher **31 %** (132 / 262 / 38), built-in AI in our seat **21 %** (90 / 95 / 247), on 432 unbiased games. Gate ≥ 28 %.
    - Run `bc_normal10500`: `--init stage2_all_easy5000 --difficulty 1 --credits 10500 --house -1 --bc-steps 6e6 --total 6e6 --lr 5e-5`.
    - **Result (432 games each, checkpoints 100-700):** 33.6 / **40.7** / 36.1 / 37.3 / 31.2 / 34.3 / 33.6 %. `model_200` (176 / 211 / 45; Atreides 37 / Harkonnen 36 / Ordos 47 %) is promoted as `runs/stage3_all_normal10500.pt`.
    - **The agent beats its teacher by ~10 points**, beyond the ±2-3 points of noise; every checkpoint is ≥ the teacher.
    - Hypothesis, not yet tested: sampling varies the teacher's deterministic play, which the Normal AI may exploit. Testing greedy vs sampled on the same games would show it.
    - Longer copying again drifts down after ~1.5M steps.
  - **Stage 4a (Normal at 7,500):** teacher **13 %** (58 / 342 / 32), built-in AI in our seat **6 %** (26 / 188 / 218), 432 games. Gate ≥ 10 %.
    - Run `bc_normal7500`: `--init stage3_all_normal10500 --difficulty 1 --credits 7500 --house -1 --bc-steps 6e6 --total 6e6 --lr 5e-5`.
    - Later steps: 6,250, then 5,000 (teacher 9 % at Normal 5,000, v1.18 measure).
    - **Result (432 games each, checkpoints 100-700):** 16.4 / 17.6 / 16.9 / 15.3 / 16.4 / 16.9 / **20.1** %. All checkpoints beat the teacher's 13 %.
    - `model_700` (87 / 314 / 31; Atreides 25 / Harkonnen 16 / Ordos 20 %) is promoted as `runs/stage4a_all_normal7500.pt`.
  - **Stage 4b (Normal at 6,250):** teacher **13 %** (55 / 352 / 25), built-in AI in our seat **6 %** (28 / 250 / 154), 432 games. Gate ≥ 10 %.
    - Run `bc_normal6250`: `--init stage4a_all_normal7500 --credits 6250`, otherwise as 4a.
    - **Result (432 games each, checkpoints 100-700):** 13.2 / 12.0 / **13.9** / 9.3 / 13.0 / 12.7 / 11.8 %.
    - `model_300` (60 / 352 / 20) is promoted as `runs/stage4b_all_normal6250.pt`. Level with the teacher; no margin this time.
  - **Stage 4c (Normal at 5,000):** teacher **15 %** (64 / 342 / 26), built-in AI in our seat **3 %** (13 / 334 / 85), 432 games. Gate ≥ 12 %.
    - The teacher is no worse than at 6,250 (the v1.18 9 % was a 144-game Atreides-only measure).
    - Run `bc_normal5000`: `--init stage4b_all_normal6250 --credits 5000`, otherwise as 4a.
    - **Result (432 games each, checkpoints 100-700):** 16.2 / 16.4 / 15.5 / 12.5 / **18.8** / 15.7 / 14.1 %.
    - `model_500` (81 / 327 / 24; Atreides 20 / Harkonnen 12 / Ordos 23 %) is promoted as `runs/stage4c_all_normal5000.pt`.
  - **Normal stages complete:** the agent wins about one game in five against Normal at the original 5,000 credits, where the game's own AI in our seat wins 3 %.
  - **Stage 5 reference (Hard at 10,500, 432 games):** teacher **7 %** (30 / 388 / 14), built-in AI **1 %** (5 / 316 / 111).
    - Copying can at best land a few points above the teacher, so the curriculum-v2 target of ≥ 25 % is out of reach without Phase 4a/5.
    - **Run `bc_hard10500`:** `--init stage4c_all_normal5000 --difficulty 2 --credits 10500 --house -1 --bc-steps 6e6 --total 6e6 --lr 5e-5`. Gate ≥ 4 %.
    - **Result (432 games each, checkpoints 100-700):** 4.4 / 3.9 / 3.9 / **5.3** / 5.1 / 4.2 / 3.5 %; all within ±1 point (one standard error) of each other.
    - **Selection check:** picking the best of 7 on the same games inflates the score, so the top two were re-scored on fresh games (`--seed 930000001`): `model_400` **6.0 %** (26 / 390 / 16), `model_500` 2.8 %. `model_400` passes and is promoted as `runs/stage5_all_hard10500.pt`.
    - The same fresh-game re-score of every earlier promoted model (`runs/fresh_seed.log`) confirms them: 62.5 / 42.4 / 20.8 / 14.1 / 17.4 % for stages 2 / 3 / 4a / 4b / 4c (selection scores 62.3 / 40.7 / 20.1 / 13.9 / 18.8 %).
    - (Superseded by the paired check: these margins compared the agent's fresh-game scores with teacher scores from different games.)
    - Promotion rule from here: re-score the selected checkpoint on fresh games before promoting.
    - **Paired teacher reference:** `rl_env_test` now takes `--seed` and `--envs`, so `--seed 930000001 --envs 72` plays exactly the games `evaluate.py --seed 930000001 --envs 72` plays. The status table at the top is the paired comparison; it replaces the margins above, which compared different game sets.
  - **Unbiased re-measure (432 games, Easy 10,500, random house):**

    | Player | Won / lost / time limit | Win rate | Atreides | Harkonnen | Ordos |
    |---|---|---|---|---|---|
    | Teacher | 390 / 17 / 25 | 90 % | | | |
    | Built-in AI | 378 / 2 / 52 | 88 % | | | |
    | **`model_600` (stage 1)** | 385 / 17 / 30 | **89 %** | 90 % | 84 % | 94 % |
    | `model_900` (PPO) | 349 / 44 / 39 | 81 % | 83 % | 72 % | 87 % |
- **Harkonnen is not an imitation problem.** On the promoted model, by house:

  | House | Verb | Building | Src | Dst |
  |---|---|---|---|---|
  | Harkonnen | 98.7 % | 98.6 % | 99.8 % | **86.1 %** (the best of the three) |
  | Ordos | 99.7 % | 99.7 % | 100 % | 69.7 % |

  Harkonnen's lower rate follows the teacher's own (86 % for Harkonnen in the v1.21 per-house measure).
- **Run `ppo_pure`:** does the reward shaping drag PPO down?
  - `--init stage1_all_easy10500 --anneal-shaping 1` (shaping 0 after the first rollout), no finishing reward, `--lr 5e-5 --clip 0.1 --epochs 1 --bc-reg 1.0`, 15M steps.
  - Evaluated on 432 unbiased games per checkpoint. If it holds or improves on 89 %, the shaping terms were the cause.

Reproduce Phase 3:
```sh
cmake --build build --target d2k_rl_c
cd tools/rl && uv sync --python 3.12 && cd ../..
uv run --project tools/rl python tools/rl/train.py --name easy_bc --difficulty 0 --credits 10500 --bc-steps 3e6 --total 3e6
uv run --project tools/rl python tools/rl/train.py --name easy_ppo --difficulty 0 --credits 10500 --init tools/rl/runs/easy_bc/model.pt --total 40e6
uv run --project tools/rl python tools/rl/evaluate.py tools/rl/runs/easy_ppo/model.pt --episodes 48
```

## 12. Phase 4a: AlphaStar-style entity interface (in progress)

**Goal:** close the gap to AlphaStar's interface, alongside the v1 macro/squad actions, which stay for comparison and as BC expert targets.

**Gap today:**
- Map planes and scalars only.
- Squad actions over grid cells.
- No unit list, no per-unit or per-target selection.
- A partial command set.

### 12.1 Observation: entity list (new `d2k_buffers.entities`, `entity_mask`)
- Up to **E = 256 entities** per env: own units and buildings, plus enemy units and buildings visible through the agent's shroud. When there are more, own entities come first, then the nearest enemies.
- Per entity, float32 × ~24 features:
  - side (own/enemy), unit or building, template type, unit class
  - tile x/y (normalized) and sub-tile offset, health fraction
  - `UnitState`, facing, armed flag, current target type, attack-move flag, selected-by-last-action
  - harvester load, building build-up/selling/repairing/primary
  - weapon cooldown (`reloadDelay`), and the entity's pool slot (for the action mapping)
- `entity_mask[E]` marks valid rows. A stable `entity_id[E]` (side, slot, `timeAdded`/type) lets the trainer track units across steps.
- Map planes and scalars stay. The map encoder and the entity encoder are fused, as in AlphaStar.

### 12.2 Actions: autoregressive with pointer heads
`[verb, building, unit_type, selected_units (≤ 16 pointers into E), target_entity (pointer), target_cell]`

- **New verbs** (mapped to existing `World::order*`):

  | Verb | Order |
  |---|---|
  | `attack_unit` / `attack_building` | `orderAttackUnit` / `orderAttackBuilding` |
  | `move`, `attack_move` | per selected unit |
  | `stop`, `guard` | — |
  | `harvest` | move onto spice / `orderDockAtRefinery` |
  | `repair_unit` | `orderRepairUnit` |
  | `deploy` | `canDeploy`: MCV, Devastator, thumper |
  | `cancel_building`, `cancel_unit`, `cancel_upgrade` | — |
  | `set_primary` | — |
  | `set_rally` | `orderSetRallyPoint` |
  | `starport_pick` / `purchase` / `cancel` | — |
  | turret `attack` | `orderBuildingAttack*` |

- **Unit selection** works like AlphaStar's: a pointer network samples up to 16 units, one at a time, with an "end selection" token. It is masked to own entities that can carry out the verb.
- **Target entity** is a pointer over visible enemy entities (or own ones, for repair/dock), masked by verb.
- **Target cell:** a fine grid (S = 4G, the same as v1) or the exact tile via a second, offset head.
- **Delay head:** "act again in 1-8 ticks" instead of a fixed K = 8. This saves decisions while idle and adds precision in fights, like AlphaStar's delay.
- **Masks:** every pointer and head is masked by the same game legality checks as v1. Acceptance: still 0 rejected actions.

### 12.3 Model
- **Entity encoder:** transformer (2-3 layers, 64-128 wide) over E.
- **Spatial encoder:** the v1 patch-conv. Entity embeddings are scattered onto the map so the two views share information.
- **Core:** LSTM over decisions. This covers hidden state such as the scripted expert's timers, which today makes greedy play fail (§11).
- **Heads:** verb → item / unit type → selected units (pointer, autoregressive) → target entity (pointer) → target cell → delay.
- **Throughput risk:** the transformer and LSTM on MPS. Target ≥ 2k agent-steps/s. If it is too slow, cut E to 128 and the encoder to 2 layers.

### 12.4 Training path
1. **BC from the v1 scripted expert**, re-expressed in entity actions (its squads become explicit unit selections).
2. **BC from built-in-AI games:** log the AI's own `orders_` for side 0 in `builtin_agent` mode. These are the "replays" we have, in place of human replays: the AI issues per-unit orders directly into the same queue.
3. **PPO with the expert-NLL regulariser** (the same recipe as §11) through the Phase 3 curriculum.
4. **Phase 5 league:**
   - main agent;
   - main exploiters that train only against the current main agent;
   - league exploiters that train against the whole pool;
   - the built-in AI (Easy / Normal / Hard) as fixed members;
   - opponents sampled by win rate (prioritised fictitious self-play, PFSP).

### 12.5 Engine and C ABI work
- Entity extraction and pointer → order mapping live in `src/rl/env.cpp` (read-only over `World`; engine untouched).
- An order log for built-in-AI BC: a read-only `World::pendingOrders()`-style accessor (or a hook in `processOrder`) so the env can copy side 0's AI orders. This is the only engine-facing addition and keeps the save format and hash unchanged.
- `d2k_spec` gains `max_entities`, `entity_features` and `max_selected`; `d2k_buffers` gains `entities`, `entity_mask`, `entity_ids` and per-pointer masks.
- Per-side fog for Phase 5: compute a visibility plane per side in the env from unit and building `sightRadius` (`World` keeps shroud only for `mySide`).

### 12.6 Acceptance
- 0 rejected actions; determinism across threads; ≥ 2k agent-steps/s on the Mac.
- BC (entity interface) at the stage-1 model's level vs Easy at 10,500 credits (89 %, 432 games).
- After PPO, it beats the best v1 checkpoint head-to-head on the Phase 3 curriculum (same seeds, sampled play).
- Micro check: on a scripted 10-vs-10 tank battle scenario, focus fire with `attack_unit` beats squad attack-move.

### 12.7 Milestone 1 (layout 3, started v1.41)
Owner: "proceed with the next phase". Milestone 1 builds the interface and copies the teacher through it; going past the teacher comes with milestone 2 (micro scenario, then RL).

**Decisions (simplifications of §12.1-12.3, to revisit after milestone 1):**

| Item | §12 plan | Milestone 1 |
|---|---|---|
| Entities | E = 256 | **E = 128**, own units first but at most 96 of them (v1.44), F = 24 |
| Unit selection | autoregressive pointer, ≤ 16 units | **per-entity Bernoulli bits** masked to eligible own units; simpler and one forward pass |
| Verbs | full command set | `sel_move`, `sel_attack_move`, `sel_attack` (target pointer), `sel_stop`; v2 squad verbs masked off |
| Delay head | 1-8 ticks | **not yet** (K = 8) |
| Entity → map scatter | yes | **not yet**: masked mean + max pool joins the core |
| Model | transformer 2-3 layers, 64-128 wide | 2 layers, 64 wide, 4 heads |

- Action vector: `[verb, building, unit, src, dst, target, sel_0..sel_127]` (6 + E int32). Masks add a target row and a select row per verb.
- **Teacher equivalence:** the teacher issues `sel_attack_move` with exactly the units its old squad order moved. Acceptance: identical results on the paired games (Hard 10,500: 25 / 396 / 11; Normal 5,000: 74 / 334 / 24).
- **Then:** BC through the entity heads from the stage checkpoints (layout-2 weights load where shapes match), re-running the copying curriculum to check nothing is lost. Milestone 2 adds the focus-fire micro scenario and RL.
- **Equivalence results (paired games, seed 930000001):** the layout-3 teacher equals the layout-2 teacher exactly in all four settings checked: Easy 10,500 380 / 20 / 32, Normal 10,500 144 / 243 / 45, Normal 5,000 74 / 334 / 24, Hard 10,500 25 / 396 / 11. Easy 10,500 is the richest setting (most own units), so entity ordering and the E = 128 cut do not change play.
- **Layout-2 checkpoints stay measurable:** a worktree of `e5d0a36` (last layout-2 commit) builds the old library, and its own `tools/rl` evaluates old checkpoints on the same games (the engine is unchanged, so seeds give the same games). Stage 1 there: **378 / 21 / 33 = 87.5 %** (teacher 88.0 %).
- **Milestone 1 gate:** the entity-interface BC model within 3 points of stage 1 on these paired games, i.e. **≥ 84.5 %**, judged after a fresh-seed re-score of the selected checkpoint.
- **Milestone 1 result:** `m1_easy10500` (copying teacher v1, 6M steps) scored 79.2 / 87.0 / 84.7 / 86.1 / 87.3 / **89.1** / 87.5 % for checkpoints 100-700 (seed 920000001). `model_600` re-scored on the paired games: **375 / 22 / 35 = 86.8 %**, vs stage 1's 87.5 %. **Passes the ≥ 84.5 % gate**; training ran at ~2,200 steps/s (≥ 2k). The entity interface copies the teacher as well as the old one.
- **Entity slots (v1.44):** with own units listed first, a 128+ unit army pushed every own building and enemy out of the list (4 of 72 teacher-v2 games at Easy 10,500, none at Normal or Hard). Own units now take at most 96 slots. Paired teacher results: Normal 10,500 unchanged, Easy 10,500 one game different.

### 12.8 Teacher v2 (v1.43; owner: "investigate the teacher's Harkonnen games and fix it", then "do the recommended order" for all houses)
**Diagnosis** (per-game timelines, all houses, 72 games each, recorded with `tools/rl`'s binding):
- **Harkonnen at Easy 10,500:** in 10 of 72 starts the MCV never deployed (a neighbour tile occupied or unbuildable). 7 of those 10 were lost, 3 ran out of time. Other Harkonnen games lost 1. The built-in AI as Harkonnen wins 93 %, so the house was never the problem.
- **Normal 5,000 and Hard, all houses:** always exactly 2 harvesters, never replaced (0.1-0.5 left at the end of a loss). The army peaked at ~11 armed units. The enemy reached the base at 9-12k ticks and the first building fell ~1k ticks later, usually before the 10-unit attack threshold.
- **Time-limit games after the economy/defence fixes:** 100+ armed units with no enemy building in sight. The offensive aimed at the mirror of the own base and stopped there, while the opponent's last buildings sat in shroud. A sandworm near the base counted as a permanent threat.

**Changes (`src/rl/scripted.cpp`, still a pure function of the observation):**
1. An MCV that cannot deploy where it stands moves to the nearest cell whose centre has a free buildable 3×3 block (the built-in AI's `dealWithMcv`).
2. Harvesters first in unit production: two per refinery, up to 6, which also replaces lost ones.
3. Base defence: the armed enemy unit nearest the base (≤ 12 tiles; sandworms excluded) draws every own armed unit that is neither moving nor fighting. The offensive waits while a threat is present.
4. Offensive target: a visible enemy building; else the mirror of the own base while it is unexplored; else the nearest shrouded tile.

**Results (paired games, seed 930000001, 432 games, random house; wins / losses / time limit):**

| Setting | Teacher v1 | MCV fix only | **Teacher v2** | Built-in AI in our seat |
|---|---|---|---|---|
| Easy 10,500 | 380 / 20 / 32 = 88.0 % | 91.9 % | **423 / 0 / 9 = 97.9 %** (v1.44 entity cap; 424 / 0 / 8 before) | — |
| Easy 5,000 | 66.9 % | 71.1 % | **335 / 54 / 43 = 77.5 %** | 45.4 % |
| Normal 10,500 | 33.3 % | 36.8 % | **268 / 102 / 62 = 62.0 %** | 19.2 % |
| Normal 7,500 | 16.0 % | 19.0 % | **128 / 246 / 58 = 29.6 %** | 9.0 % |
| Normal 6,250 | 13.4 % | 14.6 % | **84 / 293 / 55 = 19.4 %** | 6.0 % |
| Normal 5,000 | 17.1 % | 18.3 % | **87 / 281 / 64 = 20.1 %** | 2.8 % |
| Hard 10,500 | 5.8 % | 6.7 % | **51 / 307 / 74 = 11.8 %** | 1.2 % |

- Each change was kept only after the same paired games showed it helped. The shroud target first went to the nearest unexplored tile, which cost Normal 5,000 wins (66 vs 87); mirror-first fixed that.
- Per house at Normal 10,500 (144 games each): Atreides 49 %, Harkonnen 71 %, Ordos 66 %. **Atreides is now the weakest house.**
- Remaining failure mode (not yet scripted): at Normal the army still arrives in waves and games grind on with steady losses. Candidates: gathering one army before attacking, factory upgrades and a better unit mix.
- **Consequence:** every copied model (stages 1-5, `m1_easy10500`) learned teacher v1. The copying curriculum restarts from teacher v2 on the entity interface; gates are re-derived from the v2 numbers above.


### 12.9 Teacher v3 (v1.45; owner: "script the remaining teacher gaps first")
**Changes tried** (paired tuning games, seed 930000001; wins of 432):

| Change | Easy 10,500 | Normal 10,500 | Normal 5,000 | Hard 10,500 | Kept |
|---|---|---|---|---|---|
| Teacher v2 | 423 | 268 | 87 | 51 | — |
| Gather, then attack in waves of 8 | 426 | 226 | 67 | 22 | no |
| **Gather, then attack in waves of 12** | **427** | **301** | **102** | **48** | **yes** |
| Gather, then attack in waves of 16 | 428 | 276 | 95 | 50 | no |
| + factory upgrades at 1,500+ credits | 420 | 163 | 103 | 21 | no |
| + unit mix (fewer of the two priciest types) | 427 | 301 | 102 | 48 | no (no effect) |

- **Gathering:** idle armed units within 15 tiles of the base move to a rally point 8 tiles from the base centre towards the enemy. Once 12 idle units stand within 5 tiles of it, they attack-move together to the §12.8 target. Idle units out in the field (after a fight) keep attacking towards the target nearest them. This replaces v1/v2's per-cell squads, which left as soon as 10 armed units existed and arrived in waves.
- **Upgrades** cost 1,500+ credits early and delay the army; dropped. The mix rule never changed a choice.
- **Houses at Normal (144 games each, tuning seed):** 10,500: Atreides 71 % (49 % in v2), Harkonnen 69 %, Ordos 69 %. 5,000: 24 / 31 / 33 %; the built-in AI is also weakest as Atreides there (1 / 4 / 3 %). No house-specific rule.

**Held-out validation** (seed 940000001, never used for tuning; 432 games, random house):

| Setting | Teacher v1 | **Teacher v3** | Built-in AI in our seat |
|---|---|---|---|
| Easy 10,500 | 387 / 20 / 25 = 89.6 % | **427 / 0 / 5 = 98.8 %** | 88.0 % |
| Easy 5,000 | 66.0 % | **305 / 55 / 72 = 70.6 %** | 44.9 % |
| Normal 10,500 | 32.9 % | **282 / 47 / 103 = 65.3 %** | 19.2 % |
| Normal 7,500 | 12.0 % | **131 / 198 / 103 = 30.3 %** | 7.6 % |
| Normal 6,250 | 10.9 % | **98 / 253 / 81 = 22.7 %** | 3.9 % |
| Normal 5,000 | 14.1 % | **103 / 237 / 92 = 23.8 %** | 3.0 % |
| Hard 10,500 | 3.9 % | **57 / 247 / 128 = 13.2 %** | 1.2 % |

- The gains hold on held-out games. Teacher v3 roughly doubles the win rate at every Normal setting and triples it at Hard.
- **Fairness:** the teacher acts only through the agent's interface and observation (shroud-limited planes, visible entities, own scalars) plus static template data. The strategy is hand-written, though: a model that copies it shows the interface can learn it, not that the agent discovered it. Claims of learned play wait for RL that improves on the teacher.
- **Curriculum v3 (running):** `tools/rl/curriculum.py --prefix v3 --init runs/m1_easy10500/model_600.pt` trains the seven stages in order, 6M copying steps each. It scores every checkpoint on the selection games (seed 920000001) while training runs, then re-scores the best on the held-out games (seed 940000001). It promotes `runs/v3_<stage>.pt` only within 3 points of the teacher's held-out rate above, and stops at the first failure. One line per stage in `runs/v3_curriculum.log`.

### 12.10 Rare orders in copying (v1.47)
- **Curriculum v3, stage 1 (`v3_easy10500`):** checkpoints 100 / 200 / 300 scored 49.1 / 52.1 / 56.7 % (selection games) against the 95.8 % gate. Most failures were time-limit games (130-173 of 432); few were losses.
- **Diagnosis:**
  - Sampling is not the cause: checkpoint 200 played its most likely action at 59 % (144 games).
  - Per-order agreement (`imitation.py`): every other order type was copied 98-100 % of the time. But the teacher's **move to the rally point** (4.0 % of decisions) matched only **4 %** at checkpoint 200 and 66 % at ~4.5M steps. **Attack together** (1.8 %) matched 25 % and then 40 %. Noop and repair are 90 % of decisions and dominate the loss, so the army stayed home.
- **Fix 1 (owner's choice):** `train.py --verb-balance 0.5` weights each decision by (batch share of the teacher's order type)^-0.5, normalised to mean 1, in the head-balanced imitation loss. The curriculum driver passes it by default. The v3 run was stopped at 5.8M steps; curriculum **v3b** restarts stage 1 from `m1_easy10500/model_600`.
- **v3b stage 1 failed:** selection 40.0 / 52.1 / 66.0 / **83.6** / 75.2 / 75.7 / 66.0 % for checkpoints 100-700. `model_400` held-out: 360 / 45 / 27 = 83.3 %, below the 95.8 % gate; the driver stopped.
  - Agreement shows why: `model_700` copies the gather orders *better* than `model_400` (rally move 80.4 vs 66.6 %, attack together 60.4 vs 50.1 %), but agrees less on "noop" (95.7 vs 97.8 %) and plays worse.
  - The weighting taught *how often* to issue these orders, not *when*. When depends on whether a unit is idle and away from the rally point, and whether 12 idle units stand there, which the model must infer from raw positions.

### 12.12 Layout 4: the teacher's decision inputs in the observation (v1.53)
- **Fix 2:** the env exposes the teacher's gather-and-defend geometry. The constants move to `env.hpp` `namespace rally` (kDist 8, kRadius 5, kBaseRadius 15, kDefendRadius 12, kWave 12), shared by env and teacher.
  - Entity slots 20-22 for own units: distance to the rally point / obsSize, idle-armed-squad-unit-at-rally flag, within-base-radius flag.
  - Scalars 215 (idle armed units at the rally point / 12) and 216 (visible armed non-sandworm enemy within 12 tiles of the base centre).
  - All are 0 without own buildings (tank battle; before the MCV deploys).
- **Checks:**
  - Teacher unchanged (Normal 10,500 301 / 51 / 80, Easy 10,500 427 / 0 / 5); ctest 4/4; `rl_env_test` passes.
  - Over 3,000 steps × 72 games (Normal 10,500) the features match the teacher's decisions: rally count ≥ 12 at all 250 wave launches; none of the units in 8,149 rally moves flagged at rally; 1,329 defensive attack orders with the threat flag on.
- Layout version 4. `--init` from layout-3 checkpoints loads every tensor (shapes unchanged) with a warning. The battle runs keep the layout-3 `build-dev` library.
- **Curriculum v3c:** `curriculum.py --prefix v3c --init runs/v3b_easy10500/model_400.pt` (verb balance 0.5 as in v3b).
  - The first launch was stopped after seconds. `load_compatible` copies same-shaped tensors verbatim, so the input weights of slots 20-22 and scalars 215-216 were still at their random initialisation (their inputs were always 0 in layout 3).
  - `--init` from a layout < 4 checkpoint now zeroes those columns (`Policy.zero_inputs`), so the new features start with no effect. Checked: changing them moves the value output by 0.0, changing feature 19 by 0.095. Relaunched.

### 12.11 Milestone 2: tank battle micro scenario (v1.48)
Owner: "start milestone 2". Purpose: train per-unit skills the teacher never shows (it never uses `sel_attack`, so the target head has no training signal; it selects only whole groups).
- **Scenario** (`d2k_cfg.scenario = 1`, appended config fields `scenario`, `battle_units` = 10, `opponent`; default 0 = skirmish, bit-identical):
  - The skirmish world for the episode seed is cleared through public `World` API (all buildings and units destroyed), the built-in AI is off for both sides and the map is revealed.
  - 10 Atreides combat tanks per side spawn in mirrored clusters on rock, with the location varying with the seed.
  - Side 1 is scripted in the env: opponent 0 attack-moves its idle units to the agent's centroid; opponent 1 focus-fires the agent's weakest tank.
  - Episodes end on elimination or at `max_ticks`. Reward: ±1 outcome plus shaping × (enemy HP destroyed − own HP lost) / starting HP. Same layout-3 observation and actions.
  - Scripted micro baselines through the teacher (`rl_env_test --scenario 1 --micro attackmove|focus --opponent 0|1`).
- **Micro check (§12.6), 432 games each, seed 930000001:**

  | Agent \ opponent | attack-move | focus fire |
  |---|---|---|
  | attack-move | 240 / 192 = 55.6 % | 102 / 330 = 23.6 % |
  | focus fire | **326 / 106 = 75.5 %** | 188 / 244 = 43.5 % |

  - Focus fire beats attack-move by ~20 points from either side, so targeting is worth learning.
  - The mirror match-ups are not exactly 50 % (55.6 % and 43.5 %): the sides are not perfectly symmetric (order processing or placement). Compare policies against the same opponent, not against 50 %.
- Checks: full games unchanged (teacher v3 Normal 10,500 301 / 51 / 80, Easy 10,500 427 / 0 / 5); ctest 4/4; battle deterministic on 1 vs 12 threads with 0 rejected random actions; ~100k random steps/s.
- **Step 2: battle PPO.**
  - Baselines on the selection games (seed 920000001): attack-move 253 / 179 = 58.6 %, focus fire 334 / 98 = 77.3 %. Target: beat 77.3 % there, then confirm on seed 930000001 (focus fire 75.5 %).
  - `--bc-reg 0` on purpose: in the battle the teacher is plain attack-move, the baseline to beat.
  - **`battle_ppo1` (from `m1_easy10500/model_600`, `--ent 0.001`) collapsed:** by update 10 it won 1 % (lost 98 %), with entropy, policy loss and KL all 0.000. The copied skirmish policy is near-deterministic and mostly "noop"/"repair", so it idles while the enemy attacks and PPO has nothing to learn from. Stopped.
  - **`battle_ppo2`** (fresh model, `--ent 0.01`): explored (entropy 9 → 1.9) but stalled. The return improved −1.54 → −1.26 by update 40, then flat. The first checkpoint won 4 / 432 = 0.9 %. **Doing nothing wins 5 / 432**: idle tanks lose, and random exploration almost never produces a coordinated attack. Stopped at ~0.8M steps.
  - **`battle_bc1` (running), copy then improve, as AlphaStar did:** `--micro 1 --bc-steps 2e6 --total 6e6 --verb-balance 0.5 --ent 0.003 --bc-reg 0`, from `m1_easy10500/model_600`. It copies scripted focus fire for 2M steps, which also trains the target head the full-game teacher never uses, then 4M PPO steps. The teacher's games in the copy phase win 78-79 %, confirming the focus-fire teacher is active.
  - New: `train.py --micro 0|1` picks the battle teacher (`d2k_scripted_set_micro`, bound in Python only when the library has it).
  - **`battle_bc1` results (432 battles vs opponent 0):** copy phase: checkpoint 100 71.8 %, checkpoint 200 75.9 % (selection set). After ~50 PPO updates, checkpoint 300: **348 / 84 = 80.6 %** (selection, focus fire 77.3 %) and **341 / 91 = 78.9 %** on held-out seed 930000001 (focus fire 326 / 106 = 75.5 %).
    - Third, untouched set (seed 950000001): attack-move 259, focus fire 335, checkpoint 300 **358** of 432. All sets are paired (same episode seeds and env count for scripted players and the model). Total over 1,296 battles: **80.8 % vs focus fire 76.8 % (+4.0 points)**, ~2.5 standard errors even unpaired. Conclusion: PPO after copying improved on the hand-written focus-fire player. The final pick is still re-checked after the run.
    - **Checkpoint 400 dropped to 226 / 206 = 52.3 %.** It reproduced exactly, so it is not an evaluation artefact; with the most likely action it scores 236 = 54.6 % (checkpoint 300: 362 = 83.8 % that way).
      - `model_N` is saved right after update N's optimiser step.
      - Training games average recent episodes, so they show each policy with a lag: 84-89 % up to update 400, **70 % at update 410**, 89 % again at 420.
      - So one bad update at 400, with an **apparent** recovery in the training games by update 420. Those averages use training seeds and are noisy, and no checkpoint exists between 400 and 500; checkpoint 500's selection score is the real test. The logged KL (0.107 at update 400) was the last minibatch only. The log now reports the mean and the maximum over all minibatches (`kl`, `klmax`), to base any early-stop rule on measured drift.
  - **Final battle result:** checkpoints 500 / 600 / 700: 84.0 / **85.2** / 79.9 % (selection). `model_600` on the held-out sets: **368** (seed 930000001) and **369** (950000001) of 432.
    - Held-out total: **737 / 864 = 85.3 % vs scripted focus fire 661 / 864 = 76.5 % (+8.8 points, ~5 standard errors)** and attack-move 499 / 864 = 57.8 %.
    - Promoted as `runs/battle_rl_best.pt`. **The first result where RL clearly goes beyond a hand-written player.**
  - **Does scripted focus fire help in full games? (owner: "run the test"; held-out seed 940000001, 432 games, teacher v3)**

    | Setting | Teacher v3 | + focus fire, before production | + focus fire, after production, idle units only |
    |---|---|---|---|
    | Normal 10,500 | 282 / 47 / 103 = 65.3 % | 106 / 105 / 221 = 24.5 % | 263 / 40 / 129 = 60.9 % |
    | Normal 5,000 | 103 / 237 / 92 = 23.8 % | 28 / 286 / 118 = 6.5 % | 70 / 252 / 110 = 16.2 % |
    | Hard 10,500 | 57 / 247 / 128 = 13.2 % | 9 / 283 / 140 = 2.1 % | 46 / 196 / 190 = 10.6 % |

    - Both hand-written variants score worse everywhere, mostly through more time-limit games. The first variant also blocked production during fights.
      - The second loses fewer games at Hard (196 vs 247) but wins fewer.
      - Why the time-limit games rise (e.g. units pursuing targets instead of advancing) was not measured; it is a hypothesis.
    - What this shows: these two focus-fire rules hurt teacher v3. What it does **not** show: whether the learned battle policy (`battle_rl_best.pt`) helps in full games. That transfer is untested. The experiment code was removed; the teacher is unchanged.
  - **Unresolved slowdown:** the first launch with the default `--bc-reg 0.5` ran at 13 steps/s; the sampled process was waiting on MPS syncs. With `--bc-reg 0` a profiled run (`D2K_PROFILE=1`) did each update in ~5-7 s. A `--bc-reg 0.5` profiled run printed no update within 150 s, but its exit status was lost and it shared the GPU with two other runs. So the regulariser is the working hypothesis, not a confirmed cause. Needs a timed first update with `--bc-reg 0.5` on an idle GPU before PPO in full games (which uses the regulariser).

### 12.13 Layout 5: the teacher's attack target (fix 3, v1.57)
- **Why:** `v3c_easy10500/model_700` copied the gather orders almost perfectly (rally move 99.5 %), but attack launches (83.3 %) and attack destinations (91.8 %) less well. Continuing it for 6M steps (`v3d`) stayed at 87-89 %.
- **Change:**
  - The teacher's target choice (visible enemy building nearest the source; else the mirror of the own base while shrouded; else the nearest shroud) is now one function, `attackTarget()` in `env.cpp`, used by both the teacher and the env.
  - Two new planes (24 → 25 planes, layout 5) mark the target tile with 255. Plane 23 marks it from the rally point (when there is a base). Plane 24 marks it from the centroid of the idle armed squad units out in the field (when there are any).
  - Checkpoints from layout 4 load with zero weights for the new plane channels (`patch.weight` adapted).
- **Checks:**
  - Teacher unchanged (Normal 10,500 301 / 51 / 80; Easy 10,500 427 / 0 / 5); ctest 4/4; `rl_env_test` passes.
  - First check: 2,680 of 2,723 offensive attack orders went to a marked cell. The 43 others had two causes (first guessed as float rounding; that guess was wrong):
    - **27 (rally group, 1 cell off):** a bug in the planes. The mirror-point target is fractional (e.g. 35.69, 34.81); the env truncated it to a tile while the teacher's cell lookup rounds it.
    - **16 (no base left):** the teacher still attacks, aiming from the map centre, but the env only drew the planes when a base existed.
  - Fixed: the tile is rounded, and the planes (and the field centroid) are also computed without a base in a skirmish. The tank battle still has none; the layout-4 entity features stay base-only.
  - After the fix: **2,723 / 2,723** (Normal 10,500), **1,070 / 1,070** (Normal 5,000), **579 / 579** (Hard 10,500). Teacher unchanged (301 / 51 / 80); ctest 4/4.
- **Run `v3e`:** `curriculum.py --prefix v3e --init runs/v3c_easy10500/model_700.pt`; stage 1 gate ≥ 95.8 % held-out. The first launch trained a few minutes on the buggy planes; it was deleted and relaunched on the fixed build.
  - Selection results, checkpoints 100-700: 89.8 / 80.6 / 91.4 / 86.3 / **93.3** / 86.8 / 88.4 %. `model_500` held-out: **403 / 7 / 22 = 93.3 %**, the best stage 1 result so far, but below the 95.8 % gate. Losses fell to 5-9 per 432; the gap is time-limit games.

### 12.14 Why copying stalls: compounding error; DAgger (v1.59)
Owner: "diagnose a few of the time-limit games first", then "implement DAgger and re-run stage 1".
- **Side-by-side games** (72 games, seed 920000001, `v3e/model_100` vs teacher on the same seeds): the model won 62 with 8 time-limit games; the teacher won 67 with 4.
  - In the model's time-limit games the army gathered and then did not launch. Game 18: 12 idle units stood at the rally point from tick 27k to 36k; the teacher won that seed at 15.6k.
  - Game 48: the army (16-19 units) never gathered at the rally point at all.
- **At the teacher's launch moments** (≥ 12 idle units at the rally point), while the model plays its own game: 10,226 such states over 4,000 steps × 72 games.
  - The model's order there: noop 52 %, rally move 34 %, repair 7 %, **attack together 6 %**. When it does launch, the units match the teacher's 108 / 646 times and the destination 531 / 646.
  - The count is high because a missed launch persists: the state repeats.
- **Cause: compounding error.** In copying, the teacher drives and launches at once, so "army waiting at the rally point" appears once per wave and almost never in training. The model's own misses lead to states it has not seen. That is why a lower copying loss stopped turning into wins.
  - Supporting measurement: on games where the model drives, its copying loss is 1.6, against 0.07 on teacher-driven games.
- **DAgger** (`train.py --dagger p`, `curriculum.py --dagger`):
  - Each game is played either by the teacher or by the model's own sampled actions, chosen with probability p when the game starts. A whole game, because per-step mixing would let the teacher undo the mistake on the next step.
  - The labels are always the teacher's action on the visited state.
  - Default 0 (unchanged behaviour).
- **Run `v3f`:** `curriculum.py --prefix v3f --dagger 0.5 --init runs/v3e_easy10500/model_500.pt`. Half the games are driven by the model; stage 1 gate ≥ 95.8 % held-out.
  - Result: **worse.** Checkpoints 100 / 200 / 300 scored 87.7 / 87.5 / 87.5 % (selection), starting from a 93.3 % model; time-limit games rose from 22 to 47. Stopped at ~3.8M steps.
  - Untested explanations: the model's own drifting games may crowd out the teacher's clean ones; labels in stuck states may be inconsistent.
- **Decision (owner): stage 1 accepted at 93.3 % held-out** (`v3e_easy10500/model_500` → `runs/v4_easy10500.pt`), below the 95.8 % gate. The remaining late-game stalls are left for RL, which learns from wins.
- **Curriculum v4** (stages 2-7, no DAgger): `curriculum.py --prefix v4 --init runs/v4_easy10500.pt`. Stage 1 is skipped because the promoted file exists.
## 13. Staying compatible with upstream OpenD2K

The checkout tracks upstream directly (`origin` = `github.com/0x1337c0d3/opend2k`). Upstream evolves the engine (new rules, AI fixes, community features), so RL work must survive `git pull` with minimal conflicts. It must also detect when an update changes how the game plays.

### 13.1 Current coupling (local diff against upstream: 9 files, +108 / −42)
| Kind | Where | Risk on pull |
|---|---|---|
| Engine hooks | `World::setAiEnabled`/`aiEnabled`, `canUnitBeBuilt` made public (`world.hpp`, `ai.cpp`) | small conflicts if upstream edits nearby |
| Thread-safety fix | per-controller AI scratch sink (`ai.cpp`) | genuine bug fix for any multi-world use |
| Refactor moves | `applyMpTilesetOverride` → `formats/mis`, `buildingArtSizes` → `game/world` (frontend `game_data.cpp` now calls them) | **highest:** `game_data.cpp` changes often upstream |
| Build | RL block in `CMakeLists.txt` | conflicts with any CMake edit near it |
| API surface used | `World` order/query functions, `Side`/`Unit`/`Building`/`Cell` fields, `TemplatesBin` | compile errors in `src/rl` only; easy to see and fix |
| Behaviour | AI, combat, economy, the skirmish setup | silent: same API, different game; trained policies drift |

### 13.2 Rules
1. **Engine hooks go upstream.**
   - Offer `setAiEnabled`, the public `canUnitBeBuilt`, the AI sink fix and the two helper moves as one small, generic upstream PR (useful for tools/tests, no behaviour change).
   - Until merged, keep them as a separate commit (`rl: engine hooks`) so a rebase shows exactly what is ours.
   - **No new engine edits** without the same treatment; Phase 4a's order log (§12.5) must be read-only.
2. **All RL code stays out of tree-wide files.**
   - Move the CMake block to `cmake/RL.cmake`, included behind `option(D2K_BUILD_RL ...)`; the top-level diff becomes one `include()` line.
   - `src/rl`, `tools/rl`, `tests/rl_env_test.cpp`, `docs/rl-training-plan.md` are new files only.
3. **One adapter layer.** Only `src/rl/env.cpp`, `sim_data.cpp` and `scripted.cpp` touch engine types. The trainer sees only the C ABI, so engine changes never reach Python.
4. **Versioned interfaces.**
   - `d2k_spec.layout_version` (`D2K_RL_LAYOUT_VERSION`, bumped on any obs/mask/action layout change) and `d2k_engine_rev()` = the git tree ids of `src/game` and `src/formats` + `+dirty` (regenerated every build by `cmake/RLRev.cmake`, so RL-only commits do not move it).
   - `d2k_vec_data_hash()`: SHA-256 over every file the env loads (`bin/*` tables, `Templates.bin`, `DATA.R16`, the map, `_SPAWN.MIS`, `TILEATR`).
   - Checkpoints store all three as `stamps`; `train.py --init/--resume` and `evaluate.py` refuse a layout mismatch and warn on an engine/data mismatch.
5. **Behaviour canary after every upstream pull** (`tools/rl/canary.py`, ~70 s). It compares against `tools/rl/canary.json`, committed with the last accepted engine revision:
   - `rl_env_test` (determinism, 0 rejected actions);
   - `d2k_bench` outcomes and mean ticks for fixed seeds on 2PLAY10/2PLAY1;
   - `rl_env_test --scripted 48 --baseline 48` win rates;
   - `evaluate.py` of the current best checkpoint on 48 held-out seeds.

   A changed mean-ticks or outcome vector means the simulation changed.
6. **On a behaviour change:**
   - Re-baseline the canary.
   - Re-evaluate checkpoints.
   - If win rates drop more than 10 points, fine-tune from the latest checkpoint (`--init`, a few M steps) rather than retrain. BC + PPO make this cheap.
   - Keep the pre-update engine commit pinned in the checkpoint for reproducing old results.
7. **Data overlays.** `sim_data` deliberately reads original binaries only (no `<dataDir>/lua` overlays, no mission mods), so upstream's Lua data pipeline or a user's local edits cannot silently change training. An explicit `--lua-overlays` option can be added later if training on modded rules is wanted.
8. **Upstream test suite stays green:** `ctest` (`game_test`, `formats_test`) runs in the canary, so an RL hook can never mask an engine regression.

### 13.3 Work items
| Item | Status |
|---|---|
| Split commits: `rl: engine hooks` / `rl: environment + tools` | ✅ `5c23f5b` (hooks) + the RL commit |
| `cmake/RL.cmake` + `D2K_BUILD_RL` option (default OFF; configure with `-DD2K_BUILD_RL=ON`) | ✅ top-level diff is one `option` + `include` |
| Stamps: `layout_version`, `engine_rev`, `data_hash` (SHA-256 of every loaded file) in spec and checkpoints; `train.py` / `evaluate.py` refuse a layout mismatch and warn on engine/data changes (`d2k_rl/stamps.py`) | ✅ |
| `tools/rl/canary.py` + `canary.json` baseline (engine `game:14f0947fc9f0 formats:f0c3b7470149`) | ✅ |
| Upstream PR for the engine hooks (commit `5c23f5b`) | **not submitted** (owner's decision). `main` tracks `origin/main` (upstream), so `git pull --rebase` takes upstream updates. `branch.main.pushRemote = fork`, so `git push` goes to `bizkut/opend2k` (`--force-with-lease` after a rebase) |
| **Final-observation copy**: optional `final_planes` / `final_scalars` buffers. `train.py` adds γ·V(final obs) to a truncated episode's last reward; `rl_env_test` checks it | ✅ |
| Gymnasium adapter: **not now**. Add only if we want third-party RL libraries or to publish the env. Reasons:<br>• our trainer doesn't need it;<br>• off-the-shelf algorithms ignore our verb-conditioned masks;<br>• it is one more upstream API (1.0 → 1.1 already changed autoreset semantics) to track. | — |

---

## Change log
- v1 (2026-11-28): initial draft from a code survey of `src/game`, `src/platform`, `CMakeLists.txt`.
- v1.1 (2026-11-28): game data extracted; map sizes measured (S = 128 confirmed, 48×48 curriculum map); data-folder question closed.
- v1.2 (2026-11-28): review 1 decisions recorded (built-in AI opponent, Mac-only, macro+squads, 2PLAY10, original movement).
- v1.3 (2026-11-28): Phase 0 implemented and measured (`d2k_rl`, `d2k_bench`, `setAiEnabled`, per-controller AI sink); K/N/G/S/T_max chosen; credit-asymmetry finding; reset by construction.
- v1.4 (2026-11-28): Phases 1-2 implemented and accepted (§11); ctypes instead of nanobind, own PPO instead of PufferLib (verb-conditioned masks); action verbs finalized (§3.2); S = 4G model constraint (2PLAY10: S 48, G 12); pure PPO found no economy → BC warm start from the scripted policy added to Phase 3.
- v1.5 (2026-11-28): BC result (65 % vs Easy); PPO-after-BC forgetting found and fixed with a DAgger-style expert regulariser and a lower entropy bonus; curriculum promotion rule; reproduce commands.
- v1.6 (2026-11-28): episode termination matches the frontend's game-end rule (env + bench); `d2k_bench` and `libd2k_rl_c` made buildable on Windows (RSS readout guarded, symbols exported).
- v1.7 (2026-11-28): reward audit fixes:
  - Kill credit is restricted to the opponent's losses.
  - The low-power penalty is cut 10× (it could outweigh a win).
  - Agent-sold buildings are never counted as destroyed (they are marked at the sell order).
  - Squad orders target the passable tile nearest the cell centre.

  Scripted policy still 14/24 vs Easy. Training restarted as `easy_ppo2` from `easy_bc/model_300.pt`; `easy_ppo` (old rewards) is retired.
- v1.8 (2026-11-28): greedy-vs-sampled finding (gates judged on sampled play); Phase 4a added (§12):
  - AlphaStar-style entity list, pointer heads for unit selection and targets, full command set, delay head;
  - transformer + LSTM model;
  - BC from the AI's own logged orders;
  - Phase 5 expanded to a PFSP league with exploiters.
- v1.9 (2026-11-28): §13 upstream compatibility:
  - engine hooks isolated and proposed upstream;
  - RL build behind `D2K_BUILD_RL`;
  - versioned ABI/engine/data stamps in checkpoints;
  - behaviour canary after each pull;
  - retrain/fine-tune policy on drift.
- v1.10 (2026-11-28): Gymnasium decided against for now (§13.3). Its one useful piece, the final observation for truncation bootstrap, is planned natively.
- v1.11 (2026-11-28): §13 work items done:
  - engine hooks committed separately (`5c23f5b`);
  - RL build behind `D2K_BUILD_RL` (`cmake/RL.cmake`, `cmake/RLRev.cmake`);
  - layout/engine/data stamps in spec and checkpoints, with checks;
  - final-observation buffers and truncation bootstrap;
  - `tools/rl/canary.py` with its baseline.

  `easy_ppo2/model_600`: 42/48 won, 0 lost (87.5 %) vs Easy at 10,500.
- v1.12 (2026-11-28): `easy_ppo2` drift found (88 % → 83 % on 144 games as `bc_reg` decayed); `easy_ppo3` restarted from `model_600` with a 3× slower anneal; gate on 144 games; fallback rule.
- v1.13 (2026-11-28): `easy_ppo3` plateau at 89.6 %, its remaining gap time-limit games; non-annealed finishing reward (`building_kill_bonus`, `time_penalty`) added to the env and C ABI; `easy_ppo4` fine-tunes from `model_1100`.
- v1.14 (2026-11-28): stage 1 passed (92.4 %, `easy_ppo4/model_300`); stage 2 (Easy at 5,000) started at a 49 % baseline.
- v1.15 (2026-11-28): stage-2 gate made explicit (pass ≥ 90 %, promote ≥ 70 % after a 5-checkpoint plateau, else go to Normal at 10,500 first).
- v1.16 (2026-11-28): stage-2 diagnosis (losses late, −25 % spice; training flat at 46-49 %); decision rule at 10M steps.
- v1.17 (2026-11-28): stage 2 restarted as `easy5k_bc` (BC at 5,000 credits, then PPO with `bc_reg` 0.5), since the teacher (58 % on 144 games) beats the policy there; the plan to cut `bc_reg` is dropped.
- v1.18 (2026-11-28): curriculum v2. Measured the teacher and built-in AI vs Normal/Hard at 10,500/5,000: Hard is 0-5 % for both, Normal at 5,000 is 1-9 %.
  - Gates become relative to the teacher.
  - Normal goes before credit cuts; credits are lowered in steps.
  - Hard at 10,500 targets ≥ 25 %; Hard at 5,000 moves to Phase 4a/5.
  - Stall rule leads to Phase 4a.
- v1.19 (2026-11-28): stage-2 stall recorded; remedy run `easy5k_bc2` (from `model_800`, BC again, `bc_reg` 1.0, lr 1e-4).
- v1.20 (2026-11-28): stage-2 remedy stalled at a best of 59.7 %; credit step Easy at 7,750 (teacher 81 %, built-in 77 %, agent 66 %); `easy7750` run; Phase 4a is the fallback if it stalls.
- v1.21 (2026-11-28): correction (the teacher wins 94 % at Easy 10,500, not 65 %; the agent never beat it); `easy7750` stalled at 78.5 %, so Phase 3 ends; Phase 4a step 1: LSTM memory + all three houses (`--house -1`, house one-hot, per-house evaluation); run `all_easy10500`.
- v1.22 (2026-11-28): the memory run tops out at 79 % on 432 games (teacher 90 %); 432-game confirmation is required for promotion; per-head imitation diagnosis finds the teacher's private timers as the cause; proposed fix (observable teacher + order-recency plane).
- v1.23 (2026-11-28): observable teacher (order-recency plane, layout 2, repair after attacks when credits > 2,000): 91 / 80 / 65 % at 10,500 / 7,750 / 5,000; `imitation.py`; run `all_v2` from scratch; canary re-baselined.
- v1.24 (2026-11-28): `all_v2` stalled at 77 % (432 games); greedy play exposes a rare-head defect (Atreides/Harkonnen never build their factory); head-balanced imitation loss; run `all_v3`.
- v1.25 (2026-11-28): balanced BC fixed the building head (98.9 %, greedy wins for all houses); target head gets distance/position inputs (`dst_logits`, `load_compatible`); run `all_v4`.
- v1.26 (2026-11-28): `all_v4`: 85 % on 432 games (best confirmed so far; teacher 91 %), greedy 80 %; dst agreement still ≈ 69 %.
- v1.27 (2026-11-28): PPO after BC degrades the policy (`all_v4` 92 → 77-83 % on 144 games); `all_v5` = longer BC (6M) + cautious PPO (lr 5e-5, clip 0.1, 1 epoch).
- v1.28 (2026-11-28): stage 1 promoted for all houses (`all_v5/model_600`, 88.7 % on 432 games); PPO still degrades; train/eval mismatch noted; the gate runs on 432 games.
- v1.29 (2026-11-28): train/eval mismatch = completion-weighted episode statistics; unbiased evaluation (fixed games per slot) and length-weighted training stats; stage 1 at 89 % ≈ teacher 90 %; Harkonnen's gap is the teacher's; `ppo_pure` tests reward shaping.
- v1.30 (2026-11-28): correction (training rates were not biased; the length weighting is reverted); the mismatch was mostly comparing checkpoint 1700 (train log 91 %) with 900 (eval 80 %); `all_v5/model_1700` = 85 %; PPO settles about 4 points below BC.
- v1.31 (2026-11-28): copying-only stages (owner's decision); gate = within 3 points of the teacher; stage 2 `bc_easy5000` (gate ≥ 62 %).
- v1.32 (2026-11-28): stage 2 promoted (62.3 % vs teacher 65 %); stage 3 Normal 10,500 (teacher 31 %, gate ≥ 28 %) `bc_normal10500`.
- v1.33 (2026-11-29): stage 3 promoted (40.7 % vs teacher 31 %, first win over the teacher); stage 4a Normal 7,500 (teacher 13 %, gate ≥ 10 %) `bc_normal7500`.
- v1.34 (2026-11-29): stage 4a promoted (20.1 % vs teacher 13 %); stage 4b Normal 6,250 (teacher 13 %, gate ≥ 10 %) `bc_normal6250`.
- v1.35 (2026-11-29): stage 4b promoted (13.9 % vs teacher 13 %); stage 4c Normal 5,000 (teacher 15 %, gate ≥ 12 %) `bc_normal5000`.
- v1.36 (2026-11-29): stage 4c promoted (18.8 % vs teacher 15 % at Normal 5,000); Normal stages complete; Hard reference measured (teacher 7 %, built-in 1 %); stage 5 approach awaits the owner's decision.
- v1.37 (2026-11-29): stage 5 Hard 10,500 by copying (owner's decision), `bc_hard10500`, gate ≥ 4 %.
- v1.38 (2026-11-29): stage 5 promoted (Hard 10,500: 6.0 % on fresh games vs teacher 7 %); fresh-game re-score of all promoted models; promotion now requires a fresh-game re-score.
- v1.39 (2026-11-29): paired comparison (teacher, built-in AI and agent on the same fresh 432 games); only Normal 10,500 (+9) and probably Normal 7,500 (+5) beat the teacher; Easy 5,000 is 4.4 points below it; `rl_env_test --seed/--envs`.
- v1.40 (2026-11-29): status bullets use the paired numbers; stage 2 is 4.4 points behind the teacher on paired games, outside its gate.
- v1.41 (2026-11-29): Phase 4a milestone 1 started (owner: next phase): layout 3 entity list (E = 128), Bernoulli unit selection, target pointer, `sel_*` verbs; teacher re-expressed with identical play.
- v1.42 (2026-11-29): layout-3 teacher identical to layout 2 in all four settings incl. Easy 10,500; stage 1 paired reference 87.5 % (layout-2 worktree); milestone 1 gate ≥ 84.5 %.
- v1.43 (2026-11-29): teacher v2 (MCV unstuck, harvester replacement, base defence, shroud exploration) from per-house loss diagnosis; paired results 88→98 % Easy 10,500, 33→62 % Normal 10,500, 17→20 % Normal 5,000, 6→12 % Hard.
- v1.44 (2026-11-29): milestone 1 passes (entity BC 86.8 % vs stage 1 87.5 %, paired); own units capped at 96 of the 128 entity slots.
- v1.45 (2026-11-29): teacher v3 (gather at a rally point, attack in waves of 12); upgrades and unit-mix rules rejected; held-out validation (seed 940000001): Normal 10,500 32.9→65.3 %, Normal 5,000 14.1→23.8 %, Hard 3.9→13.2 %.
- v1.46 (2026-11-29): `tools/rl/curriculum.py` driver; curriculum v3 (teacher v3, entity interface) started.
- v1.47 (2026-11-29): v3 stage 1 stalled at ~57 % (rare gather/attack orders copied 4-40 %); `--verb-balance 0.5` (sqrt inverse order-type frequency) in the imitation loss; curriculum v3b started.
- v1.48 (2026-11-29): milestone 2 step 1: tank-battle scenario (10 v 10 combat tanks, scripted opponents); focus fire 75.5 % vs attack-move 55.6 % against an attack-move opponent.
- v1.49 (2026-11-29): battle PPO started (`battle_ppo1` collapsed at entropy 0 from the copied model; `battle_ppo2` from scratch, ent 0.01); baselines on seed 920000001 (attack-move 58.6 %, focus 77.3 %); `D2K_PROFILE` timers; unresolved: default bc-reg run was ~100× slower (hypothesis, not confirmed).
- v1.50 (2026-11-29): battle PPO from scratch stalls at the do-nothing level (~1 %); `battle_bc1` copies scripted focus fire (2M) then PPO (4M); `train.py --micro`.
- v1.51 (2026-11-29): battle copy-then-PPO: checkpoint 300 beats scripted focus fire on three paired battle sets (1,296 battles: 80.8 vs 76.8 %).
- v1.52 (2026-11-29): battle checkpoint 400 collapsed (52 %) after one bad PPO update; training-game averages suggest a recovery by update 420 (to be confirmed by checkpoint 500); `train.py` logs mean and max KL over all minibatches.
- v1.53 (2026-11-29): v3b stage 1 failed (83.3 % held-out vs 95.8 % gate; gather orders copied at the wrong moments); layout 4 exposes the teacher's rally/defence inputs; curriculum v3c started.
- v1.54 (2026-11-29): battle RL `model_600` 85.3 % vs focus fire 76.5 % on 864 held-out battles (promoted `battle_rl_best.pt`); `--init` zeroes never-seen input weights for layout 4; v3c relaunched.
- v1.55 (2026-11-29): scripted focus fire in full games makes the teacher worse (Normal 10,500 65 → 25 / 61 %; Hard 13 → 2 / 11 %); the battle gain does not transfer through a hand-written rule.
- v1.56 (2026-11-29): status rewritten ("Where we are", roadmap with gates); phases 3 and 4a updated; teacher-v1 curriculum summarised as superseded.
- v1.57 (2026-11-29): v3d stalled (87-89 %); fix 3: layout 5 adds the teacher's attack-target planes (shared `attackTarget()`); curriculum v3e started.
- v1.58 (2026-11-29): target-plane mismatches were a truncation bug (27) and missing planes without a base (16), not rounding at radii; fixed, now 100 % match in three settings; v3e relaunched.
- v1.59 (2026-11-29): copying stalls from compounding error (the model fails to launch gathered armies; at teacher-launch states it attacks 6 % of the time); DAgger added (`--dagger`, whole games driven by the model).
- v1.60 (2026-11-29): v3e stage 1 held-out 93.3 % (best yet, gate 95.8 %); DAgger run v3f started from it.
- v1.61 (2026-11-29): DAgger (v3f) made stage 1 worse (87.5 %); owner accepted stage 1 at 93.3 %; curriculum v4 continues with stage 2.
- v1.62 (2026-11-29): stage 2 passed (69.4 vs 70.6 %); stage 3 missed (56.0 vs 65.3 %), copying stopped (owner); bc-reg costs 2× in full games (not 100×); full-game PPO `ppo_n10500` started.
- v1.63 (2026-11-29): full-game PPO flat at ~56 % with many time-limit games; reward breakdown shows a stalled game scores almost as high as a win (shaping); `ppo_n10500b` fades shaping over 2M steps.
