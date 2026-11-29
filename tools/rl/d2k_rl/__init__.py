"""ctypes binding of the OpenD2K RL environment (src/rl/d2k_rl.h, docs/rl-training-plan.md).

The C++ side steps all environments on its own thread pool; ctypes releases the GIL for the call.
Observations, masks and rewards are written straight into the numpy arrays owned by VecEnv.
"""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np

__all__ = ["VecEnv", "default_data_dir", "find_library", "VERBS", "PLANES", "INFO"]

VERBS = [
    "noop", "build_building", "place_building", "build_unit", "upgrade", "squad_move",
    "squad_attack_move", "deploy_mcv", "sell", "repair", "special_weapon",
    "sel_move", "sel_attack_move", "sel_attack", "sel_stop",
]
PLANES = [
    "on_map", "drive", "walk", "build", "spice", "shroud",
    "own_infantry", "own_vehicles", "own_aircraft", "own_unit_health", "own_unit_type",
    "own_building_health", "own_building_type",
    "enemy_infantry", "enemy_vehicles", "enemy_aircraft", "enemy_unit_health", "enemy_unit_type",
    "enemy_building_health", "enemy_building_type", "placement", "crate", "order_recency",
    "rally_target", "field_target",
]
INFO = ["return", "length", "outcome", "ticks", "invalid_actions", "spice_harvested", "value_killed", "value_lost",
        "house"]

_REPO = Path(__file__).resolve().parents[3]


def default_data_dir() -> str:
    """D2K_DATA, else the folder `d2k --install-from` unpacks the Gruntmods installer into."""
    if env := os.environ.get("D2K_DATA"):
        return env
    root = Path.home() / "Library/Application Support/OpenD2K/Dune 2000/GameData"
    for d in sorted(root.glob("*/Dune 2000/data")):
        return str(d)
    raise FileNotFoundError("game data not found: set D2K_DATA to the Dune 2000 data folder")


def find_library() -> str:
    if env := os.environ.get("D2K_RL_LIB"):
        return env
    for name in ("libd2k_rl_c.dylib", "libd2k_rl_c.so", "d2k_rl_c.dll"):
        p = _REPO / "build" / name
        if p.exists():
            return str(p)
    raise FileNotFoundError("libd2k_rl_c not found: build it (cmake --build build --target d2k_rl_c) or set D2K_RL_LIB")


class _Cfg(C.Structure):
    _fields_ = [
        ("ticks_per_step", C.c_int32), ("max_ticks", C.c_uint32), ("difficulty", C.c_int32), ("house", C.c_int32),
        ("credits", C.c_uint32), ("tech_level", C.c_int32), ("grid", C.c_int32), ("obs_size", C.c_int32),
        ("builtin_agent", C.c_int32), ("shaping", C.c_float), ("seed", C.c_uint32),
        ("building_kill_bonus", C.c_float), ("time_penalty", C.c_float),
        ("scenario", C.c_int32), ("battle_units", C.c_int32), ("opponent", C.c_int32),
    ]


class _Spec(C.Structure):
    _fields_ = [(n, C.c_int32) for n in (
        "num_envs", "verbs", "building_items", "unit_items", "grid", "cells", "action_heads",
        "planes", "obs_size", "scalars", "mask_size", "info_size", "layout_version", "max_entities", "entity_features")]


class _Buffers(C.Structure):
    _fields_ = [
        ("planes", C.c_void_p), ("scalars", C.c_void_p), ("masks", C.c_void_p), ("rewards", C.c_void_p),
        ("terminated", C.c_void_p), ("truncated", C.c_void_p), ("info", C.c_void_p),
        ("final_planes", C.c_void_p), ("final_scalars", C.c_void_p),
        ("entities", C.c_void_p), ("entity_mask", C.c_void_p),
        ("final_entities", C.c_void_p), ("final_entity_mask", C.c_void_p),
    ]


_lib = None


def _load(path: str | None):
    global _lib
    if _lib is not None:
        return _lib
    lib = C.CDLL(path or find_library())
    lib.d2k_cfg_default.argtypes = [C.POINTER(_Cfg)]
    lib.d2k_last_error.restype = C.c_char_p
    lib.d2k_engine_rev.restype = C.c_char_p
    lib.d2k_vec_data_hash.argtypes = [C.c_void_p]
    lib.d2k_vec_data_hash.restype = C.c_char_p
    lib.d2k_vec_create.argtypes = [C.c_char_p, C.c_char_p, C.c_int32, C.c_int32, C.POINTER(_Cfg)]
    lib.d2k_vec_create.restype = C.c_void_p
    lib.d2k_vec_free.argtypes = [C.c_void_p]
    lib.d2k_vec_spec.argtypes = [C.c_void_p, C.POINTER(_Spec)]
    lib.d2k_vec_reset.argtypes = [C.c_void_p, C.POINTER(_Buffers)]
    lib.d2k_vec_reset.restype = C.c_int32
    lib.d2k_vec_step.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(_Buffers)]
    lib.d2k_vec_step.restype = C.c_int32
    lib.d2k_vec_set_shaping.argtypes = [C.c_void_p, C.c_float]
    lib.d2k_vec_state_hash.argtypes = [C.c_void_p, C.c_int32]
    lib.d2k_vec_state_hash.restype = C.c_uint64
    lib.d2k_scripted_create.argtypes = [C.c_void_p]
    lib.d2k_scripted_create.restype = C.c_void_p
    lib.d2k_scripted_act.argtypes = [C.c_void_p, C.POINTER(_Buffers), C.c_void_p]
    lib.d2k_scripted_free.argtypes = [C.c_void_p]
    if hasattr(lib, "d2k_scripted_set_micro"):  # libraries built before the tank-battle scenario lack it
        lib.d2k_scripted_set_micro.argtypes = [C.c_void_p, C.c_int32]
    _lib = lib
    return lib


class VecEnv:
    """num_envs 1v1 skirmishes; the agent is side 0, the built-in AI side 1. Auto-resets.

    Config keywords (d2k_cfg): ticks_per_step, max_ticks, difficulty, house, credits, tech_level,
    grid, obs_size, builtin_agent, shaping, seed, scenario, battle_units, opponent.
    """

    def __init__(self, data_dir: str | None = None, map: str = "2PLAY10.MAP", num_envs: int = 64,
                 num_threads: int = 0, lib: str | None = None, **cfg):
        self._lib = _load(lib)
        c = _Cfg()
        self._lib.d2k_cfg_default(C.byref(c))
        for k, v in cfg.items():
            if not hasattr(c, k):
                raise TypeError(f"unknown config field {k!r}")
            setattr(c, k, float(v) if isinstance(getattr(c, k), float) else int(v))
        self.config = {k: getattr(c, k) for k, _ in _Cfg._fields_}
        h = self._lib.d2k_vec_create((data_dir or default_data_dir()).encode(), map.encode(), num_envs, num_threads,
                                     C.byref(c))
        if not h:
            raise RuntimeError(self._lib.d2k_last_error().decode())
        self._h = h
        self._scripted = None
        s = _Spec()
        self._lib.d2k_vec_spec(h, C.byref(s))
        self.spec = {k: getattr(s, k) for k, _ in _Spec._fields_}
        n, S = s.num_envs, s.obs_size
        self.num_envs = n
        self.cells = s.cells
        self.arg_size = s.building_items + s.unit_items + 2 * s.cells + 2 * s.max_entities
        self.head_sizes = (s.verbs, s.building_items, s.unit_items, s.cells, s.cells, s.max_entities)
        self.planes = np.zeros((n, s.planes, S, S), np.uint8)
        self.scalars = np.zeros((n, s.scalars), np.float32)
        self.entities = np.zeros((n, s.max_entities, s.entity_features), np.float32)
        self.entity_mask = np.zeros((n, s.max_entities), np.bool_)
        self.masks = np.zeros((n, s.mask_size), np.uint8)
        self.rewards = np.zeros(n, np.float32)
        self.terminated = np.zeros(n, np.uint8)
        self.truncated = np.zeros(n, np.uint8)
        self.info = np.zeros((n, s.info_size), np.float32)
        # Last observation of the episodes that ended on the latest step (rows of the other envs
        # are stale): value bootstrap of truncated episodes.
        self.final_planes = np.zeros_like(self.planes)
        self.final_scalars = np.zeros_like(self.scalars)
        self.final_entities = np.zeros_like(self.entities)
        self.final_entity_mask = np.zeros_like(self.entity_mask)
        self.obs = {"planes": self.planes, "scalars": self.scalars, "masks": self.masks,
                    "entities": self.entities, "entity_mask": self.entity_mask}
        self.final_obs = {"planes": self.final_planes, "scalars": self.final_scalars,
                          "entities": self.final_entities, "entity_mask": self.final_entity_mask}
        self._buf = _Buffers(*(a.ctypes.data for a in (
            self.planes, self.scalars, self.masks, self.rewards, self.terminated, self.truncated, self.info,
            self.final_planes, self.final_scalars, self.entities, self.entity_mask,
            self.final_entities, self.final_entity_mask)))
        # What a checkpoint must match: the obs/action layout (hard), the simulation sources and
        # the game data (soft: the policy still runs, but the game may play differently).
        self.stamps = {
            "layout_version": s.layout_version,
            "engine_rev": self._lib.d2k_engine_rev().decode(),
            "data_hash": self._lib.d2k_vec_data_hash(h).decode(),
        }
        # Views: verb mask (N, V) and per-verb argument masks (N, V, building + unit + src + dst).
        self.verb_mask = self.masks[:, : s.verbs]
        self.arg_masks = self.masks[:, s.verbs:].reshape(n, s.verbs, self.arg_size)

    def _check(self, rc: int):
        if rc != 0:
            raise RuntimeError(self._lib.d2k_last_error().decode())

    def reset(self):
        self._check(self._lib.d2k_vec_reset(self._h, C.byref(self._buf)))
        return self.planes, self.scalars, self.masks

    def step(self, actions: np.ndarray):
        """actions: int32 (num_envs, action_heads), including target and selection bits."""
        a = np.ascontiguousarray(actions, dtype=np.int32)
        assert a.shape == (self.num_envs, self.spec["action_heads"]), a.shape
        self._check(self._lib.d2k_vec_step(self._h, a.ctypes.data, C.byref(self._buf)))
        return self.planes, self.scalars, self.masks, self.rewards, self.terminated, self.truncated, self.info

    def set_shaping(self, shaping: float):
        self._lib.d2k_vec_set_shaping(self._h, float(shaping))

    def state_hash(self, env: int) -> int:
        return int(self._lib.d2k_vec_state_hash(self._h, env))

    def scripted_actions(self) -> np.ndarray:
        """Actions of the hand-scripted policy (src/rl/scripted.hpp) for the current observation."""
        if self._scripted is None:
            self._scripted = self._lib.d2k_scripted_create(self._h)
            if getattr(self, "micro", 0):
                self._lib.d2k_scripted_set_micro(self._scripted, self.micro)
        out = np.zeros((self.num_envs, self.spec["action_heads"]), np.int32)
        self._lib.d2k_scripted_act(self._scripted, C.byref(self._buf), out.ctypes.data)
        return out

    def close(self):
        if getattr(self, "_scripted", None):
            self._lib.d2k_scripted_free(self._scripted)
            self._scripted = None
        if getattr(self, "_h", None):
            self._lib.d2k_vec_free(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        """Uniform over the legal verbs, then over each used head's legal entries."""
        n = self.num_envs

        def sample(mask):
            g = rng.gumbel(size=mask.shape).astype(np.float32)
            return np.argmax(np.where(mask > 0, g, -np.inf), axis=-1)

        verb = sample(self.verb_mask)
        rows = self.arg_masks[np.arange(n), verb]
        out = np.zeros((n, self.spec["action_heads"]), np.int32)
        out[:, 0] = verb
        o = 0
        for h, size in enumerate(self.head_sizes[1:], start=1):
            seg = rows[:, o: o + size]
            out[:, h] = np.where(seg.any(axis=1), sample(seg), 0)
            o += size
        eligible = rows[:, o:o + self.spec["max_entities"]].astype(bool)
        bits = (rng.random(eligible.shape) < 0.5) & eligible
        empty = eligible.any(axis=1) & ~bits.any(axis=1)
        bits[empty, eligible[empty].argmax(axis=1)] = True
        out[:, 6:] = bits
        return out
