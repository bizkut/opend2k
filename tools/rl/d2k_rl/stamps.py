"""Checkpoint compatibility stamps (docs/rl-training-plan.md §13.2): a checkpoint records the
environment's observation/action layout version, the simulation sources (engine_rev) and the game
data hash it was trained with. A layout mismatch makes the policy meaningless (error); an engine or
data mismatch means the game may now play differently (warning: re-evaluate, maybe fine-tune)."""

from __future__ import annotations

import sys


def check(checkpoint: dict, env_stamps: dict, what: str) -> None:
    saved = checkpoint.get("stamps")
    if saved is None:
        print(f"warning: {what} has no compatibility stamps (trained before §13); "
              f"assuming layout {env_stamps['layout_version']}", file=sys.stderr)
        return
    if saved["layout_version"] != env_stamps["layout_version"]:
        raise SystemExit(f"{what}: observation/action layout {saved['layout_version']} != environment "
                         f"{env_stamps['layout_version']}; the policy cannot be used with this build")
    for key, label in (("engine_rev", "simulation sources"), ("data_hash", "game data")):
        if saved[key] != env_stamps[key]:
            print(f"warning: {what} was trained on other {label}:\n  checkpoint  {saved[key]}\n"
                  f"  environment {env_stamps[key]}\n  re-evaluate it; fine-tune if the win rate dropped",
                  file=sys.stderr)
