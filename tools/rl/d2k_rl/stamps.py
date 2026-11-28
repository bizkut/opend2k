"""Checkpoint compatibility stamps (docs/rl-training-plan.md §13.2): a checkpoint records the
environment's observation/action layout version, the simulation sources (engine_rev) and the game
data hash it was trained with. A layout mismatch is an error except for compatible-weight
initialisation; an engine or data mismatch warns that the game may play differently."""

from __future__ import annotations

import sys


def check(checkpoint: dict, env_stamps: dict, what: str, allow_layout_mismatch: bool = False) -> None:
    saved = checkpoint.get("stamps")
    if saved is None:
        print(f"warning: {what} has no compatibility stamps (trained before §13); "
              f"assuming layout {env_stamps['layout_version']}", file=sys.stderr)
        return
    if saved["layout_version"] != env_stamps["layout_version"]:
        message = (f"{what}: observation/action layout {saved['layout_version']} != environment "
                   f"{env_stamps['layout_version']}")
        if not allow_layout_mismatch:
            raise SystemExit(f"{message}; the policy cannot be used with this build")
        print(f"warning: {message}; loading compatible weights only", file=sys.stderr)
    for key, label in (("engine_rev", "simulation sources"), ("data_hash", "game data")):
        if saved[key] != env_stamps[key]:
            print(f"warning: {what} was trained on other {label}:\n  checkpoint  {saved[key]}\n"
                  f"  environment {env_stamps[key]}\n  re-evaluate it; fine-tune if the win rate dropped",
                  file=sys.stderr)
