"""Behaviour canary for upstream updates (docs/rl-training-plan.md §13.2): run it after every
`git pull` (and rebuild). It records how the simulation plays and compares that with the accepted
baseline in canary.json.

    uv run --project tools/rl python tools/rl/canary.py [--checkpoint runs/<name>/model.pt] [--update]

Checks:
- ctest (game_test, formats_test, rl_env_test, msvc_literal_check) passes;
- d2k_bench on 2PLAY10 and 2PLAY1 (built-in AI on both sides, fixed seeds): outcome counts and
  total ticks, which are deterministic, so any difference means the game plays differently;
- rl_env_test --scripted / --baseline vs AI Easy (deterministic as well);
- optionally a checkpoint's held-out win rate (sampled play; tolerance 10 points).

Exit codes: 0 same behaviour, 1 a test failed, 2 behaviour changed (re-baseline with --update after
re-evaluating checkpoints; fine-tune if they lost more than 10 points).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from d2k_rl import VecEnv, default_data_dir

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASELINE = HERE / "canary.json"
WIN_RATE_TOLERANCE = 0.10


def run(cmd: list[str], cwd: Path = ROOT) -> str:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stdout.write(p.stdout + p.stderr)
        raise RuntimeError(f"failed: {' '.join(cmd)}")
    return p.stdout


def bench(build: Path, data: str, map_name: str) -> dict:
    out = run([str(build / "d2k_bench"), "--data", data, "--map", map_name, "--games", "12", "--threads", "12",
               "--max-ticks", "150000", "--seed", "1"])
    m = re.search(r"outcomes: side0 (\d+), side1 (\d+), timeout (\d+), draw (\d+), errors (\d+)", out)
    t = re.search(r"ticks: total (\d+)", out)
    return {"side0": int(m[1]), "side1": int(m[2]), "timeout": int(m[3]), "draw": int(m[4]), "errors": int(m[5]),
            "total_ticks": int(t[1])}


def policies(build: Path) -> dict:
    out = run([str(build / "rl_env_test"), "--scripted", "48", "--baseline", "48", "--difficulty", "0"])
    res = {}
    for name, key in (("built-in AI baseline", "builtin"), ("scripted policy", "scripted")):
        m = re.search(re.escape(name) + r".*?won (\d+), lost (\d+), truncated (\d+) of (\d+).*?\n\s+per episode: (\d+) ticks",
                      out, re.S)
        res[key] = {"won": int(m[1]), "lost": int(m[2]), "truncated": int(m[3]), "mean_ticks": int(m[5])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=str(ROOT / "build"))
    ap.add_argument("--checkpoint", default="", help="also evaluate this checkpoint (48 held-out episodes)")
    ap.add_argument("--update", action="store_true", help="accept the current behaviour as the new baseline")
    a = ap.parse_args()
    build = Path(a.build)
    data = default_data_dir()

    print("ctest ...", flush=True)
    ctest = subprocess.run(["ctest", "--output-on-failure"], cwd=build, capture_output=True, text=True)
    if ctest.returncode != 0:
        sys.stdout.write(ctest.stdout[-4000:])
        print("CANARY: tests failed")
        sys.exit(1)

    env = VecEnv(data_dir=data, num_envs=1)
    cur = {"stamps": env.stamps, "bench": {}, "policies": {}}
    env.close()
    for m in ("2PLAY10.MAP", "2PLAY1.MAP"):
        print(f"bench {m} ...", flush=True)
        cur["bench"][m] = bench(build, data, m)
    print("scripted / built-in policies ...", flush=True)
    cur["policies"] = policies(build)
    if a.checkpoint:
        print(f"evaluate {a.checkpoint} ...", flush=True)
        out = run([sys.executable, str(HERE / "evaluate.py"), a.checkpoint, "--episodes", "48", "--json"])
        cur["checkpoint"] = json.loads(out.strip().splitlines()[-1])

    if a.update or not BASELINE.exists():
        BASELINE.write_text(json.dumps(cur, indent=2) + "\n")
        print(f"CANARY: baseline written to {BASELINE.relative_to(ROOT)}")
        return

    base = json.loads(BASELINE.read_text())
    changes = []
    if cur["stamps"]["engine_rev"] != base["stamps"]["engine_rev"]:
        print(f"note: simulation sources changed: {base['stamps']['engine_rev']} -> {cur['stamps']['engine_rev']}")
    if cur["stamps"]["data_hash"] != base["stamps"]["data_hash"]:
        changes.append("game data hash changed")
    for section in ("bench", "policies"):
        for k, v in cur[section].items():
            if base.get(section, {}).get(k) != v:
                changes.append(f"{section} {k}: {base.get(section, {}).get(k)} -> {v}")
    if "checkpoint" in cur and "checkpoint" in base and cur["checkpoint"]["checkpoint"] == base["checkpoint"]["checkpoint"]:
        d = cur["checkpoint"]["win_rate"] - base["checkpoint"]["win_rate"]
        if abs(d) > WIN_RATE_TOLERANCE:
            changes.append(f"checkpoint win rate {base['checkpoint']['win_rate']:.2f} -> {cur['checkpoint']['win_rate']:.2f}")
    if changes:
        print("CANARY: behaviour changed:\n  " + "\n  ".join(changes))
        print("Re-evaluate checkpoints; fine-tune (train.py --init) if they lost > 10 points; then --update.")
        sys.exit(2)
    print("CANARY: same behaviour as the baseline")


if __name__ == "__main__":
    main()
