"""Copying curriculum driver (docs/rl-training-plan.md §12.9): for each stage, behaviour-clone the
scripted teacher from the previous stage's model, score every checkpoint on the selection games
while training runs, re-score the best one on held-out games, and promote it only if it is within
--margin points of the teacher's held-out win rate there. Stops at the first stage that fails.

    uv run --project tools/rl python tools/rl/curriculum.py --prefix v3 --init runs/m1_easy10500/model_600.pt

Writes runs/<prefix>_<stage>/ (training run, gate.log), runs/<prefix>_<stage>.pt (promoted) and
runs/<prefix>_curriculum.log (one line per stage). Stages already promoted are skipped, so a
stopped driver resumes where it left off.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

# name, difficulty, credits, teacher v3 held-out win rate (seed 940000001, 432 games; plan §12.9).
STAGES = [
    ("easy10500", 0, 10500, 0.988),
    ("easy5000", 0, 5000, 0.706),
    ("normal10500", 1, 10500, 0.653),
    ("normal7500", 1, 7500, 0.303),
    ("normal6250", 1, 6250, 0.227),
    ("normal5000", 1, 5000, 0.238),
    ("hard10500", 2, 10500, 0.132),
]


def evaluate(ckpt: Path, seed: int) -> dict:
    out = subprocess.run([sys.executable, str(HERE / "evaluate.py"), str(ckpt), "--episodes", "432", "--envs", "72",
                          "--seed", str(seed), "--json"], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def log(path: Path, line: str):
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--init", required=True, help="model the first stage starts from")
    ap.add_argument("--steps", type=float, default=6e6, help="behaviour-cloning steps per stage")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--verb-balance", type=float, default=0.5, help="train.py --verb-balance (plan §12.10)")
    ap.add_argument("--dagger", type=float, default=0.0, help="train.py --dagger (plan §12.14)")
    ap.add_argument("--margin", type=float, default=0.03, help="allowed shortfall below the teacher")
    ap.add_argument("--select-seed", type=int, default=920000001)
    ap.add_argument("--heldout-seed", type=int, default=940000001)
    a = ap.parse_args()
    summary = RUNS / f"{a.prefix}_curriculum.log"
    prev = Path(a.init)
    for name, diff, credits, teacher in STAGES:
        promoted = RUNS / f"{a.prefix}_{name}.pt"
        if promoted.exists():
            prev = promoted
            continue
        run = RUNS / f"{a.prefix}_{name}"
        run.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(HERE / "train.py"), "--name", run.name, "--house", "-1", "--difficulty", str(diff),
               "--credits", str(credits), "--init", str(prev), "--bc-steps", str(a.steps), "--total", str(a.steps),
               "--lr", str(a.lr), "--verb-balance", str(a.verb_balance), "--dagger", str(a.dagger)]
        with (run / "stdout.log").open("a") as out:
            train = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        scores: dict[str, dict] = {}
        gate = run / "gate.log"
        while True:  # score checkpoints as they appear; finish after training has ended
            finished = train.poll() is not None
            for ck in sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
                if ck.name in scores:
                    continue
                scores[ck.name] = r = evaluate(ck, a.select_seed)
                with gate.open("a") as f:
                    f.write(f"{time.strftime('%H:%M')} {ck.name} {json.dumps(r)}\n")
            if finished:
                break
            time.sleep(60)
        if train.returncode != 0:
            log(summary, f"{name}: training failed (exit {train.returncode}); see {run / 'stdout.log'}")
            raise SystemExit(1)
        best = max(scores, key=lambda k: scores[k]["win_rate"])
        held = evaluate(run / best, a.heldout_seed)
        ok = held["win_rate"] >= teacher - a.margin
        sel = " ".join(f"{k.split('_')[1].split('.')[0]}:{v['win_rate']:.3f}" for k, v in scores.items())
        log(summary, f"{name}: selection [{sel}] best {best}; held-out {held['won']}/{held['lost']}/{held['truncated']} "
                     f"= {held['win_rate']:.3f} vs teacher {teacher:.3f} -> {'PROMOTED' if ok else 'FAILED'}")
        if not ok:
            raise SystemExit(1)
        shutil.copyfile(run / best, promoted)
        prev = promoted


if __name__ == "__main__":
    main()
