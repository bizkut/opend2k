"""Phase 2 smoke run: a random masked policy through the Python binding; reports agent-steps/s,
finished episodes and rejected actions (must be 0: the masks and the C++ legality checks agree).

    uv run --project tools/rl python tools/rl/smoke.py [--envs 64] [--steps 2000]
"""

import argparse
import time

import numpy as np

from d2k_rl import INFO, VecEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--map", default="2PLAY10.MAP")
    ap.add_argument("--max-ticks", type=int, default=4000)
    args = ap.parse_args()

    env = VecEnv(map=args.map, num_envs=args.envs, num_threads=args.threads, max_ticks=args.max_ticks)
    rng = np.random.default_rng(0)
    env.reset()
    episodes, invalid = 0, 0.0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        env.step(env.random_actions(rng))
        done = (env.terminated | env.truncated).astype(bool)
        episodes += int(done.sum())
        invalid += float(env.info[done, INFO.index("invalid_actions")].sum())
    dt = time.perf_counter() - t0
    sps = args.steps * args.envs / dt
    print(f"{args.envs} envs x {args.steps} steps in {dt:.2f} s: {sps:,.0f} agent-steps/s; "
          f"{episodes} episodes, {invalid:.0f} rejected actions")
    env.close()
    if invalid:
        raise SystemExit("masked actions were rejected")


if __name__ == "__main__":
    main()
