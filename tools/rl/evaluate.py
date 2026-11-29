"""Win rate of a trained policy against the built-in AI on held-out seeds (training uses
seed * 100003 + ...; evaluation starts at --seed 900000001).

    uv run --project tools/rl python tools/rl/evaluate.py runs/easy1/model.pt --episodes 48 --difficulty 0
"""

import argparse
import json

import numpy as np
import torch

from d2k_rl import INFO, VecEnv
from d2k_rl.model import Policy
from d2k_rl.stamps import check as check_stamps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--episodes", type=int, default=48)
    ap.add_argument("--envs", type=int, default=48)
    ap.add_argument("--difficulty", type=int, default=None, help="default: the training value")
    ap.add_argument("--credits", type=int, default=None, help="default: the training value")
    ap.add_argument("--house", type=int, default=None, help="default: the training value; -1 = random per episode")
    ap.add_argument("--seed", type=int, default=900000001)
    ap.add_argument("--greedy", action="store_true", help="argmax actions instead of sampling")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json", action="store_true", help="also print one JSON line with the results")
    a = ap.parse_args()
    torch.manual_seed(a.seed)  # repeatable sampling (as far as the device allows)

    ck = torch.load(a.checkpoint, map_location=a.device)
    t = ck["args"]
    difficulty = t["difficulty"] if a.difficulty is None else a.difficulty
    credits = t["credits"] if a.credits is None else a.credits
    house = t.get("house", 0) if a.house is None else a.house
    envs = min(a.envs, a.episodes)
    env = VecEnv(map=t["map"], num_envs=envs, difficulty=difficulty, credits=credits, house=house,
                 obs_size=t["obs_size"], grid=t["grid"], ticks_per_step=t["ticks_per_step"], max_ticks=t["max_ticks"],
                 seed=a.seed, shaping=0.0, scenario=t.get("scenario", 0), battle_units=t.get("battle_units", 10),
                 opponent=t.get("opponent", 0))
    check_stamps(ck, env.stamps, a.checkpoint)
    model = Policy(env.spec, recurrent=t.get("recurrent", False)).to(a.device)
    model.load_compatible(ck["model"])  # earlier model versions evaluate unchanged
    model.eval()
    dev = torch.device(a.device)

    env.reset()
    state = model.initial_state(envs, dev)
    done = torch.zeros(envs, device=dev)
    # Every env slot plays the same number of episodes, all of which count. (Taking the first N
    # episodes to finish over-represents short games - mostly wins - because slots with short
    # games finish more of them.) Episode seeds are seed + slot + envs * k, so this is a fixed
    # set of envs * per_slot games.
    per_slot = -(-a.episodes // envs)
    results = []
    played = np.zeros(envs, int)
    while (played < per_slot).any():
        with torch.no_grad():
            act, *_, state = model(torch.from_numpy(env.planes).to(dev), torch.from_numpy(env.scalars).to(dev),
                                   torch.from_numpy(env.masks).to(dev), torch.from_numpy(env.entities).to(dev),
                                   torch.from_numpy(env.entity_mask).to(dev), greedy=a.greedy, state=state, done=done)
        env.step(act.cpu().numpy().astype(np.int32))
        done = torch.from_numpy((env.terminated | env.truncated).astype(np.float32)).to(dev)
        for i in np.flatnonzero((env.terminated | env.truncated).astype(bool)):
            if played[i] < per_slot:
                results.append(env.info[i].copy())
                played[i] += 1
    r = np.array(results)
    o = r[:, INFO.index("outcome")]
    name = ["Easy", "Normal", "Hard"][difficulty]
    print(f"{a.checkpoint} ({'greedy' if a.greedy else 'sampled'}) vs AI {name} on {t['map']} (agent credits {credits}): won {(o > 0).sum()}, "
          f"lost {(o < 0).sum()}, truncated {(o == 0).sum()} of {len(o)} -> win rate {100 * (o > 0).mean():.0f} %")
    for k in ("ticks", "spice_harvested", "value_killed", "value_lost", "invalid_actions"):
        print(f"  mean {k}: {r[:, INFO.index(k)].mean():.0f}")
    houses = r[:, INFO.index("house")].astype(int)
    per_house = {}
    for h, hn in enumerate(("Atreides", "Harkonnen", "Ordos")):
        sel = houses == h
        if sel.any():
            per_house[hn] = {"episodes": int(sel.sum()), "won": int((o[sel] > 0).sum()), "win_rate": float((o[sel] > 0).mean())}
            print(f"  {hn}: won {per_house[hn]['won']} of {per_house[hn]['episodes']} ({100 * per_house[hn]['win_rate']:.0f} %)")
    if a.json:
        print(json.dumps({"checkpoint": a.checkpoint, "greedy": a.greedy, "episodes": len(o),
                          "won": int((o > 0).sum()), "lost": int((o < 0).sum()), "truncated": int((o == 0).sum()),
                          "win_rate": float((o > 0).mean()), "houses": per_house, "stamps": env.stamps}))
    env.close()


if __name__ == "__main__":
    main()
