"""How well a checkpoint imitates the scripted teacher (docs/rl-training-plan.md §11): the teacher
acts, and for every head the model's negative log-likelihood of the teacher's choice and how often
its argmax agrees are recorded (only where the head is used by the teacher's verb).

    uv run --project tools/rl python tools/rl/imitation.py runs/<name>/model.pt [--steps 1500]
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from d2k_rl import VERBS, VecEnv
from d2k_rl.model import Policy, _Head

HEADS = ["verb", "building", "unit", "src", "dst"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=930000001)
    ap.add_argument("--house", type=int, default=None, help="default: the training value")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location=dev)
    t = ck["args"]
    env = VecEnv(map=t["map"], num_envs=a.envs, house=t.get("house", 0) if a.house is None else a.house,
                 credits=t["credits"], difficulty=t["difficulty"], obs_size=t["obs_size"], grid=t["grid"],
                 seed=a.seed)
    m = Policy(ck["spec"], recurrent=t.get("recurrent", False)).to(dev)
    m.load_compatible(ck["model"])  # earlier model versions evaluate unchanged
    m.eval()
    env.reset()
    N = a.envs
    state, done = m.initial_state(N, dev), torch.zeros(N, device=dev)
    nll, agree, used = np.zeros(5), np.zeros(5), np.zeros(5)
    verb_agree, verb_count = np.zeros(len(VERBS)), np.zeros(len(VERBS))
    for _ in range(a.steps):
        ex = torch.from_numpy(env.scripted_actions()).to(dev).long()
        p, s, k = (torch.from_numpy(x).to(dev) for x in (env.planes, env.scalars, env.masks))
        with torch.no_grad():
            f, h = m.encode(p, s)
            h, state = m._core(h, state, done)
            ar = torch.arange(N, device=dev)
            mk = k.bool()
            rows = mk[:, m.V:].view(N, m.V, -1)
            verb = ex[:, 0]
            mb, mu, ms, md = torch.split(rows[ar, verb], [m.NB, m.NU, m.cells, m.cells], 1)
            c = m.ctx(torch.cat([h, m.verb_emb(verb)], 1))
            heads = [_Head(m.verb(h), mk[:, : m.V]), _Head(m.building(c), mb), _Head(m.unit(c), mu),
                     _Head(m.src(F.relu(f + m.src_film(c)[:, :, None, None])).flatten(1), ms),
                     _Head(m.dst_logits(F.relu(f + m.dst_film(c)[:, :, None, None]), ex[:, 3]), md)]
            for i, hd in enumerate(heads):
                u = hd.used.float()
                hit = (hd.logp_all.argmax(-1) == ex[:, i]).float()
                nll[i] += (-hd.log_prob(ex[:, i]) * u).sum().item()
                agree[i] += (hit * u).sum().item()
                used[i] += u.sum().item()
                if i == 0:
                    vc = verb.cpu().numpy()
                    np.add.at(verb_count, vc, 1)
                    np.add.at(verb_agree, vc, hit.cpu().numpy())
        env.step(ex.cpu().numpy().astype(np.int32))
        done = torch.from_numpy((env.terminated | env.truncated).astype(np.float32)).to(dev)
    for i, n in enumerate(HEADS):
        print(f"{n:9s} used {int(used[i]):7d}  nll {nll[i] / max(used[i], 1):.3f}  argmax agrees {100 * agree[i] / max(used[i], 1):5.1f} %")
    print("verb argmax agreement by the teacher's verb:")
    for v, name in enumerate(VERBS):
        if verb_count[v]:
            print(f"  {name:18s} {100 * verb_count[v] / verb_count.sum():5.1f} % of decisions, agrees {100 * verb_agree[v] / verb_count[v]:5.1f} %")
    env.close()


if __name__ == "__main__":
    main()
