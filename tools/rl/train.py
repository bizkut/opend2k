"""PPO training against the built-in AI (docs/rl-training-plan.md Phase 3). CleanRL-style: the
C++ VecEnv collects T steps from N envs, then several epochs of minibatch updates.

    uv run --project tools/rl python tools/rl/train.py --name easy1 --difficulty 0 --credits 10500 --bc-steps 3e6

--bc-steps N: the first N agent steps are behaviour cloning of the hand-scripted policy
(src/rl/scripted.hpp): the expert acts, the loss is its actions' negative log-likelihood plus the
value loss; PPO takes over afterwards. Writes runs/<name>/log.csv (one row per update) and
runs/<name>/model.pt (latest; also model_<update>.pt every --save-every updates). --resume PATH
continues a run; --init PATH only loads the weights (e.g. a BC model into a new PPO run).
"""

from __future__ import annotations

import argparse
import os
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from d2k_rl import INFO, VecEnv
from d2k_rl.model import Policy
from d2k_rl.stamps import check as check_stamps

RUNS = Path(__file__).resolve().parent / "runs"
PROFILE = bool(os.environ.get("D2K_PROFILE"))  # per-update rollout / update wall times


def imitation_nll(head_logp: torch.Tensor, head_used: torch.Tensor, verbs: torch.Tensor | None = None,
                  verb_balance: float = 0.0) -> torch.Tensor:
    """Negative log-likelihood of the expert's actions, balanced over the action heads: each head's
    NLL is averaged over the decisions that use it, then the heads are summed. A plain mean over
    decisions lets the rare heads (which building, about 1 % of decisions; the attack target)
    drown in the common ones - the cause of the wrong-factory failure in v1.23 (plan §11).

    verb_balance > 0 also weights each decision by (share of its expert verb in the batch) ** -verb_balance,
    so rare orders count more: teacher v3's gather and attack orders (6 % of decisions) were drowned by
    noop and repair (90 %) and copied 4-25 % of the time (plan §12.10)."""
    used = (head_used > 0).float()
    w = torch.ones_like(head_logp[..., 0])
    if verbs is not None and verb_balance > 0:
        share = torch.bincount(verbs.flatten(), minlength=int(verbs.max()) + 1).float() / verbs.numel()
        w = share[verbs].pow(-verb_balance)
        w = w / w.mean()
    used = used * w.unsqueeze(-1)
    per_head = -((head_logp / head_used.clamp(min=1)) * used).sum((0, 1)) / used.sum((0, 1)).clamp(min=1e-6)
    return per_head.sum()


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run")
    ap.add_argument("--map", default="2PLAY10.MAP")
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--steps", type=int, default=64, help="rollout length per env")
    ap.add_argument("--total", type=float, default=50e6, help="agent steps")
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--credits", type=int, default=5000)
    ap.add_argument("--house", type=int, default=0, help="agent house 0/1/2, -1 = random per episode")
    ap.add_argument("--scenario", type=int, choices=(0, 1), default=0)
    ap.add_argument("--battle-units", type=int, default=10)
    ap.add_argument("--opponent", type=int, choices=(0, 1), default=0)
    ap.add_argument("--micro", type=int, choices=(0, 1), default=0,
                    help="tank battle: the teacher copied in BC is 0 attack-move / 1 focus fire")
    ap.add_argument("--recurrent", action="store_true", help="LSTM memory over decisions (Phase 4a)")
    ap.add_argument("--obs-size", type=int, default=48)
    ap.add_argument("--grid", type=int, default=12)
    ap.add_argument("--ticks-per-step", type=int, default=8)
    ap.add_argument("--max-ticks", type=int, default=60000)
    ap.add_argument("--building-kill-bonus", type=float, default=0.0,
                    help="reward per credit of opponent building value destroyed (not annealed)")
    ap.add_argument("--verb-balance", type=float, default=0.0,
                    help="imitation: weight decisions by (batch share of the expert verb) ** -x; 0.5 = sqrt inverse frequency")
    ap.add_argument("--time-penalty", type=float, default=0.0, help="reward per decision (not annealed)")
    ap.add_argument("--anneal-shaping", type=float, default=30e6, help="agent steps until shaping reaches 0")
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.001)
    ap.add_argument("--bc-reg", type=float, default=0.5,
                    help="after BC: weight of the expert NLL on the visited states (DAgger-style), annealed to 0")
    ap.add_argument("--bc-reg-anneal", type=float, default=20e6, help="agent steps after BC until --bc-reg reaches 0")
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init", default="", help="checkpoint whose weights start this run")
    ap.add_argument("--bc-steps", type=float, default=0, help="agent steps of behaviour cloning first")
    ap.add_argument("--dagger", type=float, default=0.0,
                    help="behaviour cloning: probability that a game is played by the model's own actions (labels stay the teacher's)")
    a = ap.parse_args()
    if not 0.0 <= a.dagger <= 1.0:
        ap.error("--dagger must be in [0, 1]")
    return a


def main():
    a = parse()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)

    env = VecEnv(map=a.map, num_envs=a.envs, num_threads=a.threads, difficulty=a.difficulty, credits=a.credits,
                 house=a.house, obs_size=a.obs_size, grid=a.grid, ticks_per_step=a.ticks_per_step,
                 max_ticks=a.max_ticks, seed=a.seed * 100003, building_kill_bonus=a.building_kill_bonus,
                 time_penalty=a.time_penalty, scenario=a.scenario, battle_units=a.battle_units, opponent=a.opponent)
    env.micro = a.micro
    spec = env.spec
    model = Policy(spec, recurrent=a.recurrent).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    done_steps, update = 0, 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        check_stamps(ck, env.stamps, a.resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        done_steps, update = ck["steps"], ck["update"]
    elif a.init:
        ck = torch.load(a.init, map_location=dev)
        check_stamps(ck, env.stamps, a.init, allow_layout_mismatch=True)
        # Matching weights initialise the shared policy; new heads start fresh.
        try:
            adapted = model.load_compatible(ck["model"])
        except ValueError as err:
            raise SystemExit(f"--init {a.init}: {err}")
        if adapted:
            print(f"--init: adapted {adapted}", flush=True)
        if ck.get("stamps", {}).get("layout_version", 0) < 4 <= env.stamps["layout_version"]:
            # Layout 4 filled entity slots 20-22 and scalars 215-216 (plan §12.12), which older
            # checkpoints only ever saw as 0: start them with no effect.
            model.zero_inputs(entity_features=[20, 21, 22], scalars=[215, 216])
            print("--init: zeroed the input weights of the layout-4 rally features", flush=True)

    N, T = a.envs, a.steps
    P = (T, N, spec["planes"], spec["obs_size"], spec["obs_size"])
    planes = torch.zeros(P, dtype=torch.uint8, device=dev)
    scalars = torch.zeros((T, N, spec["scalars"]), device=dev)
    entities = torch.zeros((T, N, spec["max_entities"], spec["entity_features"]), device=dev)
    entity_masks = torch.zeros((T, N, spec["max_entities"]), dtype=torch.bool, device=dev)
    masks = torch.zeros((T, N, spec["mask_size"]), dtype=torch.uint8, device=dev)
    actions = torch.zeros((T, N, spec["action_heads"]), dtype=torch.long, device=dev)
    experts = torch.zeros_like(actions)
    logps = torch.zeros((T, N), device=dev)
    values = torch.zeros((T, N), device=dev)
    rewards = torch.zeros((T, N), device=dev)
    dones = torch.zeros((T, N), device=dev)

    env.reset()
    state = model.initial_state(N, dev)
    next_done = torch.zeros(N, device=dev)
    model_driven = torch.full((N,), -1, dtype=torch.long, device=dev)  # DAgger: -1 = not drawn yet
    recent = deque(maxlen=200)  # (outcome, return, length, ticks, invalid)
    log = open(run / "log.csv", "a", newline="")
    writer = csv.writer(log)
    if log.tell() == 0:
        writer.writerow(["update", "steps", "sps", "shaping", "episodes", "win", "loss", "trunc", "return", "length",
                         "ticks", "invalid", "pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac"])
    total_eps = 0
    t_start = time.perf_counter()
    while done_steps < a.total:
        shaping = max(0.0, 1.0 - done_steps / a.anneal_shaping) if a.anneal_shaping > 0 else 1.0
        env.set_shaping(shaping)
        t0 = time.perf_counter()
        state0 = None if state is None else (state[0].clone(), state[1].clone())
        bc = done_steps < a.bc_steps
        bc_reg = 0.0 if bc or a.bc_reg_anneal <= 0 else a.bc_reg * max(0.0, 1.0 - (done_steps - a.bc_steps) / a.bc_reg_anneal)
        if not bc and done_steps - N * T < a.bc_steps:
            recent.clear()  # first PPO rollout: episode stats of the policy, not of the expert
        for t in range(T):
            planes[t] = torch.from_numpy(env.planes).to(dev)
            scalars[t] = torch.from_numpy(env.scalars).to(dev)
            entities[t] = torch.from_numpy(env.entities).to(dev)
            entity_masks[t] = torch.from_numpy(env.entity_mask).to(dev)
            masks[t] = torch.from_numpy(env.masks).to(dev)
            dones[t] = next_done
            if bc or bc_reg > 0:
                experts[t] = torch.from_numpy(env.scripted_actions()).to(dev)
            with torch.no_grad():
                act, logp, _, v, state_next = model(planes[t], scalars[t], masks[t], entities[t], entity_masks[t],
                                                    experts[t] if bc else None, state=state, done=next_done)
                drive = act
                if bc and a.dagger > 0:
                    # DAgger (plan §12.14): the labels stay the teacher's actions on every visited
                    # state, but a share of the games is played by the model's own sampled actions,
                    # so it also learns in the states its own mistakes lead to (a whole game each:
                    # per-step mixing would let the teacher undo the mistake on the next step).
                    own, *_ = model(planes[t], scalars[t], masks[t], entities[t], entity_masks[t], None,
                                    state=state, done=next_done)
                    restart = next_done.bool() | (model_driven < 0)
                    model_driven = torch.where(restart, (torch.rand(N, device=dev) < a.dagger).long(), model_driven)
                    drive = torch.where(model_driven.bool().unsqueeze(1), own, act)
                state = state_next
            actions[t], logps[t], values[t] = act, logp, v
            env.step(drive.cpu().numpy().astype(np.int32))
            rewards[t] = torch.from_numpy(env.rewards).to(dev)
            # Truncated (time limit, not decided): bootstrap from the episode's own last
            # observation, which the env kept before the auto-reset.
            trunc_idx = np.flatnonzero(env.truncated)
            if trunc_idx.size:
                ti = torch.from_numpy(trunc_idx).to(dev)
                with torch.no_grad():
                    fv = model.get_value(torch.from_numpy(env.final_planes[trunc_idx]).to(dev),
                                         torch.from_numpy(env.final_scalars[trunc_idx]).to(dev),
                                         torch.from_numpy(env.final_entities[trunc_idx]).to(dev),
                                         torch.from_numpy(env.final_entity_mask[trunc_idx]).to(dev),
                                         None if state is None else (state[0][ti], state[1][ti]),
                                         torch.zeros(len(trunc_idx), device=dev))
                rewards[t, ti] += a.gamma * fv
            d = (env.terminated | env.truncated).astype(bool)
            next_done = torch.from_numpy(d.astype(np.float32)).to(dev)
            for i in np.flatnonzero(d):
                inf = env.info[i]
                recent.append((inf[INFO.index("outcome")], inf[INFO.index("return")], inf[INFO.index("length")],
                               inf[INFO.index("ticks")], inf[INFO.index("invalid_actions")]))
                total_eps += 1
        done_steps += N * T
        if PROFILE:
            if dev.type == "mps":
                torch.mps.synchronize()
            t_roll = time.perf_counter() - t0

        # GAE. Every episode end cuts the trace; truncated ones already carry gamma * V(final
        # observation) in their last reward (above).
        with torch.no_grad():
            next_value = model.get_value(torch.from_numpy(env.planes).to(dev), torch.from_numpy(env.scalars).to(dev),
                                         torch.from_numpy(env.entities).to(dev), torch.from_numpy(env.entity_mask).to(dev),
                                         state, next_done)
            adv = torch.zeros_like(rewards)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nonterm = 1.0 - (next_done if t == T - 1 else dones[t + 1])
                nv = next_value if t == T - 1 else values[t + 1]
                delta = rewards[t] + a.gamma * nv * nonterm - values[t]
                last = delta + a.gamma * a.lam * nonterm * last
                adv[t] = last
            returns = adv + values

        # Minibatches are groups of whole environments, so the memory replays each env's
        # sequence from its state at the start of the rollout.
        clipfracs, kls = [], []
        envs_per_mb = max(1, N // a.minibatches)
        for _ in range(a.epochs):
            perm = torch.randperm(N, device=dev)
            for s in range(0, N, envs_per_mb):
                e = perm[s: s + envs_per_mb]
                st = None if state0 is None else (state0[0][e], state0[1][e])
                head_logp, head_used, ent, newv = model.forward_seq(planes[:, e], scalars[:, e], masks[:, e],
                                                                    entities[:, e], entity_masks[:, e],
                                                                    actions[:, e], dones[:, e], st, per_head=True)
                newlogp = head_logp.sum(-1)
                old = logps[:, e]
                ratio = (newlogp - old).exp()
                with torch.no_grad():
                    kls.append(((ratio - 1) - (newlogp - old)).mean())
                    clipfracs.append(((ratio - 1).abs() > a.clip).float().mean().item())
                madv = adv[:, e]
                madv = (madv - madv.mean()) / (madv.std() + 1e-8)
                if bc:  # the expert's actions (they are the actions taken): head-balanced NLL
                    pg = imitation_nll(head_logp, head_used, actions[:, e, 0], a.verb_balance)
                else:
                    pg = torch.max(-madv * ratio, -madv * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                v_loss = 0.5 * ((newv - returns[:, e]) ** 2).mean()
                entropy = ent.mean()
                if bc:
                    loss = pg + a.vf * v_loss
                else:
                    loss = pg - a.ent * entropy + a.vf * v_loss
                    if bc_reg > 0:
                        expert_hl, expert_hu, _, _ = model.forward_seq(planes[:, e], scalars[:, e], masks[:, e],
                                                                       entities[:, e], entity_masks[:, e],
                                                                       experts[:, e], dones[:, e], st, per_head=True)
                        loss = loss + bc_reg * imitation_nll(expert_hl, expert_hu, experts[:, e, 0], a.verb_balance)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
                opt.step()
        if PROFILE:
            if dev.type == "mps":
                torch.mps.synchronize()
            print(f"profile: rollout {t_roll:.1f} s, update {time.perf_counter() - t0 - t_roll:.1f} s", flush=True)
        update += 1

        sps = N * T / (time.perf_counter() - t0)
        kl_all = torch.stack(kls)  # every minibatch of this update, not just the last one
        kl_mean, kl_max = kl_all.mean().item(), kl_all.max().item()
        if recent:
            r = np.array(recent)
            # Per-game rates of the last 200 finished episodes. In steady state each env slot
            # plays an i.i.d. sequence of games, so the finished games are an unbiased sample
            # (only evaluations that start all slots together and stop early are biased).
            win, loss_, trunc = (r[:, 0] > 0).mean(), (r[:, 0] < 0).mean(), (r[:, 0] == 0).mean()
            ret, length, ticks, invalid = r[:, 1].mean(), r[:, 2].mean(), r[:, 3].mean(), r[:, 4].mean()
        else:
            win = loss_ = trunc = ret = length = ticks = invalid = float("nan")
        writer.writerow([update, done_steps, f"{sps:.0f}", f"{shaping:.3f}", total_eps, f"{win:.3f}", f"{loss_:.3f}",
                         f"{trunc:.3f}", f"{ret:.3f}", f"{length:.0f}", f"{ticks:.0f}", f"{invalid:.2f}",
                         f"{pg.item():.4f}", f"{v_loss.item():.4f}", f"{entropy.item():.3f}", f"{kl_mean:.4f}",
                         f"{np.mean(clipfracs):.3f}"])
        log.flush()
        if update % 10 == 0 or update == 1:
            el = time.perf_counter() - t_start
            print(f"upd {update:5d} steps {done_steps / 1e6:7.2f}M sps {sps:6.0f} eps {total_eps:5d} "
                  f"win {win:.2f} loss {loss_:.2f} trunc {trunc:.2f} ret {ret:+.2f} len {length:.0f} "
                  f"{'bc-nll' if bc else 'pg'} {pg.item():.3f} v {v_loss.item():.3f} ent {entropy.item():.2f} "
                  f"kl {kl_mean:.4f} klmax {kl_max:.4f} shaping {shaping:.2f} bc-reg {bc_reg:.2f} [{el / 60:.1f} min]", flush=True)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "steps": done_steps, "update": update,
              "spec": spec, "args": vars(a), "stamps": env.stamps}
        if update % a.save_every == 0:
            torch.save(ck, run / f"model_{update}.pt")
        if update % 10 == 0:
            torch.save(ck, run / "model.pt")
    torch.save(ck, run / "model.pt")
    env.close()


if __name__ == "__main__":
    main()
