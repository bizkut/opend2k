"""Policy/value network for the OpenD2K environment (docs/rl-training-plan.md §3.2, §6 Phase 3).

The observation planes are cut into 4x4-tile patches (a stride-4 convolution), so the feature map
is the G x G action grid; residual 3x3 blocks mix neighbouring cells. An MLP encodes the
scalars. The action is autoregressive and masked: verb -> (building, unit, source cell) given the
verb -> target cell given verb and source. A head whose mask row is all zero is unused by the
sampled verb and contributes nothing to the log-prob or the entropy.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

_NEG = -1e9


class _Head:
    """Masked categorical with plain tensor ops (torch.distributions is slow on MPS)."""

    def __init__(self, logits: torch.Tensor, mask: torch.Tensor):
        self.used = mask.any(-1)
        m = mask | ~self.used.unsqueeze(-1)
        self.logp_all = F.log_softmax(logits.masked_fill(~m, _NEG), -1)

    def sample(self, greedy: bool = False) -> torch.Tensor:
        if greedy:
            return torch.where(self.used, self.logp_all.argmax(-1), 0)
        g = -torch.log(-torch.log(torch.rand_like(self.logp_all).clamp_(1e-10, 1.0)))
        return torch.where(self.used, (self.logp_all + g).argmax(-1), 0)

    def log_prob(self, a: torch.Tensor) -> torch.Tensor:
        lp = self.logp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        return torch.where(self.used, lp, 0.0)

    def entropy(self) -> torch.Tensor:
        p = self.logp_all.exp()
        e = -(p * self.logp_all.clamp(min=_NEG / 2)).sum(-1)
        return torch.where(self.used, e, 0.0)


class _Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1)
        self.b = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.relu(self.a(F.relu(x))))


class Policy(nn.Module):
    def __init__(self, spec: dict, width: int = 64, blocks: int = 1, recurrent: bool = False):
        super().__init__()
        C, S, G = spec["planes"], spec["obs_size"], spec["grid"]
        if S != 4 * G:
            raise ValueError(f"the model needs obs_size == 4 * grid (got {S}, {G})")
        self.V, self.NB, self.NU, self.cells = spec["verbs"], spec["building_items"], spec["unit_items"], spec["cells"]
        self.G = G
        w = width
        self.patch = nn.Conv2d(C, w, 4, stride=4)
        self.blocks = nn.Sequential(*(_Res(w) for _ in range(blocks)))
        self.scalar_mlp = nn.Sequential(nn.Linear(spec["scalars"], 128), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(2 * w + 128, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.value = nn.Linear(256, 1)
        self.verb = nn.Linear(256, self.V)
        self.verb_emb = nn.Embedding(self.V, 32)
        self.ctx = nn.Sequential(nn.Linear(256 + 32, 256), nn.ReLU())
        self.building = nn.Linear(256, self.NB)
        self.unit = nn.Linear(256, self.NU)
        self.src_film = nn.Linear(256, w)
        self.src = nn.Conv2d(w, 1, 1)
        self.dst_film = nn.Linear(256, w)
        self.dst = nn.Sequential(nn.Conv2d(w + 1, 32, 1), nn.ReLU(), nn.Conv2d(32, 1, 1))
        for m in (self.verb, self.building, self.unit):
            nn.init.orthogonal_(m.weight, 0.01)
            nn.init.zeros_(m.bias)
        # Memory (Phase 4a): an LSTM over decisions, added residually through a zero-initialised
        # projection, so a non-recurrent checkpoint loaded into it behaves exactly as before.
        self.recurrent = recurrent
        if recurrent:
            self.core = nn.LSTMCell(256, 256)
            self.core_out = nn.Linear(256, 256)
            nn.init.zeros_(self.core_out.weight)
            nn.init.zeros_(self.core_out.bias)

    def initial_state(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.recurrent:
            return None
        z = torch.zeros(batch, 256, device=device)
        return z, z.clone()

    def _core(self, h, state, done):
        """One memory step. `done` (B,) float: 1 where a new episode starts at this observation."""
        if not self.recurrent:
            return h, None
        keep = (1.0 - done).unsqueeze(-1)
        hx, cx = self.core(h, (state[0] * keep, state[1] * keep))
        return h + self.core_out(hx), (hx, cx)

    def encode(self, planes: torch.Tensor, scalars: torch.Tensor):
        f = F.relu(self.blocks(self.patch(planes.float() * (1.0 / 255.0))))  # (B, w, G, G)
        pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        return f, self.trunk(torch.cat([pooled, self.scalar_mlp(scalars)], 1))

    def get_value(self, planes, scalars, state=None, done=None):
        h = self.encode(planes, scalars)[1]
        if self.recurrent:
            h, _ = self._core(h, state, done)
        return self.value(h).squeeze(-1)

    def forward(self, planes, scalars, masks, actions=None, greedy: bool = False, state=None, done=None):
        """Returns actions (B, 5), log-prob (B,), entropy (B,), value (B,), new memory state (None
        without memory). `masks` is the uint8 (B, mask_size) env mask; with `actions` given they
        are evaluated instead of sampled. Recurrent models need `state` and `done`."""
        f, h = self.encode(planes, scalars)
        h, state = self._core(h, state, done)
        return (*self._heads(f, h, masks, actions, greedy), state)

    def forward_seq(self, planes, scalars, masks, actions, dones, state):
        """Evaluate a (T, B, ...) sequence from memory `state`: encodes all T*B observations at
        once, runs the memory over T, then the heads. Returns log-prob, entropy, value (T, B)."""
        T, B = planes.shape[:2]
        f, h = self.encode(planes.flatten(0, 1), scalars.flatten(0, 1))
        if self.recurrent:
            h = h.view(T, B, -1)
            outs = []
            for t in range(T):
                o, state = self._core(h[t], state, dones[t])
                outs.append(o)
            h = torch.stack(outs).flatten(0, 1)
        _, logp, ent, value = self._heads(f, h, masks.flatten(0, 1), actions.flatten(0, 1), False)
        return logp.view(T, B), ent.view(T, B), value.view(T, B)

    def _heads(self, f, h, masks, actions, greedy):
        B = f.shape[0]
        ar = torch.arange(B, device=f.device)
        value = self.value(h).squeeze(-1)
        masks = masks.bool()
        rows = masks[:, self.V:].view(B, self.V, -1)
        sample = actions is None
        out = torch.zeros(B, 5, dtype=torch.long, device=f.device) if sample else actions.long()

        d = _Head(self.verb(h), masks[:, : self.V])
        if sample:
            out[:, 0] = d.sample(greedy)
        verb = out[:, 0]
        logp, ent = d.log_prob(verb), d.entropy()

        mb, mu, ms, md = torch.split(rows[ar, verb], [self.NB, self.NU, self.cells, self.cells], 1)
        c = self.ctx(torch.cat([h, self.verb_emb(verb)], 1))

        def head(logits, mask, k):
            nonlocal logp, ent
            hd = _Head(logits, mask)
            if sample:
                out[:, k] = hd.sample(greedy)
            logp = logp + hd.log_prob(out[:, k])
            ent = ent + hd.entropy()

        head(self.building(c), mb, 1)
        head(self.unit(c), mu, 2)
        head(self.src(F.relu(f + self.src_film(c)[:, :, None, None])).flatten(1), ms, 3)
        src_map = F.one_hot(out[:, 3], self.cells).float().view(B, 1, self.G, self.G)
        fd = F.relu(f + self.dst_film(c)[:, :, None, None])
        head(self.dst(torch.cat([fd, src_map], 1)).flatten(1), md, 4)
        return out, logp, ent, value
