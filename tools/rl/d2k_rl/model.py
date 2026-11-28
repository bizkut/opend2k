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
    def __init__(self, spec: dict, width: int = 64, blocks: int = 1):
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

    def encode(self, planes: torch.Tensor, scalars: torch.Tensor):
        f = F.relu(self.blocks(self.patch(planes.float() * (1.0 / 255.0))))  # (B, w, G, G)
        pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        return f, self.trunk(torch.cat([pooled, self.scalar_mlp(scalars)], 1))

    def get_value(self, planes, scalars):
        return self.value(self.encode(planes, scalars)[1]).squeeze(-1)

    def forward(self, planes, scalars, masks, actions=None, greedy: bool = False):
        """Returns actions (B, 5), log-prob (B,), entropy (B,), value (B,). `masks` is the uint8
        (B, mask_size) env mask; with `actions` given they are evaluated instead of sampled."""
        B = planes.shape[0]
        ar = torch.arange(B, device=planes.device)
        f, h = self.encode(planes, scalars)
        value = self.value(h).squeeze(-1)
        masks = masks.bool()
        rows = masks[:, self.V:].view(B, self.V, -1)
        sample = actions is None
        out = torch.zeros(B, 5, dtype=torch.long, device=planes.device) if sample else actions.long()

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
