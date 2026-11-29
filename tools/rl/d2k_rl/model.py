"""Masked autoregressive policy/value network for the OpenD2K environment.

Spatial patches and scalars are joined with pooled transformer-encoded entities before
the optional LSTM. The entity target is a pointer and selection is a nonempty
conditional Bernoulli over eligible entities.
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
        self.E = spec["max_entities"]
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
        # Target head input: the cell features, the source cell (one-hot), each cell's distance to
        # the source cell and its x / y position (all in grid units / G). With those a per-cell
        # rule can express "nearest enemy building to the squad" or "opposite the own base"; the
        # cell features alone cannot measure distance to the source.
        self.dst = nn.Sequential(nn.Conv2d(w + 4, 32, 1), nn.ReLU(), nn.Conv2d(32, 1, 1))
        self.entity_type = nn.Embedding(160, 16)
        self.entity_class = nn.Embedding(4, 4)
        self.entity_input = nn.Linear(spec["entity_features"] - 2 + 16 + 4, 64)
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True)
        self.entity_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.entity_join = nn.Linear(128, 256)
        self.target_query = nn.Linear(256, 64)
        self.select_context = nn.Linear(256, 64)
        self.select_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        ys, xs = torch.meshgrid(torch.arange(G, dtype=torch.float32), torch.arange(G, dtype=torch.float32), indexing="ij")
        self.register_buffer("cell_xy", torch.stack([xs, ys]).flatten(1), persistent=False)  # (2, G*G)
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

    def encode(self, planes: torch.Tensor, scalars: torch.Tensor, entities: torch.Tensor, entity_mask: torch.Tensor):
        f = F.relu(self.blocks(self.patch(planes.float() * (1.0 / 255.0))))
        pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        h = self.trunk(torch.cat([pooled, self.scalar_mlp(scalars)], 1))
        mask = entity_mask.bool()
        x = torch.cat([entities[..., :2], self.entity_type(entities[..., 2].long()),
                       self.entity_class(entities[..., 3].long()), entities[..., 4:]], -1)
        x = self.entity_input(x)
        padding = ~mask
        padding = torch.cat([(padding[:, :1] & mask.any(-1, keepdim=True)), padding[:, 1:]], 1)
        x = self.entity_encoder(x, src_key_padding_mask=padding)
        mean = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        maximum = x.masked_fill(~mask.unsqueeze(-1), _NEG).amax(1)
        maximum = torch.where(mask.any(-1, keepdim=True), maximum, 0.0)
        return f, h + self.entity_join(torch.cat([mean, maximum], 1)), x

    def get_value(self, planes, scalars, entities, entity_mask, state=None, done=None):
        h = self.encode(planes, scalars, entities, entity_mask)[1]
        if self.recurrent:
            h, _ = self._core(h, state, done)
        return self.value(h).squeeze(-1)

    def forward(self, planes, scalars, masks, entities, entity_mask, actions=None, greedy: bool = False, state=None, done=None):
        """Evaluate or sample the autoregressive action, with optional recurrent state."""
        f, h, x = self.encode(planes, scalars, entities, entity_mask)
        h, state = self._core(h, state, done)
        return (*self._heads(f, h, x, masks, actions, greedy)[:4], state)

    def forward_seq(self, planes, scalars, masks, entities, entity_mask, actions, dones, state, per_head: bool = False):
        """Evaluate a sequence; per_head returns seven head log-probs and usage counts."""
        T, B = planes.shape[:2]
        f, h, x = self.encode(planes.flatten(0, 1), scalars.flatten(0, 1),
                              entities.flatten(0, 1), entity_mask.flatten(0, 1))
        if self.recurrent:
            h = h.view(T, B, -1)
            outs = []
            for t in range(T):
                o, state = self._core(h[t], state, dones[t])
                outs.append(o)
            h = torch.stack(outs).flatten(0, 1)
        _, logp, ent, value, head_logp, head_used = self._heads(f, h, x, masks.flatten(0, 1), actions.flatten(0, 1), False)
        if per_head:
            return head_logp.view(T, B, 7), head_used.view(T, B, 7), ent.view(T, B), value.view(T, B)
        return logp.view(T, B), ent.view(T, B), value.view(T, B)

    def _heads(self, f, h, x, masks, actions, greedy):
        B = f.shape[0]
        ar = torch.arange(B, device=f.device)
        value = self.value(h).squeeze(-1)
        masks = masks.bool()
        rows = masks[:, self.V:].view(B, self.V, -1)
        sample = actions is None
        out = torch.zeros(B, 6 + self.E, dtype=torch.long, device=f.device) if sample else actions.long()

        d = _Head(self.verb(h), masks[:, : self.V])
        if sample:
            out[:, 0] = d.sample(greedy)
        verb = out[:, 0]
        logp, ent = d.log_prob(verb), d.entropy()
        head_logp, head_used = [logp], [d.used]

        mb, mu, ms, md, mt, msel = torch.split(rows[ar, verb], [self.NB, self.NU, self.cells, self.cells, self.E, self.E], 1)
        c = self.ctx(torch.cat([h, self.verb_emb(verb)], 1))

        def head(logits, mask, k):
            nonlocal logp, ent
            hd = _Head(logits, mask)
            if sample:
                out[:, k] = hd.sample(greedy)
            lp = hd.log_prob(out[:, k])
            logp = logp + lp
            head_logp.append(lp)
            head_used.append(hd.used)
            ent = ent + hd.entropy()

        head(self.building(c), mb, 1)
        head(self.unit(c), mu, 2)
        head(self.src(F.relu(f + self.src_film(c)[:, :, None, None])).flatten(1), ms, 3)
        head(self.dst_logits(F.relu(f + self.dst_film(c)[:, :, None, None]), out[:, 3]), md, 4)
        head((x * self.target_query(c).unsqueeze(1)).sum(-1) / 8.0, mt, 5)
        logits = self.select_head(x + self.select_context(c).unsqueeze(1)).squeeze(-1)
        log_not = F.logsigmoid(-logits) * msel
        if sample:
            if greedy:
                bits = (logits >= 0) & msel
                fallback = F.one_hot(logits.masked_fill(~msel, _NEG).argmax(-1), self.E).bool()
                bits = bits | (fallback & (msel.any(-1) & ~bits.any(-1)).unsqueeze(-1))
            else:
                # Sample the first set bit from its exact conditional distribution, then
                # draw all later bits independently.
                first_logits = log_not.cumsum(-1) - log_not + F.logsigmoid(logits)
                first = _Head(first_logits, msel).sample()
                positions = torch.arange(self.E, device=f.device).unsqueeze(0)
                bits = ((positions == first.unsqueeze(-1)) |
                        ((positions > first.unsqueeze(-1)) & (torch.rand_like(logits) < logits.sigmoid()))) & msel
            out[:, 6:] = bits.long()
        lp_bits = -F.binary_cross_entropy_with_logits(logits, out[:, 6:].float(), reduction="none")
        normalizer = (-torch.expm1(log_not.sum(-1))).clamp(min=1e-30).log()
        lp = (lp_bits * msel).sum(-1) - torch.where(msel.any(-1), normalizer, 0.0)
        p = logits.sigmoid()
        entropy = (F.softplus(logits) - p * logits) * msel
        logp = logp + lp
        ent = ent + entropy.sum(-1)
        head_logp.append(lp)
        head_used.append(msel.sum(-1))
        return out, logp, ent, value, torch.stack(head_logp, -1), torch.stack(head_used, -1).float()

    def dst_logits(self, fd: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        """Target-cell logits (B, G*G) from the FiLM-ed cell features and the source cell index."""
        B, G = fd.shape[0], self.G
        src_xy = self.cell_xy[:, src].T  # (B, 2)
        rel = self.cell_xy.unsqueeze(0) - src_xy.unsqueeze(-1)  # (B, 2, G*G)
        dist = rel.norm(dim=1, keepdim=True) / G
        src_map = F.one_hot(src, self.cells).float().unsqueeze(1)
        xy = (self.cell_xy / G).unsqueeze(0).expand(B, -1, -1)
        extra = torch.cat([src_map, dist, xy], 1).view(B, 4, G, G)
        return self.dst(torch.cat([fd, extra], 1)).flatten(1)

    def load_compatible(self, state: dict) -> list[str]:
        """Load matching tensors, retaining initialisation for new or incompatible weights."""
        own = self.state_dict()
        adapted, load = [], {}
        for k, v in state.items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                load[k] = v
            elif k in ("verb.weight", "verb.bias", "verb_emb.weight") and v.shape[0] < own[k].shape[0] \
                    and own[k].shape[1:] == v.shape[1:]:
                w = own[k].clone()
                w[:v.shape[0]] = v
                load[k] = w
                adapted.append(k)
            elif own[k].dim() >= 2 and own[k].dim() == v.dim() and own[k].shape[0] == v.shape[0] \
                    and own[k].shape[2:] == v.shape[2:] and own[k].shape[1] > v.shape[1]:
                w = torch.zeros_like(own[k])
                w[:, :v.shape[1]] = v
                load[k] = w
                adapted.append(k)
        self.load_state_dict(load, strict=False)
        return adapted

    def zero_inputs(self, entity_features: list[int] = (), scalars: list[int] = ()):
        """Zero the input weights of observation features a loaded checkpoint never saw (always 0
        in its layout, so their weights kept their random initialisation): a newly exposed feature
        then starts with no effect instead of a random one."""
        with torch.no_grad():
            for k in entity_features:  # entity_input columns: own/building (2), type emb (16), class emb (4), features 4..
                self.entity_input.weight[:, 2 + 16 + 4 + (k - 4)] = 0
            for k in scalars:
                self.scalar_mlp[0].weight[:, k] = 0
