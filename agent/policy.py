"""Actor-critic over the state graph (after the heterogeneous-graph policy of Yu et
al., IEEE TASE 2025, with the action space extended from assigning given subtasks
to building them).

Type-specific encoders embed target, region, UAV and team nodes; a graph-attention
layer lets every node attend to every other node; the actor scores each feasible
candidate from the embeddings of the nodes it involves and its pair features; the
critic estimates the state value from the pooled embeddings.

forward_batch() evaluates a list of planning states at once (variable numbers of
nodes and candidates are padded and masked), which keeps PPO updates fast.
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical

from config.params import HIDDEN
from agent.encoding import TARGET_DIM, REGION_DIM, UAV_DIM, TEAM_DIM, GLOBAL_DIM, PAIR_DIM
from agent.task_model import KINDS

NODE_TYPES = ("target", "region", "uav", "team")


def mlp(i, o, h=HIDDEN):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class BuilderPolicy(nn.Module):
    def __init__(self, h=HIDDEN):
        super().__init__()
        self.enc = nn.ModuleDict({"target": mlp(TARGET_DIM, h), "region": mlp(REGION_DIM, h),
                                  "uav": mlp(UAV_DIM, h), "team": mlp(TEAM_DIM, h)})
        self.type_emb = nn.Embedding(5, h)
        self.glob = mlp(GLOBAL_DIM, h)
        self.attn = nn.MultiheadAttention(h, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(h)
        self.ff = mlp(h, h)
        self.norm2 = nn.LayerNorm(h)
        self.kind_emb = nn.Embedding(len(KINDS), h)
        self.actor = nn.Sequential(nn.Linear(4 * h + PAIR_DIM, 2 * h), nn.ReLU(),
                                   nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 1))
        self.critic = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 1))
        self.h = h

    # ------------------------------------------------------------------
    def forward_batch(self, obs_list):
        """Returns (logits [B, Cmax] with -inf on padding, cand_mask [B, Cmax], value [B]).

        Fully vectorized: the samples' nodes and candidates are concatenated and
        scattered into padded tensors with index arithmetic, no per-sample loop."""
        B, h = len(obs_list), self.h
        ar = torch.arange(B)
        cnt = {k: torch.tensor([o[k].shape[0] for o in obs_list]) for k in NODE_TYPES}
        off, acc = {}, torch.ones(B, dtype=torch.long)
        for k in NODE_TYPES:
            off[k] = acc.clone()
            acc = acc + cnt[k]
        n_nodes = acc                                   # 1 (global) + all nodes
        Nmax = int(n_nodes.max())
        nodes = torch.zeros(B, Nmax, h)
        nodes[:, 0] = self.glob(torch.cat([o["global"] for o in obs_list], 0)) + self.type_emb.weight[0]
        for j, k in enumerate(NODE_TYPES):
            c = cnt[k]
            tot = int(c.sum())
            if tot == 0:
                continue
            e = self.enc[k](torch.cat([o[k] for o in obs_list], 0)) + self.type_emb.weight[j + 1]
            b_idx = torch.repeat_interleave(ar, c)
            start = torch.cumsum(c, 0) - c
            local = torch.arange(tot) - torch.repeat_interleave(start, c)
            nodes = nodes.index_put((b_idx, off[k][b_idx] + local), e)
        pad = torch.arange(Nmax).unsqueeze(0) >= n_nodes.unsqueeze(1)

        a, _ = self.attn(nodes, nodes, nodes, key_padding_mask=pad)
        nodes = self.norm(nodes + a)
        nodes = self.norm2(nodes + self.ff(nodes))
        nodes = nodes.masked_fill(pad.unsqueeze(-1), 0.0)

        # critic: global node + mean of the other nodes
        cnt_rest = (~pad).sum(1, keepdim=True).clamp(min=2) - 1
        value = self.critic(torch.cat([nodes[:, 0], nodes[:, 1:].sum(1) / cnt_rest], -1)).squeeze(-1)

        # actor: gather the nodes each candidate refers to
        cc = torch.tensor([o["kind"].shape[0] for o in obs_list])
        Cmax, totc = int(cc.max()), int(cc.sum())
        cb = torch.repeat_interleave(ar, cc)
        cl = torch.arange(totc) - torch.repeat_interleave(torch.cumsum(cc, 0) - cc, cc)
        kind = torch.cat([o["kind"] for o in obs_list])
        et = torch.cat([o["ent_type"] for o in obs_list]); ei = torch.cat([o["ent_idx"] for o in obs_list])
        xt = torch.cat([o["ex_type"] for o in obs_list]); xi = torch.cat([o["ex_idx"] for o in obs_list])
        pair = torch.cat([o["pair"] for o in obs_list], 0)
        ent_pos = torch.where(et == 1, off["target"][cb] + ei,
                              torch.where(et == 2, off["region"][cb] + ei, torch.zeros_like(ei)))
        ex_pos = torch.where(xt == 1, off["uav"][cb] + xi,
                             torch.where(xt == 2, off["team"][cb] + xi, torch.zeros_like(xi)))
        ent = nodes[cb, ent_pos] * (et > 0).float().unsqueeze(-1)
        ex = nodes[cb, ex_pos] * (xt > 0).float().unsqueeze(-1)
        x = torch.cat([self.kind_emb(kind), ent, ex, nodes[cb, 0], pair], -1)
        score = self.actor(x).squeeze(-1)
        logits = torch.full((B, Cmax), float("-inf")).index_put((cb, cl), score)
        cmask = torch.zeros(B, Cmax, dtype=torch.bool).index_put((cb, cl), torch.ones(totc, dtype=torch.bool))
        return logits, cmask, value

    def forward(self, obs):
        logits, cmask, value = self.forward_batch([obs])
        return logits[0][cmask[0]], value[0]

    def act(self, obs, greedy=False):
        with torch.no_grad():
            logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        a = torch.argmax(logits) if greedy else dist.sample()
        return int(a), float(dist.log_prob(a)), float(value)
