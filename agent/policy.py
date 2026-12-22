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
        """Returns (logits [B, Cmax] with -inf on padding, cand_mask [B, Cmax], value [B])."""
        B, h = len(obs_list), self.h
        sizes = [[o[k].shape[0] for k in NODE_TYPES] for o in obs_list]
        n_nodes = [1 + sum(s) for s in sizes]
        Nmax = max(n_nodes)
        nodes = torch.zeros(B, Nmax, h)
        pad = torch.ones(B, Nmax, dtype=torch.bool)

        g = self.glob(torch.cat([o["global"] for o in obs_list], 0)) + self.type_emb.weight[0]
        nodes[:, 0] = g
        offsets = []                                   # per sample: start index of each type
        for b, s in enumerate(sizes):
            off, acc = {}, 1
            for k, n in zip(NODE_TYPES, s):
                off[k] = acc
                acc += n
            offsets.append(off)
            pad[b, :n_nodes[b]] = False
        for j, k in enumerate(NODE_TYPES):
            xs = [o[k] for o in obs_list]
            if sum(x.shape[0] for x in xs) == 0:
                continue
            e = self.enc[k](torch.cat(xs, 0)) + self.type_emb.weight[j + 1]
            p = 0
            for b, x in enumerate(xs):
                n = x.shape[0]
                if n:
                    nodes[b, offsets[b][k]:offsets[b][k] + n] = e[p:p + n]
                    p += n

        a, _ = self.attn(nodes, nodes, nodes, key_padding_mask=pad)
        nodes = self.norm(nodes + a)
        nodes = self.norm2(nodes + self.ff(nodes))
        nodes = nodes.masked_fill(pad.unsqueeze(-1), 0.0)

        # critic: global node + mean of the other nodes
        cnt = (~pad).sum(1, keepdim=True).clamp(min=2) - 1
        mean_rest = (nodes[:, 1:].sum(1)) / cnt
        value = self.critic(torch.cat([nodes[:, 0], mean_rest], -1)).squeeze(-1)

        # actor: gather the nodes each candidate refers to
        Cmax = max(o["kind"].shape[0] for o in obs_list)
        kind = torch.zeros(B, Cmax, dtype=torch.long)
        ent_pos = torch.zeros(B, Cmax, dtype=torch.long)
        ex_pos = torch.zeros(B, Cmax, dtype=torch.long)
        ent_on = torch.zeros(B, Cmax, 1)
        ex_on = torch.zeros(B, Cmax, 1)
        pair = torch.zeros(B, Cmax, PAIR_DIM)
        cmask = torch.zeros(B, Cmax, dtype=torch.bool)
        for b, o in enumerate(obs_list):
            c = o["kind"].shape[0]
            cmask[b, :c] = True
            kind[b, :c] = o["kind"]
            pair[b, :c] = o["pair"]
            off = offsets[b]
            et, ei = o["ent_type"], o["ent_idx"]
            base_e = torch.where(et == 1, off["target"], off["region"])
            ent_pos[b, :c] = torch.where(et > 0, base_e + ei, torch.zeros_like(ei))
            ent_on[b, :c, 0] = (et > 0).float()
            xt, xi = o["ex_type"], o["ex_idx"]
            base_x = torch.where(xt == 1, off["uav"], off["team"])
            ex_pos[b, :c] = torch.where(xt > 0, base_x + xi, torch.zeros_like(xi))
            ex_on[b, :c, 0] = (xt > 0).float()
        idx = torch.arange(B).unsqueeze(1)
        ent = nodes[idx, ent_pos] * ent_on
        ex = nodes[idx, ex_pos] * ex_on
        glob = nodes[:, 0:1].expand(-1, Cmax, -1)
        x = torch.cat([self.kind_emb(kind), ent, ex, glob, pair], -1)
        logits = self.actor(x).squeeze(-1).masked_fill(~cmask, float("-inf"))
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
