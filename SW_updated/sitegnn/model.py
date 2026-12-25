"""Residue scoring network. Module names match the frozen state dictionaries."""
import torch
from torch import nn


def mlp(width):
    return nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), nn.Dropout(0.1))


class MessageLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layer_norm_h = nn.LayerNorm(width)
        self.layer_norm_e = nn.LayerNorm(width)
        self.gate_node = nn.Linear(width, width)
        self.proj_src = nn.Linear(width, width)
        self.proj_dst = nn.Linear(width, width)
        self.proj_edge = nn.Linear(width, width)
        self.edge_mlp = mlp(width)
        self.edge2node = nn.Linear(width, width)
        self.gate_edge = nn.Linear(width, width)
        self.proj_node = nn.Linear(width, width)
        self.node_mlp = mlp(width)

    def forward(self, h, edges, e, degree):
        src, dst = edges
        x = self.layer_norm_h(h)
        gate = self.gate_node(x).sigmoid()
        left = (self.proj_src(x) * gate)[src]
        right = (self.proj_dst(x) * gate)[dst]
        update = self.proj_edge(self.layer_norm_e(e)) * (left + right) / 2
        e = e + self.edge_mlp(update)
        y = self.layer_norm_e(e)
        messages = self.edge2node(y) * self.gate_edge(y).sigmoid()
        pooled = torch.zeros_like(h)
        for endpoint in (dst, src):
            pooled.scatter_add_(0, endpoint[:, None].expand_as(messages), messages)
        pooled = pooled / (degree.clamp_min(1) + 1e-6)
        return h + self.node_mlp(self.proj_node(x) * pooled), e


def embedding(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width * 2), nn.SiLU(),
                         nn.Linear(width * 2, width))


class Backbone(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.emb_node = embedding(inputs + 1, width)
        self.emb_edge = embedding(5, width)
        self.layers = nn.ModuleList(MessageLayer(width) for _ in range(8))
        self.out_norm = nn.LayerNorm(width)
        self.out_node = nn.Linear(width, width)
        self.out_edge = nn.Linear(width, 1)  # Retained for strict checkpoint loading.

    def forward(self, nodes, edges, features):
        degree = nodes.new_zeros((len(nodes), 1))
        for endpoint in edges:
            degree.index_add_(0, endpoint, nodes.new_ones((len(endpoint), 1)))
        h = self.emb_node(torch.cat((nodes, degree.log1p()), dim=1))
        e = self.emb_edge(features)
        for layer in self.layers:
            h, e = layer(h, edges, e, degree)
        return self.out_node(self.out_norm(h))


class Predictor(nn.Module):
    def __init__(self, task, channels):
        super().__init__()
        width = 64 if task == 'active' else 128
        inputs = 30 + int(task == 'allosteric')
        self.inner = nn.Module()
        self.inner.backbone = Backbone(inputs + 16, width)
        self.inner.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                        nn.SiLU(), nn.Dropout(0), nn.Linear(width, 1))
        self.enm_norm = nn.Identity() if task == 'cryptic' else nn.LayerNorm(channels)
        self.enm_proj = nn.Linear(channels, 16)
        nn.init.zeros_(self.enm_proj.weight)
        nn.init.zeros_(self.enm_proj.bias)

    def forward(self, node, edge_index, edge, enm):
        dynamics = self.enm_proj(self.enm_norm(enm.repeat_interleave(2, dim=0)))
        h = self.inner.backbone(torch.cat((node, dynamics), dim=1), edge_index, edge)
        return self.inner.head(h).reshape(-1, 2).mean(dim=1)
