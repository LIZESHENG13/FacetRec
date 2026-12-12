"""Inference-only execution of a trained FacetRec checkpoint, without retraining."""

import torch
from torch import nn
from torch.nn import functional as F


class FacetInference(nn.Module):
    """Use explicit SDPA and remove training-trajectory bookkeeping at inference.

    Inputs are the same reversed, right-padded history windows expected by the
    model. No catalog statistics, labels, or additional features are consumed.
    Parameters are shared with the trained model. The learned interval offset
    is evaluated once and cached because the deployed path always uses [0,1].
    """

    def __init__(self, model):
        super().__init__()
        if model.steps != 1 or not model.mask_encoder_padding:
            raise ValueError("This inference path requires the one-step masked FacetRec model")
        self.encoder = model.encoder
        self.interval = model.interval
        self.recency = model.recency
        self.heads = model.heads
        self.register_buffer("positions", torch.arange(self.encoder.encoder_seq_len), persistent=False)
        self.register_buffer("query_offset", model.interval.weight[:, 1].detach().clone(), persistent=False)

    @staticmethod
    def heads_view(value, heads):
        return value.unflatten(-1, (heads, -1)).transpose(1, 2)

    def states(self, reversed_tokens):
        length = reversed_tokens.ne(0).sum(dim=1, keepdim=True)
        positions = self.positions[:reversed_tokens.size(1)]
        valid = positions < length
        index = (length - positions - 1).clamp_min(0)
        tokens = reversed_tokens.gather(1, index).masked_fill(~valid, 0)
        hidden = self.encoder.item_emb(tokens).masked_fill(~valid[..., None], 0)
        hidden = self.encoder.norm(hidden + self.encoder.position_emb(positions)[None])
        # Padding is also made well-defined for empty histories, as upstream.
        allowed = valid | ~valid.any(dim=1, keepdim=True)
        for layer in self.encoder.encoder[:-1]:
            attention = layer.attention
            q, k, v = F.linear(hidden, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
            context = F.scaled_dot_product_attention(
                self.heads_view(q, self.heads), self.heads_view(k, self.heads),
                self.heads_view(v, self.heads), attn_mask=allowed[:, None, None, :], dropout_p=0.)
            context = context.transpose(1, 2).flatten(2)
            hidden = layer.norm1(hidden + attention.out_proj(context))
            hidden = layer.norm2(hidden + layer.ffn(hidden))
        rows = torch.arange(len(tokens), device=tokens.device)
        recent = hidden[rows, length[:, 0].clamp_min(1) - 1]
        pooled = hidden.masked_fill(~valid[..., None], 0).sum(1) / length.clamp_min(1)
        pooled = torch.where(length > 0, pooled, recent)
        anchors = torch.stack((recent, pooled), dim=1)
        layer = self.encoder.encoder[-1]
        attention = layer.attention
        width = hidden.size(-1)
        k, v = F.linear(hidden, attention.in_proj_weight[width:], attention.in_proj_bias[width:]).chunk(2, dim=-1)
        q = F.linear(anchors, attention.in_proj_weight[:width], attention.in_proj_bias[:width])
        q = self.heads_view(q + self.query_offset[None, None], self.heads)
        k, v = self.heads_view(k, self.heads), self.heads_view(v, self.heads)
        age = (length - 1 - positions).clamp_min(0).to(hidden.dtype).log1p()
        affinity = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
        affinity = affinity + self.recency[None, :, :, None] * age[:, None, None]
        affinity = affinity + affinity.log_softmax(dim=2)
        weights = affinity.masked_fill(~allowed[:, None, None], -torch.inf).softmax(-1)
        context = (weights @ v).transpose(1, 2).flatten(2)
        state = layer.norm1(anchors + attention.out_proj(context))
        return layer.norm2(state + layer.ffn(state))

    def forward(self, reversed_tokens):
        states = self.states(reversed_tokens)
        scores = states @ self.encoder.get_all_item_emb().T
        # Exactly two facets: avoid the generic reduction's temporary exp and
        # reduction tensors. logaddexp is the same stable two-term log-sum-exp.
        return torch.logaddexp(scores[:, 0], scores[:, 1])
