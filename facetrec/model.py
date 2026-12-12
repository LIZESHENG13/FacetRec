"""Competitive facet readout and catalog scoring."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import chronological


class RecurrentReadout(nn.Module):
    instantaneous_time_offset = 0.0

    def __init__(self, encoder, steps, *, dropout=0.0, heads=1, mask_encoder_padding=False):
        super().__init__()
        self.encoder = encoder
        self.steps = steps
        self.heads = heads
        self.mask_encoder_padding = mask_encoder_padding
        if steps:
            self.init_readout(encoder.item_emb.embedding_dim, dropout)

    def init_readout(self, width, dropout):
        self.dropout = nn.Dropout(dropout)
        self.query = nn.Linear(width, width, bias=False)
        self.interval = nn.Linear(2, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        nn.init.zeros_(self.interval.weight)

    def history(self, items, *, layers=None):
        length = self.encoder.encoder_seq_len
        observed = chronological(items[:, :length])
        observed = F.pad(observed, (0, length - observed.size(1)))
        return self.encoder.encode_history(observed, mask_padding=self.mask_encoder_padding, layers=layers)

    def memory(self, tokens, valid, seen=None):
        key, value = self.key_value(self.dropout(tokens)).chunk(2, dim=-1)
        # A padded query has a defined softmax even for an empty sequence.
        padding = ~valid
        padding = padding & valid.any(dim=1, keepdim=True)
        if self.heads > 1:
            key = key.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            value = value.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            padding = padding[:, None]
        return key, value, padding

    def velocity(self, state, start, end, memory):
        query = self.query(state) + self.interval(torch.stack((start, end), dim=-1))
        return self.attend(query, memory)

    def attend(self, query, memory):
        key, value, padding = memory
        if self.heads > 1:
            query = query.unflatten(-1, (self.heads, -1))
            affinity = (key @ query.unsqueeze(-1)).squeeze(-1) * query.size(-1) ** -0.5
            weights = affinity.masked_fill(padding, -torch.inf).softmax(dim=-1)
            return (weights.unsqueeze(-2) @ value).flatten(1)
        affinity = torch.bmm(key, query.unsqueeze(-1)).squeeze(-1) * query.size(-1) ** -0.5
        weights = affinity.masked_fill(padding, -torch.inf).softmax(dim=-1)
        return torch.bmm(weights.unsqueeze(1), value).squeeze(1)

    def trajectory(self, initial, memory, steps, *, instantaneous=False):
        states = [initial]
        state = initial
        for step in range(steps):
            if instantaneous:
                time = (step + self.instantaneous_time_offset) / steps
                start = end = state.new_full((len(state),), time)
            else:
                start = state.new_full((len(state),), step / steps)
                end = state.new_full((len(state),), (step + 1) / steps)
            state = state + self.velocity(state, start, end, memory) / steps
            states.append(state)
        return states

    def forward(self, items, seen=None):
        tokens, initial, valid = self.history(items)
        if self.steps == 0:
            return initial
        memory = self.memory(tokens, valid, seen)
        return self.finalize(self.trajectory(initial, memory, self.steps)[-1], memory)

    def finalize(self, state, memory):
        return state

    def logits(self, state):
        return state @ self.encoder.get_all_item_emb().T



class RecurrentEncoderReadout(RecurrentReadout):
    """Run the final Transformer layer on an interval-conditioned preference query."""

    instantaneous_time_offset = 0.5

    def init_readout(self, width, dropout):
        self.interval = nn.Linear(2, width, bias=False)
        nn.init.zeros_(self.interval.weight)
        self.recency = nn.Parameter(torch.full((self.heads,), -0.5))

    def history(self, items):
        return super().history(items, layers=len(self.encoder.encoder) - 1)

    def memory(self, tokens, valid, seen=None):
        layer = self.encoder.encoder[-1]
        attention = layer.attention
        width = tokens.size(-1)
        keys, values = F.linear(tokens, attention.in_proj_weight[width:], attention.in_proj_bias[width:]).chunk(2, -1)
        keys = keys.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        values = values.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        padding = ~valid & valid.any(dim=1, keepdim=True)
        positions = torch.arange(tokens.size(1), device=tokens.device)
        length = valid.sum(dim=-1, keepdim=True)
        age = (length - 1 - positions).clamp_min(0).to(tokens.dtype)
        phase = (2 * (positions + 0.5) / length.clamp_min(1) - 1).masked_fill(~valid, 0)

        # Use the same dropout realization for every call along a training path.
        keep_attention = F.dropout(tokens.new_ones(keys.shape[:3]), attention.dropout, self.training)
        keep_attention_output = layer.dropout1(tokens.new_ones((len(tokens), width)))
        keep_ffn_output = layer.dropout2(tokens.new_ones((len(tokens), width)))
        return keys, values, padding, age.log1p(), phase, keep_attention, keep_attention_output, keep_ffn_output

    def query_scores(self, state, start, end, keys):
        attention = self.encoder.encoder[-1].attention
        width = state.size(-1)
        time = self.interval(torch.stack((start, end - start), dim=-1))
        query = F.linear(state, attention.in_proj_weight[:width], attention.in_proj_bias[:width])
        query = (query + time[:, None]).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        return (query @ keys.transpose(-1, -2)) * query.size(-1) ** -0.5

    def project_attention(self, weights, values, keep_attention, keep_attention_output):
        layer = self.encoder.encoder[-1]
        context = ((weights * keep_attention[:, :, None]) @ values).transpose(1, 2).flatten(2)
        return layer.attention.out_proj(context) * keep_attention_output[:, None]

    def finish_layer(self, state, keep_ffn_output):
        layer = self.encoder.encoder[-1]
        hidden = layer.norm1(state)
        return layer.norm2(hidden + layer.ffn(hidden) * keep_ffn_output[:, None])

    def update_query(self, state, weights, values, keep_attention, keep_attention_output, keep_ffn_output):
        context = self.project_attention(weights, values, keep_attention, keep_attention_output)
        return self.finish_layer(state + context, keep_ffn_output) - state

    def velocity(self, state, start, end, memory):
        keys, values, padding, age, phase, *dropout = memory
        query = state[:, None]
        affinity = self.query_scores(query, start, end, keys)
        bias = self.recency[None, :, None, None] * age[:, None, None]
        evidence = torch.log1p((start + end - 1)[:, None] * phase)
        weights = (affinity + bias + evidence[:, None, None]).masked_fill(padding[:, None, None], -torch.inf)
        return self.update_query(query, weights.softmax(-1), values, *dropout).squeeze(1)


class FacetRec(RecurrentEncoderReadout):
    """Read with separate recent and aggregate queries in the final Transformer layer."""

    compete_for_history = True

    def __init__(self, encoder, steps=1, *, dropout=0.0, heads=2, mask_encoder_padding=True):
        super().__init__(encoder, steps, dropout=dropout, heads=heads,
                         mask_encoder_padding=mask_encoder_padding)

    def init_readout(self, width, dropout):
        super().init_readout(width, dropout)
        self.recency = nn.Parameter(torch.tensor([[-0.5, 0.0]]).expand(self.heads, -1).clone())

    def history(self, items):
        tokens, recent, valid = super().history(items)
        count = valid.sum(dim=1, keepdim=True)
        pooled = tokens.masked_fill(~valid[..., None], 0).sum(dim=1) / count.clamp_min(1)
        pooled = torch.where(count > 0, pooled, recent)
        return tokens, torch.stack((recent, pooled), dim=1), valid

    def time_bias(self, start, end, phase):
        drift = (start + end - 1)[:, None] * phase
        return torch.stack((drift, -drift), dim=1).log1p()

    def attention_weights(self, state, start, end, memory, *, coverage_bias=None):
        keys, _, padding, age, phase, *_ = memory
        affinity = self.query_scores(state, start, end, keys)
        bias = self.recency[None, :, :, None] * age[:, None, None]
        evidence = self.time_bias(start, end, phase)
        affinity = affinity + bias + evidence[:, None]
        if coverage_bias is not None:
            affinity = affinity - coverage_bias
        # Each event is assigned competitively before each query reads its evidence.
        if self.compete_for_history:
            affinity = affinity + affinity.log_softmax(dim=2)
        return affinity.masked_fill(padding[:, None, None], -torch.inf).softmax(-1)

    def velocity(self, state, start, end, memory):
        weights = self.attention_weights(state, start, end, memory)
        return self.update_query(state, weights, memory[1], *memory[5:])

    def logits(self, state):
        return super().logits(state).logsumexp(dim=1)

def mask_seen(scores, seen):
    scores = scores.scatter(1, seen.long(), -torch.inf)
    scores[:, 0] = -torch.inf
    return scores
