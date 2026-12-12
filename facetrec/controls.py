"""Matched controls for FacetRec component and sensitivity experiments.

Temporal controls use event age, because the shared input contains item IDs,
not elapsed timestamps. They are not reproductions of the CTA model.
"""

import torch
from torch import nn

from .ablations import FacetAblation, VARIANTS as COMPONENT_ABLATIONS
from .sensitivity import GeneralFacetReadout, SENSITIVITY_VARIANTS
from .encoder import EncoderLayer
from .model import RecurrentReadout


class CausalEncoderLayer(EncoderLayer):
    def forward(self, x, padding=None):
        causal = torch.ones(x.size(1), x.size(1), device=x.device,
                            dtype=torch.bool).triu(1)
        output, _ = self.attention(x, x, x, attn_mask=causal,
                                   key_padding_mask=padding, need_weights=False)
        hidden = self.norm1(x + self.dropout1(output))
        return self.norm2(hidden + self.dropout2(self.ffn(hidden)))


def make_causal(encoder):
    # Preserve every parameter and its initialization, including RNG state.
    for layer in encoder.encoder:
        layer.__class__ = CausalEncoderLayer
    return encoder


class LearnedQueries(GeneralFacetReadout):
    """Trainable global queries, with the same competition and LSE scoring."""

    def __init__(self, encoder, steps=1, *, facets=2, dynamic=False, **kwargs):
        super().__init__(encoder, steps, facets=facets, **kwargs)
        self.dynamic = dynamic
        width = encoder.item_emb.embedding_dim
        # Do not alter training dropout RNG relative to other matched arms.
        with torch.random.fork_rng(devices=[]):
            self.query_seeds = nn.Parameter(torch.empty(facets, width))
            nn.init.normal_(self.query_seeds, std=.02)
            if dynamic:
                self.query_generator = nn.Linear(2 * width, facets * width)
                nn.init.normal_(self.query_generator.weight, std=.02)
                nn.init.zeros_(self.query_generator.bias)

    def history(self, items):
        # Obtain the two actual history anchors, rather than interpolated K anchors.
        tokens, anchors, valid = FacetAblation.history(self, items)
        queries = self.query_seeds[None].expand(len(items), -1, -1)
        if self.dynamic:
            queries = queries + self.query_generator(anchors.flatten(1)).view_as(queries)
        return tokens, queries, valid


class ContextRecency(FacetAblation):
    """History-conditioned log-age coefficients; initialized to the full model."""

    def __init__(self, encoder, steps=1, **kwargs):
        super().__init__(encoder, steps, **kwargs)
        with torch.random.fork_rng(devices=[]):
            self.recency_context = nn.Linear(encoder.item_emb.embedding_dim,
                                              self.heads, bias=False)
            nn.init.zeros_(self.recency_context.weight)

    def temporal_bias(self, state, age):
        coefficient = self.recency[None] + self.recency_context(state).transpose(1, 2)
        return coefficient[..., None] * age[:, None, None]

    def attention_weights(self, state, start, end, memory, *, coverage_bias=None):
        keys, _, padding, age, phase, *_ = memory
        affinity = self.query_scores(state, start, end, keys)
        affinity = affinity + self.temporal_bias(state, age) + self.time_bias(start, end, phase)[:, None]
        if coverage_bias is not None:
            affinity = affinity - coverage_bias
        if self.compete_for_history:
            affinity = affinity + affinity.log_softmax(dim=2)
        return affinity.masked_fill(padding[:, None, None], -torch.inf).softmax(-1)


class ContextKernels(ContextRecency):
    """Context-gated log, square-root and linear event-age kernels."""

    def __init__(self, encoder, steps=1, **kwargs):
        super().__init__(encoder, steps, **kwargs)
        # Replace the unused coefficient map, so all stored parameters are used.
        del self.recency_context
        with torch.random.fork_rng(devices=[]):
            self.kernel_gate = nn.Linear(encoder.item_emb.embedding_dim, self.heads * 3)
            nn.init.zeros_(self.kernel_gate.weight)
            nn.init.zeros_(self.kernel_gate.bias)
        self.kernel_scale = nn.Parameter(torch.ones(self.heads, 2, 3))

    def temporal_bias(self, state, age):
        raw_age = age.expm1()
        maximum = raw_age.amax(-1, keepdim=True).clamp_min(1)
        span = age.amax(-1, keepdim=True)
        kernels = torch.stack((age, (raw_age / maximum).sqrt() * span,
                               raw_age / maximum * span), dim=-2)
        gate = self.kernel_gate(state).unflatten(-1, (self.heads, 3)).permute(0, 2, 1, 3).softmax(-1)
        mixture = (gate * self.kernel_scale[None])[..., None] * kernels[:, None, None]
        return self.recency[None, :, :, None] * mixture.sum(-2)


VARIANTS = {
    **COMPONENT_ABLATIONS,
    **SENSITIVITY_VARIANTS,
    "facet-count-4": GeneralFacetReadout,
    "facet-count-8": GeneralFacetReadout,
    "full": FacetAblation,
    "encoder": None,
    "causal-full": FacetAblation,
    "causal-encoder": None,
    "learned-query-2": (2, False),
    "learned-query-4": (4, False),
    "dynamic-query-2": (2, True),
    "dynamic-query-4": (4, True),
    "context-recency": ContextRecency,
    "context-kernels": ContextKernels,
}


def build_control(encoder, variant):
    if variant.startswith("causal-"):
        make_causal(encoder)
    arm = VARIANTS[variant]
    if variant.startswith("facet-count-"):
        return arm(encoder, 1, facets=int(variant.rsplit("-", 1)[1]), heads=2,
                   mask_encoder_padding=True)
    if arm is None:
        model = RecurrentReadout(encoder, 0, mask_encoder_padding=True)
        model.fusion = "single vector"
        model.compete_for_history = model.shared_anchor = model.learned_recency = False
        return model
    if isinstance(arm, tuple):
        return LearnedQueries(encoder, facets=arm[0], dynamic=arm[1], heads=2,
                              mask_encoder_padding=True)
    return arm(encoder, 1, heads=2, dropout=0., mask_encoder_padding=True)
