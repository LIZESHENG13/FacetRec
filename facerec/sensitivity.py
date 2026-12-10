"""Facet-count controls with fixed encoder capacity and explicit anchors."""

import torch
from torch import nn

from .ablations import FacetAblation


class GeneralFacetReadout(FacetAblation):
    def __init__(self, encoder, steps=1, *, facets=2, single_anchor="latest", **kwargs):
        if facets < 1 or single_anchor not in ("latest", "mean"):
            raise ValueError("Invalid facet count or anchor")
        self.facets = facets
        self.single_anchor = single_anchor
        super().__init__(encoder, steps, **kwargs)
        fractions = (torch.tensor([float(single_anchor == "mean")]) if facets == 1
                     else torch.linspace(0., 1., facets))
        self.register_buffer("anchor_fraction", fractions, persistent=False)

    def init_readout(self, width, dropout):
        super().init_readout(width, dropout)
        if self.facets == 2:
            return  # Preserve the two-facet initialization.
        initial = (torch.tensor([0. if self.single_anchor == "mean" else -.5])
                   if self.facets == 1 else torch.linspace(-.5, 0., self.facets))
        self.recency = nn.Parameter(initial[None].expand(self.heads, -1).clone())

    def history(self, items):
        tokens, anchors, valid = super().history(items)
        if self.facets == 2:
            return tokens, anchors, valid
        if self.facets == 1:
            index = int(self.single_anchor == "mean")
            return tokens, anchors[:, index:index + 1], valid
        t = self.anchor_fraction[None, :, None]
        queries = (1 - t) * anchors[:, :1] + t * anchors[:, 1:2]
        return tokens, queries, valid

    def time_bias(self, start, end, phase):
        if self.facets == 2:
            return super().time_bias(start, end, phase)
        drift = (start + end - 1)[:, None] * phase
        return (drift[:, None] * (1 - 2 * self.anchor_fraction)[None, :, None]).log1p()


class OneLatest(GeneralFacetReadout):
    def __init__(self, encoder, steps=1, **kwargs):
        super().__init__(encoder, steps, facets=1, single_anchor="latest", **kwargs)


class OneMean(GeneralFacetReadout):
    def __init__(self, encoder, steps=1, **kwargs):
        super().__init__(encoder, steps, facets=1, single_anchor="mean", **kwargs)


class FourFacets(GeneralFacetReadout):
    def __init__(self, encoder, steps=1, **kwargs):
        super().__init__(encoder, steps, facets=4, **kwargs)


class EightFacets(GeneralFacetReadout):
    def __init__(self, encoder, steps=1, **kwargs):
        super().__init__(encoder, steps, facets=8, **kwargs)


SENSITIVITY_VARIANTS = {"k1-latest": OneLatest, "k1-mean": OneMean,
                        "k4": FourFacets, "k8": EightFacets}
