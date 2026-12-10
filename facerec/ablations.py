"""Component replacements for FaceRec."""

from .model import MultiQueryEncoderReadout


class FacetAblation(MultiQueryEncoderReadout):
    fusion = "logsumexp"
    shared_anchor = False
    learned_recency = True

    def init_readout(self, width, dropout):
        super().init_readout(width, dropout)
        if not self.learned_recency:
            self.recency.data.zero_()
            self.recency.requires_grad_(False)

    def history(self, items):
        tokens, anchors, valid = super().history(items)
        if self.shared_anchor:
            anchors = anchors[:, :1].expand_as(anchors)
        return tokens, anchors, valid

    def logits(self, state):
        catalog = self.encoder.get_all_item_emb()
        if self.fusion == "mean":
            return state.mean(dim=1) @ catalog.T
        scores = state @ catalog.T
        if self.fusion == "max":
            return scores.amax(dim=1)
        return scores.logsumexp(dim=1)


class DualMean(FacetAblation):
    compete_for_history = False
    fusion = "mean"


class CompetitiveMean(FacetAblation):
    fusion = "mean"


class IndependentAttention(FacetAblation):
    compete_for_history = False


class SharedAnchor(FacetAblation):
    shared_anchor = True


class MaxComposition(FacetAblation):
    fusion = "max"


class NoRecency(FacetAblation):
    learned_recency = False


VARIANTS = {
    "dual-mean": DualMean,
    "competitive-mean": CompetitiveMean,
    "independent-attention": IndependentAttention,
    "shared-anchor": SharedAnchor,
    "max-composition": MaxComposition,
    "no-recency": NoRecency,
}
