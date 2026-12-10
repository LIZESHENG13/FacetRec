"""Behavioral checks for the new matched controls, without training a benchmark."""

import copy
import json

import torch

from .controls import VARIANTS, build_control, make_causal
from .losses import chunked_ce, facet_sce
from .encoder import build_history_encoder


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    encoder = build_history_encoder(80, 8, 64, 2, matched=True).eval()
    items = torch.tensor([[4, 3, 2, 1, 0, 0, 0, 0],
                          [8, 7, 6, 5, 4, 3, 2, 1]])
    base = build_control(copy.deepcopy(encoder), "full").eval()
    contextual = build_control(copy.deepcopy(encoder), "context-recency").eval()
    contextual.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        error = (base.logits(base(items)) - contextual.logits(contextual(items))).abs().max().item()
    assert error == 0, error
    chronological = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    changed = chronological.clone()
    changed[:, 4:] = torch.tensor([31, 32, 33, 34])
    causal = make_causal(copy.deepcopy(encoder)).eval()
    with torch.no_grad():
        x = causal.encode_history(chronological, mask_padding=True)[0]
        y = causal.encode_history(changed, mask_padding=True)[0]
        causal_error = (x[:, :4] - y[:, :4]).abs().max().item()
        x = encoder.encode_history(chronological, mask_padding=True)[0]
        y = encoder.encode_history(changed, mask_padding=True)[0]
        noncausal_change = (x[:, :4] - y[:, :4]).abs().max().item()
    assert causal_error < 1e-6 and noncausal_change > 1e-4
    checks = {}
    for variant in VARIANTS:
        model = build_control(copy.deepcopy(encoder), variant).eval()
        scores = model.logits(model(items))
        loss = torch.nn.functional.cross_entropy(scores, torch.tensor([12, 13]))
        loss.backward()
        assert scores.shape == (2, 81) and torch.isfinite(scores).all()
        if "query-" in variant:
            assert model.query_seeds.grad.abs().sum() > 0
            if variant.startswith("dynamic"):
                assert model.query_generator.weight.grad.abs().sum() > 0
        if variant == "context-kernels":
            assert model.kernel_gate.weight.grad.abs().sum() > 0
        checks[variant] = {"finite_forward_backward": True,
                           "parameters": sum(p.numel() for p in model.parameters())}
    x = torch.randn(4, 2, 5, dtype=torch.float64, requires_grad=True)
    w = torch.randn(19, 5, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0, 7, 17, 7])
    dense = torch.nn.functional.cross_entropy((x @ w.T).logsumexp(1), target)
    exact = chunked_ce(x, w, target, chunk=7)
    dense_grad = torch.autograd.grad(dense, (x, w), retain_graph=True)
    exact_grad = torch.autograd.grad(exact, (x, w))
    gradient_error = max((a-b).abs().max().item() for a,b in zip(dense_grad, exact_grad))
    assert abs(dense.item()-exact.item()) < 1e-12 and gradient_error < 1e-12
    approximate = facet_sce(x, w, target.clamp_min(1), buckets=3, bucket_users=4, bucket_items=18)
    assert torch.isfinite(approximate)
    report = dict(exact_ce_loss_error=abs(dense.item()-exact.item()),
                  exact_ce_gradient_max_error=gradient_error,
                  context_recency_initial_logits_max_error=error,
                  causal_prefix_max_error=causal_error,
                  bidirectional_prefix_change=noncausal_change, variants=checks)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
