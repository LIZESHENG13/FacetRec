"""Memory-bounded exact CE and an explicitly approximate facet-SCE adaptation."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class _ChunkedFacetCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, catalog, targets, chunk):
        log_z = states.new_full((len(states),), -torch.inf)
        for start in range(0, len(catalog), chunk):
            fused = (states @ catalog[start:start + chunk].T).logsumexp(1)
            log_z = torch.logaddexp(log_z, fused.logsumexp(-1))
        positive = (states * catalog[targets, None]).sum(-1).logsumexp(1)
        ctx.save_for_backward(states, catalog, targets, log_z)
        ctx.chunk = chunk
        return (log_z - positive).mean()

    @staticmethod
    def backward(ctx, upstream):
        states, catalog, targets, log_z = ctx.saved_tensors
        state_grad = torch.zeros_like(states)
        catalog_grad = torch.zeros_like(catalog)
        for start in range(0, len(catalog), ctx.chunk):
            stop = min(len(catalog), start + ctx.chunk)
            block = catalog[start:stop]
            logits = states @ block.T
            fused = logits.logsumexp(1)
            coefficient = (fused - log_z[:, None]).exp()
            selected = (targets >= start) & (targets < stop)
            rows = selected.nonzero(as_tuple=True)[0]
            coefficient[rows, targets[rows] - start] -= 1
            derivative = coefficient[:, None] * logits.softmax(1) / len(states)
            state_grad += derivative @ block
            catalog_grad[start:stop] = torch.einsum("bkc,bkd->cd", derivative, states)
        return state_grad * upstream, catalog_grad * upstream, None, None


def chunked_ce(states, catalog, targets, chunk=4096):
    """Exact catalog CE for one or several LSE-composed preference vectors.

    Includes item zero, as in dense training. Inference still
    masks padding and all observed items. Numerical differences are roundoff.
    """
    if states.ndim == 2:
        states = states[:, None]
    return _ChunkedFacetCE.apply(states, catalog, targets, chunk)


def facet_sce(states, catalog, targets, *, buckets=32, bucket_users=32,
              bucket_items=1024, generator=None):
    """Bucket-MIPS SCE, adapted to score every selected item with *all* facets.

    Follows AIRI Scalable-SASRec's mix_x retrieval and maximum per-user bucket
    loss. The proposal uses every facet; positive items are always scored with
    every facet too. This is approximate CE, not an exact CE implementation.
    """
    if states.ndim == 2:
        states = states[:, None]
    batch, facets, width = states.shape
    with torch.no_grad():
        flat = states.detach().flatten(0, 1)
        omega = torch.randn(len(flat), buckets, device=states.device,
                             dtype=states.dtype, generator=generator) / width ** .25
        directions = omega.T @ flat
        # A user enters a bucket if any one of its facets supports its direction.
        relevance = (directions @ flat.T).view(buckets, batch, facets).amax(-1)
        users = relevance.topk(min(batch, bucket_users), -1).indices
        affinity = directions @ catalog.detach().T
        affinity[:, 0] = -torch.inf
        items = affinity.topk(min(len(catalog) - 1, bucket_items), -1).indices
    queries = states[users]
    weights = catalog[items]
    negative = torch.einsum("nbkd,ncd->nbkc", queries, weights).logsumexp(-2)
    negative = negative.masked_fill(targets[users, None].eq(items[:, None]), -torch.inf)
    positive = (queries * catalog[targets[users]][:, :, None]).sum(-1).logsumexp(-1)
    loss = torch.logsumexp(torch.cat((negative, positive[..., None]), -1), -1) - positive
    per_user = states.new_zeros(batch)
    per_user.scatter_reduce_(0, users.flatten(), loss.flatten(), reduce="amax", include_self=False)
    covered = torch.zeros(batch, device=states.device, dtype=torch.bool)
    covered[users.flatten()] = True
    return per_user[covered].mean()
