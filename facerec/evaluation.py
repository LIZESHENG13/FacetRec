"""Full-catalog ranking metrics."""

import torch

from .model import mask_seen


@torch.inference_mode()
def evaluate(model, data, batch_size, seed):
    model.eval()
    device = data.targets.device
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    for offset in range(0, len(data), batch_size):
        batch = data.select(slice(offset, offset + batch_size))
        scores = mask_seen(model.logits(model(batch.items, batch.seen)), batch.seen)
        ranks = scores.topk(min(20, scores.size(1))).indices
        hits = ranks.eq(batch.targets[:, None])
        discount = torch.arange(2, ranks.size(1) + 2, device=device).float().log2().reciprocal()
        discounted = hits * discount
        totals += torch.stack((hits[:, :10].sum(), hits.sum(), discounted[:, :10].sum(), discounted.sum()))
    metrics = dict(zip(("Hit@10", "Hit@20", "NDCG@10", "NDCG@20"), (100 * totals / len(data)).tolist()))
    return {"one_step": metrics}
