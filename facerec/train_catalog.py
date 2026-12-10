"""From-scratch review controls with the matched training protocol."""

import argparse
import hashlib
import json
import os
import numpy as np
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .controls import VARIANTS, build_control
from .losses import chunked_ce, facet_sce
from .data import load_data
from .data import packed_prefix_sets, prefix_sets
from .encoder import build_history_encoder
from .evaluation import evaluate
from .utils import write_report
from .utils import set_seed


def atomic_save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def source_hashes():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--objective", choices=("exact", "sce"), default="exact")
    parser.add_argument("--train-prefix-budget", type=int)
    parser.add_argument("--eval-user-budget", type=int)
    parser.add_argument("--catalog-chunk", type=int, default=4096)
    parser.add_argument("--sce-items", type=int, default=1024)
    parser.add_argument("--window", type=int, help="History truncation only; identical train/validation/test targets")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = args.output / "metrics.json"
    if metrics.exists() and json.loads(metrics.read_text()).get("status") == "complete":
        print("Already complete", args.output, flush=True)
        return
    set_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    count, native_window, users = load_data(args.data)
    window = args.window or native_window
    if window < 1:
        raise ValueError("Window must be positive")
    sequences = list(users.values())
    if args.smoke:
        sequences = sequences[:256]
    training_prefixes = sum(max(0, len(sequence) - 3) for sequence in sequences)
    longest = max(map(len, sequences)) - 1
    packed = training_prefixes * (4 * longest + 8 * min(longest, window)) > 2**30
    data = (packed_prefix_sets(sequences, window, device) if packed
            else prefix_sets(sequences, window, device))
    if args.eval_user_budget:
        selection = np.random.RandomState(2026)
        for split in ("validation", "test"):
            if len(data[split]) > args.eval_user_budget:
                indices = np.sort(selection.choice(len(data[split]), args.eval_user_budget, replace=False))
                data[split] = data[split].select(torch.as_tensor(indices, device=device))
    encoder = build_history_encoder(count, window, 64, 2, matched=True)
    model = build_control(encoder, args.variant).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.0005, weight_decay=0.)
    permutation = torch.Generator(device=device).manual_seed(args.seed + 1)
    train = data["train"]
    report = dict(status="running", variant=args.variant, dataset=args.dataset, seed=args.seed,
                  label="next item", initialization="from scratch; same matched encoder initialization",
                  steps=model.steps, width=64, history_depth=2, attention_heads=2,
                  native_max_len=native_window, item_count=count,
                  encoder_causal=args.variant.startswith("causal-"),
                  temporal_input="event positions only; no timestamps",
                  catalog_objective=args.objective, exact_catalog_chunk=args.catalog_chunk,
                  sce_buckets=32, sce_users_per_bucket=32, sce_items_per_bucket=args.sce_items,
                  train_prefix_budget=args.train_prefix_budget, eval_user_budget=args.eval_user_budget,
                  eval_user_selection="fixed numpy seed 2026, without replacement, independent of outcomes",
                  lr=0.0005, batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
                  epoch_limit=args.epochs, eval_every=4, patience=6, weight_decay=0.,
                  dropout=0.4, max_len=window, gradient_clip=1.,
                  mask_encoder_padding=True, mask_training_seen=False, recent_prefixes=False,
                  data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  source_sha256=source_hashes(), parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in trainable),
                  training_prefixes=len(train), validation_users=len(data["validation"]),
                  host=platform.node(), physical_gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                  fusion=model.fusion, compete_for_history=model.compete_for_history,
                  shared_anchor=model.shared_anchor, learned_recency=model.learned_recency,
                  smoke=args.smoke, curve=[])
    best_path, last_path = args.output / "best.pt", args.output / "last.pt"
    start_epoch, updates, stale, best, previous_elapsed = 0, 0, 0, -float("inf"), 0.
    if last_path.exists():
        saved = torch.load(last_path, map_location=device, weights_only=False)
        if saved["report"]["source_sha256"] != report["source_sha256"]:
            raise RuntimeError("Refusing to resume after source code changed")
        if saved["report"]["data_sha256"] != report["data_sha256"]:
            raise RuntimeError("Refusing to resume with different data")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        report = saved["report"]
        start_epoch, updates, stale = saved["epoch"], saved["updates"], saved["stale"]
        best = report["validation"]["Hit@20"]
        previous_elapsed = report["elapsed_seconds"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng"]])
        permutation.set_state(saved["permutation_rng"].cpu())
        print("Resumed epoch", start_epoch, flush=True)
    write_report(metrics, report)
    started = time.monotonic()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        if stale >= 6:
            break
        model.train()
        order = torch.randperm(len(train), device=device, generator=permutation)
        if args.train_prefix_budget:
            order = order[:args.train_prefix_budget]
        total = torch.zeros((), device=device)
        examples = 0
        for index, indices in enumerate(order.split(args.batch_size)):
            if args.smoke and index >= 2:
                break
            batch = train.select(indices)
            states = model(batch.items, batch.seen)
            catalog = model.encoder.get_all_item_emb()
            loss = (chunked_ce(states, catalog, batch.targets, args.catalog_chunk) if args.objective == "exact"
                    else facet_sce(states, catalog, batch.targets, bucket_items=args.sce_items))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite review-control loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step()
            total += loss.detach() * len(batch)
            examples += len(batch)
            updates += 1
        report.update(last_epoch=epoch, elapsed_seconds=previous_elapsed + time.monotonic() - started)
        if epoch in (1, args.epochs) or epoch % 4 == 0:
            validation = evaluate(model, data["validation"], args.eval_batch_size, args.seed)["one_step"]
            report["curve"].append(dict(epoch=epoch, updates=updates,
                                         elapsed_seconds=previous_elapsed + time.monotonic() - started,
                                         ranking_loss=total.item() / examples, validation=validation))
            if validation["Hit@20"] > best:
                best, stale = validation["Hit@20"], 0
                report.update(best_epoch=epoch, best_updates=updates, validation=validation)
                atomic_save(best_path, dict(model=model.state_dict(), variant=args.variant,
                                           config={k: v for k, v in report.items() if k != "curve"}, epoch=epoch))
            else:
                stale += 1
            print(f"epoch={epoch} updates={updates} CE={total.item()/examples:.5f} "
                  f"val_hit20={validation['Hit@20']:.4f} stale={stale} "
                  f"elapsed={report['elapsed_seconds']:.0f}s", flush=True)
        report["stale"] = stale
        atomic_save(last_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                   epoch=epoch, updates=updates, stale=stale, report=report,
                                   python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                                   torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                                   permutation_rng=permutation.get_state()))
        write_report(metrics, report)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    report["test"] = evaluate(model, data["test"], args.eval_batch_size, args.seed)["one_step"]
    report.update(status="complete", test_users=len(data["test"]),
                  elapsed_seconds=previous_elapsed + time.monotonic() - started)
    atomic_save(best_path, dict(model=model.state_dict(), variant=args.variant,
                               config={k: v for k, v in report.items() if k != "curve"}, epoch=report["best_epoch"]))
    write_report(metrics, report)
    last_path.unlink(missing_ok=True)
    print("COMPLETE", args.variant, args.dataset, args.seed, report["test"], flush=True)


if __name__ == "__main__":
    main()
