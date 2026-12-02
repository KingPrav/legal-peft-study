"""Training loop, evaluation and results logging for one run."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Optional

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from .config import Config
from .data import prepare_datasets
from .model import build_model, count_parameters, load_tokenizer
from .utils import environment_info, peak_memory_gb, reset_peak_memory, resolve_device, set_seed


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def train_one_epoch(model, loader, optimizer, scheduler, cfg: Config, device, epoch: int) -> float:
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_loss, n_batches = 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        out = model(**_to_device(batch, device))
        loss = out["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {step}: {loss.item()}")
        (loss / cfg.grad_accum_steps).backward()

        is_update = (step + 1) % cfg.grad_accum_steps == 0 or (step + 1) == len(loader)
        if is_update:
            if cfg.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        n_batches += 1
        if step % cfg.log_every == 0:
            print(f"  epoch {epoch} step {step}/{len(loader)} | loss {loss.item():.4f} "
                  f"| lr {scheduler.get_last_lr()[0]:.2e}", flush=True)

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    """Chunk-level metrics (interim, Phase 1).

    Reported separately for chunks that contain the answer and chunks that do
    not, because most chunks contain no answer and a single blended number
    mostly rewards predicting "no answer". Document-level CUAD metrics
    (per-contract aggregation, F1, AUPR, precision@80% recall) are Phase 2.
    """
    model.eval()
    total_loss, n_batches = 0.0, 0
    pos_total = pos_exact = neg_total = neg_correct = 0

    for batch in loader:
        batch = _to_device(batch, device)
        out = model(**batch)
        total_loss += out["loss"].item()
        n_batches += 1

        pred_s = out["start_logits"].argmax(-1)
        pred_e = out["end_logits"].argmax(-1)
        gold_s, gold_e = batch["start_positions"], batch["end_positions"]
        is_pos = gold_s > 0

        pos_total += is_pos.sum().item()
        pos_exact += ((pred_s == gold_s) & (pred_e == gold_e) & is_pos).sum().item()
        neg_total += (~is_pos).sum().item()
        neg_correct += ((pred_s == 0) & (pred_e == 0) & ~is_pos).sum().item()

    total = pos_total + neg_total
    return {
        "eval_loss": total_loss / max(n_batches, 1),
        "answer_chunk_exact_match": pos_exact / pos_total if pos_total else None,
        "no_answer_chunk_accuracy": neg_correct / neg_total if neg_total else None,
        "chunk_exact_match": (pos_exact + neg_correct) / total if total else None,
        "eval_answer_chunks": pos_total,
        "eval_no_answer_chunks": neg_total,
    }


def run(cfg: Config, results_path: Optional[str] = None) -> dict:
    print(f"Run: {cfg.run_name}", flush=True)
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    print(f"Device: {device}", flush=True)

    tokenizer = load_tokenizer(cfg)
    train_ds, eval_ds, _, data_stats = prepare_datasets(cfg, tokenizer)
    print(f"Data: {json.dumps(data_stats)}", flush=True)
    if data_stats["train_chunks"]["answer_chunks"] == 0:
        print("WARNING: no training chunk contains an answer; increase train_subset.", flush=True)

    model = build_model(cfg, device)
    params = count_parameters(model)
    print(f"Parameters: {params}", flush=True)

    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              generator=generator, num_workers=cfg.num_workers)
    eval_loader = DataLoader(eval_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_updates = updates_per_epoch * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(cfg.warmup_ratio * total_updates), total_updates
    )

    reset_peak_memory(device)
    start = time.time()
    history = []
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, cfg, device, epoch)
        metrics = evaluate(model, eval_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} | " +
              " | ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)), flush=True)
    elapsed = time.time() - start
    peak = peak_memory_gb(device)

    result = {
        "run_name": cfg.run_name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": cfg.to_dict(),
        "environment": environment_info(device),
        "data": data_stats,
        "parameters": params,
        "final": history[-1],
        "history": history,
        "train_time_seconds": round(elapsed, 1),
        "peak_memory_gb": round(peak, 2) if peak is not None else None,
        # Peak memory is only comparable between runs on the same CUDA GPU.
        "peak_memory_source": device.type,
    }

    os.makedirs(cfg.output_dir, exist_ok=True)
    results_path = results_path or os.path.join(cfg.output_dir, "runs.jsonl")
    with open(results_path, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"Appended results to {results_path}", flush=True)

    if cfg.save_adapter:
        out_dir = os.path.join(cfg.output_dir, "adapters", cfg.run_name)
        model.backbone.save_pretrained(out_dir)
        torch.save(model.qa_outputs.state_dict(), os.path.join(out_dir, "qa_head.pt"))
        print(f"Saved adapter and QA head to {out_dir}", flush=True)

    return result
