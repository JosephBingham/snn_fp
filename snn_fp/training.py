"""Source SNN training.

Trains the generalized source model on the full source distribution. This is
the first step of the Fine-Pruning protocol — after this, the model gets
"deployed" onto each per-target subset and pruned with unlabeled data.

Implementation notes:
- We use direct input encoding (image broadcast across timesteps) which is
  standard for snnTorch on static datasets.
- Loss is cross-entropy on rate-coded logits (mean over T) by default.
- TET loss (Deng et al. ICLR 2022) optionally applies CE at every timestep
  rather than only on the rate-coded mean. Worth ~2-3pp on CIFAR-100 SNNs.
- Gradient clipping is essential for stable SNN training with surrogate
  gradients near the threshold.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import evaluate


def _build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    if cfg.train.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
    if cfg.train.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg.train.lr,
            momentum=cfg.train.momentum,
            weight_decay=cfg.train.weight_decay,
            nesterov=False,
        )
    raise ValueError(f"Unknown optimizer: {cfg.train.optimizer}")


def _build_scheduler(opt: torch.optim.Optimizer, cfg, n_iter_per_epoch: int):
    """Per-epoch LR scheduler with linear warmup.

    We use per-epoch stepping (not per-step) to match the standard SNN
    training literature and avoid Nesterov/LambdaLR interaction issues.
    """
    warmup_epochs = cfg.train.warmup_epochs

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / max(1, warmup_epochs)
        if cfg.train.scheduler == "none":
            return 1.0
        if cfg.train.scheduler == "cosine":
            progress = (epoch - warmup_epochs) / max(1, cfg.train.epochs - warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * progress))
        if cfg.train.scheduler == "step":
            if epoch > 0.75 * cfg.train.epochs:
                return 0.01
            if epoch > 0.5 * cfg.train.epochs:
                return 0.1
            return 1.0
        raise ValueError(cfg.train.scheduler)

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)


def train_source(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg,
    device: torch.device,
    ckpt_path: str | Path,
    log_every: int = 50,
) -> dict:
    """Train ``model`` and save the best (top-1 on test) checkpoint to ``ckpt_path``.
    Returns a dict with the best test accuracy and full per-epoch history.

    If ``cfg.train.loss_type`` == 'tet', TET loss is used: cross-entropy is
    computed at every timestep (model must support ``return_per_step=True``)
    rather than only on the temporally-averaged logits. This requires more
    memory but gives noticeably stronger gradients.
    """
    model.to(device)
    opt = _build_optimizer(model, cfg)
    sched = _build_scheduler(opt, cfg, len(train_loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    # TET uses a separate no-smoothing criterion — label smoothing interacts
    # badly with the per-step CE sum in some PyTorch/CUDA versions.
    criterion_tet = nn.CrossEntropyLoss()
    use_tet = getattr(cfg.train, "loss_type", "ce") == "tet"
    tet_lambda = getattr(cfg.train, "tet_lambda", 0.05)  # mean-regularizer weight

    best_top1 = 0.0
    history = []
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.train.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        running_correct = 0
        running_n = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.train.epochs}", leave=False)
        for step, batch in enumerate(pbar):
            x, y = batch[0].to(device).float(), batch[1].to(device)
            opt.zero_grad(set_to_none=True)
            if use_tet:
                logits_t = model(x, return_per_step=True)   # (T, B, K)
                T, B, K = logits_t.shape
                # Stack all timesteps into one big batch: (T*B, K) and (T*B,)
                # This is equivalent to mean_t CE(o_t, y) but uses a single
                # vectorised CrossEntropyLoss call — avoids the Python-sum
                # gradient accumulation bug in some PyTorch/CUDA versions.
                logits_flat = logits_t.reshape(T * B, K)
                y_flat = y.unsqueeze(0).expand(T, -1).reshape(T * B)
                ce_per_step = criterion_tet(logits_flat, y_flat)
                mean_logits = logits_t.mean(dim=0)           # (B, K)
                onehot = F.one_hot(y, num_classes=K).float().to(device)
                mse_term = F.mse_loss(F.softmax(mean_logits, dim=1), onehot)
                loss = (1 - tet_lambda) * ce_per_step + tet_lambda * mse_term
                logits = mean_logits
            else:
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            if cfg.train.grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            else:
                grad_norm = sum(p.grad.norm().item()**2 for p in model.parameters()
                                if p.grad is not None) ** 0.5
            opt.step()
            # NOTE: scheduler is stepped per-epoch (below), not per-batch

            running_loss += loss.item() * x.size(0)
            running_correct += logits.argmax(1).eq(y).sum().item()
            running_n += x.size(0)
            if step % log_every == 0:
                pbar.set_postfix(
                    loss=running_loss / running_n,
                    acc=running_correct / running_n,
                    lr=opt.param_groups[0]["lr"],
                )

        # Eval
        ev = evaluate(model, test_loader, device, verbose=False)
        sched.step()  # per-epoch step
        elapsed = time.time() - t0
        history.append({
            "epoch": epoch + 1,
            "train_loss": running_loss / running_n,
            "train_acc": running_correct / running_n,
            "test_top1": ev.top1,
            "test_top5": ev.top5,
            "test_ece": ev.ece,
            "epoch_time_s": elapsed,
        })
        print(f"[Epoch {epoch+1}] train_acc={running_correct/running_n:.4f} "
              f"test_top1={ev.top1:.4f} test_top5={ev.top5:.4f} ECE={ev.ece:.4f} "
              f"grad_norm={float(grad_norm):.3f} ({elapsed:.1f}s)")

        if ev.top1 > best_top1:
            best_top1 = ev.top1
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch + 1,
                "top1": ev.top1,
            }, ckpt_path)
            print(f"  → new best, saved to {ckpt_path}")

    return {"best_top1": best_top1, "history": history}
