"""Train the figure detector (single process, or multi-GPU / multi-process with torchrun).

    # stage 1 – pretrain on synthetic pages (exact labels)
    python -m detector.train --train data/synth_train.jsonl --val data/synth_val.jsonl \
        --select synth-val --epochs 8 --out runs/synth

    # stage 2 – fine-tune on real pages with teacher pseudo-labels (+ some synthetic replay)
    python -m detector.train --init runs/synth/best.pt --train data/real_train.jsonl \
        --replay data/synth_train.jsonl --val data/real_val.jsonl data/synth_val.jsonl \
        --select real-val --epochs 12 --lr 5e-4 --out runs/finetune

    # the same on 2 GPUs (DistributedDataParallel; one process per GPU)
    torchrun --nproc_per_node 2 -m detector.train ...

Engineering details
* AdamW, linear warm-up then cosine decay, gradient clipping.
* Mixed precision (`--amp`, CUDA only): autocast + GradScaler.
* DDP: DistributedSampler, SyncBatchNorm (GPU), metrics and checkpoints on rank 0 only; works with
  `nccl` on GPUs and `gloo` on CPU (tested here with 2 CPU processes).
* Reproducible: seeded model init, data order and per-sample augmentation.
* Checkpoint selection on validation AP@0.5 (`--select`), never on the test pages.
* `--resume runs/x/last.pt` continues an interrupted run (weights, optimizer, epoch, LR schedule).
* Logs: one JSON line per epoch in `<out>/log.jsonl` (loss terms, lr, val AP / F1, seconds).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from detector.data import collate, make_dataset, read_manifest
from detector.metrics import average_precision, best_threshold, scores_at
from detector.model import ModelConfig, build_model, count_parameters


# --------------------------------------------------------------------------- #
# Distributed helpers
# --------------------------------------------------------------------------- #
def setup_distributed() -> tuple[int, int, torch.device]:
    if "RANK" not in os.environ:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        return rank, world, torch.device("cuda", local)
    dist.init_process_group("gloo")
    return rank, world, torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_at(it: int, total: int, base: float, warmup: int) -> float:
    if it < warmup:
        return base * (0.1 + 0.9 * it / warmup)
    progress = (it - warmup) / max(1, total - warmup)
    return base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(model, rows: list[dict], device, batch_size: int = 4) -> list[dict]:
    """Detections for every row: [{"dets": [(box, score)], "gts": [...], "ignore": [...]}]."""
    model.eval()
    ds = make_dataset(rows, train=False)
    out = []
    for i in range(0, len(ds), batch_size):
        items = [ds[j] for j in range(i, min(len(ds), i + batch_size))]
        imgs = [x.to(device) for x, _ in items]
        for row, res in zip(rows[i : i + batch_size], model(imgs), strict=True):
            dets = [(b.tolist(), float(s)) for b, s in zip(res["boxes"].cpu(), res["scores"].cpu(), strict=True)]
            out.append({"dets": dets, "gts": row["boxes"], "ignore": row.get("ignore", [])})
    return out


def validate(model, val_sets: dict[str, list[dict]], device) -> dict:
    metrics = {}
    for name, rows in val_sets.items():
        images = predict(model, rows, device)
        thr, _ = best_threshold(images)
        metrics[name] = {"ap50": average_precision(images, 0.5), "threshold": thr, **scores_at(images, thr)}
    return metrics


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", type=Path, required=True, help="training manifests (JSON lines)")
    p.add_argument("--replay", nargs="*", type=Path, default=[], help="extra manifests sampled each epoch")
    p.add_argument("--replay-per-epoch", type=int, default=150, help="pages drawn from --replay each epoch")
    p.add_argument("--val", nargs="+", type=Path, required=True)
    p.add_argument("--select", default=None, help="val set used for checkpoint selection (default: first)")
    p.add_argument("--init", type=Path, help="checkpoint to fine-tune from (weights only)")
    p.add_argument("--resume", type=Path, help="continue an interrupted run: weights, optimizer, epoch, LR schedule")
    p.add_argument("--imagenet", action="store_true", help="ImageNet-pretrained backbone (needs the download)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=150, help="warm-up iterations")
    p.add_argument("--max-iters-per-epoch", type=int, default=0, help="for smoke tests (0 = full epoch)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50, help="print progress every N iterations")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def name_of(path: Path) -> str:
    return path.stem.replace("_", "-")  # data/real_val.jsonl → real-val


def train(args) -> dict:
    rank, world, device = setup_distributed()
    if args.threads:
        torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    main_proc = rank == 0

    cfg = ModelConfig(pretrained_backbone=args.imagenet)
    model = build_model(cfg).to(device)
    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if args.init or resume:
        ckpt = resume or torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
    if world > 1:
        if device.type == "cuda":  # SyncBatchNorm is GPU-only; on CPU (gloo) each process keeps its own BN stats
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    core = model.module if world > 1 else model

    base_rows = [r for m in args.train for r in read_manifest(m)]
    replay_rows = [r for m in args.replay for r in read_manifest(m)]
    val_sets = {name_of(m): read_manifest(m) for m in args.val}
    select = args.select or next(iter(val_sets))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_epoch_rows = len(base_rows) + (min(args.replay_per_epoch, len(replay_rows)) if replay_rows else 0)
    iters_per_epoch = math.ceil(n_epoch_rows / (args.batch_size * world))
    if args.max_iters_per_epoch:
        iters_per_epoch = min(iters_per_epoch, args.max_iters_per_epoch)
    total_iters = iters_per_epoch * args.epochs

    if main_proc:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "config.json").write_text(
            json.dumps(
                {"model": cfg.to_dict(), "args": {k: str(v) for k, v in vars(args).items()}, "world": world}, indent=2
            )
        )
        print(
            f"{count_parameters(core) / 1e6:.2f} M parameters · {n_epoch_rows} pages/epoch · "
            f"{world} process(es) · {device}"
        )

    best, it, history, start = -1.0, 0, [], 0
    if resume:
        start = resume["epoch"]
        it = resume.get("iteration", start * iters_per_epoch)
        best = resume.get("best", resume["val"][select]["ap50"])
        if "optimizer" in resume:
            opt.load_state_dict(resume["optimizer"])
        if main_proc:
            print(f"resumed after epoch {start} (iteration {it}, best {select} AP50 {best:.3f})")
    log = (args.out / "log.jsonl").open("a", encoding="utf-8") if main_proc else None
    for epoch in range(start, args.epochs):
        t0 = time.time()
        rng = random.Random(args.seed * 7919 + epoch)
        rows = base_rows + (
            rng.sample(replay_rows, min(args.replay_per_epoch, len(replay_rows))) if replay_rows else []
        )
        ds = make_dataset(rows, train=True, seed=args.seed)
        ds.set_epoch(epoch)
        sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=args.seed) if world > 1 else None
        if sampler:
            sampler.set_epoch(epoch)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=args.workers,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(args.seed + epoch),
        )
        model.train()
        sums: dict[str, float] = {}
        n = 0
        for imgs, targets in loader:
            if n >= iters_per_epoch:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(it, total_iters, args.lr, args.warmup)
            imgs = [x.to(device, non_blocking=True) for x in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                losses = model(imgs, targets)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
            it += 1
            if main_proc and args.log_every and n % args.log_every == 0:
                print(
                    f"  epoch {epoch + 1} iter {n}/{iters_per_epoch} loss {float(loss):.3f} ({time.time() - t0:.0f}s)",
                    flush=True,
                )

        if world > 1:
            dist.barrier()
        if main_proc:
            val = validate(core, val_sets, device)
            entry = {
                "epoch": epoch + 1,
                "lr": opt.param_groups[0]["lr"],
                **{f"loss_{k}": v / max(n, 1) for k, v in sums.items()},
                "val": val,
                "seconds": round(time.time() - t0, 1),
            }
            history.append(entry)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            score = val[select]["ap50"]
            best_now = max(best, score)
            state = {"model": core.state_dict(), "config": cfg.to_dict(), "epoch": epoch + 1, "val": val}
            torch.save(state | {"optimizer": opt.state_dict(), "iteration": it, "best": best_now}, args.out / "last.pt")
            if score > best:
                torch.save(state, args.out / "best.pt")
            best = best_now
            losses_txt = " ".join(f"{k}={v / max(n, 1):.3f}" for k, v in sums.items())
            vals_txt = " ".join(f"{k}:AP50={v['ap50']:.3f},F1={v['f1']:.3f}" for k, v in val.items())
            print(f"epoch {epoch + 1}/{args.epochs} {losses_txt} | {vals_txt} | {entry['seconds']}s", flush=True)
        if world > 1:
            dist.barrier()

    if log:
        log.close()
    if world > 1:
        dist.destroy_process_group()
    return {"best_" + select + "_ap50": best, "epochs": len(history)}


def main(argv=None) -> None:
    result = train(parse_args(argv))
    if int(os.environ.get("RANK", 0)) == 0:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
