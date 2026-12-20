import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

from dataset import ChangeDataset, Vocabulary, create_dataloader
from evaluate import multitask_loss, run_evaluation, sweep_threshold
from models import build_model, count_parameters


PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_history(history, output_path):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Training Loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="Validation Loss")
    axes[0].set(title="Loss Curve", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(epochs, [r["val_iou"] for r in history], marker="o", label="IoU")
    axes[1].plot(epochs, [r["val_f1"] for r in history], marker="o", label="F1")
    axes[1].set(title="Detection Curve", xlabel="Epoch", ylabel="Score", ylim=(0, 1))
    axes[2].plot(epochs, [r["val_bleu1"] for r in history], marker="o", label="BLEU-1")
    axes[2].plot(epochs, [r["val_bleu4"] for r in history], marker="o", label="BLEU-4")
    axes[2].set(title="Caption Curve", xlabel="Epoch", ylabel="Score", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    loss_lambda,
    detection_loss_type="bce_dice",
    aux_weights=(),
    aux_target="downsample",
    class_weights=None,
    scaler=None,
):
    model.train()
    totals = np.zeros(4, dtype=np.float64)
    for batch in tqdm(loader, desc="Training", leave=False):
        image1 = batch["image1"].to(device, non_blocking=True)
        image2 = batch["image2"].to(device, non_blocking=True)
        model_batch = {
            "mask": batch["mask"].to(device, non_blocking=True),
            "caption_ids": batch["caption_ids"].to(device, non_blocking=True),
        }
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=scaler is not None):
            outputs = model(image1, image2, caption_ids=model_batch["caption_ids"])
            loss, detection_loss, caption_loss = multitask_loss(
                outputs,
                model_batch,
                loss_lambda,
                detection_loss_type,
                aux_weights,
                aux_target,
                class_weights,
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        totals += np.array(
            [float(loss), float(detection_loss), float(caption_loss), 1.0]
        )
    count = max(1.0, totals[3])
    return {
        "train_loss": totals[0] / count,
        "train_detection_loss": totals[1] / count,
        "train_caption_loss": totals[2] / count,
    }


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    config,
    metrics,
    scheduler=None,
    scaler=None,
    best_score=None,
):
    """保存完整训练状态，支持任意时刻断电/关机后精确续训。

    除模型权重外，还保存优化器动量、学习率调度器进度、AMP scaler 与历史最优分数。
    缺少 scheduler_state 时续训会让余弦退火从 warmup 重启，等于破坏已收敛的学习率轨迹。
    """
    tmp_path = Path(f"{path}.tmp")
    torch.save(
        {
            "model_name": config["model_name"],
            "tag": config.get("tag", config["model_name"]),
            "model_kwargs": config["model"],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "best_score": best_score,
            "epoch": epoch,
            "config": config,
            "metrics": metrics,
        },
        tmp_path,
    )
    # 原子替换：checkpoint 有 370MB，直接覆盖时若断电会留下半截文件导致断点报废
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser(description="训练变化检测与变化描述多任务模型")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--stop-epoch",
        type=int,
        help="只训练到第 N 轮就停下，但学习率调度仍按 --epochs 的完整长度计算"
             "（用于分阶段观察：先跑一半看曲线是否还在上升，再续训不会打断余弦退火）",
    )
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.max_train_samples is not None:
        config["dataset"]["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        config["dataset"]["max_val_samples"] = args.max_val_samples
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    set_seed(config["seed"])
    torch.set_num_threads(int(config["training"].get("num_threads", 8)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = config["model_name"]
    tag = config.get("tag", model_name)
    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    result_dir = PROJECT_ROOT / "results"
    curve_dir = result_dir / "curves"
    for directory in (checkpoint_dir, result_dir, curve_dir):
        directory.mkdir(parents=True, exist_ok=True)

    mask_mode = config["dataset"].get("mask_mode", "binary")
    train_probe = ChangeDataset(
        args.data_root,
        "train",
        image_size=config["dataset"]["image_size"],
        max_length=config["dataset"]["max_length"],
        max_samples=config["dataset"]["max_train_samples"],
        seed=config["seed"],
        training=True,
        mask_mode=mask_mode,
    )
    vocab_path = checkpoint_dir / "vocab.json"
    if vocab_path.exists():
        vocab = Vocabulary.load(vocab_path)
    else:
        vocab = Vocabulary.build(train_probe.records, config["dataset"]["min_word_freq"])
        vocab.save(vocab_path)

    common = {
        "root": args.data_root,
        "vocab": vocab,
        "batch_size": config["training"]["batch_size"],
        "image_size": config["dataset"]["image_size"],
        "max_length": config["dataset"]["max_length"],
        "seed": config["seed"],
        "num_workers": config["training"]["num_workers"],
        "mask_mode": mask_mode,
    }
    train_loader = create_dataloader(
        **common,
        split="train",
        max_samples=config["dataset"]["max_train_samples"],
        augment=bool(config["dataset"].get("augment", False)),
    )
    val_loader = create_dataloader(
        **common, split="val", max_samples=config["dataset"]["max_val_samples"]
    )
    model = build_model(model_name, vocab_size=len(vocab), **config["model"]).to(device)
    optimizer_name = config["training"].get("optimizer", "adam").lower()
    learning_rate = config["training"]["learning_rate"]
    weight_decay = config["training"]["weight_decay"]
    backbone_scale = float(config["training"].get("backbone_lr_scale", 1.0))
    if backbone_scale != 1.0:
        # 预训练主干用更小学习率微调，随机初始化的解码器/Caption 分支用完整学习率
        backbone_params, head_params = [], []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            (backbone_params if name.startswith("encoder.") else head_params).append(parameter)
        param_groups = [
            {"params": head_params, "lr": learning_rate},
            {"params": backbone_params, "lr": learning_rate * backbone_scale},
        ]
    else:
        param_groups = model.parameters()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(param_groups, lr=learning_rate, weight_decay=weight_decay)
    scheduler_kind = config["training"].get("scheduler", "plateau").lower()
    total_epochs = config["training"]["epochs"]
    warmup_epochs = int(config["training"].get("warmup_epochs", 0))
    if scheduler_kind == "cosine":
        # 注意：scheduler.step() 在训练循环里是「每 epoch 调一次」，
        # 所以这里的 step 计数单位是 epoch，不是 batch。
        # （早期版本按 batch 数计算 warmup_steps/total_steps，导致学习率被稀释
        #   到设定值的 1/steps_per_epoch，整轮训练实际只有 ~1e-6。）
        def _lr_lambda(step):
            if step < warmup_epochs:
                return (step + 1) / max(1, warmup_epochs)
            progress = (step - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    elif scheduler_kind == "none":
        scheduler = None
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
    use_amp = bool(config["training"].get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    class_weights = config["training"].get("class_weights")
    start_epoch = 1
    history = []
    best_score = -float("inf")
    if args.resume:
        resume_path = args.resume
        if resume_path == "auto":
            resume_path = str(checkpoint_dir / f"{tag}_last.pth")
        if not Path(resume_path).exists():
            raise FileNotFoundError(f"找不到续训断点：{resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        load_result = model.load_state_dict(checkpoint["model_state"], strict=False)
        missing = load_result.missing_keys
        unexpected = load_result.unexpected_keys
        print(f"[Resume] 断点 {resume_path} 已载入 epoch={checkpoint['epoch']}")
        print(f"[Resume] model: missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print(f"[Resume] missing keys: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        if unexpected:
            print(f"[Resume] unexpected keys: {unexpected[:5]}{' ...' if len(unexpected) > 5 else ''}")
        if checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            print("[Resume] optimizer 已恢复")
        if scheduler is not None:
            if checkpoint.get("scheduler_state"):
                scheduler.load_state_dict(checkpoint["scheduler_state"])
                print(f"[Resume] scheduler 已恢复 (last_epoch={scheduler.last_epoch})")
            else:
                # 老断点没有调度器状态：手动快进，避免余弦退火从 warmup 重来
                for _ in range(checkpoint["epoch"]):
                    scheduler.step()
                print(f"[Resume] scheduler 缺失，已按 epoch 快进到 {scheduler.last_epoch}")
        if scaler is not None and checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = checkpoint["epoch"] + 1
        history_path = result_dir / f"history_{tag}.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))["epochs"]
        recorded_best = checkpoint.get("best_score")
        if recorded_best is not None:
            best_score = float(recorded_best)
        else:
            best_score = max((r["val_f1"] + r["val_bleu4"] for r in history), default=best_score)
        print(f"[Resume] 从 epoch {start_epoch} 继续，历史 {len(history)} 轮，best_score={best_score:.4f}")

    print(
        json.dumps(
            {
                "model": model_name,
                "device": str(device),
                "parameters": count_parameters(model),
                "vocab_size": len(vocab),
                "train_samples": len(train_loader.dataset),
                "val_samples": len(val_loader.dataset),
            },
            ensure_ascii=False,
        )
    )
    stop_epoch = args.stop_epoch or config["training"]["epochs"]
    if stop_epoch > config["training"]["epochs"]:
        stop_epoch = config["training"]["epochs"]
    print(f"[Schedule] 学习率按 {config['training']['epochs']} 轮余弦退火，本次训练到第 {stop_epoch} 轮")
    for epoch in range(start_epoch, stop_epoch + 1):
        started = time.perf_counter()
        detection_loss_type = config["training"].get("detection_loss", "bce_dice")
        aux_weights = config["training"].get("aux_weights", [])
        aux_target = config["training"].get("aux_target", "downsample")
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config["training"]["loss_lambda"],
            detection_loss_type,
            aux_weights,
            aux_target,
            class_weights,
            scaler,
        )
        val_metrics, _ = run_evaluation(
            model,
            val_loader,
            vocab,
            device,
            threshold=config["training"]["threshold"],
            loss_lambda=config["training"]["loss_lambda"],
            detection_loss_type=detection_loss_type,
            aux_weights=aux_weights,
            aux_target=aux_target,
            description=f"Validation {epoch}",
            class_weights=class_weights,
            num_classes=config["model"].get("num_classes"),
        )
        row = {
            "epoch": epoch,
            "seconds": time.perf_counter() - started,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **train_metrics,
            **{f"val_{key}": value for key, value in val_metrics.items() if key != "samples"},
        }
        history.append(row)
        score = val_metrics["f1"] + val_metrics["bleu4"]
        if scheduler is not None:
            if scheduler_kind == "plateau":
                scheduler.step(score)
            else:
                scheduler.step()
        improved = score > best_score
        if improved:
            best_score = score
        save_checkpoint(
            checkpoint_dir / f"{tag}_last.pth",
            model,
            optimizer,
            epoch,
            config,
            val_metrics,
            scheduler=scheduler,
            scaler=scaler,
            best_score=best_score,
        )
        if improved:
            save_checkpoint(
                checkpoint_dir / f"{tag}_best.pth",
                model,
                optimizer,
                epoch,
                config,
                val_metrics,
                scheduler=scheduler,
                scaler=scaler,
                best_score=best_score,
            )
        history_document = {
            "model": model_name,
            "tag": tag,
            "config": config,
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "parameters": count_parameters(model),
            "vocab_size": len(vocab),
            "train_loss_averaging": "mean_over_batches",
            "epochs": history,
        }
        (result_dir / f"history_{tag}.json").write_text(
            json.dumps(history_document, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        plot_history(history, curve_dir / f"{tag}_curves.png")
        print(
            f"Epoch {epoch}: train_loss={row['train_loss']:.4f}, "
            f"val_loss={row['val_loss']:.4f}, IoU={row['val_iou']:.4f}, "
            f"F1={row['val_f1']:.4f}, BLEU-1={row['val_bleu1']:.4f}, "
            f"BLEU-4={row['val_bleu4']:.4f}, seconds={row['seconds']:.1f}"
            + (f", mIoU={row['val_miou']:.4f}" if "val_miou" in row else "")
        )

    # 训练结束后在验证集上扫阈值：0.5 只是默认值，类别不平衡时最优阈值通常更低
    best_threshold, sweep_rows = config["training"]["threshold"], []
    if config["training"].get("sweep_threshold", False):
        best, sweep_rows = sweep_threshold(model, val_loader, device)
        best_threshold = best["threshold"]
        print(
            f"[Threshold Sweep] best={best_threshold:.2f} "
            f"F1={best['f1']:.4f} IoU={best['iou']:.4f} "
            f"Precision={best['precision']:.4f} Recall={best['recall']:.4f}"
        )
        (result_dir / f"threshold_sweep_{tag}.json").write_text(
            json.dumps(
                {"best": best, "sweep": sweep_rows}, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )
        config["best_threshold"] = best_threshold
        for name in (f"{tag}_best.pth", f"{tag}_last.pth"):
            path = checkpoint_dir / name
            if path.exists():
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                checkpoint["best_threshold"] = best_threshold
                checkpoint["config"] = config
                torch.save(checkpoint, path)

    history_document = {
        "model": model_name,
        "tag": tag,
        "config": config,
        "best_threshold": best_threshold,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "parameters": count_parameters(model),
        "vocab_size": len(vocab),
        "train_loss_averaging": "mean_over_batches",
        "epochs": history,
    }
    (result_dir / f"history_{tag}.json").write_text(
        json.dumps(history_document, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
