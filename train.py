import argparse
import copy
import json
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
from evaluate import multitask_loss, run_evaluation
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
):
    model.train()
    totals = np.zeros(4, dtype=np.float64)
    for batch in tqdm(loader, desc="Training", leave=False):
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        model_batch = {
            "mask": batch["mask"].to(device),
            "caption_ids": batch["caption_ids"].to(device),
        }
        optimizer.zero_grad(set_to_none=True)
        outputs = model(image1, image2, caption_ids=model_batch["caption_ids"])
        loss, detection_loss, caption_loss = multitask_loss(
            outputs, model_batch, loss_lambda, detection_loss_type, aux_weights, aux_target
        )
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


def save_checkpoint(path, model, optimizer, epoch, config, metrics):
    torch.save(
        {
            "model_name": config["model_name"],
            "tag": config.get("tag", config["model_name"]),
            "model_kwargs": config["model"],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "config": config,
            "metrics": metrics,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description="训练变化检测与变化描述多任务模型")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--epochs", type=int)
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

    train_probe = ChangeDataset(
        args.data_root,
        "train",
        image_size=config["dataset"]["image_size"],
        max_length=config["dataset"]["max_length"],
        max_samples=config["dataset"]["max_train_samples"],
        seed=config["seed"],
        training=True,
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
    }
    train_loader = create_dataloader(
        **common, split="train", max_samples=config["dataset"]["max_train_samples"]
    )
    val_loader = create_dataloader(
        **common, split="val", max_samples=config["dataset"]["max_val_samples"]
    )
    model = build_model(model_name, vocab_size=len(vocab), **config["model"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    start_epoch = 1
    history = []
    best_score = -float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        history_path = result_dir / f"history_{tag}.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))["epochs"]
        best_score = max((r["val_f1"] + r["val_bleu4"] for r in history), default=best_score)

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
    for epoch in range(start_epoch, config["training"]["epochs"] + 1):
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
        scheduler.step(score)
        save_checkpoint(
            checkpoint_dir / f"{tag}_last.pth", model, optimizer, epoch, config, val_metrics
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                checkpoint_dir / f"{tag}_best.pth", model, optimizer, epoch, config, val_metrics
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
        )


if __name__ == "__main__":
    main()
