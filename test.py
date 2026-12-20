import argparse
import json
import time
from pathlib import Path

import torch

from dataset import Vocabulary, create_dataloader
from evaluate import run_evaluation
from models import build_model, count_parameters


PROJECT_ROOT = Path(__file__).resolve().parent


def evaluate_checkpoint(
    checkpoint_path,
    data_root,
    split,
    max_samples,
    output_dir,
    batch_size=32,
    beam=0,
    threshold=None,
    length_alpha=0.0,
    suffix="",
    tta="",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model_name = checkpoint["model_name"]
    tag = checkpoint.get("tag", model_name)
    vocab = Vocabulary.load(PROJECT_ROOT / "checkpoints" / "vocab.json")
    model = build_model(model_name, vocab_size=len(vocab), **checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    loader = create_dataloader(
        root=data_root,
        split=split,
        vocab=vocab,
        batch_size=batch_size,
        image_size=config["dataset"]["image_size"],
        max_length=config["dataset"]["max_length"],
        max_samples=max_samples,
        seed=config["seed"],
        num_workers=0,
        mask_mode=config["dataset"].get("mask_mode", "binary"),
    )
    if threshold is None:
        threshold = checkpoint.get(
            "best_threshold", config["training"]["threshold"]
        )
    output_dir = Path(output_dir)
    mask_dir = output_dir / "masks" / tag
    started = time.perf_counter()
    metrics, per_sample = run_evaluation(
        model,
        loader,
        vocab,
        device,
        threshold=threshold,
        loss_lambda=config["training"]["loss_lambda"],
        detection_loss_type=config["training"].get("detection_loss", "bce_dice"),
        aux_weights=config["training"].get("aux_weights", []),
        aux_target=config["training"].get("aux_target", "downsample"),
        description=f"Test {model_name}",
        mask_dir=mask_dir,
        class_weights=config["training"].get("class_weights"),
        beam=beam,
        num_classes=config["model"].get("num_classes"),
        length_alpha=length_alpha,
        tta=tta,
    )
    metrics.update(
        {
            "model": model_name,
            "tag": tag,
            "split": split,
            "checkpoint": str(checkpoint_path),
            "epoch": checkpoint["epoch"],
            "parameters": count_parameters(model),
            "evaluation_seconds": time.perf_counter() - started,
            "image_size": config["dataset"]["image_size"],
            "device": str(device),
            "threshold": threshold,
            "beam": beam,
            "length_alpha": length_alpha,
            "tta": tta,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"metrics_{tag}{suffix}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / f"predictions_{tag}{suffix}.json").write_text(
        json.dumps(per_sample, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    caption_dir = output_dir / "captions"
    caption_dir.mkdir(parents=True, exist_ok=True)
    (caption_dir / f"{tag}{suffix}_captions.json").write_text(
        json.dumps(
            [{"sample_id": row["sample_id"], "caption": row["caption"]} for row in per_sample],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics, per_sample


def main():
    parser = argparse.ArgumentParser(description="测试并保存 Mask、Caption 与全部指标")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--beam", type=int, default=3, help=">1 时用 beam search 生成描述（定稿配置为 3）")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--length-alpha", type=float, default=1.0, help="beam 长度归一化指数，0 表示不归一（定稿为 1.0）")
    parser.add_argument("--suffix", default="", help="输出文件名后缀，便于同一模型多个解码配置并存")
    parser.add_argument("--tta", default="hv", choices=["", "h", "hv"], help="翻转 TTA 组合（定稿为 hv）")
    args = parser.parse_args()
    evaluate_checkpoint(
        args.checkpoint,
        args.data_root,
        args.split,
        args.max_samples,
        args.output_dir,
        args.batch_size,
        args.beam,
        args.threshold,
        args.length_alpha,
        args.suffix,
        args.tta,
    )


if __name__ == "__main__":
    main()
