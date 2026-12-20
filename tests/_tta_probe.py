"""测试不同 TTA 组合对检测指标的影响（v13 训练时带翻转增强，TTA 可能有效）。"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import Vocabulary, create_dataloader
from evaluate import detection_metrics
from models import build_model

ROOT = Path(__file__).resolve().parent.parent


def flips(mode):
    if mode == "none":
        return [(False, False)]
    if mode == "h":
        return [(False, False), (True, False)]
    if mode == "hv":
        return [(False, False), (True, False), (False, True), (True, True)]
    raise ValueError(mode)


@torch.no_grad()
def evaluate(model, loader, device, mode, threshold=0.5):
    model.eval()
    tp = fp = fn = 0
    inter = [0, 0, 0]
    union = [0, 0, 0]
    for batch in loader:
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        prob_sum = 0.0
        for flip_h, flip_v in flips(mode):
            a, b = image1, image2
            if flip_h:
                a, b = a.flip(-1), b.flip(-1)
            if flip_v:
                a, b = a.flip(-2), b.flip(-2)
            outputs = model(a, b)
            logits = outputs["mask_logits"].float()
            probability = torch.softmax(logits, dim=1)
            if flip_h:
                probability = probability.flip(-1)
            if flip_v:
                probability = probability.flip(-2)
            prob_sum = prob_sum + probability
        probability = prob_sum / len(flips(mode))
        pred_bool = (1.0 - probability[:, 0]) >= threshold
        pred_cls = torch.where(pred_bool, probability.argmax(1).clamp_min(1),
                               torch.zeros_like(probability.argmax(1)))
        target = batch["mask"].to(device)[:, 0].long()
        target_bool = target > 0
        tp += int((pred_bool & target_bool).sum())
        fp += int((pred_bool & ~target_bool).sum())
        fn += int((~pred_bool & target_bool).sum())
        for c in range(3):
            inter[c] += int(((pred_cls == c) & (target == c)).sum())
            union[c] += int(((pred_cls == c) | (target == c)).sum())
    m = detection_metrics(tp, fp, fn)
    ious = [i / u if u else 0.0 for i, u in zip(inter, union)]
    m.update({"miou": sum(ious) / 3, "iou_road": ious[1], "iou_building": ious[2]})
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/improved_v13_best.pth")
    parser.add_argument("--split", default="val")
    parser.add_argument("--modes", default="none,h,hv")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    device = torch.device("cuda")
    ckpt = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    vocab = Vocabulary.load(ROOT / "checkpoints/vocab.json")
    model = build_model(ckpt["model_name"], vocab_size=len(vocab), **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    config = ckpt["config"]
    loader = create_dataloader(
        root=str(ROOT / "LEVIR-MCI-dataset"), split=args.split, vocab=vocab, batch_size=32,
        image_size=config["dataset"]["image_size"], max_length=config["dataset"]["max_length"],
        max_samples=args.limit, seed=config["seed"], num_workers=4,
        mask_mode=config["dataset"].get("mask_mode", "binary"),
    )
    thr = ckpt.get("best_threshold", 0.5)
    for mode in args.modes.split(","):
        m = evaluate(model, loader, device, mode, thr)
        print(f"  TTA={mode:5s} F1={m['f1']:.4f} IoU={m['iou']:.4f} mIoU={m['miou']:.4f} "
              f"(road {m['iou_road']:.4f} bldg {m['iou_building']:.4f})", flush=True)


if __name__ == "__main__":
    main()
