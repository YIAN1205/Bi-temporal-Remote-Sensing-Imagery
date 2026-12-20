"""探测 v13 检测分支对 FiLM 语义向量的敏感度。

换掉 Caption 分支后，FiLM 收到的 semantic 会变成另一套分布；
如果检测指标对该向量不敏感，就可以安全冻结检测分支只训 Caption。
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import Vocabulary, create_dataloader
from evaluate import detection_metrics
from models import build_model

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def evaluate(model, loader, device, mode, threshold=0.5):
    model.eval()
    tp = fp = fn = 0
    inter = [0, 0, 0]
    union = [0, 0, 0]
    for batch in loader:
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        f1 = model.encoder(image1)
        f2 = model.encoder(image2)
        fused = [fusion(a, b)[0] for fusion, a, b in zip(model.fusions, f1, f2)]
        if mode == "normal":
            semantic = model.captioner.semantic_vector(
                model.captioner.build_tokens(fused, mask_logits=None)
            )
        elif mode == "none":
            semantic = None
        elif mode == "zeros":
            semantic = torch.zeros(image1.shape[0], model.captioner.hidden_dim, device=device)
        elif mode == "noise":
            semantic = torch.randn(image1.shape[0], model.captioner.hidden_dim, device=device)
        logits = model.detector(fused, semantic=semantic, out_size=image1.shape[-2:])
        if isinstance(logits, tuple):
            logits = logits[0]
        prob = torch.softmax(logits.float(), dim=1)
        pred_bool = (1.0 - prob[:, 0]) >= threshold
        pred_cls = torch.where(pred_bool, prob.argmax(1).clamp_min(1), torch.zeros_like(prob.argmax(1)))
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
    m["miou"] = sum(ious) / 3
    m["iou_bg"], m["iou_road"], m["iou_building"] = ious
    return m


def main():
    device = torch.device("cuda")
    ckpt = torch.load(ROOT / "checkpoints/improved_v13_best.pth", map_location=device, weights_only=False)
    vocab = Vocabulary.load(ROOT / "checkpoints/vocab.json")
    model = build_model(ckpt["model_name"], vocab_size=len(vocab), **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    cfg = ckpt["config"]
    loader = create_dataloader(
        root=str(ROOT / "LEVIR-MCI-dataset"), split="val", vocab=vocab, batch_size=16,
        image_size=cfg["dataset"]["image_size"], max_length=cfg["dataset"]["max_length"],
        max_samples=400, seed=cfg["seed"], num_workers=4,
        mask_mode=cfg["dataset"].get("mask_mode", "binary"),
    )
    for mode in ["normal", "none", "zeros", "noise"]:
        m = evaluate(model, loader, device, mode, threshold=ckpt.get("best_threshold", 0.5))
        print(f"{mode:8s} F1={m['f1']:.4f} IoU={m['iou']:.4f} mIoU={m['miou']:.4f} "
              f"(bg {m['iou_bg']:.3f} road {m['iou_road']:.3f} bldg {m['iou_building']:.3f})")


if __name__ == "__main__":
    main()
