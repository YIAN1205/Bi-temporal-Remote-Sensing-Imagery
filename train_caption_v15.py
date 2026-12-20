"""
train_caption_v15.py
在 v13 的检测主干/解码器之上，只训练「单尺度 GRU」Caption 分支。

为什么单独训：
    v13 是多任务联合训练，检测损失（CE+Dice，量级大）把 Caption 的梯度稀释了，
    Caption 只分到很小一部分有效学习信号，test BLEU-4 0.5994 低于 v9 的 0.6128。
    这里冻结 encoder / fusion / detector 卷积权重，只让 Caption 分支吃满 CE 信号，
    同时放行 detector 的 FiLM 参数（它是唯一读取 Caption 语义的地方），
    让检测器重新适配新的语义向量，避免换 Caption 分支导致检测指标塌陷。

用法:
    python train_caption_v15.py --epochs 16
    python train_caption_v15.py --resume checkpoints/improved_v15_last.pth --epochs 16
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import Vocabulary, create_dataloader
from evaluate import run_evaluation, segmentation_loss
from models import build_model

PROJECT_ROOT = Path(__file__).resolve().parent


def load_from_v13(model, state):
    """只搬 encoder / fusions / detector，Caption 分支保持随机初始化。"""
    own = model.state_dict()
    transfer = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    skipped = [k for k in state if k not in transfer]
    missing = [k for k in own if k not in transfer]
    model.load_state_dict(transfer, strict=False)
    print(f"从 v13 迁移 {len(transfer)} 个张量；未迁移(旧) {len(skipped)} 个，新初始化 {len(missing)} 个")
    print("  新初始化的模块:", sorted({k.split('.')[0] + '.' + k.split('.')[1] for k in missing})[:6])
    return model


@torch.no_grad()
def quick_val(model, loader, vocab, device, max_batches=None):
    """快速评估：greedy 描述的 BLEU + 检测 IoU，用于每轮监控。"""
    model.eval()
    from evaluate import cider_d, detection_metrics, sentence_bleu

    hyps, refs, tp, fp, fn = [], [], 0, 0, 0
    inter = [0, 0, 0]
    union = [0, 0, 0]
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        outputs = model(image1, image2, greedy=True)
        ids = outputs["generated_ids"]
        for i in range(ids.shape[0]):
            hyps.append(vocab.decode(ids[i].tolist()))
        refs.extend(batch["references"])
        logits = outputs["mask_logits"].float()
        prob = torch.softmax(logits, dim=1)
        pred_bool = (1.0 - prob[:, 0]) >= 0.5
        pred_cls = torch.where(pred_bool, prob.argmax(1).clamp_min(1), torch.zeros_like(prob.argmax(1)))
        target = batch["mask"].to(device)[:, 0].long()
        target_bool = target > 0
        tp += int((pred_bool & target_bool).sum())
        fp += int((pred_bool & ~target_bool).sum())
        fn += int((~pred_bool & target_bool).sum())
        for c in range(3):
            inter[c] += int(((pred_cls == c) & (target == c)).sum())
            union[c] += int(((pred_cls == c) | (target == c)).sum())
    n = max(1, len(hyps))
    ious = [i / u if u else 0.0 for i, u in zip(inter, union)]
    return {
        "bleu1": sum(sentence_bleu(r, h, 1) for h, r in zip(hyps, refs)) / n,
        "bleu4": sum(sentence_bleu(r, h, 4) for h, r in zip(hyps, refs)) / n,
        "cider": cider_d(hyps, refs),
        "hyp_len": sum(len(h.split()) for h in hyps) / n,
        **detection_metrics(tp, fp, fn),
        "miou": sum(ious) / 3,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/improved_v13_best.pth")
    parser.add_argument("--tag", default="improved_v15")
    parser.add_argument("--arch", choices=["single", "multi", "multi_guided"], default="single",
                        help="single=v15 单尺度 GRU；multi=v13 多尺度架构；multi_guided=v16 多尺度+变化引导")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="Caption 分支学习率")
    parser.add_argument("--film-lr", type=float, default=2e-4, help="detector FiLM 学习率")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--det-weight", type=float, default=0.5, help="检测损失权重（只为适配 FiLM）")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--val-batches", type=int, default=20, help="每轮快速验证的 batch 数")
    parser.add_argument("--stop-epoch", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = torch.load(PROJECT_ROOT / args.ckpt, map_location="cpu", weights_only=False)
    vocab = Vocabulary.load(PROJECT_ROOT / "checkpoints" / "vocab.json")
    config = json.loads(json.dumps(base["config"]))
    image_size = config["dataset"]["image_size"]
    max_length = config["dataset"]["max_length"]
    class_weights = config["training"].get("class_weights")

    model_kwargs = dict(
        encoder_type="resnet34", pretrained=True, base_channels=8,
        embed_dim=128, hidden_dim=512, semantic_dim=256, max_length=max_length,
        guidance_strength=1.0, use_direction=True, use_attention=True, use_guidance=True,
        use_film=True, use_deep_supervision=True, num_classes=3, change_pool=True,
    )
    if args.arch == "single":
        model = build_model("improved_v15", vocab_size=len(vocab), **model_kwargs).to(device)
        load_from_v13(model, base["model_state"])
        model_name = "improved_v15"
    elif args.arch == "multi_guided":
        from models.captioner import MultiScaleGRUCaptioner

        model = build_model("improved_v16", vocab_size=len(vocab), **base["model_kwargs"]).to(device)
        load_from_v13(model, base["model_state"])
        model.captioner = MultiScaleGRUCaptioner(
            model.encoder.channels, len(vocab), 128, 256,
            mask_guided=True, scale_grids=(4, 2, 2),
        ).to(device)
        model_kwargs = dict(base["model_kwargs"])
        model_name = "improved_v16"
        print("多尺度 Caption 分支已重置为随机初始化（启用变化引导）")
    else:
        # 同配方 A/B：多尺度注意力分支也从随机初始化开始，只沿用 v13 的检测侧权重
        from models.captioner import MultiScaleGRUCaptioner

        model = build_model("improved_v11", vocab_size=len(vocab), **base["model_kwargs"]).to(device)
        load_from_v13(model, base["model_state"])
        model.captioner = MultiScaleGRUCaptioner(
            model.encoder.channels, len(vocab), 128, 256,
            mask_guided=True, scale_grids=(4, 2, 2),
        ).to(device)
        model_kwargs = dict(base["model_kwargs"])
        model_name = "improved_v11"
        print("多尺度 Caption 分支已重置为随机初始化")

    # 冻结除 Caption 分支与 FiLM 之外的一切
    for name, param in model.named_parameters():
        param.requires_grad = "captioner." in name or ".film." in name
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"可训练参数 {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M，"
          f"其中 FiLM {sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and '.film.' in n)}")

    common = dict(
        root=str(PROJECT_ROOT / "LEVIR-MCI-dataset"), vocab=vocab, image_size=image_size,
        max_length=max_length, seed=args.seed, mask_mode="multiclass",
    )
    train_loader = create_dataloader(
        split="train", batch_size=args.batch_size, num_workers=args.num_workers, augment=True, **common
    )
    val_loader = create_dataloader(
        split="val", batch_size=args.batch_size, num_workers=max(2, args.num_workers // 2), **common
    )
    print(f"train {len(train_loader.dataset)} / val {len(val_loader.dataset)}")

    caption_params = [p for n, p in model.named_parameters() if p.requires_grad and "captioner." in n]
    film_params = [p for n, p in model.named_parameters() if p.requires_grad and ".film." in n]
    groups = [
        {"params": caption_params, "lr": args.lr, "weight_decay": 0.0},
        {"params": film_params, "lr": args.film_lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda ep: min(1.0, (ep + 1) / 2.0) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, ep / max(1, args.epochs)))),
    )

    start_epoch, best = 0, {"bleu4": -1.0}
    history = []
    resume_path = Path(args.resume) if args.resume else None
    if resume_path and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        if state.get("optimizer_state"):
            optimizer.load_state_dict(state["optimizer_state"])
        start_epoch = state.get("epoch", 0)
        best = state.get("best", best)
        history = state.get("history", [])
        print(f"续训：从 {resume_path.name} 的 epoch {start_epoch} 继续")

    stop_epoch = args.stop_epoch or args.epochs
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    started = time.time()

    for epoch in range(start_epoch + 1, stop_epoch + 1):
        model.train()
        for module in (model.encoder, model.detector):
            module.eval()          # 冻结部分保持 BN 统计不更新
        model.captioner.train()
        t0 = time.time()
        stats = {"ce": 0.0, "det": 0.0}
        for index, batch in enumerate(train_loader):
            image1 = batch["image1"].to(device, non_blocking=True)
            image2 = batch["image2"].to(device, non_blocking=True)
            caption_ids = batch["caption_ids"].to(device, non_blocking=True)
            target_mask = batch["mask"].to(device, non_blocking=True)

            outputs = model(image1, image2, caption_ids=caption_ids)
            logits = outputs["caption_logits"]
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                caption_ids[:, 1:].reshape(-1),
                ignore_index=vocab.pad_id,
                label_smoothing=args.label_smoothing,
            )
            det = segmentation_loss(outputs["mask_logits"], target_mask, class_weights)
            loss = ce + args.det_weight * det

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()

            stats["ce"] += float(ce)
            stats["det"] += float(det)
            if (index + 1) % 100 == 0:
                print(f"  ep{epoch} {index+1}/{len(train_loader)} ce={stats['ce']/(index+1):.4f} "
                      f"det={stats['det']/(index+1):.4f}", flush=True)
        scheduler.step()
        n = len(train_loader)
        metrics = quick_val(model, val_loader, vocab, device, max_batches=args.val_batches)
        record = {"epoch": epoch, "ce": stats["ce"] / n, "det": stats["det"] / n,
                  "seconds": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in metrics.items()}}
        history.append(record)
        print(f"Epoch {epoch}: ce={record['ce']:.4f} bleu4={metrics['bleu4']:.4f} bleu1={metrics['bleu1']:.4f} "
              f"cider={metrics['cider']:.4f} len={metrics['hyp_len']:.1f} | det F1={metrics['f1']:.4f} "
              f"IoU={metrics['iou']:.4f} mIoU={metrics['miou']:.4f} ({record['seconds']}s)", flush=True)

        improved = metrics["bleu4"] > best["bleu4"]
        if improved:
            best = {"bleu4": metrics["bleu4"], "cider": metrics["cider"], "iou": metrics["iou"],
                    "miou": metrics["miou"], "epoch": epoch}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  -> 刷新最优 BLEU-4 {best['bleu4']:.4f}（epoch {epoch}）")

        payload = {
            "model_name": model_name, "tag": args.tag, "model_kwargs": model_kwargs,
            "model_state": best_state if improved else model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "epoch": epoch, "best": best, "history": history, "config": config,
            "metrics": metrics, "best_threshold": 0.5,
        }
        torch.save(payload, ckpt_dir / f"{args.tag}_last.tmp")
        (ckpt_dir / f"{args.tag}_last.tmp").replace(ckpt_dir / f"{args.tag}_last.pth")
        if improved:
            torch.save(payload, ckpt_dir / f"{args.tag}_best.pth")

    print(f"\n训练完成，用时 {(time.time()-started)/60:.1f} 分钟；最优 {best}")
    (PROJECT_ROOT / "results" / f"history_{args.tag}.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
