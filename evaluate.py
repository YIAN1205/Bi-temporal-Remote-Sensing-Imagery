import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm


def dice_loss(logits, targets, epsilon=1.0):
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    denominator = probabilities.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * intersection + epsilon) / (denominator + epsilon)).mean()


def focal_loss(logits, targets, alpha=0.75, gamma=2.0):
    """Focal Loss：抑制易分背景像素，聚焦难分的小变化区域。"""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    return (alpha * (1.0 - pt) ** gamma * bce).mean()


def tversky_loss(logits, targets, alpha=0.7, beta=0.3, epsilon=1.0):
    """Tversky Loss：alpha 控制 FP 惩罚、beta 控制 FN 惩罚，alpha>beta 偏 precision。"""
    probabilities = torch.sigmoid(logits)
    tp = (probabilities * targets).sum(dim=(1, 2, 3))
    fp = (probabilities * (1.0 - targets)).sum(dim=(1, 2, 3))
    fn = ((1.0 - probabilities) * targets).sum(dim=(1, 2, 3))
    return (1.0 - (tp + epsilon) / (tp + alpha * fp + beta * fn + epsilon)).mean()


def multitask_loss(
    outputs,
    batch,
    loss_lambda=1.0,
    detection_loss_type="bce_dice",
    aux_weights=(),
    aux_target="downsample",
):
    mask_logits = outputs["mask_logits"]
    mask = batch["mask"]
    if detection_loss_type == "focal_dice":
        detection_loss = focal_loss(mask_logits, mask) + dice_loss(mask_logits, mask)
    elif detection_loss_type == "focal_dice_025":
        detection_loss = focal_loss(mask_logits, mask, alpha=0.25) + dice_loss(mask_logits, mask)
    elif detection_loss_type == "bce_tversky":
        detection_loss = F.binary_cross_entropy_with_logits(mask_logits, mask) + tversky_loss(
            mask_logits, mask
        )
    else:
        detection_loss = F.binary_cross_entropy_with_logits(mask_logits, mask) + dice_loss(
            mask_logits, mask
        )
    # 多尺度辅助监督：aux_target=downsample 时把 GT 下采样到辅助尺度；
    # aux_target=input 时把辅助预测上采样回原分辨率，避免小目标在低分辨率 GT 中被抹掉
    for aux_logits, weight in zip(outputs.get("aux_logits", []), aux_weights):
        if aux_target == "input":
            aux_logits = F.interpolate(
                aux_logits, size=mask.shape[-2:], mode="bilinear", align_corners=False
            )
            aux_target_mask = mask
        else:
            aux_target_mask = F.interpolate(mask, size=aux_logits.shape[-2:], mode="nearest")
        detection_loss = detection_loss + weight * (
            F.binary_cross_entropy_with_logits(aux_logits, aux_target_mask)
            + dice_loss(aux_logits, aux_target_mask)
        )
    targets = batch["caption_ids"][:, 1:]
    caption_loss = F.cross_entropy(
        outputs["caption_logits"].reshape(-1, outputs["caption_logits"].shape[-1]),
        targets.reshape(-1),
        ignore_index=0,
    )
    return detection_loss + loss_lambda * caption_loss, detection_loss, caption_loss


def _ngrams(tokens, order):
    return Counter(tuple(tokens[i : i + order]) for i in range(len(tokens) - order + 1))


def sentence_bleu(references, hypothesis, max_order=4):
    """多参考、逐句平滑 BLEU；与 NLTK method1 的平滑思想一致。"""
    hyp = hypothesis.lower().split()
    refs = [reference.lower().split() for reference in references]
    if not hyp or not refs:
        return 0.0
    log_precision_sum = 0.0
    for order in range(1, max_order + 1):
        hyp_ngrams = _ngrams(hyp, order)
        denominator = max(1, sum(hyp_ngrams.values()))
        max_ref_counts = Counter()
        for ref in refs:
            ref_ngrams = _ngrams(ref, order)
            for ngram, count in ref_ngrams.items():
                max_ref_counts[ngram] = max(max_ref_counts[ngram], count)
        matches = sum(min(count, max_ref_counts[ngram]) for ngram, count in hyp_ngrams.items())
        if matches == 0:
            if order == 1:
                return 0.0
            precision = 1.0 / (2.0 * denominator)
        else:
            precision = matches / denominator
        log_precision_sum += math.log(precision) / max_order
    ref_lengths = [len(ref) for ref in refs]
    closest_ref_length = min(ref_lengths, key=lambda length: (abs(length - len(hyp)), length))
    brevity_penalty = 1.0 if len(hyp) > closest_ref_length else math.exp(
        1.0 - closest_ref_length / max(1, len(hyp))
    )
    return brevity_penalty * math.exp(log_precision_sum)


def safe_divide(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def detection_metrics(tp, fp, fn):
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    iou = safe_divide(tp, tp + fp + fn)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


@torch.no_grad()
def run_evaluation(
    model,
    loader,
    vocab,
    device,
    threshold=0.5,
    loss_lambda=1.0,
    detection_loss_type="bce_dice",
    aux_weights=(),
    aux_target="downsample",
    description="Validation",
    show_progress=True,
    mask_dir=None,
):
    model.eval()
    if mask_dir is not None:
        mask_dir = Path(mask_dir)
        mask_dir.mkdir(parents=True, exist_ok=True)
    totals = {"loss": 0.0, "detection_loss": 0.0, "caption_loss": 0.0, "samples": 0}
    totals.update({"tp": 0, "fp": 0, "fn": 0, "bleu1": 0.0, "bleu4": 0.0})
    per_sample = []
    iterator = tqdm(loader, desc=description, leave=False) if show_progress else loader
    for batch in iterator:
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        target_mask = batch["mask"].to(device)
        caption_ids = batch["caption_ids"].to(device)
        model_batch = {
            "mask": target_mask,
            "caption_ids": caption_ids,
        }
        outputs = model(image1, image2, caption_ids=caption_ids)
        loss, detection_loss, caption_loss = multitask_loss(
            outputs, model_batch, loss_lambda, detection_loss_type, aux_weights, aux_target
        )
        generated = model.captioner.greedy_search(
            outputs["visual"], vocab.start_id, vocab.end_id, model.max_length
        )
        predicted_mask = outputs["mask_logits"] >= math.log(threshold / (1.0 - threshold))
        target_bool = target_mask >= 0.5
        tp = (predicted_mask & target_bool).sum(dim=(1, 2, 3))
        fp = (predicted_mask & ~target_bool).sum(dim=(1, 2, 3))
        fn = (~predicted_mask & target_bool).sum(dim=(1, 2, 3))
        batch_size = image1.shape[0]
        totals["loss"] += float(loss) * batch_size
        totals["detection_loss"] += float(detection_loss) * batch_size
        totals["caption_loss"] += float(caption_loss) * batch_size
        totals["samples"] += batch_size
        totals["tp"] += int(tp.sum())
        totals["fp"] += int(fp.sum())
        totals["fn"] += int(fn.sum())
        for i in range(batch_size):
            caption = vocab.decode(generated[i].tolist())
            references = batch["references"][i]
            bleu1 = sentence_bleu(references, caption, max_order=1)
            bleu4 = sentence_bleu(references, caption, max_order=4)
            sample_metrics = detection_metrics(int(tp[i]), int(fp[i]), int(fn[i]))
            totals["bleu1"] += bleu1
            totals["bleu4"] += bleu4
            if mask_dir is not None:
                mask_array = (predicted_mask[i, 0].cpu().numpy().astype(np.uint8) * 255)
                Image.fromarray(mask_array).save(mask_dir / batch["sample_id"][i])
            per_sample.append(
                {
                    "sample_id": batch["sample_id"][i],
                    "caption": caption,
                    "references": references,
                    "tp": int(tp[i]),
                    "fp": int(fp[i]),
                    "fn": int(fn[i]),
                    "bleu1": bleu1,
                    "bleu4": bleu4,
                    "gt_change_ratio": float(target_bool[i].float().mean()),
                    "pred_change_ratio": float(predicted_mask[i].float().mean()),
                    **sample_metrics,
                }
            )
    count = max(1, totals["samples"])
    metrics = {
        "loss": totals["loss"] / count,
        "detection_loss": totals["detection_loss"] / count,
        "caption_loss": totals["caption_loss"] / count,
        "bleu1": totals["bleu1"] / count,
        "bleu4": totals["bleu4"] / count,
        "samples": totals["samples"],
        **detection_metrics(totals["tp"], totals["fp"], totals["fn"]),
    }
    return metrics, per_sample
