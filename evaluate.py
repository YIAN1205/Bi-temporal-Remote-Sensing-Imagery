import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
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


def multiclass_dice_loss(logits, targets, num_classes, epsilon=1.0):
    """多类 Dice：逐类计算再取平均，天然缓解背景占比 90% 的类别不平衡。"""
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(
        targets.long().clamp(0, num_classes - 1), num_classes
    ).permute(0, 3, 1, 2).float()
    dimensions = (0, 2, 3)
    intersection = (probabilities * one_hot).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + one_hot.sum(dim=dimensions)
    return (1.0 - (2.0 * intersection + epsilon) / (denominator + epsilon)).mean()


def segmentation_loss(logits, mask, class_weights=None):
    """二类用 BCE+Dice，多类用带类别权重的 CE + 多类 Dice。"""
    target = mask[:, 0]
    if logits.shape[1] == 1:
        return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)
    weights = None
    if class_weights is not None:
        weights = torch.tensor(
            class_weights, dtype=torch.float32, device=logits.device
        )
    cross_entropy = F.cross_entropy(logits.float(), target.long().clamp(0, logits.shape[1] - 1), weight=weights)
    return cross_entropy + multiclass_dice_loss(logits.float(), target, logits.shape[1])


def multitask_loss(
    outputs,
    batch,
    loss_lambda=1.0,
    detection_loss_type="bce_dice",
    aux_weights=(),
    aux_target="downsample",
    class_weights=None,
):
    mask_logits = outputs["mask_logits"]
    mask = batch["mask"]
    num_classes = mask_logits.shape[1]
    if num_classes > 1:
        detection_loss = segmentation_loss(mask_logits, mask, class_weights)
    elif detection_loss_type == "focal_dice":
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
            aux_target_mask = mask
        else:
            aux_target_mask = F.interpolate(mask, size=aux_logits.shape[-2:], mode="nearest")
        if num_classes > 1:
            detection_loss = detection_loss + weight * segmentation_loss(
                aux_logits, aux_target_mask, class_weights
            )
        else:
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


def cider_d(hypotheses, references, max_order=4, sigma=6.0):
    """CIDEr-D：TF-IDF 加权的 n-gram 余弦相似度，多参考取平均，最后加长度惩罚。

    文档频率在整个 split 的参考描述上统计，因此必须在遍历完数据集后统一计算，
    不能在逐样本循环里算（逐样本算出来的 idf 没有意义）。
    """
    document_frequency = {order: Counter() for order in range(1, max_order + 1)}
    for refs in references:
        seen = {order: set() for order in range(1, max_order + 1)}
        for reference in refs:
            tokens = reference.lower().split()
            for order in range(1, max_order + 1):
                for gram in set(_ngrams(tokens, order)):
                    seen[order].add(gram)
        for order in range(1, max_order + 1):
            for gram in seen[order]:
                document_frequency[order][gram] += 1

    total_documents = max(1, len(references))
    scores = []
    for hypothesis, refs in zip(hypotheses, references):
        hyp_tokens = hypothesis.lower().split()
        if not hyp_tokens or not refs:
            scores.append(0.0)
            continue
        score = 0.0
        for order in range(1, max_order + 1):
            hyp_counts = _ngrams(hyp_tokens, order)
            if not hyp_counts:
                continue
            idf = {}
            for gram in hyp_counts:
                frequency = document_frequency[order].get(gram, 0)
                idf[gram] = max(0.0, math.log(total_documents / (1.0 + frequency)))
            hyp_vector = Counter(
                {gram: count * idf[gram] for gram, count in hyp_counts.items()}
            )
            hyp_norm = math.sqrt(sum(value * value for value in hyp_vector.values()))
            if hyp_norm == 0:
                continue
            similarities = []
            for reference in refs:
                ref_tokens = reference.lower().split()
                if len(ref_tokens) < order:
                    continue
                ref_counts = _ngrams(ref_tokens, order)
                ref_vector = Counter()
                for gram, count in ref_counts.items():
                    ref_idf = idf.get(gram)
                    if ref_idf is None:
                        frequency = document_frequency[order].get(gram, 0)
                        ref_idf = max(0.0, math.log(total_documents / (1.0 + frequency)))
                    ref_vector[gram] = count * ref_idf
                ref_norm = math.sqrt(sum(value * value for value in ref_vector.values()))
                if ref_norm == 0:
                    continue
                dot = sum(hyp_vector[gram] * ref_vector.get(gram, 0.0) for gram in hyp_vector)
                similarities.append(dot / (hyp_norm * ref_norm))
            if similarities:
                score += (sum(similarities) / len(similarities)) * (10.0 / max_order)
        reference_length = min(len(reference.lower().split()) for reference in refs)
        penalty = math.exp(
            -((len(hyp_tokens) - reference_length) ** 2) / (2.0 * sigma ** 2)
        )
        scores.append(score * penalty)
    return float(sum(scores) / len(scores)) if scores else 0.0


def safe_divide(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def detection_metrics(tp, fp, fn):
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    iou = safe_divide(tp, tp + fp + fn)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


@torch.no_grad()
def _tta_probabilities(model, image1, image2, base, mode):
    """翻转 TTA：把多个视角的 softmax 概率平均（翻转回原朝向后平均）。

    v13 训练时带水平/垂直翻转增强，推理端做同样的翻转再平均可以抹掉方向偏好，
    val 上 mIoU 稳定 +0.4 左右。
    """
    combos = {"h": [(True, False)], "hv": [(True, False), (False, True), (True, True)]}[mode]
    total, count = base, 1
    for flip_h, flip_v in combos:
        a, b = (image1.flip(-1), image2.flip(-1)) if flip_h else (image1, image2)
        if flip_v:
            a, b = a.flip(-2), b.flip(-2)
        logits = model(a, b)["mask_logits"].float()
        probability = torch.softmax(logits, dim=1)
        if flip_h:
            probability = probability.flip(-1)
        if flip_v:
            probability = probability.flip(-2)
        total = total + probability
        count += 1
    return total / count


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
    class_weights=None,
    beam=0,
    num_classes=None,
    length_alpha=0.0,
    tta="",
):
    model.eval()
    if mask_dir is not None:
        mask_dir = Path(mask_dir)
        mask_dir.mkdir(parents=True, exist_ok=True)
    totals = {"loss": 0.0, "detection_loss": 0.0, "caption_loss": 0.0, "samples": 0}
    totals.update({"tp": 0, "fp": 0, "fn": 0, "bleu1": 0.0, "bleu4": 0.0})
    per_sample = []
    all_hypotheses, all_references = [], []
    class_keys = ["bg", "road", "building"]
    class_intersection = Counter()
    class_union = Counter()
    logit_threshold = math.log(threshold / (1.0 - threshold)) if 0 < threshold < 1 else 0.0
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
            outputs, model_batch, loss_lambda, detection_loss_type,
            aux_weights, aux_target, class_weights,
        )
        visual = outputs["visual"]
        if beam and beam > 1 and hasattr(model.captioner, "beam_search"):
            generated = model.captioner.beam_search(
                visual, vocab.start_id, vocab.end_id, model.max_length, beam, length_alpha
            )
        else:
            generated = model.captioner.greedy_search(
                visual, vocab.start_id, vocab.end_id, model.max_length
            )

        logits = outputs["mask_logits"]
        infer_classes = num_classes or logits.shape[1]
        if logits.shape[1] > 1:
            # 多类：argmax 给类别图，P(变化)=1-P(背景) 阈值化给二类变化 mask
            probabilities = torch.softmax(logits.float(), dim=1)
            if tta:
                probabilities = _tta_probabilities(model, image1, image2, probabilities, tta)
            probability_change = 1.0 - probabilities[:, 0]
            predicted_bool = probability_change >= threshold
            predicted_class = probabilities.argmax(dim=1)
            predicted_class = torch.where(
                predicted_bool, predicted_class.clamp_min(1), torch.zeros_like(predicted_class)
            )
        else:
            predicted_bool = logits[:, 0] >= logit_threshold
            predicted_class = predicted_bool.long()
        target_class = target_mask[:, 0].long()
        target_bool = target_class > 0
        tp = (predicted_bool & target_bool).sum(dim=(1, 2))
        fp = (predicted_bool & ~target_bool).sum(dim=(1, 2))
        fn = (~predicted_bool & target_bool).sum(dim=(1, 2))
        for class_index in range(infer_classes):
            class_intersection[class_index] += int(
                ((predicted_class == class_index) & (target_class == class_index)).sum()
            )
            class_union[class_index] += int(
                ((predicted_class == class_index) | (target_class == class_index)).sum()
            )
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
            all_hypotheses.append(caption)
            all_references.append(references)
            if mask_dir is not None:
                mask_array = (predicted_bool[i].cpu().numpy().astype(np.uint8) * 255)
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
                    "pred_change_ratio": float(predicted_bool[i].float().mean()),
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
        "cider": cider_d(all_hypotheses, all_references),
        "samples": totals["samples"],
        **detection_metrics(totals["tp"], totals["fp"], totals["fn"]),
    }
    class_ious = {}
    if num_classes and num_classes > 1:
        for class_index in range(num_classes):
            iou = safe_divide(
                class_intersection[class_index], class_union[class_index]
            )
            name = class_keys[class_index] if class_index < len(class_keys) else f"class{class_index}"
            class_ious[name] = iou
    if class_ious:
        metrics.update({f"iou_{name}": value for name, value in class_ious.items()})
        metrics["miou"] = float(sum(class_ious.values()) / len(class_ious))
    return metrics, per_sample


@torch.no_grad()
def sweep_threshold(
    model,
    loader,
    device,
    thresholds=(0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
    description="Threshold sweep",
):
    """固定权重、只扫阈值：一次前向收集 P(变化) 与 GT，再离线遍历阈值找最优 IoU。

    阈值 0.5 是默认值而非最优值；类别不平衡时最优阈值通常明显低于 0.5。
    """
    model.eval()
    probability_chunks, target_chunks = [], []
    for batch in tqdm(loader, desc=description, leave=False):
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        outputs = model(image1, image2)
        logits = outputs["mask_logits"]
        if logits.shape[1] > 1:
            probability_change = 1.0 - torch.softmax(logits.float(), dim=1)[:, 0]
        else:
            probability_change = torch.sigmoid(logits[:, 0].float())
        probability_chunks.append(probability_change.flatten().cpu())
        target_chunks.append((batch["mask"][:, 0].flatten() > 0.5).float())
    probabilities = torch.cat(probability_chunks)
    targets = torch.cat(target_chunks)
    results = []
    for threshold in thresholds:
        predicted = probabilities >= threshold
        target_bool = targets > 0.5
        tp = float((predicted & target_bool).sum())
        fp = float((predicted & ~target_bool).sum())
        fn = float((~predicted & target_bool).sum())
        results.append(
            {"threshold": float(threshold), **detection_metrics(tp, fp, fn)}
        )
    best = max(results, key=lambda row: row["f1"])
    return best, results
