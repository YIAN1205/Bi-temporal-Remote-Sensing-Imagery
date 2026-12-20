"""
finetune_caption.py
在 improved_v13 基础上只微调 Caption 分支（检测分支全部冻结）。

策略：SCST（Self-Critical Sequence Training）
    采样序列的 CIDEr 奖励  vs  贪心解码的 CIDEr 奖励（自身基线）
    loss_rl = -(r_sample - r_greedy) * logp(sample)
    再混一点 teacher forcing 的交叉熵，防止语言模型退化。
    最终 loss = loss_rl + CE_WEIGHT * loss_ce

用法:
    python finetune_caption.py --ckpt checkpoints/improved_v13_best.pth --epochs 5
"""

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import Vocabulary, create_dataloader
from evaluate import sentence_bleu
from models import build_model

PROJECT_ROOT = Path(__file__).resolve().parent
START_ID, END_ID = 1, 2
CE_WEIGHT = 0.3


# ------------------------------------------------------------------ CIDEr
def ngrams(tokens, order):
    return Counter(tuple(tokens[i : i + order]) for i in range(len(tokens) - order + 1))


def build_document_frequency(references, max_order=4):
    df = {order: Counter() for order in range(1, max_order + 1)}
    for refs in references:
        seen = {order: set() for order in range(1, max_order + 1)}
        for reference in refs:
            tokens = reference.lower().split()
            for order in range(1, max_order + 1):
                for gram in set(ngrams(tokens, order)):
                    seen[order].add(gram)
        for order in range(1, max_order + 1):
            for gram in seen[order]:
                df[order][gram] += 1
    return df, max(1, len(references))


def cider_scores(hypotheses, references, df, total_documents, max_order=4, sigma=6.0):
    """逐样本 CIDEr-D（df 由训练集预统计，可复用）"""
    scores = []
    for hypothesis, refs in zip(hypotheses, references):
        hyp = hypothesis.lower().split()
        if not hyp or not refs:
            scores.append(0.0)
            continue
        score = 0.0
        for order in range(1, max_order + 1):
            hyp_counts = ngrams(hyp, order)
            if not hyp_counts:
                continue
            idf = {
                gram: max(0.0, math.log(total_documents / (1.0 + df[order].get(gram, 0))))
                for gram in hyp_counts
            }
            hyp_vec = {g: c * idf[g] for g, c in hyp_counts.items()}
            hyp_norm = math.sqrt(sum(v * v for v in hyp_vec.values()))
            if hyp_norm == 0:
                continue
            sims = []
            for reference in refs:
                ref_tokens = reference.lower().split()
                if len(ref_tokens) < order:
                    continue
                ref_vec = {}
                for gram, count in ngrams(ref_tokens, order).items():
                    w = idf.get(gram)
                    if w is None:
                        w = max(0.0, math.log(total_documents / (1.0 + df[order].get(gram, 0))))
                    ref_vec[gram] = count * w
                ref_norm = math.sqrt(sum(v * v for v in ref_vec.values()))
                if ref_norm == 0:
                    continue
                dot = sum(hyp_vec[g] * ref_vec.get(g, 0.0) for g in hyp_vec)
                sims.append(dot / (hyp_norm * ref_norm))
            if sims:
                score += (sum(sims) / len(sims)) * (10.0 / max_order)
        ref_len = min(len(r.lower().split()) for r in refs)
        penalty = math.exp(-((len(hyp) - ref_len) ** 2) / (2.0 * sigma ** 2))
        scores.append(score * penalty)
    return scores


# ------------------------------------------------------------------ 解码
def decode_step(captioner, tokens, cur, hidden):
    emb = captioner.embedding(cur)
    context, _ = captioner._attention(captioner.query(hidden[-1]).unsqueeze(1), tokens)
    step_input = torch.cat([emb, context.squeeze(1)], dim=-1).unsqueeze(1)
    output, hidden = captioner.gru(step_input, hidden)
    return captioner.output(output[:, 0]), hidden


def sample_sequence(captioner, tokens, max_length=20, do_sample=True):
    """返回 (token 序列, 每步 log 概率)"""
    batch = tokens.shape[0]
    cur = tokens.new_full((batch,), START_ID, dtype=torch.long)
    hidden = captioner._initial_state(tokens)
    finished = torch.zeros(batch, dtype=torch.bool, device=tokens.device)
    outs, logps = [], []
    for _ in range(max_length - 1):
        logits, hidden = decode_step(captioner, tokens, cur, hidden)
        logp = F.log_softmax(logits, dim=-1)
        nxt = torch.multinomial(logp.exp(), 1).squeeze(1) if do_sample else logp.argmax(-1)
        step_lp = logp.gather(1, nxt.unsqueeze(1)).squeeze(1) * (~finished).float()
        outs.append(nxt)
        logps.append(step_lp)
        finished |= nxt.eq(END_ID)
        cur = nxt.masked_fill(finished, END_ID)
        if bool(finished.all()):
            break
    return torch.stack(outs, 1), torch.stack(logps, 1)


# ------------------------------------------------------------------ 评测
@torch.no_grad()
def evaluate_caption(model, loader, vocab, df, total_docs, desc=""):
    model.eval()
    hyps, refs_all = [], []
    t0 = time.time()
    for batch in loader:
        image1 = batch["image1"].cuda()
        image2 = batch["image2"].cuda()
        f1 = model.encoder(image1)
        f2 = model.encoder(image2)
        fused = [fusion(a, b)[0] for fusion, a, b in zip(model.fusions, f1, f2)]
        tokens = model.captioner.build_tokens(fused, mask_logits=None)
        ids, _ = sample_sequence(model.captioner, tokens, max_length=20, do_sample=False)
        for i in range(ids.shape[0]):
            hyps.append(vocab.decode(ids[i].tolist()))
        refs_all.extend(batch["references"])
    b1 = sum(sentence_bleu(r, h, 1) for h, r in zip(hyps, refs_all)) / max(1, len(hyps))
    b4 = sum(sentence_bleu(r, h, 4) for h, r in zip(hyps, refs_all)) / max(1, len(hyps))
    cider = sum(cider_scores(hyps, refs_all, df, total_docs)) / max(1, len(hyps))
    print(f"  [{desc}] greedy BLEU-1={b1:.4f} BLEU-4={b4:.4f} CIDEr={cider:.4f}  ({time.time()-t0:.0f}s)")
    return {"bleu1": b1, "bleu4": b4, "cider": cider}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/improved_v13_best.pth")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int, default=240)
    parser.add_argument("--out", default="checkpoints/improved_v14_best.pth")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    cfg = ckpt["config"]
    vocab = Vocabulary.load(PROJECT_ROOT / "checkpoints" / "vocab.json")
    model = build_model(ckpt["model_name"], vocab_size=len(vocab), **ckpt["model_kwargs"]).cuda()
    model.load_state_dict(ckpt["model_state"])
    print(f"载入 {args.ckpt} (epoch {ckpt['epoch']})")

    for param in model.parameters():
        param.requires_grad = False
    for param in model.captioner.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"仅训练 Caption 分支: {trainable/1e6:.2f}M 参数")

    common = dict(
        root=str(PROJECT_ROOT / "LEVIR-MCI-dataset"),
        vocab=vocab,
        image_size=cfg["dataset"]["image_size"],
        max_length=cfg["dataset"]["max_length"],
        seed=cfg["seed"],
        mask_mode="multiclass",
    )
    train_loader = create_dataloader(
        split="train", batch_size=args.batch_size, num_workers=args.num_workers,
        max_samples=args.max_train_samples, augment=True, **common
    )
    val_loader = create_dataloader(
        split="val", batch_size=args.batch_size, num_workers=args.num_workers,
        max_samples=args.max_val_samples, **common
    )
    print(f"train {len(train_loader.dataset)} / val {len(val_loader.dataset)}")

    # CIDEr 的 idf 用训练集全部参考描述统计（只统计一次）
    train_refs = [
        [s["raw"].strip() for s in record["sentences"]]
        for record in train_loader.dataset.records
    ]
    df, total_docs = build_document_frequency(train_refs)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print("\n微调前基线:")
    best = evaluate_caption(model, val_loader, vocab, df, total_docs, desc="before")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    history = []
    for epoch in range(1, args.epochs + 1):
        model.eval()          # 冻结分支保持 eval（BN 不变）
        model.captioner.train()
        t0 = time.time()
        stats = {"rl": 0.0, "ce": 0.0, "reward": 0.0}
        num_batches = 0

        for batch in train_loader:
            image1 = batch["image1"].cuda(non_blocking=True)
            image2 = batch["image2"].cuda(non_blocking=True)
            caption_ids = batch["caption_ids"].cuda(non_blocking=True)
            references = batch["references"]

            with torch.no_grad():
                f1 = model.encoder(image1)
                f2 = model.encoder(image2)
                fused = [fusion(a, b)[0] for fusion, a, b in zip(model.fusions, f1, f2)]
            tokens = model.captioner.build_tokens(fused, mask_logits=None)

            # (a) teacher forcing
            logits = model.captioner(tokens, caption_ids)
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                caption_ids[:, 1:].reshape(-1),
                ignore_index=0,
            )

            # (b) SCST
            sampled, sampled_lp = sample_sequence(model.captioner, tokens, do_sample=True)
            greedy, _ = sample_sequence(model.captioner, tokens, do_sample=False)
            hyp_s = [vocab.decode(s.tolist()) for s in sampled]
            hyp_g = [vocab.decode(s.tolist()) for s in greedy]
            r_s = torch.tensor(cider_scores(hyp_s, references, df, total_docs), device=tokens.device)
            r_g = torch.tensor(cider_scores(hyp_g, references, df, total_docs), device=tokens.device)
            advantage = (r_s - r_g).detach()
            rl = -(advantage * sampled_lp.sum(dim=1)).mean()

            loss = rl + CE_WEIGHT * ce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()

            stats["rl"] += float(rl)
            stats["ce"] += float(ce)
            stats["reward"] += float(r_s.mean())
            num_batches += 1
            if num_batches % 50 == 0:
                print(
                    f"    ep{epoch} {num_batches}/{len(train_loader)} "
                    f"rl={stats['rl']/num_batches:+.4f} ce={stats['ce']/num_batches:.4f} "
                    f"cidEr={stats['reward']/num_batches:.4f}",
                    flush=True,
                )

        scheduler.step()
        n = max(1, num_batches)
        print(
            f"Epoch {epoch}: rl={stats['rl']/n:+.4f} ce={stats['ce']/n:.4f} "
            f"trainCIDEr={stats['reward']/n:.4f} ({time.time()-t0:.0f}s)"
        )
        metrics = evaluate_caption(model, val_loader, vocab, df, total_docs, desc=f"val ep{epoch}")
        history.append({"epoch": epoch, **metrics, "train_cider": stats["reward"] / n})
        if metrics["cider"] > best["cider"]:
            best = metrics
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"  -> 新的最优 CIDEr {best['cider']:.4f}")
            # 每轮刷新即落盘，中途停掉也不丢结果
            torch.save({**ckpt, "model_state": best_state,
                        "caption_finetune": {"best": best, "history": history}}, args.out)
            print(f"  -> 已保存 {args.out}")

    torch.save(
        {**ckpt, "model_state": best_state, "caption_finetune": {"best": best, "history": history}},
        args.out,
    )
    (PROJECT_ROOT / "results" / "caption_finetune_history.json").write_text(
        json.dumps({"baseline": {}, "best": best, "history": history}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n最优: {best}")
    print(f"已保存 {args.out}")


if __name__ == "__main__":
    main()
