"""在验证集上扫 beam 长度归一化指数 alpha 与 beam 宽度，只算 Caption 指标。"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import Vocabulary, create_dataloader
from evaluate import cider_d, sentence_bleu
from models import build_model

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def visual_batches(model, loader, device):
    """先把视觉表示缓存下来，避免每个 alpha 都跑一遍主干。"""
    cache = []
    for batch in loader:
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        f1 = model.encoder(image1)
        f2 = model.encoder(image2)
        fused = [fusion(a, b)[0] for fusion, a, b in zip(model.fusions, f1, f2)]
        if hasattr(model.captioner, "build_tokens"):
            visual = model.captioner.build_tokens(fused, mask_logits=None)
        else:
            visual = model.captioner.pool_visual(fused[-1])
        cache.append((visual.cpu(), batch["references"]))
    return cache


def score(model, cache, vocab, device, beam, alpha):
    hyps, refs = [], []
    for visual, references in cache:
        ids = model.captioner.beam_search(
            visual.to(device), vocab.start_id, vocab.end_id, model.max_length, beam, alpha
        )
        for i in range(ids.shape[0]):
            hyps.append(vocab.decode(ids[i].tolist()))
        refs.extend(references)
    n = max(1, len(hyps))
    return {
        "bleu1": sum(sentence_bleu(r, h, 1) for h, r in zip(hyps, refs)) / n,
        "bleu4": sum(sentence_bleu(r, h, 4) for h, r in zip(hyps, refs)) / n,
        "cider": cider_d(hyps, refs),
        "len": sum(len(h.split()) for h in hyps) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/improved_v13_best.pth")
    parser.add_argument("--split", default="val")
    parser.add_argument("--alphas", default="0.6,0.8,1.0,1.2,1.4")
    parser.add_argument("--beams", default="3")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    device = torch.device("cuda")
    ckpt = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    vocab = Vocabulary.load(ROOT / "checkpoints/vocab.json")
    model = build_model(ckpt["model_name"], vocab_size=len(vocab), **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    config = ckpt["config"]
    loader = create_dataloader(
        root=str(ROOT / "LEVIR-MCI-dataset"), split=args.split, vocab=vocab, batch_size=32,
        image_size=config["dataset"]["image_size"], max_length=config["dataset"]["max_length"],
        max_samples=args.limit, seed=config["seed"], num_workers=4,
        mask_mode=config["dataset"].get("mask_mode", "binary"),
    )
    cache = visual_batches(model, loader, device)
    print(f"{args.ckpt} / {args.split} {sum(v.shape[0] for v, _ in cache)} 条")
    for beam in [int(b) for b in args.beams.split(",")]:
        for alpha in [float(a) for a in args.alphas.split(",")]:
            r = score(model, cache, vocab, device, beam, alpha)
            print(f"  beam={beam} alpha={alpha:4.2f}  BLEU-1={r['bleu1']:.4f} BLEU-4={r['bleu4']:.4f} "
                  f"CIDEr={r['cider']:.4f} len={r['len']:.2f}", flush=True)


if __name__ == "__main__":
    main()
