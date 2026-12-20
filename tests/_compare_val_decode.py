"""在验证集上对比三种解码策略，用来确定 test 阶段用哪个。

greedy / beam=3(无长度归一) / beam=3(alpha=1 长度归一)
"""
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
def run(model, loader, vocab, device, mode, beam=3, alpha=1.0, limit=None):
    model.eval()
    hyps, refs = [], []
    for index, batch in enumerate(loader):
        if limit and index >= limit:
            break
        image1 = batch["image1"].to(device)
        image2 = batch["image2"].to(device)
        f1 = model.encoder(image1)
        f2 = model.encoder(image2)
        fused = [fusion(a, b)[0] for fusion, a, b in zip(model.fusions, f1, f2)]
        if hasattr(model.captioner, "build_tokens"):
            visual = model.captioner.build_tokens(fused, mask_logits=None)
        else:
            visual = model.captioner.pool_visual(fused[-1])
        if mode == "greedy":
            ids = model.captioner.greedy_search(visual, vocab.start_id, vocab.end_id, model.max_length)
        elif mode == "beam":
            ids = model.captioner.beam_search(
                visual, vocab.start_id, vocab.end_id, model.max_length, beam, alpha
            )
        for i in range(ids.shape[0]):
            hyps.append(vocab.decode(ids[i].tolist()))
        refs.extend(batch["references"])
    n = max(1, len(hyps))
    return {
        "mode": f"{mode}(beam={beam},alpha={alpha})" if mode == "beam" else mode,
        "bleu1": sum(sentence_bleu(r, h, 1) for h, r in zip(hyps, refs)) / n,
        "bleu4": sum(sentence_bleu(r, h, 4) for h, r in zip(hyps, refs)) / n,
        "cider": cider_d(hyps, refs),
        "len": sum(len(h.split()) for h in hyps) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--beam", type=int, default=3)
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
        seed=config["seed"], num_workers=4, mask_mode=config["dataset"].get("mask_mode", "binary"),
    )
    print(f"{args.ckpt}  {args.split} {len(loader.dataset)} 条")
    for mode, beam, alpha in [("greedy", 0, 0.0), ("beam", args.beam, 0.0), ("beam", args.beam, 1.0)]:
        r = run(model, loader, vocab, device, mode, beam, alpha, args.limit)
        print(f"  {r['mode']:22s} BLEU-1={r['bleu1']:.4f} BLEU-4={r['bleu4']:.4f} "
              f"CIDEr={r['cider']:.4f} len={r['len']:.2f}")


if __name__ == "__main__":
    main()
