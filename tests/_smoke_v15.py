"""v15 冒烟测试：迁移权重、单步前后向、beam/greedy 解码、测速。"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import Vocabulary, create_dataloader
from evaluate import segmentation_loss
from models import build_model

ROOT = Path(__file__).resolve().parent.parent
device = torch.device("cuda")
ck = torch.load(ROOT / "checkpoints/improved_v13_best.pth", map_location="cpu", weights_only=False)
vocab = Vocabulary.load(ROOT / "checkpoints/vocab.json")
print("vocab", len(vocab))

kwargs = dict(encoder_type="resnet34", pretrained=True, base_channels=8, embed_dim=128,
              hidden_dim=512, semantic_dim=256, max_length=30, guidance_strength=1.0,
              use_direction=True, use_attention=True, use_guidance=True, use_film=True,
              use_deep_supervision=True, num_classes=3, change_pool=True)
model = build_model("improved_v15", vocab_size=len(vocab), **kwargs).to(device)
own = model.state_dict()
transfer = {k: v for k, v in ck["model_state"].items() if k in own and own[k].shape == v.shape}
print("迁移张量", len(transfer), "总", len(ck["model_state"]))
print("新初始化", sorted({k.split(".")[0] + "." + k.split(".")[1] for k in own if k not in transfer}))
model.load_state_dict(transfer, strict=False)
print("trainable total %.2fM, captioner %.2fM" % (
    sum(p.numel() for n, p in model.named_parameters() if "captioner." in n or ".film." in n) / 1e6,
    sum(p.numel() for p in model.captioner.parameters()) / 1e6))

loader = create_dataloader(root=str(ROOT / "LEVIR-MCI-dataset"), split="val", vocab=vocab,
                           batch_size=8, image_size=256, max_length=30, num_workers=0,
                           mask_mode="multiclass")
batch = next(iter(loader))
x1, x2 = batch["image1"].to(device), batch["image2"].to(device)
cap = batch["caption_ids"].to(device)
mask = batch["mask"].to(device)

for p in model.parameters():
    p.requires_grad = "captioner." in p.__class__.__name__ or True
t0 = time.time()
out = model(x1, x2, caption_ids=cap)
ce = F.cross_entropy(out["caption_logits"].reshape(-1, out["caption_logits"].shape[-1]),
                     cap[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.1)
det = segmentation_loss(out["mask_logits"], mask, [1.0, 2.0, 2.0])
(ce + 0.5 * det).backward()
print("forward+backward %.3fs  ce=%.3f det=%.3f" % (time.time() - t0, ce.item(), det.item()))
print("FiLM 梯度", float(model.detector.up4.film.gamma.weight.grad.abs().mean()))

model.eval()
with torch.no_grad():
    t0 = time.time()
    g = model.captioner.greedy_search(out["visual"], 1, 2, 30)
    t1 = time.time()
    b = model.captioner.beam_search(out["visual"], 1, 2, 30, 3, 1.0)
    t2 = time.time()
    b0 = model.captioner.beam_search(out["visual"], 1, 2, 30, 3, 0.0)
    t3 = time.time()
print("greedy %.3fs beam(alpha1) %.3fs beam(alpha0) %.3fs" % (t1 - t0, t2 - t1, t3 - t2))
for i in range(min(4, g.shape[0])):
    print(" greedy:", vocab.decode(g[i].tolist()))
    print(" beam a1:", vocab.decode(b[i].tolist()))
    print(" beam a0:", vocab.decode(b0[i].tolist()))
    print("   ref  :", batch["references"][i][0])
