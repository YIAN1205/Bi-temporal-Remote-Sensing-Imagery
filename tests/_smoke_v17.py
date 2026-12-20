"""v17（FPN 解码器）冒烟测试：形状、参数量、损失反传、单步耗时。"""
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from dataset import Vocabulary, create_dataloader
from evaluate import segmentation_loss
from models import build_model, count_parameters

device = "cuda"
vocab = Vocabulary.load("checkpoints/vocab.json")
kwargs = dict(
    encoder_type="resnet34", pretrained=True, base_channels=8,
    embed_dim=128, hidden_dim=256, max_length=30, guidance_strength=1.0,
    use_direction=True, use_attention=True, use_guidance=True, use_multiscale=True,
    use_film=True, use_deep_supervision=True, num_classes=3,
    scale_grids=(4, 2, 2), fpn_dim=128, fpn_refine_blocks=2,
)

m = build_model("improved_v17", vocab_size=len(vocab), **kwargs).to(device)
print("v17 参数量 %.2fM" % (count_parameters(m) / 1e6))

ref = build_model("improved_v11", vocab_size=len(vocab),
                  **{k: v for k, v in kwargs.items() if not k.startswith("fpn")}).to(device)
print("v13 参数量 %.2fM" % (count_parameters(ref) / 1e6))
print("解码器参数量 v17 %.2fM / v13 %.2fM" % (
    count_parameters(m.detector) / 1e6, count_parameters(ref.detector) / 1e6))

x1 = torch.randn(2, 3, 256, 256, device=device)
x2 = torch.randn(2, 3, 256, 256, device=device)
ids = torch.randint(3, 100, (2, 12), device=device)
out = m(x1, x2, caption_ids=ids)
print("mask", tuple(out["mask_logits"].shape), "aux", [tuple(a.shape) for a in out["aux_logits"]])
print("caption_logits", tuple(out["caption_logits"].shape))

mask = torch.randint(0, 3, (2, 1, 256, 256), device=device)
det = segmentation_loss(out["mask_logits"], mask, [1.0, 2.0, 2.0])
lg = out["caption_logits"]
cap = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1),
                      ignore_index=0, label_smoothing=0.1)
(det + cap).backward()
print("det %.4f cap %.4f 反传正常" % (det.item(), cap.item()))

# 单步耗时
ld = create_dataloader(root="LEVIR-MCI-dataset", split="train", vocab=vocab, batch_size=16,
                       image_size=256, max_length=30, num_workers=6, mask_mode="multiclass",
                       augment=True)
opt = torch.optim.AdamW(m.parameters(), lr=4e-4)
scaler = torch.cuda.amp.GradScaler()
it = iter(ld)
times = []
for i in range(5):
    batch = next(it)
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda"):
        o = m(batch["image1"].cuda(), batch["image2"].cuda(), caption_ids=batch["caption_ids"].cuda())
        loss = segmentation_loss(o["mask_logits"], batch["mask"].cuda(), [1.0, 2.0, 2.0])
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    times.append(time.time() - t0)
med = sorted(times[1:])[len(times[1:]) // 2]
print("中位单步 %.3fs -> 每轮约 %.0fs" % (med, med * 426))
print("显存 %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
