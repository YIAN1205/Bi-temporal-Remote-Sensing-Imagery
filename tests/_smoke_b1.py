import sys
from pathlib import Path
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import Vocabulary, create_dataloader
from evaluate import segmentation_loss
from models import build_model, count_parameters

device = "cuda"
vocab = Vocabulary.load("checkpoints/vocab.json")
model = build_model(
    "baseline_strong", vocab_size=len(vocab), encoder_type="resnet34", pretrained=True,
    base_channels=8, embed_dim=128, hidden_dim=256, max_length=30, num_classes=3,
).to(device)
print("params %.2fM" % (count_parameters(model) / 1e6))

loader = create_dataloader(
    root="LEVIR-MCI-dataset", split="train", vocab=vocab, batch_size=16,
    image_size=256, max_length=30, num_workers=6, mask_mode="multiclass", augment=True,
)
opt = torch.optim.AdamW(model.parameters(), lr=4e-4)
scaler = torch.cuda.amp.GradScaler()
times = []
for i, batch in enumerate(loader):
    t = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda"):
        out = model(batch["image1"].to(device), batch["image2"].to(device),
                    caption_ids=batch["caption_ids"].to(device))
        mask = batch["mask"].to(device)
        logits = out["mask_logits"]
        det = segmentation_loss(logits, mask, [1.0, 2.0, 2.0])
        cap = F.cross_entropy(
            out["caption_logits"].reshape(-1, out["caption_logits"].shape[-1]),
            batch["caption_ids"].to(device)[:, 1:].reshape(-1),
            ignore_index=0, label_smoothing=0.1,
        )
        loss = det + cap
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    times.append(time.time() - t)
    if i == 0:
        print("mask", tuple(logits.shape), "gt", tuple(mask.shape), "aux", len(out["aux_logits"]))
        print("det %.4f cap %.4f" % (det.item(), cap.item()))
    if i >= 5:
        break

steady = sorted(times[2:])
print("step median %.3fs -> epoch %.0fs" % (steady[len(steady) // 2], steady[len(steady) // 2] * 426))
print("memory %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))

# 验证 greedy / beam 解码路径
model.eval()
with torch.no_grad():
    out = model(batch["image1"].to(device), batch["image2"].to(device), greedy=True)
    print("greedy:", vocab.decode(out["generated_ids"][0].tolist()))
    out = model(batch["image1"].to(device), batch["image2"].to(device), beam=3, length_alpha=1.0)
    print("beam3:", vocab.decode(out["generated_ids"][0].tolist()))
print("OK")
