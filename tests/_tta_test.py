"""快速验证水平/垂直翻转 TTA 的收益"""
import sys
from pathlib import Path
import torch, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models import build_model
from dataset import Vocabulary, create_dataloader

ck = torch.load('checkpoints/improved_v11_best.pth', map_location='cuda', weights_only=False)
cfg = ck['config']
vocab = Vocabulary.load('checkpoints/vocab.json')
model = build_model(ck['model_name'], vocab_size=len(vocab), **ck['model_kwargs']).cuda()
model.load_state_dict(ck['model_state'])
model.eval()

loader = create_dataloader('LEVIR-MCI-dataset', 'test', vocab=vocab, batch_size=16,
                           image_size=128, max_length=30, max_samples=400,
                           num_workers=0, mask_mode='multiclass')

acc = {k: {'tp': 0, 'fp': 0, 'fn': 0} for k in ('none', 'tta')}
with torch.no_grad():
    for batch in loader:
        x = batch['image1'].cuda(); y = batch['image2'].cuda()
        gt = batch['mask'].cuda()
        gt_change = (gt > 0).float()
        probs0 = torch.softmax(model(x, y)['mask_logits'], 1)
        p0 = 1.0 - probs0[:, :1]
        # 4 路翻转平均
        probs = [p0]
        for f, inv in ((lambda t: t.flip(-1), lambda t: t.flip(-1)),
                       (lambda t: t.flip(-2), lambda t: t.flip(-2)),
                       (lambda t: t.flip(-1).flip(-2), lambda t: t.flip(-1).flip(-2))):
            o = model(f(x), f(y))['mask_logits']
            probs.append(1.0 - inv(torch.softmax(o, 1))[:, :1])
        p1 = torch.stack(probs).mean(0)
        for name, p in (('none', p0), ('tta', p1)):
            pred = (p > 0.7).float()
            acc[name]['tp'] += float((pred * gt_change).sum())
            acc[name]['fp'] += float((pred * (1 - gt_change)).sum())
            acc[name]['fn'] += float(((1 - pred) * gt_change).sum())

for name, c in acc.items():
    tp, fp, fn = c['tp'], c['fp'], c['fn']
    p = tp / (tp + fp); r = tp / (tp + fn)
    f1 = 2 * p * r / (p + r); iou = tp / (tp + fp + fn)
    print(f"{name:5s} P={p:.4f} R={r:.4f} F1={f1:.4f} IoU={iou:.4f}")
