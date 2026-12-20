"""v11 诊断: 分辨率敏感性 + 阈值扫描"""
import sys
from pathlib import Path
import json, time
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models import build_model
from dataset import ChangeDataset, Vocabulary, create_dataloader
import evaluate as E

ck = torch.load('checkpoints/improved_v11_best.pth', map_location='cuda', weights_only=False)
cfg = ck['config']
vocab = Vocabulary.load('checkpoints/vocab.json')
model = build_model(ck['model_name'], vocab_size=len(vocab), **ck['model_kwargs']).cuda()
model.load_state_dict(ck['model_state'])
model.eval()

print(f"trained image_size = {cfg['dataset']['image_size']}\n")
rows = []
for size in (128, 192, 256):
    loader = create_dataloader('LEVIR-MCI-dataset', 'test', vocab=vocab, batch_size=16,
                               image_size=size, max_length=30, max_samples=400,
                               num_workers=0, mask_mode='multiclass')
    for thr in (0.4, 0.5, 0.6, 0.7, 0.8):
        t0 = time.time()
        m, _ = E.run_evaluation(model, loader, vocab, torch.device('cuda'),
                                threshold=thr, loss_lambda=cfg['training']['loss_lambda'],
                                detection_loss_type=cfg['training'].get('detection_loss', 'ce_dice'),
                                aux_weights=(), aux_target=cfg['training'].get('aux_target', 'input'),
                                description='')
        print(f"size={size:3d} thr={thr:.1f} | P={m['precision']:.4f} R={m['recall']:.4f} "
              f"F1={m['f1']:.4f} IoU={m['iou']:.4f} mIoU={m.get('miou',0):.4f} "
              f"road={m.get('iou_road',0):.3f} bld={m.get('iou_building',0):.3f} ({time.time()-t0:.0f}s)")
        rows.append({'size': size, 'thr': thr, **{k: m[k] for k in ('precision','recall','f1','iou')},
                     'miou': m.get('miou'), 'road': m.get('iou_road'), 'bld': m.get('iou_building')})
json.dump(rows, open('results/diag_v11_resolution.json', 'w'), indent=2)
