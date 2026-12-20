import json, os
cur = json.load(open('results/history_improved_v9.json','r',encoding='utf-8'))
print('=== 当前 history (%d epochs) ===' % len(cur['epochs']))
print('%5s %8s %8s %8s' % ('ep','val_F1','val_IoU','val_B4'))
for r in cur['epochs']:
    print('%5d %8.4f %8.4f %8.4f' % (r['epoch'], r['val_f1'], r['val_iou'], r['val_bleu4']))

print()
print('=== Test metrics ===')
for p in sorted(os.listdir('results')):
    if p.startswith('metrics_improved_v9') and p.endswith('.json'):
        m = json.load(open('results/'+p,'r',encoding='utf-8'))
        print('%s: F1=%.4f IoU=%.4f B4=%.4f best_ep=%s' % (p, m['f1'], m['iou'], m['bleu4'], m.get('epoch','?')))

# git diff 原版
import subprocess
try:
    out = subprocess.check_output(['git','show','HEAD:results/history_improved_v9.json'], stderr=subprocess.DEVNULL, cwd='.')
    old = json.loads(out.decode('utf-8'))
    print()
    print('=== git HEAD 里的原版 history (%d epochs) ===' % len(old['epochs']))
    print('%5s %8s %8s %8s' % ('ep','val_F1','val_IoU','val_B4'))
    for r in old['epochs']:
        print('%5d %8.4f %8.4f %8.4f' % (r['epoch'], r['val_f1'], r['val_iou'], r['val_bleu4']))
except Exception as e:
    print('git check failed:', e)
