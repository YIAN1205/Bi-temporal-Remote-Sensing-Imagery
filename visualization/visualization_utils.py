import numpy as np
from matplotlib import colormaps
from PIL import Image


def as_rgb(image):
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    else:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
            array = array.transpose(1, 2, 0)
        if array.max(initial=0) > 1.0:
            array = array / 255.0
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
    return np.clip(array[..., :3], 0, 1)


def as_mask(mask, threshold=0.5):
    if isinstance(mask, Image.Image):
        array = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    else:
        array = np.asarray(mask).squeeze().astype(np.float32)
        if array.max(initial=0) > 1.0:
            array /= 255.0
    return array >= threshold


def overlay_mask(image, mask, color=(239, 68, 68), alpha=0.45, threshold=0.5):
    base = as_rgb(image)
    binary = as_mask(mask, threshold)
    if binary.shape != base.shape[:2]:
        binary = np.asarray(
            Image.fromarray(binary.astype(np.uint8) * 255).resize(
                (base.shape[1], base.shape[0]), Image.Resampling.NEAREST
            )
        ) > 127
    rgb = np.asarray(color, dtype=np.float32)
    if rgb.max(initial=0) > 1.0:
        rgb /= 255.0
    result = base.copy()
    result[binary] = (1.0 - alpha) * base[binary] + alpha * rgb
    return np.clip(result, 0, 1)


def colored_mask(mask, color=(239, 68, 68), background=(0.12, 0.13, 0.15), threshold=0.5):
    """把二值 Mask 直接渲染成彩色图，便于和 GT、各模型 Pred 并排比较。"""
    binary = as_mask(mask, threshold)
    rgb = np.asarray(color, dtype=np.float32)
    if rgb.max(initial=0) > 1.0:
        rgb /= 255.0
    image = np.empty((*binary.shape, 3), dtype=np.float32)
    image[:] = background
    image[binary] = rgb
    return np.clip(image, 0, 1)


def error_map(image, ground_truth, prediction, alpha=0.55):
    base = as_rgb(image)
    gt = as_mask(ground_truth)
    pred = as_mask(prediction)
    size = (base.shape[1], base.shape[0])
    if gt.shape != base.shape[:2]:
        gt = np.asarray(Image.fromarray(gt.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) > 127
    if pred.shape != base.shape[:2]:
        pred = np.asarray(Image.fromarray(pred.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) > 127
    colors = np.zeros((*gt.shape, 3), dtype=np.float32)
    tp = gt & pred
    fp = ~gt & pred
    fn = gt & ~pred
    colors[tp] = (0.1, 0.85, 0.25)  # TP：绿色
    colors[fp] = (0.95, 0.1, 0.1)   # FP：红色
    colors[fn] = (0.1, 0.35, 1.0)   # FN：蓝色
    selected = tp | fp | fn
    result = base.copy()
    result[selected] = (1 - alpha) * base[selected] + alpha * colors[selected]
    return np.clip(result, 0, 1), {"tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum())}


def attention_heatmap(image, attention, alpha=0.5, low=2.0, high=98.0):
    """把空间注意力图叠加到 T2 上。

    - 注意力是 sigmoid 输出（恒 > 0），不能再用 ``min(initial=0)`` 做 min-max：
      那等于只除以最大值，高基线样本会被压成整片红。这里改用分位裁剪
      (low, high)，既把色阶拉满，又避免极少数饱和单元格把其余全压扁。
    - 先把标量注意力双线性上采样到图像尺寸，再套 colormap，避免插值 RGB 产生色带。
    """
    base = as_rgb(image)
    attention = np.asarray(attention).squeeze().astype(np.float32)
    lo, hi = np.percentile(attention, [low, high])
    attention = np.clip((attention - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    if attention.shape != base.shape[:2]:
        attention = np.asarray(
            Image.fromarray(attention).resize(
                (base.shape[1], base.shape[0]), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        attention = np.clip(attention, 0.0, 1.0)
    heat = colormaps["jet"](attention)[..., :3]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)
