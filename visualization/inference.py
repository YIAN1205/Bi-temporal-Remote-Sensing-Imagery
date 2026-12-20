import inspect
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import Vocabulary
from models import build_model


def load_trained_model(checkpoint_path, vocab_path=None, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    device = torch.device(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    vocab_path = vocab_path or PROJECT_ROOT / "checkpoints" / "vocab.json"
    vocab = Vocabulary.load(vocab_path)
    model_kwargs = dict(checkpoint["model_kwargs"])
    if "pretrained" in model_kwargs:
        # 主干权重随后由 checkpoint 完整覆盖，推理时无需初始化/下载 ImageNet 预训练权重
        model_kwargs["pretrained"] = False
    model = build_model(
        checkpoint["model_name"], vocab_size=len(vocab), **model_kwargs
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab, checkpoint["config"], device


def preprocess_image(image, image_size):
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    array = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def _supported_forward_kwargs(model, image1, image2):
    """只有 v11 及之后的模型接受 beam/length_alpha；B0 与早期 Improved 只接受 greedy。"""
    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return {"beam": None, "length_alpha": None}
    return {name: None for name in ("beam", "length_alpha") if name in parameters}


@torch.no_grad()
def _forward(model, image1, image2, beam, length_alpha):
    supported = _supported_forward_kwargs(model, image1, image2)
    kwargs = {"greedy": True}
    if "beam" in supported and beam and beam > 1:
        kwargs["beam"] = beam
        kwargs["length_alpha"] = length_alpha
    try:
        return model(image1, image2, **kwargs)
    except TypeError:
        # 极少数自定义模型带 **kwargs 但仍拒绝 beam：退化为 greedy，保证面板不消失
        return model(image1, image2, greedy=True)


@torch.no_grad()
def _flip_tta_probabilities(model, image1, image2, base, mode):
    """与 evaluate._tta_probabilities 同口径：翻转视角的类别概率平均后翻回。"""
    combos = {"h": [(True, False)], "hv": [(True, False), (False, True), (True, True)]}[mode]
    total, count = base, 1
    for flip_h, flip_v in combos:
        a, b = (image1.flip(-1), image2.flip(-1)) if flip_h else (image1, image2)
        if flip_v:
            a, b = a.flip(-2), b.flip(-2)
        probability = torch.softmax(model(a, b)["mask_logits"].float(), dim=1)
        if flip_h:
            probability = probability.flip(-1)
        if flip_v:
            probability = probability.flip(-2)
        total = total + probability
        count += 1
    return total / count


@torch.no_grad()
def predict_pair(model, vocab, config, device, image1, image2, threshold=0.5,
                 beam=3, length_alpha=1.0, tta=""):
    image_size = config["dataset"]["image_size"]
    tensor1 = preprocess_image(image1, image_size).to(device)
    tensor2 = preprocess_image(image2, image_size).to(device)
    outputs = _forward(model, tensor1, tensor2, beam, length_alpha)
    logits = outputs["mask_logits"].float()
    if logits.shape[1] > 1:
        # 多类头：P(变化)=1-P(背景)，不能直接对单通道 logit 取 sigmoid
        probabilities = torch.softmax(logits, dim=1)
        if tta in ("h", "hv"):
            probabilities = _flip_tta_probabilities(
                model, tensor1, tensor2, probabilities, tta
            )
        probability = (1.0 - probabilities)[0, 0].cpu().numpy()
    else:
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
    generated = outputs.get("generated_ids")
    generated = generated[0].tolist() if generated is not None else []
    attention = None
    if outputs.get("attention") is not None:
        attention = outputs["attention"][0, 0].cpu().numpy()
    return {
        "probability": probability,
        "mask": probability >= threshold,
        "caption": vocab.decode(generated),
        "attention": attention,
    }
