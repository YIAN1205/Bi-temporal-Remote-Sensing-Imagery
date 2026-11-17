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
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    vocab_path = vocab_path or PROJECT_ROOT / "checkpoints" / "vocab.json"
    vocab = Vocabulary.load(vocab_path)
    model = build_model(
        checkpoint["model_name"], vocab_size=len(vocab), **checkpoint["model_kwargs"]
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


@torch.no_grad()
def predict_pair(model, vocab, config, device, image1, image2, threshold=0.5):
    image_size = config["dataset"]["image_size"]
    tensor1 = preprocess_image(image1, image_size).to(device)
    tensor2 = preprocess_image(image2, image_size).to(device)
    outputs = model(tensor1, tensor2, greedy=True)
    probability = torch.sigmoid(outputs["mask_logits"])[0, 0].cpu().numpy()
    generated = outputs["generated_ids"][0].tolist()
    attention = None
    if outputs.get("attention") is not None:
        attention = outputs["attention"][0, 0].cpu().numpy()
    return {
        "probability": probability,
        "mask": probability >= threshold,
        "caption": vocab.decode(generated),
        "attention": attention,
    }
