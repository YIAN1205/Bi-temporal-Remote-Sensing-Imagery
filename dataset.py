import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class Vocabulary:
    def __init__(self, token_to_idx=None):
        self.token_to_idx = token_to_idx or {
            "<PAD>": 0,
            "<START>": 1,
            "<END>": 2,
            "<UNK>": 3,
        }
        self.idx_to_token = {int(v): k for k, v in self.token_to_idx.items()}

    def __len__(self):
        return len(self.token_to_idx)

    @property
    def pad_id(self):
        return self.token_to_idx["<PAD>"]

    @property
    def start_id(self):
        return self.token_to_idx["<START>"]

    @property
    def end_id(self):
        return self.token_to_idx["<END>"]

    @staticmethod
    def tokenize(text):
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())

    @classmethod
    def build(cls, records, min_freq=1):
        counts = Counter()
        for record in records:
            for sentence in record["sentences"]:
                counts.update(cls.tokenize(sentence["raw"]))
        token_to_idx = {"<PAD>": 0, "<START>": 1, "<END>": 2, "<UNK>": 3}
        for token in sorted(counts):
            if counts[token] >= min_freq:
                token_to_idx[token] = len(token_to_idx)
        return cls(token_to_idx)

    def encode(self, text, max_length=30):
        tokens = self.tokenize(text)[: max_length - 2]
        unk_id = self.token_to_idx["<UNK>"]
        return [self.start_id] + [self.token_to_idx.get(t, unk_id) for t in tokens] + [self.end_id]

    def decode(self, ids, stop_at_end=True):
        tokens = []
        for idx in ids:
            token = self.idx_to_token.get(int(idx), "<UNK>")
            if token == "<END>" and stop_at_end:
                break
            if token not in {"<PAD>", "<START>", "<END>"}:
                tokens.append(token)
        return " ".join(tokens)

    def save(self, path):
        Path(path).write_text(
            json.dumps({"token_to_idx": self.token_to_idx}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({k: int(v) for k, v in data["token_to_idx"].items()})


class ChangeDataset(Dataset):
    def __init__(
        self,
        root,
        split="train",
        vocab=None,
        image_size=64,
        max_length=30,
        max_samples=None,
        seed=42,
        training=False,
        mask_mode="binary",
        augment=False,
    ):
        self.root = Path(root)
        self.split = split
        self.image_size = int(image_size)
        self.max_length = int(max_length)
        self.vocab = vocab
        self.training = training
        # 在线数据增强：翻转 / 90° 旋转 / 随机缩放裁剪 / 两时相独立光度抖动
        self.augment = bool(augment) and bool(training)
        # binary：变化区域统一为 1；multiclass：0=未变化、1=道路(128)、2=建筑(255)
        if mask_mode not in ("binary", "multiclass"):
            raise ValueError(f"未知 mask_mode：{mask_mode}")
        self.mask_mode = mask_mode
        annotation_path = self.root / "LevirCCcaptions.json"
        if not annotation_path.exists():
            candidates = list(self.root.rglob("LevirCCcaptions.json"))
            if not candidates:
                raise FileNotFoundError(f"未找到 LevirCCcaptions.json：{self.root}")
            annotation_path = candidates[0]
        self.root = annotation_path.parent
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        records = [r for r in data["images"] if r["filename"].split("_")[0] == split]
        records.sort(key=lambda r: r["filename"])
        if max_samples is not None and int(max_samples) > 0 and len(records) > int(max_samples):
            rng = random.Random(seed)
            selected = set(rng.sample(range(len(records)), int(max_samples)))
            records = [r for i, r in enumerate(records) if i in selected]
        self.records = records
        self.image_root = self.root / "images" / split
        if not self.image_root.exists():
            raise FileNotFoundError(f"未找到图像目录：{self.image_root}")

    def __len__(self):
        return len(self.records)

    def _read_image(self, kind, filename, is_mask=False):
        path = self.image_root / kind / filename
        with Image.open(path) as image:
            image = image.convert("L" if is_mask else "RGB")
            resampling = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
            image = image.resize((self.image_size, self.image_size), resampling)
            array = np.array(image, dtype=np.uint8).copy()
        if is_mask:
            if self.mask_mode == "multiclass":
                # LEVIR-MCI 的 label 为三值灰度图：0 未变化 / 128 道路 / 255 建筑
                classes = np.zeros_like(array, dtype=np.uint8)
                classes[array >= 64] = 1
                classes[array >= 192] = 2
                array = classes.astype(np.float32)[None]
            else:
                array = (array > 127).astype(np.float32)[None]
        else:
            array = torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)
        return torch.from_numpy(array) if is_mask else array

    def _augment(self, image1, image2, mask):
        """对 (T1, T2, Mask) 施加同步的几何增强 + 各自独立的光度抖动。

        遥感影像没有固定朝向，翻转与 90° 旋转都是严格保标签的变换；
        缩放裁剪提供尺度扰动，缓解模型对固定尺度的过拟合；
        两个时相分别做亮度/对比度抖动，模拟真实的光照与季节差异。
        """
        # --- 几何：翻转 ---
        if random.random() < 0.5:
            image1, image2, mask = (
                image1.flip(-1),
                image2.flip(-1),
                mask.flip(-1),
            )
        if random.random() < 0.5:
            image1, image2, mask = (
                image1.flip(-2),
                image2.flip(-2),
                mask.flip(-2),
            )
        # --- 几何：90° 旋转 ---
        k = random.randint(0, 3)
        if k:
            image1 = torch.rot90(image1, k, dims=(-2, -1))
            image2 = torch.rot90(image2, k, dims=(-2, -1))
            mask = torch.rot90(mask, k, dims=(-2, -1))

        # --- 几何：随机缩放裁剪 ---
        if random.random() < 0.5:
            size = self.image_size
            crop = max(8, int(round(size * random.uniform(0.7, 1.0))))
            top = random.randint(0, size - crop)
            left = random.randint(0, size - crop)
            window = (slice(None), slice(top, top + crop), slice(left, left + crop))
            image1 = F.interpolate(
                image1[window].unsqueeze(0), size=(size, size),
                mode="bilinear", align_corners=False,
            )[0]
            image2 = F.interpolate(
                image2[window].unsqueeze(0), size=(size, size),
                mode="bilinear", align_corners=False,
            )[0]
            # mask 是类别索引，必须用最近邻，避免插值产生非法类别
            mask = F.interpolate(
                mask[window].unsqueeze(0), size=(size, size), mode="nearest",
            )[0]

        # --- 光度：两时相独立抖动 ---
        for temporal in (image1, image2):
            temporal.mul_(random.uniform(0.85, 1.15)).add_(random.uniform(-0.08, 0.08))
        image1 = image1.clamp_(0.0, 1.0)
        image2 = image2.clamp_(0.0, 1.0)
        return image1, image2, mask

    def __getitem__(self, index):
        record = self.records[index]
        filename = record["filename"]
        captions = [s["raw"].strip() for s in record["sentences"]]
        caption_index = random.randrange(len(captions)) if self.training else 0
        caption = captions[caption_index]
        image1 = self._read_image("A", filename)
        image2 = self._read_image("B", filename)
        mask = self._read_image("label", filename, is_mask=True)
        if self.augment:
            image1, image2, mask = self._augment(image1, image2, mask)
        item = {
            "image1": image1,
            "image2": image2,
            "mask": mask,
            "sample_id": filename,
            "caption": caption,
            "references": captions,
        }
        if self.vocab is not None:
            item["caption_ids"] = torch.tensor(
                self.vocab.encode(caption, self.max_length), dtype=torch.long
            )
        return item


def collate_fn(batch):
    result = {
        key: [item[key] for item in batch]
        for key in ("sample_id", "caption", "references")
    }
    for key in ("image1", "image2", "mask"):
        result[key] = torch.stack([item[key] for item in batch])
    if "caption_ids" in batch[0]:
        max_len = max(len(item["caption_ids"]) for item in batch)
        padded = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, item in enumerate(batch):
            padded[i, : len(item["caption_ids"])] = item["caption_ids"]
        result["caption_ids"] = padded
    return result


def _worker_init(worker_id):
    """让每个 DataLoader 子进程拥有独立的 Python / NumPy 随机状态。

    PyTorch 默认只播种 torch 与 numpy，Python 内置 random 会沿用父进程状态，
    多进程时各 worker 的增强序列完全相同，削弱增强的多样性。
    """
    seed = (torch.initial_seed() + worker_id) % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def create_dataloader(
    root,
    split,
    vocab=None,
    batch_size=16,
    image_size=64,
    max_length=30,
    max_samples=None,
    seed=42,
    num_workers=0,
    mask_mode="binary",
    augment=False,
):
    dataset = ChangeDataset(
        root=root,
        split=split,
        vocab=vocab,
        image_size=image_size,
        max_length=max_length,
        max_samples=max_samples,
        seed=seed,
        training=split == "train",
        mask_mode=mask_mode,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        worker_init_fn=_worker_init if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )


def main():
    parser = argparse.ArgumentParser(description="检查 LEVIR-MCI Dataset 与 DataLoader")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=64)
    args = parser.parse_args()
    probe = ChangeDataset(args.data_root, args.split, image_size=args.image_size)
    vocab = Vocabulary.build(probe.records)
    loader = create_dataloader(
        args.data_root, args.split, vocab, args.batch_size, args.image_size
    )
    batch = next(iter(loader))
    print(f"samples={len(probe)}, vocab={len(vocab)}")
    print({k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})
    print("sample:", batch["sample_id"][0], batch["caption"][0])


if __name__ == "__main__":
    main()
