import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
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
    ):
        self.root = Path(root)
        self.split = split
        self.image_size = int(image_size)
        self.max_length = int(max_length)
        self.vocab = vocab
        self.training = training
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
            array = (array > 127).astype(np.float32)[None]
        else:
            array = torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)
        return torch.from_numpy(array) if is_mask else array

    def __getitem__(self, index):
        record = self.records[index]
        filename = record["filename"]
        captions = [s["raw"].strip() for s in record["sentences"]]
        caption_index = random.randrange(len(captions)) if self.training else 0
        caption = captions[caption_index]
        item = {
            "image1": self._read_image("A", filename),
            "image2": self._read_image("B", filename),
            "mask": self._read_image("label", filename, is_mask=True),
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
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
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
