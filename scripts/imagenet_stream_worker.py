#!/usr/bin/env python3
"""
scripts/imagenet_stream_worker.py — High-Throughput Streaming ImageNet-1k Data Worker for LiTorch

Reads Hugging Face ImageNet-1k Parquet shards (~/Data/imagenet-1k/data/{train,validation,test}-*.parquet)
OR standard ImageFolder directories ({root}/{train,val}/<class>/*.JPEG), decodes & augments images in
parallel across worker threads with an async prefetch queue, and streams compact raw binary batches
directly to stdout for zero-overhead C++ torch::Tensor ingestion in LiTorch (`lib/nnlib/data_imagenet.scm`).

Binary frame protocol (little-endian):
  Header (20 bytes):
    magic  : 4 bytes  b"INB1"
    B      : uint32   batch size (0 = clean EOF sentinel)
    C      : uint32   channels (3)
    H      : uint32   height
    W      : uint32   width
  Payload (when B > 0):
    labels : int64[B]           (B * 8 bytes)
    pixels : uint8[B, C, H, W]  (B * C * H * W bytes, RGB 0..255)
"""

import argparse
import glob
import io
import math
import os
import queue
import random
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageEnhance

MAGIC = b"INB1"


def random_resized_crop(img: Image.Image, size: int, rng: random.Random,
                        scale=(0.08, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0)) -> Image.Image:
    w, h = img.size
    area = w * h
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * rng.uniform(scale[0], scale[1])
        aspect = math.exp(rng.uniform(log_ratio[0], log_ratio[1]))
        tw = int(round(math.sqrt(target_area * aspect)))
        th = int(round(math.sqrt(target_area / aspect)))
        if 0 < tw <= w and 0 < th <= h:
            x0 = rng.randint(0, w - tw)
            y0 = rng.randint(0, h - th)
            return img.crop((x0, y0, x0 + tw, y0 + th)).resize((size, size), Image.BILINEAR)
    # Fallback: center crop to square
    in_ratio = w / float(h)
    if in_ratio < ratio[0]:
        tw = w
        th = int(round(tw / ratio[0]))
    elif in_ratio > ratio[1]:
        th = h
        tw = int(round(th * ratio[1]))
    else:
        tw, th = w, h
    x0 = (w - tw) // 2
    y0 = (h - th) // 2
    return img.crop((x0, y0, x0 + tw, y0 + th)).resize((size, size), Image.BILINEAR)


def eval_resize_center_crop(img: Image.Image, size: int, resize_size: int) -> Image.Image:
    w, h = img.size
    if w <= h:
        nw = resize_size
        nh = max(size, int(round(h * (resize_size / float(w)))))
    else:
        nh = resize_size
        nw = max(size, int(round(w * (resize_size / float(h)))))
    img = img.resize((nw, nh), Image.BILINEAR)
    x0 = (nw - size) // 2
    y0 = (nh - size) // 2
    return img.crop((x0, y0, x0 + size, y0 + size))


def decode_and_transform(item, image_size: int, resize_size: int, augment: bool,
                         color_jitter: float, seed: int):
    raw_or_path, label = item
    if isinstance(raw_or_path, (bytes, bytearray, memoryview)):
        img = Image.open(io.BytesIO(raw_or_path))
    else:
        img = Image.open(raw_or_path)
    if img.mode != "RGB":
        img = img.convert("RGB")

    if augment:
        rng = random.Random(seed)
        img = random_resized_crop(img, image_size, rng)
        if rng.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if color_jitter > 0.0:
            cj = color_jitter
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(1.0 - cj, 1.0 + cj))
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(1.0 - cj, 1.0 + cj))
            img = ImageEnhance.Color(img).enhance(rng.uniform(1.0 - cj, 1.0 + cj))
    else:
        img = eval_resize_center_crop(img, image_size, resize_size)

    arr = np.asarray(img, dtype=np.uint8)  # [H, W, 3]
    chw = np.transpose(arr, (2, 0, 1))     # [3, H, W]
    return chw, int(label)


def iter_parquet_samples(root: str, split: str, shuffle: bool, seed: int,
                         max_shards: int, num_classes: int, max_samples: int):
    import pyarrow.parquet as pq

    split_prefix = "validation" if split in ("val", "validation") else split
    pattern = os.path.join(root, "data", f"{split_prefix}-*.parquet")
    shards = sorted(glob.glob(pattern))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found matching {pattern}")

    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(shards)
    if max_shards > 0:
        shards = shards[:max_shards]

    yielded = 0
    buf = []
    if shuffle:
        buf_cap = min(2048, max(max_samples, 64)) if max_samples > 0 else 2048
    else:
        buf_cap = 1

    for shard_path in shards:
        pf = pq.ParquetFile(shard_path)
        rg_indices = list(range(pf.num_row_groups))
        if shuffle:
            rng.shuffle(rg_indices)
        for rg in rg_indices:
            # Fast-path label filter: inspect only tiny label column before reading JPEG bytes!
            if num_classes > 0:
                lbls_only = pf.read_row_group(rg, columns=["label"])["label"].to_numpy()
                keep = np.flatnonzero((lbls_only >= 0) & (lbls_only < num_classes))
                if len(keep) == 0:
                    continue
            table = pf.read_row_group(rg, columns=["image", "label"])
            imgs_col = table["image"]
            lbls_col = table["label"].to_pylist()
            bytes_arr = imgs_col.combine_chunks().field("bytes")
            if num_classes > 0:
                indices = [int(i) for i in keep]
            else:
                indices = list(range(len(lbls_col)))
            if shuffle:
                rng.shuffle(indices)
            for idx in indices:
                lbl = int(lbls_col[idx])
                raw = bytes_arr[idx].as_py()
                if raw is None:
                    continue
                if shuffle:
                    buf.append((raw, lbl))
                    if len(buf) >= buf_cap:
                        pick = rng.randrange(len(buf))
                        item = buf[pick]
                        buf[pick] = buf[-1]
                        buf.pop()
                        yield item
                        yielded += 1
                        if max_samples > 0 and yielded >= max_samples:
                            return
                else:
                    yield (raw, lbl)
                    yielded += 1
                    if max_samples > 0 and yielded >= max_samples:
                        return
    if shuffle and buf:
        rng.shuffle(buf)
        for item in buf:
            yield item
            yielded += 1
            if max_samples > 0 and yielded >= max_samples:
                return


def iter_imagefolder_samples(root: str, split: str, shuffle: bool, seed: int,
                             num_classes: int, max_samples: int):
    sub = "val" if split in ("val", "validation") else split
    split_dir = os.path.join(root, sub)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"ImageFolder split dir not found: {split_dir}")
    class_dirs = sorted([d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d))])
    if num_classes > 0:
        class_dirs = class_dirs[:num_classes]
    items = []
    for cid, cname in enumerate(class_dirs):
        cdir = os.path.join(split_dir, cname)
        for fn in sorted(os.listdir(cdir)):
            low = fn.lower()
            if low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                items.append((os.path.join(cdir, fn), cid))
    if shuffle:
        random.Random(seed).shuffle(items)
    if max_samples > 0:
        items = items[:max_samples]
    for it in items:
        yield it


def write_batch(out, batch_imgs: np.ndarray, batch_lbls: np.ndarray):
    B, C, H, W = batch_imgs.shape
    out.write(struct.pack("<4sIIII", MAGIC, B, C, H, W))
    out.write(batch_lbls.tobytes())
    out.write(batch_imgs.tobytes())
    out.flush()


def main():
    p = argparse.ArgumentParser(description="Streaming ImageNet-1k worker for LiTorch")
    p.add_argument("--root", default=os.path.expanduser("~/Data/imagenet-1k"))
    p.add_argument("--split", default="validation", choices=["train", "val", "validation", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--resize-size", type=int, default=0)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--color-jitter", type=float, default=0.0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--drop-last", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--max-shards", type=int, default=0)
    p.add_argument("--num-classes", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--prefetch", type=int, default=4)
    args = p.parse_args()

    root = os.path.expanduser(args.root)
    resize_size = args.resize_size if args.resize_size > 0 else max(args.image_size, int(round(args.image_size * 256.0 / 224.0)))
    use_parquet = os.path.isdir(os.path.join(root, "data")) and bool(glob.glob(os.path.join(root, "data", "*.parquet")))

    q = queue.Queue(maxsize=max(1, args.prefetch))
    stop_evt = threading.Event()
    err_holder = []

    def producer():
        try:
            if use_parquet:
                sample_iter = iter_parquet_samples(
                    root, args.split, args.shuffle, args.seed,
                    args.max_shards, args.num_classes, args.max_samples
                )
            else:
                sample_iter = iter_imagefolder_samples(
                    root, args.split, args.shuffle, args.seed,
                    args.num_classes, args.max_samples
                )

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                batch_raw = []
                sample_idx = 0

                def dispatch(raw_list, base_idx):
                    futs = [
                        pool.submit(
                            decode_and_transform, item, args.image_size, resize_size,
                            args.augment, args.color_jitter, args.seed * 1000003 + base_idx + i
                        )
                        for i, item in enumerate(raw_list)
                    ]
                    B = len(futs)
                    imgs = np.empty((B, 3, args.image_size, args.image_size), dtype=np.uint8)
                    lbls = np.empty((B,), dtype=np.int64)
                    for i, fut in enumerate(futs):
                        chw, lbl = fut.result()
                        imgs[i] = chw
                        lbls[i] = lbl
                    return imgs, lbls

                for item in sample_iter:
                    if stop_evt.is_set():
                        return
                    batch_raw.append(item)
                    if len(batch_raw) == args.batch_size:
                        b = dispatch(batch_raw, sample_idx)
                        sample_idx += len(batch_raw)
                        batch_raw = []
                        while not stop_evt.is_set():
                            try:
                                q.put(b, timeout=0.1)
                                break
                            except queue.Full:
                                continue

                if batch_raw and (not args.drop_last) and (not stop_evt.is_set()):
                    b = dispatch(batch_raw, sample_idx)
                    while not stop_evt.is_set():
                        try:
                            q.put(b, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except Exception as e:
            err_holder.append(e)
        finally:
            q.put(None)

    t = threading.Thread(target=producer, daemon=True)
    t.start()

    out = sys.stdout.buffer
    try:
        while True:
            item = q.get()
            if item is None:
                break
            imgs, lbls = item
            write_batch(out, imgs, lbls)
        if err_holder:
            sys.stderr.write(f"imagenet_stream_worker error: {err_holder[0]}\n")
            sys.exit(1)
        # Clean EOF frame (B = 0)
        out.write(struct.pack("<4sIIII", MAGIC, 0, 3, args.image_size, args.image_size))
        out.flush()
    except BrokenPipeError:
        stop_evt.set()
        os._exit(0)
    finally:
        stop_evt.set()
        t.join(timeout=2.0)


if __name__ == "__main__":
    main()
