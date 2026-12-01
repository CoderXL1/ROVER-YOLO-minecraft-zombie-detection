"""An offline two-class, single-shot YOLOv1-style grid detector.

This teaching variant has one anchor-free predictor per stride-eight cell and a
small multi-scale convolutional backbone. It uses focal objectness, cross-entropy
for the class, and Smooth L1 for cell offsets and log sizes in grid units.
Images are resized to a fixed 3:2 canvas. Box conversion uses the same scaling
in both directions. Model initialization and training do not access the network.
"""
import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.ops import batched_nms, box_convert, box_iou

NAMES = ("zombie", "zombie_villager")
STRIDE = 8


def conv_block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(inplace=True),
    )


class GridYOLO(nn.Module):
    def __init__(self, size=384):
        super().__init__()
        if size < 96 or size % 32:
            raise ValueError("imgsz must be a multiple of 32 and at least 96")
        self.size = size
        self.height = round(size * 2 / 3 / 32) * 32
        self.stem = nn.Sequential(conv_block(3, 12, 2), conv_block(12, 20, 2),
                                  conv_block(20, 32, 2), conv_block(32, 32))
        self.stage4 = nn.Sequential(conv_block(32, 48, 2), conv_block(48, 48))
        self.stage5 = nn.Sequential(conv_block(48, 64, 2), conv_block(64, 64))
        self.head = nn.Sequential(conv_block(32 + 48 + 64, 48), conv_block(48, 40),
                                  nn.Conv2d(40, 5 + len(NAMES), 1))
        with torch.no_grad():
            self.head[-1].bias[4] = -4.0

    def forward(self, images):
        fine = self.stem(images)
        middle = self.stage4(fine)
        coarse = self.stage5(middle)
        grid = fine.shape[-2:]
        fused = torch.cat([fine, F.interpolate(middle, size=grid, mode="nearest"),
                           F.interpolate(coarse, size=grid, mode="nearest")], dim=1)
        return self.head(fused).permute(0, 2, 3, 1).contiguous()


def read_targets(label_path):
    rows = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, width, height = map(float, line.split())
        if cls not in (0, 1) or not (0 <= cx <= 1 and 0 <= cy <= 1
                                     and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"Invalid target in {label_path}: {line}")
        rows.append([cls, cx, cy, width, height])
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)


def zoom_image(image, targets):
    """Sample a crop, sometimes centered near one annotated object."""
    width, height = image.size
    factor = random.uniform(.50, .96)
    crop_w, crop_h = max(1, int(width * factor)), max(1, int(height * factor))
    if len(targets) and random.random() < .65:
        row = targets[random.randrange(len(targets))]
        left = int(float(row[1]) * width - random.uniform(.25, .75) * crop_w)
        top = int(float(row[2]) * height - random.uniform(.25, .75) * crop_h)
        left = max(0, min(left, width - crop_w))
        top = max(0, min(top, height - crop_h))
    else:
        left = random.randint(0, width - crop_w)
        top = random.randint(0, height - crop_h)
    image = image.crop((left, top, left + crop_w, top + crop_h))
    if len(targets):
        boxes = box_convert(targets[:, 1:], "cxcywh", "xyxy")
        boxes = boxes * boxes.new_tensor([width, height, width, height])
        boxes -= boxes.new_tensor([left, top, left, top])
        boxes[:, 0::2].clamp_(0, crop_w)
        boxes[:, 1::2].clamp_(0, crop_h)
        present = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
        targets = targets[present].clone()
        boxes = boxes[present] / boxes.new_tensor([crop_w, crop_h, crop_w, crop_h])
        targets[:, 1:] = box_convert(boxes, "xyxy", "cxcywh")
    return image, targets


# A fixed tone curve helps reveal details in the night recordings. All splits
# and the deployment API use it. Training adds small lighting perturbations.
TONE = [round(255 * (i / 255) ** .70) for i in range(256)] * 3


def image_tensor(image, width, height):
    image = image.resize((width, height), Image.Resampling.BILINEAR).point(TONE)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div_(255)


def donor_crops(items):
    """Collect isolated, sufficiently large boxes from labeled training frames."""
    import cv2  # Only needed by the optional augmentation.
    cv2.setRNGSeed(42)
    by_class = [[] for _ in NAMES]
    for image, targets in items:
        width, height = image.size
        boxes = box_convert(targets[:, 1:], "cxcywh", "xyxy")
        boxes = boxes * boxes.new_tensor([width, height, width, height])
        for j, box in enumerate(boxes):
            left, top, right, bottom = box.round().int().tolist()
            if (right - left < 8 or bottom - top < 14 or left < .03 * width or
                    top < .05 * height or right > .97 * width or bottom > .85 * height):
                continue
            # Reject a donor if its rectangle contains even a piece of another
            # labeled target. Otherwise the paste could produce a missing label.
            overlap_w = (boxes[:, 2].minimum(box[2]) - boxes[:, 0].maximum(box[0])).clamp_min(0)
            overlap_h = (boxes[:, 3].minimum(box[3]) - boxes[:, 1].maximum(box[1])).clamp_min(0)
            if int((overlap_w * overlap_h > 0).sum()) != 1:
                continue
            # Use known outside-box background to estimate a foreground mask.
            # Cache only masks that agree closely with the annotated extent.
            pad = max(4, round(.22 * max(right-left, bottom-top)))
            area = (max(0, left-pad), max(0, top-pad), min(width, right+pad), min(height, bottom+pad))
            rgb = np.array(image.crop(area))
            x, y = left-area[0], top-area[1]
            w, h = right-left, bottom-top
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            cv2.grabCut(rgb, mask, (x, y, w, h), np.zeros((1, 65), np.float64),
                        np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_RECT)
            inside = (mask[y:y+h, x:x+w] & 1) * 255
            alpha = Image.fromarray(inside)
            bounds = alpha.getbbox()
            if bounds is None or not .30 <= (inside > 0).mean() <= .96:
                continue
            l, t, r, b = bounds
            if (r-l)/w < .83 or (b-t)/h < .88:
                continue
            tile = image.crop((left, top, right, bottom))
            tile.putalpha(alpha)
            by_class[int(targets[j, 0])].append(tile.crop(bounds))
    return by_class


def paste_objects(image, donors):
    """Place 1–3 labeled crops on a confirmed negative frame, returning fresh boxes."""
    classes = [index for index, group in enumerate(donors) if group]
    output = image.copy()
    width, height = output.size
    placed, labels = [], []
    for _ in range(random.randint(1, 3) if classes else 0):
        cls = random.choice(classes)
        source = random.choice(donors[cls])
        scale = min(random.uniform(.70, 1.45), .23 * width / source.width,
                    .34 * height / source.height)
        w, h = max(4, round(source.width * scale)), max(8, round(source.height * scale))
        for attempt in range(10):
            # Restrict placement to the world view, away from the hotbar,
            # subtitles and minimap. Keep the feet near likely ground.
            x = random.randint(round(.12 * width), round(.78 * width) - w)
            y = random.randint(round(.46 * height), round(.74 * height)) - h
            if all(x + w <= l or r <= x or y + h <= t or b <= y for l, t, r, b in placed):
                break
        else:
            continue
        tile = source.resize((w, h), Image.Resampling.BILINEAR)
        background = output.crop((x, y, x + w, y + h))
        mask = tile.getchannel("A")
        luminance = np.asarray(tile.convert("L"))
        foreground = luminance[np.asarray(mask) > 127]
        if foreground.size == 0:
            continue
        gain = (np.asarray(background.convert("L")).mean() + 20) / (foreground.mean() + 20)
        tile = ImageEnhance.Brightness(tile.convert("RGB")).enhance(float(np.clip(gain, .70, 1.25)))
        output.paste(tile, (x, y), mask.filter(ImageFilter.GaussianBlur(.45)))
        placed.append((x, y, x + w, y + h))
        labels.append([cls, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height])
    return output, torch.tensor(labels, dtype=torch.float32).reshape(-1, 5)


class GameFrames(Dataset):
    def __init__(self, root, split, model, paste=False):
        self.width, self.height = model.size, model.height
        self.augment = split == "train"
        self.items = []
        image_dir = Path(root) / "images" / split
        label_dir = Path(root) / "labels" / split
        for path in sorted(image_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((self.width * 2, self.height * 2), Image.Resampling.BILINEAR)
            targets = read_targets(label_dir / (path.stem + ".txt"))
            self.items.append((image, targets))
        if not self.items:
            raise ValueError(f"No images found in {image_dir}")
        self.donors = donor_crops(self.items) if self.augment and paste else None

    def sampler(self):
        # Allocate 40% of draws to frames with a villager zombie, 40% to
        # normal-zombie-only frames, and 20% to verified negatives.
        groups = []
        for _, labels in self.items:
            if (labels[:, 0] == 1).any():
                groups.append(1)
            elif len(labels):
                groups.append(0)
            else:
                groups.append(2)
        counts = np.bincount(groups, minlength=3)
        fractions = (.4, .4, .2)
        weights = [fractions[group] / counts[group] for group in groups]
        return WeightedRandomSampler(weights, len(weights), replacement=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, targets = self.items[index]
        if self.augment:
            if self.donors is not None and not len(targets) and random.random() < .75:
                image, targets = paste_objects(image, self.donors)
            if random.random() < .65:
                image, targets = zoom_image(image, targets)
            if random.random() < .5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                targets = targets.clone()
                targets[:, 1] = 1 - targets[:, 1]
            image = ImageEnhance.Brightness(image).enhance(random.uniform(.78, 1.32))
            image = ImageEnhance.Color(image).enhance(random.uniform(.85, 1.15))
        return image_tensor(image, self.width, self.height), targets


def collate(items):
    images, targets = zip(*items)
    return torch.stack(images), targets


def detection_loss(pred, targets):
    batch, gh, gw, _ = pred.shape
    positive = torch.zeros((batch, gh, gw), device=pred.device, dtype=torch.bool)
    coords = torch.zeros_like(pred[..., :4])
    classes = torch.zeros_like(positive, dtype=torch.long)
    for i, labels in enumerate(targets):
        # If two centers occupy exactly one cell, train on the larger instance.
        # The prediction head can emit only one box per cell.
        rows = sorted(labels.tolist(), key=lambda row: row[3] * row[4])
        for cls, cx, cy, w, h in rows:
            px, py = cx * gw, cy * gh
            x, y = min(int(px), gw - 1), min(int(py), gh - 1)
            positive[i, y, x] = True
            classes[i, y, x] = int(cls)
            coords[i, y, x] = coords.new_tensor(
                [px - x, py - y, math.log(max(w * gw, 1e-5)), math.log(max(h * gh, 1e-5))]
            )
    obj = pred[..., 4]
    confidence = obj.sigmoid()
    bce = F.binary_cross_entropy_with_logits(obj, positive.float(), reduction="none")
    focal = torch.where(positive, 1 - confidence, confidence).square()
    obj_loss = (bce * focal).sum() / max(int(positive.sum()), batch)
    if not positive.any():
        return obj_loss
    raw = pred[positive]
    predicted_coords = torch.cat([raw[:, :2].sigmoid(), raw[:, 2:4]], dim=1)
    # Sum over four coordinates, then average over the assigned targets.
    box_loss = F.smooth_l1_loss(predicted_coords, coords[positive], reduction="sum") / len(raw)
    return obj_loss + 3 * box_loss + F.cross_entropy(raw[:, 5:], classes[positive])


def decode(pred, conf=.01, iou=.5):
    """Per image, return CPU tensor [x1,y1,x2,y2,score,class] in normalized space."""
    result = []
    gh, gw = pred.shape[1:3]
    y, x = torch.meshgrid(torch.arange(gh, device=pred.device),
                          torch.arange(gw, device=pred.device), indexing="ij")
    cell = torch.stack([x, y], dim=-1)
    scale = pred.new_tensor([gw, gh])
    for raw in pred:
        probability, cls = raw[..., 5:].softmax(-1).max(-1)
        scores = probability * raw[..., 4].sigmoid()
        centers = (cell + raw[..., :2].sigmoid()) / scale
        sizes = raw[..., 2:4].clamp(-6, 6).exp() / scale
        boxes = box_convert(torch.cat([centers, sizes], dim=-1), "cxcywh", "xyxy").clamp(0, 1)
        valid = scores >= conf
        boxes, scores, cls = boxes[valid].cpu(), scores[valid].cpu(), cls[valid].cpu()
        chosen = batched_nms(boxes, scores, cls, iou)[:300]
        result.append(torch.cat([boxes[chosen], scores[chosen, None], cls[chosen, None]], dim=-1))
    return result


def load_model(weights, device="cpu"):
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    if saved.get("format") != "grid-yolo-v1-1box/v1":
        raise ValueError("Unsupported checkpoint format")
    model = GridYOLO(saved["imgsz"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def predict_bgr(model, image_bgr, conf=.01, iou=.5):
    """Return (class_id, confidence, x1, y1, x2, y2) in source pixel coordinates."""
    height, width = image_bgr.shape[:2]
    image = Image.fromarray(np.ascontiguousarray(image_bgr[..., ::-1]))
    tensor = image_tensor(image, model.size, model.height).unsqueeze(0)
    boxes = decode(model(tensor.to(next(model.parameters()).device)), conf, iou)[0]
    return [(int(cls), float(score), float(x1) * width, float(y1) * height,
             float(x2) * width, float(y2) * height) for x1, y1, x2, y2, score, cls in boxes]


@torch.inference_mode()
def validation(model, loader, device):
    model.eval()
    events = [[] for _ in NAMES]
    counts = [0] * len(NAMES)
    losses = []
    for images, targets in loader:
        raw = model(images.to(device))
        losses.append(float(detection_loss(raw, targets)) * len(images))
        for prediction, labels in zip(decode(raw, .001, .5), targets):
            for cls in range(len(NAMES)):
                truth = box_convert(labels[labels[:, 0] == cls, 1:], "cxcywh", "xyxy")
                counts[cls] += len(truth)
                candidates = prediction[prediction[:, 5] == cls]
                overlaps = box_iou(candidates[:, :4], truth)
                matched = set()
                for row, confidence in zip(overlaps.tolist(), candidates[:, 4].tolist()):
                    available = [j for j, value in enumerate(row) if j not in matched and value >= .5]
                    if available:
                        matched.add(max(available, key=row.__getitem__))
                    events[cls].append((confidence, int(bool(available))))
    aps = []
    for count, detections in zip(counts, events):
        if count == 0:
            continue
        detections.sort(key=lambda pair: pair[0], reverse=True)
        hits = np.cumsum([entry[1] for entry in detections])
        recall = hits / count
        precision = hits / np.arange(1, len(hits) + 1)
        aps.append(np.mean([precision[recall >= threshold].max(initial=0)
                            for threshold in np.linspace(0, 1, 101)]))
    return sum(losses) / len(loader.dataset), float(np.mean(aps)) if aps else 0.0


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = GridYOLO(args.imgsz).to(args.device)
    loaders = {}
    for split in ("train", "val"):
        dataset = GameFrames(args.data, split, model, paste=args.paste)
        sampler = dataset.sampler() if split == "train" else None
        loaders[split] = DataLoader(dataset, args.batch, sampler=sampler, collate_fn=collate)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs,
                                                          eta_min=args.lr * .08)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best = (-1, -float("inf"))
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_map50", "lr"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            lr = optim.param_groups[0]["lr"]
            for images, targets in loaders["train"]:
                optim.zero_grad(set_to_none=True)
                loss = detection_loss(model(images.to(args.device)), targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 8.)
                optim.step()
                total += float(loss.detach()) * len(images)
            val_loss, ap = validation(model, loaders["val"], args.device)
            schedule.step()
            train_loss = total / len(loaders["train"].dataset)
            writer.writerow([epoch, train_loss, val_loss, ap, lr])
            handle.flush()
            print(f"{epoch}/{args.epochs} train={train_loss:.3f} val={val_loss:.3f} "
                  f"val_mAP50={ap:.4f}", flush=True)
            checkpoint = {"format": "grid-yolo-v1-1box/v1", "imgsz": args.imgsz,
                          "classes": list(NAMES), "epoch": epoch, "val_map50": ap,
                          "state_dict": model.state_dict()}
            if (ap, -val_loss) > best:
                best = (ap, -val_loss)
                torch.save(checkpoint, output / "best.pt")
            if epoch == args.epochs:
                torch.save(checkpoint, output / "last.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=384)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0025)
    parser.add_argument("--paste", action="store_true",
                        help="Paste training targets onto sampled negative training images")
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    if min(options.epochs, options.batch, options.threads) <= 0:
        parser.error("epochs, batch and threads must be positive")
    train(options)
