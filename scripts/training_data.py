"""Shared training-only augmentation, split loading, and image transforms."""
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.ops import box_convert

NAMES = ("zombie", "zombie_villager")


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
