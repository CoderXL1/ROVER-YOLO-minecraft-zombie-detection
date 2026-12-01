"""Offline PyTorch port of Darknet YOLOv3-tiny for two Minecraft classes.

The convolution channels, pooling, routes, upsample, and two three-anchor heads
match pjreddie/darknet cfg/yolov3-tiny.cfg. Dataset-specific differences are
21 output channels, rectangular input, training-set fitted anchors, a smoothed
box loss and focal objectness, AdamW, and image augmentation. No pretrained
weights or test data are used by the training path.
"""
import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.ops import batched_nms, box_convert, box_iou

from training_data import NAMES, GameFrames, collate, image_tensor

CANONICAL_ANCHORS = ((10, 14), (23, 27), (37, 58), (81, 82), (135, 169), (344, 319))
CFG_SOURCE = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg"


def darknet_conv(inputs, outputs, kernel):
    return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(outputs), nn.LeakyReLU(.1, inplace=True))


class TinyYOLOv3(nn.Module):
    """Darknet yolov3-tiny.cfg, with 2 instead of 80 output classes."""
    def __init__(self, size=384):
        super().__init__()
        if size < 96 or size % 32:
            raise ValueError("imgsz must be a multiple of 32 and >=96")
        self.size = size
        self.height = round(size * 2 / 3 / 32) * 32
        stem = []
        previous = 3
        for channels in (16, 32, 64, 128):
            stem.extend([darknet_conv(previous, channels, 3), nn.MaxPool2d(2, 2)])
            previous = channels
        stem.append(darknet_conv(128, 256, 3))
        self.stem = nn.Sequential(*stem)
        # For size=2, stride=1 Darknet pads the bottom/right borders, preserving
        # the grid. -inf preserves the maximum even when all valid values < 0.
        self.backbone = nn.Sequential(nn.MaxPool2d(2, 2), darknet_conv(256, 512, 3),
                                      nn.ConstantPad2d((0, 1, 0, 1), -float("inf")),
                                      nn.MaxPool2d(2, 1), darknet_conv(512, 1024, 3),
                                      darknet_conv(1024, 256, 1))
        output_channels = 3 * (5 + len(NAMES))
        self.coarse = nn.Sequential(darknet_conv(256, 512, 3), nn.Conv2d(512, output_channels, 1))
        self.route = darknet_conv(256, 128, 1)
        self.fine = nn.Sequential(darknet_conv(128 + 256, 256, 3),
                                  nn.Conv2d(256, output_channels, 1))
        self.register_buffer("anchors", torch.tensor(CANONICAL_ANCHORS, dtype=torch.float32))
        with torch.no_grad():
            for head in (self.coarse, self.fine):
                head[-1].bias.view(3, -1)[:, 4] = -4.0

    def forward(self, images):
        skip = self.stem(images)
        route = self.backbone(skip)
        top = self.coarse(route)
        up = F.interpolate(self.route(route), scale_factor=2, mode="nearest")
        bottom = self.fine(torch.cat([up, skip], dim=1))
        heads = []
        for features in (top, bottom):
            b, _, h, w = features.shape
            heads.append(features.reshape(b, 3, 5 + len(NAMES), h, w).permute(0, 1, 3, 4, 2))
        return heads


def shape_iou(sizes, anchors):
    intersection = torch.minimum(sizes[:, None, :], anchors[None, :, :]).prod(-1)
    union = sizes.prod(-1)[:, None] + anchors.prod(-1)[None, :] - intersection
    return intersection / union.clamp_min(1e-9)


def fit_anchors(dataset, model):
    """Six medians of WH-IoU clusters of ORIGINAL train boxes, in model pixels."""
    wh = torch.cat([rows[:, 3:5] for _, rows in dataset.items])
    wh = wh * wh.new_tensor([model.size, model.height])
    if len(wh.unique(dim=0)) < 6:
        return torch.tensor(CANONICAL_ANCHORS, dtype=torch.float32)
    ordered = wh[wh.prod(1).argsort()]
    centers = ordered[torch.linspace(0, len(ordered)-1, 6).round().long()].clone()
    for _ in range(50):
        similarity = shape_iou(wh, centers)
        cluster = similarity.argmax(1)
        updated = centers.clone()
        for k in range(6):
            group = wh[cluster == k]
            if len(group):
                updated[k] = group.median(0).values
            else:
                updated[k] = wh[similarity.max(1).values.argmin()]
        if torch.equal(centers, updated):
            break
        centers = updated
    return centers[centers.prod(1).argsort()].clamp_min(1.0)

def head_boxes(raw, anchors, canvas):
    _, _, gh, gw, _ = raw.shape
    y, x = torch.meshgrid(torch.arange(gh, device=raw.device),
                          torch.arange(gw, device=raw.device), indexing="ij")
    cell = torch.stack([x, y], dim=-1)
    centers = (cell + raw[..., :2].sigmoid()) / raw.new_tensor([gw, gh])
    sizes = raw[..., 2:4].clamp(-6, 6).exp() * (anchors / canvas)[None, :, None, None, :]
    return box_convert(torch.cat([centers, sizes], dim=-1), "cxcywh", "xyxy")


def detection_loss(model, heads, targets):
    # Assign a target to its best shape anchor (coarse uses 3:6, fine uses 0:3).
    # If multiple centers collide, try the next available anchor; tiny instances
    # still retain supervision even when standing close to another instance.
    canvas = heads[0].new_tensor([model.size, model.height])
    assigned = [torch.zeros_like(head[..., 4], dtype=torch.bool) for head in heads]
    target_coords = [torch.zeros_like(head[..., :4]) for head in heads]
    target_cls = [torch.zeros_like(head[..., 5:]) for head in heads]
    npositives = 0
    for b, rows in enumerate(targets):
        if not len(rows):
            continue
        rows = rows.to(canvas.device)
        ranking = shape_iou(rows[:, 3:5] * canvas, model.anchors).argsort(dim=1, descending=True)
        for target, priors in zip(rows, ranking.tolist()):
            cls, cx, cy, w, h = target.tolist()
            for k in priors:
                level = 0 if k >= 3 else 1
                gh, gw = heads[level].shape[2:4]
                ix, iy = min(gw-1, int(cx*gw)), min(gh-1, int(cy*gh))
                key = b, k % 3, iy, ix
                if assigned[level][key]:
                    continue
                assigned[level][key] = True
                target_coords[level][key][:2] = canvas.new_tensor([cx*gw-ix, cy*gh-iy])
                target_coords[level][key][2:] = (canvas.new_tensor([w,h])*canvas/model.anchors[k]).log()
                target_cls[level][key][int(cls)] = 1
                npositives += 1
                break
    loss = canvas.new_zeros(())
    for level, (raw, mask, priors) in enumerate(zip(heads, assigned,
                                                    [model.anchors[3:], model.anchors[:3]])):
        with torch.no_grad():
            boxes = head_boxes(raw.detach(), priors, canvas)
            ignore = torch.zeros_like(mask)
            for b, rows in enumerate(targets):
                if len(rows):
                    truth = box_convert(rows[:, 1:].to(canvas.device), "cxcywh", "xyxy")
                    overlap = box_iou(boxes[b].reshape(-1, 4), truth).amax(-1)
                    ignore[b] = (overlap > .7).reshape_as(mask[b])
        obj = raw[..., 4]
        bce = F.binary_cross_entropy_with_logits(obj, mask.float(), reduction="none")
        focal = torch.where(mask, 1-obj.sigmoid(), obj.sigmoid()).square()
        loss = loss + (bce*focal*(mask | ~ignore)).sum()
        if mask.any():
            positives = raw[mask]
            coords = torch.cat([positives[:, :2].sigmoid(), positives[:, 2:4]], dim=1)
            loss = loss + 3*F.smooth_l1_loss(coords, target_coords[level][mask], reduction="sum")
            loss = loss + F.binary_cross_entropy_with_logits(positives[:, 5:],
                                                              target_cls[level][mask], reduction="sum")
    return loss / max(npositives, len(targets))


def decode(model, heads, conf=.01, iou=.5):
    canvas = heads[0].new_tensor([model.size, model.height])
    box_parts, score_parts, cls_parts = [], [], []
    for raw, anchors in zip(heads, (model.anchors[3:], model.anchors[:3])):
        boxes = head_boxes(raw, anchors, canvas).clamp(0, 1)
        cls_p, classes = raw[..., 5:].sigmoid().max(-1)
        box_parts.append(boxes.flatten(1, 3))
        score_parts.append((raw[..., 4].sigmoid() * cls_p).flatten(1))
        cls_parts.append(classes.flatten(1))
    result = []
    for boxes, scores, classes in zip(torch.cat(box_parts, dim=1), torch.cat(score_parts, dim=1),
                                       torch.cat(cls_parts, dim=1)):
        valid = scores >= conf
        boxes, scores, classes = boxes[valid].cpu(), scores[valid].cpu(), classes[valid].cpu()
        keep = batched_nms(boxes, scores, classes, iou)[:300]
        result.append(torch.cat([boxes[keep], scores[keep, None], classes[keep, None]], dim=-1))
    return result

def load_model(weights, device="cpu"):
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    if saved.get("format") != "darknet-yolov3-tiny/v1":
        raise ValueError("Unsupported checkpoint format")
    model = TinyYOLOv3(saved["imgsz"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def predict_bgr(model, image_bgr, conf=.01, iou=.5):
    """Return (class_id, confidence, x1, y1, x2, y2) in source pixel coordinates."""
    height, width = image_bgr.shape[:2]
    image = Image.fromarray(np.ascontiguousarray(image_bgr[..., ::-1]))
    image.thumbnail((model.size * 2, model.height * 2), Image.Resampling.BILINEAR)
    tensor = image_tensor(image, model.size, model.height).unsqueeze(0)
    boxes = decode(model, model(tensor.to(next(model.parameters()).device)), conf, iou)[0]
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
        losses.append(float(detection_loss(model, raw, targets)) * len(images))
        for prediction, labels in zip(decode(model, raw, .001, .5), targets):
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
    model = TinyYOLOv3(args.imgsz).to(args.device)
    loaders = {}
    for split in ("train", "val"):
        dataset = GameFrames(args.data, split, model, paste=args.paste)
        sampler = dataset.sampler() if split == "train" else None
        loaders[split] = DataLoader(dataset, args.batch, sampler=sampler, collate_fn=collate)
    model.anchors.copy_(fit_anchors(loaders["train"].dataset, model))
    print("Train-fitted anchors:", model.anchors.tolist(), flush=True)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    def lr_factor(epoch):
        if epoch < 3:
            return (epoch + 1) / 3
        progress = (epoch - 3) / max(1, args.epochs - 4)
        return .08 + .92 * (1 + math.cos(math.pi * progress)) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lr_factor)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best = (-1, -float("inf"))
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "val_loss", "val_map50", "lr"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            lr = optim.param_groups[0]["lr"]
            for images, targets in loaders["train"]:
                optim.zero_grad(set_to_none=True)
                loss = detection_loss(model, model(images.to(args.device)), targets)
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
            checkpoint = {"format": "darknet-yolov3-tiny/v1", "imgsz": args.imgsz,
                          "classes": list(NAMES), "source": CFG_SOURCE, "anchors": model.anchors.tolist(),
                          "epoch": epoch, "val_map50": ap,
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
    parser.add_argument("--lr", type=float, default=.0014)
    parser.add_argument("--paste", action="store_true",
                        help="Paste training targets onto sampled negative training images")
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    if min(options.epochs, options.batch, options.threads) <= 0:
        parser.error("epochs, batch and threads must be positive")
    train(options)
