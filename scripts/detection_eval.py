"""Evaluate a two-class grid detector on video-grouped YOLO validation and test sets."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_names(root):
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        return [name for _, name in sorted((int(k), v) for k, v in names.items())]
    return list(names)


def read_truth(path, width, height):
    boxes = []
    for row in path.read_text().splitlines():
        cls, x, y, w, h = map(float, row.split())
        boxes.append((int(cls), (x - w/2)*width, (y - h/2)*height,
                      (x + w/2)*width, (y + h/2)*height))
    return boxes


def read_split(root, split, model, predict, score_floor, nms_iou):
    records = []
    folder = root / "images" / split
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError(f"Empty split: {folder}")
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        h, w = image.shape[:2]
        truth = read_truth(root / "labels" / split / f"{path.stem}.txt", w, h)
        detections = predict(model, image, conf=score_floor, iou=nms_iou)
        pred = [(int(c), float(s), float(x1), float(y1), float(x2), float(y2))
                for c, s, x1, y1, x2, y2 in detections]
        records.append((path, truth, sorted(pred, key=lambda b: -b[1])))
    return records


def iou(box, others):
    if len(others) == 0:
        return np.empty(0)
    a = np.asarray(box)
    b = np.asarray(others)
    overlap = np.maximum(np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2]), 0)
    intersection = overlap.prod(axis=1)
    area = np.maximum(a[2:] - a[:2], 0).prod()
    areas = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area + areas - intersection, 1e-12)


def matches(truth, pred, iou_threshold, class_aware=True):
    # pred is in descending confidence order. Each ground truth can match only once.
    assigned = set()
    pairs = []
    for p in pred:
        overlap = iou(p[2:], [g[1:] for g in truth])
        eligible = [j for j, g in enumerate(truth) if j not in assigned
                    and (not class_aware or g[0] == p[0]) and overlap[j] >= iou_threshold]
        match = max(eligible, key=lambda j: overlap[j], default=None)
        if match is not None:
            assigned.add(match)
        pairs.append(match)
    return pairs, assigned


def class_curve(records, cls, threshold):
    entries, total = [], 0
    for _, truth, pred in records:
        actual = [g for g in truth if g[0] == cls]
        detected = [p for p in pred if p[0] == cls][:100]
        total += len(actual)
        pairs, _ = matches(actual, detected, threshold)
        entries.extend((p[1], match is not None) for p, match in zip(detected, pairs))
    entries.sort(key=lambda item: -item[0])
    scores = np.array([score for score, _ in entries])
    tp = np.cumsum([int(success) for _, success in entries])
    precision = tp / np.arange(1, len(entries) + 1)
    recall = tp / max(total, 1)
    ap = None
    if total:
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
        ap = float(np.append(envelope, 0.0)[indices].mean())
    return total, scores, tp, recall, precision, ap


def pr_at(curve, confidence):
    total, scores, true_pos = curve[:3]
    count = int(np.count_nonzero(scores >= confidence))
    tp = int(true_pos[count-1]) if count else 0
    precision, recall = tp/max(count, 1), tp/max(total, 1)
    return {"ground_truth": int(total), "detections": count, "tp": tp,
            "fp": count-tp, "fn": total-tp, "precision": precision, "recall": recall,
            "f1": 2*precision*recall/max(precision+recall, 1e-12)}


def choose_threshold(curves, floor):
    valid = [c for c in curves if c[0]]
    if not valid:
        raise ValueError("Validation labels contain no target instances")
    candidates = sorted({floor, *(float(x) for curve in valid for x in curve[1])})
    return max(candidates, key=lambda v: (sum(pr_at(c, v)["f1"] for c in valid), v))


def summarize(records, names, threshold):
    by_class, curves = {}, []
    for cls, name in enumerate(names):
        curve = class_curve(records, cls, .5)
        curves.append(curve)
        aps = [curve[-1], *(class_curve(records, cls, k/100)[-1] for k in range(55, 96, 5))]
        row = pr_at(curve, threshold)
        row.update(ap50=aps[0], ap50_95=float(np.mean(aps)) if aps[0] is not None else None)
        by_class[name] = row
    valid = [v for v in by_class.values() if v["ground_truth"]]
    macro = {k: float(np.mean([v[k] for v in valid])) if valid else None
             for k in ("precision", "recall", "f1", "ap50", "ap50_95")}
    return {"images": len(records), "macro": macro, "classes": by_class}, curves


def confusion_and_errors(records, threshold, num_classes):
    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)
    errors = []
    for path, actual, detections in records:
        pred = [p for p in detections if p[1] >= threshold]
        pairs, assigned = matches(actual, pred, .5, class_aware=False)
        for p, j in zip(pred, pairs):
            matrix[actual[j][0] if j is not None else num_classes, p[0]] += 1
        for j, g in enumerate(actual):
            if j not in assigned:
                matrix[g[0], num_classes] += 1
        _, correct = matches(actual, pred, .5)
        errors.append({"image": path.name, "false_positives": len(pred)-len(correct),
                       "false_negatives": len(actual)-len(correct)})
    return matrix, errors


COLORS = [(248, 224, 68), (74, 178, 255)]  # BGR


def draw_box(image, cls, xyxy, label):
    h, w = image.shape[:2]
    x1, x2 = np.clip(np.rint([xyxy[0], xyxy[2]]).astype(int), 0, w-1)
    y1, y2 = np.clip(np.rint([xyxy[1], xyxy[3]]).astype(int), 0, h-1)
    color = COLORS[cls % len(COLORS)]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(label, font, .48, 1)
    tx = max(0, min(w-tw-5, x1))
    ty = max(th+base+3, y1-2)
    cv2.rectangle(image, (tx, ty-th-base-2), (tx+tw+4, ty+1), color, -1)
    cv2.putText(image, label, (tx+2, ty-base), font, .48, (15, 15, 15), 1, cv2.LINE_AA)


def panel(record, names, threshold):
    path, truth, pred = record
    original = cv2.imread(str(path))
    scale = min(1., 800 / original.shape[1])
    small = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    views = []
    for title, boxes in [("Ground truth", [(g[0], g[1:], names[g[0]]) for g in truth]),
                         ("Prediction", [(p[0], p[2:], f"{names[p[0]]} {p[1]:.2f}") for p in pred if p[1]>=threshold])]:
        framed = small.copy()
        for cls, box, label in boxes:
            draw_box(framed, cls, np.asarray(box)*scale, label)
        framed = cv2.copyMakeBorder(framed, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 28, 25))
        cv2.putText(framed, f"{title}   {path.stem}", (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
        views.append(framed)
    return np.hstack(views)


def save_plots(directory, names, confusion, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    display = names + ["background"]
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.imshow(confusion, cmap="Blues", vmin=0)
    for (r, c), count in np.ndenumerate(confusion):
        ax.text(c, r, str(count), ha="center", va="center",
                color="white" if count > confusion.max()*.55 else "black")
    ax.set(xticks=range(len(display)), yticks=range(len(display)), xticklabels=display,
           yticklabels=display, xlabel="Predicted", ylabel="Ground truth", title="Confusion matrix at IoU 0.50")
    fig.savefig(directory/"confusion_matrix.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for name, curve in zip(names, curves):
        if curve[0]:
            recall, prec = curve[3:5]
            env = np.maximum.accumulate(prec[::-1])[::-1]
            ax.step(np.r_[0, recall, 1], np.r_[env[0] if env.size else 0, env, 0],
                    where="pre", label=f"{name} (AP {curve[-1]:.3f})")
    ax.set(xlim=(0,1), ylim=(0,1.04), xlabel="Recall", ylabel="Interpolated precision", title="PR at IoU 0.50")
    if ax.lines:
        ax.legend()
    fig.savefig(directory/"pr_curve.png", dpi=140)
    plt.close(fig)


def evaluate(root, model, predict, out, floor=.01, nms=.5, confidence=None):
    names = load_names(root)
    val = read_split(root, "val", model, predict, floor, nms)
    curves = [class_curve(val, cls, .5) for cls in range(len(names))]
    source = "fixed" if confidence is not None else "validation_best_macro_f1_highest_threshold_on_ties"
    threshold = choose_threshold(curves, floor) if confidence is None else confidence
    if not floor <= threshold <= 1:
        raise ValueError("Operating confidence must be within [score floor, 1]")
    report = {"confidence": threshold, "threshold_source": source, "inference_score_floor": floor,
              "nms_iou": nms, "pr_iou": .5, "max_detections_per_class_per_image_for_ap": 100,
              "ap_protocol": "101-point interpolated, IoU 0.50:0.05:0.95, all object sizes; macro over represented classes"}
    for split in ["val", "test"]:
        records = val if split == "val" else read_split(root, split, model, predict, floor, nms)
        metrics, curves = summarize(records, names, threshold)
        confusion, errors = confusion_and_errors(records, threshold, len(names))
        metrics["confusion_matrix_rows_true_columns_predicted"] = confusion.tolist()
        metrics["confusion_axis_labels"] = names + ["background"]
        metrics["images_by_errors"] = sorted(errors, key=lambda r: -(r["false_negatives"]+r["false_positives"]))
        report[split] = metrics
        directory = out / split
        directory.mkdir(parents=True, exist_ok=True)
        save_plots(directory, names, confusion, curves)
        if split == "test":
            examples = [e["image"] for e in metrics["images_by_errors"]
                        if e["false_positives"]+e["false_negatives"]][:3]
        else:
            examples = [r[0].name for r in records if r[1]][:3]
        for record in records:
            if record[0].name in examples and not cv2.imwrite(str(directory/f"{record[0].stem}_comparison.jpg"), panel(record, names, threshold)):
                raise IOError(f"Cannot write comparison for {record[0]}")
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="dataset root with data.yaml, images, labels")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-floor", type=float, default=.01)
    parser.add_argument("--nms-iou", type=float, default=.5)
    parser.add_argument("--confidence", type=float, help="optional fixed threshold instead of val-selected")
    args = parser.parse_args()
    from detector import load_detector
    model, predict_bgr = load_detector(args.weights)
    report = evaluate(args.data, model, predict_bgr, args.out,
                      args.score_floor, args.nms_iou, args.confidence)
    print(json.dumps({k: report[k]["macro"] for k in ["val", "test"]}, indent=2))
