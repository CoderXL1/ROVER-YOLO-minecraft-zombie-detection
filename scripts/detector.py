"""Load the matching inference implementation from the checkpoint metadata."""
import torch


def load_detector(weights, device="cpu"):
    metadata = torch.load(weights, map_location="cpu", weights_only=True)
    if metadata.get("format") == "grid-yolo-v1-1box/v1":
        from grid_yolo import load_model, predict_bgr
    elif metadata.get("format") == "darknet-yolov3-tiny/v1":
        from tiny_yolo import load_model, predict_bgr
    else:
        raise ValueError(f"Unknown detector format: {metadata.get('format')}")
    return load_model(str(weights), device=device), predict_bgr
