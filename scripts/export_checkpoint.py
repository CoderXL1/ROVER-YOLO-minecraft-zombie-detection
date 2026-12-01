"""Store floating model weights as float16 for a smaller portable checkpoint."""
import argparse
from pathlib import Path
import torch


def export(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose distinct input and output checkpoint paths")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    checkpoint["state_dict"] = {
        name: tensor.half() if tensor.is_floating_point() else tensor
        for name, tensor in checkpoint["state_dict"].items()
    }
    checkpoint["storage_dtype"] = "float16; loaded into float32 inference model"
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
