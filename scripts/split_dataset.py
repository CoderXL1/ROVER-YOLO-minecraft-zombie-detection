"""Rebuild a YOLO dataset in a new directory from the reviewed labels archive."""
import argparse
import csv
import shutil
from pathlib import Path

GROUPS = {
    "game01": "test", "game02": "test", "game03": "test",
    "game04": "val", "game05": "train", "game06": "train", "game07": "train",
}


def split_dataset(source, target):
    with (source / "manifest.csv").open(encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [row for row in reader if row["status"] == "keep"]
    assignments = []
    for row in rows:
        frame = row["frame"]
        split = GROUPS[frame.split("_")[0]]
        if split != row["split"]:
            raise ValueError(f"Unexpected split in manifest for {frame}")
        for kind, suffix in (("images", ".jpg"), ("labels", ".txt")):
            name = frame + suffix
            origin = source / "keep" / kind / name
            if not origin.is_file():
                raise FileNotFoundError(origin)
            assignments.append((origin, target / kind / split / name))
    target.mkdir(parents=True, exist_ok=False)
    for origin, destination in assignments:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)
    with (target / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (target / "data.yaml").write_text(
        f"path: {target.name}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: zombie\n  1: zombie_villager\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="unpacked minecraft-labels directory")
    parser.add_argument("destination", type=Path, help="new output directory")
    args = parser.parse_args()
    split_dataset(args.source, args.destination)
