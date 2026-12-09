import csv
from pathlib import Path
from datasets import load_dataset

out_dir = Path("data")
(out_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
(out_dir / "images" / "val").mkdir(parents=True, exist_ok=True)

ds = load_dataset("deepcopy/MathWriting-human", streaming=True)

def export_split(split_name: str, csv_name: str, limit: int) -> None:
    rows = []
    for i, sample in enumerate(ds[split_name]):
        if i >= limit:
            break
        latex = (sample.get("latex") or "").strip()
        if not latex:
            continue

        rel_path = Path("images") / split_name / f"{i:05d}.png"
        sample["image"].convert("RGB").save(out_dir / rel_path)
        rows.append([str(rel_path), latex])

    with open(out_dir / csv_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "text"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} samples to {out_dir / csv_name}")

export_split("train", "train.csv", limit=2000)
export_split("val", "validation.csv", limit=400)
