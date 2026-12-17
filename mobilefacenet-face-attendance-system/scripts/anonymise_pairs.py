"""Replace student names and file names in the pair lists of notebook 03 by anonymous identifiers.

Usage: python anonymise_pairs.py <folder with pairs_*.csv> <output folder>

Students are numbered s001, s002, ... in alphabetical order and images in the order of their first
appearance. The mapping is written to <output folder>/../pairs_private_mapping.csv; it identifies
the students and must not be published.
"""
import sys
from pathlib import Path
import pandas as pd


def main(src, dst):
    src, dst = Path(src), Path(dst)
    files = sorted(src.glob("pairs_*.csv"))
    if not files:
        raise SystemExit(f"no pairs_*.csv found in {src}")
    frames = {f: pd.read_csv(f, encoding="utf-8-sig") for f in files}

    students = sorted({s for df in frames.values() for s in pd.concat([df["id1"], df["id2"]]).astype(str)})
    student_map = {name: f"s{i + 1:03d}" for i, name in enumerate(students)}
    images = {}
    for df in frames.values():
        for p in pd.concat([df["path1"], df["path2"]]).astype(str):
            if p not in images:
                images[p] = f"img{len(images) + 1:05d}"

    dst.mkdir(parents=True, exist_ok=True)
    for f, df in frames.items():
        out = df.copy()
        out["id1"] = out["id1"].astype(str).map(student_map)
        out["id2"] = out["id2"].astype(str).map(student_map)
        out["path1"] = out["path1"].astype(str).map(images)
        out["path2"] = out["path2"].astype(str).map(images)
        out.to_csv(dst / f.name, index=False)

    mapping = pd.DataFrame({"kind": ["student"] * len(student_map) + ["image"] * len(images),
                            "original": list(student_map) + list(images),
                            "anonymous": list(student_map.values()) + list(images.values())})
    mapping.to_csv(dst.parent / "pairs_private_mapping.csv", index=False, encoding="utf-8-sig")
    print(f"{len(files)} files written to {dst}; {len(student_map)} students, {len(images)} images")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
