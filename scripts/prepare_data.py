"""Download or validate the nine benchmark CSVs and write a data manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.request import urlretrieve
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from specguard.data import DATA_FILES, boundaries, read_series

ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/"
BENCHMARK_DRIVE_ID = "1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot"


def safe_extract(archive: Path, destination: Path):
    destination = destination.resolve()
    with ZipFile(archive) as file:
        for member in file.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        file.extractall(destination)


def copy_csvs(source: Path, destination: Path):
    for name in set(DATA_FILES.values()):
        matches = list(source.rglob(name))
        if matches and not (destination / name).exists():
            shutil.copyfile(matches[0], destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--source-dir", type=Path,
                        help="Folder containing CSVs from the official benchmark archive")
    parser.add_argument("--download", action="store_true",
                        help="Download ETT from ETDataset and the benchmark archive linked by iTransformer")
    args = parser.parse_args()
    args.data_root.mkdir(parents=True, exist_ok=True)
    if args.download:
        for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
            target = args.data_root / DATA_FILES[name]
            if not target.exists():
                urlretrieve(ETT_URL + target.name, target)
        import gdown
        archive = args.data_root / "benchmarks.zip"
        if not archive.exists():
            gdown.download(id=BENCHMARK_DRIVE_ID, output=str(archive), quiet=False)
        extracted = args.data_root / "_extracted"
        safe_extract(archive, extracted)
        copy_csvs(extracted, args.data_root)
    if args.source_dir:
        copy_csvs(args.source_dir, args.data_root)
    missing = sorted({file for file in DATA_FILES.values()
                      if not (args.data_root / file).is_file()})
    if missing:
        parser.error("Missing CSV files: " + ", ".join(missing))
    manifest = {}
    for name, filename in DATA_FILES.items():
        file = args.data_root / filename
        data = read_series(args.data_root, name)
        train_end, val_end, total = boundaries(name, len(data))
        manifest[name] = {"file": filename, "rows": total, "channels": data.shape[1],
                          "train_end": train_end, "val_end": val_end,
                          "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    target = args.data_root / "manifest.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(manifest)} dataset scopes: {target}")


if __name__ == "__main__":
    main()
