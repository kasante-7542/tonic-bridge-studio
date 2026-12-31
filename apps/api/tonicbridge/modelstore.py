"""Download and verify registered checkpoints ahead of time.

    uv run python -m tonicbridge.modelstore fetch kim-melband-roformer-vocals
    uv run python -m tonicbridge.modelstore fetch --stage separate --stage lead_backing
    uv run python -m tonicbridge.modelstore list
"""

import argparse
import hashlib
import sys

from . import registry
from .config import settings


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(entry: registry.ModelEntry) -> None:
    from audio_separator.separator import Separator

    registry.require(entry.id)
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    Separator(model_file_dir=str(settings.model_dir), info_only=True).download_model_files(entry.filename)
    path = settings.model_dir / entry.filename
    digest = sha256(path)
    if entry.sha256 is None:
        print(f"{entry.id}: downloaded {path.name} ({path.stat().st_size:,} bytes)\n  sha256: {digest}  <- pin this in models/registry.yaml")
    elif digest == entry.sha256:
        print(f"{entry.id}: OK, sha256 matches the registry pin")
    else:
        sys.exit(f"{entry.id}: sha256 MISMATCH\n  expected {entry.sha256}\n  got      {digest}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="tonicbridge.modelstore")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("ids", nargs="*")
    f.add_argument("--stage", action="append", default=[])
    sub.add_parser("list")
    args = ap.parse_args()

    models = registry.load_registry()
    if args.cmd == "list":
        for e in models.values():
            here = "downloaded" if e.filename and (settings.model_dir / e.filename).exists() else ""
            print(f"{e.id:38} {e.stage:13} {e.status:10} {here}")
        return
    chosen = [models[i] for i in args.ids] + [
        e for e in models.values() if e.stage in args.stage and e.runner == "audio-separator" and e.status in ("allowed", "dev_only")
    ]
    if not chosen:
        ap.error("name model ids or --stage")
    for e in chosen:
        fetch(e)


if __name__ == "__main__":
    main()
