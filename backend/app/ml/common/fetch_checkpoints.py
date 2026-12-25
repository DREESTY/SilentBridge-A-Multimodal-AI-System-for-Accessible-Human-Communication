"""Install published checkpoints listed in ``models/registry.json``.

    python -m app.ml.common.fetch_checkpoints --url https://host/path

Files are fetched as ``<url>/<checkpoint name>`` and kept only if their SHA-256
matches the committed registry, so the host does not have to be trusted.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

from app.core.config import get_settings
from app.ml.common.model_registry import ModelRegistry, sha256_file


def install(url: str, models_dir: Path, everything: bool = False) -> list[str]:
    """Download what is missing. Returns the names that could not be installed."""
    if not url.startswith("https://"):
        raise SystemExit("Checkpoints are only fetched over HTTPS.")
    failed = []
    for entry in ModelRegistry(models_dir).entries():
        target = models_dir / Path(entry.checkpoint).name
        if not (entry.serving or everything):
            continue
        if target.exists() and sha256_file(target) == entry.sha256:
            print(f"{entry.name}: already installed")
            continue
        partial = target.with_name(target.name + ".part")
        try:
            with (
                urllib.request.urlopen(f"{url.rstrip('/')}/{target.name}", timeout=120) as source,
                partial.open("wb") as out,
            ):
                shutil.copyfileobj(source, out)
            if sha256_file(partial) != entry.sha256:
                raise OSError("the file does not match the registry's SHA-256")
            partial.replace(target)
            print(f"{entry.name}: installed")
        except OSError as exc:
            print(f"{entry.name}: {exc}", file=sys.stderr)
            failed.append(entry.name)
        finally:
            partial.unlink(missing_ok=True)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("SILENTBRIDGE_CHECKPOINTS_URL"))
    parser.add_argument("--models-dir", type=Path, default=get_settings().models_dir)
    parser.add_argument("--all", action="store_true", help="not only the models in use")
    args = parser.parse_args()
    if not args.url:
        raise SystemExit("Give --url or set SILENTBRIDGE_CHECKPOINTS_URL.")
    sys.exit(bool(install(args.url, args.models_dir, args.all)))


if __name__ == "__main__":
    main()
