#!/usr/bin/env python3
"""Restore files split to fit the anonymous review service's file limit."""
import hashlib
import os
from pathlib import Path
import tempfile

FILES = (
    ("pkgs/mmcv-2.1.0-cp310-cp310-linux_x86_64.whl", 6, 43009615,
     "a50b77745b565f937ca7e37872f90373a806ff79f4749d90e3c4ebbe963f6405"),
    ("prompts/geneval/metadata.jsonl", 2, 8844474,
     "a2af7ec2815d247e4297d93d3b26e75e9266ae467038be07e96f0777a12273a9"),
)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    root = Path(__file__).resolve().parent
    for relative, count, size, expected in FILES:
        target = root / relative
        if target.exists():
            if target.stat().st_size != size or digest(target) != expected:
                raise RuntimeError(f"Refusing to replace unexpected file: {relative}")
            print(f"Already verified: {relative}")
            continue
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                for number in range(1, count + 1):
                    with Path(f"{target}.part{number:03d}").open("rb") as part:
                        for block in iter(lambda: part.read(1024 * 1024), b""):
                            output.write(block)
            if temporary.stat().st_size != size or digest(temporary) != expected:
                raise RuntimeError(f"Size or SHA-256 mismatch: {relative}")
            # Link atomically; an existing target is never overwritten.
            os.link(temporary, target)
            print(f"Restored and verified: {relative}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
