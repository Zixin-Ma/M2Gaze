"""Compare local M2GTE perception assets against the reference manifest."""

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "m2gte"
    / "perception"
    / "assets"
    / "backbone_checksums.json"
)


def verify(path, reference):
    try:
        if path.name == "face_model.txt" and path.stat().st_size <= reference["bytes"]:
            # The reference checkout used CRLF. A Linux checkout typically uses LF.
            data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            if len(data) == reference["bytes"] and hashlib.sha256(data).hexdigest() == reference["sha256"]:
                return "OK"
        if path.stat().st_size != reference["bytes"]:
            return "size mismatch"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != reference["sha256"]:
            return "SHA-256 mismatch"
    except FileNotFoundError:
        return "missing"
    except OSError as exc:
        return str(exc)
    return "OK"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--unigaze-repo", type=Path, required=True)
    args = parser.parse_args()
    assets = json.loads(MANIFEST.read_text(encoding="utf-8"))
    failed = False
    for name, reference in assets.items():
        root = args.unigaze_repo if name.startswith("unigaze/") else args.weights
        status = verify(root / name, reference)
        print(f"{status}  {root / name}")
        failed |= status != "OK"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
