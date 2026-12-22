"""Require the explicitly reviewed production manifest before scheduled runs."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    approved = (root / "models/approved_version.txt").read_text().strip()
    manifest = json.loads((root / "models/bin/manifest.json").read_text())
    recorded = manifest.pop("model_version")
    actual = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    if recorded != approved or actual != approved:
        raise ValueError("Production version changed. Manual approval required.")
    for relative, expected in {**manifest["artifacts"], **manifest["code_sha256"]}.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unapproved production change to {relative}")
    return approved


if __name__ == "__main__":
    print(check())
