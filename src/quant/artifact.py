"""Versioned, standalone, two-file artifacts."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .models import SIGNATURES

FORMATS = {
    "smoothquant": "int8-per-channel",
    "gptaq": "int4-g128",
    "wush": "mxfp4-e8m0",
    "qtip-yaqa": "trellis-w2",
    "wush-qtip": "trellis-w2-mxfp4",
}


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(meta: dict) -> str:
    return hashlib.sha256(
        json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


@dataclass
class CalibrationState:
    manifest: dict[str, Any]
    tensors: dict[str, torch.Tensor]

    def save(self, path: str | Path) -> None:
        self._write(path, "calibration")

    def _write(self, path: str | Path, kind: str) -> None:
        dest = Path(path)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            root = Path(tmp) / "staged"
            root.mkdir()
            f = root / "model.safetensors"
            save_file(self.tensors, f)
            meta = dict(
                self.manifest, kind=kind, sha256=checksum(f), bytes=f.stat().st_size
            )
            meta["manifest_sha256"] = digest(meta)
            (root / "manifest.json").write_text(
                json.dumps(meta, indent=2, sort_keys=True) + "\n"
            )
            if dest.exists():
                raise FileExistsError(dest)
            root.rename(dest)

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationState":
        return cls._read(path, "calibration")

    @classmethod
    def _read(cls, path: str | Path, kind: str) -> "CalibrationState":
        root = Path(path)
        meta = json.loads((root / "manifest.json").read_text())
        if meta.pop("manifest_sha256", None) != digest(meta):
            raise ValueError("Manifest checksum mismatch")
        if (
            meta.pop("kind") != kind
            or meta.get("version") != 1
            or meta.get("encoder") not in SIGNATURES
            or meta.get("method") not in FORMATS
        ):
            raise ValueError("Unsupported artifact")
        f = root / "model.safetensors"
        if meta.pop("sha256") != checksum(f) or meta.pop("bytes") != f.stat().st_size:
            raise ValueError("Tensor checksum mismatch")
        return cls(meta, load_file(f))
