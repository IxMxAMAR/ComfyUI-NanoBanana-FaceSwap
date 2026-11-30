"""Fixed-URL model downloads into ComfyUI's models folder, verified by sha256."""

from __future__ import annotations
import hashlib
import logging
import os
import shutil
import time
import urllib.request

import folder_paths

logger = logging.getLogger(__name__)

_verified = set()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(url: str, filename: str, sha256: str) -> str:
    """Return models/mediapipe/<filename>, downloading `url` when the file is
    missing or does not match `sha256`. `url`, `filename` and `sha256` are
    module constants of the caller, never workflow input."""
    folder = os.path.join(folder_paths.models_dir, "mediapipe")
    os.makedirs(folder, exist_ok=True)
    final = os.path.join(folder, filename)
    if final in _verified and os.path.isfile(final):
        return final
    if os.path.isfile(final) and _sha256(final) == sha256:
        _verified.add(final)
        return final
    tmp = final + f".tmp.{os.getpid()}.{time.time_ns()}"
    logger.info("[faceswap] downloading %s to %s", filename, final)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        if _sha256(tmp) != sha256:
            raise ValueError(f"{filename}: downloaded file does not match the expected sha256")
        os.replace(tmp, final)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    _verified.add(final)
    return final
