"""API key handling, model downloads and static-import hygiene."""
import hashlib
import io
import os
import re
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from faceswap import backend as _be
from faceswap import detect as _detect
from faceswap import mask as _mask
from faceswap import model_files
from nodes import (whole_image_swap, crop_composite_swap, inpaint_swap,
                   unbiased_swap, painted_edit)

PACK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SWAP_NODES = [
    whole_image_swap.NanoBananaWholeImageSwap,
    crop_composite_swap.NanoBananaCropSwap,
    inpaint_swap.NanoBananaInpaintSwap,
    unbiased_swap.NanoBananaUnbiasedFaceSwap,
    painted_edit.NanoBananaPaintedEdit,
]


@pytest.fixture(autouse=True)
def _fresh_client_cache():
    _be._client_cache.clear()
    yield
    _be._client_cache.clear()


@pytest.mark.parametrize("node", SWAP_NODES)
def test_swap_nodes_have_no_network_input(node):
    types = node.INPUT_TYPES()
    inputs = {**types["required"], **types.get("optional", {})}
    assert "network" not in inputs
    assert "environment variable" in inputs["api_key"][1]["tooltip"]


def test_get_client_uses_widget_key_and_fixed_api_version(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "ENVKEY")
    with patch("google.genai.Client") as client_cls:
        _be._get_client("  WIDGETKEY ", timeout_ms=5000)
    kwargs = client_cls.call_args.kwargs
    assert kwargs["api_key"] == "WIDGETKEY"
    assert kwargs["http_options"] == {"timeout": 5000, "api_version": "v1beta"}


def test_get_client_falls_back_to_env_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "ENVKEY")
    with patch("google.genai.Client") as client_cls:
        _be._get_client("")
    assert client_cls.call_args.kwargs["api_key"] == "ENVKEY"


def test_get_client_without_any_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(_be, "_pack_settings_key", lambda: "")
    with pytest.raises(_be.MissingAPIKeyError):
        _be._get_client("")


def test_missing_key_surfaces_as_status(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(_be, "_pack_settings_key", lambda: "")
    backend = _be.FaceSwapBackend(api_key="")
    res = backend.swap_whole(
        target=Image.new("RGB", (64, 64)), refs=[Image.new("RGB", (64, 64))],
        scope="face", custom_hint="", model="gemini-nano-banana-2.1", seed=0,
        grid_mode="separate_refs", safety_threshold="BLOCK_NONE", image_size="1K")
    assert res.status == "ERROR:MissingAPIKeyError"


def test_node_passes_only_the_widget_value_to_backend(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "ENVKEY")
    seen = {}

    class _Spy:
        def __init__(self, api_key, **kw):
            seen["key"] = api_key
            raise RuntimeError("stop")

    with patch.object(whole_image_swap, "FaceSwapBackend", _Spy):
        with pytest.raises(RuntimeError):
            whole_image_swap.NanoBananaWholeImageSwap().run(
                api_key=" ", model="gemini-nano-banana-2.1", target_image=None,
                identity_1=None, scope="face", grid_mode="separate_refs",
                custom_hint="", safety_threshold="BLOCK_NONE", seed=0,
                batch_axis="target")
    assert seen["key"] == ""


# ---- model downloads ----

def _fake_urlopen(payload):
    resp = MagicMock()
    resp.__enter__.return_value = io.BytesIO(payload)
    return resp


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(model_files.folder_paths, "models_dir", str(tmp_path), raising=False)
    model_files._verified.clear()
    return tmp_path


def test_ensure_model_downloads_verifies_and_saves_in_models_folder(models_dir):
    data = b"model-bytes"
    digest = hashlib.sha256(data).hexdigest()
    with patch("urllib.request.urlopen", return_value=_fake_urlopen(data)) as op:
        path = model_files.ensure_model("https://example.invalid/m.bin", "m.bin", digest)
    assert path == str(models_dir / "mediapipe" / "m.bin")
    assert open(path, "rb").read() == data
    assert op.call_args.args[0] == "https://example.invalid/m.bin"
    with patch("urllib.request.urlopen") as op:
        assert model_files.ensure_model("https://example.invalid/m.bin", "m.bin", digest) == path
    op.assert_not_called()


def test_ensure_model_rejects_hash_mismatch(models_dir):
    with patch("urllib.request.urlopen", return_value=_fake_urlopen(b"tampered")):
        with pytest.raises(ValueError, match="sha256"):
            model_files.ensure_model("https://example.invalid/m.bin", "m.bin", "0" * 64)
    assert os.listdir(models_dir / "mediapipe") == []


def test_ensure_model_replaces_file_with_wrong_hash(models_dir):
    (models_dir / "mediapipe").mkdir()
    (models_dir / "mediapipe" / "m.bin").write_bytes(b"stale")
    data = b"fresh"
    with patch("urllib.request.urlopen", return_value=_fake_urlopen(data)):
        path = model_files.ensure_model("https://example.invalid/m.bin", "m.bin",
                                        hashlib.sha256(data).hexdigest())
    assert open(path, "rb").read() == data


def test_face_landmarker_download_failure_returns_none(models_dir):
    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        assert _mask._ensure_face_landmarker_model() is None


def test_model_constants_are_pinned_https():
    for url, digest in ((_detect.YUNET_URL, _detect.YUNET_SHA256),
                        (_mask.FACE_LANDMARKER_URL, _mask.FACE_LANDMARKER_SHA256)):
        assert url.startswith("https://")
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert re.search(r"/raw/[0-9a-f]{40}/", _detect.YUNET_URL)


# ---- source hygiene ----

def _pack_sources():
    for base, dirs, files in os.walk(PACK_ROOT):
        dirs[:] = [d for d in dirs if d not in ("tests", ".git", "__pycache__", "node_modules")]
        for name in files:
            if name.endswith(".py"):
                yield os.path.join(base, name)


def test_pack_sources_use_static_imports_only():
    banned = re.compile(r"sys\.path|importlib|__import__|subprocess|\beval\(|\bexec\(")
    for path in _pack_sources():
        text = open(path, encoding="utf-8").read()
        assert not banned.search(text), path
