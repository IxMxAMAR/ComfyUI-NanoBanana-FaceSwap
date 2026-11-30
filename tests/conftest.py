import importlib
import importlib.util
import os
import pkgutil
import sys
import types

_PACK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Same module name ComfyUI (and pytest, for the package __init__) uses.
_PACK = os.path.basename(_PACK_ROOT)

try:
    import folder_paths  # noqa: F401
except ImportError:
    _fp = types.ModuleType("folder_paths")
    _fp.models_dir = os.path.join(_PACK_ROOT, "_test_models")
    _fp.get_input_directory = lambda: os.path.join(_PACK_ROOT, "_test_input")
    _fp.get_output_directory = lambda: os.path.join(_PACK_ROOT, "_test_output")
    _fp.get_temp_directory = lambda: os.path.join(_PACK_ROOT, "_test_temp")
    sys.modules["folder_paths"] = _fp

# Load the pack as a real package, the way ComfyUI does, then alias its
# submodules to the short names the tests import (`faceswap.*`, `nodes.*`).
_spec = importlib.util.spec_from_file_location(
    _PACK, os.path.join(_PACK_ROOT, "__init__.py"),
    submodule_search_locations=[_PACK_ROOT])
_pack = importlib.util.module_from_spec(_spec)
sys.modules[_PACK] = _pack
_spec.loader.exec_module(_pack)
for _sub in ("faceswap", "nodes"):
    _pkg = importlib.import_module(f"{_PACK}.{_sub}")
    for _m in pkgutil.iter_modules(_pkg.__path__):
        importlib.import_module(f"{_PACK}.{_sub}.{_m.name}")
for _name, _mod in list(sys.modules.items()):
    if _name.startswith(_PACK + "."):
        sys.modules[_name[len(_PACK) + 1:]] = _mod

# pytest imports the pack's root __init__.py under this name when it sets up
# the package node; hand it the already-loaded package.
sys.modules["__init__"] = _pack
