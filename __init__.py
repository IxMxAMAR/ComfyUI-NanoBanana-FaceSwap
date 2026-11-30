"""ComfyUI-NanoBanana-FaceSwap - face/head replacement via Nano Banana."""

from .nodes import (
    whole_image_swap, crop_composite_swap, inpaint_swap, unbiased_swap,
    identity_sheet, prompt_builder, ref_obfuscate as ref_obfuscate_node,
    painted_edit, load_image_paint,
)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _mod in (whole_image_swap, crop_composite_swap, inpaint_swap, unbiased_swap,
             identity_sheet, prompt_builder, ref_obfuscate_node, painted_edit,
             load_image_paint):
    NODE_CLASS_MAPPINGS.update(_mod.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_mod.NODE_DISPLAY_NAME_MAPPINGS)

# Tell ComfyUI's web server to serve frontend JS from the pack's web/ folder.
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
