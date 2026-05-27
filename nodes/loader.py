"""HyMT2Loader — load and cache the Hy-MT2 model + tokenizer.

Outputs a HYMT2_MODEL slot consumed by HyMT2Translate.
"""
from __future__ import annotations

import os.path as osp
import sys

from ._types import HYMT2_MODEL_T
from .runtime import build_runtime

_LOADER_BANNER = f"[ComfyUI-HyMT2/loader] v0.1.2 module loaded from {osp.abspath(__file__)}"
print(_LOADER_BANNER, flush=True)
print(_LOADER_BANNER, file=sys.stderr, flush=True)


class HyMT2Loader:
    """Load the Hy-MT2 translation model.

    The default model_path is the HuggingFace repo id; transformers will
    download into HF_HOME (set ``export HF_HOME=/mnt/modelall/hf_cache``).
    For offline use, point at a local directory containing the snapshot.
    """

    CATEGORY = "HyMT2"
    RETURN_TYPES = (HYMT2_MODEL_T,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": ("STRING", {
                    "default": "tencent/Hy-MT2-1.8B",
                    "multiline": False,
                    "tooltip": "HF repo id (e.g. tencent/Hy-MT2-1.8B, tencent/Hy-MT2-7B, "
                               "tencent/Hy-MT2-30B-A3B) or an absolute local path.",
                }),
                "device": (["cuda:0", "cuda:1", "cpu"], {"default": "cuda:0"}),
                "dtype": (["bf16", "fp16", "fp32"], {"default": "bf16"}),
            },
            "optional": {
                "force_reload": ("BOOLEAN", {"default": False}),
                "evict_others": ("BOOLEAN", {"default": True}),
            },
        }

    def load(self, model_path, device, dtype,
             force_reload=False, evict_others=True):
        runtime = build_runtime(
            model_path=model_path,
            device=device,
            dtype=dtype,
            force_reload=force_reload,
            evict_others=evict_others,
        )
        return (runtime,)
