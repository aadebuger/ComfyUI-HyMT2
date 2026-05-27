"""HyMT2Translate — main translation node.

Consumes a HYMT2_MODEL produced by HyMT2Loader, builds the prompt according
to the optional terminology / style / background inputs, then runs generation
and returns a STRING result.
"""
from __future__ import annotations

import os.path as osp
import sys

from ._types import HYMT2_MODEL_T, SUPPORTED_LANGS_EN, SUPPORTED_LANGS_ZH
from .runtime import HyMT2Runtime, build_prompt, generate, parse_terminology

_TRANSLATE_BANNER = f"[ComfyUI-HyMT2/translate] v0.1.2 module loaded from {osp.abspath(__file__)}"
print(_TRANSLATE_BANNER, flush=True)
print(_TRANSLATE_BANNER, file=sys.stderr, flush=True)


# Combined language list. UI shows both English & Chinese names — the
# resolve_lang() helper picks the right one for the chosen prompt_lang.
_ALL_LANG_OPTIONS = SUPPORTED_LANGS_EN + SUPPORTED_LANGS_ZH


def _resolve_lang(target_lang: str, prompt_lang: str) -> str:
    """Map the user-selected language NAME into the variant matching prompt_lang.

    The Hy-MT2 model card stresses: use English names in English prompts,
    Chinese names in Chinese prompts.
    """
    from ._types import EN_TO_ZH, ZH_TO_EN

    if prompt_lang == "zh":
        # Want a Chinese name.
        if target_lang in ZH_TO_EN:
            return target_lang
        if target_lang in EN_TO_ZH:
            return EN_TO_ZH[target_lang]
        return target_lang  # fallback, pass through
    # Want an English name.
    if target_lang in EN_TO_ZH:
        return target_lang
    if target_lang in ZH_TO_EN:
        return ZH_TO_EN[target_lang]
    return target_lang


class HyMT2Translate:
    """One-shot Hy-MT2 translation node.

    - ``source_text``     : text to translate (multi-line OK)
    - ``target_lang``     : full language NAME (English or Chinese both work)
    - ``prompt_lang``     : ``en`` (default) or ``zh`` — which template to use
    - ``terminology``     : optional, multi-line ``src=>tgt`` pairs (also ``->``,
                            ``|``, tab; ``#`` lines ignored)
    - ``target_style``    : optional, free-text style descriptor
                            (e.g. "正式书面语", "casual / colloquial")
    - ``background_text`` : optional, context paragraph the model should consider

    Template precedence: background > style > terminology > default.

    Sampling defaults are the model card's recommendation for 1.8B/7B:
    T=0.7, top_p=0.6, top_k=20, repetition_penalty=1.05, max_new_tokens=4096.
    For 30B-A3B the card recommends T=0.7, top_p=1.0, top_k=-1, rep=1.0 —
    set those manually if you swap to the 30B variant.
    """

    CATEGORY = "HyMT2"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("translation",)
    FUNCTION = "translate"
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (HYMT2_MODEL_T,),
                "source_text": ("STRING", {
                    "multiline": True,
                    "default": "今天天气真好。",
                }),
                "target_lang": (_ALL_LANG_OPTIONS, {"default": "English"}),
                "prompt_lang": (["en", "zh"], {"default": "en"}),
                "temperature": ("FLOAT", {
                    "default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01,
                }),
                "top_p": ("FLOAT", {
                    "default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01,
                }),
                "top_k": ("INT", {
                    "default": 20, "min": -1, "max": 200, "step": 1,
                    "tooltip": "Use -1 to disable (the 30B-A3B model card "
                               "recommends top_k=-1).",
                }),
                "repetition_penalty": ("FLOAT", {
                    "default": 1.05, "min": 0.5, "max": 2.0, "step": 0.01,
                }),
                "max_new_tokens": ("INT", {
                    "default": 4096, "min": 16, "max": 16384, "step": 16,
                }),
                "seed": ("INT", {
                    "default": -1, "min": -1, "max": 0xFFFFFFFF, "step": 1,
                    "tooltip": "-1 = no fixed seed.",
                }),
            },
            "optional": {
                "terminology": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional glossary. One pair per line. "
                               "Separators: '=>', '->', '|', or tab. "
                               "Lines starting with '#' are ignored.\n"
                               "Example:\n"
                               "API => 接口\n"
                               "endpoint => 端点",
                }),
                "target_style": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": "Optional style descriptor "
                               "(e.g. '正式书面语', 'casual colloquial').",
                }),
                "background_text": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional background paragraph to disambiguate "
                               "the translation.",
                }),
            },
        }

    def translate(self, model, source_text, target_lang, prompt_lang,
                  temperature, top_p, top_k, repetition_penalty,
                  max_new_tokens, seed,
                  terminology="", target_style="", background_text=""):
        if not isinstance(model, HyMT2Runtime):
            raise TypeError(f"Expected HyMT2Runtime, got {type(model)}. "
                            f"Did you wire the HyMT2Loader output?")

        if not source_text or not source_text.strip():
            print("[hymt2] empty source_text, returning empty string", flush=True)
            return ("",)

        resolved_lang = _resolve_lang(target_lang, prompt_lang)
        term_pairs = parse_terminology(terminology) if terminology else None

        prompt = build_prompt(
            source_text=source_text,
            target_lang=resolved_lang,
            prompt_lang=prompt_lang,
            terminology=term_pairs,
            target_style=target_style if target_style.strip() else None,
            background_text=background_text if background_text.strip() else None,
        )

        # Hide very long source bodies from the log but still show the head so
        # debugging is possible.
        prompt_preview = prompt if len(prompt) <= 500 else prompt[:500] + "...<truncated>"
        print(f"[hymt2/translate] prompt_lang={prompt_lang} target_lang={resolved_lang} "
              f"prompt_len={len(prompt)}\n--- prompt ---\n{prompt_preview}\n--- end ---",
              flush=True)

        result = generate(
            model,
            prompt,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )

        result_preview = result if len(result) <= 500 else result[:500] + "...<truncated>"
        print(f"[hymt2/translate] result_len={len(result)}\n"
              f"--- result ---\n{result_preview}\n--- end ---",
              flush=True)

        return (result,)
