"""Runtime helpers for ComfyUI-HyMT2.

Holds the model+tokenizer in a process-global cache, exposes a unified
generate() entry, and builds the Hy-MT2 prompts in the seven documented styles.
"""
from __future__ import annotations

import gc
import os
import os.path as osp
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch

# Self-verification banner (v2.0 §4)
_RUNTIME_BANNER = f"[ComfyUI-HyMT2/runtime] v0.1.2 module loaded from {osp.abspath(__file__)}"
print(_RUNTIME_BANNER, flush=True)
print(_RUNTIME_BANNER, file=sys.stderr, flush=True)


# -----------------------------------------------------------------------------
# Cache
# -----------------------------------------------------------------------------
_MODEL_CACHE: dict[str, "HyMT2Runtime"] = {}


@dataclass
class HyMT2Runtime:
    """Bundled model + tokenizer + load metadata."""

    model: Any
    tokenizer: Any
    model_path: str
    device: str
    dtype: torch.dtype
    cache_key: str


def _cache_key(model_path: str, dtype: str, device: str) -> str:
    return "|".join([osp.abspath(model_path) if osp.isdir(model_path) else model_path,
                     dtype, device])


def _release_cuda(verbose: bool = False, tag: str = "release") -> None:
    """Run gc + empty_cache; optionally print VRAM stats."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if verbose and torch.cuda.is_available():
        ma = torch.cuda.memory_allocated() / (1024 ** 3)
        free, total = torch.cuda.mem_get_info()
        print(f"[hymt2/{tag}] cuda_alloc={ma:.2f}GB free={free / (1024 ** 3):.2f}GB "
              f"total={total / (1024 ** 3):.2f}GB", flush=True)


def _free_other_entries(keep_key: str) -> None:
    """Evict every cache entry except keep_key. 24 GB cards usually hold one model."""
    stale = [k for k in _MODEL_CACHE if k != keep_key]
    for k in stale:
        runtime = _MODEL_CACHE.pop(k)
        try:
            runtime.model.to("cpu")
        except Exception:
            pass
        del runtime
    if stale:
        print(f"[hymt2] evicted {len(stale)} cache entries: {stale}", flush=True)
        _release_cuda(verbose=True, tag="evict")


# -----------------------------------------------------------------------------
# Build runtime
# -----------------------------------------------------------------------------
_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def build_runtime(
    model_path: str,
    device: str = "cuda:0",
    dtype: str = "bf16",
    force_reload: bool = False,
    evict_others: bool = True,
) -> HyMT2Runtime:
    """Load Hy-MT2 model + tokenizer, returning a cached HyMT2Runtime.

    Args:
        model_path: Either a HuggingFace repo id (e.g. "tencent/Hy-MT2-1.8B")
            or an absolute local directory.
        device: "cuda:0", "cuda:1", or "cpu".
        dtype: "bf16" (recommended), "fp16", or "fp32".
        force_reload: If True, ignore the cached entry and rebuild.
        evict_others: If True, drop all other cached entries before loading.
    """
    key = _cache_key(model_path, dtype, device)

    if not force_reload and key in _MODEL_CACHE:
        print(f"[hymt2] reusing cached runtime for key={key}", flush=True)
        return _MODEL_CACHE[key]

    if evict_others:
        _free_other_entries(keep_key=key)

    if force_reload and key in _MODEL_CACHE:
        old = _MODEL_CACHE.pop(key)
        try:
            old.model.to("cpu")
        except Exception:
            pass
        del old
        _release_cuda(verbose=True, tag="force_reload")

    torch_dtype = _DTYPE_MAP.get(dtype, torch.bfloat16)

    print(f"[hymt2] loading model_path={model_path} device={device} dtype={dtype}",
          flush=True)
    _release_cuda(verbose=True, tag="pre_load")

    # Import inside the function so import errors surface only on first node run,
    # not at ComfyUI startup (avoids "IMPORT FAILED" banner spam).
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print(f"[hymt2] tokenizer loaded in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    # 1.8B in bf16 is ~3.6 GB. Comfortably fits on a 24 GB card with everything else.
    # No need for the §8.2 with-torch.device("cpu") trick at this size, but we still
    # set the target device explicitly to avoid device_map="auto" splitting layers.
    if device == "cpu":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch_dtype,
            trust_remote_code=True,
        )
    else:
        torch.cuda.set_device(device)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch_dtype,
            device_map=device,
            trust_remote_code=True,
        )
    model.eval()
    print(f"[hymt2] model loaded in {time.time() - t0:.1f}s", flush=True)
    _release_cuda(verbose=True, tag="post_load")

    runtime = HyMT2Runtime(
        model=model,
        tokenizer=tokenizer,
        model_path=model_path,
        device=device,
        dtype=torch_dtype,
        cache_key=key,
    )
    _MODEL_CACHE[key] = runtime
    return runtime


# -----------------------------------------------------------------------------
# Prompt builders
# -----------------------------------------------------------------------------
# Hy-MT2 prompt templates (verbatim from the model card, both English & Chinese
# variants). Hy-MT2 takes the full language NAME (not abbreviation) — Chinese
# names for the zh template, English names for the en template.

_TPL_DEFAULT_EN = (
    "Translate the following text into {target_lang}. "
    "Note that you should **only output the translated result without any "
    "additional explanation**:\n\n{source_text}"
)
_TPL_DEFAULT_ZH = (
    "将以下文本翻译为 {target_lang},注意**只需要输出翻译后的结果,不要额外解释**:\n\n{source_text}"
)

_TPL_TERMINOLOGY_EN_HEAD = "Reference the following translations:\n"
_TPL_TERMINOLOGY_EN_LINE = "{src} translates to {tgt}\n"
_TPL_TERMINOLOGY_EN_TAIL = (
    "\nTranslate the following text into {target_lang}. "
    "Note that you must **ONLY output the translated result without any "
    "additional explanation**:\n\n{source_text}"
)
_TPL_TERMINOLOGY_ZH_HEAD = "参考下面的翻译:\n"
_TPL_TERMINOLOGY_ZH_LINE = "{src} 翻译成 {tgt}\n"
_TPL_TERMINOLOGY_ZH_TAIL = (
    "\n将以下文本翻译为 {target_lang},注意**只需要输出翻译后的结果,不要额外解释**:\n\n{source_text}"
)

_TPL_STYLE_EN = (
    "Please translate the following text into {target_lang}. "
    "Note that the translation style must strictly conform to "
    "[**{target_style}**]:\n\n{source_text}"
)
_TPL_STYLE_ZH = (
    "请将以下文本翻译为 {target_lang}。\n"
    "注意翻译的风格要严格符合【**{target_style}**】\n\n{source_text}"
)

_TPL_BACKGROUND_EN = (
    "[Background Information]\n{background_text}\n\n"
    "Please translate the following text into {target_lang}, "
    "taking the provided background information into consideration.\n\n"
    "[Source Text]\n{source_text}"
)
_TPL_BACKGROUND_ZH = (
    "【背景信息】\n{background_text}\n\n"
    "请结合背景信息将以下文本翻译为 {target_lang}。\n\n"
    "【待翻译文本】\n{source_text}"
)


def parse_terminology(text: str) -> list[tuple[str, str]]:
    """Parse a multiline terminology block. Accepts ``src=>tgt``, ``src -> tgt``,
    ``src | tgt``, or tab-separated. Empty lines and ``#`` comments are skipped.
    """
    pairs: list[tuple[str, str]] = []
    if not text:
        return pairs
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("=>", "->", "\t", "|"):
            if sep in line:
                src, tgt = line.split(sep, 1)
                pairs.append((src.strip(), tgt.strip()))
                break
    return pairs


def build_prompt(
    source_text: str,
    target_lang: str,
    *,
    prompt_lang: str = "en",
    terminology: Optional[list[tuple[str, str]]] = None,
    target_style: Optional[str] = None,
    background_text: Optional[str] = None,
) -> str:
    """Assemble the user-side prompt for Hy-MT2.

    Precedence: background > style > terminology > default. If the caller wants
    to combine multiple, only one variant is selected — Hy-MT2 expects clean
    template structure.
    """
    if background_text and background_text.strip():
        tpl = _TPL_BACKGROUND_EN if prompt_lang == "en" else _TPL_BACKGROUND_ZH
        return tpl.format(
            background_text=background_text.strip(),
            target_lang=target_lang,
            source_text=source_text,
        )

    if target_style and target_style.strip():
        tpl = _TPL_STYLE_EN if prompt_lang == "en" else _TPL_STYLE_ZH
        return tpl.format(
            target_lang=target_lang,
            target_style=target_style.strip(),
            source_text=source_text,
        )

    if terminology:
        if prompt_lang == "en":
            head = _TPL_TERMINOLOGY_EN_HEAD
            line = _TPL_TERMINOLOGY_EN_LINE
            tail = _TPL_TERMINOLOGY_EN_TAIL
        else:
            head = _TPL_TERMINOLOGY_ZH_HEAD
            line = _TPL_TERMINOLOGY_ZH_LINE
            tail = _TPL_TERMINOLOGY_ZH_TAIL
        body = head + "".join(line.format(src=s, tgt=t) for s, t in terminology)
        body += tail.format(target_lang=target_lang, source_text=source_text)
        return body

    tpl = _TPL_DEFAULT_EN if prompt_lang == "en" else _TPL_DEFAULT_ZH
    return tpl.format(target_lang=target_lang, source_text=source_text)


# -----------------------------------------------------------------------------
# Generation
# -----------------------------------------------------------------------------
def generate(
    runtime: HyMT2Runtime,
    prompt: str,
    *,
    temperature: float = 0.7,
    top_p: float = 0.6,
    top_k: int = 20,
    repetition_penalty: float = 1.05,
    max_new_tokens: int = 4096,
    seed: int = -1,
) -> str:
    """Run one translation pass and return the decoded string.

    Uses the model's chat template with messages=[{"role": "user", ...}].
    Hy-MT2 has no default system_prompt — we leave it out.
    """
    if seed is not None and seed >= 0:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    tokenizer = runtime.tokenizer
    model = runtime.model

    messages = [{"role": "user", "content": prompt}]
    # apply_chat_template with return_tensors returns either a tensor or a dict
    # depending on transformers version. Handle both.
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    encoded = {k: v.to(model.device) for k, v in encoded.items()}

    # Hy-MT2 recommended params (1.8B / 7B): T=0.7, top_p=0.6, top_k=20, rep=1.05.
    # do_sample auto-enabled when temperature > 0.
    do_sample = temperature is not None and temperature > 0.0
    gen_kwargs = dict(
        max_new_tokens=int(max_new_tokens),
        do_sample=do_sample,
        repetition_penalty=float(repetition_penalty),
    )
    if do_sample:
        gen_kwargs.update(
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
        )

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(**encoded, **gen_kwargs)
    new_tokens = outputs[0][encoded["input_ids"].shape[-1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    dt = time.time() - t0
    n_new = int(new_tokens.shape[0])
    print(f"[hymt2/gen] new_tokens={n_new} in {dt:.2f}s "
          f"({n_new / max(dt, 1e-6):.1f} tok/s)", flush=True)

    return text.strip()
