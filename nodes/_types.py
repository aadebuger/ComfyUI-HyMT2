"""Shared type constants for ComfyUI-HyMT2 nodes."""

# Custom ComfyUI socket type. Loader returns HYMT2_MODEL, all translate nodes consume it.
HYMT2_MODEL_T = "HYMT2_MODEL"

# Supported languages — names exactly as documented in the Hy-MT2 model card.
# Hy-MT2 expects full language NAMES (not abbreviations) in the prompt.
# English names are used by default. Chinese names available for the zh prompt template.
SUPPORTED_LANGS_EN = [
    "Chinese", "English", "French", "Portuguese", "Spanish", "Japanese",
    "Turkish", "Russian", "Arabic", "Korean", "Thai", "Italian", "German",
    "Vietnamese", "Malay", "Indonesian", "Filipino", "Hindi",
    "Traditional Chinese", "Polish", "Czech", "Dutch", "Khmer", "Burmese",
    "Persian", "Gujarati", "Urdu", "Telugu", "Marathi", "Hebrew",
    "Bengali", "Tamil", "Ukrainian", "Tibetan", "Kazakh", "Mongolian",
    "Uyghur", "Cantonese",
]

# Chinese names — index-aligned with SUPPORTED_LANGS_EN.
SUPPORTED_LANGS_ZH = [
    "中文", "英语", "法语", "葡萄牙语", "西班牙语", "日语",
    "土耳其语", "俄语", "阿拉伯语", "韩语", "泰语", "意大利语", "德语",
    "越南语", "马来语", "印尼语", "菲律宾语", "印地语",
    "繁体中文", "波兰语", "捷克语", "荷兰语", "高棉语", "缅甸语",
    "波斯语", "古吉拉特语", "乌尔都语", "泰卢固语", "马拉地语", "希伯来语",
    "孟加拉语", "泰米尔语", "乌克兰语", "藏语", "哈萨克语", "蒙古语",
    "维吾尔语", "粤语",
]

# Map English name → Chinese name (for switching prompt template language).
EN_TO_ZH = dict(zip(SUPPORTED_LANGS_EN, SUPPORTED_LANGS_ZH))
ZH_TO_EN = dict(zip(SUPPORTED_LANGS_ZH, SUPPORTED_LANGS_EN))
