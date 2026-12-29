"""Languages Qwen3-ASR transcribes, and the subset its forced aligner can time word by word.

The tables follow the model cards of Qwen/Qwen3-ASR-1.7B-hf and Qwen/Qwen3-ForcedAligner-0.6B-hf.
"""

CODE_TO_NAME = {
    "ar": "Arabic",
    "yue": "Cantonese",
    "zh": "Chinese",
    "cs": "Czech",
    "da": "Danish",
    "nl": "Dutch",
    "en": "English",
    "fil": "Filipino",
    "fi": "Finnish",
    "fr": "French",
    "de": "German",
    "el": "Greek",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "fa": "Persian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "es": "Spanish",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
}
NAME_TO_CODE = {name.lower(): code for code, name in CODE_TO_NAME.items()}

# Japanese and Korean need extra tokenizers (nagisa, soynlp) that this image does not ship.
ALIGNER_CODES = frozenset({"zh", "en", "yue", "fr", "de", "it", "pt", "ru", "es"})


def to_code(language: str | None) -> str | None:
    """A language code ("en") from a code or a name ("English"); None for auto, unknown or empty."""
    if not language:
        return None
    value = language.strip().lower()
    if value in ("auto", "none"):
        return None
    if value in CODE_TO_NAME:
        return value
    return NAME_TO_CODE.get(value)


def is_known(language: str | None) -> bool:
    """Whether a requested language is auto (empty) or one Qwen3-ASR knows."""
    if not language or language.strip().lower() in ("auto", "none"):
        return True
    return to_code(language) is not None


def can_align(code: str | None) -> bool:
    """Whether the forced aligner can time words in this language."""
    return code in ALIGNER_CODES
