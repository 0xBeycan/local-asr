"""The transcript every engine returns, its segments, and the json / srt / vtt / txt files written from it."""

import unicodedata
from dataclasses import dataclass, field

SENTENCE_END = tuple(".!?。！？…")
CLAUSE_END = tuple(",;:，、；：")
# Languages written without spaces between words: their pieces join with no separator.
UNSPACED = frozenset({"zh", "yue", "ja", "th"})


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Chunk:
    """What an engine returns for one piece of audio, times relative to the piece."""

    offset: float
    duration: float
    text: str
    language: str | None = None
    segments: list[Segment] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    cost: float | None = None


@dataclass
class Transcript:
    text: str
    language: str | None
    duration: float
    model: str
    segments: list[Segment] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    cost: float | None = None

    def to_dict(self, words: bool = True) -> dict:
        """The verbose_json shape OpenRouter's /audio/transcriptions answers with, plus `model`."""
        out: dict = {
            "task": "transcribe",
            "text": self.text,
            "language": self.language,
            "duration": self.duration,
            "model": self.model,
            "segments": [
                {"id": i, "start": s.start, "end": s.end, "text": s.text} for i, s in enumerate(self.segments)
            ],
        }
        if words:
            out["words"] = [{"word": w.text, "start": w.start, "end": w.end} for w in self.words]
        out["usage"] = {"seconds": self.duration, **({"cost": self.cost} if self.cost is not None else {})}
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Transcript:
        return cls(
            text=data.get("text", ""),
            language=data.get("language"),
            duration=float(data.get("duration") or 0.0),
            model=data.get("model", ""),
            segments=[Segment(float(s["start"]), float(s["end"]), s["text"]) for s in data.get("segments", [])],
            words=[Word(w["word"], float(w["start"]), float(w["end"])) for w in data.get("words", [])],
            cost=(data.get("usage") or {}).get("cost"),
        )


def is_cjk(char: str) -> bool:
    """CJK ideographs: the forced aligner times each one as a word of its own."""
    cp = ord(char)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


def is_kept(char: str) -> bool:
    """Characters the forced aligner keeps: letters, numbers, apostrophes, CJK."""
    if char == "'":
        return True
    category = unicodedata.category(char)
    return category[0] in "LN" or is_cjk(char)


def split_units(text: str) -> list[tuple[str, str]]:
    """Display units, one per word the forced aligner times, as (separator before it, text).

    Units break where the aligner's word splitter breaks: at whitespace and around each CJK character. Punctuation
    stays on the unit it follows; a unit of punctuation only joins the unit before it.
    """
    units: list[list[str]] = []  # [separator, text]
    buffer: list[str] = []
    sep = ""

    def flush() -> None:
        nonlocal sep
        if buffer:
            units.append([sep, "".join(buffer)])
            buffer.clear()
            sep = ""

    for char in text:
        if char.isspace():
            flush()
            if units:
                sep = " "
        elif is_cjk(char):
            flush()
            units.append([sep, char])
            sep = ""
        elif not is_kept(char) and not buffer and units and not sep:
            units[-1][1] += char  # punctuation right after a CJK unit
        else:
            buffer.append(char)
    flush()

    merged: list[list[str]] = []
    for sep, unit in units:
        if merged and not any(is_kept(c) for c in unit):
            merged[-1][1] += sep + unit
        else:
            merged.append([sep, unit])
    if merged:
        merged[0][0] = ""
    return [(s, u) for s, u in merged]


def build_segments(
    text: str,
    words: list[Word],
    max_chars: int = 84,
    max_gap: float = 1.0,
    max_seconds: float = 10.0,
    fallback: bool = True,
) -> list[Segment] | None:
    """Subtitle-sized segments from a transcript and the aligner's word times.

    A segment ends after sentence punctuation, after a clause once it is half full, before a pause longer than
    `max_gap`, and before the word that would take it past `max_chars` or `max_seconds`. When the words do not match
    the text one to one, the segments come from the words alone (no punctuation), or None when `fallback` is off.
    """
    units = [(sep, unit) for sep, unit in split_units(text) if any(is_kept(c) for c in unit)]
    if len(units) != len(words):
        if not fallback:
            return None
        units = [(" " if i else "", w.text) for i, w in enumerate(words)]
    segments: list[Segment] = []
    current: list[tuple[str, str, Word]] = []

    def close() -> None:
        if current:
            body = "".join((sep if j else "") + unit for j, (sep, unit, _) in enumerate(current)).strip()
            segments.append(Segment(current[0][2].start, current[-1][2].end, body))
            current.clear()

    for (sep, unit), word in zip(units, words, strict=True):
        if current:
            gap = word.start - current[-1][2].end
            length = sum(len(s) + len(u) for s, u, _ in current)
            span = word.end - current[0][2].start
            if gap > max_gap or length + len(sep) + len(unit) > max_chars or span > max_seconds:
                close()
        current.append((sep, unit, word))
        length = sum(len(s) + len(u) for s, u, _ in current)
        span = word.end - current[0][2].start
        if unit.endswith(SENTENCE_END) or (
            (length > max_chars / 2 or span > max_seconds / 2) and unit.endswith(CLAUSE_END)
        ):
            close()
    close()
    return segments


def assemble(chunks: list[Chunk], model: str, duration: float, language: str | None) -> Transcript:
    """One transcript from the pieces: segments from word times where there are any, times moved by each offset."""
    segments: list[Segment] = []
    words: list[Word] = []
    texts: list[str] = []
    detected = language
    cost = None
    for chunk in chunks:
        detected = detected or chunk.language
        if chunk.cost is not None:
            cost = (cost or 0.0) + chunk.cost
        text = chunk.text.strip()
        if not text:
            continue
        texts.append(text)
        # Word times give our own segments; a provider's segments win when its words do not match its text.
        parts = build_segments(text, chunk.words, fallback=not chunk.segments) if chunk.words else None
        if parts is None:
            parts = chunk.segments or [Segment(0.0, chunk.duration, text)]
        off = chunk.offset
        segments += [Segment(round(s.start + off, 3), round(s.end + off, 3), s.text) for s in parts]
        words += [Word(w.text, round(w.start + off, 3), round(w.end + off, 3)) for w in chunk.words]
    joiner = "" if detected in UNSPACED else " "
    return Transcript(
        text=joiner.join(texts),
        language=detected,
        duration=duration,
        model=model,
        segments=segments,
        words=words,
        cost=cost,
    )


def _clock(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(t: Transcript) -> str:
    blocks = [f"{i}\n{_clock(s.start, ',')} --> {_clock(s.end, ',')}\n{s.text}\n" for i, s in enumerate(t.segments, 1)]
    return "\n".join(blocks)


def to_vtt(t: Transcript) -> str:
    blocks = [f"{_clock(s.start, '.')} --> {_clock(s.end, '.')}\n{s.text}\n" for s in t.segments]
    return "WEBVTT\n\n" + "\n".join(blocks)


def to_txt(t: Transcript) -> str:
    lines = [s.text for s in t.segments] if t.segments else [t.text]
    return "\n".join(lines) + "\n"


FORMATS = {
    "srt": (to_srt, "application/x-subrip"),
    "vtt": (to_vtt, "text/vtt"),
    "txt": (to_txt, "text/plain"),
}
