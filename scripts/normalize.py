import re
import unicodedata

CHAR_MAP = {
    # arabic letters to their urdu forms: yeh, alef maksura, kaf, heh
    "\u064a": "\u06cc",
    "\u0649": "\u06cc",
    "\u0643": "\u06a9",
    "\u0647": "\u06c1",
    # no-break, thin, narrow no-break and ideographic spaces
    "\u00a0": " ",
    "\u2009": " ",
    "\u202f": " ",
    "\u3000": " ",
}

# characters that are invisible when displayed: tatweel, zero-width space, non-joiner and joiner,
# direction marks and embeddings, word joiner, direction isolates, byte order mark, soft hyphen.
# zwnj is removed too: people type it inconsistently, so keeping it would give a word two spellings
REMOVED = (
    "\u0640\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
    "\u2060\u2066\u2067\u2068\u2069\ufeff\u00ad"
)

# here i convert arabic and eastern arabic digits to ASCII digits
DIGITS = {
    ord(chr(base + i)): str(i) for base in (0x0660, 0x06F0) for i in range(10)
}
TRANSLATION = {
    **{ord(k): v for k, v in CHAR_MAP.items()},
    **{ord(c): None for c in REMOVED},
    **DIGITS,
}

# we remove ASCII and c1 control characters, except newline and tab.
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# collapse spaces
INLINE_SPACE = re.compile(r"[^\S\n]+")
# remove spaces after line breaks
LINE_PADDING = re.compile(r" ?\n ?")
# collapse 3 or more newlines to one blank line
BLANK_LINES = re.compile(r"\n{3,}")


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.translate(TRANSLATION)
    text = INLINE_SPACE.sub(" ", text)
    text = LINE_PADDING.sub("\n", text)
    return BLANK_LINES.sub("\n\n", text).strip()
