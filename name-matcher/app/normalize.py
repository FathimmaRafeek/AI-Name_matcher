"""Name normalization: cleans, transliterates and tokenizes a raw name."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from unidecode import unidecode

# Titles / honorifics / suffixes that should not influence the match
STOPWORDS = {
    "mr", "mrs", "ms", "miss", "dr", "prof", "sir", "madam", "mx",
    "jr", "sr", "ii", "iii", "iv", "phd", "esq",
    "president", "hon", "honorable", "rev", "sheikh", "shaikh",
}

# Particles that are part of surnames in many languages; kept but weighted lightly
PARTICLES = {"al", "el", "bin", "bint", "ibn", "abu", "van", "von", "de", "da", "di", "del", "la", "le"}

# Common nicknames -> canonical first name (extend freely)
NICKNAMES = {
    "don": "donald", "donnie": "donald", "donny": "donald",
    "bill": "william", "billy": "william", "will": "william", "liam": "william",
    "bob": "robert", "bobby": "robert", "rob": "robert", "robbie": "robert",
    "jim": "james", "jimmy": "james", "jamie": "james",
    "mike": "michael", "mikey": "michael",
    "tom": "thomas", "tommy": "thomas",
    "dick": "richard", "rick": "richard", "ricky": "richard",
    "joe": "joseph", "joey": "joseph",
    "liz": "elizabeth", "beth": "elizabeth", "betty": "elizabeth", "lizzy": "elizabeth",
    "kate": "katherine", "katie": "katherine", "kathy": "katherine", "cathy": "katherine",
    "alex": "alexander", "sasha": "alexander",
    "tony": "anthony", "chris": "christopher", "dave": "david", "steve": "steven",
    "ted": "edward", "ed": "edward", "eddie": "edward", "ned": "edward",
    "peggy": "margaret", "maggie": "margaret", "meg": "margaret",
    "mohd": "mohammed", "md": "mohammed", "muhammad": "mohammed", "mohamed": "mohammed",
    "mohammad": "mohammed", "muhammed": "mohammed",
}

_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


@dataclass
class NormalizedName:
    raw: str
    clean: str                      # "donald john trump"
    tokens: list[str] = field(default_factory=list)       # significant tokens
    canonical: list[str] = field(default_factory=list)    # tokens after nickname mapping

    @property
    def simple(self) -> str:
        """Raw name with only case/whitespace tidied - used to tell 'exact' from 'exact after normalisation'."""
        return _SPACES.sub(" ", (self.raw or "").strip().lower())

    @property
    def compact(self) -> str:
        """No spaces at all: 'AliMohammed' == 'Ali Mohammed'."""
        return self.clean.replace(" ", "")

    @property
    def canonical_str(self) -> str:
        return " ".join(self.canonical)

    @property
    def sorted_key(self) -> str:
        return " ".join(sorted(self.canonical))


def normalize(raw: str) -> NormalizedName:
    text = unidecode(raw or "").lower()
    # "Trump, Donald" -> "Donald Trump"
    if text.count(",") == 1:
        last, first = [p.strip() for p in text.split(",")]
        if last and first:
            text = f"{first} {last}"
    text = text.replace("-", " ").replace(".", " ").replace("'", "")
    text = _NON_ALPHA.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()

    tokens = [t for t in text.split() if t not in STOPWORDS]
    canonical = [NICKNAMES.get(t, t) for t in tokens]
    return NormalizedName(raw=raw, clean=" ".join(tokens), tokens=tokens, canonical=canonical)
