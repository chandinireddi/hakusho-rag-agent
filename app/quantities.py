"""Quantity parsing: value + scale + unit, for Japanese and English (no LLM).

Why: comparing digits alone makes 「199万円」 look identical to 「199億円」. The scale (万・億・兆)
and the unit carry the meaning, so every number is parsed into a `Quantity`:

    「199億円」          → 1.99e10  円
    「1億2,495万人」      → 1.2495e8 人
    「約8,700万人」       → 8.7e7    人   (approximate)
    「2008（平成20）年」  → 2008     年
    「6割」              → 60       %
    「十九件」            → 19       件
    "199 billion yen"   → 1.99e11  円   (199 billion ≠ 199億 = 19.9 billion)
    "60 percent"        → 60       %
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
# canonical unit → surface forms (longest first when matching)
_UNIT_FORMS: dict[str, list[str]] = {
    "%": ["パーセント", "percent", "per cent", "%"],
    "pt": ["ポイント", "percentage points", "points", "pts", "pt"],
    "円": ["円", "yen", "jpy"],
    "ドル": ["ドル", "dollars", "dollar", "usd"],
    "ユーロ": ["ユーロ", "euros", "euro", "eur"],
    "人": ["人", "名", "people", "persons", "person"],
    "件": ["件", "cases", "case", "items"],
    "年": ["年度", "年"],
    "か月": ["か月", "カ月", "ヶ月", "months", "month"],
    "月": ["月"],
    "日": ["日", "days", "day"],
    "時間": ["時間", "hours", "hour"],
    "歳": ["歳", "years old"],
    "倍": ["倍", "times"],
    "世帯": ["世帯", "households", "household"],
    "社": ["社", "companies", "firms"],
    "校": ["校", "schools"],
    "学級": ["学級", "classes"],
    "か国": ["か国", "カ国", "ヵ国", "ケ国", "countries"],
    "団体": ["団体", "organizations", "organisations"],
    "トン": ["トン", "tonnes", "tons", "t"],
    "回": ["回", "times"],
    "個": ["個"],
    "台": ["台", "units"],
    "冊": ["冊", "books"],
    "市区町村": ["市区町村", "municipalities"],
    "km": ["km", "キロメートル"],
}
_UNIT_LOOKUP = sorted(
    ((form, canon) for canon, forms in _UNIT_FORMS.items() for form in forms), key=lambda x: -len(x[0])
)

_JA_SCALE = {"万": 1e4, "億": 1e8, "兆": 1e12}
_EN_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_KANJI_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_KANJI_SMALL = {"十": 10, "百": 100, "千": 1000}

_NUM = r"\d+(?:\.\d+)?"
# A Japanese quantity: "1億2495万", "8700万", "199", "1.5兆" (commas removed beforehand)
_JA_NUMBER = re.compile(rf"(?:{_NUM}[兆億万])+(?:{_NUM})?|{_NUM}")
_KANJI_NUMBER = re.compile(r"[〇零一二三四五六七八九十百千]+[兆億万]?(?:[〇零一二三四五六七八九十百千]+[兆億万]?)*")
_APPROX = re.compile(r"(約|およそ|概ね|おおむね|ほぼ|about|approximately|around|roughly|nearly|almost)\s*$")
_EN_SCALE_RE = re.compile(r"\s*(thousand|million|billion|trillion)\b")
_PAREN = re.compile(r"\s*[（(][^（）()]{1,12}[）)]")  # 「2008（平成20）年」: skip the era year
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")
# a digit then a line break then a scale/unit (「38\n億円」), or a scale then a line break then digits
# (「1億\n2,495万」). Digit-newline-digit is left alone: in tables those are two separate cells.
_BROKEN = re.compile(r"(?<=\d)[ \t]*\n[ \t]*(?=[万億兆円%人件年月日か])|(?<=[万億兆])[ \t]*\n[ \t]*(?=\d)")
_WARI = re.compile(r"(\d+(?:\.\d+)?)割")
_BU = re.compile(r"(\d+)割(\d)分")


@dataclass(frozen=True)
class Quantity:
    value: float  # after applying the scale (万・億・兆 / million …)
    unit: str  # canonical unit, "" if none
    mantissa: float  # the number as written, before the scale ("199" in 199億円)
    has_scale: bool
    approx: bool
    raw: str
    start: int  # position in the normalised text
    end: int

    def same_value(self, other: Quantity, tolerance: float = 0.0) -> bool:
        if self.value == other.value:
            return True
        if tolerance and other.value:
            return abs(self.value - other.value) / abs(other.value) <= tolerance
        return False


def normalize(text: str) -> str:
    """NFKC (２０２３ → 2023, ％ → %), thousands separators removed, 割 and 割分 → %, and line breaks
    that the PDF layout put inside a quantity removed (「単年度38\n億円」 → 「単年度38億円」)."""
    text = unicodedata.normalize("NFKC", text)
    text = _BROKEN.sub("", text)
    text = _THOUSANDS.sub("", text)
    text = _BU.sub(lambda m: f"{int(m.group(1)) * 10 + int(m.group(2))}%", text)
    return _WARI.sub(lambda m: f"{float(m.group(1)) * 10:g}%", text)


def _kanji_to_int(s: str) -> int | None:
    total, section, digit = 0, 0, None
    for ch in s:
        if ch in _KANJI_DIGIT:
            digit = (digit or 0) * 10 + _KANJI_DIGIT[ch] if digit is not None else _KANJI_DIGIT[ch]
        elif ch in _KANJI_SMALL:
            section += (digit if digit is not None else 1) * _KANJI_SMALL[ch]
            digit = None
        elif ch in _JA_SCALE:
            total += (section + (digit or 0)) * int(_JA_SCALE[ch])
            section, digit = 0, None
        else:
            return None
    return total + section + (digit or 0)


def _ja_value(token: str) -> tuple[float, float, bool]:
    """ "1億2495万" → (124950000, 1, True); "199" → (199, 199, False)."""
    parts = re.findall(rf"({_NUM})([兆億万]?)", token)
    total = 0.0
    for num, scale in parts:
        total += float(num) * _JA_SCALE.get(scale, 1)
    first = float(parts[0][0]) if parts else 0.0
    return total, first, any(s for _, s in parts)


def _unit_after(text: str, pos: int) -> tuple[str, int]:
    rest = text[pos : pos + 24]
    m = _PAREN.match(rest)
    skip = m.end() if m and re.match(r"\s*[（(][^）)]*[）)]\s*年", rest) else 0
    tail = rest[skip:].lstrip()
    lead = len(rest[skip:]) - len(tail)
    low = tail.lower()
    for form, canon in _UNIT_LOOKUP:
        if low.startswith(form):
            if form.isascii() and form.isalpha() and len(low) > len(form) and low[len(form)].isalpha():
                continue  # "t" must not match "the"
            return canon, pos + skip + lead + len(form)
    return "", pos


def parse_quantities(text: str) -> list[Quantity]:
    """Every quantity in `text`, in order. Positions refer to `normalize(text)`."""
    text = normalize(text)
    out: list[Quantity] = []
    taken: list[tuple[int, int]] = []

    for m in _JA_NUMBER.finditer(text):
        start, end = m.start(), m.end()
        if start > 0 and (text[start - 1].isalpha() and text[start - 1].isascii()):
            continue  # part of an identifier such as COP15, Web3, G7
        value, mantissa, has_scale = _ja_value(m.group())
        en = _EN_SCALE_RE.match(text, end)
        if en and not has_scale:
            value *= _EN_SCALE[en.group(1)]
            has_scale, end = True, en.end()
        unit, unit_end = _unit_after(text, end)
        approx = bool(_APPROX.search(text[max(0, start - 14) : start]))
        out.append(
            Quantity(value, unit, mantissa, has_scale, approx, text[start : unit_end or end], start, unit_end or end)
        )
        taken.append((start, end))

    for m in _KANJI_NUMBER.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        token = m.group()
        if len(token) == 1 and token in "一十千万億兆":
            continue  # 「一部」「千代田」 etc.: a lone kanji is rarely a quantity
        value = _kanji_to_int(token)
        unit, unit_end = _unit_after(text, m.end())
        if value is None or not unit:
            continue  # kanji numerals count only with a unit (「三つ」「一方」 are words)
        out.append(
            Quantity(float(value), unit, float(value), False, False, text[m.start() : unit_end], m.start(), unit_end)
        )

    return sorted(out, key=lambda q: q.start)


def matches(answer_q: Quantity, source_q: Quantity, *, loose_bare_source: bool = False) -> bool:
    """Does a number in the answer agree with a number in the source?

    * value (after scale) must be equal; an answer marked 約/about may differ by up to 5 %.
    * units must agree when both sides have one.
    * `loose_bare_source`: in a transcribed table the unit and scale live in the header
      ("（億円）"), so a bare source number may match the answer's mantissa.
    """
    tolerance = 0.05 if answer_q.approx else 0.0
    if answer_q.unit and source_q.unit and answer_q.unit != source_q.unit:
        return False
    if answer_q.same_value(source_q, tolerance):
        return True
    if loose_bare_source and not source_q.unit and not source_q.has_scale:
        return answer_q.mantissa == source_q.value
    return False
