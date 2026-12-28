"""Pure checks on generated messages and replies (T2.1d3).

Problems name fields and rules and never quote the text, so they can be logged (ADR-0011).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping

from triagelm.config import Length
from triagelm.data.kb_checks import REAL_NAMES, contact_details
from triagelm.data.message_plan import MessageSpec, Slot
from triagelm.data.scenarios import PaymentMethod, named_instruments
from triagelm.schemas import Language

# Fewest and most words of a message, its identifiers aside.
WORD_RANGE: Mapping[Length, tuple[int, int]] = {
    "very_short": (1, 8),
    "short": (4, 25),
    "medium": (15, 60),
}
MAX_REPLY_WORDS = 60
MAX_CHARS = 1000  # TriageOutput.reply

_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_ROMAN = re.compile(r"[A-Za-z]")
_PLACEHOLDER = re.compile(r"[\[\]{}<>]")
# Codes are recorded as written, so their case matters; words and currency may be recased.
_EXACT_CASE = frozenset({"order_id", "transaction_id"})
# `\b` and `\w` are wrong next to Devanagari vowel signs, so word edges are spelled out. Digits
# are left out: "50rs" has an edge.
_LETTER = r"a-z\u0900-\u0963\u0970-\u097f"


def _words(*alternatives: str) -> str:
    """A pattern for whole words in either script, for text from `_plain`."""
    return rf"(?<![{_LETTER}])(?:{'|'.join(alternatives)})(?![{_LETTER}])"


def _plain(text: str) -> str:
    """Lower case, with the ways to type the same Devanagari letters made one: no nukta, no joiners,
    one form of the short o sign. Hyphens become spaces."""
    text = unicodedata.normalize("NFC", text).lower().replace("\u093e\u0945", "\u0949")
    return re.sub("[\u093c\u200c\u200d]", "", text).replace("-", " ")


_MONTHS = _words(
    "january", "february", "march", "april", "june", "july", "august", "september", "october",
    "november", "december", "जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त",
    "सितंबर", "सितम्बर", "अक्टूबर", "अक्तूबर", "नवंबर", "नवम्बर", "दिसंबर", "दिसम्बर",
)  # fmt: skip
_SHORT_MONTHS = _words("jan|feb|mar|apr|may|jun|jul|aug|sept?|oct|nov|dec")
_CURRENCY = "(?:₹|" + _words("rs|inr|rupees?|rupa(?:y|ya|ye|iya)", "र[ुू](?:पये|पए|पया)?") + ")"
# What an identifier nobody declared looks like. Small counts (a "2" of days) are fine.
_UNDECLARED = re.compile(
    "|".join(
        (
            r"\d{3,}|\d,\d|\d\s*/(?!\d)",
            rf"{_CURRENCY}\.?\s*\d",
            rf"\d\s*(?:{_CURRENCY}|{_words('k', 'hazaa?r', 'lakh', 'हजार', 'लाख')})",
            r"\d{1,2}[/. ]\d{1,2}[/. ]\d{2}(?!\d)",
            rf"\d\s*(?:st|nd|rd|th)?\s*(?:{_SHORT_MONTHS}|{_words('taa?rikh', 'तारीख')})",
            _MONTHS,
        )
    )
)

# Cards and wallets nobody pays with, also with a word between ("sim ka card").
_NOT_INSTRUMENTS = re.compile(
    _words(
        r"(?:e ?sim|sim|aa?dh?aa?r|pan|gift|voter|ration|memory|sd|id|identity|business|"
        r"सिम|आधार|पैन|गिफ्ट|वोटर|राशन|मेमोरी|आईडी)(?: (?:ka|ke|ki|wala|proof|का|के|की|वाला))? ?"
        r"(?:cards?|कार्ड)",
        r"(?:leather|physical)(?: [a-z]+)? wallets?",
    )
)
_INSTRUMENTS: Mapping[PaymentMethod, re.Pattern[str]] = {
    "upi": re.compile(_words("यू ?पी ?आ[ईइ]")),
    "card": re.compile(_words("कार्ड(?:्स|ों)?")),
    "netbanking": re.compile(_words("internet ?banking", "(?:इंटर)?नेट ?बैंकिंग")),
    "wallet": re.compile(_words("वॉलेट", "वालेट")),
    "cod": re.compile(
        _words(
            "सीओडी",
            "कैश (?:ऑन|आन|पर) डिल[िीे]वरी",
            "डिल[िीे]वरी (?:पर|पे) (?:कैश|नकद)",
            "cash (?:pe|par) delivery",
            "delivery (?:pe|par) cash",
        )
    ),
    "emi": re.compile(_words("ईएमआ[ईइ]", "कि[सश]्त(?:ें|ों)?", "ki(?:st|sht)(?:en|on|o|e)?")),
}
_SECRET = r"(?:otp|pin(?! ?code)|cvv|password|ओटीपी|पिन(?! ?कोड)|पासवर्ड|सीवीवी)"
# Requests only: "how to reset your password" and "we send an OTP" are fine.
_ASKS_FOR_SECRET = re.compile(
    _words(
        rf"(?:share|send|give|tell|provide)(?: us| me)? (?:your|the)(?: [a-z]+)? {_SECRET}",
        rf"what is your(?: [a-z]+)? {_SECRET}",
        rf"{_SECRET}(?: \S+){{0,3}} (?:bhej(?:iye|o|en|ein| dein| do| dijiye)|"
        r"bata(?:iye|o|en|ein|ye|yen|yein| dein| do| dijiye)|share (?:kar(?:en|ein|iye|o)|kijiye)|"
        r"भेज(?:ें|िए|िये|ो| दें| दीजिए)|बता(?:एं|एँ|इए|इये|ओ| दें| दीजिए)|शेयर (?:करें|कीजिए))",
    )
)
_NOT = re.compile(
    _words("not|never|don.?t|na|nahi|nahin|mat|kabhi", "न|ना|नहीं|मत|कभी"),
)


def _instruments(text: str) -> frozenset[PaymentMethod]:
    """Payment instruments a message names, in either script."""
    plain = _NOT_INSTRUMENTS.sub(" ", _plain(text))
    found = {m for m, pattern in _INSTRUMENTS.items() if pattern.search(plain)}
    return named_instruments(plain) | found


def _asks_for_a_secret(reply: str) -> bool:
    """Whether a sentence asks for a password or code, rather than warning not to share one."""
    return any(
        _ASKS_FOR_SECRET.search(part) and not _NOT.search(part)
        for part in re.split(r"[.!?।\n]", _plain(reply))
    )


def _standing_alone(slot: Slot, value: str) -> re.Pattern[str]:
    """The value on its own: not inside a longer code or number."""
    flags = re.NOFLAG if slot.key in _EXACT_CASE else re.IGNORECASE
    return re.compile(
        rf"(?<![0-9A-Za-z])(?<!\d[.,]){re.escape(value)}(?![0-9A-Za-z]|[.,]\d)", flags
    )


def _verbatim(spec: MessageSpec) -> list[Slot]:
    """Slots copied as written, longest first, so one inside another is not cut out of it."""
    slots = [slot for slot in spec.slots if slot.key != "payment_method"]
    return sorted(slots, key=lambda slot: -len(slot.written))


def _without_slots(spec: MessageSpec, text: str) -> str:
    """The text without its identifiers, whether typed as given or as the label records them."""
    for slot in _verbatim(spec):
        for value in (slot.written, slot.label):
            text = _standing_alone(slot, value).sub(" ", text)
    return text


def _shared_problems(spec: MessageSpec, full: str, most_words: int) -> list[str]:
    """What is wrong with a message or a reply. All but the length ignores its identifiers."""
    text, language = _without_slots(spec, full), spec.language
    problems = []
    if len(full) > MAX_CHARS or len(text.split()) > most_words:
        problems.append(f"more than {most_words} words or {MAX_CHARS} characters")
    devanagari, roman = len(_DEVANAGARI.findall(text)), len(_ROMAN.findall(text))
    wrong = {
        Language.ENGLISH: devanagari > 0,
        Language.HINDI: devanagari <= roman,
        Language.HINGLISH: roman <= devanagari,
    }
    if wrong[language]:
        problems.append(f"not in the script of {language.value}")
    if REAL_NAMES.search(text):
        problems.append("names a real company or brand")
    if contact_details(text) or "http" in text.lower():
        problems.append("has a phone number, email address or link that was not given")
    if _PLACEHOLDER.search(text):
        problems.append("has a placeholder or brackets")
    return problems


def message_problems(spec: MessageSpec, text: str) -> list[str]:
    """Why a message doesn't fit its spec; empty when it passes."""
    problems = [
        f"{slot.key} is not written exactly as given"
        for slot in _verbatim(spec)
        if not _standing_alone(slot, slot.written).search(text)
    ]
    rest = _without_slots(spec, text)
    fewest, most = WORD_RANGE[spec.length]
    if len(rest.split()) < fewest:
        problems.append(f"fewer than {fewest} words")
    problems += _shared_problems(spec, text, most)
    if _UNDECLARED.search(_plain(rest)):
        problems.append("has an amount, date, month or number that was not given")
    return problems + _instrument_problems(spec.scenario.payment_method, _instruments(rest))


def _instrument_problems(
    declared: PaymentMethod | None, named: frozenset[PaymentMethod]
) -> list[str]:
    problems = []
    if declared is not None and declared not in named:
        problems.append("does not name the payment instrument")
    allowed: set[PaymentMethod | None] = {declared}
    if declared == "emi":
        allowed.add("card")  # EMIs run on a card; the label is still `emi`
    if named - allowed:
        problems.append("names a payment instrument that was not given")
    return problems


def reply_problems(
    spec: MessageSpec, message: str, reply: str, policies: Iterable[str]
) -> list[str]:
    """Why a reply can't be a training target; empty when it passes. Policy errors need a reader."""
    if not reply.strip():
        return ["is empty"]
    problems = _shared_problems(spec, reply, MAX_REPLY_WORDS)
    grounded = _numbers(message).union(*(_numbers(policy) for policy in policies))
    if _numbers(reply) - grounded:
        problems.append("has a number that is in neither the message nor the policies")
    if _asks_for_a_secret(reply):
        problems.append("asks for a password or code")
    return problems


def _numbers(text: str) -> set[int]:
    return {int(run.replace(",", "")) for run in re.findall(r"\d[\d,]*", text)}
