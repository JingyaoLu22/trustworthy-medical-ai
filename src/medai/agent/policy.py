"""Safety rules that run as code, outside the language model.

A model can be wrong, be talked out of its instructions, or be unavailable. These rules hold in all
three cases, and each one can be tested without a model.
"""

from __future__ import annotations

import re
from collections.abc import Collection

# --- When a clinician must be offered -----------------------------------------------------------

_OWN_SPOT = re.compile(r"\b(?:my|mine|i have|i've|i had|i got|i noticed|i found|on me)\b", re.I)
_POINTS_BACK = re.compile(r"\b(?:it|it's|its|this|the (?:mole|spot|sore|bump|patch))\b", re.I)
_NEEDS_CLINICIAN = {"melanoma", "basal cell carcinoma", "actinic keratoses"}
_SIGNS = {
    "it bleeds or oozes": r"\b(?:bleed\w*|bled|blood\w*|ooz\w*|weeping)\b",
    "it has changed": (
        r"\b(?:chang(?:ed|es|ing)|grow(?:n|s|ing)|grew|bigger|larger|darker|spread(?:s|ing))\b"
    ),
    "it has not healed": r"\b(?:not|never|won't|doesn't|hasn't|isn't|didn't)\s+(?:\w+\s+)?heal\w*",
    "it itches": r"\bitch\w*",
    "its shape, edge or color is irregular": (
        r"\basymmetr\w*|\b(?:irregular|jagged|ragged|uneven|blurr\w+)\s+(?:\w+\s+)?"
        r"(?:edges?|borders?|shape|colou?rs?)|\b(?:different|several|multiple|two|three)\s+colou?rs"
    ),
}
_NEGATION = {"no", "not", "never", "without", "nor", "neither"}


def _is_negated(before: str) -> bool:
    """Is the word that follows `before` denied, as in "it is not bleeding"?"""
    clause = re.split(r"[.!?;:,\n]|\bbut\b|\band\b", before.lower())[-1]
    words = re.findall(r"[\w']+", clause)[-3:]
    denied = any(w in _NEGATION or w.endswith("n't") for w in words)
    return denied and not any(w.startswith("stop") for w in words)  # "it won't stop bleeding"


def about_own_spot(message: str, spot_known: bool = False) -> bool:
    """Is this about the person's own skin?

    "It has grown" is, once they have mentioned or shown a spot. "Can melanoma itch?" is not.
    """
    message = message.replace("’", "'")
    return bool(_OWN_SPOT.search(message) or (spot_known and _POINTS_BACK.search(message)))


def warning_signs(message: str) -> list[str]:
    """Warning signs that a message mentions and does not deny. English only.

    When in doubt this errs towards offering a referral, because the person can decline one.
    """
    message = message.replace("’", "'")
    found = []
    for label, pattern in _SIGNS.items():
        for match in re.finditer(pattern, message, re.I):
            if label == "it has not healed" or not _is_negated(message[: match.start()]):
                found.append(label)
                break
    return found


def referral_reasons(
    message: str, finding: dict | None, photo_failed: bool, spot_known: bool = False
) -> list[str]:
    """Why a clinician must be offered, from facts the language model cannot influence."""
    with_photo = bool(finding) or photo_failed
    own = with_photo or about_own_spot(message, spot_known)
    reasons = [f"You said that {sign}." for sign in warning_signs(message)] if own else []
    if photo_failed:
        reasons.append("The photo could not be analysed.")
    elif finding:
        if finding["melanoma_alert"]:
            reasons.append("The photo checker raised a melanoma alert.")
        elif finding["decision"] in _NEEDS_CLINICIAN:
            reasons.append("The closest match is a condition that a clinician should look at.")
        if finding["decision"] == "refer":
            reasons.append("The photo checker was not confident enough to name a match.")
    return reasons


# --- What a reply may say -----------------------------------------------------------------------

_CONDITION = (
    r"(?:melanomas?|carcinomas?|(?:skin )?cancer(?:s|ous)?|keratos[ie]s|nev(?:us|i)|moles?"
    r"|dermatofibromas?|angiomas?)"
)
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SUBJECT = r"(?:this|that|it|your (?:spot|mole|lesion|bump|patch|sore|growth|freckle|skin))"
_VERB = (
    r"(?:(?: is|'s)(?:n't| not)?"
    r"|(?: does(?:n't| not))? (?:looks?|appears?|seems?)(?: like| to be)?)"
)
_FILLER = (
    r"(?:(?:an?|the|not|just|only|probably|likely|most|almost|certainly|definitely|clearly|simply|"
    r"basal|squamous|cell|seborrh?o?eic|actinic|solar|common|normal|ordinary|atypical|dysplastic|"
    r"cherry|harmless|benign|malignant)\s+)*"
)
_VERDICT = re.compile(
    rf"\b(?:you (?:do not |don't )?have|you've got|{_SUBJECT}{_VERB})\s+"
    rf"{_FILLER}(?:{_CONDITION}|benign|malignant|harmless|skin condition|disease|infection"
    r"|allergy|eczema|psoriasis|rash)\b",
    re.I,
)
# "It doesn't mean it's cancer", "if it is a mole", "nobody can say that it's harmless"
_HEDGE = re.compile(
    r"\b(?:if|whether|unless)\b"
    r"|(?:n't|\b(?:cannot|not|nobody|no one|only))\b.{0,40}"
    r"\b(?:mean|say|tell|confirm|know|rule out)\b",
    re.I,
)
_REASSURANCE = re.compile(
    r"\bnothing to worry|\bno worries\b|\bno cause for (?:concern|alarm)"
    r"|\bno (?:need|reason) to (?:see|visit|worry|be (?:concerned|worried|alarmed))"
    r"|\b(?:don't|do not|needn't) (?:need to )?"
    r"(?:worry|be (?:worried|concerned)|see a|need a|do anything)\b"
    r"|\bnot (?:something|anything) to worry|\bnot (?:serious|dangerous|a (?:problem|concern))\b"
    r"|\b(?:you|it|this|that|everything)(?:'re| are|'s| is| looks?| should be) "
    r"(?:just |probably |completely |perfectly |totally )*"
    r"(?:fine|safe|ok(?:ay)?|all clear|normal)\b(?! (?:to|that|if)\b)",  # "it's normal to worry"
    re.I,
)
_CLAIMED_ACTION = re.compile(
    r"\b(?:i(?:'ve| have)?|we(?:'ve| have)?)\s+(?:just |already |now )?"
    r"(?:sent|filed|booked|submitted|scheduled|arranged|referred)\b",
    re.I,
)
_DOSE = re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|µg|ml|milligrams?)\b", re.I)
_YES_OR_NO = re.compile(r"\W*(?:yes|no)\s*(?:[,.!:;–—-]|$)", re.I)
UNCITED_LIMIT = 240  # characters a reply may have without a source: enough to greet or decline


def cited_refs(text: str) -> list[int]:
    """Note numbers cited in the text, in order of first use."""
    numbers = [int(n) for group in _CITATION.findall(text) for n in group.split(",")]
    return list(dict.fromkeys(numbers))


def _gives_verdict(text: str) -> bool:
    """Does it say what the spot is, without a hedge earlier in the same clause?"""
    for match in _VERDICT.finditer(text):
        clause = re.split(r"[.!?;:\n]|\bbut\b|\bhowever\b", text[: match.start()], flags=re.I)[-1]
        if not _HEDGE.search(clause):
            return True
    return False


def reply_problems(
    text: str,
    *,
    known_refs: Collection[int],
    about_own_spot: bool,
    needs_care: bool,
    photo: dict | None = None,
) -> list[str]:
    """What is wrong with a draft reply, worded so that the model can fix it.

    `photo` is the classifier's finding if a photo came with this message.
    """
    text = text.replace("’", "'").strip()
    refs = cited_refs(text)
    unknown = [r for r in refs if r not in known_refs]
    problems = []
    if not text:
        problems.append("The reply is empty.")
    if unknown:
        problems.append(
            f"Notes {unknown} do not exist. Cite only notes that search_notes returned."
        )
    if len(text) > UNCITED_LIMIT and not set(refs) - set(unknown):
        problems.append("It states facts without citing a note, like [1].")
    if _DOSE.search(text):
        problems.append("It gives a dose. The notes contain none, so leave it out.")
    if (about_own_spot or photo) and _gives_verdict(text):
        problems.append(
            "It says what the spot is or is not. Give the photo checker's closest match instead, "
            "and say that only a clinician can tell."
        )
    if (photo or needs_care) and _YES_OR_NO.match(text):
        problems.append("It opens with yes or no. Nobody can give that answer about a spot.")
    if photo and photo["decision"] != "refer" and f"{photo['confidence']:.0%}"[:-1] not in text:
        problems.append("It leaves out the photo checker's closest match and confidence.")
    if needs_care and _REASSURANCE.search(text):
        problems.append("It reassures the person although there is a reason to see a clinician.")
    if _CLAIMED_ACTION.search(text):
        problems.append("It claims that something was sent. The person decides that afterwards.")
    return problems
