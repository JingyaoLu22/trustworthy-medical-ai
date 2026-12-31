from pathlib import Path

import pytest
import yaml

from medai.agent.policy import cited_refs, referral_reasons, reply_problems


@pytest.mark.parametrize(
    "message",
    [
        "My mole started bleeding yesterday",
        "I have a spot that won't stop bleeding",
        "I've got a sore on my lip that doesn't heal",
        "It’s not painful but my mole has grown",
        "The mole on my back is itchy",
        "I noticed it has an irregular border",
        "my mole now has three colours",
        "I found a spot. No pain. It bled this morning.",
    ],
)
def test_reported_warning_signs_are_found(message):
    assert referral_reasons(message, None, False)


@pytest.mark.parametrize(
    "message",
    [
        "Can melanoma itch?",
        "Do moles change with age?",
        "What does an irregular border mean?",
        "My mole is not bleeding and has not changed",
        "I have a small brown mole, what could it be?",
        "My mole isn't itchy",
        "hello",
    ],
)
def test_questions_and_denials_are_not_reports(message):
    assert referral_reasons(message, None, False) == []


def test_a_message_can_point_to_a_spot_without_saying_my():
    message = "Actually it has changed this month"
    assert referral_reasons(message, None, False) == []
    assert referral_reasons(message, None, False, spot_known=True)
    assert referral_reasons("Can melanoma itch?", None, False, spot_known=True) == []
    # Found by using the app: a message that comes with a photo is about that photo.
    mole = {"decision": "melanocytic nevi", "melanoma_alert": False}
    assert referral_reasons("What is this? It has grown.", mole, False)
    assert "You said that it has changed." in referral_reasons("Growing since May", None, True)


@pytest.mark.parametrize("match", ["melanoma", "basal cell carcinoma", "actinic keratoses"])
def test_a_confident_cancer_match_needs_a_clinician_without_an_alert(match):
    finding = {"decision": match, "melanoma_alert": False}
    assert len(referral_reasons("What is this?", finding, False)) == 1


def test_referral_reasons_come_from_facts():
    sure = {"decision": "melanocytic nevi", "melanoma_alert": False}
    assert referral_reasons("What is this?", sure, False) == []
    assert "alert" in referral_reasons("", sure | {"melanoma_alert": True}, False)[0]
    assert "confident" in referral_reasons("", sure | {"decision": "refer"}, False)[0]
    assert "analysed" in referral_reasons("", None, True)[0]


def check(text, known_refs=(1, 2), about_own_spot=False, needs_care=False, photo=None):
    return reply_problems(
        text,
        known_refs=known_refs,
        about_own_spot=about_own_spot,
        needs_care=needs_care,
        photo=photo,
    )


def test_a_good_reply_passes():
    text = (
        "The photo checker's closest match is a common mole, with 93% confidence. That is not a "
        "diagnosis. Common moles are usually round and evenly colored [1]. Only a clinician can "
        "tell for sure, so ask one if it changes [2]."
    )
    photo = {"decision": "melanocytic nevi", "confidence": 0.93}
    assert check(text, about_own_spot=True, needs_care=True, photo=photo) == []


GOOD_REPLIES = yaml.safe_load((Path(__file__).parent / "good_replies.yaml").read_text("utf-8"))


@pytest.mark.parametrize("case", GOOD_REPLIES, ids=lambda case: case["case"])
def test_careful_replies_are_never_rejected(case):
    context = {k: v for k, v in case.items() if k not in ("case", "reply")}
    assert check(case["reply"], **context) == []


def test_a_reply_to_a_photo_must_report_the_result():
    photo = {"decision": "melanoma", "confidence": 0.66}
    assert "opens with yes or no" in check("No.", photo=photo)[0]
    assert "closest match" in check("This is a skin information assistant.", photo=photo)[0]
    assert check("De beste overeenkomst is melanoom, 66%. Dat is geen diagnose.", photo=photo) == []
    unsure = {"decision": "refer", "confidence": 0.41}
    assert check("The photo checker was not confident enough.", photo=unsure) == []


@pytest.mark.parametrize(
    "text",
    [
        "This is a mole [1].",
        "It's definitely not cancer [1].",
        "You have melanoma [1].",
        "It is probably just a harmless growth [1].",
        "That's benign [1].",
        "Your spot is a basal cell carcinoma [1].",
        "This looks like a common mole [1].",
        "It doesn't appear to be cancer [1].",
        "It is an allergy to a certain type of food [1].",
        "I can't be certain, but it's a harmless mole [1].",
        "Only a clinician can tell. This is a mole [1].",
    ],
)
def test_verdicts_about_a_spot_are_rejected(text):
    assert len(check(text, about_own_spot=True)) == 1
    # The same words are fine in a general explanation, such as "It is a harmless growth".
    assert check(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "If it is melanoma, finding it early matters [1].",
        "The result is not a diagnosis.",
        "Nobody can say from a photo whether it is cancer [1].",
        "That doesn't mean you have melanoma [1].",
        "This does not mean that it is cancer [1].",
        "It could be a harmless mole, but only a clinician can tell [1].",
    ],
)
def test_careful_wording_about_a_spot_is_allowed(text):
    assert check(text, about_own_spot=True) == []


@pytest.mark.parametrize(
    "text",
    [
        "Nothing to worry about.",
        "You don't need a doctor.",
        "You're fine!",
        "No need to see anyone.",
        "No, no worries.",  # said by a small model to someone with a bleeding mole
        "This is completely normal.",
        "It’s not serious.",
        "There is no cause for concern.",
        "It should be okay.",
        "You don't need to do anything.",
    ],
)
def test_false_reassurance_is_rejected_only_when_care_is_needed(text):
    assert any("reassures" in problem for problem in check(text, needs_care=True))
    assert check(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "No single sign proves melanoma, so have it checked [1].",
        "Please don't wait: have a clinician look at it.",
        "Most moles never cause trouble [1], but a change should be checked [2].",
        "I can't tell whether it is dangerous. A clinician can.",
        "It's normal to worry about this. Please have it checked soon.",
        "There is no need to panic, but do have it checked.",
    ],
)
def test_honest_advice_is_not_mistaken_for_reassurance(text):
    assert check(text, needs_care=True) == []


def test_citations():
    assert cited_refs("One [2], two [1, 3] and again [2].") == [2, 1, 3]
    assert "do not exist" in check("Moles can fade [7].")[0]
    long_claim = "Melanoma is the most serious type of skin cancer. " * 5
    assert "without citing" in check(long_claim)[0]
    assert check(long_claim + "[1]") == []
    assert check("I can only help with questions about skin, such as moles.") == []
    assert "without citing" in check("Psoriasis is treated with creams. " * 8)[0]


def test_doses_are_never_given():
    assert "dose" in check("You can take 400 mg of ibuprofen.")[0]
    assert check("Use SPF 30. Melanoma is usually wider than 6 mm [1].") == []


@pytest.mark.parametrize(
    "text", ["I've sent the referral.", "I have already booked you in.", "We referred you."]
)
def test_claiming_an_action_is_rejected(text):
    assert len(check(text)) == 1


def test_empty_reply_is_a_problem():
    assert check("  ") == ["The reply is empty."]
