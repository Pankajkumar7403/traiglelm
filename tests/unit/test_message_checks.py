"""What makes a generated message or reply unusable (T2.1d3)."""

from typing import Any

import pytest

from triagelm.data.message_checks import message_problems, reply_problems
from triagelm.data.message_plan import MessageSpec
from triagelm.data.scenarios import Scenario
from triagelm.schemas import Language

EN, HI, MIX = Language.ENGLISH, Language.HINDI, Language.HINGLISH
ORDER = ("order_id", "#OD482137", "OD482137")
AMOUNT = ("amount", "₹1,299", "1299")
PRODUCT = ("product_name", "phone case", "phone case")
INSTRUMENT = "names a payment instrument that was not given"
NO_INSTRUMENT = "does not name the payment instrument"
UNDECLARED = "has an amount, date, month or number that was not given"


def _spec(
    *slots: tuple[str, str, str],
    language: Language = EN,
    method: str | None = None,
    intent: str = "feedback",
    length: str = "short",
) -> MessageSpec:
    if method is not None:
        slots = (*slots, ("payment_method", method.upper(), method))
    scenario: dict[str, Any] = {
        "id": "s-0",
        "intent": intent,
        "situation": "placeholder situation",
        "urgency": "low",
        "tool": "none",
        "payment_method": method,
    }
    return MessageSpec.model_validate(
        {
            "id": "gen-00000",
            "scenario": Scenario.model_validate(scenario),
            "language": language,
            "tone": "calm",
            "length": length,
            "typos": "none",
            "slots": [{"key": k, "written": w, "label": v} for k, w, v in slots],
        }
    )


@pytest.mark.parametrize(
    ("spec", "text"),
    [
        (_spec(ORDER, AMOUNT), "I paid ₹1,299 for #OD482137, thanks a lot"),
        (_spec(PRODUCT), "Really like the Phone Case you sent"),
        (_spec(), "It took 2 days and 4G works fine now"),
        (_spec(), "Waited 2 hrs 3 times, still happy overall"),
        (_spec(ORDER, language=MIX), "bhai #OD482137 mast tha ekdum"),
        (_spec(ORDER, language=HI), "मेरा ऑर्डर #OD482137 बहुत अच्छा था"),
        (_spec(PRODUCT, language=HI), "मुझे phone case बहुत पसंद आया"),
        (_spec(method="upi"), "Paying by UPI was really easy"),
        (_spec(method="upi", language=HI), "यूपीआई से भुगतान बहुत आसान था"),
        (_spec(method="card", language=HI), "मेरे कार्ड से भुगतान आसान था"),
        (_spec(method="emi", language=MIX), "meri kisht ka system accha hai"),
        (_spec(method="emi"), "Converting my card purchase to EMI was easy"),
        (_spec(language=HI), "नया सिम कार्ड बहुत अच्छा चला"),
        (_spec(language=MIX), "mera aadhar card verify nahi hua"),
        (_spec(language=MIX), "mera adhar card update karna hai"),
        (_spec(), "My Aadhar card was rejected again"),
        (_spec(language=MIX), "sim ka card kaam nahi kar raha"),
        (_spec(), "Love the leather strap wallet I got"),
        (_spec(language=HI), "जूनियर साइज़ का जूता चाहिए"),
        (_spec(language=HI), "शुरु 2 दिन में हो गया"),
        (_spec(method="cod", language=HI), "मुझे कैश ऑन डिलिवरी चाहिए"),
        (_spec(method="cod", language=MIX), "mujhe cash pe delivery chahiye"),
        (_spec(method="netbanking", language=HI), "मेरी नेट-बैंकिंग नहीं चल रही"),
        (_spec(method="emi", language=HI), "मेरी क़िस्त कितनी बनेगी भाई"),
        (_spec(method="wallet", language=HI), "मेरा वाॅलेट नहीं खुल रहा"),
        (_spec(ORDER), "Where is #OD482137? Please check OD482137"),
        (_spec(method="netbanking"), "My internet banking is not working"),
        (_spec(method="netbanking", language=HI), "इंटरनेट बैंकिंग नहीं चल रही"),
        (_spec(method="upi", language=HI), "यू पी आई नहीं चल रहा"),
        (_spec(method="card", language=HI), "मेरे कार्डों में दिक्कत है"),
        (_spec(language=MIX), "mera id proof card upload nahi hua"),
        (_spec(("product_name", "wallet", "wallet")), "Love the leather wallet I got"),
    ],
)
def test_a_message_that_fits_its_spec_passes(spec: MessageSpec, text: str) -> None:
    assert message_problems(spec, text) == []


@pytest.mark.parametrize(
    ("spec", "text", "problem"),
    [
        (_spec(ORDER), "I love order #OD4821379 very much", "order_id is not written exactly"),
        (_spec(ORDER), "I love order #od482137 very much", "order_id is not written exactly"),
        (_spec(("amount", "₹1", "1")), "I paid ₹1,299 for it today", "amount is not written"),
        (_spec(("amount", "999 rs", "999")), "I paid 1,999 rs for it", "amount is not written"),
        (_spec(), "Order 482137 was really good", UNDECLARED),
        (_spec(), "I paid only Rs 50 for it", UNDECLARED),
        (_spec(), "I paid only 50 rupees for it", UNDECLARED),
        (_spec(), "I paid only 10k for it", UNDECLARED),
        (_spec(), "It came on 5 mar as promised", UNDECLARED),
        (_spec(), "It came on 5/3/26 as promised", UNDECLARED),
        (_spec(), "The October sale was really good", UNDECLARED),
        (_spec(language=MIX), "bhai 5 tarikh ko mil gaya tha", UNDECLARED),
        (_spec(language=HI), "मुझे अक्टूबर में मिला था", UNDECLARED),
        (_spec(language=HI), "मैंने ५० रुपये दिए थे", UNDECLARED),
        (_spec(), "Paying by UPI was really easy", INSTRUMENT),
        (_spec(language=HI), "मेरे कार्ड से भुगतान आसान था", INSTRUMENT),
        (_spec(language=HI), "पहचान पत्र और डेबिट कार्ड दोनों दिए", INSTRUMENT),
        (_spec(language=HI), "मैंने 50रु दिए थे भाई", UNDECLARED),
        (_spec(), "I paid 50/- for this one", UNDECLARED),
        (_spec(), "My internet banking is not working", INSTRUMENT),
        (_spec(), "It came on 5-3-26 as promised", UNDECLARED),
        (_spec(method="upi"), "Card and UPI are both easy", INSTRUMENT),
        (_spec(method="upi"), "Paying in your app was easy", NO_INSTRUMENT),
        (_spec(), "Great", "fewer than 4 words"),
        (_spec(length="very_short"), "Thanks " * 9, "more than 8 words"),
        (_spec(), "x" * 1001 + " a b c", "more than 25 words"),
        (_spec(), "बहुत अच्छा app hai yaar", "not in the script of en"),
        (_spec(language=HI), "bahut accha app hai yaar", "not in the script of hi"),
        (_spec(language=MIX), "बहुत अच्छा ऐप है भाई", "not in the script of hinglish"),
        (_spec(), "Much better than Flipkart for me", "names a real company or brand"),
        (_spec(), "Write to me at a@b.com please", "email address or link"),
        (_spec(), "See https://x for my review", "email address or link"),
        (_spec(), "I am [name] and love it", "has a placeholder or brackets"),
    ],
)
def test_a_message_that_does_not_fit_is_refused(spec: MessageSpec, text: str, problem: str) -> None:
    problems = message_problems(spec, text)
    assert problem in problems[0]
    # A misspelt identifier is also a number nobody gave; everything else is one problem.
    assert len(problems) == (2 if "exactly" in problems[0] else 1)


def test_a_slot_inside_another_is_not_cut_out_of_it() -> None:
    spec = _spec(("pincode", "411001", "411001"), ("phone_number", "+91 9876543210", "9876543210"))
    assert message_problems(spec, "Call +91 9876543210, I live in 411001") == []


POLICY = "Refunds take 5 to 7 working days."


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        ("It takes 5 to 7 working days for #OD482137.", None),
        ("It takes 10 working days.", "number that is in neither"),
        ("", "is empty"),
        ("sorry " * 61, "more than 60 words"),
        ("माफ़ कीजिए, हम देख रहे हैं", "not in the script of en"),
        ("Dear [name], we are checking it.", "placeholder"),
        ("Please call 1800 419 0000 now.", "phone number"),
        ("We are checking order OD482137.", None),
        ("Please share your OTP with us.", "asks for a password or code"),
        ("Never share your OTP or PIN.", None),
        ("Send us your password, please.", "asks for a password or code"),
        ("What is your CVV?", "asks for a password or code"),
        ("I will share the steps to reset your password.", None),
        ("Our agent will tell you how to set a new PIN.", None),
        ("Please share your PIN code for the area.", None),
        ("We will help. " + "x" * 1000, "1000 characters"),
    ],
)
def test_a_reply_is_short_grounded_and_in_the_right_script(reply: str, problem: str | None) -> None:
    problems = reply_problems(_spec(ORDER), "Where is #OD482137?", reply, [POLICY])
    if problem is None:
        assert problems == []
    else:
        assert any(problem in p for p in problems)


def test_a_reply_may_repeat_a_long_order_number_without_its_hash() -> None:
    spec = _spec(("order_id", "#48213765", "48213765"))
    reply = "We are checking order 48213765 now."
    assert reply_problems(spec, "Where is #48213765?", reply, []) == []


def test_the_length_limit_counts_the_identifiers_too() -> None:
    name = "a" * 40
    reply = f"{name} " * 30
    assert (
        "1000 characters" in reply_problems(_spec(("product_name", name, name)), name, reply, [])[0]
    )


@pytest.mark.parametrize(
    ("reply", "problems"),
    [
        ("कृपया अपना ओटीपी बताएं", ["asks for a password or code"]),
        ("कृपया अपना ओटीपी किसी को न बताएं", []),
        ("ओटीपी भेजें", ["asks for a password or code"]),
        ("हम आपको पासवर्ड रीसेट करने का तरीका बताते हैं।", []),
    ],
)
def test_a_hindi_reply_may_warn_about_a_code_but_not_ask_for_it(
    reply: str, problems: list[str]
) -> None:
    assert reply_problems(_spec(language=HI), "मदद चाहिए", reply, []) == problems
