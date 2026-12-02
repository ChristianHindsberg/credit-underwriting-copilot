"""Decision emails: the address check, which text is sent and the SMTP settings. No real mail."""

import re

import pytest

from credit_copilot import email_out
from credit_copilot.llm_outputs import (
    DECLINE_NOTICE,
    FALLBACK_TIPS,
    compose_body,
    fallback_advice,
)

REASONS = [
    {
        "code": "R03",
        "feature": "dti",
        "label": "Debt-to-income ratio",
        "value": 31.2,
        "display_value": "31.2%",
        "sentence": "Debt payments are high relative to income.",
        "impact": 0.21,
    }
]


def make_result(band, kind, body):
    return {
        "applicant_id": "7",
        "default_probability": 0.153,
        "band": band,
        "reasons": REASONS,
        "text": {"kind": kind, "body": body, "source": "llm", "provider": "x"},
    }


@pytest.fixture(autouse=True)
def no_smtp(monkeypatch):
    """Never send real mail from the tests, even if SMTP is set up on this machine."""
    for name in email_out.SMTP_SETTINGS + ["SMTP_FROM"]:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "address, ok",
    [
        ("applicant@example.com", True),
        ("first.last+loan@mail.example.com", True),
        ("", False),
        ("applicant@example", False),
        ("no at sign.example.com", False),
        ("two words@example.com", False),
        ("a,b@example.com", False),
        ("a@example.com;b@example.com", False),
        ("<a@example.com>", False),
        ('"a"@example.com', False),
        ("a@exam(ple).com", False),
    ],
)
def test_looks_like_email(address, ok):
    assert email_out.looks_like_email(address) == ok


def test_review_and_memo_are_never_sent():
    memo = make_result("Review", "underwriter_memo", "Internal memo.")
    assert email_out.applicant_text(memo, "accept", "Review") is None
    # Even if a memo were attached to a final band, the plain text replaces it.
    text = email_out.applicant_text(memo, "accept", "Decline")
    assert "Internal memo." not in text
    assert "- Debt-to-income ratio: 31.2%" in text


def test_accept_of_decline_keeps_the_letter_as_shown():
    letter = make_result("Decline", "decline_letter", "The letter as shown.")
    assert (
        email_out.applicant_text(letter, "accept", "Decline") == "The letter as shown."
    )


def test_every_approval_gets_the_applicant_letter():
    note = make_result(
        "Approve", "approval_note", "Internal note, 4.1%, R03, routine check."
    )
    for action in ["accept", "override"]:
        text = email_out.applicant_text(note, action, "Approve")
        assert text == email_out.APPROVAL_LETTER
    for word in ["%", "R0", "R1", "routine", "probability", "0.153"]:
        assert word not in email_out.APPROVAL_LETTER


def test_template_decline_never_shows_the_probability():
    result = make_result("Review", "underwriter_memo", "Memo.")
    text = email_out.applicant_text(result, "override", "Decline")
    assert "15.3" not in text and "0.153" not in text
    assert "probability" not in text.lower()


def test_email_has_subject_from_and_body():
    message = email_out.build_email("applicant@example.com", "7", "Hello.")
    assert message["Subject"] == "Your loan application decision"
    assert message["From"] == "Trident Financial Lending <decisions@example.com>"
    body = message.get_content()
    assert body.startswith("Dear applicant,")
    assert "Application reference: 7" in body


def test_smtp_from_replaces_the_config_address(monkeypatch):
    monkeypatch.setenv("SMTP_FROM", "lender@example.com")
    message = email_out.build_email("applicant@example.com", "7", "Hello.")
    assert "lender@example.com" in message["From"]


def test_outbox_file_name(tmp_path):
    message = email_out.build_email("applicant@example.com", "row/1", "Hello.")
    path = email_out.save_to_outbox(message, "row/1", tmp_path)
    assert path.parent == tmp_path
    assert path.name.endswith("_row_1.eml")
    assert b"Hello." in path.read_bytes()


def test_without_full_smtp_settings_it_stays_in_the_outbox(monkeypatch):
    message = email_out.build_email("applicant@example.com", "7", "Hello.")
    assert email_out.send_email(message) == "outbox only"
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "lender@example.com")  # no password
    assert email_out.send_email(message) == "outbox only"


def test_send_failure_does_not_raise_and_hides_the_password(monkeypatch):
    def broken_smtp(*args, **kwargs):
        raise ConnectionRefusedError("refused, password was secret-pw-999")

    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "lender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret-pw-999")
    monkeypatch.setattr(email_out.smtplib, "SMTP", broken_smtp)
    message = email_out.build_email("applicant@example.com", "7", "Hello.")
    status = email_out.send_email(message)
    assert status.startswith("send failed: ConnectionRefusedError")
    assert "secret-pw-999" not in status


def test_decline_email_has_no_codes_but_every_reason():
    reasons = REASONS + [
        {
            "code": "R07",
            "feature": "fico_score",
            "label": "Credit score",
            "value": 640.0,
            "display_value": "640",
            "sentence": "The credit score is too low.",
            "impact": 0.15,
        }
    ]
    parts = {
        "opening": "We cannot approve it.",
        "advice": fallback_advice(reasons),
        "closing": "Thank you.",
    }
    shown = compose_body("decline_letter", parts, reasons)
    assert "(R03)" in shown  # the letter on screen keeps the codes
    accepted = make_result("Decline", "decline_letter", shown)
    accepted["reasons"] = reasons
    overridden = make_result("Review", "underwriter_memo", "Memo.")
    overridden["reasons"] = reasons
    for text in [
        email_out.applicant_text(accepted, "accept", "Decline"),
        email_out.applicant_text(overridden, "override", "Decline"),
    ]:
        assert re.search(r"\bR\d+\b", text) is None
        for r in reasons:
            assert f"- {r['label']}: {r['display_value']}. {r['sentence']}" in text
        assert DECLINE_NOTICE in text


def test_long_id_is_cut_in_the_file_name_and_flattened_in_the_body(tmp_path):
    long_id = "a" * 200 + "\nsecond line"
    message = email_out.build_email("applicant@example.com", long_id, "Hello.")
    assert f"Application reference: {'a' * 200} second line\n" in message.get_content()
    path = email_out.save_to_outbox(message, long_id, tmp_path)
    stamp_and_id = path.stem.split("_", 1)
    assert len(stamp_and_id[1]) <= 60


def test_outbox_never_overwrites_a_file(tmp_path, monkeypatch):
    class FrozenClock(email_out.datetime):
        @classmethod
        def now(cls, tz=None):
            return email_out.datetime(2026, 11, 30, 12, 0, 0, 5)

    monkeypatch.setattr(email_out, "datetime", FrozenClock)
    first = email_out.build_email("applicant@example.com", "7", "First.")
    second = email_out.build_email("applicant@example.com", "7", "Second.")
    path_1 = email_out.save_to_outbox(first, "7", tmp_path)
    path_2 = email_out.save_to_outbox(second, "7", tmp_path)
    assert path_1.name == "20261130-120000-000005_7.eml"
    assert path_2.name == "20261130-120000-000005_7_2.eml"
    assert b"First." in path_1.read_bytes() and b"Second." in path_2.read_bytes()


# ---------- "What you can do" and the information request ----------

LLM_ADVICE = "Paying down existing debt lowers your debt-to-income ratio of 31.2%."


def test_decline_email_has_the_advice_without_codes_or_probability():
    parts = {
        "opening": "We cannot approve it.",
        "advice": {"R03": LLM_ADVICE},
        "closing": "Thank you.",
    }
    shown = compose_body("decline_letter", parts, REASONS)
    text = email_out.applicant_text(
        make_result("Decline", "decline_letter", shown), "accept", "Decline"
    )
    assert f"What you can do:\n- Debt-to-income ratio: {LLM_ADVICE}" in text
    assert text.index("The main reasons") < text.index("What you can do:")
    assert re.search(r"\bR\d+\b", text) is None
    assert "15.3" not in text and "0.153" not in text
    assert "probability" not in text.lower()
    assert DECLINE_NOTICE in text


def test_override_to_decline_uses_the_fallback_tips():
    memo = make_result("Review", "underwriter_memo", "Memo.")
    text = email_out.applicant_text(memo, "override", "Decline")
    assert f"What you can do:\n- Debt-to-income ratio: {FALLBACK_TIPS['dti']}" in text
    assert re.search(r"\bR\d+\b", text) is None


def test_info_request_lists_exactly_the_missing_items():
    items = ["your annual income", "your length of employment"]
    text = email_out.info_request_text(items)
    listed = [line[2:] for line in text.splitlines() if line.startswith("- ")]
    assert listed == items
    assert "we will review your application again" in text
    assert "not a decision" in text
    for promise in ["approve", "guarantee", "promise"]:
        assert promise not in text.lower()
    message = email_out.build_email(
        "applicant@example.com", "7", text, email_out.INFO_REQUEST_SUBJECT
    )
    assert message["Subject"] == "More information needed for your loan application"
