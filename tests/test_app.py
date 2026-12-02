"""End-to-end tests of the app with the pipeline (model and LLM) replaced by a fake."""

import csv
import io
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from email import policy
from email.parser import BytesParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main
from credit_copilot import email_out, pipeline, settings
from credit_copilot.llm_outputs import compose_body, template_parts

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "sample_applicants.csv"


MODEL_NAMES = {
    entry["model_id"]: entry["display_name"]
    for entry in settings.model_index()["models"]
}


FAKE_ADVICE = "Paying down existing debt lowers your debt-to-income ratio."
MISSING_ITEMS = ["your annual income", "your length of employment"]


def fake_score_applicant(applicant, use_llm=True, model_id=None):
    """A stand-in for the real pipeline that returns the same result shape."""
    band = {"900001": "Approve", "900003": "Decline"}.get(applicant.get("id"), "Review")
    kind = {
        "Approve": "approval_note",
        "Review": "underwriter_memo",
        "Decline": "decline_letter",
    }
    reasons = [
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
    # A decline letter is shown with the code-inserted reasons list, like the real pipeline.
    body = f"Fake {kind[band]} text."
    if band == "Decline":
        parts = {
            "opening": "Fake decline opening.",
            "advice": {"R03": FAKE_ADVICE},
            "closing": "Fake closing.",
        }
        body = compose_body("decline_letter", parts, reasons)
    # Applicant 900004 is a Review with missing data, so more information can be requested.
    missing_info = MISSING_ITEMS if applicant.get("id") == "900004" else []
    return {
        "applicant_id": str(applicant.get("id", "")),
        "model_id": model_id,
        "model_name": MODEL_NAMES[model_id],
        "default_probability": 0.153,
        "band": band,
        "rule_fired": "Fake rule for testing",
        "overrides": [],
        "reasons": reasons,
        "missing_info": missing_info,
        "settings_version": settings.load_settings()["version"],
        "text": {
            "kind": kind[band],
            "body": body,
            "source": "template",
            "provider": "",
        },
    }


def fake_score_batch(rows, use_llm=True, model_id=None):
    return [fake_score_applicant(row, use_llm, model_id) for row in rows]


@pytest.fixture(autouse=True)
def records_in_tmp_path(monkeypatch, tmp_path):
    """Every test writes and clears its audit log and outbox in tmp_path, never the real ones."""
    monkeypatch.setattr(main, "AUDIT_LOG", tmp_path / "audit_log.csv")
    monkeypatch.setattr(email_out, "OUTBOX", tmp_path / "outbox")


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "score_applicant", fake_score_applicant)
    monkeypatch.setattr(pipeline, "score_batch", fake_score_batch)
    monkeypatch.setattr(main, "AUDIT_LOG", tmp_path / "audit_log.csv")
    monkeypatch.setattr(main, "SAMPLES", FIXTURE)
    monkeypatch.setattr(main, "batches", {})
    monkeypatch.setattr(main, "latest_batch_model", None)
    monkeypatch.setattr(main, "scored_results", {})
    monkeypatch.setattr(email_out, "OUTBOX", tmp_path / "outbox")
    # Never send real mail from the tests, even if SMTP is set up on this machine.
    for name in email_out.SMTP_SETTINGS + ["SMTP_FROM"]:
        monkeypatch.delenv(name, raising=False)
    return TestClient(main.app)


def read_audit_log():
    with open(main.AUDIT_LOG, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Trident Financial" in response.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200


def test_score_returns_the_result(client):
    response = client.post("/score", json={"id": "900003", "loan_amnt": "30000"})
    assert response.status_code == 200
    result = response.json()
    assert result["applicant_id"] == "900003"
    assert result["band"] == "Decline"
    assert result["text"]["kind"] == "decline_letter"


def test_batch_and_download(client):
    with open(FIXTURE, "rb") as f:
        response = client.post(
            "/batch", files={"file": ("applicants.csv", f, "text/csv")}
        )
    assert response.status_code == 200
    results = response.json()["results"]
    assert [r["applicant_id"] for r in results] == [
        "900001",
        "900002",
        "900003",
        "900004",
    ]

    download = client.get("/batch/download")
    assert download.status_code == 200
    rows = list(csv.DictReader(io.StringIO(download.text)))
    assert len(rows) == 4
    assert rows[0]["band"] == "Approve"
    assert rows[0]["reason_1"] == "R03 Debt-to-income ratio"


def test_download_before_any_batch_is_404(client):
    assert client.get("/batch/download").status_code == 404


def test_decision_accept(client):
    body = {"applicant_id": "900002", "band": "Review", "action": "accept"}
    response = client.post("/decision", json=body)
    assert response.status_code == 200
    row = read_audit_log()[0]
    assert row["action"] == "accept"
    assert row["model_band"] == "Review"
    assert row["final_band"] == "Review"
    assert row["timestamp"]


def test_decision_override_with_reason(client):
    body = {
        "applicant_id": "900002",
        "band": "Review",
        "action": "override",
        "new_band": "Approve",
        "reason": "Verified a second income.",
    }
    response = client.post("/decision", json=body)
    assert response.status_code == 200
    assert response.json()["final_band"] == "Approve"
    row = read_audit_log()[0]
    assert row["final_band"] == "Approve"
    assert row["reason"] == "Verified a second income."


def test_decision_override_without_reason_is_rejected(client):
    body = {
        "applicant_id": "900002",
        "band": "Review",
        "action": "override",
        "new_band": "Approve",
        "reason": "  ",
    }
    response = client.post("/decision", json=body)
    assert response.status_code == 400
    assert not main.AUDIT_LOG.exists()


def test_examples_returns_one_per_band(client):
    response = client.get("/examples")
    assert response.status_code == 200
    examples = response.json()["examples"]
    assert [e["band"] for e in examples] == ["Approve", "Review", "Decline"]
    applicant = examples[0]["applicant"]
    assert applicant["id"] == "900001"
    assert "example_band" not in applicant and "is_example" not in applicant


def test_examples_hide_label_and_stored_probability(client, monkeypatch, tmp_path):
    # sample_applicants.csv carries the true label and a stored probability; neither may reach
    # the browser.
    samples = tmp_path / "samples.csv"
    text = FIXTURE.read_text(encoding="utf-8").splitlines()
    rows = [text[0] + ",default,model_probability"] + [
        line + ",1,0.4103" for line in text[1:]
    ]
    samples.write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(main, "SAMPLES", samples)
    examples = client.get("/examples").json()["examples"]
    assert [e["band"] for e in examples] == ["Approve", "Review", "Decline"]
    for example in examples:
        assert list(example["applicant"]) == main.APPLICATION_COLUMNS


def test_examples_send_whole_numbers_without_point_zero(client, monkeypatch):
    # sample_applicants.csv stores numbers as floats ("42000.0"); the form should get "42000".
    monkeypatch.setattr(main, "SAMPLES", ROOT / "sample_applicants.csv")
    examples = client.get("/examples").json()["examples"]
    assert len(examples) == 3
    for example in examples:
        for value in example["applicant"].values():
            assert not str(value).endswith(".0")
    assert examples[0]["applicant"]["annual_inc"] == "42000"
    assert main.clean_number_text("36.2") == "36.2"
    assert main.clean_number_text(" 36 months") == " 36 months"
    assert main.clean_number_text(None) is None


def test_override_to_same_band_is_rejected(client):
    body = {
        "applicant_id": "900002",
        "band": "Review",
        "action": "override",
        "new_band": "Review",
        "reason": "x",
    }
    assert client.post("/decision", json=body).status_code == 400


def test_decision_with_unknown_band_is_rejected(client):
    body = {"applicant_id": "900002", "band": "Maybe", "action": "accept"}
    assert client.post("/decision", json=body).status_code == 422


def test_batch_rejects_non_utf8_csv(client):
    content = "id,purpose\n1,café\n".encode("latin-1")
    response = client.post("/batch", files={"file": ("a.csv", content, "text/csv")})
    assert response.status_code == 400


def test_score_with_real_pipeline_and_no_id(monkeypatch, tmp_path):
    """No mocking: a form-shaped applicant (strings, no id) goes through the real pipeline, LLM off."""
    monkeypatch.setattr(main, "AUDIT_LOG", tmp_path / "audit_log.csv")
    form_applicant = {
        "issue_d": "2015-09-01",
        "loan_amnt": "15000",
        "term": "36 months",
        "purpose": "debt_consolidation",
        "application_type": "Individual",
        "emp_length": "4 years",
        "home_ownership": "RENT",
        "annual_inc": "52000",
        "verification_status": "Source Verified",
        "dti": "24.8",
        "fico_range_low": "675",
        "fico_range_high": "679",
        "earliest_cr_line": "Mar-2006",
        "revol_util": "78.5",
    }
    response = TestClient(main.app).post("/score?use_llm=false", json=form_applicant)
    assert response.status_code == 200
    result = response.json()
    expected_keys = [
        "applicant_id",
        "default_probability",
        "band",
        "rule_fired",
        "overrides",
        "reasons",
        "text",
    ]
    assert all(key in result for key in expected_keys)
    assert result["applicant_id"] not in ["", "None"]
    assert result["applicant_id"].startswith("manual-")
    assert result["band"] in ["Approve", "Review", "Decline"]


def test_models_lists_selectable_models(client):
    response = client.get("/models")
    assert response.status_code == 200
    assert response.json()["default"] == "lightgbm"
    assert len(response.json()["models"]) == len(MODEL_NAMES)


def test_score_uses_default_model_or_the_chosen_one(client):
    assert client.post("/score", json={"id": "1"}).json()["model_id"] == "lightgbm"
    result = client.post("/score?model_id=mlp", json={"id": "1"}).json()
    assert result["model_id"] == "mlp"
    assert result["model_name"] == "Neural network (MLP)"


def test_unknown_model_is_rejected(client):
    response = client.post("/score?model_id=nope", json={"id": "1"})
    assert response.status_code == 400
    assert "nope" in response.json()["detail"]
    with open(FIXTURE, "rb") as f:
        response = client.post(
            "/batch?model_id=nope", files={"file": ("a.csv", f, "text/csv")}
        )
    assert response.status_code == 400
    assert client.get("/batch/download?model_id=nope").status_code == 400


def test_batch_and_download_per_model(client):
    for model_id in ["mlp", "lightgbm"]:
        with open(FIXTURE, "rb") as f:
            client.post(
                f"/batch?model_id={model_id}", files={"file": ("a.csv", f, "text/csv")}
            )
    latest = list(csv.DictReader(io.StringIO(client.get("/batch/download").text)))
    assert latest[0]["model_id"] == "lightgbm"
    chosen_text = client.get("/batch/download?model_id=mlp").text
    chosen = list(csv.DictReader(io.StringIO(chosen_text)))
    assert chosen[0]["model_name"] == "Neural network (MLP)"


def test_decision_records_model_id(client):
    body = {
        "applicant_id": "1",
        "model_id": "mlp",
        "band": "Review",
        "action": "accept",
    }
    client.post("/decision", json=body)
    assert read_audit_log()[0]["model_id"] == "mlp"


def test_decision_blank_model_means_default_and_unknown_is_rejected(client):
    body = {"applicant_id": "1", "band": "Review", "action": "accept"}
    assert client.post("/decision", json=body).status_code == 200
    assert read_audit_log()[0]["model_id"] == "lightgbm"
    body["model_id"] = "nope"
    assert client.post("/decision", json=body).status_code == 400


def test_result_without_reasons_is_handled(client, monkeypatch):
    def score_without_reasons(rows, use_llm=True, model_id=None):
        results = fake_score_batch(rows, use_llm, model_id)
        for result in results:
            result["reasons"] = []
        return results

    monkeypatch.setattr(pipeline, "score_batch", score_without_reasons)
    with open(FIXTURE, "rb") as f:
        client.post("/batch", files={"file": ("a.csv", f, "text/csv")})
    rows = list(csv.DictReader(io.StringIO(client.get("/batch/download").text)))
    assert rows[0]["reason_1"] == ""
    # The front end shows a sentence instead of an empty reasons card.
    assert "No feature pushed this score towards default." in client.get("/app.js").text


# ---------- decision emails ----------

APPLICANT_EMAIL = "applicant@example.com"
SMTP_PASSWORD = "not-a-real-password-123"


def outbox_files():
    if not email_out.OUTBOX.exists():
        return []
    return sorted(email_out.OUTBOX.glob("*.eml"))


def read_eml(path):
    with open(path, "rb") as f:
        return BytesParser(policy=policy.default).parse(f)


def score_then_decide(client, applicant_id, decision):
    """Score one applicant (so the server has the result), then post a decision for it."""
    result = client.post("/score", json={"id": applicant_id}).json()
    body = {
        "applicant_id": applicant_id,
        "model_id": result["model_id"],
        "band": result["band"],
    }
    body.update(decision)
    return client.post("/decision", json=body)


def test_accept_decline_emails_the_letter_with_reasons(client):
    response = score_then_decide(
        client, "900003", {"action": "accept", "email": APPLICANT_EMAIL}
    )
    assert response.status_code == 200
    reply = response.json()
    assert reply["email_status"] == "outbox only"
    assert "The main reasons for this decision were:" in reply["email_body"]

    [path] = outbox_files()
    message = read_eml(path)
    assert message["To"] == APPLICANT_EMAIL
    assert message["Subject"] == "Your loan application decision"
    assert "decisions@example.com" in message["From"]
    body = message.get_content()
    assert "Fake decline opening." in body
    assert "The main reasons for this decision were:" in body
    assert "- Debt-to-income ratio: 31.2%" in body
    assert "Equal Credit Opportunity Act" in body
    assert re.search(r"\bR\d+\b", body) is None  # no internal reason codes
    # The probability is never shown to the applicant.
    assert "0.153" not in body and "15.3" not in body
    assert "probability" not in body.lower()

    row = read_audit_log()[0]
    assert row["email_to"] == APPLICANT_EMAIL
    assert row["email_status"] == "outbox only"
    assert row["email_file"].endswith("_900003.eml")


def assert_nothing_internal(body):
    """No probability, reason code or internal note may reach an approved applicant."""
    assert "%" not in body
    assert "0.153" not in body and "15.3" not in body  # the fake default probability
    assert re.search(r"\bR\d+\b", body) is None
    assert "R0" not in body and "R1" not in body
    assert "routine" not in body.lower()
    assert "probability" not in body.lower()


def test_accept_approve_emails_the_applicant_letter_not_the_note(client):
    score_then_decide(client, "900001", {"action": "accept", "email": APPLICANT_EMAIL})
    [path] = outbox_files()
    body = read_eml(path).get_content()
    assert email_out.APPROVAL_LETTER in body
    assert "Fake approval_note text." not in body  # the internal note stays on screen
    assert "Application reference: 900001" in body
    assert_nothing_internal(body)


def test_override_review_to_decline_uses_the_decline_template(client):
    decision = {
        "action": "override",
        "new_band": "Decline",
        "reason": "Could not verify the income.",
        "email": APPLICANT_EMAIL,
    }
    response = score_then_decide(client, "900002", decision)
    assert response.status_code == 200
    [path] = outbox_files()
    body = read_eml(path).get_content()
    # Never the underwriter memo; the plain decline template with the model's reasons instead.
    assert "Fake underwriter_memo text." not in body
    assert template_parts("decline_letter", 0.153, [])["opening"] in body
    assert "- Debt-to-income ratio: 31.2%" in body
    assert "Equal Credit Opportunity Act" in body
    assert read_audit_log()[0]["final_band"] == "Decline"


def test_override_decline_to_approve_uses_the_applicant_letter(client):
    decision = {
        "action": "override",
        "new_band": "Approve",
        "reason": "Second income verified.",
        "email": APPLICANT_EMAIL,
    }
    score_then_decide(client, "900003", decision)
    [path] = outbox_files()
    body = read_eml(path).get_content()
    assert email_out.APPROVAL_LETTER in body
    assert "Fake decline opening." not in body
    assert "reasons for this decision" not in body
    assert_nothing_internal(body)


def test_no_email_without_an_address(client):
    response = score_then_decide(client, "900003", {"action": "accept"})
    assert response.status_code == 200
    assert "email_body" not in response.json()
    assert outbox_files() == []
    row = read_audit_log()[0]
    assert row["email_to"] == ""
    assert row["email_status"] == "none: no email address"
    assert row["email_file"] == ""


def test_accept_of_review_sends_nothing(client):
    response = score_then_decide(
        client, "900002", {"action": "accept", "email": APPLICANT_EMAIL}
    )
    assert response.status_code == 200
    assert outbox_files() == []
    assert read_audit_log()[0]["email_status"].startswith("none: Review")


def test_invalid_email_is_rejected(client):
    response = score_then_decide(
        client, "900003", {"action": "accept", "email": "not an email"}
    )
    assert response.status_code == 400
    assert not main.AUDIT_LOG.exists()
    assert outbox_files() == []


def test_score_and_batch_never_send_email(client):
    client.post("/score", json={"id": "900003", "email": APPLICANT_EMAIL})
    content = "id,email\n900003,a@example.com\n"
    client.post("/batch", files={"file": ("a.csv", content, "text/csv")})
    assert outbox_files() == []


def test_batch_passes_the_email_column_through(client, monkeypatch):
    seen_rows = []

    def remember_rows(rows, use_llm=True, model_id=None):
        seen_rows.extend(rows)
        return fake_score_batch(rows, use_llm, model_id)

    monkeypatch.setattr(pipeline, "score_batch", remember_rows)
    content = "id,loan_amnt,email\n900003,30000,a@example.com\n900001,5000,\n"
    response = client.post("/batch", files={"file": ("a.csv", content, "text/csv")})
    results = response.json()["results"]
    assert [r["email"] for r in results] == ["a@example.com", ""]
    assert all("email" not in row for row in seen_rows)  # the model never sees it

    body = {
        "applicant_id": "900003",
        "model_id": "lightgbm",
        "band": "Decline",
        "action": "accept",
        "email": "a@example.com",
    }
    assert client.post("/decision", json=body).json()["email_status"] == "outbox only"
    assert len(outbox_files()) == 1


smtp_calls = []  # what FakeSMTP was asked to do, in order


class FakeSMTP:
    """Stands in for smtplib.SMTP. Records what happened; can fail at login."""

    fail_login = False

    def __init__(self, host, port, timeout=None):
        smtp_calls.append(("connect", host, port))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def starttls(self, context=None):
        smtp_calls.append(("starttls",))

    def login(self, user, password):
        if FakeSMTP.fail_login:
            raise OSError(f"login refused for {user} with {password}")
        smtp_calls.append(("login", user))

    def send_message(self, message):
        smtp_calls.append(("send", message["To"]))


def set_up_smtp(monkeypatch, fail_login):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "lender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", SMTP_PASSWORD)
    monkeypatch.setattr(FakeSMTP, "fail_login", fail_login)
    smtp_calls.clear()
    monkeypatch.setattr(email_out.smtplib, "SMTP", FakeSMTP)


def test_email_is_sent_when_smtp_is_set_up(client, monkeypatch):
    set_up_smtp(monkeypatch, fail_login=False)
    response = score_then_decide(
        client, "900003", {"action": "accept", "email": APPLICANT_EMAIL}
    )
    assert response.json()["email_status"] == "sent"
    assert smtp_calls == [
        ("connect", "smtp.example.com", 587),
        ("starttls",),
        ("login", "lender@example.com"),
        ("send", APPLICANT_EMAIL),
    ]
    assert len(outbox_files()) == 1  # a copy is always kept
    assert read_audit_log()[0]["email_status"] == "sent"


def test_smtp_failure_is_recorded_and_does_not_crash(client, monkeypatch):
    set_up_smtp(monkeypatch, fail_login=True)
    response = score_then_decide(
        client, "900003", {"action": "accept", "email": APPLICANT_EMAIL}
    )
    assert response.status_code == 200
    status = response.json()["email_status"]
    assert status.startswith("send failed: OSError")
    [path] = outbox_files()  # the .eml is kept
    assert read_audit_log()[0]["email_status"] == status
    # The password never reaches the audit log, the .eml or the reply.
    assert SMTP_PASSWORD not in main.AUDIT_LOG.read_text(encoding="utf-8")
    assert SMTP_PASSWORD.encode() not in path.read_bytes()
    assert SMTP_PASSWORD not in response.text


# ---------- Trusted band, duplicates, outbox names, audit log safety ----------


def test_spoofed_band_is_rejected(client):
    client.post("/score", json={"id": "900003"})  # scored as Decline
    body = {
        "applicant_id": "900003",
        "band": "Approve",
        "action": "accept",
        "email": APPLICANT_EMAIL,
    }
    response = client.post("/decision", json=body)
    assert response.status_code == 400
    assert "Decline" in response.json()["detail"]
    assert not main.AUDIT_LOG.exists()
    assert outbox_files() == []


def test_scored_decision_is_marked_verified(client):
    score_then_decide(client, "900003", {"action": "accept"})
    row = read_audit_log()[0]
    assert row["band_check"] == "verified"
    assert row["model_band"] == "Decline"
    assert row["final_band"] == "Decline"


def test_override_still_needs_a_reason_with_the_stored_band(client):
    decision = {"action": "override", "new_band": "Approve", "reason": " "}
    assert score_then_decide(client, "900003", decision).status_code == 400
    decision = {"action": "override", "new_band": "Decline", "reason": "x"}
    assert score_then_decide(client, "900003", decision).status_code == 400


def test_unscored_decision_is_recorded_as_unverified_without_email(client):
    body = {
        "applicant_id": "never-scored",
        "band": "Decline",
        "action": "accept",
        "email": APPLICANT_EMAIL,
    }
    response = client.post("/decision", json=body)
    assert response.status_code == 200
    assert response.json()["band_check"] == "unverified"
    row = read_audit_log()[0]
    assert row["band_check"] == "unverified"
    assert row["email_status"].startswith("none: unverified")
    assert outbox_files() == []


def test_batch_with_repeated_ids_is_rejected(client):
    content = "id,loan_amnt\n900003,30000\n900001,5000\n900003,1000\n"
    response = client.post("/batch", files={"file": ("a.csv", content, "text/csv")})
    assert response.status_code == 400
    assert "900003" in response.json()["detail"]
    assert main.scored_results == {}


def test_two_decisions_in_the_same_instant_keep_both_emails(client, monkeypatch):
    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 30, 12, 0, 0, 123456)

    monkeypatch.setattr(email_out, "datetime", FrozenClock)
    client.post("/score", json={"id": "900003"})
    body = {
        "applicant_id": "900003",
        "model_id": "lightgbm",
        "band": "Decline",
        "action": "accept",
        "email": APPLICANT_EMAIL,
    }
    first = client.post("/decision", json=body).json()["email_file"]
    second = client.post("/decision", json=body).json()["email_file"]
    assert first != second
    assert len(outbox_files()) == 2
    assert [row["email_file"] for row in read_audit_log()] == [first, second]


def test_audit_log_that_cannot_be_written_sends_nothing(client, monkeypatch):
    folder_in_the_way = main.AUDIT_LOG.parent / "locked_log"
    folder_in_the_way.mkdir()
    monkeypatch.setattr(main, "AUDIT_LOG", folder_in_the_way)
    client.post("/score", json={"id": "900003"})
    body = {
        "applicant_id": "900003",
        "model_id": "lightgbm",
        "band": "Decline",
        "action": "accept",
        "email": APPLICANT_EMAIL,
    }
    response = client.post("/decision", json=body)
    assert response.status_code == 500
    assert "nothing was recorded or sent" in response.json()["detail"]
    assert outbox_files() == []


def test_parallel_decisions_all_reach_the_log(client):
    body = {"applicant_id": "1", "band": "Review", "action": "accept"}
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(
            pool.map(lambda _: client.post("/decision", json=body), range(24))
        )
    assert all(reply.status_code == 200 for reply in replies)
    rows = read_audit_log()
    assert len(rows) == 24
    assert all(row["action"] == "accept" for row in rows)


@pytest.mark.parametrize(
    "address",
    [
        "a,b@example.com",
        "a@example.com;b@example.com",
        "<a@example.com>",
        '"a"@example.com',
        "a@exam(ple).com",
    ],
)
def test_email_with_separators_is_rejected_by_the_api(client, address):
    response = score_then_decide(
        client, "900003", {"action": "accept", "email": address}
    )
    assert response.status_code == 400
    assert outbox_files() == []


def make_decision_records(folder):
    """Fake audit logs, outbox emails and some other files in folder. Returns the other files."""
    (folder / "audit_log.csv").write_text("timestamp\n", encoding="utf-8")
    outbox = folder / "outbox"
    outbox.mkdir()
    (outbox / "20261130-120000-000001_A1.eml").write_text("email 1", encoding="utf-8")
    (outbox / "20261130-120000-000002_A2.eml").write_text("email 2", encoding="utf-8")
    (folder / "logs").mkdir()
    other_files = [
        folder / "logs" / "x.log",
        folder / "notes.eml",  # an email outside the outbox
        folder / "audit_log_notes.csv",
        folder / "audit_log.old.csv",
    ]
    for path in other_files:
        path.write_text("keep me", encoding="utf-8")
    return other_files


def test_clear_decision_records_removes_only_the_records(tmp_path):
    other_files = make_decision_records(tmp_path)
    removed = main.clear_decision_records()
    assert removed == ["audit_log.csv", "outbox/ (2 emails)"]
    assert not (tmp_path / "audit_log.csv").exists()
    assert not (tmp_path / "outbox").exists()
    for path in other_files:
        assert path.read_text(encoding="utf-8") == "keep me"


def test_clear_decision_records_keeps_other_files_in_the_outbox(tmp_path):
    make_decision_records(tmp_path)
    (tmp_path / "outbox" / "readme.txt").write_text("keep me", encoding="utf-8")
    removed = main.clear_decision_records()
    assert "outbox/ (2 emails)" in removed
    assert list((tmp_path / "outbox").iterdir()) == [tmp_path / "outbox" / "readme.txt"]


def test_clear_decision_records_with_nothing_there(tmp_path):
    assert main.clear_decision_records() == []


def test_clear_decision_records_never_raises(tmp_path, monkeypatch, capsys):
    make_decision_records(tmp_path)

    def locked(path):
        raise PermissionError("open in Excel")

    monkeypatch.setattr(Path, "unlink", locked)
    assert main.clear_decision_records() == []
    assert "Could not delete audit_log.csv (PermissionError)" in capsys.readouterr().out
    assert (tmp_path / "audit_log.csv").exists()


def test_start_and_stop_clear_the_records_when_the_flag_is_on(
    client, monkeypatch, capsys
):
    assert settings.load_settings()["clear_on_shutdown"] is True  # config default
    folder = main.AUDIT_LOG.parent
    make_decision_records(folder)
    with client:
        # Leftovers from a killed app are gone at start.
        assert not main.AUDIT_LOG.exists()
        assert not email_out.OUTBOX.exists()
        score_then_decide(
            client, "900001", {"action": "accept", "email": APPLICANT_EMAIL}
        )
        assert main.AUDIT_LOG.exists()
        assert len(outbox_files()) == 1
    assert not main.AUDIT_LOG.exists()
    assert not email_out.OUTBOX.exists()
    printed = capsys.readouterr().out
    assert "Cleared decision records: audit_log.csv" in printed
    assert "Cleared decision records: audit_log.csv, outbox/ (1 email)" in printed
    assert (folder / "logs" / "x.log").exists()


def test_nothing_is_cleared_when_the_flag_is_off(client, monkeypatch):
    settings.save_changes({"clear_on_shutdown": False}, "test: keep the records")
    make_decision_records(main.AUDIT_LOG.parent)
    with client:
        pass
    assert main.AUDIT_LOG.exists()
    assert len(outbox_files()) == 2


# ---------- Request more information ----------


def test_request_info_emails_exactly_the_missing_items(client):
    decision = {"action": "request_info", "email": APPLICANT_EMAIL}
    response = score_then_decide(client, "900004", decision)
    assert response.status_code == 200
    assert response.json()["final_band"] == "Review"
    [path] = outbox_files()
    message = read_eml(path)
    assert message["Subject"] == "More information needed for your loan application"
    body = message.get_content()
    listed = [line[2:] for line in body.splitlines() if line.startswith("- ")]
    assert listed == MISSING_ITEMS
    row = read_audit_log()[0]
    assert row["action"] == "request_info"
    assert row["final_band"] == "Review"
    assert row["band_check"] == "verified"


@pytest.mark.parametrize("applicant_id", ["900002", "900003"])
def test_request_info_only_for_a_review_with_missing_data(client, applicant_id):
    decision = {"action": "request_info", "email": APPLICANT_EMAIL}
    response = score_then_decide(client, applicant_id, decision)
    assert response.status_code == 400
    assert outbox_files() == []
    assert not main.AUDIT_LOG.exists()


def test_request_info_needs_a_scored_result_and_an_email(client):
    unscored = {"applicant_id": "900004", "band": "Review", "action": "request_info",
                "email": APPLICANT_EMAIL}  # fmt: skip
    assert client.post("/decision", json=unscored).status_code == 400
    no_email = score_then_decide(client, "900004", {"action": "request_info"})
    assert no_email.status_code == 400
    assert outbox_files() == []


def test_accept_of_review_with_missing_data_still_sends_nothing(client):
    score_then_decide(client, "900004", {"action": "accept", "email": APPLICANT_EMAIL})
    assert outbox_files() == []


# ---------- Manager control panel ----------


def change(client, pin=None, **fields):
    headers = {"X-Manager-PIN": pin} if pin is not None else {}
    body = {"reason": "test change", **fields}
    return client.post("/settings", json=body, headers=headers)


@pytest.mark.parametrize(
    "fields",
    [
        {"risk_appetite": 0.03},
        {"risk_appetite": 0.13},
        {"risk_appetite": 0.061},  # not a 0.5% step
        {"decline_cut": 0.29},
        {"decline_cut": 0.61},
        {"max_dti": 29},
        {"max_dti": 61},
        {"max_loan_to_income": 0.1},
        {"max_loan_to_income": 1.1},
        {"default_model": "not_a_model"},
    ],
)
def test_settings_out_of_bounds_are_rejected(client, fields):
    response = change(client, **fields)
    assert response.status_code == 400
    assert not settings.SETTINGS_FILE.exists()


def test_settings_change_needs_a_reason(client):
    response = client.post("/settings", json={"reason": "  ", "risk_appetite": 0.06})
    assert response.status_code == 400
    assert not settings.SETTINGS_FILE.exists()


def test_decline_cut_must_be_above_every_approve_cut(client, monkeypatch):
    # Pretend one model approves below 0.35 at this risk appetite.
    monkeypatch.setattr(settings, "approve_cut", lambda *args, **kwargs: 0.35)
    response = change(client, decline_cut=0.30)
    assert response.status_code == 400
    assert "above the approve cut" in response.json()["detail"]
    assert change(client, decline_cut=0.36).status_code == 200


def test_wrong_pin_is_rejected_when_a_pin_is_set(client, monkeypatch):
    monkeypatch.setenv("MANAGER_PIN", "4821")
    assert client.get("/settings").json()["pin_required"] is True
    assert change(client, risk_appetite=0.06).status_code == 403
    assert change(client, pin="1111", risk_appetite=0.06).status_code == 403
    assert not settings.SETTINGS_FILE.exists()
    assert change(client, pin="4821", risk_appetite=0.06).status_code == 200


def test_no_pin_set_means_open_panel(client):
    reply = client.get("/settings").json()
    assert reply["pin_required"] is False
    assert set(reply["curves"]) == set(settings.model_ids())
    assert change(client, risk_appetite=0.06).status_code == 200


def test_change_is_versioned_and_logged_with_the_reason(client):
    reply = change(client, risk_appetite=0.06, max_dti=40).json()
    assert reply["settings"]["version"] == 1
    assert reply["settings"]["risk_appetite"] == 0.06
    with open(settings.SETTINGS_LOG, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["field"] for row in rows] == ["risk_appetite", "max_dti"]
    assert rows[0]["old_value"] == "0.08" and rows[0]["new_value"] == "0.06"
    assert rows[0]["reason"] == "test change" and rows[0]["version"] == "1"


def test_reset_restores_the_defaults(client):
    change(client, risk_appetite=0.06, use_llm=False)
    reply = client.post("/settings/reset", json={"reason": "back to normal"}).json()
    defaults = settings.default_settings()
    for field in settings.FIELDS:
        assert reply["settings"][field] == defaults[field]
    assert reply["settings"]["version"] == 2
    assert reply["recent_changes"][0]["reason"].endswith("back to normal")


def test_audit_row_records_the_settings_version(client):
    change(client, risk_appetite=0.06)
    score_then_decide(client, "900001", {"action": "accept"})
    assert read_audit_log()[0]["settings_version"] == "1"


def test_settings_are_not_cleared_at_shutdown(client):
    change(client, risk_appetite=0.06)
    main.clear_decision_records()
    assert settings.SETTINGS_FILE.exists() and settings.SETTINGS_LOG.exists()


def test_models_default_follows_the_manager_setting(client):
    assert change(client, default_model="mlp").status_code == 200
    assert client.get("/models").json()["default"] == "mlp"


def test_audit_log_cells_cannot_run_as_formulas(client):
    decision = {
        "action": "override",
        "new_band": "Decline",
        "reason": "=1+1 looks risky",
    }
    score_then_decide(client, "900001", decision)
    assert read_audit_log()[0]["reason"] == "'=1+1 looks risky"


def test_batch_download_cells_cannot_run_as_formulas(client):
    upload = "id,loan_amnt\n=1+1,1000\n"
    files = {"file": ("batch.csv", upload, "text/csv")}
    assert client.post("/batch", files=files).status_code == 200
    rows = list(csv.DictReader(io.StringIO(client.get("/batch/download").text)))
    assert rows[0]["applicant_id"] == "'=1+1"
