"""Manager settings applied to scoring and email (control panel)."""

import csv
import json
import threading
from email.message import EmailMessage

from credit_copilot import email_out, llm_outputs, pipeline, settings

APPLICANT = {
    "id": 7, "loan_amnt": 10000, "term": " 36 months", "emp_length": "5 years",
    "home_ownership": "RENT", "annual_inc": 100000, "verification_status": "Verified",
    "purpose": "debt_consolidation", "dti": 8, "delinq_2yrs": 0, "fico_range_low": 775,
    "fico_range_high": 779, "earliest_cr_line": "Jan-2000", "inq_last_6mths": 0, "open_acc": 10,
    "pub_rec": 0, "revol_bal": 5000, "revol_util": 20, "total_acc": 20, "mort_acc": 1,
    "pub_rec_bankruptcies": 0, "application_type": "Individual", "issue_d": "2015-06-01",
}  # fmt: skip


def borderline_model(monkeypatch, probability=0.10):
    """Every real model scores this probability, with no reasons."""

    def fake_model_score(model_id, features_table):
        return probability, []

    monkeypatch.setattr(pipeline, "model_score", fake_model_score)


def test_risk_appetite_changes_the_band_of_a_borderline_applicant(monkeypatch):
    borderline_model(monkeypatch)
    before = pipeline.score_applicant(APPLICANT, use_llm=False, model_id="lightgbm")
    # LightGBM approves below 0.1268 at 8%, so 0.10 is an Approve.
    assert before["band"] == "Approve" and before["settings_version"] == 0
    assert before["approve_cut"] == 0.1268 and before["risk_appetite"] == 0.08

    settings.save_changes({"risk_appetite": 0.06}, "tighter appetite")
    after = pipeline.score_applicant(APPLICANT, use_llm=False, model_id="lightgbm")
    # At 6% the cut is 0.0925, so the same 0.10 goes to Review.
    assert after["band"] == "Review" and after["settings_version"] == 1
    assert after["approve_cut"] == 0.0925


def test_override_limits_come_from_the_settings(monkeypatch):
    borderline_model(monkeypatch, probability=0.05)
    settings.save_changes({"max_dti": 30}, "stricter DTI")
    result = pipeline.score_applicant({**APPLICANT, "dti": 35}, use_llm=False)
    assert (
        result["band"] == "Review" and "above the limit of 30" in result["rule_fired"]
    )


def test_llm_switch_off_means_template_text(monkeypatch):
    borderline_model(monkeypatch)

    def no_llm(prompt):
        raise AssertionError("the LLM must not be called")

    monkeypatch.setattr(llm_outputs, "call_llm", no_llm)
    monkeypatch.setattr(llm_outputs, "open_cache", dict)
    settings.save_changes({"use_llm": False}, "LLM provider outage")
    result = pipeline.score_applicant(APPLICANT, use_llm=True, model_id="lightgbm")
    assert result["text"]["source"] == "template"


def test_email_switch_off_means_outbox_only_even_with_smtp(monkeypatch):
    for name in email_out.SMTP_SETTINGS:
        monkeypatch.setenv(name, "587" if name == "SMTP_PORT" else "x")
    opened = []
    monkeypatch.setattr(email_out.smtplib, "SMTP", lambda *a, **k: opened.append(a))
    settings.save_changes({"send_email": False}, "demo day, no real mail")
    message = EmailMessage()
    message.set_content("Hello.")
    assert email_out.send_email(message) == "outbox only: sending switched off"
    assert opened == []


def test_versions_keep_going_up_after_settings_json_is_deleted():
    settings.save_changes({"risk_appetite": 0.06}, "first")
    settings.SETTINGS_FILE.unlink()
    saved = settings.save_changes({"risk_appetite": 0.07}, "second")
    assert saved["version"] == 2


# ---------- Parallel saves, hand edits, rounding, batches, CSV ----------

PARALLEL_CHANGES = [
    {"risk_appetite": 0.07},
    {"decline_cut": 0.45},
    {"max_dti": 40},
    {"max_loan_to_income": 0.6},
    {"default_model": "mlp"},
    {"use_llm": False},
    {"send_email": False},
    {"clear_on_shutdown": False},
]


def read_settings_log():
    with open(settings.SETTINGS_LOG, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_parallel_saves_of_different_fields_keep_every_change():
    """20 rounds of 8 managers saving 8 different fields at the same moment."""
    defaults = settings.default_settings()
    for _ in range(20):
        settings.SETTINGS_FILE.unlink(missing_ok=True)
        settings.SETTINGS_LOG.unlink(missing_ok=True)
        start = threading.Barrier(len(PARALLEL_CHANGES))

        def save(changes, barrier):
            barrier.wait()
            settings.save_changes(changes, "parallel test")

        threads = [
            threading.Thread(target=save, args=(changes, start))
            for changes in PARALLEL_CHANGES
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        final = settings.load_settings()
        for changes in PARALLEL_CHANGES:
            for field, value in changes.items():
                assert final[field] == value
        assert final["version"] == len(PARALLEL_CHANGES)
        rows = read_settings_log()
        # One row per requested field, each from the default value: nothing reverted.
        assert sorted(row["field"] for row in rows) == sorted(settings.FIELDS)
        for row in rows:
            assert row["old_value"] == str(defaults[row["field"]])


def test_hand_edited_settings_fall_back_to_the_default_per_field(capsys):
    edited = {"version": 3, "max_dti": 500, "send_email": "yes", "use_llm": False,
              "default_model": "nonsense", "risk_appetite": 0.06}  # fmt: skip
    settings.SETTINGS_FILE.write_text(json.dumps(edited), encoding="utf-8")
    loaded = settings.load_settings()
    defaults = settings.default_settings()
    assert loaded["max_dti"] == defaults["max_dti"]
    assert loaded["send_email"] is True
    assert loaded["default_model"] == defaults["default_model"]
    assert loaded["use_llm"] is False and loaded["risk_appetite"] == 0.06
    assert loaded["version"] == 3
    printed = capsys.readouterr().out
    assert "max_dti must be between" in printed and "send_email must be" in printed


def test_limits_are_rounded_on_save():
    saved = settings.save_changes(
        {"max_dti": 40.04, "max_loan_to_income": 0.5549}, "rounding"
    )
    assert saved["max_dti"] == 40.0 and saved["max_loan_to_income"] == 0.55


def test_a_batch_uses_one_settings_version(monkeypatch):
    borderline_model(monkeypatch)
    real_load = settings.load_settings
    calls = []

    def changing_load():
        """Every read returns a newer version, as if a manager saved during the batch."""
        calls.append(1)
        return {**real_load(), "version": len(calls)}

    monkeypatch.setattr(settings, "load_settings", changing_load)
    results = pipeline.score_batch([APPLICANT] * 3, use_llm=False, model_id="lightgbm")
    assert len({result["settings_version"] for result in results}) == 1


def test_settings_log_cells_cannot_run_as_formulas():
    settings.save_changes({"risk_appetite": 0.06}, '=HYPERLINK("http://example.com")')
    row = read_settings_log()[0]
    assert row["reason"] == '\'=HYPERLINK("http://example.com")'
    assert settings.csv_safe("-5") == "'-5" and settings.csv_safe("@x") == "'@x"
    assert settings.csv_safe(0.06) == 0.06 and settings.csv_safe("fine") == "fine"
