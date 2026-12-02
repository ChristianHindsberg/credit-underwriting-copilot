"""FastAPI back end for Trident Financial, the Credit Underwriting Copilot.

All scoring goes through credit_copilot.pipeline (model, rules and LLM text). This file only moves
data between the browser and the pipeline, checks which of the selectable models to use, keeps the
last batch for download, and writes every human decision to audit_log.csv. After a decision it saves
the applicant's decision email to the outbox (and sends it when SMTP is set up, see email_out.py).
The front end in web/ is served at "/".

When clear_on_shutdown is on (config.yaml default, or the manager's setting), the audit log and the
outbox are deleted when the app stops, and again at the next start in case the app was killed without
a clean stop. The manager settings (settings.json, settings_log.csv) are never cleared.

The control panel (/settings) lets a manager change the risk appetite and other settings, see
credit_copilot/settings.py. When the MANAGER_PIN environment variable is set, every change must send
it in the X-Manager-PIN header.
"""

import contextlib
import csv
import hmac
import io
import os
import threading
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from credit_copilot import email_out, pipeline, prepare_data, settings
from credit_copilot.decide import ROOT, load_config

CONFIG = load_config()
AUDIT_LOG = ROOT / CONFIG["paths"]["audit_log"]
SAMPLES = ROOT / CONFIG["paths"]["samples"]

BANDS = ["Approve", "Review", "Decline"]
# The fields of an application as received. /examples returns only these, never the true label
# (default) or the stored model_probability from sample_applicants.csv.
APPLICATION_COLUMNS = ["id", "issue_d", *prepare_data.ALLOWED_COLUMNS]
AUDIT_COLUMNS = [
    "timestamp",
    "applicant_id",
    "model_id",
    "model_band",
    "action",
    "final_band",
    "reason",
    "band_check",
    "email_to",
    "email_status",
    "email_file",
    "settings_version",
]
DOWNLOAD_COLUMNS = [
    "applicant_id",
    "model_id",
    "model_name",
    "default_probability",
    "band",
    "rule_fired",
    "overrides",
    "reason_1",
    "reason_2",
    "reason_3",
    "text_kind",
    "text_source",
    "text_body",
]

audit_lock = threading.Lock()  # one decision at a time writes to audit_log.csv


def delete_file(path):
    """Delete one file. Returns True if it was deleted, never raises."""
    try:
        path.unlink()
        return True
    except OSError as error:
        print(
            f"Could not delete {path.name} ({type(error).__name__}). "
            "Close it if it is open in another program.",
            flush=True,
        )
        return False


def clear_decision_records():
    """Delete the decision records: audit_log.csv and the emails in the outbox.

    Only those files are touched. In the outbox only the .eml files are deleted, and the folder
    itself only once it is empty. Returns a list of what was removed. Never raises: a file that
    cannot be deleted (for example while open in Excel) is skipped with a short message.
    """
    removed = []
    with audit_lock:
        if AUDIT_LOG.is_file() and delete_file(AUDIT_LOG):
            removed.append(AUDIT_LOG.name)

        outbox = email_out.OUTBOX
        if outbox.is_dir():
            deleted_emails = 0
            for path in outbox.glob("*.eml"):
                if path.is_file() and delete_file(path):
                    deleted_emails += 1
            # rmdir only works when the folder is empty; otherwise the folder stays.
            with contextlib.suppress(OSError):
                outbox.rmdir()
            if deleted_emails > 0 or not outbox.exists():
                word = "email" if deleted_emails == 1 else "emails"
                removed.append(f"{outbox.name}/ ({deleted_emails} {word})")
    return removed


def clear_and_report():
    removed = clear_decision_records()
    if removed:
        print("Cleared decision records: " + ", ".join(removed), flush=True)
    else:
        print("Cleared decision records: nothing to clear", flush=True)


def should_clear():
    """The manager's clear_on_shutdown setting (config.yaml default when nothing is saved)."""
    return settings.load_settings()["clear_on_shutdown"]


@asynccontextmanager
async def lifespan(_app):
    """Clear the decision records at start and at a clean stop, when the settings say so.

    The start clear is a backstop: closing the terminal or killing the process skips the stop code.
    """
    if should_clear():
        clear_and_report()
    yield
    if should_clear():
        clear_and_report()


app = FastAPI(title="Trident Financial: Credit Underwriting Copilot", lifespan=lifespan)
batches = {}  # model_id -> results of the last batch scored with that model
latest_batch_model = None  # model_id of the most recent batch
# (model_id, applicant_id) -> last result, so /decision can write the email from the model's
# own text and reasons rather than from whatever the browser sends.
scored_results = {}


Band = Literal["Approve", "Review", "Decline"]


class Decision(BaseModel):
    applicant_id: str
    model_id: str = ""
    band: Band
    action: Literal["accept", "override", "request_info"]
    new_band: Band | None = None
    reason: str = ""
    email: str = ""  # optional applicant email address


def read_csv_rows(text):
    """Read CSV text into a list of dicts. Empty cells become None."""
    rows = csv.DictReader(io.StringIO(text))
    return [
        {key: (value if value != "" else None) for key, value in row.items()}
        for row in rows
    ]


def choose_model(model_id):
    """Return the requested model id, or the manager's default when none is given.

    Unknown ids get a 400.
    """
    if model_id is None:
        return settings.load_settings()["default_model"]
    known = settings.model_ids()
    if model_id not in known:
        raise HTTPException(
            400, f"Unknown model_id '{model_id}'. Choose one of: {', '.join(known)}."
        )
    return model_id


@app.get("/models")
def models():
    """The selectable models (top 4 on validation) and the default one (the manager's choice)."""
    return {**settings.model_index(), "default": choose_model(None)}


@app.post("/score")
def score(applicant: dict, use_llm: bool = True, model_id: str | None = None):
    """Score one applicant typed into the form. A typed-in applicant gets an id from the clock."""
    model_id = choose_model(model_id)
    if not applicant.get("id"):
        applicant["id"] = "manual-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result = pipeline.score_applicant(applicant, use_llm=use_llm, model_id=model_id)
    scored_results[(result["model_id"], result["applicant_id"])] = result
    return result


def batch_rows(text):
    """The rows of an uploaded CSV, each with an id ("row-3" when blank). Repeated ids are a 400."""
    rows = read_csv_rows(text)
    for number, row in enumerate(rows, start=1):
        if not row.get("id"):
            row["id"] = f"row-{number}"
    counts = Counter(str(row["id"]).strip() for row in rows)
    repeated = sorted(applicant_id for applicant_id, n in counts.items() if n > 1)
    if repeated:
        raise HTTPException(
            400,
            "Each applicant id may appear only once in a batch. Repeated: "
            + ", ".join(repeated[:10]),
        )
    return rows


@app.post("/batch")
async def batch(file: UploadFile, use_llm: bool = True, model_id: str | None = None):
    """Score every row of an uploaded CSV and keep the results for download.

    An optional `email` column is taken out before scoring (the model never sees it) and put
    back on each result, so the decision screen can email the applicant.
    """
    global latest_batch_model
    model_id = choose_model(model_id)
    try:
        text = (await file.read()).decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "Save the CSV as UTF-8.") from None
    rows = batch_rows(text)
    emails = [(row.pop("email", None) or "").strip() for row in rows]
    results = pipeline.score_batch(rows, use_llm=use_llm, model_id=model_id)
    for result, email in zip(results, emails, strict=True):
        result["email"] = email
        scored_results[(result["model_id"], result["applicant_id"])] = result
    batches[model_id] = results
    latest_batch_model = model_id
    return {"results": results}


def download_row(result):
    """Flatten one result dict into one CSV row."""
    reasons = [f"{r['code']} {r['label']}" for r in result["reasons"]] + ["", "", ""]
    return {
        "applicant_id": result["applicant_id"],
        "model_id": result["model_id"],
        "model_name": result["model_name"],
        "default_probability": result["default_probability"],
        "band": result["band"],
        "rule_fired": result["rule_fired"],
        "overrides": "; ".join(result["overrides"]),
        "reason_1": reasons[0],
        "reason_2": reasons[1],
        "reason_3": reasons[2],
        "text_kind": result["text"]["kind"],
        "text_source": result["text"]["source"],
        "text_body": result["text"]["body"],
    }


@app.get("/batch/download")
def batch_download(model_id: str | None = None):
    """Return the last batch as a CSV file: the most recent one, or the last one for model_id."""
    model_id = latest_batch_model if model_id is None else choose_model(model_id)
    if model_id not in batches:
        raise HTTPException(404, "No batch has been scored with this model yet.")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=DOWNLOAD_COLUMNS)
    writer.writeheader()
    for result in batches[model_id]:
        row = download_row(result)
        # Text a spreadsheet could run as a formula is written with a leading quote.
        writer.writerow({key: settings.csv_safe(value) for key, value in row.items()})
    headers = {"Content-Disposition": 'attachment; filename="batch_results.csv"'}
    return Response(out.getvalue(), media_type="text/csv", headers=headers)


def decision_email(result, action, final_band, email_to):
    """Save (and maybe send) the applicant's email. Returns (status, file, message or None).

    A Review gets no email, except the information request a person asked for.
    """
    if not email_to:
        return "none: no email address", "", None
    if final_band == "Review" and action != "request_info":
        return "none: Review is not a final decision", "", None
    if result is None:
        return "none: unverified, score the applicant again to email", "", None
    applicant_id = result["applicant_id"]
    if action == "request_info":
        text = email_out.info_request_text(result["missing_info"])
        subject = email_out.INFO_REQUEST_SUBJECT
    else:
        text = email_out.applicant_text(result, action, final_band)
        subject = email_out.SUBJECT
    message = email_out.build_email(email_to, applicant_id, text, subject)
    path = email_out.save_to_outbox(message, applicant_id)
    status = email_out.send_email(message)
    try:
        file_name = path.relative_to(ROOT).as_posix()
    except ValueError:  # an outbox outside the repo (tests)
        file_name = path.as_posix()
    return status, file_name, message


def check_decision(choice, result, model_band, email_to):
    """Check that the action is allowed and return the final band. Raises a 400 if not."""
    if choice.action == "request_info":
        if result is None:
            raise HTTPException(
                400, "Score the applicant again before requesting more information."
            )
        if model_band != "Review" or not result["missing_info"]:
            raise HTTPException(
                400,
                "More information can only be requested for a Review result with "
                "missing information.",
            )
        if not email_to:
            raise HTTPException(
                400, "A request for more information needs an email address."
            )
        return "Review"
    if choice.action == "override":
        if not choice.reason.strip():
            raise HTTPException(400, "An override needs a written reason.")
        if choice.new_band is None:
            raise HTTPException(400, "An override needs a new band.")
        if choice.new_band == model_band:
            raise HTTPException(400, "An override must change the band.")
        return choice.new_band
    return model_band


def open_audit_log():
    """Open audit_log.csv for appending. Returns (file, is_new_file); a failure is a 500."""
    is_new_file = not AUDIT_LOG.exists()
    try:
        return open(AUDIT_LOG, "a", newline="", encoding="utf-8"), is_new_file
    except OSError as error:
        raise HTTPException(
            500,
            f"Could not write audit_log.csv ({type(error).__name__}), so nothing was "
            "recorded or sent. Close the file if it is open in another program.",
        ) from error


@app.post("/decision")
def decision(choice: Decision):
    """Record an accept or override in audit_log.csv. An override needs a written reason.

    The model band is taken from the result the server scored, not from the browser; a different
    band is rejected. If the result is not in memory (for example after a restart) the decision is
    still recorded, marked "unverified", and no email is made.

    If an email address is given and the final band is Approve or Decline, the decision email is
    saved to the outbox and sent when SMTP is set up. The audit log is opened first, so nothing is
    sent if the decision cannot be recorded. A failed send never stops the decision.

    The action "request_info" keeps the band at Review and emails the applicant a fixed request
    for the missing information. It is only allowed for a Review result the server scored that
    has missing information (result["missing_info"]), and it needs an email address.
    """
    model_id = choose_model(choice.model_id or None)
    email_to = choice.email.strip()
    if email_to and not email_out.looks_like_email(email_to):
        raise HTTPException(400, f"'{email_to}' is not a valid email address.")
    result = scored_results.get((model_id, choice.applicant_id))
    if result is None:
        model_band, band_check = choice.band, "unverified"
        # The current settings version for an unverified row.
        scored_version = settings.load_settings()["version"]
    else:
        model_band, band_check = result["band"], "verified"
        scored_version = result["settings_version"]
        if choice.band != model_band:
            raise HTTPException(
                400,
                f"The band sent ({choice.band}) is not the scored band ({model_band}).",
            )
    final_band = check_decision(choice, result, model_band, email_to)

    with audit_lock:
        # Opened before the email is made, so nothing is sent if the log cannot be written.
        log_file, is_new_file = open_audit_log()
        with log_file:
            email_status, email_file, message = decision_email(
                result, choice.action, final_band, email_to
            )
            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "applicant_id": choice.applicant_id,
                "model_id": model_id,
                "model_band": model_band,
                "action": choice.action,
                "final_band": final_band,
                "reason": choice.reason.strip(),
                "band_check": band_check,
                "email_to": email_to,
                "email_status": email_status,
                "email_file": email_file,
                "settings_version": scored_version,
            }
            writer = csv.DictWriter(log_file, fieldnames=AUDIT_COLUMNS)
            if is_new_file:
                writer.writeheader()
            # Text a spreadsheet could run as a formula is written with a leading quote.
            writer.writerow(
                {key: settings.csv_safe(value) for key, value in row.items()}
            )
    reply = {
        "band_check": band_check,
        "saved": True,
        "final_band": final_band,
        "email_to": email_to,
        "email_status": email_status,
        "email_file": email_file,
    }
    if message is not None:
        reply["email_subject"] = message["Subject"]
        reply["email_body"] = message.get_content()
    return reply


def clean_number_text(value):
    """Turn "42000.0" into "42000" so the form shows whole numbers. Real decimals and text stay as they are."""
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return str(int(number))
    return value


@app.get("/examples")
def examples():
    """Return one example applicant per band (application fields only) from sample_applicants.csv."""
    rows = read_csv_rows(SAMPLES.read_text(encoding="utf-8-sig"))
    found = {}
    for row in rows:
        band = row.get("example_band")
        is_example = str(row.get("is_example", "")).lower() in ["1", "true", "yes"]
        if is_example and band in BANDS and band not in found:
            found[band] = {
                column: clean_number_text(row.get(column))
                for column in APPLICATION_COLUMNS
            }
    return {
        "examples": [
            {"band": band, "applicant": found[band]} for band in BANDS if band in found
        ]
    }


# ---------- Manager control panel ----------


class SettingsChange(BaseModel):
    """The fields to change (any subset) and the manager's reason. Unknown fields are a 422."""

    model_config = ConfigDict(extra="forbid")
    reason: str
    risk_appetite: float | None = None
    decline_cut: float | None = None
    max_dti: float | None = None
    max_loan_to_income: float | None = None
    default_model: str | None = None
    use_llm: bool | None = None
    send_email: bool | None = None
    clear_on_shutdown: bool | None = None


class SettingsReset(BaseModel):
    reason: str


def check_manager_pin(pin):
    """When MANAGER_PIN is set, the header must match it (constant-time compare)."""
    expected = os.environ.get("MANAGER_PIN", "")
    if not expected:
        return
    if not hmac.compare_digest((pin or "").encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(403, "Wrong manager PIN.")


def settings_reply():
    """Everything the control panel shows: active settings, defaults, bounds and risk curves."""
    curves = {}
    for model_id in settings.model_ids():
        curve = settings.load_curve(model_id)
        curves[model_id] = {
            "display_name": curve["display_name"],
            "default_thresholds": curve["default_thresholds"],
            "approve_rows": curve["approve_rows"],
            "decline_rows": curve["decline_rows"],
        }
    return {
        "settings": settings.load_settings(),
        "defaults": settings.default_settings(),
        "limits": settings.NUMBER_LIMITS,
        "models": settings.model_ids(),
        "curves": curves,
        "pin_required": bool(os.environ.get("MANAGER_PIN")),
        "recent_changes": settings.read_log(),
    }


@app.get("/settings")
def get_settings():
    """The control panel data. Reading needs no PIN; every change does (when one is set)."""
    return settings_reply()


@app.post("/settings")
def change_settings(
    change: SettingsChange, x_manager_pin: str | None = Header(default=None)
):
    """Save the changed fields as a new settings version and log each change with the reason."""
    check_manager_pin(x_manager_pin)
    changes = change.model_dump(exclude={"reason"}, exclude_none=True)
    try:
        settings.save_changes(changes, change.reason)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return settings_reply()


@app.post("/settings/reset")
def reset_settings(
    reset: SettingsReset, x_manager_pin: str | None = Header(default=None)
):
    """Go back to the validated defaults in config.yaml (logged as a new version)."""
    check_manager_pin(x_manager_pin)
    try:
        settings.reset_to_defaults(reset.reason)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return settings_reply()


# Serve the front end last, so the API routes above take priority.
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
