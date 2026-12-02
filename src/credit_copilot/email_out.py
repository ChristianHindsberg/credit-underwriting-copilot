"""Write the decision email to the applicant after a person has decided.

The email is always saved to the outbox folder as an .eml file. It is only sent for real when the
manager has not switched sending off in the control panel (settings.py) and the
SMTP settings are in environment variables (SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD and
optional SMTP_FROM). The password is only read from the environment and never written anywhere.

Which text goes to the applicant:
- Any final Approve (accepted or overridden): the fixed APPROVAL_LETTER below. The approval note
  on the screen is an internal note for the loan file (probability, reason codes), so it is
  never sent.
- Accept of Decline: the decline letter as shown in the app (code-inserted reasons, the
  "What you can do" advice checked by the guardrails, and the Equal Credit Opportunity Act
  notice).
- Override to Decline: the drafted text was written for another band, so the template decline
  letter is used instead, still with the model's reasons inserted by code and the fixed tips
  (FALLBACK_TIPS in llm_outputs.py) as the advice. The LLM is not called again.
- Review is not a final decision, so accepting it never sends an email. The underwriter memo is
  never sent. The one email a Review can get is the information request (info_request_text),
  sent only when a person clicks "Request more information" for a result with missing data.
- The email version of a decline letter drops the internal reason codes such as "(R05)"; the
  letter on screen keeps them. The applicant never sees the default probability.
"""

import os
import re
import smtplib
import ssl
from datetime import datetime
from email.message import EmailMessage
from email.utils import formataddr, formatdate

from credit_copilot import settings
from credit_copilot.decide import ROOT, load_config
from credit_copilot.llm_outputs import compose_body, template_parts

EMAIL_SETTINGS = load_config()["email"]
OUTBOX = ROOT / EMAIL_SETTINGS["outbox"]
SUBJECT = "Your loan application decision"
INFO_REQUEST_SUBJECT = "More information needed for your loan application"
SMTP_SETTINGS = ["SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD"]

# The applicant's approval letter. build_email adds the greeting, the application reference and
# the sign-off. No probability, reason codes or internal notes.
APPROVAL_LETTER = (
    "Thank you for your loan application. We are pleased to tell you that it has been approved, "
    "subject to our final checks and your signed loan documents.\n\n"
    "Next steps: we will send you the loan documents to read and sign. Once we have them back and "
    "the final checks are complete, we will release the funds. If you have any questions, reply "
    "to this email and quote your application reference."
)


# Characters an address part may not contain: @, spaces, and , ; < > " ( ) which would let one
# field hold several addresses or a display name. The same pattern is in web/app.js.
EMAIL_PATTERN = r'[^@\s,;<>"()]+@[^@\s,;<>"()]+\.[^@\s,;<>"()]+'


def looks_like_email(address):
    """A simple format check: something@something.something, with no spaces or separators."""
    return re.fullmatch(EMAIL_PATTERN, address) is not None


def applicant_text(result, action, final_band):
    """The text for the applicant, or None when nothing should be sent (Review)."""
    if final_band == "Review":
        return None
    if final_band == "Approve":
        return APPROVAL_LETTER
    # Accept: the decline letter shown in the app, but only if it was written as a decline letter.
    if action == "accept" and result["text"]["kind"] == "decline_letter":
        letter = result["text"]["body"]
    else:
        parts = template_parts(
            "decline_letter", result["default_probability"], result["reasons"]
        )
        letter = compose_body("decline_letter", parts, result["reasons"])
    return remove_reason_codes(letter)


def info_request_text(missing_items):
    """A fixed, polite request for the missing information. It promises nothing."""
    lines = "\n".join(f"- {item}" for item in missing_items)
    return (
        "Thank you for your loan application. Before we can finish reviewing it, we need some "
        f"more information from you:\n\n{lines}\n\n"
        "Please reply to this email with these details and quote your application reference. "
        "Once we receive them, we will review your application again. This email is not a "
        "decision on your application."
    )


def remove_reason_codes(text):
    """Drop the internal reason codes: "Credit score (R07): 640" becomes "Credit score: 640".

    Only the applicant's email loses them; the letter on screen keeps them.
    """
    return re.sub(r" ?[(\[]R\d+[)\]]", "", text)


def from_address():
    """SMTP_FROM when set (many mail servers need the login address), else the config default."""
    address = os.environ.get("SMTP_FROM") or EMAIL_SETTINGS["from_address"]
    return formataddr((EMAIL_SETTINGS["from_name"], address))


def build_email(to_address, applicant_id, text, subject=SUBJECT):
    """Return the email as an EmailMessage with a plain text body."""
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = from_address()
    message["To"] = to_address
    message["Date"] = formatdate(localtime=True)
    reference = " ".join(str(applicant_id).split())  # no line breaks from a CSV id
    body = (
        f"Dear applicant,\n\n{text}\n\n"
        f"Application reference: {reference}\n\n"
        f"Kind regards,\n{EMAIL_SETTINGS['from_name']}\n"
    )
    message.set_content(body)
    return message


def save_to_outbox(message, applicant_id, folder=None):
    """Write the message to <outbox>/<timestamp>_<applicant_id>.eml and return the path.

    The timestamp has microseconds, and an existing file is never overwritten: a second email
    with the same name gets _2, _3 and so on.
    """
    folder = folder or OUTBOX
    folder.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(applicant_id))[:60]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = f"{stamp}_{safe_id}"
    number = 1
    while True:
        path = folder / f"{name}.eml"
        try:
            with open(path, "xb") as f:
                f.write(message.as_bytes())
            return path
        except FileExistsError:
            number += 1
            name = f"{stamp}_{safe_id}_{number}"


def send_email(message):
    """Send with SMTP over STARTTLS if every SMTP setting is set. Never raises.

    Returns "sent", "outbox only" (SMTP not set up), "outbox only: sending switched off"
    (the manager turned real sending off) or "send failed: <short reason>".
    """
    if not settings.load_settings()["send_email"]:
        return "outbox only: sending switched off"
    if not all(os.environ.get(name) for name in SMTP_SETTINGS):
        return "outbox only"
    password = os.environ["SMTP_PASSWORD"]
    try:
        port = int(os.environ["SMTP_PORT"])
        with smtplib.SMTP(os.environ["SMTP_HOST"], port, timeout=20) as server:
            server.starttls(context=ssl.create_default_context())
            server.login(os.environ["SMTP_USER"], password)
            server.send_message(message)
    except Exception as error:  # noqa: BLE001 - a failed send must not stop the decision
        reason = f"{type(error).__name__}: {error}".replace(password, "***")
        return "send failed: " + reason[:120].replace("\n", " ")
    return "sent"
