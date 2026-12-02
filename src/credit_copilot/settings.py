"""Manager settings: the risk appetite and other switches a manager can change in the control panel.

config.yaml holds the validated defaults and is never changed by the app. Saved settings go to
settings.json (gitignored) with a version number that goes up by one at every save, and a time
stamp. Every change is added to settings_log.csv (gitignored) with the old value, the new value and
the manager's reason. Neither file is touched by the shutdown cleanup.

The approve cut of each model comes from its models/<model_id>/risk_curve.json (validation only):
the row for the chosen target default rate among approved loans. The decline cut is one number for
every model and must stay above every model's approve cut.
"""

import csv
import json
import threading
from datetime import datetime
from functools import cache

from credit_copilot.decide import ROOT, load_config
from credit_copilot.risk_curve import DECLINE_CUTS, TARGETS, cut_for_target

SETTINGS_FILE = ROOT / "settings.json"
SETTINGS_LOG = ROOT / "settings_log.csv"
MODELS_DIR = ROOT / "models"
LOG_COLUMNS = ["time", "version", "field", "old_value", "new_value", "reason"]

# The fields a manager can change, and the allowed range of each number.
NUMBER_LIMITS = {
    "risk_appetite": (TARGETS[0], TARGETS[-1]),  # 4% to 12%
    "decline_cut": (DECLINE_CUTS[0], DECLINE_CUTS[-1]),  # 0.30 to 0.60
    "max_dti": (30, 60),
    "max_loan_to_income": (0.2, 1.0),
}
SWITCHES = ["use_llm", "send_email", "clear_on_shutdown"]
FIELDS = list(NUMBER_LIMITS) + ["default_model"] + SWITCHES
MAX_REASON_LENGTH = 300

settings_lock = threading.Lock()  # one save at a time


def model_index():
    """models/index.json: the selectable models and the validated default model."""
    return json.loads((MODELS_DIR / "index.json").read_text(encoding="utf-8"))


def model_ids():
    return [entry["model_id"] for entry in model_index()["models"]]


def default_settings():
    """The validated defaults from config.yaml and models/index.json (version 0)."""
    config = load_config()
    return {
        "version": 0,
        "saved_at": None,
        "risk_appetite": config["bands"]["approve_max_default_rate"],
        "decline_cut": config["bands"]["decline_above"],
        "max_dti": config["overrides"]["max_dti"],
        "max_loan_to_income": config["overrides"]["max_loan_to_income"],
        "default_model": model_index()["default"],
        "use_llm": True,
        "send_email": True,
        "clear_on_shutdown": config["session"]["clear_on_shutdown"],
    }


def load_settings():
    """The active settings: settings.json on top of the defaults.

    A broken file is ignored. A hand-edited value that is out of bounds falls back to the
    default for that field, with a warning in the console.
    """
    settings = default_settings()
    if not SETTINGS_FILE.exists():
        return settings
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("settings.json could not be read, so the defaults are used.", flush=True)
        return settings
    if not isinstance(saved, dict):
        print("settings.json is not a settings object, so the defaults are used.")
        return settings
    defaults = dict(settings)
    for field in FIELDS:
        if field not in saved:
            continue
        problem = field_problem(field, saved[field])
        if problem:
            print(f"settings.json: {problem} The default is used instead.", flush=True)
        else:
            settings[field] = saved[field]
    if decline_cut_problem(settings):
        print(
            "settings.json: the decline cut is not above every approve cut, so the default "
            "risk appetite and decline cut are used instead.",
            flush=True,
        )
        settings["risk_appetite"] = defaults["risk_appetite"]
        settings["decline_cut"] = defaults["decline_cut"]
    if isinstance(saved.get("version"), int) and not isinstance(saved["version"], bool):
        settings["version"] = saved["version"]
    if isinstance(saved.get("saved_at"), str):
        settings["saved_at"] = saved["saved_at"]
    return settings


@cache
def read_curve(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_curve(model_id):
    """A model's risk_curve.json (built from validation by risk_curve.py)."""
    return read_curve(MODELS_DIR / model_id / "risk_curve.json")


def approve_cut(model_id, risk_appetite):
    """The approve cut of one model at the given target default rate among approved loans."""
    return cut_for_target(load_curve(model_id), risk_appetite)["approve_below"]


def thresholds_for(model_id, settings):
    """{"approve_below", "decline_above"} for one model under the given settings."""
    return {
        "approve_below": approve_cut(model_id, settings["risk_appetite"]),
        "decline_above": settings["decline_cut"],
    }


def is_a_step(value, steps):
    return any(abs(value - step) < 1e-9 for step in steps)


def field_problem(field, value):
    """A plain message if one setting is out of bounds, else None."""
    if field in NUMBER_LIMITS:
        low, high = NUMBER_LIMITS[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{field} must be a number."
        if not low - 1e-9 <= value <= high + 1e-9:
            return f"{field} must be between {low} and {high}, not {value}."
        if field == "risk_appetite" and not is_a_step(value, TARGETS):
            return "risk_appetite must be a step of 0.5% between 4% and 12%."
        if field == "decline_cut" and not is_a_step(value, DECLINE_CUTS):
            return "decline_cut must be a step of 0.01 between 0.30 and 0.60."
    elif field == "default_model":
        if value not in model_ids():
            return f"default_model must be one of: {', '.join(model_ids())}, not {value!r}."
    elif field in SWITCHES:
        if not isinstance(value, bool):
            return f"{field} must be true or false."
    else:
        return f"Unknown setting: {field}."
    return None


def decline_cut_problem(settings):
    """A plain message if the decline cut is not above every model's approve cut, else None."""
    for model_id in model_ids():
        cut = approve_cut(model_id, settings["risk_appetite"])
        if settings["decline_cut"] <= cut:
            return (
                f"The decline cut {settings['decline_cut']:.2f} must be above the approve cut "
                f"of every model, but {model_id} approves below {cut:.4f} at this risk appetite."
            )
    return None


def check_settings(settings):
    """Raise ValueError with a plain message if any setting is out of bounds."""
    for field in FIELDS:
        problem = field_problem(field, settings[field])
        if problem:
            raise ValueError(problem)
    problem = decline_cut_problem(settings)
    if problem:
        raise ValueError(problem)


def csv_safe(value):
    """Text that Excel could run as a formula (starting with = + - @, a tab or a return) gets a
    single quote in front, so it is shown as text. Numbers and other values stay as they are."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def last_logged_version():
    """The highest version in settings_log.csv, so versions keep going up after a reset."""
    if not SETTINGS_LOG.exists():
        return 0
    with open(SETTINGS_LOG, encoding="utf-8", newline="") as f:
        versions = [int(row["version"]) for row in csv.DictReader(f)]
    return max(versions, default=0)


def read_log(last=10):
    """The newest rows of settings_log.csv, newest first."""
    if not SETTINGS_LOG.exists():
        return []
    with open(SETTINGS_LOG, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[::-1][:last]


# Saved values are rounded, so the file holds 0.06 and not 0.060000000000000005.
DECIMALS = {"risk_appetite": 3, "decline_cut": 2, "max_dti": 1, "max_loan_to_income": 2}


def append_to_log(settings, old, changed, reason):
    """Add one settings_log.csv row per changed field."""
    is_new_log = not SETTINGS_LOG.exists()
    with open(SETTINGS_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if is_new_log:
            writer.writeheader()
        for field in changed:
            row = {
                "time": settings["saved_at"],
                "version": settings["version"],
                "field": field,
                "old_value": old[field],
                "new_value": settings[field],
                "reason": reason,
            }
            writer.writerow({key: csv_safe(value) for key, value in row.items()})


def save_changes(changes, reason):
    """Apply some changed fields, then check, version, save and log. Returns the saved settings.

    The current settings are read inside the lock, so two saves at the same time never undo
    each other, and only the fields this request asked to change are compared and logged.
    Raises ValueError for a missing reason, an unknown field, an out-of-bounds value or no
    change at all.
    """
    reason = " ".join(reason.split())
    if not reason:
        raise ValueError("A reason for the change is required.")
    if len(reason) > MAX_REASON_LENGTH:
        raise ValueError(f"Keep the reason under {MAX_REASON_LENGTH} characters.")
    unknown = [field for field in changes if field not in FIELDS]
    if unknown:
        raise ValueError(f"Unknown setting: {', '.join(unknown)}.")
    with settings_lock:
        old = load_settings()
        settings = {**old, **changes}
        check_settings(settings)
        for field, decimals in DECIMALS.items():
            settings[field] = round(settings[field], decimals)
        changed = [field for field in changes if settings[field] != old[field]]
        if not changed:
            raise ValueError("Nothing changed.")
        settings["version"] = max(old["version"], last_logged_version()) + 1
        settings["saved_at"] = datetime.now().isoformat(timespec="seconds")

        temporary = SETTINGS_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        temporary.replace(SETTINGS_FILE)
        append_to_log(settings, old, changed, reason)
    return settings


def reset_to_defaults(reason):
    """Go back to the validated defaults (as a new version, so the log shows the reset)."""
    defaults = default_settings()
    changes = {field: defaults[field] for field in FIELDS}
    return save_changes(changes, "Reset to validated defaults: " + reason)
