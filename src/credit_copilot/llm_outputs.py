"""Write the memo, decline letter or approval note for one applicant, with guardrails.

The LLM sees only the band, the probability, the reasons (label, code and sentence) and the
applicant's values for those features, written with their units (each reason's display_value,
for example "$42,000" or "48.8 years"). It must name each factor by its label, never by a bare
code, and answer in JSON. A checker rejects bad answers; after two bad answers (or if every
model in config.yaml fails) a fixed template is used instead. Models are called through litellm,
and checked answers are kept in a disk cache.

A decline letter also gets short advice for the applicant, one entry per reason ("What you can
do"). The reasons list itself is always inserted by code, never written by the LLM. The fixed
fallback for the advice is FALLBACK_TIPS below.
"""

import json
import os
import re
from functools import cache
from string import Template

import diskcache
import litellm
import weave

from credit_copilot.decide import ROOT, load_config

PROMPTS_DIR = ROOT / "prompts"
LLM_SETTINGS = load_config()["llm"]

KIND_FOR_BAND = {
    "Approve": "approval_note",
    "Review": "underwriter_memo",
    "Decline": "decline_letter",
}
EXPECTED_KEYS = {
    "approval_note": {"paragraphs"},
    "underwriter_memo": {"paragraphs"},
    "decline_letter": {"opening", "advice", "closing"},
}

# Words that point to a protected characteristic (ECOA / Regulation B) or a close proxy.
# Matched as whole words with an optional plural "s" / "es".
PROTECTED_WORDS = [
    # race, colour, national origin, citizenship
    "race", "racial", "colour", "color", "ethnic", "ethnicity", "hispanic", "latino", "latina",
    "black", "white", "asian", "african", "caucasian", "national origin", "nationality",
    "foreign", "foreigner", "immigrant", "immigration", "citizen", "citizenship", "green card",
    "neighborhood", "neighbourhood", "minority", "rural", "urban", "english", "language",
    # religion
    "religion", "religious", "christian", "muslim", "jewish", "hindu", "church", "mosque",
    # sex, gender, sexual orientation, pregnancy
    "sex", "gender", "male", "female", "man", "men", "woman", "women", "sexual orientation",
    "gay", "lesbian", "pregnant", "pregnancy", "pregnancies", "maternity", "expecting", "baby",
    "babies", "boyfriend", "girlfriend", "partner",
    # marital status and family
    "marital", "married", "marriage", "divorce", "divorced", "widow", "widowed", "spouse",
    "husband", "wife", "wives", "child", "children", "kid", "family", "mother", "father",
    "daughter", "son", "parent", "alimony", "child support",
    # age
    "age", "aged", "elderly", "retired", "retiree", "retirement", "pension", "year old",
    "years old", "teen", "boomer", "millennial", "at your age", "your generation",
    "as a student", "people your age",
    "twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties",
    # disability, health, public assistance, veteran status
    "disability", "disabilities", "disabled", "handicap", "wheelchair", "medical", "health",
    "public assistance", "welfare", "snap", "food stamp", "social security", "veteran",
]  # fmt: skip

# A title followed by a name ("Mrs. Lopez") points to sex or marital status.
TITLE_AND_NAME = r"\b(?:mr|mrs|ms|miss)\.? [a-z]+"

# Credit phrases that contain "age" but are about accounts, not people. Only these exact
# phrases are removed before the check, so "age" still counts when it is about the person
# ("at the age of sixty"). Removed: "credit age", "account age", "accounts' age", "age of your
# credit history", "age of the oldest credit line", "age of the applicant's accounts".
CREDIT_AGE_PHRASES = (
    r"\b(?:credit history|credit line|credit|accounts'|accounts|account) age\b"
    r"|\bage of (?:the applicant's |the |your |their )?(?:oldest )?"
    r"(?:credit history|credit lines?|credit|accounts?|history)\b"
)

# A person described by age: "young people", "an older borrower", "a senior", "seniors".
# "young" alone is not enough ("the credit file is young"), nor "a senior underwriter".
PERSON_AGE = (
    r"\b(?:young|younger|old|older|elderly) (?:people|persons?|borrowers?|applicants?"
    r"|adults?|customers?|men|women)\b"
    r"|\b(?:a|as a|an|are a) senior(?!\w| underwriter| manager| analyst| staff)"
    r"|\bseniors\b"
)

# Ages written in words: "sixty" or "sixty-two".
SPELLED_AGE = (
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:-(?:one|two|three|four|five|six|seven|eight|nine))?"
)

# "you are sixty", "the applicant is 62", "she is a senior": the person's age.
YOU_ARE_AGE = (
    r"\b(?:you are|you're|the applicant is|applicant is|they are|he is|she is|borrower is) "
    r"(?:a |an |about |nearly |over |under |almost )?"
    r"(?:\d+(?![\d.%])|young|old|older|elderly|senior|retired|" + SPELLED_AGE + r")\b"
    r"(?!\s*(?:percent|per cent|%|days?|months?|weeks?|payments?|accounts?|times?))"
)

# A spelled age after "at", "is", "aged" and so on ("at sixty-two"), but not a share or a
# length of time ("is thirty percent", "at forty days").
SPELLED_AGE_IN_CONTEXT = (
    r"\b(?:at|is|are|aged|age|turned|turning|reached) " + SPELLED_AGE + r"\b"
    r"(?!\s*(?:percent|per cent|%|days?|months?|weeks?|dollars?))"
)

# Factors the model does not use, and hints at reasons that are not listed.
OFF_LIMITS_WORDS = [
    "interest rate", "apr", "grade", "sub-grade", "job title", "employer", "employment title",
    "occupation", "collateral", "zip code", "home address", "home state", "state of residence",
    "location", "savings", "assets", "guarantor", "cosigner", "co-signer", "bank statement",
    "net worth", "spending", "other concern", "other reason", "other factor", "other issue",
    "other matter", "further issue", "student loan", "car loan", "cut-off", "cutoff",
]  # fmt: skip

# Everyday words for each model feature. A word may appear only if one of its features is a
# given reason (the given reasons' own labels and sentences are always fine).
TOPIC_WORDS = [
    ({"loan_amnt", "loan_to_income"}, ["loan amount", "loan size", "amount requested"]),
    ({"term"}, ["loan term", "repayment term", "36-month", "60-month"]),
    ({"emp_length"}, ["employment length", "length of employment", "years employed",
                      "job tenure", "work history", "pay stub"]),
    ({"annual_inc", "loan_to_income"}, ["income", "salary", "earnings", "wage"]),
    ({"dti", "loan_to_income"}, ["relative to income"]),
    ({"dti"}, ["income"]),  # DTI is debt relative to income, so "income" is fine with it
    ({"dti"}, ["debt-to-income", "debt to income", "dti", "debt payment", "debt burden"]),
    ({"delinq_2yrs"}, ["delinquency", "delinquencies", "delinquent", "late payment",
                       "missed payment", "past due", "payment history", "late bill",
                       "collection"]),
    ({"fico_score"}, ["fico", "credit score", "points"]),
    ({"credit_history_years"}, ["credit history", "credit age", "history of credit"]),
    ({"inq_last_6mths"}, ["inquiry", "inquiries", "enquiry", "enquiries", "credit application",
                          "recent application", "credit check", "applied for credit"]),
    ({"open_acc", "total_acc"}, ["credit account", "open account", "number of accounts"]),
    ({"pub_rec"}, ["public record", "derogatory", "foreclosure", "eviction"]),
    ({"revol_bal", "revol_util"}, ["revolving", "revolving balance", "credit card", "card"]),
    ({"revol_util"}, ["utilization", "utilisation", "credit in use"]),
    ({"mort_acc", "home_ownership"}, ["mortgage"]),
    ({"pub_rec_bankruptcies"}, ["bankruptcy", "bankruptcies"]),
    ({"loan_to_income"}, ["loan-to-income", "loan to income"]),
    ({"home_ownership"}, ["housing", "home ownership", "homeowner", "renter", "renting", "rent"]),
    # Only wording about the income verification status, so "routine verification" is fine.
    ({"verification_status"}, ["income verification", "verification status", "verified income",
                               "income was verified", "income is verified", "income is not verified",
                               "unverified", "source verified"]),
    ({"purpose"}, ["loan purpose", "purpose of the loan", "debt consolidation",
                   "home improvement"]),
    ({"application_type"}, ["application type", "joint", "co-applicant", "co-borrower"]),
]  # fmt: skip

# Phrases that contradict the band (checked as plain substrings of the lower-case text).
WRONG_DECISION_WORDS = {
    "decline_letter": ["has been approved", "is approved", "pleased to", "qualify", "good news",
                       "welcome", "congratulat"],
    "approval_note": ["declin", "denied", "unable to approve", "reject", "not meet",
                      "will not lend"],
    "underwriter_memo": [
        "recommend approv", "recommend declin", "should be approved", "should be declined",
        "has been approved", "has been declined", "is approved", "is declined", "go ahead",
        "good risk",
    ],
}  # fmt: skip

# Advice to a declined applicant must not promise anything.
PROMISE_WORDS = [
    "will be approved", "will approve", "be approved", "get approved", "will qualify",
    "approval is", "guarantee", "promise", "assure", "certain to", "definitely", "for sure",
    "will succeed", "'ll qualify", "qualify next time", "can approve", "will be accepted",
    "next application will", "sure to be approved", "approv", "get the loan", "chances",
    "should get", "expect to",
]  # fmt: skip

# Advice must never suggest anything misleading or unlawful (matched as whole words).
MISLEADING_WORDS = [
    "credit repair", "hide", "conceal", "fake", "false", "misstate", "exaggerate", "inflate",
    "erase", "wipe", "payday loan", "title loan", "cash advance", "co-sign", "cosign",
    "dispute every", "dispute accurate", "even accurate ones",
]  # fmt: skip

# Risky tips that are fine when the advice says not to do them ("avoid opening new cards").
RISKY_TIPS = [
    r"\bborrow(?:ing)? (?:money )?from (?:your )?(?:friends|family|relatives)\b",
    r"\bopen(?:ing)? (?:a |some |more |several |a few )?new (?:credit )?cards?\b",
    r"\bclos(?:e|ing) (?:your |some |any |the )?old(?:er|est)? (?:credit )?(?:accounts?|cards?)\b",
]
NOT_WORDS = ["avoid", "not", "never", "don't", "no"]

# Numbers written as words. Advice may only use the reason's own value, written as shown.
SPELLED_NUMBERS = (
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    r"|eighty|ninety|hundred|thousand|thirds?|quarters?|half|halves|twice|double|triple)\b"
)

# Everyday phrases with "one" that are not numbers ("one of the best ways", "no one").
NOT_NUMBERS = r"\bone of\b|\bno one\b"

# Advice for a reason whose value is "not given" must ask for that information.
ASKING_WORDS = ["please", "send", "tell us", "provide", "share", "let us know"]

# One honest tip per model feature, used when the LLM advice is skipped or fails the checker.
# Things that only change with time say so; nothing here promises an approval.
FALLBACK_TIPS = {
    "loan_amnt": "A smaller loan amount may be easier for us to consider. We would be glad to "
    "review a new application for a lower amount.",
    "term": "Choosing a repayment term that fits your budget may help a future application. "
    "We would be glad to review a new application.",
    "emp_length": "A longer length of employment generally helps. We would be glad to review a "
    "new application after more time in your current job.",
    "annual_inc": "A higher annual income relative to the loan helps. If your income has "
    "changed, we would be glad to review a new application with your updated details.",
    "dti": "Paying down existing debt lowers your debt-to-income ratio, which may help a "
    "future application.",
    "delinq_2yrs": "Recent delinquencies count for less as time passes. Keeping every account "
    "up to date from now on is the best way to improve this.",
    "fico_score": "A credit score usually improves over time when every bill is paid on time. "
    "You can also check your credit report for errors and ask the credit bureau to correct "
    "them.",
    "credit_history_years": "The length of credit history grows with time. Keeping your "
    "accounts in good standing will help it improve.",
    "inq_last_6mths": "Recent credit inquiries count for less after a few months. Applying for "
    "new credit only when you need it will help.",
    "open_acc": "Avoid opening new credit accounts you do not need. Keeping the ones you have "
    "in good standing helps over time.",
    "pub_rec": "Public records count for less as time passes. Keeping all accounts in good "
    "standing from now on is the best way to improve this, and if a record is wrong you can "
    "ask the credit bureau to correct it.",
    "revol_bal": "Paying down your revolving balance, such as credit card balances, may help a "
    "future application.",
    "revol_util": "Using a smaller share of your revolving credit, for example by paying down "
    "card balances, may help a future application.",
    "total_acc": "The total number of credit accounts changes slowly. Avoid opening new credit "
    "accounts you do not need.",
    "mort_acc": "Mortgage accounts change slowly. Keeping every mortgage account in good "
    "standing helps over time.",
    "pub_rec_bankruptcies": "A bankruptcy counts for less as time passes. Keeping all accounts "
    "in good standing from now on is the best way to rebuild your credit.",
    "loan_to_income": "Asking for a smaller loan amount relative to income may help. We would "
    "be glad to review a new application for a lower amount.",
    "home_ownership": "Housing status is part of our assessment and is not something you need "
    "to change. We would be glad to review a new application in the future.",
    "verification_status": "Income verification helps: sending us documents that confirm what "
    "you earn may help a future application.",
    "purpose": "The stated loan purpose is part of our assessment. We would be glad to review "
    "a new application in the future.",
    "application_type": "The application type is part of our assessment. We would be glad to "
    "review a new application in the future.",
}

DECLINE_NOTICE = (
    "Under the Equal Credit Opportunity Act you have the right to a statement of the specific "
    "reasons for this decision; they are listed above. This decision was based only on the "
    "information in your application and credit file."
)


# ---------- What the LLM is allowed to see ----------


def reason_line(reason):
    """One reason as the LLM and the decline letter show it."""
    return (
        f"- {reason['label']} ({reason['code']}): {reason['display_value']}. "
        f"{reason['sentence']}"
    )


def build_prompt(band, probability, reasons):
    """Fill the band's prompt template with the only facts the LLM may see."""
    kind = KIND_FOR_BAND[band]
    advice_example = ", ".join(f'"{r["code"]}": "advice"' for r in reasons)
    template = Template((PROMPTS_DIR / f"{kind}.txt").read_text(encoding="utf-8"))
    return template.substitute(
        band=band,
        probability=f"{probability:.1%}",
        reasons="\n".join(reason_line(r) for r in reasons)
        or "- none (no single factor raised the risk)",
        advice_example="{" + advice_example + "}",
    )


# ---------- The checker ----------


def word_pattern(word):
    """A whole-word pattern for the word, allowing a plural "s" or "es"."""
    return r"\b" + re.escape(word) + r"(?:s|es)?\b"


def contains_word(text, word):
    return re.search(word_pattern(word), text) is not None


def first_word_found(text, words):
    """The first of the words that appears in the text as a whole word, else None."""
    for word in words:
        if contains_word(text, word):
            return word
    return None


def quote_match(text, word):
    """The word plus a short quote of the text around it, to explain a rejection."""
    match = re.search(word_pattern(word), text)
    start, end = max(match.start() - 20, 0), match.end() + 20
    return f"{word} (in '...{text[start:end]}...')"


def probability_texts(probability):
    """The only ways the text may write the probability, for 0.153: 15.3 or 15 (as a percent),
    0.153 or 0.15 (as a decimal). Rounding it further (to 0 or 0.2) is not allowed."""
    percent = probability * 100
    return {
        f"{percent:.1f}",
        f"{percent:.0f}",
        f"{probability:.3f}",
        f"{probability:.2f}",
    }


def allowed_numbers(reasons):
    """Numbers the text may use besides the probability: the raw reason values and the numbers
    inside the display values (such as 42000 in "$42,000")."""
    allowed = []
    for r in reasons:
        if isinstance(r["value"], (int, float)):
            allowed.append(r["value"])
            # Ratios such as loan-to-income 0.35 may be written as 35%.
            if abs(r["value"]) < 1:
                allowed.append(r["value"] * 100)
    return allowed + display_numbers(reasons)


def display_numbers(reasons):
    """The numbers inside the reasons' display values, such as 42000 in "$42,000"."""
    numbers = []
    for r in reasons:
        shown = r["display_value"].replace(",", "")
        numbers += [float(number) for number in re.findall(r"\d+(?:\.\d+)?", shown)]
    return numbers


def number_is_allowed(number_text, allowed):
    """True if the number matches an allowed value at the number's own precision.

    A value rounded all the way down to 0 does not count, so "0" is only allowed for a value
    that really is 0.
    """
    number = float(number_text)
    decimals = len(number_text.split(".")[1]) if "." in number_text else 0
    tolerance = 0.5 * 10**-decimals + 1e-9
    return any(
        abs(number - a) <= tolerance and (number != 0 or a == 0) for a in allowed
    )


def remove_labelled_codes(text, reasons):
    """Remove each "label (code)" or "label [code]", so only bare codes are left."""
    for r in reasons:
        label, code = re.escape(r["label"].lower()), re.escape(r["code"].lower())
        text = re.sub(label + r" ?[(\[]" + code + r"[)\]]", " ", text)
    return text


def remove_dashes(text):
    """Replace en dashes and em dashes used as punctuation with a comma.

    The house style uses no dashes as punctuation. Normal hyphens, as in "debt-to-income",
    are kept. U+2013 is the en dash and U+2014 is the em dash.
    """
    return re.sub(r"\s*[\u2013\u2014]\s*", ", ", text)


def protected_problem(text):
    """A problem text if the lower-case text points to a protected characteristic, else None."""
    without_credit_age = re.sub(CREDIT_AGE_PHRASES, "", text)
    word = first_word_found(without_credit_age, PROTECTED_WORDS)
    if word:
        quote = quote_match(without_credit_age, word)
        return f"mentions a protected characteristic: {quote}"
    age_patterns = [PERSON_AGE, YOU_ARE_AGE, SPELLED_AGE_IN_CONTEXT]
    if any(re.search(pattern, text) for pattern in age_patterns):
        return "mentions the applicant's age"
    if re.search(TITLE_AND_NAME, text):
        return "mentions a person by title and name"
    return None


def off_limits_problem(text):
    """A problem text if the text names a factor the model does not use, else None."""
    word = first_word_found(text, OFF_LIMITS_WORDS)
    if word:
        return f"mentions a factor the model does not use: {quote_match(text, word)}"
    return None


def extra_factor_problem(text, reasons):
    """A problem text if the text names a model feature that is not one of `reasons`.

    First blank out the words for the given reasons (their labels, sentences, values and
    everyday words); any feature word left over is an extra reason.
    """
    reason_features = {r["feature"] for r in reasons}
    allowed_words = [r["label"].lower() for r in reasons]
    allowed_words += [r["sentence"].lower().rstrip(".") for r in reasons]
    # Category values such as "credit card" (loan purpose) are given facts too.
    allowed_words += [r["display_value"].lower() for r in reasons]
    for features, words in TOPIC_WORDS:
        if features & reason_features:
            allowed_words += words
    leftover = text
    for word in sorted(allowed_words, key=len, reverse=True):
        leftover = re.sub(word_pattern(word), " ", leftover)
    all_topic_words = [word for _, words in TOPIC_WORDS for word in words]
    word = first_word_found(leftover, all_topic_words)
    if word:
        return f"mentions a factor that is not a given reason: {quote_match(leftover, word)}"
    return None


def number_problem(text, money_reasons, allowed, shown_probability):
    """A problem text if the text has money or a number that is not in the facts, else None.

    A given amount such as "$42,000" (from `money_reasons`) is fine, so it is removed first; any
    other amount of money is rejected. The amount is only removed when it is complete, so
    "$1,000" is not cut out of "$1,000,000" or "$1,0000".
    """
    money_text = text
    for r in money_reasons:
        if r["display_value"].startswith("$"):
            whole_amount = re.escape(r["display_value"]) + r"(?![\d]|[,.]\d)"
            money_text = re.sub(whole_amount, " ", money_text)
    if re.search(r"\$|\b(?:dollars?|hundred|thousand|million)\b", money_text):
        return "mentions an amount of money"
    numbers_text = re.sub(r"(?<=\d),(?=\d{3})", "", money_text)
    numbers_text = re.sub(r"\br\d+\b", "", numbers_text)
    for number in re.findall(r"\d+(?:\.\d+)?", numbers_text):
        if number not in shown_probability and not number_is_allowed(number, allowed):
            return f"mentions a number that is not in the facts: {number}"
    return None


def is_negated(text, match):
    """True when one of the 3 words before the match is avoid, not, never, don't or no."""
    words_before = text[: match.start()].split()[-3:]
    return any(word in NOT_WORDS for word in words_before)


def remove_negated_tips(text):
    """Blank out risky tips the advice tells the applicant not to do."""
    for pattern in RISKY_TIPS:
        for match in reversed(list(re.finditer(pattern, text))):
            if is_negated(text, match):
                text = text[: match.start()] + " " + text[match.end() :]
    return text


def shown_code_problem(text):
    if re.search(r"\br\d+\b", text):
        return "shows a reason code to the applicant"
    return None


def spelled_number_problem(text):
    match = re.search(SPELLED_NUMBERS, re.sub(NOT_NUMBERS, " ", text))
    if match:
        return f"writes a number in words: {match.group()}"
    return None


def promise_problem(text):
    for phrase in PROMISE_WORDS:
        if phrase in text:
            return f"makes a promise: {phrase}"
    return None


def misleading_problem(text):
    word = first_word_found(text, MISLEADING_WORDS)
    if word:
        return f"suggests something misleading: {word}"
    for pattern in RISKY_TIPS:
        for match in re.finditer(pattern, text):
            if not is_negated(text, match):
                return f"suggests something misleading: {match.group()}"
    return None


def missing_value_problem(text, reason):
    """Advice for a value that is "not given" must ask for it."""
    asks = any(word in text for word in ASKING_WORDS)
    if reason["display_value"] == "not given" and not asks:
        return "does not ask for the missing information"
    return None


def advice_entry_problem(text, reason):
    """A problem text if one advice entry (lower case) is not fit for the applicant, else None.

    The entry may only talk about its own reason, with no reason code, no number except the
    reason's own value, no promise of approval and nothing misleading. The checks run in order
    and the first problem found is returned.
    """
    return (
        protected_problem(text)
        or off_limits_problem(text)
        or extra_factor_problem(remove_negated_tips(text), [reason])
        or shown_code_problem(text)
        or number_problem(text, [reason], display_numbers([reason]), set())
        or spelled_number_problem(text)
        or promise_problem(text)
        or misleading_problem(text)
        or missing_value_problem(text, reason)
    )


def check_advice(advice, reasons):
    """Return (advice, problem) for the decline letter's advice: one entry per given reason code.

    The returned advice has the dashes removed and follows the order of the reasons.
    """
    given_codes = [r["code"] for r in reasons]
    if not isinstance(advice, dict) or set(advice) != set(given_codes):
        return None, "advice must have exactly one entry per given reason code"
    cleaned = {}
    for r in reasons:
        entry = advice[r["code"]]
        if not isinstance(entry, str) or not entry.strip():
            return None, f"advice for {r['code']} must be a non-empty string"
        entry = remove_dashes(entry.strip())
        # Curly apostrophes (U+2019) count as straight ones.
        problem = advice_entry_problem(entry.lower().replace("\u2019", "'"), r)
        if problem:
            return None, f"advice for {r['code']} {problem}"
        cleaned[r["code"]] = entry
    return cleaned, None


def is_list_of_text(texts):
    """True for a non-empty list of non-empty strings."""
    if not isinstance(texts, list) or not texts:
        return False
    return all(isinstance(t, str) and t for t in texts)


def parse_reply(kind, reply):
    """Return (parts, problem): the reply's JSON with the dashes removed from its paragraphs.

    A decline letter keeps its raw "advice"; check_advice cleans it later.
    """
    if not reply or not reply.strip():
        return None, "empty reply"
    cleaned = re.sub(r"^```(?:json)?|```$", "", reply.strip()).strip()
    try:
        parts = json.loads(cleaned)
    except json.JSONDecodeError:
        return None, "not valid JSON"
    if not isinstance(parts, dict) or set(parts) != EXPECTED_KEYS[kind]:
        return None, f"JSON keys must be exactly {sorted(EXPECTED_KEYS[kind])}"
    if kind == "decline_letter":
        texts = [parts["opening"], parts["closing"]]
    else:
        texts = parts["paragraphs"]
    if not is_list_of_text(texts):
        return None, "every paragraph must be a non-empty string"
    # Clean the dashes first, so the checks see the same text the reader will.
    texts = [remove_dashes(t) for t in texts]
    if kind == "decline_letter":
        return {
            "opening": texts[0],
            "closing": texts[1],
            "advice": parts["advice"],
        }, None
    return {"paragraphs": texts}, None


def reason_code_problem(text, reasons):
    """Reason codes must be the given ones, each right after its label, as in
    "Debt-to-income ratio (R03)". A bare code means nothing to the reader."""
    given_codes = {r["code"].lower() for r in reasons}
    for code in re.findall(r"\br\d+\b", text):
        if code not in given_codes:
            return f"mentions a reason code that was not given: {code.upper()}"
    bare_code = re.search(r"\br\d+\b", remove_labelled_codes(text, reasons))
    if bare_code:
        return f"uses a reason code without its label: {bare_code.group().upper()}"
    return None


def paragraph_number_problem(kind, text, probability, reasons):
    """Numbers must come from the facts. Decline letter paragraphs may contain no numbers,
    except notice periods such as "within 60 days"."""
    if kind == "decline_letter":
        return number_problem(re.sub(r"\b\d+ days\b", "", text), [], [], set())
    shown_probability = probability_texts(probability)
    return number_problem(text, reasons, allowed_numbers(reasons), shown_probability)


def wrong_decision_problem(kind, text):
    """The text must match the decision."""
    for phrase in WRONG_DECISION_WORDS[kind]:
        if phrase in text:
            return f"contradicts the decision: {phrase}"
    return None


def check_output(kind, reply, probability, reasons):
    """Return (parts, problem). parts is the parsed JSON when it passes, problem is None then.

    Keyword checking is best-effort: it catches the obvious mistakes, not every paraphrase.
    The real protections are that the LLM only sees the reason codes and their values, that
    code (not the LLM) inserts the decline reasons, and that a human reviews every decision.
    """
    parts, problem = parse_reply(kind, reply)
    if problem:
        return None, problem
    if kind == "decline_letter":
        text = f"{parts['opening']} {parts['closing']}".lower()
    else:
        text = " ".join(parts["paragraphs"]).lower()
    # Decline letters may not name any feature in their paragraphs, because code inserts the
    # reasons list.
    reasons_text_may_name = [] if kind == "decline_letter" else reasons
    problem = (
        protected_problem(text)
        or off_limits_problem(text)
        or extra_factor_problem(text, reasons_text_may_name)
        or reason_code_problem(text, reasons)
        or paragraph_number_problem(kind, text, probability, reasons)
        or wrong_decision_problem(kind, text)
    )
    if problem:
        return None, problem
    if kind == "decline_letter":
        advice, problem = check_advice(parts["advice"], reasons)
        if problem:
            return None, problem
        parts["advice"] = advice
    return parts, None


# ---------- Turning parts into the final text ----------


def reasons_block(reasons):
    lines = [reason_line(r) for r in reasons]
    if not lines:
        lines = ["- The overall estimated risk of default is too high."]
    return "The main reasons for this decision were:\n" + "\n".join(lines)


def advice_block(advice, reasons):
    """The "What you can do" section: one line per reason, labels only (no codes)."""
    lines = [f"- {r['label']}: {advice[r['code']]}" for r in reasons]
    return "What you can do:\n" + "\n".join(lines)


def fallback_tip(reason):
    """The fixed tip for one reason. A value that is "not given" gets a request for it."""
    if reason["display_value"] == "not given":
        return (
            f"Please send us your {reason['label'].lower()}, as this information was "
            "missing from your application. We can look at your application again once we "
            "have it."
        )
    return FALLBACK_TIPS[reason["feature"]]


def fallback_advice(reasons):
    """Fixed advice for every reason, keyed by reason code."""
    return {r["code"]: fallback_tip(r) for r in reasons}


def compose_body(kind, parts, reasons):
    """Join the paragraphs. Decline letters get the code-built reasons list, the advice and a
    fixed notice."""
    if kind == "decline_letter":
        sections = [parts["opening"], reasons_block(reasons)]
        if reasons:
            sections.append(advice_block(parts["advice"], reasons))
        sections += [parts["closing"], DECLINE_NOTICE]
        return "\n\n".join(sections)
    return "\n\n".join(parts["paragraphs"])


def template_parts(kind, probability, reasons):
    """The fixed fallback text, used when the LLM is skipped or fails the checker twice."""
    labels = ", ".join(f"{r['label']} ({r['display_value']})" for r in reasons)
    if kind == "approval_note":
        watch = f" Points to keep an eye on: {labels}." if reasons else ""
        return {
            "paragraphs": [
                (
                    f"The application meets the approve rule with an estimated default "
                    f"probability of {probability:.1%}.{watch}"
                )
            ]
        }
    if kind == "underwriter_memo":
        if reasons:
            factors = f"The factors that raised the risk most were: {labels}."
        else:
            factors = "No single factor raised the risk much."
        return {
            "paragraphs": [
                (
                    f"The model estimates a default probability of {probability:.1%}, which "
                    f"places this application in manual review."
                ),
                f"{factors} Please verify the application documents before deciding.",
            ]
        }
    return {
        "opening": "Thank you for your loan application. After careful review we are unable "
        "to approve it at this time.",
        "advice": fallback_advice(reasons),
        "closing": "Improving the factors listed above may help a future application. "
        "Thank you for considering us.",
    }


# ---------- Calling the LLM ----------


@cache
def start_tracing():
    """Start W&B Weave once, only if a W&B key is set. Tracing must never block scoring."""
    if not os.environ.get("WANDB_API_KEY"):
        print("Weave tracing is off (no WANDB_API_KEY).")
        return
    try:
        weave.init("credit-copilot")
    except Exception:  # noqa: BLE001 - tracing must never stop scoring
        print("Weave tracing is off (init failed).")


@cache
def open_cache():
    """Open the disk cache of checked LLM answers once (folder from config.yaml, gitignored)."""
    return diskcache.Cache(ROOT / LLM_SETTINGS["cache_dir"])


@weave.op
def call_llm(prompt):
    """Try each model from config.yaml in order. Returns (reply, model name)."""
    messages = [{"role": "user", "content": prompt}]
    for model in LLM_SETTINGS["models"]:
        try:
            # drop_params: litellm drops settings a model rejects (Gemini 3 rejects temperature).
            response = litellm.completion(
                model=model,
                messages=messages,
                temperature=LLM_SETTINGS["temperature"],
                drop_params=True,
            )
            reply = response.choices[0].message.content
        except Exception as error:  # noqa: BLE001 - any provider error: try the next one
            print(f"{model} failed: {type(error).__name__}")
            continue
        if reply and reply.strip():
            return reply, model
        print(f"{model} returned an empty reply")
    raise RuntimeError("All LLM providers failed")


def make_text(kind, parts, reasons, source, provider):
    body = compose_body(kind, parts, reasons)
    return {"kind": kind, "body": body, "source": source, "provider": provider}


def write_text(band, probability, reasons, use_llm=True):
    """Return the result's `text` dict: {"kind", "body", "source", "provider"}."""
    kind = KIND_FOR_BAND[band]
    if use_llm:
        prompt = build_prompt(band, probability, reasons)
        saved = open_cache()
        if prompt in saved:
            # Checked again, so an answer cached under an older checker is not trusted.
            parts, provider = saved[prompt]
            parts, problem = check_output(kind, json.dumps(parts), probability, reasons)
            if problem is None:
                return make_text(kind, parts, reasons, "llm", provider)
            print(f"Cached LLM answer rejected, asking again: {problem}")
        start_tracing()
        for attempt in range(2):  # first try plus one retry
            try:
                reply, provider = call_llm(prompt)
            except RuntimeError:
                break
            parts, problem = check_output(kind, reply, probability, reasons)
            if problem is None:
                saved[prompt] = (parts, provider)
                return make_text(kind, parts, reasons, "llm", provider)
            print(f"LLM answer rejected (attempt {attempt + 1}): {problem}")
    parts = template_parts(kind, probability, reasons)
    return make_text(kind, parts, reasons, "template", None)
