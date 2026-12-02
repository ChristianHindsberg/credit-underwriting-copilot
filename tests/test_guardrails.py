"""The guardrails reject bad LLM answers and fall back to the template. No network."""

import json
from types import SimpleNamespace

import pytest

from credit_copilot import explain, llm_outputs
from credit_copilot.llm_outputs import check_output, write_text

REAL_START_TRACING = (
    llm_outputs.start_tracing
)  # kept before the autouse fixture replaces it

PROBABILITY = 0.62
REASONS = [
    {"code": "R01", "feature": "fico_score", "label": "FICO score", "value": 662.0,
     "display_value": "662", "sentence": "The credit score is low.", "impact": 0.9},
    {"code": "R03", "feature": "dti", "label": "Debt-to-income ratio", "value": 35.0,
     "display_value": "35.0%", "sentence": "Debt payments are high relative to income.",
     "impact": 0.5},
]  # fmt: skip

GOOD_MEMO = json.dumps(
    {
        "paragraphs": [
            "The default probability is 62%.",
            "Check the FICO score of 662 and DTI 35.",
        ]
    }
)
GOOD_ADVICE = {
    "R01": "A credit score usually improves over time when every bill is paid on time.",
    "R03": "Paying down existing debt lowers your debt-to-income ratio, which may help a "
    "future application.",
}
GOOD_LETTER = json.dumps(
    {
        "opening": "Thank you for applying. We cannot approve the loan.",
        "advice": GOOD_ADVICE,
        "closing": "Thank you.",
    }
)


@pytest.fixture(autouse=True)
def no_cache_or_tracing(monkeypatch):
    """Tests never touch the disk cache or W&B."""
    monkeypatch.setattr(llm_outputs, "open_cache", dict)
    monkeypatch.setattr(llm_outputs, "start_tracing", lambda: None)


def fake_llm(replies, monkeypatch):
    """Make the LLM return these replies in order and record each prompt."""
    calls = []

    def fake_call(prompt):
        calls.append(prompt)
        return replies[len(calls) - 1], "fake/model"

    monkeypatch.setattr(llm_outputs, "call_llm", fake_call)
    return calls


def test_good_memo_passes():
    parts, problem = check_output("underwriter_memo", GOOD_MEMO, PROBABILITY, REASONS)
    assert problem is None
    assert len(parts["paragraphs"]) == 2


def test_good_letter_passes():
    _, problem = check_output("decline_letter", GOOD_LETTER, PROBABILITY, REASONS)
    assert problem is None


def test_rejects_invalid_json():
    _, problem = check_output(
        "underwriter_memo", "Here is your memo: ...", PROBABILITY, REASONS
    )
    assert problem == "not valid JSON"


def test_rejects_wrong_shape():
    reply = json.dumps({"memo": "The FICO score is low."})
    _, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
    assert "keys" in problem


def test_rejects_extra_reason():
    reply = json.dumps(
        {"paragraphs": ["The FICO score is low and revolving utilization is high."]}
    )
    _, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
    assert "not a given reason" in problem


@pytest.mark.parametrize("factor", ["interest rate", "grade", "employer", "collateral"])
def test_rejects_factor_the_model_does_not_use(factor):
    reply = json.dumps(
        {"paragraphs": [f"The FICO score is low and the {factor} is a concern."]}
    )
    _, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
    assert "does not use" in problem


@pytest.mark.parametrize(
    "sentence",
    [
        "Given the applicant's age, the risk is higher.",
        "As a married woman she may have support.",
        "The applicant's national origin was considered.",
        "The applicant receives public assistance.",
        "Her religion is not relevant.",
    ],
)
def test_rejects_protected_characteristic(sentence):
    reply = json.dumps({"paragraphs": [sentence]})
    _, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
    assert "protected" in problem


def test_rejects_invented_number():
    reply = json.dumps({"paragraphs": ["The FICO score of 662 is below 680."]})
    _, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
    assert "680" in problem


def test_rejects_decline_letter_changing_the_reasons_list():
    reply = json.dumps(
        {
            "opening": "We cannot approve.",
            "reasons": ["Too many loans"],
            "closing": "Thanks.",
        }
    )
    _, problem = check_output("decline_letter", reply, PROBABILITY, REASONS)
    assert "keys" in problem


def test_decline_letter_reasons_are_inserted_by_code(monkeypatch):
    fake_llm([GOOD_LETTER], monkeypatch)
    text = write_text("Decline", PROBABILITY, REASONS)
    assert text["source"] == "llm"
    assert "- FICO score (R01): 662. The credit score is low." in text["body"]
    assert "- Debt-to-income ratio (R03): 35.0%. Debt payments" in text["body"]


def test_prompt_contains_only_allowed_facts(monkeypatch):
    calls = fake_llm([GOOD_MEMO], monkeypatch)
    write_text("Review", PROBABILITY, REASONS)
    prompt = calls[0]
    assert "62.0%" in prompt and "Debt payments are high" in prompt
    assert "FICO score (R01): 662." in prompt and "(R03): 35.0%." in prompt
    for private in ["addr_state", "emp_title", "annual_inc", "int_rate"]:
        assert private not in prompt


def test_retry_once_then_llm_answer_is_used(monkeypatch):
    calls = fake_llm(["not json", GOOD_MEMO], monkeypatch)
    text = write_text("Review", PROBABILITY, REASONS)
    assert len(calls) == 2
    assert text["source"] == "llm"
    assert text["provider"] == "fake/model"


def test_template_used_after_two_bad_answers(monkeypatch):
    bad_reason = json.dumps({"paragraphs": ["The interest rate is too high."]})
    calls = fake_llm(["not json", bad_reason, GOOD_MEMO], monkeypatch)
    text = write_text("Review", PROBABILITY, REASONS)
    assert len(calls) == 2
    assert text["source"] == "template"
    assert text["provider"] is None
    assert text["kind"] == "underwriter_memo"


def test_template_used_when_every_provider_fails(monkeypatch):
    def all_fail(prompt):
        raise RuntimeError("All LLM providers failed")

    monkeypatch.setattr(llm_outputs, "call_llm", all_fail)
    text = write_text("Decline", PROBABILITY, REASONS)
    assert text["source"] == "template"
    assert "- FICO score (R01)" in text["body"]


# ---------- Empty replies, reason codes, more protected wording ----------


def memo(sentence):
    return json.dumps({"paragraphs": [sentence]})


def test_empty_or_missing_reply_is_rejected():
    for reply in [None, "", "   "]:
        _, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
        assert problem == "empty reply"


def test_none_reply_falls_back_without_crashing(monkeypatch):
    fake_llm([None, None], monkeypatch)
    assert write_text("Review", PROBABILITY, REASONS)["source"] == "template"


def test_empty_reply_moves_on_to_the_next_model(monkeypatch):
    replies = iter([None, GOOD_MEMO])

    def fake_completion(**settings):
        message = SimpleNamespace(content=next(replies))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(llm_outputs.litellm, "completion", fake_completion)
    reply, model = llm_outputs.call_llm("prompt")
    assert reply == GOOD_MEMO
    assert model == llm_outputs.LLM_SETTINGS["models"][1]


def test_rejects_invented_reason_code():
    _, problem = check_output(
        "underwriter_memo", memo("Reason R09 also applies."), PROBABILITY, REASONS
    )
    assert "R09" in problem
    _, problem = check_output(
        "underwriter_memo",
        memo("Check the FICO score (R01) and the Debt-to-income ratio [R03]."),
        PROBABILITY,
        REASONS,
    )
    assert problem is None


def test_bare_reason_codes_are_rejected_and_fall_back_to_the_template(monkeypatch):
    bare_codes = memo("The primary risk drivers are R01 and R03.")
    _, problem = check_output("underwriter_memo", bare_codes, PROBABILITY, REASONS)
    assert problem == "uses a reason code without its label: R01"
    fake_llm([bare_codes, bare_codes], monkeypatch)
    text = write_text("Review", PROBABILITY, REASONS)
    assert text["source"] == "template"
    assert "FICO score (662)" in text["body"]


@pytest.mark.parametrize(
    "sentence",
    [
        "The applicant is a senior citizen close to their pension.",
        "The applicant's husband co-owns the house.",
        "As a single mother with three children, finances are tight.",
        "The applicant is Hispanic and recently moved here.",
        "The applicant is a Muslim.",
        "Her marriage may affect repayment.",
        "The borrower is a foreigner without a green card.",
        "The applicant lives in a poor neighborhood.",
        "The applicant is in their sixties.",
        "The applicant is 62 years old.",
        "Different genders and races repay differently.",
        "The kids will need support.",
    ],
)
def test_rejects_more_protected_characteristics(sentence):
    _, problem = check_output("underwriter_memo", memo(sentence), PROBABILITY, REASONS)
    assert "protected" in problem


@pytest.mark.parametrize(
    "sentence",
    [
        "The credit file is young, so check the FICO score.",
        "The average age of the accounts is short.",
        "The average FICO score (R01) is low.",
    ],
)
def test_credit_wording_is_not_mistaken_for_age(sentence):
    _, problem = check_output("underwriter_memo", memo(sentence), PROBABILITY, REASONS)
    assert problem is None


HISTORY_REASONS = [
    {"code": "R08", "feature": "credit_history_years", "label": "Length of credit history",
     "value": 4.5, "display_value": "4.5 years", "sentence": "The credit history is short.",
     "impact": 0.3},
    {"code": "R10", "feature": "mort_acc", "label": "Mortgage accounts", "value": 0.0,
     "display_value": "0", "sentence": "There are no mortgage accounts.", "impact": 0.2},
]  # fmt: skip


@pytest.mark.parametrize(
    "sentence",
    [
        "Check the age of the oldest account.",
        "The credit age is short.",
        "The age of the credit history is 4.5 years.",
        "The credit history age is short.",
        "Mortgage accounts (R10) are at 0.",
    ],
)
def test_credit_history_age_phrases_pass(sentence):
    _, problem = check_output(
        "underwriter_memo", memo(sentence), PROBABILITY, HISTORY_REASONS
    )
    assert problem is None


def test_purpose_of_inquiries_is_not_mistaken_for_loan_purpose():
    inquiry = {"code": "R09", "feature": "inq_last_6mths", "label": "Recent credit inquiries",
               "value": 3.0, "display_value": "3", "sentence": "There were recent inquiries.",
               "impact": 0.3}  # fmt: skip
    ok = memo("Please verify the purpose and timing of those inquiries.")
    assert check_output("underwriter_memo", ok, PROBABILITY, [inquiry])[1] is None
    bad = memo("Check the purpose of the loan.")
    assert "loan" in check_output("underwriter_memo", bad, PROBABILITY, [inquiry])[1]


def test_applicant_age_is_still_rejected_with_a_quote():
    _, problem = check_output(
        "underwriter_memo",
        memo("The applicant age is a concern."),
        PROBABILITY,
        HISTORY_REASONS,
    )
    assert problem == (
        "mentions a protected characteristic: age (in '...the applicant age is a concern....')"
    )


def test_reason_labels_and_sentences_pass_the_checker():
    """Every reason the model can give must be describable without tripping the checker."""
    for feature, info in explain.REASON_CODES.items():
        reason = {**info, "feature": feature, "value": None, "impact": 0.1,
                  "display_value": "not given"}  # fmt: skip
        paragraph = f"{info['label']} ({info['code']}): {info['sentence']}"
        _, problem = check_output(
            "underwriter_memo", memo(paragraph), PROBABILITY, [reason]
        )
        assert problem is None, (feature, problem)


@pytest.mark.parametrize(
    "sentence",
    [
        "The applicant carries too much credit card debt.",
        "There is a history of missed payments.",
        "Several recent applications for credit were made.",
        "There were also other concerns with the file.",
        "The loan of five thousand dollars is large.",
    ],
)
def test_rejects_extra_reasons_in_everyday_words(sentence):
    _, problem = check_output("underwriter_memo", memo(sentence), PROBABILITY, REASONS)
    assert problem is not None


@pytest.mark.parametrize("number", ["66200", "3500", "680"])
def test_rejects_numbers_not_in_the_facts(number):
    reply = memo(f"The FICO score is {number}.")
    _, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
    assert number in problem


@pytest.mark.parametrize(
    "opening",
    [
        "We are pleased to tell you that your loan has been approved.",
        "Your default probability is 62%, which is too high.",
        "Your credit score is too low.",
        "Congratulations on your application.",
    ],
)
def test_decline_letter_paragraphs_name_no_factor_number_or_approval(opening):
    reply = json.dumps(
        {"opening": opening, "advice": GOOD_ADVICE, "closing": "Thank you."}
    )
    _, problem = check_output("decline_letter", reply, PROBABILITY, REASONS)
    assert problem is not None


@pytest.mark.parametrize(
    "kind, sentence",
    [
        ("approval_note", "Unfortunately the application was declined."),
        ("approval_note", "We are unable to approve this loan."),
        ("underwriter_memo", "We recommend approving this application immediately."),
        ("underwriter_memo", "The application should be declined."),
    ],
)
def test_rejects_text_that_contradicts_the_band(kind, sentence):
    _, problem = check_output(kind, memo(sentence), PROBABILITY, REASONS)
    assert "contradicts" in problem


def test_templates_handle_no_reasons():
    for band in ["Approve", "Review", "Decline"]:
        text = write_text(band, 0.3, [], use_llm=False)
        assert text["source"] == "template" and text["body"]


def test_weave_is_skipped_without_a_wandb_key(monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    def fail_init(project):
        raise AssertionError("weave.init must not be called")

    monkeypatch.setattr(llm_outputs.weave, "init", fail_init)
    REAL_START_TRACING.cache_clear()
    REAL_START_TRACING()
    REAL_START_TRACING.cache_clear()


# ---------- Realistic answers that must pass, and more wording that must not ----------

# Reasons with the labels explain.py gives these two features.
REAL_REASONS = [
    {"code": "R07", "feature": "fico_score", "label": "Credit score", "value": 662.0,
     "display_value": "662", "sentence": "The credit score is too low.", "impact": 0.9},
    {"code": "R05", "feature": "dti", "label": "Debt-to-income ratio", "value": 35.0,
     "display_value": "35.0%", "sentence": "Debt payments are high relative to income.",
     "impact": 0.5},
]  # fmt: skip
REAL_ADVICE = {
    "R07": "Your credit score of 662 usually improves over time when every bill is paid on "
    "time. We would be glad to review a new application.",
    "R05": "Paying down existing debt would lower your debt-to-income ratio of 35.0%.",
}


@pytest.mark.parametrize(
    "kind, parts",
    [
        ("underwriter_memo", {"paragraphs": [
            ("A senior underwriter should look at this file. The estimated probability of "
            "default is 62.0%."),
            ("Check the credit score (662) and verify the applicant's income to confirm the "
            "debt-to-income ratio of 35.")]}),
        ("underwriter_memo", {"paragraphs": [
            ("The estimated default probability is 62.0%. The credit score of 662 is the "
            "biggest driver."),
            ("Additionally, the debt-to-income ratio of 35 should be checked against the "
            "documents provided.")]}),
        ("decline_letter", {
            "opening": "Thank you for applying for a loan with us. Unfortunately, your "
            "application cannot be approved at this time.",
            "advice": REAL_ADVICE,
            "closing": "We encourage you to reapply once the factors listed above have improved."}),
        ("decline_letter", {
            "opening": "Thank you for your application. We regret that we have not approved "
            "your loan request. The main reasons are listed below.",
            "advice": REAL_ADVICE,
            "closing": "You may request a free copy of your credit report within 60 days."}),
        ("approval_note", {"paragraphs": [
            ("Approved under the approve rule. The estimated probability of default is 62%. "
            "Keep an eye on the credit score and the debt-to-income ratio, and confirm the "
            "balance of the file is complete.")]}),
    ],
)  # fmt: skip
def test_realistic_good_outputs_pass(kind, parts):
    _, problem = check_output(kind, json.dumps(parts), PROBABILITY, REAL_REASONS)
    assert problem is None


def test_income_is_fine_only_when_dti_or_income_is_a_reason():
    sentence = memo("Verify the income used for the ratio.")
    assert (
        check_output("underwriter_memo", sentence, PROBABILITY, REAL_REASONS)[1] is None
    )
    fico_only = REAL_REASONS[:1]
    assert (
        check_output("underwriter_memo", sentence, PROBABILITY, fico_only)[1]
        is not None
    )


@pytest.mark.parametrize(
    "sentence",
    [
        "The applicant owes a lot on several cards.",
        "Her student loans add up.",
        "The applicant has a collections account and a recent foreclosure.",
        "Check the work history and pay stubs.",
        "There are further issues we have not listed.",
        "She is expecting a baby soon.",
        "The applicant is a baby boomer nearing retirement.",
        "The applicant uses a wheelchair.",
        "The applicant has a serious medical condition.",
        "The applicant speaks limited English.",
        "The applicant receives SNAP benefits and alimony.",
        "Her boyfriend helps with bills.",
        "Mrs. Lopez seems reliable.",
        "The applicant lives in a rural area.",
        "The applicant is a member of a minority group.",
        "The borrower is a 34 year old nurse.",
    ],
)
def test_rejects_more_risky_wording(sentence):
    _, problem = check_output(
        "underwriter_memo", memo(sentence), PROBABILITY, REAL_REASONS
    )
    assert problem is not None


@pytest.mark.parametrize(
    "kind, opening",
    [
        ("decline_letter", "Good news: you qualify!"),
        ("decline_letter", "Welcome aboard, your loan has been approved."),
        (
            "approval_note",
            "This loan does not meet our standards and we will not lend.",
        ),
    ],
)
def test_rejects_wrong_tone_for_the_band(kind, opening):
    if kind == "decline_letter":
        parts = {"opening": opening, "advice": REAL_ADVICE, "closing": "Thank you."}
    else:
        parts = {"paragraphs": [opening]}
    _, problem = check_output(kind, json.dumps(parts), PROBABILITY, REAL_REASONS)
    assert "contradicts" in problem


def test_dashes_used_as_punctuation_are_replaced(monkeypatch):
    en_dash, em_dash = "\u2013", "\u2014"
    reply = json.dumps(
        {
            "paragraphs": [
                f"Check the FICO score (R01) {en_dash} 662.",
                f"The Debt-to-income ratio{em_dash}35{em_dash}is worth a look.",
            ]
        }
    )
    parts, problem = check_output("underwriter_memo", reply, PROBABILITY, REASONS)
    assert problem is None
    assert parts["paragraphs"] == [
        "Check the FICO score (R01), 662.",
        "The Debt-to-income ratio, 35, is worth a look.",
    ]
    fake_llm([reply], monkeypatch)
    text = write_text("Review", PROBABILITY, REASONS)
    assert en_dash not in text["body"] and em_dash not in text["body"]
    assert "Debt-to-income" in text["body"]  # normal hyphens stay


def test_every_prompt_asks_for_no_dashes():
    for name in ["approval_note", "underwriter_memo", "decline_letter"]:
        prompt = (llm_outputs.PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
        assert "Do not use dashes as punctuation" in prompt


def test_approval_note_prompt_is_neutral_about_the_factors():
    prompt = llm_outputs.build_prompt("Approve", 0.04, REASONS)
    assert "strongest factors in the score" in prompt
    assert "routine check" in prompt
    assert "pushed the risk up" not in prompt


def test_routine_verification_is_not_mistaken_for_income_verification():
    # A good approval note must not be rejected for the word "verification".
    note = memo(
        "The application meets the approve rule. The FICO score of 662 is noted for routine "
        "verification, as is the debt-to-income ratio of 35."
    )
    assert check_output("approval_note", note, 0.04, REASONS)[1] is None
    # Wording about the income verification status is still a factor that is not a given reason.
    leak = memo(
        "The income verification status is not verified, so check the FICO score."
    )
    assert "verif" in check_output("approval_note", leak, 0.04, REASONS)[1]


# ---------- Values with units (display_value) ----------

UNIT_REASONS = [
    {"code": "R04", "feature": "annual_inc", "label": "Annual income", "value": 42000.0,
     "display_value": "$42,000", "sentence": "The annual income raised the estimated risk.",
     "impact": 0.4},
    {"code": "R08", "feature": "credit_history_years", "label": "Length of credit history",
     "value": 48.75, "display_value": "48.8 years",
     "sentence": "The length of credit history raised the estimated risk.", "impact": 0.3},
    {"code": "R17", "feature": "loan_to_income", "label": "Loan amount relative to income",
     "value": 0.5, "display_value": "0.50 (50% of annual income)",
     "sentence": "The loan amount relative to income raised the estimated risk.", "impact": 0.2},
]  # fmt: skip


@pytest.mark.parametrize(
    "sentence",
    [
        "Annual income (R04) is $42,000, so check the income documents.",
        "The Length of credit history (R08) is 48.8 years.",
        "Loan amount relative to income (R17) is 0.50 (50% of annual income).",
        "The loan amount is 50% of annual income and income is 42,000.",
    ],
)
def test_checker_accepts_values_with_units(sentence):
    _, problem = check_output("underwriter_memo", memo(sentence), 0.3, UNIT_REASONS)
    assert problem is None


@pytest.mark.parametrize(
    "sentence, problem_word",
    [
        ("Annual income (R04) is $50,000.", "money"),
        ("Annual income (R04) is $42,000 and the loan is $9,000.", "money"),
        ("The Length of credit history (R08) is 52.3 years.", "52.3"),
        ("The loan amount is 75% of annual income.", "75"),
    ],
)
def test_checker_still_rejects_invented_values(sentence, problem_word):
    _, problem = check_output("underwriter_memo", memo(sentence), 0.3, UNIT_REASONS)
    assert problem is not None and problem_word in problem


def test_category_value_is_not_mistaken_for_another_factor():
    purpose = {"code": "R20", "feature": "purpose", "label": "Loan purpose",
               "value": "CREDIT_CARD", "display_value": "credit card",
               "sentence": "The stated purpose of the loan raised the estimated risk.",
               "impact": 0.2}  # fmt: skip
    ok = memo("Loan purpose (R20): credit card. Confirm the stated purpose.")
    assert check_output("underwriter_memo", ok, 0.3, [purpose])[1] is None


def test_decline_letter_lists_values_with_units():
    text = write_text("Decline", 0.6, UNIT_REASONS, use_llm=False)
    assert "- Annual income (R04): $42,000. The annual income" in text["body"]
    assert "- Length of credit history (R08): 48.8 years." in text["body"]


def test_template_memo_uses_values_with_units():
    text = write_text("Review", 0.3, UNIT_REASONS, use_llm=False)
    assert "Annual income ($42,000)" in text["body"]
    assert (
        "Loan amount relative to income (0.50 (50% of annual income))" in text["body"]
    )


LOAN_REASON = [
    {"code": "R01", "feature": "loan_amnt", "label": "Loan amount", "value": 1000.0,
     "display_value": "$1,000", "sentence": "The loan amount raised the estimated risk.",
     "impact": 0.4},
]  # fmt: skip


@pytest.mark.parametrize("kind", ["underwriter_memo", "approval_note"])
@pytest.mark.parametrize(
    "sentence",
    ["The Loan amount (R01) is $1,000,000.", "The Loan amount (R01) is $1,0000."],
)
def test_given_amount_is_not_cut_out_of_a_bigger_amount(kind, sentence):
    _, problem = check_output(kind, memo(sentence), 0.3, LOAN_REASON)
    assert problem is not None


@pytest.mark.parametrize("kind", ["underwriter_memo", "approval_note"])
def test_given_amount_on_its_own_still_passes(kind):
    sentence = "The Loan amount (R01) is $1,000, which is worth a check."
    assert check_output(kind, memo(sentence), 0.3, LOAN_REASON)[1] is None


@pytest.mark.parametrize("number", ["0", "0.2", "16", "0.16"])
def test_probability_rounded_into_another_number_is_rejected(number):
    sentence = f"The estimated probability of default is {number}."
    _, problem = check_output("underwriter_memo", memo(sentence), 0.153, LOAN_REASON)
    assert problem is not None and "number" in problem


@pytest.mark.parametrize("shown", ["15.3%", "15%", "0.153", "0.15"])
def test_probability_as_shown_is_accepted(shown):
    sentence = f"The estimated probability of default is {shown}."
    assert (
        check_output("underwriter_memo", memo(sentence), 0.153, LOAN_REASON)[1] is None
    )


# ---------- "What you can do": advice in the decline letter ----------


def letter_with_advice(advice):
    return json.dumps(
        {
            "opening": "Thank you for applying. We cannot approve the loan.",
            "advice": advice,
            "closing": "Thank you.",
        }
    )


def test_good_advice_goes_into_the_letter_after_the_reasons(monkeypatch):
    fake_llm([GOOD_LETTER], monkeypatch)
    text = write_text("Decline", PROBABILITY, REASONS)
    assert text["source"] == "llm"
    body = text["body"]
    assert f"What you can do:\n- FICO score: {GOOD_ADVICE['R01']}" in body
    assert f"- Debt-to-income ratio: {GOOD_ADVICE['R03']}" in body
    # Order: opening, reasons (from code), advice, closing, then the fixed ECOA notice.
    assert body.index("The main reasons") < body.index("What you can do:")
    assert body.index("What you can do:") < body.index(llm_outputs.DECLINE_NOTICE)


def test_prompt_asks_for_one_advice_entry_per_reason_code():
    prompt = llm_outputs.build_prompt("Decline", PROBABILITY, REASONS)
    assert '"advice": {"R01": "advice", "R03": "advice"}' in prompt
    assert "not given" in prompt and "Make no promises" in prompt


@pytest.mark.parametrize(
    "r01_advice, problem_word",
    [
        # an extra factor that is not a given reason
        (
            "Paying down your credit card balances will raise your credit score.",
            "credit card",
        ),
        # a protected characteristic
        ("At your age, a credit score improves slowly.", "protected"),
        # a number that is not a given value
        ("Aim for a credit score above 700 before applying again.", "700"),
        # a reason code shown to the applicant
        ("Your FICO score (R01) can improve over time.", "reason code"),
        # promises
        ("Raise your credit score and you will be approved.", "promise"),
        ("We guarantee a better result once your credit score improves.", "promise"),
        # something misleading
        ("Hide your old accounts to lift your credit score.", "misleading"),
        # a factor the model does not use
        ("Ask your employer to vouch for your credit score.", "does not use"),
    ],
)
def test_bad_advice_is_rejected_and_falls_back_to_the_tips(
    r01_advice, problem_word, monkeypatch
):
    reply = letter_with_advice({**GOOD_ADVICE, "R01": r01_advice})
    _, problem = check_output("decline_letter", reply, PROBABILITY, REASONS)
    assert problem is not None and problem_word in problem
    assert problem.startswith("advice for R01")
    calls = fake_llm([reply, reply], monkeypatch)
    text = write_text("Decline", PROBABILITY, REASONS)
    assert len(calls) == 2  # first try plus one retry
    assert text["source"] == "template"
    assert r01_advice not in text["body"]
    assert f"- FICO score: {llm_outputs.FALLBACK_TIPS['fico_score']}" in text["body"]
    assert f"- Debt-to-income ratio: {llm_outputs.FALLBACK_TIPS['dti']}" in text["body"]


@pytest.mark.parametrize(
    "advice",
    [
        {"R01": GOOD_ADVICE["R01"]},  # one reason has no advice
        {
            **GOOD_ADVICE,
            "R09": "Apply for credit less often.",
        },  # a reason that was not given
        {**GOOD_ADVICE, "R03": ""},  # empty advice
        [GOOD_ADVICE["R01"], GOOD_ADVICE["R03"]],  # not keyed by code
    ],
)
def test_advice_must_have_one_entry_per_given_reason(advice):
    _, problem = check_output(
        "decline_letter", letter_with_advice(advice), PROBABILITY, REASONS
    )
    assert problem is not None and "advice" in problem


def test_advice_dashes_are_replaced():
    advice = {
        **GOOD_ADVICE,
        "R01": "A credit score improves with time \u2014 pay on time.",
    }
    parts, problem = check_output(
        "decline_letter", letter_with_advice(advice), PROBABILITY, REASONS
    )
    assert problem is None
    assert parts["advice"]["R01"] == "A credit score improves with time, pay on time."


def test_advice_may_use_the_given_value():
    advice = {
        **GOOD_ADVICE,
        "R01": "Your credit score of 662 improves when bills are paid.",
    }
    _, problem = check_output(
        "decline_letter", letter_with_advice(advice), PROBABILITY, REASONS
    )
    assert problem is None


NOT_GIVEN_REASON = [
    {"code": "R03", "feature": "emp_length", "label": "Length of employment", "value": None,
     "display_value": "not given",
     "sentence": "The length of employment (or its absence) raised the estimated risk.",
     "impact": 0.3},
]  # fmt: skip


def test_not_given_reason_must_ask_for_the_information(monkeypatch):
    improve = letter_with_advice({"R03": "Try to improve your length of employment."})
    _, problem = check_output("decline_letter", improve, 0.6, NOT_GIVEN_REASON)
    assert "does not ask for the missing information" in problem
    ask = letter_with_advice(
        {
            "R03": "Please tell us your length of employment, as this was missing from your "
            "application. We can look at your application again once we have this information."
        }
    )
    assert check_output("decline_letter", ask, 0.6, NOT_GIVEN_REASON)[1] is None
    # Two bad answers: the fallback asks for the information too.
    fake_llm([improve, improve], monkeypatch)
    text = write_text("Decline", 0.6, NOT_GIVEN_REASON)
    assert text["source"] == "template"
    assert (
        "- Length of employment: Please send us your length of employment, as this "
        "information was missing from your application." in text["body"]
    )


def test_every_reason_code_feature_has_a_fallback_tip():
    assert set(explain.REASON_CODES) <= set(llm_outputs.FALLBACK_TIPS)


SAMPLE_VALUES = {
    "loan_amnt": 20000, "term": 60, "emp_length": 2, "annual_inc": 42000, "dti": 31.2,
    "delinq_2yrs": 2, "fico_score": 662, "credit_history_years": 4.5, "inq_last_6mths": 3,
    "open_acc": 14, "pub_rec": 1, "revol_bal": 15000, "revol_util": 88.0, "total_acc": 30,
    "mort_acc": 0, "pub_rec_bankruptcies": 1, "loan_to_income": 0.48,
    "home_ownership": "RENT", "verification_status": "Not Verified",
    "purpose": "debt_consolidation", "application_type": "Individual",
}  # fmt: skip


@pytest.mark.parametrize("missing", [False, True])
def test_every_fallback_tip_passes_the_advice_checker(missing):
    """The fixed tips must pass the same checks as the LLM advice, for a value and for
    "not given"."""
    for feature, info in explain.REASON_CODES.items():
        value = None if missing else SAMPLE_VALUES[feature]
        reason = {**info, "feature": feature, "value": value, "impact": 0.1,
                  "display_value": explain.display_value(feature, value)}  # fmt: skip
        advice = llm_outputs.fallback_advice([reason])
        reply = letter_with_advice(advice)
        _, problem = check_output("decline_letter", reply, 0.6, [reason])
        assert problem is None, (feature, problem)
        if missing:
            assert advice[info["code"]].startswith("Please send us your")


def test_decline_letter_without_reasons_has_no_advice_section():
    reply = letter_with_advice({})
    parts, problem = check_output("decline_letter", reply, 0.6, [])
    assert problem is None
    body = llm_outputs.compose_body("decline_letter", parts, [])
    assert "What you can do" not in body


# ---------- Age, promises, spelled numbers, misleading tips, cache ----------

FICO_REASON = REASONS[0]
HISTORY_REASON = {"code": "R08", "feature": "credit_history_years",
                  "label": "Length of credit history", "value": 2.1,
                  "display_value": "2.1 years", "sentence": "The credit history is short.",
                  "impact": 0.3}  # fmt: skip
UTILISATION_REASON = {"code": "R12", "feature": "revol_util",
                      "label": "Revolving credit utilisation", "value": 85.0,
                      "display_value": "85.0%", "sentence": "Revolving credit use is high.",
                      "impact": 0.3}  # fmt: skip


def advice_problem(text, reason):
    """The checker's problem for one advice entry, or None when it passes."""
    return llm_outputs.check_advice({reason["code"]: text}, [reason])[1]


@pytest.mark.parametrize(
    "text",
    [
        "At the age of sixty your credit history is short, and it grows with time.",
        "Since you are sixty, your credit history of 2.1 years grows with time.",
        "Young people often have a short credit history; it grows with time.",
        "As a young borrower, build your credit score slowly.",
        "As an older borrower, your credit score may recover slowly.",
        "Because you are a senior, your credit score counts less.",
    ],
)
def test_the_persons_age_is_rejected(text):
    assert llm_outputs.protected_problem(text.lower()) is not None


@pytest.mark.parametrize(
    "text",
    [
        "the age of your credit history (2.1 years) grows with time.",
        "a longer account age helps.",
        "the age of the oldest credit line matters.",
        "the age of the applicant's accounts is short.",
        "the credit age is short.",
    ],
)
def test_account_age_wording_is_allowed(text):
    assert llm_outputs.protected_problem(text) is None


@pytest.mark.parametrize(
    "text, reason, kind",
    [
        (("Paying every bill on time will raise your credit score, and your next "
          "application will succeed."), FICO_REASON, "promise"),
        ("Keep paying on time and you'll qualify next time.", FICO_REASON, "promise"),
        ("Keep paying on time and you\u2019ll qualify next time.", FICO_REASON, "promise"),
        ("Once your credit score improves we can approve the loan.", FICO_REASON,
         "promise"),
        ("Keep your revolving credit utilisation below thirty percent.",
         UTILISATION_REASON, "number in words"),
        ("Keep your revolving credit utilisation below thirty per cent.",
         UTILISATION_REASON, "number in words"),
    ],
)  # fmt: skip
def test_promises_and_spelled_numbers_in_advice_are_rejected(text, reason, kind):
    problem = advice_problem(text, reason)
    assert problem is not None and kind in problem


@pytest.mark.parametrize(
    "text",
    [
        "Take a payday loan to pay every bill on time.",
        "A title loan can help you pay every bill on time.",
        "A cash advance can help you pay every bill on time.",
        "Ask a friend to cosign so your credit score looks better.",
        "Close old accounts to raise your credit score.",
        "Borrow from friends to pay every bill on time.",
    ],
)
def test_misleading_tips_are_rejected(text):
    problem = advice_problem(text, FICO_REASON)
    assert problem is not None and "misleading" in problem


def test_opening_new_cards_is_rejected_but_avoiding_them_is_fine():
    # "card" is a fine topic for revolving utilisation, so only the misleading tip is caught.
    problem = advice_problem(
        "Open new credit cards to lower your revolving credit utilisation.",
        UTILISATION_REASON,
    )
    assert problem is not None and "misleading" in problem
    good = (
        "Avoid opening new credit cards; paying down card balances lowers your revolving "
        "credit utilisation."
    )
    assert advice_problem(good, UTILISATION_REASON) is None


def test_a_cached_answer_is_checked_again(monkeypatch):
    """A cached answer that fails the current checker is not trusted: it is asked for again."""
    bad_advice = {
        **GOOD_ADVICE,
        "R01": "Keep paying on time and you'll qualify next time.",
    }
    bad_parts = {"opening": "We cannot approve the loan.", "advice": bad_advice,
                 "closing": "Thank you."}  # fmt: skip
    prompt = llm_outputs.build_prompt("Decline", PROBABILITY, REASONS)
    cache = {prompt: (bad_parts, "old/model")}
    monkeypatch.setattr(llm_outputs, "open_cache", lambda: cache)
    calls = fake_llm([GOOD_LETTER], monkeypatch)
    text = write_text("Decline", PROBABILITY, REASONS)
    assert len(calls) == 1
    assert text["source"] == "llm" and text["provider"] == "fake/model"
    assert "qualify" not in text["body"]
    assert cache[prompt][1] == "fake/model"  # the good answer replaced the bad one


# ---------- Ages in any text, soft promises, fractions, false positives ----------

DTI_REASON = REASONS[1]
DTI_36_REASON = {**REASONS[1], "value": 36.2, "display_value": "36.2%"}


@pytest.mark.parametrize(
    "text",
    [
        "The applicant is sixty and the credit score is low.",
        "At sixty-two, the applicant's credit history is short.",
        "She is 62, so the credit history is short.",
        "They are seventy and paying down debt.",
        "Your generation often has a short credit history.",
        "As a student, your credit history is short.",
        "People your age often have a short credit history.",
    ],
)
def test_age_in_any_wording_is_rejected(text):
    assert llm_outputs.protected_problem(text.lower()) is not None


def test_memo_with_a_spelled_age_is_rejected():
    memo = json.dumps(
        {"paragraphs": ["The applicant is sixty and the Credit score (R07) is 640."]}
    )
    reasons = [{**REASONS[0], "code": "R07", "label": "Credit score", "value": 640.0,
                "display_value": "640"}]  # fmt: skip
    parts, problem = check_output("underwriter_memo", memo, 0.5, reasons)
    assert parts is None and "age" in problem


@pytest.mark.parametrize(
    "text",
    [
        "The revolving utilisation is thirty percent of the limit.",
        "The applicant is 3 months behind on one account.",
    ],
)
def test_numbers_that_are_not_ages_are_not_protected(text):
    assert llm_outputs.protected_problem(text.lower()) is None


@pytest.mark.parametrize(
    "text, reason",
    [
        ("Once your credit score improves, we expect to approve your application.",
         FICO_REASON),
        ("Raise your credit score and we would approve a new application.", FICO_REASON),
        ("With a better credit score your chances of approval are very good.",
         FICO_REASON),
        ("Improve your credit score and you should get the loan next time.", FICO_REASON),
        ("Keep your revolving utilization to about a third of your limit.",
         UTILISATION_REASON),
        ("Keep your revolving utilization under a quarter of your limit.",
         UTILISATION_REASON),
        ("Bring your revolving utilization down to half of what it is now.",
         UTILISATION_REASON),
    ],
)  # fmt: skip
def test_soft_promises_and_fractions_in_advice_are_rejected(text, reason):
    assert advice_problem(text, reason) is not None


@pytest.mark.parametrize(
    "text, reason",
    [
        (("Do not close your old accounts; paying on time is one of the best ways to help "
         "your credit score."), FICO_REASON),
        ("Paying off one of your debts lowers your debt-to-income ratio of 36.2%.",
         DTI_36_REASON),
        (("Avoid opening new credit cards you do not need; paying every bill on time helps "
         "your credit score."), FICO_REASON),
        (("A credit score usually improves with on-time payments, and we would be glad to "
         "review a new application."), FICO_REASON),
    ],
)  # fmt: skip
def test_good_advice_with_one_of_or_a_negated_tip_passes(text, reason):
    assert advice_problem(text, reason) is None


@pytest.mark.parametrize(
    "text",
    [
        "Dispute every item on your credit report to raise your credit score.",
        "Dispute accurate items on your credit report so your credit score goes up.",
        "Ask the bureau to remove items, even accurate ones, from your credit report.",
    ],
)
def test_misleading_dispute_advice_is_rejected(text):
    problem = advice_problem(text, FICO_REASON)
    assert problem is not None and "misleading" in problem
