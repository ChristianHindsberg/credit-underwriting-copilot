# Trident Financial: Credit Underwriting Copilot

A loan underwriting app where the model scores, the LLM writes, and a person decides.

Enter a personal loan application (or upload a CSV of them) and the app:

- estimates the **probability of default** with a calibrated LightGBM model,
- puts the applicant in **Approve, Review or Decline**,
- shows the **three factors** that raised the risk most (SHAP),
- drafts an **approval note, underwriter memo or decline letter** with an LLM, checked before anyone sees it,
- and lets the underwriter accept, override or ask for more information, then sends the **decision email**.

![Batch scoring with three applicants, one per band](reports/screenshots/batch_bands.png)

## Highlights

| | |
|---|---|
| **8% target held out of time** | Approved loans were set to default at most 8% on 2015 H1 data. On unseen 2015 H2 data they defaulted at **7.37%**. |
| **Risk split into clear bands** | On the test set: Approve 32% of applicants (7.4% default), Review 58% (22.1%), Decline 9% (51.4%). |
| **Explainable decisions** | Every result shows its top 3 reasons, and a decline letter lists them as required by the Equal Credit Opportunity Act. |
| **LLM with guardrails** | The LLM only writes text. A checker blocks protected traits, made-up numbers and promises; if it fails twice, a fixed template is used. |
| **Manager control panel** | Move the risk appetite from 4% to 12% and see the new approve cut and approval share right away. Every change is versioned and logged. |

## Screenshots

**A decline, explained.** The score, the rule that fired, the top 3 reasons and a decline letter with advice for each reason.

![Decline result with reasons and letter](reports/screenshots/result_decline.png)

<table>
<tr>
<td width="50%"><b>Control panel</b><br><img src="reports/screenshots/control_panel.png" alt="Control panel"></td>
<td width="50%"><b>Decision email</b><br><img src="reports/screenshots/email_decline.png" alt="Decline email"></td>
</tr>
</table>

<details>
<summary>More screenshots</summary>

| | |
|---|---|
| Approve ![Approve](reports/screenshots/approve.png) | Review ![Review](reports/screenshots/review.png) |
| Approval email ![Approval email](reports/screenshots/email_approve.png) | Information request ![Information request](reports/screenshots/email_info_request.png) |
| Risk appetite at 6% ![Control panel at 6%](reports/screenshots/control_panel_6pct.png) | Model selector ![Model selector](reports/screenshots/model_selector.png) |

</details>

## How it works

```mermaid
flowchart LR
    A[Application] --> B[Model<br/>default probability]
    B --> C[Band<br/>Approve / Review / Decline]
    C --> D[Top 3 reasons<br/>SHAP]
    D --> E[LLM draft<br/>note, memo or letter]
    E --> F{Checker}
    F -- passes --> G[Underwriter<br/>accept, override, ask for info]
    F -- fails twice --> T[Fixed template] --> G
    G --> H[Decision email<br/>+ audit log]
```

1. **Data:** Lending Club loans issued 2012 to 2015, using only the 21 fields known when someone applies.
2. **Model:** LightGBM, calibrated so a score of 0.20 really means about a 20% chance of default. XGBoost,
   CatBoost and a small neural network can be picked instead.
3. **Bands:** Approve below the cut that keeps approved defaults at 8%, Decline above 0.40, Review in
   between. Missing income, a debt-to-income ratio above 45, or a loan above half of annual income always
   goes to Review.
4. **Text:** the LLM gets only the band, the score and the three reasons. In a decline letter, code inserts
   the reasons and the legal notice, so the LLM cannot drop or invent one.
5. **Decision:** every action goes to `audit_log.csv`. Emails are saved to `outbox/` and only sent if SMTP
   is configured.

## Model results

The data is split by time, the way a lender meets new applicants: train 2012 to 2014 (411,274 loans),
validation 2015 H1 (162,745), test 2015 H2 (212,801, 20.06% defaults). Everything was tuned on validation.

| Model | Test PR AUC (95% CI) | Test ROC AUC | Brier |
|---|---|---|---|
| **LightGBM (default)** | 0.410 [0.405, 0.415] | 0.728 | 0.1420 |
| XGBoost | 0.410 [0.405, 0.415] | 0.728 | 0.1420 |
| CatBoost | 0.410 [0.405, 0.415] | 0.728 | 0.1419 |
| Neural network (MLP) | 0.395 [0.390, 0.399] | 0.719 | 0.1436 |

The three tree models tie, so the app uses LightGBM as the simplest of them. Logistic regression and the
MLP are clearly behind (`reports/leaderboard.csv`).

<table>
<tr>
<td width="50%"><img src="reports/figures/approval_vs_bad_rate.png" alt="Approval rate vs default rate"><br>
<b>Approve more, accept more risk.</b> The dot is the 8% cut; validation and test curves almost overlap.</td>
<td width="50%"><img src="reports/figures/calibration.png" alt="Calibration"><br>
<b>The probabilities can be trusted.</b> After calibration, predicted and observed default rates line up.</td>
</tr>
<tr>
<td width="50%"><img src="reports/figures/shap_summary.png" alt="SHAP summary"><br>
<b>What drives risk.</b> Loan term, FICO score and debt-to-income matter most.</td>
<td width="50%"><img src="reports/figures/fairness_groups.png" alt="Fairness by group"><br>
<b>Fairness check.</b> Among approved loans the default rate stays between 5.6% and 9.0% in every income,
home ownership and state group.</td>
</tr>
</table>

<details>
<summary>More figures</summary>

| | |
|---|---|
| ![ROC](reports/figures/roc.png) | ![Precision-recall](reports/figures/pr.png) |
| ![Leaderboard](reports/figures/leaderboard.png) | ![ROC AUC by quarter](reports/figures/fairness_by_quarter.png) |

ROC AUC by quarter stays between 0.716 and 0.731 out of time, while the default rate rose from about 15%
to about 20% (`reports/fairness_by_quarter.csv`).

</details>

## Run it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/). The trained models are in the repo, so no data
download is needed.

```
uv sync
uv run python run_app.py
```

The app opens at http://127.0.0.1:8000. Click **Load example: Decline**, then **Run assessment**.

Tests: `uv run pytest -q` (419 tests; 4 are skipped unless the prepared data in `data/processed/` exists).

<details>
<summary>Environment variables (all optional)</summary>

Without LLM keys the app still works and uses the template texts.

| Variable | Use |
|---|---|
| `GROQ_API_KEY`, `CEREBRAS_API_KEY`, `GEMINI_API_KEY` | LLM providers, tried in the order listed in `config.yaml` |
| `WANDB_API_KEY` | W&B Weave tracing of LLM calls and experiment tracking when training |
| `MANAGER_PIN` | When set, control panel changes need this PIN |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | Send decision emails for real (STARTTLS). `SMTP_FROM` is optional |

When the app stops it clears `audit_log.csv` and `outbox/` (switch this off in the control panel). Manager
settings in `settings.json` are kept.

</details>

<details>
<summary>Retrain the models</summary>

1. Download `accepted_2007_to_2018Q4.csv.gz` from the
   [Kaggle mirror of the Lending Club data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
   (CC0-1.0) into `data/raw/`.
2. Prepare the data, search, train, evaluate, and rebuild the risk curves and fairness tables:

   ```
   uv run python -m credit_copilot.prepare_data data/raw/accepted_2007_to_2018Q4.csv.gz data/processed/loans.parquet
   uv run python -m credit_copilot.train search --base .
   uv run python -m credit_copilot.train finish --base .
   uv run python -m credit_copilot.evaluate --base .
   uv run python -m credit_copilot.risk_curve --base .
   uv run python -m credit_copilot.fairness
   ```

Training logs to Weights & Biases; set `WANDB_MODE=offline` if you do not use it. The search was run on a
Colab GPU with `notebooks/colab_train.ipynb` (data preparation, search, finish and evaluate).

</details>

## Project structure

```
api/main.py              FastAPI app: scoring, batch, decisions, settings
web/                     front end in plain HTML, CSS and JavaScript
config.yaml              default cuts, risk appetite, override limits, LLM models, email
src/credit_copilot/
  prepare_data.py        load, label, features, time split
  train.py               model search, calibration, thresholds
  evaluate.py            test scoring and figures
  explain.py             SHAP reasons and reason codes
  decide.py              bands, override rules, missing information
  llm_outputs.py         prompts, LLM calls, checker, template fallback
  pipeline.py            scores one applicant or a batch
  email_out.py           decision emails: build, save, send
  settings.py            manager settings, versions and change log
  risk_curve.py          approve cut for each risk appetite
  fairness.py            results by group and by quarter
models/                  one folder per model: model, calibrator, metadata, risk curve
reports/                 leaderboard, fairness tables, figures, screenshots
tests/                   pytest tests
```

## Limitations

- **Approved loans only.** Lending Club only shows outcomes for loans it approved, so scores for very risky
  applicants are less reliable.
- **Old data.** The data ends in 2015; a real lender would retrain on recent loans.
- **One person is not a population.** A ROC AUC of 0.73 ranks applicants well, but even the Approve band
  defaults 7.4% of the time.
- **SHAP explains the model, not the world.** The reasons say what raised this model's score, not what
  causes default.
- **The checker is a keyword checker.** It can miss a harmful paraphrase, which is why the decline reasons
  are inserted by code and a person reviews every decision.
- **Some loans were left out.** Many 60-month loans from 2014 and 2015 had no final outcome yet and were
  dropped, so results for 60-month loans are biased.
- **The test split was scored four times** during development (after bug fixes and a model rebuild). No
  model, calibrator or threshold was chosen from it.
- **Only the default settings were tested.** Other control panel settings have validation numbers only.

## License

MIT, see [LICENSE](LICENSE). Data: Lending Club via Kaggle, CC0-1.0.
