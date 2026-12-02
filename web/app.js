// Trident Financial (Credit Underwriting Copilot) front end. Talks to the FastAPI endpoints in api/main.py.

const TEXT_TITLES = {
  approval_note: "Approval note",
  underwriter_memo: "Underwriter memo",
  decline_letter: "Decline letter",
};

// Only adverse reasons are returned, so a low-risk applicant can have none.
const NO_REASONS = "No feature pushed this score towards default.";

// Same simple check as the server (EMAIL_PATTERN in email_out.py): something@something.something,
// with no spaces and none of , ; < > " ( ) in either part.
function looksLikeEmail(address) {
  return /^[^@\s,;<>"()]+@[^@\s,;<>"()]+\.[^@\s,;<>"()]+$/.test(address);
}

// ---------- small helpers ----------

// Create an element with an optional class and text (text is never parsed as HTML).
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function percent(probability) {
  return (probability * 100).toFixed(1) + "%";
}

function badge(band) {
  return el("span", "badge " + band, band);
}

function sourceTag(text) {
  const label = text.source === "llm" ? "source: LLM · " + text.provider : "source: template";
  return el("span", "source-tag", label);
}

// Send a request and return the parsed JSON reply. On an error, throw with the server's message.
async function callApi(url, options) {
  const response = await fetch(url, options);
  const body = await response.text();
  let data = null;
  try {
    data = JSON.parse(body);
  } catch {
    data = null;
  }
  if (!response.ok) {
    let message = "Request failed (" + response.status + ")";
    if (data && Array.isArray(data.detail)) message = data.detail[0].msg; // FastAPI validation error (422)
    else if (data && data.detail) message = data.detail;
    throw new Error(message);
  }
  return data;
}

// ---------- tabs ----------

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".view").forEach((view) => {
      view.hidden = view.id !== tab.dataset.view;
    });
  });
});

// ---------- model selectors ----------

// One line per model, for example "LightGBM · gradient boosted trees · val PR AUC 0.4123 (default)".
function modelLabel(model, defaultId) {
  let label = model.display_name + " · " + model.architecture.replaceAll("_", " ");
  if (typeof model.val_pr_auc === "number") label += " · val PR AUC " + model.val_pr_auc.toFixed(4);
  if (model.model_id === defaultId) label += " (default)";
  return label;
}

// Fill both model selectors (single and batch) and preselect the default model.
async function loadModels() {
  const selects = [document.getElementById("model-single"), document.getElementById("model-batch")];
  try {
    const data = await callApi("/models");
    selects.forEach((select) => {
      select.replaceChildren();
      data.models.forEach((model) => select.add(new Option(modelLabel(model, data.default), model.model_id)));
      select.value = data.default;
    });
  } catch (error) {
    selects.forEach((select) => select.add(new Option("Could not load models: " + error.message, "")));
  }
}

// Query string for the chosen model ("" means the server's default).
function modelQuery(selectId) {
  const modelId = document.getElementById(selectId).value;
  return modelId ? "?model_id=" + encodeURIComponent(modelId) : "";
}

// ---------- single applicant: examples and form ----------

const form = document.getElementById("applicant-form");

// Put a value into a form field. A select gets a new option if the value is not in its list.
function setField(name, value) {
  const field = form.elements[name];
  if (!field) return;
  const text = value === null ? "" : String(value).trim();
  if (field.tagName === "SELECT" && text && ![...field.options].some((o) => o.value === text)) {
    field.add(new Option(text, text));
  }
  field.value = text;
}

async function loadExamples() {
  const buttons = document.getElementById("example-buttons");
  let data;
  try {
    data = await callApi("/examples");
  } catch (error) {
    buttons.append(el("span", "muted", "Could not load examples: " + error.message));
    return;
  }
  data.examples.forEach((example) => {
    const button = el("button", "btn secondary", "Load example: " + example.band);
    button.type = "button";
    button.addEventListener("click", () => {
      form.reset();
      Object.entries(example.applicant).forEach(([name, value]) => setField(name, value));
    });
    buttons.appendChild(button);
  });
}

// Read the form into an applicant dict. Empty fields are left out (the server treats them as missing).
// The email is not part of the application: it is kept for the decision and never scored.
function readForm() {
  const applicant = {};
  for (const [name, value] of new FormData(form)) {
    if (name !== "email" && value.trim() !== "") applicant[name] = value.trim();
  }
  return applicant;
}

// "Clear form" does not reset a hidden field set from code, so clear the example id by hand.
form.addEventListener("reset", () => {
  form.elements.id.value = "";
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const runButton = form.querySelector("button[type=submit]");
  const status = document.getElementById("run-status");
  const email = form.elements.email.value.trim();
  if (email && !looksLikeEmail(email)) {
    status.textContent = "Error: '" + email + "' is not a valid email address.";
    return;
  }
  runButton.disabled = true;
  status.textContent = "Scoring…";
  try {
    const result = await callApi("/score" + modelQuery("model-single"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readForm()),
    });
    result.email = email;
    showResult(result, form.elements.issue_d.value);
    status.textContent = "Done.";
  } catch (error) {
    status.textContent = "Error: " + error.message;
  } finally {
    runButton.disabled = false;
  }
});

// ---------- single applicant: result ----------

function showResult(result, applicationDate) {
  document.getElementById("result-subtitle").textContent =
    "Applicant " + result.applicant_id + " · application date " + (applicationDate || "not given") +
    ". The model scores; a person decides.";
  document.getElementById("probability").textContent = percent(result.default_probability);
  document.getElementById("model-used").textContent = result.model_name + " (" + result.model_id + ")";
  const bandBadge = document.getElementById("band-badge");
  bandBadge.className = "badge " + result.band;
  bandBadge.textContent = result.band;
  document.getElementById("settings-used").textContent = settingsUsedText(result);
  document.getElementById("rule-fired").textContent = result.rule_fired;
  document.getElementById("overrides").textContent = result.overrides.length ? result.overrides.join("; ") : "None";
  showReasons(result.reasons);

  const detail = document.getElementById("single-detail");
  detail.replaceChildren(textCard(result, false), decisionCard(result));

  const section = document.getElementById("result");
  section.hidden = false;
  section.scrollIntoView({ behavior: "smooth" });
}

// For example "Version 3 · risk appetite 6.0% · approve cut 0.0925 · decline cut 0.40".
function settingsUsedText(result) {
  if (result.settings_version === undefined) return "Not recorded";
  const version = result.settings_version === 0 ? "Validated defaults (version 0)" : "Version " + result.settings_version;
  return version + " · risk appetite " + percent(result.risk_appetite) + " · approve cut " +
    result.approve_cut.toFixed(4) + " · decline cut " + result.decline_cut.toFixed(2);
}

// Horizontal bar per reason, scaled to the largest impact.
function showReasons(reasons) {
  const box = document.getElementById("reasons");
  box.replaceChildren();
  if (reasons.length === 0) {
    box.append(el("p", "", NO_REASONS));
    return;
  }
  const largest = Math.max(...reasons.map((r) => Math.abs(r.impact)), 0.0001);
  reasons.forEach((reason) => {
    const item = el("div", "reason");
    const labelRow = el("div", "reason-label");
    const value = reason.display_value;
    labelRow.append(el("span", "", `${reason.code} · ${reason.label} = ${value}`));
    labelRow.append(el("span", "", (reason.impact >= 0 ? "+" : "") + reason.impact.toFixed(2)));
    const track = el("div", "bar-track");
    const bar = el("div", "bar");
    bar.style.width = (100 * Math.abs(reason.impact)) / largest + "%";
    track.append(bar);
    item.append(labelRow, track, el("p", "muted", reason.sentence));
    box.append(item);
  });
}

// ---------- generated text and decision (used by both screens) ----------

function textCard(result, showApplicant) {
  const card = el("div", "card");
  const header = el("div", "card-header");
  const title = el("div", "card-title");
  let heading = TEXT_TITLES[result.text.kind] || result.text.kind;
  if (showApplicant) heading = "Applicant " + result.applicant_id + " · " + heading;
  title.append(el("h3", "", heading));
  if (showApplicant) title.append(badge(result.band));
  header.append(title, sourceTag(result.text));
  card.append(header, el("p", "generated-text", result.text.body));
  // The "What you can do" advice is part of the letter above and goes out with it.
  if (result.text.kind === "decline_letter" && result.reasons.length) {
    const adviceSource = result.text.source === "llm"
      ? "What you can do: written by the LLM for each reason and checked by the guardrails."
      : "What you can do: fixed tips for each reason (the LLM was skipped or its advice failed the checks).";
    card.append(el("p", "muted advice-note", adviceSource));
  }
  return card;
}

// Missing information the applicant can be asked for (only for a Review result).
function canRequestInfo(result) {
  return result.band === "Review" && Array.isArray(result.missing_info) && result.missing_info.length > 0;
}

function decisionCard(result) {
  const card = el("div", "card");
  card.append(el("h3", "", "Your decision"));

  const buttons = el("div", "button-row");
  const acceptButton = el("button", "btn primary", "Accept model band");
  const overrideButton = el("button", "btn secondary", "Override");
  buttons.append(acceptButton, overrideButton);

  // Request more information: only for a Review result with missing data. The band stays Review.
  const infoBox = el("div", "info-request");
  infoBox.hidden = !canRequestInfo(result);
  const infoButton = el("button", "btn secondary", "Request more information");
  if (canRequestInfo(result)) {
    const list = el("ul", "missing-list");
    result.missing_info.forEach((item) => list.append(el("li", "", item)));
    infoBox.append(el("p", "muted", "Missing from this application (the request email asks for exactly these):"),
      list, infoButton);
  }

  // Override form: new band and a written reason (the server rejects an empty reason).
  const overrideForm = el("div", "override-form");
  overrideForm.hidden = true;
  const fields = el("div", "override-fields");
  const bandLabel = el("label", "", "New band");
  const bandSelect = el("select");
  ["Approve", "Review", "Decline"].filter((b) => b !== result.band).forEach((b) => bandSelect.add(new Option(b, b)));
  bandLabel.append(bandSelect);
  const reasonLabel = el("label", "", "Reason (required for an override)");
  const reasonInput = el("textarea");
  reasonInput.rows = 2;
  reasonLabel.append(reasonInput);
  fields.append(bandLabel, reasonLabel);
  const recordButton = el("button", "btn primary", "Record override");
  overrideForm.append(fields, recordButton);

  // Applicant email, filled from the form or the batch CSV. It can be corrected here.
  const emailLabel = el("label", "email-field", "Applicant email (optional, for the decision email)");
  const emailInput = el("input");
  emailInput.type = "email";
  emailInput.placeholder = "name@example.com";
  emailInput.value = result.email || "";
  emailLabel.append(emailInput);

  const status = el("p", "decision-status");
  const emailStatus = el("p", "muted");
  const previewButton = el("button", "btn ghost", "Preview email");
  previewButton.hidden = true;
  const preview = el("div", "email-preview");
  preview.hidden = true;
  const note = el("p", "muted",
    "Every decision is appended to audit_log.csv with the time, applicant, model band, action, final band, " +
    "reason and email status. The decision email goes out only for a final Approve or Decline, never for " +
    "an accepted Review. A Review with missing information can instead get a request for that information.");

  // One line about the email, from the server's email_status.
  function emailMessage(reply) {
    if (reply.email_status === "sent") return "Sent to " + reply.email_to + ". Copy saved to " + reply.email_file + ".";
    if (reply.email_status === "outbox only") return "Saved to outbox: " + reply.email_file + " (SMTP not set up, not sent).";
    if (reply.email_status.startsWith("outbox only")) {
      return "Saved to outbox: " + reply.email_file + " (sending is switched off in the control panel, not sent).";
    }
    if (reply.email_status.startsWith("send failed")) {
      return "Email not sent (" + reply.email_status + "). Saved to outbox: " + reply.email_file + ".";
    }
    return "No email: " + reply.email_status.replace("none: ", "") + ".";
  }

  function showEmail(reply) {
    emailStatus.textContent = emailMessage(reply);
    preview.hidden = true;
    previewButton.textContent = "Preview email";
    previewButton.hidden = !reply.email_body;
    if (reply.email_body) {
      preview.replaceChildren(
        el("div", "label", "Subject"), el("p", "email-subject", reply.email_subject),
        el("div", "label", "To"), el("p", "", reply.email_to),
        el("div", "label", "Body"), el("pre", "", reply.email_body));
    }
  }

  async function sendDecision(action) {
    const email = emailInput.value.trim();
    if (email && !looksLikeEmail(email)) {
      status.className = "decision-status error";
      status.textContent = "'" + email + "' is not a valid email address.";
      return;
    }
    if (action === "request_info" && !email) {
      status.className = "decision-status error";
      status.textContent = "Fill in the applicant email to request more information.";
      return;
    }
    const body = { applicant_id: result.applicant_id, model_id: result.model_id, band: result.band, action: action, email: email };
    if (action === "override") {
      body.new_band = bandSelect.value;
      body.reason = reasonInput.value;
    }
    try {
      const reply = await callApi("/decision", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      status.className = "decision-status";
      status.textContent = action === "request_info"
        ? "Saved. Information requested; the band stays " + reply.final_band + "."
        : "Saved. Final band: " + reply.final_band + ".";
      showEmail(reply);
    } catch (error) {
      status.className = "decision-status error";
      status.textContent = error.message;
    }
  }

  previewButton.addEventListener("click", () => {
    preview.hidden = !preview.hidden;
    previewButton.textContent = preview.hidden ? "Preview email" : "Hide email";
  });

  acceptButton.addEventListener("click", () => sendDecision("accept"));
  overrideButton.addEventListener("click", () => { overrideForm.hidden = false; });
  recordButton.addEventListener("click", () => sendDecision("override"));
  infoButton.addEventListener("click", () => sendDecision("request_info"));

  card.append(emailLabel, buttons, overrideForm, infoBox, status, emailStatus, previewButton, preview, note);
  return card;
}

// ---------- batch ----------

const fileInput = document.getElementById("batch-file");
fileInput.addEventListener("change", () => {
  document.getElementById("file-name").textContent = fileInput.files[0] ? fileInput.files[0].name : "No file chosen";
});

document.getElementById("batch-run").addEventListener("click", async () => {
  if (!fileInput.files[0]) {
    document.getElementById("file-name").textContent = "Choose a CSV file first.";
    return;
  }
  const runButton = document.getElementById("batch-run");
  const upload = new FormData();
  upload.append("file", fileInput.files[0]);
  runButton.disabled = true;
  runButton.textContent = "Scoring…";
  try {
    const data = await callApi("/batch" + modelQuery("model-batch"), { method: "POST", body: upload });
    showBatch(data.results);
  } catch (error) {
    document.getElementById("file-name").textContent = "Error: " + error.message;
  } finally {
    runButton.disabled = false;
    runButton.textContent = "Score batch";
  }
});

function showBatch(results) {
  const counts = { Approve: 0, Review: 0, Decline: 0 };
  results.forEach((r) => { counts[r.band] += 1; });
  const modelName = results.length ? results[0].model_name : "";
  document.getElementById("batch-summary").textContent =
    `${results.length} scored with ${modelName} · ${counts.Approve} Approve · ${counts.Review} Review · ${counts.Decline} Decline`;

  const rows = document.getElementById("batch-rows");
  rows.replaceChildren();
  results.forEach((result) => {
    const row = el("tr");
    const bandCell = el("td");
    bandCell.append(badge(result.band));
    const topReason = result.reasons.length ? result.reasons[0].label : "None";
    row.append(el("td", "", result.applicant_id), el("td", "", percent(result.default_probability)),
      bandCell, el("td", "", result.rule_fired), el("td", "", topReason));
    row.addEventListener("click", () => {
      rows.querySelectorAll("tr").forEach((r) => r.classList.toggle("selected", r === row));
      const detail = document.getElementById("batch-detail");
      detail.replaceChildren(textCard(result, true), decisionCard(result));
      detail.scrollIntoView({ behavior: "smooth" });
    });
    rows.append(row);
  });

  document.getElementById("batch-results").hidden = false;
  const download = document.getElementById("batch-download");
  download.href = "/batch/download" + (results.length ? "?model_id=" + encodeURIComponent(results[0].model_id) : "");
  download.hidden = false;
  document.getElementById("batch-detail").replaceChildren();
}

// ---------- manager control panel ----------

let panelData = null; // the last reply from GET /settings

// The curve row for a target or a decline cut (the slider only gives exact steps).
function approveRow(curve, target) {
  let chosen = curve.approve_rows[0];
  curve.approve_rows.forEach((row) => {
    if (row.target_max_default_rate <= target + 1e-9) chosen = row;
  });
  return chosen;
}

function declineRow(curve, cut) {
  let chosen = curve.decline_rows[0];
  curve.decline_rows.forEach((row) => {
    if (row.decline_above <= cut + 1e-9) chosen = row;
  });
  return chosen;
}

function setText(id, text) {
  document.getElementById(id).textContent = text;
}

// Update the numbers under the sliders from the validation risk curves.
function updatePreview() {
  if (!panelData) return;
  const target = Number(document.getElementById("risk-appetite").value);
  const declineCut = Number(document.getElementById("decline-cut").value);
  const modelId = document.getElementById("default-model").value;
  setText("appetite-value", percent(target));
  setText("decline-value", declineCut.toFixed(2));

  const rows = document.getElementById("cut-rows");
  rows.replaceChildren();
  let highestCut = 0;
  Object.entries(panelData.curves).forEach(([id, curve]) => {
    const row = approveRow(curve, target);
    highestCut = Math.max(highestCut, row.approve_below);
    const name = curve.display_name + (id === modelId ? " (default)" : "");
    rows.append(rowOf([name, row.approve_below.toFixed(4), percent(row.approval_share), percent(row.approved_default_rate)]));
  });

  const curve = panelData.curves[modelId];
  if (curve) {
    const row = approveRow(curve, target);
    setText("stat-cut", row.approve_below.toFixed(4));
    setText("stat-share", percent(row.approval_share));
    setText("stat-rate", percent(row.approved_default_rate));
    const decline = declineRow(curve, declineCut);
    setText("stat-decline-share", percent(decline.decline_share));
    setText("stat-decline-rate", percent(decline.declined_default_rate));
  } else {
    ["stat-cut", "stat-share", "stat-rate", "stat-decline-share", "stat-decline-rate"].forEach((id) => setText(id, "n/a"));
  }
  const status = document.getElementById("panel-status");
  if (declineCut <= highestCut) {
    status.className = "decision-status error";
    status.textContent = "The decline cut must be above every approve cut (" + highestCut.toFixed(4) + ").";
  } else if (status.className.includes("error") && status.textContent.startsWith("The decline cut")) {
    status.textContent = "";
  }
}

function rowOf(cells) {
  const row = el("tr");
  cells.forEach((cell) => row.append(el("td", "", String(cell))));
  return row;
}

// settings_log.csv puts a quote before text such as "=..." so a spreadsheet does not run it.
// The panel shows the text as the manager typed it.
function withoutFormulaQuote(text) {
  const value = String(text);
  return /^'[=+\-@\t\r]/.test(value) ? value.slice(1) : value;
}

// Put the saved settings into the panel controls.
function showSettings(data) {
  panelData = data;
  const active = data.settings;
  document.getElementById("pin-banner").hidden = data.pin_required;
  document.getElementById("pin-label").hidden = !data.pin_required;
  setText("panel-version", active.version === 0
    ? "Active settings: validated defaults from config.yaml (version 0)."
    : "Active settings: version " + active.version + ", saved " + active.saved_at + ".");

  const modelSelect = document.getElementById("default-model");
  modelSelect.replaceChildren();
  data.models.forEach((id) => {
    const name = data.curves[id] ? data.curves[id].display_name : id;
    modelSelect.add(new Option(name, id));
  });
  modelSelect.value = active.default_model;
  document.getElementById("risk-appetite").value = active.risk_appetite;
  document.getElementById("decline-cut").value = active.decline_cut;
  document.getElementById("max-dti").value = active.max_dti;
  document.getElementById("max-lti").value = active.max_loan_to_income;
  document.getElementById("use-llm").checked = active.use_llm;
  document.getElementById("send-email").checked = active.send_email;
  document.getElementById("clear-on-shutdown").checked = active.clear_on_shutdown;

  const changes = document.getElementById("change-rows");
  changes.replaceChildren();
  if (data.recent_changes.length === 0) {
    changes.append(rowOf(["No changes yet", "", "", "", "", ""]));
  }
  data.recent_changes.forEach((c) => changes.append(rowOf([c.time, c.version, c.field,
    withoutFormulaQuote(c.old_value), withoutFormulaQuote(c.new_value), withoutFormulaQuote(c.reason)])));
  updatePreview();
}

async function loadSettings() {
  try {
    showSettings(await callApi("/settings"));
  } catch (error) {
    setText("panel-status", "Could not load settings: " + error.message);
  }
}

// Send a change or a reset with the PIN header, then show the saved settings.
async function sendSettings(url, body) {
  const status = document.getElementById("panel-status");
  const reason = document.getElementById("change-reason").value.trim();
  if (!reason) {
    status.className = "decision-status error";
    status.textContent = "Write a short reason for the change first.";
    return;
  }
  body.reason = reason;
  try {
    const data = await callApi(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Manager-PIN": document.getElementById("manager-pin").value },
      body: JSON.stringify(body),
    });
    showSettings(data);
    document.getElementById("change-reason").value = "";
    status.className = "decision-status";
    status.textContent = "Saved as version " + data.settings.version + ". New scores use these settings.";
    loadModels();
  } catch (error) {
    status.className = "decision-status error";
    status.textContent = error.message;
  }
}

// Send only the fields this manager changed, so a save never undoes another manager's change
// to a different field.
document.getElementById("save-settings").addEventListener("click", () => {
  const form = {
    risk_appetite: Math.round(Number(document.getElementById("risk-appetite").value) * 1000) / 1000,
    decline_cut: Math.round(Number(document.getElementById("decline-cut").value) * 100) / 100,
    max_dti: Number(document.getElementById("max-dti").value),
    max_loan_to_income: Number(document.getElementById("max-lti").value),
    default_model: document.getElementById("default-model").value,
    use_llm: document.getElementById("use-llm").checked,
    send_email: document.getElementById("send-email").checked,
    clear_on_shutdown: document.getElementById("clear-on-shutdown").checked,
  };
  const changes = {};
  Object.entries(form).forEach(([field, value]) => {
    if (!panelData || panelData.settings[field] !== value) changes[field] = value;
  });
  if (Object.keys(changes).length === 0) {
    const status = document.getElementById("panel-status");
    status.className = "decision-status error";
    status.textContent = "Nothing changed.";
    return;
  }
  sendSettings("/settings", changes);
});

document.getElementById("reset-settings").addEventListener("click", () => sendSettings("/settings/reset", {}));

["risk-appetite", "decline-cut", "default-model"].forEach((id) => {
  document.getElementById(id).addEventListener("input", updatePreview);
});

loadModels();
loadExamples();
loadSettings();
