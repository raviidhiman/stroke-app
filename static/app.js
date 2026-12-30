/* Stroke Risk Lab — progressive enhancement.
   The page and form work without JavaScript; this layer adds synced sliders,
   example profiles, metric switching, saved checks and small conveniences. */
(() => {
  "use strict";

  const root = document.documentElement;
  root.classList.remove("no-js");
  root.classList.add("js");

  const $ = (selector, scope = document) => scope.querySelector(selector);
  const $$ = (selector, scope = document) => Array.from(scope.querySelectorAll(selector));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const scrollMode = () => (reduceMotion.matches ? "auto" : "smooth");

  let page = {};
  const dataNode = $("#page-data");
  if (dataNode) {
    try {
      page = JSON.parse(dataNode.textContent || "{}");
    } catch (error) {
      page = {};
    }
  }

  /* ---------------------------------------------------------------- form */

  const form = $("#risk-form");
  const summary = $("#error-summary");

  const numericOrder = ["age", "avg_glucose_level", "bmi"];
  const numberInputs = numericOrder
    .map((key) => document.getElementById(key))
    .filter(Boolean);
  const ranges = $$(".range[data-sync]");
  const refRails = $$(".ref-rail[data-ref-for]");

  function percentBetween(value, min, max) {
    if (!Number.isFinite(max) || max === min) return 0;
    return Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  }

  function updateReferenceRail(key) {
    const rail = refRails.find((item) => item.dataset.refFor === key);
    if (!rail) return;
    const input = document.getElementById(key);
    const min = Number(rail.dataset.refMin);
    const max = Number(rail.dataset.refMax);
    const low = Number(rail.dataset.refLow);
    const high = Number(rail.dataset.refHigh);
    const marker = $(".ref-rail-marker", rail);
    const band = $(".ref-rail-band", rail);
    const status = $(".ref-rail-status", rail);

    if (band) {
      const bandStart = percentBetween(low, min, max);
      const bandEnd = percentBetween(high, min, max);
      band.style.left = `${bandStart}%`;
      band.style.width = `${Math.max(0, bandEnd - bandStart)}%`;
    }
    if (!marker || !input) return;

    const raw = input.value;
    const numeric = Number(raw);
    if (raw === "" || !Number.isFinite(numeric)) {
      rail.dataset.state = "idle";
      marker.style.left = "50%";
      marker.style.visibility = "hidden";
      if (status) status.textContent = "Enter a value";
      return;
    }

    marker.style.visibility = "visible";
    marker.style.left = `${percentBetween(numeric, min, max)}%`;
    let state = "within";
    let label = rail.dataset.refWithin || "Within range";
    if (numeric < low) {
      state = "below";
      label = rail.dataset.refBelow || "Below range";
    } else if (numeric > high) {
      state = "above";
      label = rail.dataset.refAbove || "Above range";
    }
    rail.dataset.state = state;
    if (status) status.textContent = label;
  }

  function paintRange(range, value) {
    const min = Number(range.min);
    const max = Number(range.max);
    const numeric = Number(value);
    const current = Number.isFinite(numeric) ? numeric : Number(range.value);
    const percent = ((current - min) / (max - min)) * 100;
    const clamped = Math.max(0, Math.min(100, percent));
    range.style.setProperty("--fill", `${clamped}%`);
  }

  function syncRangeFromInput(input) {
    if (!input) return;
    const range = ranges.find((item) => item.dataset.sync === input.id);
    if (!range) return;
    const value = Number(input.value);
    const min = Number(range.min);
    const max = Number(range.max);
    if (input.value !== "" && Number.isFinite(value) && value >= min && value <= max) {
      range.value = String(value);
      paintRange(range, value);
    }
  }

  ranges.forEach((range) => {
    const input = document.getElementById(range.dataset.sync);
    paintRange(range, input && input.value !== "" ? input.value : range.value);
    updateReferenceRail(range.dataset.sync);

    range.addEventListener("input", () => {
      if (!input) return;
      input.value = range.value;
      paintRange(range, range.value);
      updateReferenceRail(input.id);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });

    if (input) {
      input.addEventListener("input", () => {
        syncRangeFromInput(input);
        updateReferenceRail(input.id);
      });
    }
  });

  refRails.forEach((rail) => updateReferenceRail(rail.dataset.refFor));

  function syncAllRanges() {
    numberInputs.forEach((input) => {
      syncRangeFromInput(input);
      updateReferenceRail(input.id);
    });
  }

  function clearFieldError(key) {
    const wrapper = document.getElementById(`field-${key}`);
    if (!wrapper) return;
    wrapper.classList.remove("field--error");
    $$(".field-error", wrapper).forEach((node) => node.remove());
    const errorId = `err-${key}`;
    $$("[aria-invalid]", wrapper).forEach((node) => node.removeAttribute("aria-invalid"));
    $$("[aria-describedby]", wrapper).forEach((node) => {
      const kept = (node.getAttribute("aria-describedby") || "")
        .split(/\s+/)
        .filter((id) => id && id !== errorId);
      if (kept.length) {
        node.setAttribute("aria-describedby", kept.join(" "));
      } else {
        node.removeAttribute("aria-describedby");
      }
    });
  }

  function hideSummaryIfClean() {
    if (!summary) return;
    const remaining = $$(".field--error", form || document).length;
    if (remaining === 0) {
      summary.hidden = true;
    }
  }

  function clearAllFieldErrors() {
    $$(".field--error", form || document).forEach((wrapper) => {
      const key = wrapper.id.replace(/^field-/, "");
      clearFieldError(key);
    });
    if (summary) summary.hidden = true;
  }

  function handleFieldEdit(event) {
    const target = event.target;
    if (!(target instanceof HTMLElement)) return;
    const wrapper = target.closest(".field--error");
    if (!wrapper) return;
    const key = target.name || target.id || wrapper.id.replace(/^field-/, "");
    clearFieldError(key);
    hideSummaryIfClean();
  }

  if (form) {
    form.addEventListener("input", handleFieldEdit);
    form.addEventListener("change", handleFieldEdit);
  }

  function fillForm(values) {
    if (!form || !values) return;
    Object.keys(values).forEach((key) => {
      const value = values[key] == null ? "" : String(values[key]);
      const direct = document.getElementById(key);
      if (direct && direct.closest("#risk-form") && (direct.tagName === "SELECT" || direct.tagName === "INPUT")) {
        direct.value = value;
        direct.dispatchEvent(new Event("input", { bubbles: true }));
        direct.dispatchEvent(new Event("change", { bubbles: true }));
        return;
      }
      $$('input[type="radio"]', form)
        .filter((radio) => radio.name === key)
        .forEach((radio) => {
          radio.checked = radio.value === value;
        });
    });
    clearAllFieldErrors();
    window.requestAnimationFrame(syncAllRanges);
  }

  function scrollToAssessment() {
    const section = document.getElementById("assessment");
    if (section) section.scrollIntoView({ behavior: scrollMode(), block: "start" });
  }

  if (form) {
    form.addEventListener("reset", () => {
      window.setTimeout(() => {
        clearAllFieldErrors();
        syncAllRanges();
        const label = $("#submit-button .submit-label");
        const button = $("#submit-button");
        if (label) label.textContent = "Run all 3 models";
        if (button) {
          button.classList.remove("is-loading");
          button.removeAttribute("aria-busy");
        }
      }, 0);
    });
  }

  /* ------------------------------------------------------------- examples */

  const examples = new Map((page.examples || []).map((item) => [String(item.id), item]));
  $$(".example-btn").forEach((button) => {
    button.addEventListener("click", () => {
      const example = examples.get(String(button.dataset.example));
      if (!example) return;
      fillForm(example);
    });
  });

  /* --------------------------------------------------------------- submit */

  const submitButton = $("#submit-button");
  const submitLabel = submitButton ? $(".submit-label", submitButton) : null;
  let submitting = false;

  function resetSubmitState() {
    submitting = false;
    if (!submitButton) return;
    submitButton.classList.remove("is-loading");
    submitButton.removeAttribute("aria-busy");
    if (submitLabel) submitLabel.textContent = "Run all 3 models";
  }

  if (form) {
    form.addEventListener("submit", (event) => {
      if (submitting) {
        event.preventDefault();
        return;
      }
      submitting = true;
      if (submitButton) {
        submitButton.classList.add("is-loading");
        submitButton.setAttribute("aria-busy", "true");
      }
      if (submitLabel) submitLabel.textContent = "Scoring your profile…";
    });
  }

  window.addEventListener("pageshow", () => {
    resetSubmitState();
    syncAllRanges();
  });

  /* ------------------------------------------- scroll targets after submit */

  function focusErrorSummary() {
    if (!summary) return;
    summary.hidden = false;
    summary.focus({ preventScroll: true });
    summary.scrollIntoView({ behavior: scrollMode(), block: "start" });
  }

  window.addEventListener("load", () => {
    const target = document.body.dataset.scrollTarget;
    if (target === "results") {
      const results = document.getElementById("results");
      if (results) {
        window.requestAnimationFrame(() => {
          results.scrollIntoView({ behavior: scrollMode(), block: "start" });
        });
      }
    } else if (target === "assessment" && summary) {
      window.requestAnimationFrame(focusErrorSummary);
    }
  });

  /* --------------------------------------------------- menu + progress */

  const navToggle = $("#nav-toggle");
  const mobileMenu = $("#mobile-menu");

  function setMenu(open) {
    if (!navToggle || !mobileMenu) return;
    navToggle.setAttribute("aria-expanded", open ? "true" : "false");
    navToggle.setAttribute("aria-label", open ? "Close menu" : "Open menu");
    mobileMenu.hidden = !open;
  }

  if (navToggle && mobileMenu) {
    navToggle.addEventListener("click", () => {
      setMenu(mobileMenu.hidden);
    });

    $$("a", mobileMenu).forEach((link) => {
      link.addEventListener("click", () => setMenu(false));
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !mobileMenu.hidden) {
        setMenu(false);
        navToggle.focus();
      }
    });

    document.addEventListener("click", (event) => {
      if (mobileMenu.hidden) return;
      const target = event.target;
      if (!(target instanceof Node)) return;
      if (!mobileMenu.contains(target) && !navToggle.contains(target)) {
        setMenu(false);
      }
    });

    window.matchMedia("(min-width: 1081px)").addEventListener("change", (event) => {
      if (event.matches) setMenu(false);
    });
  }

  const progressBar = $("#scroll-progress-bar");
  const navLinks = $$(".main-nav a[data-nav]");
  const navSections = navLinks
    .map((link) => document.getElementById(link.dataset.nav))
    .filter(Boolean);
  let scrollTicking = false;

  function updateScrollState() {
    scrollTicking = false;
    const scrollable = document.documentElement.scrollHeight - window.innerHeight;
    const progress = scrollable > 0 ? Math.max(0, Math.min(1, window.scrollY / scrollable)) : 0;
    if (progressBar) progressBar.style.width = `${(progress * 100).toFixed(2)}%`;

    let currentId = "";
    let closestTop = -Infinity;
    const marker = 150;
    navSections.forEach((section) => {
      const top = section.getBoundingClientRect().top;
      if (top <= marker && top > closestTop) {
        closestTop = top;
        currentId = section.id;
      }
    });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
      currentId = navSections.length ? navSections[navSections.length - 1].id : currentId;
    }
    navLinks.forEach((link) => {
      const active = link.dataset.nav === currentId;
      link.classList.toggle("is-active", active);
      if (active) {
        link.setAttribute("aria-current", "location");
      } else {
        link.removeAttribute("aria-current");
      }
    });
  }

  function requestScrollUpdate() {
    if (scrollTicking) return;
    scrollTicking = true;
    window.requestAnimationFrame(updateScrollState);
  }

  window.addEventListener("scroll", requestScrollUpdate, { passive: true });
  window.addEventListener("resize", requestScrollUpdate);
  updateScrollState();

  /* --------------------------------------------------------- metric chart */

  const metricByKey = new Map((page.metrics || []).map((metric) => [String(metric.key), metric]));
  const chart = $("#metric-chart");
  const chartTitle = $("#chart-title");
  const chartNote = $("#chart-note");
  const axisTicks = $(".axis-ticks");
  const chartTabs = $$(".chart-tab");
  const chartRows = chart ? $$(".chart-row", chart) : [];

  function applyMetric(metric) {
    if (!chart || !metric || !Array.isArray(metric.values)) return;
    if (chartTitle) chartTitle.textContent = metric.label;

    chartRows.forEach((row, index) => {
      const value = metric.values[index];
      const label = metric.labels ? metric.labels[index] : `${value}%`;
      const bar = $(".chart-bar", row);
      const valueNode = $(".chart-value", row);
      if (bar) bar.style.width = `${Math.max(0, Math.min(100, Number(value) || 0))}%`;
      if (valueNode) valueNode.textContent = label;
    });

    const spokenValues = chartRows.map((row, index) => {
      const name = $(".chart-model", row)?.textContent?.trim() || "";
      const label = metric.labels ? metric.labels[index] : `${metric.values[index]}%`;
      return `${name} ${label}`;
    });
    chart.setAttribute("aria-label", `Bar chart of ${metric.label}: ${spokenValues.join(", ")}.`);
    if (chartNote) chartNote.textContent = metric.note || "";
    if (axisTicks) {
      const ticks =
        metric.kind === "auc"
          ? ["0", "0.25", "0.50", "0.75", "1.00"]
          : ["0", "25", "50", "75", "100"];
      Array.from(axisTicks.children).forEach((node, index) => {
        if (ticks[index]) node.textContent = ticks[index];
      });
    }
  }

  chartTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const metric = metricByKey.get(String(tab.dataset.metric));
      if (!metric) return;
      chartTabs.forEach((item) => {
        const active = item === tab;
        item.classList.toggle("is-active", active);
        item.setAttribute("aria-pressed", active ? "true" : "false");
      });
      applyMetric(metric);
    });
  });

  /* ---------------------------------------------------------------- print */

  const printButton = $("#print-report");
  if (printButton) {
    printButton.addEventListener("click", () => window.print());
  }

  /* ------------------------------------------------------------- citation */

  const copyButton = $("#copy-citation");
  const copyStatus = $("#copy-status");
  let copyTimer = 0;

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const helper = document.createElement("textarea");
    helper.value = text;
    helper.setAttribute("readonly", "");
    helper.style.position = "fixed";
    helper.style.top = "-1000px";
    helper.style.opacity = "0";
    document.body.appendChild(helper);
    helper.select();
    const copied = document.execCommand("copy");
    helper.remove();
    if (!copied) throw new Error("Copy command was rejected.");
  }

  if (copyButton) {
    copyButton.addEventListener("click", async () => {
      if (copyStatus) copyStatus.textContent = "";
      window.clearTimeout(copyTimer);
      try {
        await copyText(copyButton.dataset.citation || "");
        if (copyStatus) copyStatus.textContent = "Citation copied to clipboard.";
      } catch (error) {
        if (copyStatus) copyStatus.textContent = "Could not copy automatically. Please select the citation text and copy it.";
      }
      copyTimer = window.setTimeout(() => {
        if (copyStatus) copyStatus.textContent = "";
      }, 4000);
    });
  }

  /* --------------------------------------------------------- saved checks */

  const STORAGE_KEY = "stroke-risk-lab:checks:v1";
  const MAX_SAVED = 5;
  const historyPanel = $("#history");
  const historyList = $("#history-list");
  const historyStatus = $("#history-status");
  const saveButton = $("#save-check");
  const saveStatus = $("#save-status");
  const clearHistoryButton = $("#clear-history");

  let history = readHistory();

  function readHistory() {
    try {
      const parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "[]");
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((item) => item && typeof item === "object" && item.input && typeof item.input === "object")
        .slice(0, MAX_SAVED);
    } catch (error) {
      return [];
    }
  }

  function writeHistory(items) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(items));
      return true;
    } catch (error) {
      return false;
    }
  }

  function formatNumber(value, decimals = 0) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return "—";
    return numeric.toLocaleString(undefined, {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  function formatSavedDate(iso) {
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return "Saved earlier";
    try {
      return new Intl.DateTimeFormat(undefined, {
        day: "numeric",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      }).format(date);
    } catch (error) {
      return date.toLocaleString();
    }
  }

  function profileTitle(input) {
    const age = formatNumber(input.age);
    const sex = input.gender || "—";
    const glucose = formatNumber(input.avg_glucose_level, 1);
    return `Age ${age} · ${sex} · glucose ${glucose} mg/dL`;
  }

  function makeId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `check-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  }

  function renderHistory(message = "") {
    if (!historyPanel || !historyList) return;
    historyList.replaceChildren();
    historyPanel.hidden = history.length === 0;

    history.forEach((item) => {
      const li = document.createElement("li");
      li.className = "history-item";

      const restore = document.createElement("button");
      restore.type = "button";
      restore.className = "history-main history-restore";
      const heading = document.createElement("strong");
      heading.textContent = profileTitle(item.input);
      const detail = document.createElement("span");
      const savedLabel = formatSavedDate(item.savedAt);
      const counts = item.total ? `${item.flaggedCount}/${item.total} models flagged` : "";
      detail.textContent = [savedLabel, counts, "Select to refill the form"].filter(Boolean).join(" · ");
      restore.append(heading, detail);
      restore.setAttribute(
        "aria-label",
        `Refill the form with this saved check from ${savedLabel}: ${profileTitle(item.input)}`
      );
      restore.addEventListener("click", () => {
        fillForm(item.input);
        scrollToAssessment();
        if (historyStatus) {
          historyStatus.textContent = "Saved profile loaded into the form. Run the models to refresh the result.";
        }
      });

      const score = document.createElement("div");
      score.className = "history-score";
      const scoreValue = document.createElement("strong");
      scoreValue.textContent = item.primaryPercent == null ? "—" : `${formatNumber(item.primaryPercent, 1)}%`;
      const scoreCaption = document.createElement("span");
      scoreCaption.textContent = `RF · ${item.primaryFlagged ? "flagged" : "not flagged"}`;
      score.append(scoreValue, scoreCaption);

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "history-delete";
      remove.setAttribute("aria-label", `Delete saved check from ${savedLabel}: ${profileTitle(item.input)}`);
      remove.title = "Delete saved check";
      remove.textContent = "×";
      remove.addEventListener("click", () => deleteSaved(item.id));

      li.append(restore, score, remove);
      historyList.appendChild(li);
    });

    if (historyStatus) historyStatus.textContent = message;
  }

  function deleteSaved(id) {
    const previous = history;
    const next = history.filter((item) => item.id !== id);
    if (!writeHistory(next)) {
      if (historyStatus) historyStatus.textContent = "Could not update saved checks — browser storage is unavailable.";
      return;
    }
    history = next;
    renderHistory(history.length ? "Saved check deleted from this browser." : "Saved check deleted. Nothing is stored in this browser now.");
  }

  function sanitizeInput(input) {
    const safe = {};
    Object.keys(input || {}).forEach((key) => {
      const value = input[key];
      if (typeof value === "string" || typeof value === "number") safe[key] = value;
    });
    return safe;
  }

  if (saveButton) {
    saveButton.addEventListener("click", () => {
      const result = page.result;
      if (!result) return;
      if (saveStatus) saveStatus.textContent = "";

      const input = sanitizeInput(result.input);
      const entry = {
        id: makeId(),
        savedAt: new Date().toISOString(),
        input,
        primaryPercent: result.primary ? result.primary.percent : null,
        primaryFlagged: Boolean(result.primary && result.primary.flagged),
        flaggedCount: result.consensus ? result.consensus.count : 0,
        total: result.consensus ? result.consensus.total : 3,
      };

      const signature = JSON.stringify(input);
      const previous = history;
      const next = [
        entry,
        ...history.filter((item) => JSON.stringify(sanitizeInput(item.input)) !== signature),
      ].slice(0, MAX_SAVED);

      if (!writeHistory(next)) {
        if (saveStatus) {
          saveStatus.textContent = "Could not save — browser storage is blocked or full. Nothing was stored.";
        }
        return;
      }

      history = next;
      renderHistory();
      if (saveStatus) {
        saveStatus.textContent = `Saved to this browser (${history.length} of ${MAX_SAVED}).`;
      }
    });
  }

  if (clearHistoryButton) {
    clearHistoryButton.addEventListener("click", () => {
      const previous = history;
      if (!writeHistory([])) {
        history = previous;
        if (historyStatus) historyStatus.textContent = "Could not clear saved checks — browser storage is unavailable.";
        return;
      }
      history = [];
      renderHistory("All saved checks were removed from this browser.");
      if (saveStatus) saveStatus.textContent = "";
    });
  }

  renderHistory();
})();
