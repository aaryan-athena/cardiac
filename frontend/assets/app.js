/* ============ CardioSuraksha — frontend app ============ */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const M = window.CARDIAC_MODEL; // offline model + knowledge base
  let API_OK = false;             // set true once /api/meta responds

  /* ---------- theme ---------- */
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("cs-theme");
  if (savedTheme) root.setAttribute("data-theme", savedTheme);
  $("themeToggle").addEventListener("click", () => {
    const cur = root.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : cur === "light" ? "dark"
      : (matchMedia("(prefers-color-scheme: dark)").matches ? "light" : "dark");
    root.setAttribute("data-theme", next);
    localStorage.setItem("cs-theme", next);
  });

  /* ---------- BMI auto-calc ---------- */
  const calcBmi = () => {
    const h = parseFloat($("height").value), w = parseFloat($("weight").value);
    if (h > 0 && w > 0) {
      const bmi = w / ((h / 100) ** 2);
      $("bmi").value = bmi.toFixed(1);
      let band = "Normal";
      if (bmi >= 25) band = "Obese (Asian Indian)";
      else if (bmi >= 23) band = "Overweight (Asian Indian)";
      else if (bmi < 18.5) band = "Underweight";
      $("bmiNote").textContent = `${band} · cutoffs 23 / 25`;
    } else { $("bmi").value = ""; }
  };
  $("height").addEventListener("input", calcBmi);
  $("weight").addEventListener("input", calcBmi);

  /* ---------- boot: try backend, else score offline in-browser ---------- */
  // No UI indicator is shown for this — predict() below falls back to
  // offlinePredict() transparently whenever the API call fails, so the user
  // never needs to know or care which path served their result.
  async function boot() {
    try {
      const r = await fetch("/api/meta", { signal: AbortSignal.timeout(4000) });
      if (r.ok) { API_OK = true; }
    } catch (_) { /* offline */ }
  }
  boot();

  /* ---------- offline scorer (byte-for-byte mirror of backend/model_service.py) ---------- */
  // Same three steps as the backend: standardize -> LR logit -> sigmoid ->
  // isotonic-calibration lookup. Both sides embed the identical coefficients,
  // scaler stats and isotonic knots (see training/train.py), so this always
  // produces the same probability the backend would, with no server needed.
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  // Linear interpolation with edge-clipping, matching
  // sklearn.isotonic.IsotonicRegression(out_of_bounds="clip") /
  // numpy.interp: x below the first knot clips to the first y, x above the
  // last knot clips to the last y.
  function isotonicInterp(x, xs, ys) {
    const n = xs.length;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= x) lo = mid; else hi = mid;
    }
    const t = (x - xs[lo]) / (xs[hi] - xs[lo]);
    return ys[lo] + t * (ys[hi] - ys[lo]);
  }

  function offlinePredict(feats, lifestyle) {
    const F = M.features;
    const row = F.map((f, i) => {
      let v = feats[f];
      return (v === null || v === undefined || Number.isNaN(v)) ? M.medians[i] : v;
    });
    // logit + contributions (raw, uncalibrated log-odds space)
    let logit = M.intercept;
    const contribs = F.map((f, i) => {
      const z = (row[i] - M.means[i]) / M.stds[i];
      const c = M.coef[i] * z;
      logit += c;
      return { feature: f, label: M.feature_labels[f], driver: M.feature_driver[f],
               value: row[i], contribution: c };
    });
    contribs.sort((a, b) => b.contribution - a.contribution);
    const rawProb = sigmoid(logit);
    const prob = isotonicInterp(rawProb, M.isotonic.x, M.isotonic.y);
    // flags
    const flags = [];
    for (const [f, cut] of Object.entries(M.cutoffs)) {
      if (f === "age") continue;
      const v = feats[f];
      if (v !== null && v !== undefined && v >= cut)
        flags.push({ feature: f, label: M.feature_labels[f] || f, value: v, cutoff: cut });
    }
    // drivers
    const drivers = [];
    for (const c of contribs) if (c.contribution > 0.05 && !drivers.includes(c.driver)) drivers.push(c.driver);
    for (const d of lifestyleDrivers(lifestyle)) if (!drivers.includes(d)) drivers.push(d);
    for (const fl of flags) { const d = M.feature_driver[fl.feature]; if (d && !drivers.includes(d)) drivers.push(d); }

    return { probability: prob, percent: Math.round(prob * 1000) / 10,
             category: category(prob), contributions: contribs, top_drivers: drivers,
             flags, bands: M.risk_bands, suggestions: buildSuggestions(drivers), routed: false };
  }

  function lifestyleDrivers(ls) {
    const out = [];
    if (!ls) return out;
    if ((ls.sleep_hours != null && ls.sleep_hours < 6) || ls.sleep_quality === "poor") out.push("sleep");
    if (ls.stress_level === "high" || ls.stress_level === "severe") out.push("stress");
    if (ls.phys_activity === "sedentary") out.push("physical_inactivity");
    if (ls.diet_fried === "often" || ls.diet_fried === "daily") out.push("diet_fried");
    if (ls.alcohol_use === "moderate" || ls.alcohol_use === "heavy") out.push("alcohol");
    return out;
  }
  function category(p) { return p >= M.risk_bands.high ? "HIGH" : p >= M.risk_bands.moderate ? "MODERATE" : "LOW"; }

  function buildSuggestions(drivers) {
    const cards = [], context = [], seen = new Set();
    for (const d of drivers) {
      if (seen.has(d)) continue; seen.add(d);
      if (M.knowledge[d]) cards.push({ driver: d, ...M.knowledge[d] });
      else if (M.non_modifiable[d]) context.push({ driver: d, ...M.non_modifiable[d] });
    }
    return { cards, context, disclaimer: M.disclaimer };
  }

  /* ---------- collect inputs ---------- */
  function collect() {
    const num = (id) => { const v = parseFloat($(id).value); return Number.isNaN(v) ? null : v; };
    const bmi = parseFloat($("bmi").value);
    const feats = {
      age: num("age"), male: parseInt($("male").value, 10),
      BMI: Number.isNaN(bmi) ? null : bmi,
      sysBP: num("sysBP"), diaBP: num("diaBP"), heartRate: num("heartRate"),
      currentSmoker: parseInt($("currentSmoker").value, 10),
      cigsPerDay: num("cigsPerDay") ?? 0,
      diabetes: $("diabetes").checked ? 1 : 0,
      prevalentHyp: $("prevalentHyp").checked ? 1 : 0,
      BPMeds: $("BPMeds").checked ? 1 : 0,
      totChol: num("totChol"), glucose: num("glucose"),
    };
    const sv = (id) => $(id).value || null;
    const lifestyle = {
      sleep_hours: num("sleep_hours"), sleep_quality: sv("sleep_quality"),
      stress_level: sv("stress_level"), phys_activity: sv("phys_activity"),
      diet_fried: sv("diet_fried"), alcohol_use: sv("alcohol_use"),
      family_history_cvd: $("family_history_cvd").checked,
    };
    return { feats, lifestyle, prior: $("prior_cvd_event").checked };
  }

  function validate(feats) {
    const req = { age: "Age", male: "Sex", BMI: "Height & weight", sysBP: "Systolic BP",
      diaBP: "Diastolic BP", heartRate: "Heart rate" };
    for (const [k, name] of Object.entries(req))
      if (feats[k] === null || feats[k] === undefined || Number.isNaN(feats[k]))
        return `${name} is required.`;
    const P = M.plausibility;
    for (const [f, [lo, hi]] of Object.entries(P)) {
      const v = feats[f];
      if (v != null && (v < lo || v > hi))
        return `${M.feature_labels[f] || f} value ${v} is outside the plausible range ${lo}–${hi}.`;
    }
    return null;
  }

  /* ---------- submit ---------- */
  let lastResult = null, lastInputs = null;
  $("assess").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("formError").textContent = "";
    const { feats, lifestyle, prior } = collect();
    const err = validate(feats);
    if (err) { $("formError").textContent = err; return; }
    lastInputs = { ...feats, prior_cvd_event: prior, lifestyle };

    let result;
    if (API_OK) {
      try {
        const r = await fetch("/api/predict", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...feats, prior_cvd_event: prior, lifestyle }),
        });
        if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.detail || "error"); }
        result = await r.json();
      } catch (ex) { $("formError").textContent = ex.message; return; }
    } else {
      if (prior) result = routedResult();
      else result = offlinePredict(feats, lifestyle);
    }
    lastResult = result;
    render(result);
    $("results").classList.remove("hidden");
    $("results").scrollIntoView({ behavior: "smooth" });
  });

  function routedResult() {
    return { routed: true, category: "SECONDARY-PREVENTION",
      message: "You reported a prior cardiac event. Primary-screening scoring does not apply — you belong in a secondary-prevention pathway. Please consult your physician for ongoing management.",
      suggestions: buildSuggestions(["stress", "sleep"]) };
  }

  /* ---------- render ---------- */
  function render(r) {
    if (r.routed) { renderRouted(r); return; }
    $("resultHero").style.display = "";
    // gauge (0–40% maps across the arc; cap visual at 40)
    const pct = r.percent;
    const frac = Math.min(pct / 40, 1);
    $("gaugeArc").style.strokeDashoffset = String(283 - 283 * frac);
    animateNumber($("riskPct"), pct, "%");
    const badge = $("riskBadge");
    badge.className = "risk-badge " + r.category;
    badge.textContent = r.category + " RISK";
    $("riskBlurb").textContent = blurb(r.category, pct);

    renderDrivers(r.contributions);
    renderFlags(r.flags);
    renderSuggestions(r.suggestions);
  }

  function renderRouted(r) {
    $("resultHero").style.display = "";
    $("gaugeArc").style.strokeDashoffset = "283";
    $("riskPct").textContent = "—";
    const badge = $("riskBadge"); badge.className = "risk-badge SECONDARY";
    badge.textContent = "SECONDARY PREVENTION";
    $("riskBlurb").textContent = r.message;
    $("driversCard").style.display = "none";
    renderSuggestions(r.suggestions);
  }

  function blurb(cat, pct) {
    if (cat === "HIGH") return `Your estimated 10-year risk of a coronary heart-disease event is ${pct}%, which is high. This is a screening signal, not a diagnosis — please see a physician soon, and use the guidance below to start lowering the modifiable drivers.`;
    if (cat === "MODERATE") return `Your estimated 10-year risk is ${pct}%, in the moderate band. There is clear room to act on the drivers below before they climb further.`;
    return `Your estimated 10-year risk is ${pct}%, which is low. Keep it there — the guidance below helps maintain a healthy heart.`;
  }

  function renderDrivers(contribs) {
    $("driversCard").style.display = "";
    const top = contribs.filter((c) => c.contribution > 0).slice(0, 6);
    const list = top.length ? top : contribs.slice(0, 4);
    const max = Math.max(...list.map((c) => Math.abs(c.contribution)), 0.001);
    $("driversList").innerHTML = list.map((c) => {
      const w = Math.round(Math.abs(c.contribution) / max * 100);
      const neg = c.contribution < 0;
      const val = fmtVal(c.feature, c.value);
      return `<div class="driver">
        <div><div class="dname">${c.label}</div><div class="dval">${val}${neg ? " · protective" : ""}</div></div>
        <div class="bar ${neg ? "neg" : ""}"><span style="width:${w}%"></span></div>
        <div class="pctlabel">${neg ? "↓" : "↑"}</div>
      </div>`;
    }).join("");
  }

  function fmtVal(f, v) {
    if (f === "male") return v >= 1 ? "Male" : "Female";
    if (["currentSmoker", "diabetes", "prevalentHyp", "BPMeds"].includes(f)) return v >= 1 ? "Yes" : "No";
    return `${(Math.round(v * 10) / 10)}`;
  }

  function renderFlags(flags) {
    if (!flags || !flags.length) { $("flagsRow").innerHTML = ""; return; }
    $("flagsRow").innerHTML = `<span class="dval" style="align-self:center">Above Asian-Indian cutoff:</span>` +
      flags.map((f) => `<span class="flag">${f.label} ${fmtVal(f.feature, f.value)} (≥${f.cutoff})</span>`).join("");
  }

  function renderSuggestions(s) {
    const g = $("suggestions");
    g.innerHTML = s.cards.map(cardHtml).join("") ||
      `<p class="muted">No specific risk drivers flagged — maintain your healthy habits.</p>`;
    $("contextNotes").innerHTML = (s.context || []).map((c) =>
      `<div class="ctx"><b>${c.title}:</b> ${c.why}${c.note ? " " + c.note : ""}</div>`).join("");
    $("disclaimer").textContent = "⚠ " + s.disclaimer;
  }

  function cardHtml(c) {
    const herbs = (c.herbs || []).map((h) => `
      <div class="herb">
        <div class="hname">${h.name} <span class="hbot">${h.botanical}</span></div>
        <div class="hmeta">${h.helps_with}. <b>Use:</b> ${h.usage}.</div>
        <div class="hevid">Evidence: ${h.evidence}</div>
      </div>`).join("");
    const chips = (arr, cls) => (arr || []).map((x) => `<span class="chip ${cls}">${x}</span>`).join("");
    return `<div class="suggest">
      <h4>🌿 ${c.title}</h4>
      <div class="why">${c.why}</div>
      ${herbs}
      ${c.diet ? `<div class="sub-h">Diet</div><div class="chips">${chips(c.diet, "diet")}</div>` : ""}
      ${c.lifestyle ? `<div class="sub-h">Lifestyle</div><div class="chips">${chips(c.lifestyle, "life")}</div>` : ""}
      ${c.yoga ? `<div class="sub-h">Yoga / Pranayama</div><div class="chips">${chips(c.yoga, "yoga")}</div>` : ""}
    </div>`;
  }

  function animateNumber(el, target, suffix) {
    let cur = 0; const step = target / 30;
    const t = setInterval(() => {
      cur += step;
      if (cur >= target) { cur = target; clearInterval(t); }
      el.textContent = (Math.round(cur * 10) / 10) + suffix;
    }, 22);
  }

  /* ---------- health log ---------- */
  const savedId = localStorage.getItem("cs-userid");
  if (savedId) $("userId").value = savedId;

  $("saveLog").addEventListener("click", async () => {
    const uid = $("userId").value.trim();
    if (!uid) { logMsg("Enter an ID first.", true); return; }
    if (!lastResult || lastResult.routed) { logMsg("Run an assessment first.", true); return; }
    localStorage.setItem("cs-userid", uid);
    const entry = { user_id: uid, inputs: { ...lastInputs, lifestyle: lastInputs.lifestyle },
      percent: lastResult.percent, category: lastResult.category,
      note: $("logNote").value.trim() || null, timestamp: new Date().toISOString() };
    if (API_OK) {
      try {
        const r = await fetch("/api/log", { method: "POST",
          headers: { "Content-Type": "application/json" }, body: JSON.stringify(entry) });
        const j = await r.json();
        logMsg(`Saved. You now have ${j.count} snapshot(s).`);
      } catch (_) { saveLocal(entry); logMsg("Saved locally (API offline)."); }
    } else { saveLocal(entry); logMsg("Saved locally (offline mode)."); }
  });

  function saveLocal(entry) {
    const key = "cs-log-" + entry.user_id;
    const arr = JSON.parse(localStorage.getItem(key) || "[]");
    arr.push(entry); localStorage.setItem(key, JSON.stringify(arr));
  }
  function logMsg(m, err) { const e = $("logMsg"); e.textContent = m; e.style.color = err ? "var(--red)" : "var(--teal-d)"; }

  $("viewHistory").addEventListener("click", async () => {
    const uid = $("userId").value.trim();
    if (!uid) { logMsg("Enter your ID first.", true); return; }
    let history = [];
    if (API_OK) {
      try { const r = await fetch(`/api/history/${encodeURIComponent(uid)}`); history = (await r.json()).history || []; }
      catch (_) { history = JSON.parse(localStorage.getItem("cs-log-" + uid) || "[]"); }
    } else history = JSON.parse(localStorage.getItem("cs-log-" + uid) || "[]");

    const box = $("history");
    if (!history.length) { box.innerHTML = `<p class="muted">No saved snapshots yet.</p>`; }
    else {
      box.innerHTML = history.slice().reverse().map((h) => {
        const d = new Date(h.timestamp);
        return `<div class="hist-row">
          <span>${d.toLocaleDateString()} ${d.toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"})}</span>
          <span class="hbadge" style="color:${h.category === "HIGH" ? "var(--red)" : h.category === "MODERATE" ? "var(--amber)" : "var(--green)"}">${h.percent}% ${h.category}</span>
          <span class="muted">${h.note || ""}</span>
        </div>`;
      }).join("");
    }
    box.classList.remove("hidden");
  });
})();
