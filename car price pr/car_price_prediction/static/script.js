// ============================================================
// Car Price Prediction — Prediction Page Logic
// ============================================================

document.addEventListener("DOMContentLoaded", () => {

  // ── Element refs ──────────────────────────────────────────
  const form            = document.getElementById("predict-form");
  const submitBtn       = document.getElementById("submit-btn");
  const btnText         = document.getElementById("btn-text");
  const btnSpinner      = document.getElementById("btn-spinner");
  const resultCard      = document.getElementById("result-card");
  const placeholderCard = document.getElementById("placeholder-card");
  const resultValue     = document.getElementById("result-value");
  const resultBadge     = document.getElementById("result-badge");
  const resultBar       = document.getElementById("result-bar");
  const resultMeta      = document.getElementById("result-meta");
  const depValue        = document.getElementById("dep-value");
  const breakdown       = document.getElementById("breakdown");
  const formError       = document.getElementById("form-error");
  const formErrorText   = document.getElementById("form-error-text");

  // ── Owner toggle buttons ──────────────────────────────────
  const ownerBtns  = document.querySelectorAll(".owner-btn");
  const ownerInput = document.getElementById("owner");

  ownerBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      ownerBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      ownerInput.value = btn.dataset.value;
    });
  });

  // ── Error helpers ─────────────────────────────────────────
  function showError(msg) {
    formErrorText.textContent = msg;
    formError.classList.remove("hidden");
    formError.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function clearError() {
    formError.classList.add("hidden");
  }

  // ── Loading state ─────────────────────────────────────────
  function setLoading(on) {
    submitBtn.disabled = on;
    btnText.classList.toggle("hidden", on);
    btnSpinner.classList.toggle("hidden", !on);
  }

  // ── Animated number counter ───────────────────────────────
  function animateCounter(targetVal, duration) {
    const startTime = performance.now();
    const startVal  = parseFloat(resultValue.textContent.replace(/,/g, "")) || 0;

    function step(now) {
      const elapsed  = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const ease     = 1 - Math.pow(1 - progress, 3); // ease-out cubic
      const current  = startVal + (targetVal - startVal) * ease;
      resultValue.textContent = current.toFixed(2);
      if (progress < 1) requestAnimationFrame(step);
      else resultValue.textContent = targetVal.toFixed(2);
    }
    requestAnimationFrame(step);
  }

  // ── Render result ─────────────────────────────────────────
  function showResult(data) {
    const price   = data.predicted_price;
    const badge   = data.confidence_badge;
    const label   = data.confidence_label;
    const age     = data.car_age;
    const depPct  = data.depreciation_pct;
    const newPrice= data.present_price;

    // Show result, hide placeholder
    placeholderCard.classList.add("hidden");

    // Re-trigger animation on repeat predictions
    resultCard.classList.remove("hidden");
    resultCard.style.animation = "none";
    void resultCard.offsetWidth;                // force reflow
    resultCard.style.animation = "";

    // Badge
    resultBadge.className = "result-badge " + badge;
    resultBadge.textContent = label;

    // Price counter animation
    animateCounter(price, 900);

    // Depreciation
    depValue.textContent = depPct + "% depreciation from new price";

    // Meta
    resultMeta.textContent =
      `Car Age: ${age} year${age !== 1 ? "s" : ""} · Original: ₹${newPrice.toFixed(2)}L · Model: Random Forest`;

    // Progress bar (capped at ₹50L scale)
    const pct = Math.min((price / 50) * 100, 100);
    resultBar.style.width = "0%";
    setTimeout(() => { resultBar.style.width = pct + "%"; }, 100);

    // Mini breakdown table
    breakdown.innerHTML = `
      <div class="breakdown-grid">
        <div class="brow"><span>New Price</span><span>₹${newPrice.toFixed(2)}L</span></div>
        <div class="brow accent-row"><span>Predicted Resale</span><span>₹${price.toFixed(2)}L</span></div>
        <div class="brow"><span>Value Lost</span><span>₹${Math.max(0, newPrice - price).toFixed(2)}L (${depPct}%)</span></div>
        <div class="brow"><span>Car Age</span><span>${age} year${age !== 1 ? "s" : ""}</span></div>
      </div>
    `;
  }

  // ── Client-side validation ────────────────────────────────
  function validate(p) {
    if (!p.year || p.year === "")
      return "Please select a year of manufacture.";
    if (!p.present_price || isNaN(parseFloat(p.present_price)) || parseFloat(p.present_price) <= 0)
      return "Please enter a valid ex-showroom price (greater than 0).";
    // FIX: properly validate driven_kms — was missing empty-string check
    if (p.driven_kms === "" || p.driven_kms === null || isNaN(parseInt(p.driven_kms)))
      return "Please enter the kilometres driven.";
    if (parseInt(p.driven_kms) < 0)
      return "Kilometres driven cannot be negative.";
    return null;
  }

  // ── Form submit ───────────────────────────────────────────
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    const fd = new FormData(form);
    const payload = {
      year:          fd.get("year"),
      present_price: fd.get("present_price"),
      driven_kms:    fd.get("driven_kms"),
      fuel_type:     fd.get("fuel_type"),
      selling_type:  fd.get("selling_type"),
      transmission:  fd.get("transmission"),
      owner:         ownerInput.value,
    };

    const err = validate(payload);
    if (err) { showError(err); return; }

    setLoading(true);
    try {
      const res  = await fetch("/predict", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(payload),
      });
      const data = await res.json();

      if (!res.ok || data.error) {
        showError(data.error || "Something went wrong. Please try again.");
        return;
      }
      showResult(data);

    } catch {
      showError("Network error — make sure the Flask server is running.");
    } finally {
      setLoading(false);
    }
  });

  // Clear error live when user fixes inputs
  form.querySelectorAll("input, select").forEach(el => {
    el.addEventListener("change", clearError);
    el.addEventListener("input",  clearError);
  });
});
