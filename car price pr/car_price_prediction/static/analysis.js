// ============================================================
// Car Price Prediction — Analysis / Graph Page
// ============================================================

const PALETTE = {
  indigo:  "rgba(99,102,241,0.85)",
  indigoL: "rgba(99,102,241,0.15)",
  teal:    "rgba(20,184,166,0.85)",
  coral:   "rgba(249,115,22,0.85)",
  purple:  "rgba(139,92,246,0.85)",
  green:   "rgba(16,185,129,0.85)",
  amber:   "rgba(245,158,11,0.85)",
  red:     "rgba(239,68,68,0.85)",
  multi: [
    "rgba(99,102,241,0.85)",
    "rgba(20,184,166,0.85)",
    "rgba(249,115,22,0.85)",
    "rgba(139,92,246,0.85)",
    "rgba(16,185,129,0.85)",
    "rgba(245,158,11,0.85)",
  ],
};

const DEFAULTS = {
  font: { family: "'Inter', system-ui, sans-serif", size: 12 },
  color: "#64748b",
};

Chart.defaults.font.family = DEFAULTS.font.family;
Chart.defaults.font.size   = DEFAULTS.font.size;
Chart.defaults.color       = DEFAULTS.color;

// ── Helper: create bar chart ────────────────────────────────
function barChart(id, labels, values, color, yLabel) {
  const ctx = document.getElementById(id).getContext("2d");
  return new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: Array.isArray(color) ? color : Array(values.length).fill(color),
        borderRadius: 6,
        borderSkipped: false,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: {
        callbacks: {
          label: ctx => ` ₹${ctx.parsed.y.toFixed(2)} Lakhs`,
        },
      }},
      scales: {
        y: {
          beginAtZero: true,
          title: { display: !!yLabel, text: yLabel || "" },
          grid: { color: "rgba(0,0,0,0.05)" },
        },
        x: { grid: { display: false } },
      },
    },
  });
}

// ── Helper: create horizontal bar chart ────────────────────
function hBarChart(id, labels, values, colors) {
  const ctx = document.getElementById(id).getContext("2d");
  return new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: colors,
        borderRadius: 6,
        borderSkipped: false,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: {
        callbacks: { label: ctx => ` R² = ${ctx.parsed.x.toFixed(4)}` },
      }},
      scales: {
        x: {
          beginAtZero: true, max: 1.0,
          title: { display: true, text: "R² Score" },
          grid: { color: "rgba(0,0,0,0.05)" },
        },
        y: { grid: { display: false } },
      },
    },
  });
}

// ── Helper: create doughnut chart ──────────────────────────
function doughnutChart(id, labels, values, colors) {
  const ctx = document.getElementById(id).getContext("2d");
  return new Chart(ctx, {
    type: "doughnut",
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: colors,
        borderWidth: 2,
        borderColor: "#fff",
        hoverOffset: 8,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: "bottom",
          labels: { padding: 12, boxWidth: 12, font: { size: 11 } },
        },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.label}: ${ctx.parsed} cars`,
          },
        },
      },
    },
  });
}

// ── Helper: scatter chart ───────────────────────────────────
function scatterChart(id, xData, yData) {
  const ctx    = document.getElementById(id).getContext("2d");
  const points = xData.map((x, i) => ({ x, y: yData[i] }));

  return new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [{
        label: "Cars",
        data: points,
        backgroundColor: "rgba(99,102,241,0.5)",
        pointRadius: 5,
        pointHoverRadius: 7,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx =>
              ` New: ₹${ctx.parsed.x.toFixed(2)}L → Resale: ₹${ctx.parsed.y.toFixed(2)}L`,
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: "Present Price (Lakhs)" },
          grid: { color: "rgba(0,0,0,0.05)" },
        },
        y: {
          title: { display: true, text: "Selling Price (Lakhs)" },
          grid: { color: "rgba(0,0,0,0.05)" },
        },
      },
    },
  });
}

// ── Main: fetch data and render all charts ──────────────────
async function renderCharts() {
  const loading   = document.getElementById("loading-state");
  const chartsMain = document.getElementById("charts-main");

  try {
    const res  = await fetch("/analysis-data");
    const data = await res.json();

    if (data.error) throw new Error(data.error);

    // Hide loading, show charts
    loading.classList.add("hidden");
    chartsMain.classList.remove("hidden");

    // 1. Scatter: Present Price vs Selling Price
    scatterChart("chart-scatter", data.scatter.x, data.scatter.y);

    // 2. Year trend line
    const yearCtx = document.getElementById("chart-year").getContext("2d");
    new Chart(yearCtx, {
      type: "line",
      data: {
        labels: data.year_price.labels,
        datasets: [{
          label: "Avg Selling Price (₹L)",
          data: data.year_price.values,
          borderColor: PALETTE.indigo,
          backgroundColor: PALETTE.indigoL,
          borderWidth: 2.5,
          pointRadius: 5,
          pointBackgroundColor: PALETTE.indigo,
          fill: true,
          tension: 0.35,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, tooltip: {
          callbacks: { label: ctx => ` Avg: ₹${ctx.parsed.y.toFixed(2)}L` },
        }},
        scales: {
          y: {
            beginAtZero: true,
            title: { display: true, text: "Avg Selling Price (Lakhs)" },
            grid: { color: "rgba(0,0,0,0.05)" },
          },
          x: { grid: { display: false } },
        },
      },
    });

    // 3. Avg price by fuel type
    barChart(
      "chart-fuel-price",
      data.fuel_price.labels,
      data.fuel_price.values,
      [PALETTE.teal, PALETTE.indigo, PALETTE.coral],
      "Avg Selling Price (₹L)"
    );

    // 4. Avg price by transmission
    barChart(
      "chart-trans-price",
      data.trans_price.labels,
      data.trans_price.values,
      [PALETTE.purple, PALETTE.green],
      "Avg Selling Price (₹L)"
    );

    // 5. Avg price by seller type
    barChart(
      "chart-seller-price",
      data.seller_price.labels,
      data.seller_price.values,
      [PALETTE.amber, PALETTE.red],
      "Avg Selling Price (₹L)"
    );

    // 6. Price distribution (bar)
    barChart(
      "chart-price-dist",
      data.price_dist.labels,
      data.price_dist.values,
      PALETTE.multi,
      "Number of Cars"
    );

    // 7. Fuel count (doughnut)
    doughnutChart(
      "chart-fuel-count",
      data.fuel_count.labels,
      data.fuel_count.values,
      [PALETTE.coral, PALETTE.indigo, PALETTE.teal]
    );

    // 8. Owner distribution (bar)
    const ownerLabels = data.owner_dist.labels.map(l =>
      l === "0" ? "0 Owners" : l === "1" ? "1 Owner" : "3+ Owners"
    );
    barChart(
      "chart-owner",
      ownerLabels,
      data.owner_dist.values,    // this is count, not price — replace with avg price
      [PALETTE.green, PALETTE.amber, PALETTE.red],
      "Number of Cars"
    );

    // 9. Model comparison (horizontal bar — static data from training)
    hBarChart(
      "chart-models",
      ["Gradient Boosting", "Random Forest (Tuned)", "Random Forest", "Ridge Regression", "Linear Regression", "Lasso Regression"],
      [0.9661, 0.9599, 0.9584, 0.8473, 0.8467, 0.8447],
      [PALETTE.green, PALETTE.indigo, PALETTE.purple, PALETTE.teal, PALETTE.amber, PALETTE.coral]
    );

  } catch (err) {
    loading.innerHTML = `<p style="color:#ef4444;">Failed to load chart data: ${err.message}</p>`;
  }
}

renderCharts();
