"use strict";

const $ = id => document.getElementById(id);
let data;
const percent = value => `${(value * 100).toFixed(1)}%`;

function option(value, label) {
  const item = document.createElement("option");
  item.value = value;
  item.textContent = label;
  return item;
}

function chart(container, values, color, label) {
  container.replaceChildren();
  const present = values.filter(value => value !== null);
  if (!present.length) {
    const empty = document.createElement("div");
    empty.className = "chart-empty";
    empty.textContent = "No data available for these sessions.";
    container.append(empty);
    container.setAttribute("aria-label", `${label}: no data`);
    return;
  }
  const min = Math.min(...present), max = Math.max(...present);
  const range = max - min || 1;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 500 120");
  svg.setAttribute("preserveAspectRatio", "none");
  const grid = document.createElementNS(svg.namespaceURI, "path");
  grid.setAttribute("d", "M0 30H500 M0 60H500 M0 90H500");
  grid.setAttribute("stroke", "#edf2ee");
  grid.setAttribute("fill", "none");
  svg.append(grid);
  let segment = [];
  function drawSegment() {
    if (!segment.length) return;
    const path = document.createElementNS(svg.namespaceURI, "polyline");
    path.setAttribute("points", segment.join(" "));
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", color);
    path.setAttribute("stroke-width", "3");
    path.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(path);
    if (segment.length === 1) {
      const [x, y] = segment[0].split(",");
      const dot = document.createElementNS(svg.namespaceURI, "circle");
      dot.setAttribute("cx", x); dot.setAttribute("cy", y);
      dot.setAttribute("r", "3"); dot.setAttribute("fill", color);
      svg.append(dot);
    }
    segment = [];
  }
  values.forEach((value, index) => {
    if (value === null) { drawSegment(); return; }
    const x = values.length === 1 ? 250 : index * 500 / (values.length - 1);
    const y = 110 - (value - min) / range * 100;
    segment.push(`${x},${y}`);
  });
  drawSegment();
  container.append(svg);
  container.setAttribute("aria-label", `${label}, minimum ${min.toFixed(2)}, maximum ${max.toFixed(2)} across ${present.length} available sessions`);
}

function renderSession() {
  const observations = data.companies[$("ticker").value].observations;
  const index = observations.findIndex(item => item.date === $("date").value);
  if (index < 0) throw new Error("Selected session is unavailable.");
  const row = observations[index];
  const history = observations.slice(Math.max(0, index - 29), index + 1);
  $("split").textContent = row.split === "test" ? "INSPECTED TEST" : "VALIDATION";
  $("prediction").textContent = row.prediction;
  $("target").textContent = `Target session: ${row.target_date}`;
  $("outcome").textContent = `Observed direction: ${row.actual}`;
  $("close").textContent = `₹${row.close.toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;
  $("sentiment").textContent = row.sentiment_polarity === null ? "No signal" : row.sentiment_polarity.toFixed(2);
  $("headline-count").textContent = `${row.headline_count} matched headline${row.headline_count === 1 ? "" : "s"} in this session`;
  $("news-badge").textContent = String(row.headline_count);
  const probabilities = $("probabilities");
  probabilities.replaceChildren();
  for (const label of ["Up", "Neutral", "Down"]) {
    const line = document.createElement("div"), name = document.createElement("span");
    const bar = document.createElement("div"), fill = document.createElement("span"), value = document.createElement("output");
    line.className = "prob-row"; bar.className = "bar"; name.textContent = label;
    fill.style.width = percent(row.probabilities[label]); value.textContent = percent(row.probabilities[label]);
    bar.append(fill); line.append(name, bar, value); probabilities.append(line);
  }
  const headlines = $("headlines");
  headlines.replaceChildren();
  if (!row.headlines.length) {
    const item = document.createElement("li"); item.className = "empty";
    item.textContent = "No matched headlines for this session."; headlines.append(item);
  }
  for (const headline of row.headlines) {
    const item = document.createElement("li"), title = document.createElement("span"), info = document.createElement("small");
    title.textContent = headline.title; info.textContent = `${headline.source} · ${headline.published_date}`;
    item.append(title, info); headlines.append(item);
  }
  chart($("price-chart"), history.map(item => item.close), "#4a8f70", "Raw closing price");
  chart($("sentiment-chart"), history.map(item => item.sentiment_polarity), "#b09356", "Headline sentiment polarity");
}

function renderCompany() {
  const observations = data.companies[$("ticker").value].observations;
  $("date").replaceChildren();
  for (const row of observations.slice().reverse()) $("date").append(option(row.date, `${row.date} · ${row.split}`));
  renderSession();
}

function addMetric(label, value, detail) {
  const card = document.createElement("div"), name = document.createElement("small");
  const number = document.createElement("strong"), note = document.createElement("small");
  card.className = "metric"; name.textContent = label; number.textContent = value; note.textContent = detail;
  card.append(name, number, note); $("metrics").append(card);
}

async function start() {
  try {
    const response = await fetch("results.json");
    if (!response.ok) throw new Error(`Could not load results (HTTP ${response.status}).`);
    data = await response.json();
    if (data.schema_version !== 1 || !Object.keys(data.companies).length) throw new Error("Unsupported or empty results data.");
    for (const [ticker, company] of Object.entries(data.companies)) {
      if (company.observations.length) $("ticker").append(option(ticker, `${company.name} · ${ticker}`));
    }
    addMetric("VALIDATION ACCURACY", percent(data.metrics.validation.accuracy), `${data.metrics.validation.rows.toLocaleString()} eligible rows`);
    addMetric("INSPECTED TEST ACCURACY", percent(data.metrics.test.accuracy), `${data.metrics.test.rows.toLocaleString()} eligible rows`);
    addMetric("TRAINING NEWS COVERAGE", percent(data.training_rows_with_headlines / data.training_rows), `${data.training_rows_with_headlines.toLocaleString()} of ${data.training_rows.toLocaleString()} rows`);
    $("ticker").addEventListener("change", renderCompany);
    $("date").addEventListener("change", renderSession);
    renderCompany();
    $("dashboard").hidden = false;
  } catch (error) {
    $("error").textContent = `Dashboard unavailable: ${error.message} Generate results.json and serve this directory over HTTP.`;
    $("error").hidden = false;
  }
}
start();
