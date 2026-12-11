import { MAX_BYTES, parseCsv, rankCandidates, rankedCsv } from "./inference.mjs";

const get = (id) => document.getElementById(id);
const modelRequest = fetch("./deep_model.json").then((response) => {
  if (!response.ok) throw new Error("The trained model could not be loaded.");
  return response.json();
});
let model;
let source;
let ranking;
let revision = 0;
const budget = get("budget");

function status(message, error = false) {
  get("input-status").textContent = message;
  get("input-status").classList.toggle("error", error);
}

function clearRanking() {
  ranking = null;
  get("export").disabled = true;
  get("summary").hidden = true;
  get("table-wrap").hidden = true;
  get("empty").hidden = false;
  get("result-note").textContent = "";
}

async function setSource(load, name) {
  const current = ++revision;
  source = null;
  get("rank").disabled = true;
  clearRanking();
  status("Reading candidates…");
  try {
    const [text, loadedModel] = await Promise.all([load(), modelRequest]);
    if (current !== revision) return;
    source = parseCsv(text, loadedModel.features);
    status(`${name} · ${source.length.toLocaleString("en-US")} eligible rows`);
    get("rank").disabled = false;
  } catch (error) {
    if (current === revision) status(error.message, true);
  }
}

modelRequest.then((loaded) => {
  model = loaded;
  if (revision === 0) status("Model ready.");
}).catch((error) => status(error.message, true));

get("candidates").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  setSource(() => {
    if (file.size > MAX_BYTES) throw new Error("The CSV exceeds the 20 MB limit.");
    return file.text();
  }, file.name);
});
get("sample").addEventListener("click", () => {
  get("candidates").value = "";
  setSource(async () => {
    const response = await fetch("./sample_candidates.csv");
    if (!response.ok) throw new Error("The sample CSV could not be loaded.");
    return response.text();
  }, "Synthetic sample");
});
budget.addEventListener("input", () => {
  get("budget-value").textContent = `${budget.value}%`;
  clearRanking();
  if (source) get("result-note").textContent = "Rank candidates again to apply the new budget.";
});
get("rank").addEventListener("click", async () => {
  if (!source || !model) return;
  const candidates = source;
  const percent = Number(budget.value);
  const current = revision;
  get("rank").disabled = true;
  get("result-note").textContent = "Scoring candidates…";
  await new Promise(requestAnimationFrame);
  if (current !== revision) return;
  if (Number(budget.value) !== percent) {
    get("rank").disabled = false;
    return;
  }
  ranking = rankCandidates(candidates, model, percent);
  const { ordered, count, estimate } = ranking;
  get("selected-count").textContent = `${count.toLocaleString("en-US")} / ${ordered.length.toLocaleString("en-US")}`;
  get("incremental").textContent = estimate.toLocaleString("en-US", { maximumFractionDigits: 2, minimumFractionDigits: 2, signDisplay: "exceptZero" });
  const rows = ordered.slice(0, 30).map((candidate, index) => {
    const tr = document.createElement("tr");
    const values = [index + 1, candidate.id || `Row ${candidate.row}`,
      (candidate.score * 100).toFixed(3), candidate.selected ? "Yes" : "No"];
    for (const value of values) {
      const cell = tr.insertCell();
      cell.textContent = value;
    }
    if (candidate.selected) tr.lastElementChild.className = "picked";
    return tr;
  });
  get("rankings").replaceChildren(...rows);
  get("summary").hidden = false;
  get("table-wrap").hidden = false;
  get("empty").hidden = true;
  get("export").disabled = false;
  get("rank").disabled = false;
  get("result-note").textContent =
    `Showing ${rows.length} of ${ordered.length} rows. The CSV contains the complete ranking.`;
});
get("export").addEventListener("click", () => {
  if (!ranking) return;
  const blob = new Blob([rankedCsv(ranking.ordered)], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "ranked_candidates.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
