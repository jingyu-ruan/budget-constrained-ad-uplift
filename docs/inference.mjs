const MAX_ROWS = 50_000;
const MAX_BYTES = 20 * 1024 * 1024;
const FLOAT32_MAX = 3.4028234663852886e38;
const NUMERIC = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

export { MAX_BYTES };

export function parseCsv(text, features) {
  const records = [];
  let row = [];
  let field = "";
  let quoted = false;
  let closed = false;
  const endField = () => { row.push(field); field = ""; closed = false; };
  const endRow = () => {
    endField();
    if (row.length > 1 || row[0] !== "") records.push(row);
    if (records.length > MAX_ROWS + 1) throw new Error("Upload at most 50,000 rows.");
    row = [];
  };

  const input = text.replace(/^\uFEFF/, "");
  for (let i = 0; i < input.length; i += 1) {
    const char = input[i];
    if (quoted) {
      if (char !== '"') field += char;
      else if (input[i + 1] === '"') { field += '"'; i += 1; }
      else { quoted = false; closed = true; }
    } else if (char === ",") endField();
    else if (char === "\n" || char === "\r") {
      if (char === "\r" && input[i + 1] === "\n") i += 1;
      endRow();
    } else if (char === '"' && field === "" && !closed) quoted = true;
    else if (closed || char === '"') throw new Error("A CSV field has invalid quoting.");
    else field += char;
  }
  if (quoted) throw new Error("A quoted CSV field was left open.");
  if (row.length || field || closed) endRow();
  const [header, ...data] = records;
  if (!header || !data.length) throw new Error("The CSV must contain a header and at least one data row.");
  if (new Set(header).size !== header.length) throw new Error("Each column name must appear once.");
  const missing = features.filter((feature) => !header.includes(feature));
  if (missing.length) throw new Error(`Missing feature columns: ${missing.join(", ")}.`);
  const indices = features.map((feature) => header.indexOf(feature));
  const id = header.indexOf("user_id");

  return data.map((record, i) => {
    if (record.length !== header.length) throw new Error(`Data row ${i + 1} has the wrong number of fields.`);
    const values = indices.map((index) => {
      const field = record[index].trim();
      const value = Number(field);
      if (!NUMERIC.test(field) || !Number.isFinite(value) || Math.abs(value) > FLOAT32_MAX) {
        throw new Error(`Data row ${i + 1} has an invalid ${header[index]} value.`);
      }
      return Math.fround(value);
    });
    return { values, id: id === -1 ? `row-${i + 1}` : record[id], row: i + 1 };
  });
}

const sigmoid = (x) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, x))));

export function predictUplift(values, model) {
  let activations = values.map((x, i) =>
    Math.max(-12, Math.min(12, (x - model.mean[i]) / model.scale[i])));
  for (const [index, layer] of model.layers.entries()) {
    activations = layer.bias.map((bias, j) => {
      let sum = bias;
      for (let k = 0; k < activations.length; k += 1) sum += activations[k] * layer.weights[k][j];
      return index === model.layers.length - 1 ? sigmoid(sum) : Math.max(0, sum);
    });
  }
  return activations[1] - activations[0];
}

export function rankCandidates(candidates, model, budget) {
  if (!Number.isFinite(budget) || budget < 0 || budget > 100) throw new Error("Budget must be 0 to 100 percent.");
  const ordered = candidates.map(({ values, id, row }) =>
    ({ id, row, score: predictUplift(values, model) }));
  ordered.sort((a, b) => b.score - a.score || a.row - b.row);
  const count = Math.floor(ordered.length * budget / 100);
  let estimate = 0;
  for (const [index, candidate] of ordered.entries()) {
    candidate.selected = index < count;
    if (candidate.selected) estimate += candidate.score;
  }
  return { ordered, count, estimate };
}

function escapeCsv(value) {
  let text = String(value);
  if (/^\s*[=+@-]/.test(text) || /^[\t\n\r]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

export function rankedCsv(ordered) {
  const header = "rank,user_id,input_row,predicted_uplift_pp,selected";
  return [
    header,
    ...ordered.map((candidate, i) =>
      [i + 1, escapeCsv(candidate.id), candidate.row,
        (candidate.score * 100).toFixed(5), candidate.selected].join(",")),
  ].join("\r\n") + "\r\n";
}
