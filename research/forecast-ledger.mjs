#!/usr/bin/env node
/**
 * Append-only, hash-chained prospective forecast ledger.
 * A forecast is accepted only if it is frozen before its declared draw time.
 * This utility records hashes; it never manufactures forecasts or timestamps.
 */
import fs from "node:fs";
import crypto from "node:crypto";

const sha256 = value => crypto.createHash("sha256").update(value).digest("hex");
const fail = message => { throw new Error(message); };
const iso = value => {
  const d = new Date(value);
  if (!Number.isFinite(d.getTime()) || !/^\d{4}-\d{2}-\d{2}T/.test(value) || !value.endsWith("Z")) fail("timestamps must be valid UTC ISO-8601 strings ending in Z");
  return d.toISOString();
};

export function validateForecastArtifact(bytes) {
  let artifact;
  try { artifact = JSON.parse(Buffer.from(bytes).toString("utf8")); } catch { fail("forecast artifact must be valid JSON"); }
  const p = artifact?.probabilities;
  if (!Array.isArray(p) || p.length !== 100000) fail("forecast must contain exactly 100,000 joint probabilities");
  let sum = 0, correction = 0;
  for (const x of p) {
    if (!Number.isFinite(x) || x < 0) fail("forecast probabilities must be finite and nonnegative");
    const y = x - correction, t = sum + y;
    correction = (t - sum) - y; sum = t;
  }
  if (!(sum > 0) || Math.abs(sum - 1) > 1e-9) fail("forecast probabilities must sum to one within 1e-9");
  return { stateCount: p.length, probabilitySum: sum };
}
function entryHash(entry) {
  const { entryHash: ignored, ...body } = entry;
  return sha256(JSON.stringify(body));
}
export function verifyLedgerText(text) {
  const lines = text.split(/\r?\n/).filter(Boolean);
  let previous = "GENESIS";
  const periods = new Set();
  const entries = [];
  let previousPeriod = null, previousDrawAt = null, previousFrozenAt = null;
  for (let i = 0; i < lines.length; i++) {
    let e;
    try { e = JSON.parse(lines[i]); } catch { fail("invalid ledger JSON at line " + (i + 1)); }
    if (e.schema !== "pl5-forecast-ledger-v1" || e.previousEntryHash !== previous) fail("broken ledger chain at line " + (i + 1));
    if (!/^\d{7}$/.test(e.period) || periods.has(e.period) || (previousPeriod && e.period <= previousPeriod)) fail("invalid, duplicate, or non-increasing forecast period at line " + (i + 1));
    if (iso(e.frozenAt) !== e.frozenAt || iso(e.drawAt) !== e.drawAt || Date.parse(e.frozenAt) >= Date.parse(e.drawAt)) fail("forecast was not frozen before draw at line " + (i + 1));
    if (previousDrawAt && Date.parse(e.drawAt) <= Date.parse(previousDrawAt)) fail("draw times must increase at line " + (i + 1));
    if (previousFrozenAt && Date.parse(e.frozenAt) < Date.parse(previousFrozenAt)) fail("freeze timestamps must not move backwards at line " + (i + 1));
    for (const key of ["forecastSha256", "inputDataSha256", "modelCodeSha256"]) if (!/^[a-f0-9]{64}$/.test(e[key])) fail("invalid " + key + " at line " + (i + 1));
    if (entryHash(e) !== e.entryHash) fail("entry hash mismatch at line " + (i + 1));
    previous = e.entryHash; periods.add(e.period); entries.push(e);
    previousPeriod = e.period; previousDrawAt = e.drawAt; previousFrozenAt = e.frozenAt;
  }
  return { valid: true, entries: entries.length, periods: [...periods], lastEntryHash: previous };
}
export function validateTrainingCsv(bytes, targetPeriod) {
  if (!/^\d{7}$/.test(targetPeriod)) fail("target period must be a seven-digit draw identifier");
  const source = Buffer.from(bytes).toString("utf8").replace(/^\uFEFF/, "");
  const lines = source.trimEnd().split(/\r?\n/);
  if (lines[0] !== "period,date,winningNumber" || lines.length < 2) fail("training data CSV is missing or has an invalid schema");
  let previousPeriod = null, previousDate = null;
  for (let i = 1; i < lines.length; i++) {
    const fields = lines[i].split(",");
    if (fields.length !== 3) fail("training data row " + (i + 1) + " must contain exactly three fields");
    const [period, date, winningNumber] = fields;
    if (!/^\d{7}$/.test(period) || (previousPeriod !== null && period <= previousPeriod)) fail("training data periods must be valid, unique, and strictly increasing at row " + (i + 1));
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) fail("training data date is invalid at row " + (i + 1));
    const parsedDate = new Date(date + "T00:00:00.000Z");
    if (!Number.isFinite(parsedDate.getTime()) || parsedDate.toISOString().slice(0, 10) !== date) fail("training data date is invalid at row " + (i + 1));
    if (previousDate !== null && date < previousDate) fail("training data dates must be nondecreasing at row " + (i + 1));
    if (!/^\d{5}$/.test(winningNumber)) fail("winning number must contain exactly five digits at row " + (i + 1));
    if (period >= targetPeriod) fail("training data must end strictly before the forecast period");
    previousPeriod = period; previousDate = date;
  }
  return { rows: lines.length - 1, firstPeriod: lines[1].split(",")[0], lastPeriod: previousPeriod, lastDate: previousDate };
}
export function appendFrozenForecast({ ledgerPath, forecastPath, period, drawAt, dataPath, modelPath }) {
  if (!/^\d{7}$/.test(period)) fail("period must be a seven-digit draw identifier");
  const frozen = new Date().toISOString(), draw = iso(drawAt);
  if (Date.parse(frozen) >= Date.parse(draw)) fail("forecast must be frozen strictly before draw time");
  const forecastBytes = fs.readFileSync(forecastPath);
  const forecastCheck = validateForecastArtifact(forecastBytes);
  const dataBytes = fs.readFileSync(dataPath);
  validateTrainingCsv(dataBytes, period);
  const inputDataSha256 = sha256(dataBytes);
  const modelCodeSha256 = sha256(fs.readFileSync(modelPath));
  const prior = fs.existsSync(ledgerPath) ? fs.readFileSync(ledgerPath, "utf8") : "";
  const verified = verifyLedgerText(prior);
  if (prior && !prior.endsWith("\n")) fail("existing ledger must end with newline");
  if (verified.periods.includes(period)) fail("period already frozen; entries cannot be overwritten");
  if (verified.periods.length && period <= verified.periods[verified.periods.length - 1]) fail("new forecast period must follow the existing ledger");
  const body = {
    schema: "pl5-forecast-ledger-v1", period, frozenAt: frozen, drawAt: draw,
    forecastSha256: sha256(forecastBytes), inputDataSha256, modelCodeSha256,
    stateCount: forecastCheck.stateCount, probabilitySum: forecastCheck.probabilitySum,
    previousEntryHash: verified.lastEntryHash
  };
  const entry = { ...body, entryHash: entryHash(body) };
  // Append one complete record; re-read and verify after writing.
  fs.appendFileSync(ledgerPath, JSON.stringify(entry) + "\n", { flag: "a" });
  const final = verifyLedgerText(fs.readFileSync(ledgerPath, "utf8"));
  return { ...final, frozenPeriod: period, forecastSha256: entry.forecastSha256, entryHash: entry.entryHash };
}
if (process.argv[1] && import.meta.url === new URL("file://" + process.argv[1]).href) {
  const [command, ...args] = process.argv.slice(2);
  try {
    if (command === "verify" && args.length === 1) {
      console.log(JSON.stringify(verifyLedgerText(fs.readFileSync(args[0], "utf8")), null, 2));
    } else if (command === "freeze" && args.length === 6) {
      const [ledgerPath, forecastPath, period, drawAt, dataPath, modelPath] = args;
      console.log(JSON.stringify(appendFrozenForecast({ ledgerPath, forecastPath, period, drawAt, dataPath, modelPath }), null, 2));
    } else {
      fail("usage: node research/forecast-ledger.mjs verify <ledger.jsonl> | freeze <ledger> <forecast.json> <period> <drawAtUTC> <data.csv> <model.mjs>");
    }
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
