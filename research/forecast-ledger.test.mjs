import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import {appendFrozenForecast,verifyLedgerText,validateForecastArtifact,validateTrainingCsv} from "./forecast-ledger.mjs";

function fixture(t) {
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"pl5-ledger-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const forecast=path.join(dir,"forecast.json"),data=path.join(dir,"data.csv"),model=path.join(dir,"model.mjs"),ledgerPath=path.join(dir,"ledger.jsonl");
  const probabilities=Array(100000).fill(1/100000);
  fs.writeFileSync(forecast,JSON.stringify({probabilities}));
  fs.writeFileSync(data,"period,date,winningNumber\n2026001,2026-01-01,01234\n");
  fs.writeFileSync(model,"export const modelVersion = 1;\n");
  return {forecastPath:forecast,dataPath:data,modelPath:model,ledgerPath};
}

test("prospective ledger freezes a valid 100,000-state forecast and verifies its hash chain",t=>{
  const f=fixture(t);
  const drawAt=new Date(Date.now()+3600000).toISOString();
  const result=appendFrozenForecast({...f,period:"2026002",drawAt});
  assert.equal(result.entries,1);
  const frozen=JSON.parse(fs.readFileSync(f.ledgerPath,"utf8"));
  assert.ok(Date.parse(frozen.frozenAt)<=Date.now());
  assert.ok(Date.parse(frozen.frozenAt)<Date.parse(drawAt));
  assert.equal(verifyLedgerText(fs.readFileSync(f.ledgerPath,"utf8")).valid,true);
});

test("ledger rejects a forecast frozen at or after draw time",t=>{
  const f=fixture(t);
  assert.throws(()=>appendFrozenForecast({...f,period:"2026002",drawAt:new Date().toISOString()}),/strictly before/);
  assert.equal(fs.existsSync(f.ledgerPath),false);
});

test("ledger rejects duplicate periods and does not overwrite a frozen record",t=>{
  const f=fixture(t),args={...f,period:"2026002",drawAt:new Date(Date.now()+3600000).toISOString()};
  appendFrozenForecast(args);
  const before=fs.readFileSync(f.ledgerPath,"utf8");
  assert.throws(()=>appendFrozenForecast(args),/already frozen/);
  assert.equal(fs.readFileSync(f.ledgerPath,"utf8"),before);
});

test("ledger detects record tampering and broken chain links",t=>{
  const f=fixture(t);
  appendFrozenForecast({...f,period:"2026002",drawAt:new Date(Date.now()+3600000).toISOString()});
  const original=fs.readFileSync(f.ledgerPath,"utf8"),entry=JSON.parse(original);
  entry.period="2026003";
  assert.throws(()=>verifyLedgerText(JSON.stringify(entry)+"\n"),/entry hash mismatch/);
});

test("forecast validator rejects malformed vectors and invalid mass",()=>{
  assert.throws(()=>validateForecastArtifact(Buffer.from(JSON.stringify({probabilities:[.5,.5]}))),/100,000/);
  const bad=Array(100000).fill(1/100000);bad[0]=NaN;
  assert.throws(()=>validateForecastArtifact(Buffer.from(JSON.stringify({probabilities:bad}))),/finite and nonnegative/);
  const wrong=Array(100000).fill(2/100000);
  assert.throws(()=>validateForecastArtifact(Buffer.from(JSON.stringify({probabilities:wrong}))),/sum to one/);
});

test("ledger refuses to freeze a forecast from data that includes its own or a later draw",t=>{
  const f=fixture(t);
  fs.writeFileSync(f.dataPath,"period,date,winningNumber\n2026002,2026-01-02,01234\n");
  assert.throws(()=>appendFrozenForecast({...f,period:"2026002",drawAt:new Date(Date.now()+3600000).toISOString()}),/strictly before the forecast period/);
  assert.equal(fs.existsSync(f.ledgerPath),false);
});

test("ledger rejects a non-increasing period chain",t=>{
  const f=fixture(t);
  appendFrozenForecast({...f,period:"2026003",drawAt:new Date(Date.now()+3600000).toISOString()});
  assert.throws(()=>appendFrozenForecast({...f,period:"2026002",drawAt:new Date(Date.now()+7200000).toISOString()}),/must follow the existing ledger/);
});

test("ledger verifier rejects reversed chronology even if the second entry hash is valid",t=>{
  const f=fixture(t);
  appendFrozenForecast({...f,period:"2026002",drawAt:new Date(Date.now()+3600000).toISOString()});
  const original=JSON.parse(fs.readFileSync(f.ledgerPath,"utf8"));
  const body={...original,period:"2026001",frozenAt:new Date(Date.now()+1000).toISOString(),drawAt:new Date(Date.now()+7200000).toISOString(),previousEntryHash:original.entryHash};
  delete body.entryHash;
  const hash=crypto.createHash("sha256").update(JSON.stringify(body)).digest("hex");
  const reversed={...body,entryHash:hash};
  assert.throws(()=>verifyLedgerText(JSON.stringify(original)+"\n"+JSON.stringify(reversed)+"\n"),/non-increasing forecast period/);
});

test("training CSV validator checks every row, chronology, dates and five-digit outcomes",()=>{
  const valid=Buffer.from("period,date,winningNumber\\n2026001,2026-01-01,00123\\n2026002,2026-01-02,04567\\n");
  assert.equal(validateTrainingCsv(valid,"2026003").rows,2);
  assert.throws(()=>validateTrainingCsv(Buffer.from("period,date,winningNumber\\n2026001,2026-01-01,00123\\nBAD,2026-01-02,04567\\n"),"2026003"),/periods must be valid/);
  assert.throws(()=>validateTrainingCsv(Buffer.from("period,date,winningNumber\\n2026001,2026-01-01,00123\\n2026001,2026-01-02,04567\\n"),"2026003"),/strictly increasing/);
  assert.throws(()=>validateTrainingCsv(Buffer.from("period,date,winningNumber\\n2026001,2026-02-30,00123\\n"),"2026003"),/date is invalid/);
  assert.throws(()=>validateTrainingCsv(Buffer.from("period,date,winningNumber\\n2026001,2026-01-01,1234\\n"),"2026003"),/exactly five digits/);
  assert.throws(()=>validateTrainingCsv(Buffer.from("period,date,winningNumber\\n2026001,2026-01-01,00123\\n2026002,2025-12-31,04567\\n"),"2026003"),/dates must be nondecreasing/);
});
