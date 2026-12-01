import test from "node:test";
import assert from "node:assert/strict";
import {auditDigitSequence,parseDrawCsv} from "./randomness-structure-audit.mjs";

test("detects strong same-draw positional association with marginal-preserving permutations",()=>{
  const rows=Array.from({length:300},(_,i)=>{const d=[i%10,(i%10),((i*7)%10),((i*3)%10),((i*9)%10)];return d;});
  const result=auditDigitSequence(rows,{permutations:1999,seed:7});
  const pair=result.findings.find(x=>x.family==="within_draw_pair"&&x.positions?.[0]===1&&x.positions?.[1]===2);
  assert.ok(pair.holmP<=0.05);
});

test("does not claim predictive value from a dependence finding",()=>{
  const rows=Array.from({length:300},(_,i)=>[i%10,i%10,(i*7)%10,(i*3)%10,(i*9)%10]);
  const result=auditDigitSequence(rows,{permutations:1999,seed:9});
  assert.match(result.interpretation,/diagnostic evidence only|does not prove perfect randomness/);
});

test("requires valid five-digit rows and strictly increasing unique periods",()=>{
  const valid="period,date,winningNumber\n2026001,2026-01-01,01234\n2026002,2026-01-02,56789\n";
  assert.equal(parseDrawCsv(valid).length,2);
  assert.throws(()=>parseDrawCsv(valid.replace("2026002","2026001")),/unique and increasing/);
  assert.throws(()=>parseDrawCsv(valid.replace("01234","1234")),/invalid CSV row/);
  assert.throws(()=>parseDrawCsv(valid.replace("2026-01-01","2026-02-30")),/invalid date/);
  assert.throws(()=>parseDrawCsv(valid.replace("2026-01-02","2025-12-31")),/dates must be strictly increasing/);
  assert.throws(()=>parseDrawCsv(valid.replace("2026002","2026003")),/period sequence discontinuity/);
});

test("rejects too-short samples and invalid permutation counts",()=>{
  assert.throws(()=>auditDigitSequence(Array.from({length:99},()=>[0,0,0,0,0])),/at least 100/);
  assert.throws(()=>auditDigitSequence(Array.from({length:100},()=>[0,0,0,0,0]),{permutations:10}),/at least 99/);
});
