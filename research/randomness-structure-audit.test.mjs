import test from "node:test";
import assert from "node:assert/strict";
import {auditDigitSequence,parseDrawCsv} from "./randomness-structure-audit.mjs";

function seededRows(n,seed=123456789){
 let x=seed>>>0;const next=()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x%10;};
 return Array.from({length:n},()=>Array.from({length:5},next));
}

test("registers exactly 65 unique tests: 5 marginals, 10 pairs, 50 ordered cross-position lags",()=>{
 const result=auditDigitSequence(seededRows(300),{permutations:1999,seed:7});
 assert.equal(result.testCount,65);
 assert.deepEqual(result.familyCounts,{marginalUniformity:5,withinDrawPairs:10,crossPositionLags:50});
 const ids=result.findings.map(x=>JSON.stringify([x.family,x.position,x.positions,x.sourcePosition,x.targetPosition,x.lag]));
 assert.equal(new Set(ids).size,65);
});

test("detects strong within-draw positional association after the 65-test Holm correction",()=>{
 const rows=seededRows(500);for(const row of rows)row[1]=row[0];
 const result=auditDigitSequence(rows,{permutations:1999,seed:11});
 const pair=result.findings.find(x=>x.family==="within_draw_pair"&&x.positions[0]===1&&x.positions[1]===2);
 assert.ok(pair.holmP<=0.05);
});

test("detects a planted marginal digit bias",()=>{
 const rows=seededRows(500);for(const row of rows)row[0]=0;
 const result=auditDigitSequence(rows,{permutations:1999,seed:13});
 const marginal=result.findings.find(x=>x.family==="marginal_uniformity"&&x.position===1);
 assert.ok(marginal.holmP<=0.05);
});

test("detects planted cross-position lag-1 dependence",()=>{
 const rows=seededRows(700);
 for(let i=1;i<rows.length;i++)rows[i][3]=rows[i-1][0];
 const result=auditDigitSequence(rows,{permutations:1999,seed:17});
 const planted=result.findings.find(x=>x.family==="cross_position_lag"&&x.sourcePosition===1&&x.targetPosition===4&&x.lag===1);
 assert.ok(planted.holmP<=0.05);
});

test("a dependence finding is explicitly diagnostic, not a claim of predictive value",()=>{
 const rows=seededRows(300);for(const row of rows)row[1]=row[0];
 const result=auditDigitSequence(rows,{permutations:1999,seed:19});
 assert.match(result.interpretation,/diagnostic only|not proof of exploitable predictive value/);
});

test("validates five-digit rows, period sequence, dates, and permutation resolution",()=>{
 const valid="period,date,winningNumber\n2026001,2026-01-01,01234\n2026002,2026-01-02,56789\n";
 assert.equal(parseDrawCsv(valid).length,2);
 assert.throws(()=>parseDrawCsv(valid.replace("2026002","2026001")),/unique and increasing/);
 assert.throws(()=>parseDrawCsv(valid.replace("01234","1234")),/invalid CSV row/);
 assert.throws(()=>parseDrawCsv(valid.replace("2026-01-01","2026-02-30")),/invalid date/);
 assert.throws(()=>parseDrawCsv(valid.replace("2026-01-02","2025-12-31")),/dates must be strictly increasing/);
 assert.throws(()=>parseDrawCsv(valid.replace("2026002","2026003")),/period sequence discontinuity/);
 assert.throws(()=>auditDigitSequence(Array.from({length:99},()=>[0,0,0,0,0])),/at least 100/);
 assert.throws(()=>auditDigitSequence(Array.from({length:100},()=>[0,0,0,0,0]),{permutations:999}),/at least 1999/);
});
