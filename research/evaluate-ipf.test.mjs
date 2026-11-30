import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import {spawnSync} from "node:child_process";
import "./advanced-validation.test.mjs";

test("locked evaluation rejects malformed five-digit data and gaps",()=>{
  const bad="period,date,winningNumber\n2026001,2026-01-01,01234\n2026003,2026-01-03,12345\n";
  fs.writeFileSync("/tmp/pl5-bad.csv",bad);
  const r=spawnSync("node",["research/evaluate-ipf.mjs","/tmp/pl5-bad.csv"],{encoding:"utf8"});
  assert.notEqual(r.status,0);
});

test("precomputed IPF indexing is bitwise equivalent to direct indexing",()=>{
  const r=spawnSync("node",["research/evaluate-ipf.mjs","--self-test"],{encoding:"utf8"});
  assert.equal(r.status,0,r.stderr);
  assert.match(r.stdout,/PASS: precomputed state\/pair indices are bitwise-equivalent/);
});
