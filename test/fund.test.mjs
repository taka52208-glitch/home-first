// Synthetic sessions only: no real traffic exists yet. Shows what the check stops and what it does not.
import assert from "node:assert"; import { rng } from "../site/core.js"; import { review, charge, DAILY_CAP, SESSION } from "../site/fund.js"; import { out } from "../economics.mjs";
const r = rng(7), g = () => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(6.283185 * r()), N = 5000;
const make = { person: () => Array.from({ length: 5 }, () => 4000 * Math.exp(.5 * g())), quick_person: () => Array.from({ length: 5 }, () => 2000 * Math.exp(.4 * g())),
  instant_bot: () => Array.from({ length: 5 }, () => 80 + 40 * r()), timer_bot: () => Array.from({ length: 5 }, () => 3000 + 60 * r()), humanlike_bot: () => Array.from({ length: 5 }, () => 1500 + 4000 * r()) };
const pass = Object.fromEntries(Object.entries(make).map(([k, f]) => { let n = 0; for (let i = 0; i < N; i++) n += review(f(), true).ok; return [k, +(n / N).toFixed(3)]; }));
console.log("share counted", pass);
assert(pass.person > .97 && pass.quick_person > .85 && pass.instant_bot === 0 && pass.timer_bot === 0);
assert(!review([3000, 4000, 2500, 5000, 3500], false).ok); assert.equal(charge(1e6), DAILY_CAP); assert(Math.abs(charge(10) - 10 * SESSION) < 1e-9);
console.log(out); assert(out.low.net > 0);
