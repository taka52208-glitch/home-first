import { MODEL } from "./model.js";
export const F = MODEL.features;
export const walk = (n, x) => { while (Array.isArray(n)) n = x[n[0]] <= n[1] ? n[2] : n[3]; return n; };
const vec = p => F.map(f => p[f]);
export const logit = p => { const x = vec(p); let s = 0; for (const t of MODEL.trees) s += walk(t, x); return s; };
export const predict = p => 1 / (1 + Math.exp(-logit(p)));
export function rng(seed) { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const pick = (r, a) => a[Math.floor(r() * a.length)];
const NAMES = "Mochi,Biscuit,Pepper,Luna,Toast,Kopi,Miso,Olive,Bruno,Tofu,Hazel,Ziggy,Peanut,Coco,Rusty,Pickle,Nala,Simba,Waffle,Ginger,Domino,Sesame,Bean,Honey,Smudge,Teddy,Poppy,Maple,Socks,Clover".split(",");
export function makePet(r, type) {
  const Type = type || (r() < .5 ? 1 : 2);
  return { id: Math.floor(r() * 1e9), name: pick(r, NAMES), Type, Age: pick(r, [1, 2, 2, 3, 3, 4, 5, 7, 10, 12, 18, 24, 36, 48, 60, 84]),
    Gender: r() < .5 ? 1 : 2, MaturitySize: pick(r, [1, 2, 2, 2, 3]), FurLength: pick(r, [1, 1, 2, 2, 3]),
    Vaccinated: r() < .5 ? 1 : 2, Dewormed: r() < .6 ? 1 : 2, Sterilized: r() < .3 ? 1 : 2, Health: r() < .93 ? 1 : 2,
    Fee: pick(r, [0, 0, 0, 0, 50, 150]), PhotoAmt: pick(r, [1, 1, 2, 3, 3, 4, 5, 6, 8]), DescLen: pick(r, [40, 120, 250, 400, 700, 1100]), Mixed: r() < .7 ? 1 : 0 };
}
// 差が大きい組から小さい組へ=だんだん難しくなる
export const GAPS = [.36, .28, .21, .15, .10];
export function makePair(r, gap) {
  let best, err = 9;
  for (let i = 0; i < 400; i++) {
    const t = r() < .5 ? 1 : 2, a = makePet(r, t), b = makePet(r, t);
    if (a.name === b.name) continue;
    const e = Math.abs(Math.abs(predict(a) - predict(b)) - gap);
    if (e < err) { err = e; best = [a, b]; if (e < .01) break; }
  }
  return best;
}
export const dayKey = (d = new Date()) => d.getUTCFullYear() * 10000 + (d.getUTCMonth() + 1) * 100 + d.getUTCDate();
export const daily = key => { const r = rng(key * 7919); return GAPS.map(g => makePair(r, g)); };
export const ageText = m => m < 12 ? `${m} mo` : `${+(m / 12).toFixed(1)} yr`;
const YN = v => v === 1 ? "yes" : v === 2 ? "not yet" : "not sure";
export const SHOW = {
  Age: ["Age", ageText], MaturitySize: ["Adult size", v => ["", "small", "medium", "large", "extra large"][v]],
  FurLength: ["Fur", v => ["", "short", "medium", "long"][v]], Gender: ["Sex", v => v === 1 ? "male" : "female"],
  Mixed: ["Breed", v => v ? "mixed" : "purebred"], Vaccinated: ["Vaccinated", YN], Dewormed: ["Dewormed", YN], Sterilized: ["Neutered", YN],
  Health: ["Health", v => ["", "healthy", "minor injury", "serious injury"][v]], Fee: ["Fee", v => v ? `RM ${v}` : "free"],
  PhotoAmt: ["Photos", v => String(v)], DescLen: ["Story", v => v < 80 ? "one line" : v < 300 ? "short" : v < 600 ? "medium" : "long"] };
// 負けたほうの項目を1つずつ勝ったほうの値に替え、予測がどれだけ動くか
export function tipped(win, lose) {
  const base = logit(lose);
  return Object.keys(SHOW).filter(f => SHOW[f][1](win[f]) !== SHOW[f][1](lose[f]))
    .map(f => [f, logit({ ...lose, [f]: win[f] }) - base]).filter(e => e[1] > .03).sort((a, b) => b[1] - a[1]).slice(0, 2).map(e => e[0]);
}
export function art(p) {
  const r = rng(p.id), [c, d] = pick(r, [["#e8a15a", "#c97b34"], ["#6b625e", "#4a4340"], ["#f1dcc0", "#d8b88f"], ["#a9764f", "#7d5233"], ["#d9d6d2", "#aaa5a0"]]);
  const cat = p.Type === 2, baby = p.Age < 7, old = p.Age >= 60, eye = baby ? 8 : 6, s = [0, .84, .94, 1.04, 1.1][p.MaturitySize] * (baby ? .86 : 1);
  const ears = cat ? `<path d="M34 56 38 18 66 40ZM126 56 122 18 94 40Z" fill="${c}"/><path d="M41 44 43 28 56 39ZM119 44 117 28 104 39Z" fill="#f2b8ae"/>`
    : `<path d="M44 44Q14 40 18 84 22 104 40 90ZM116 44Q146 40 142 84 138 104 120 90Z" fill="${d}"/>`;
  const fluff = p.FurLength === 3 ? `<path d="M30 88 18 100 34 102 26 118 44 114 44 128 60 120 80 134 100 120 116 128 116 114 134 118 126 102 142 100 130 88Z" fill="${d}"/>` : p.FurLength === 2 ? `<path d="M70 32 74 20 80 30 88 19 90 32Z" fill="${d}"/>` : "";
  const patch = r() < .5 ? `<ellipse cx="102" cy="68" rx="20" ry="22" fill="${d}"/>` : cat ? `<path d="M80 34v16M68 36l3 13M92 36l-3 13" stroke="${d}" stroke-width="5" stroke-linecap="round"/>` : "";
  const mz = old ? "#f4f1ec" : "#fff8ee";
  return `<svg viewBox="0 0 160 145" aria-hidden="true"><g transform="translate(80 78) scale(${s}) translate(-80 -78)">${cat ? "" : fluff}${ears}${cat ? fluff : ""}<ellipse cx="80" cy="78" rx="48" ry="45" fill="${c}"/>${patch}<ellipse cx="80" cy="97" rx="${cat ? 20 : 25}" ry="${cat ? 14 : 19}" fill="${mz}"/><circle cx="60" cy="72" r="${eye}" fill="#2b2320"/><circle cx="100" cy="72" r="${eye}" fill="#2b2320"/><circle cx="62.500" cy="69.500" r="2.300" fill="#fff"/><circle cx="102.500" cy="69.500" r="2.300" fill="#fff"/><path d="M73 87h14l-7 8z" fill="${cat ? "#d9847a" : "#2b2320"}"/><path d="M80 95q-7 9-13 3M80 95q7 9 13 3" fill="none" stroke="#2b2320" stroke-width="2.500" stroke-linecap="round"/>${cat ? '<path d="M42 90 22 86M42 97 22 100M118 90 138 86M118 97 138 100" stroke="#2b2320" stroke-width="1.500" opacity=".5"/>' : ""}${p.Health > 1 ? '<g transform="rotate(-18 58 50)"><rect x="44" y="45" width="28" height="10" rx="5" fill="#f7e3c8" stroke="#c9a77c"/><path d="M58 47v6M55 50h6" stroke="#c9a77c"/></g>' : ""}</g></svg>`;
}
