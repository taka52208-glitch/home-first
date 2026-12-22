// Monthly money per 1,000 monthly players, three scenarios. Run: node economics.mjs
// Sourced: Malaysia ad CPM $1.80-4.00 (Stackmatix 2026); 1.6% of nonprofit site visitors give (M+R 2026, via iDonate).
// Assumed (no source, to be tested): sessions per player, sponsor fill, gift size and frequency, hosting price.
const S = { low: { cpm: 1.8, sessions: 2, fill: .4, give: .002, gift: 2.5 }, base: { cpm: 3, sessions: 4, fill: .7, give: .005, gift: 5 }, high: { cpm: 4, sessions: 8, fill: 1, give: .016, gift: 5 } };
const FEE = g => g * .03 + .25, KB = 60; // card fee per gift, page weight per visit
export const out = Object.fromEntries(Object.entries(S).map(([k, s]) => {
  const n = 1000, sponsor = n * s.sessions * s.fill * 5 * s.cpm / 1000, gifts = n * s.give * (s.gift - FEE(s.gift));
  const gb = n * s.sessions * KB / 1e6, host = gb * .15 + .05; // bandwidth at $0.15/GB plus a small counter service
  return [k, { ...s, sponsor: +sponsor.toFixed(2), gifts_after_fees: +gifts.toFixed(2), hosting: +host.toFixed(2), inference: 0, net: +(sponsor + gifts - host).toFixed(2), cost_share_pct: +(100 * host / (sponsor + gifts)).toFixed(2) }];
}));
if (import.meta.url === `file://${process.argv[1]}`) console.table(out);
