// Money rules in one place. All payments in this demo are simulated.
export const SESSION = 0.015;   // sponsor pays per counted session (5 views at a $3 CPM)
export const BOWL = 0.60;       // one bowl of food, our assumption
export const PER_BOWL = Math.round(BOWL / SESSION);
export const GIFT = 8;           // bowls per optional gift; smaller gifts lose too much to card fees
export const DAILY_CAP = 30;    // most a sponsor can be charged per day, whatever the traffic
// A session is counted (billed) only if it looks like a person. Play is never blocked.
export function review(times, trusted) {
  const s = [...times].sort((a, b) => a - b), med = s[s.length >> 1], mean = times.reduce((a, b) => a + b, 0) / times.length;
  const cv = Math.sqrt(times.reduce((a, b) => a + (b - mean) ** 2, 0) / times.length) / mean;
  if (!trusted) return { ok: false, why: "scripted" };
  if (med < 1200 || s[0] < 400) return { ok: false, why: "fast" };
  if (cv < 0.04) return { ok: false, why: "even" };
  return { ok: true, why: "" };
}
export const charge = (counted, cap = DAILY_CAP) => Math.min(counted * SESSION, cap);
