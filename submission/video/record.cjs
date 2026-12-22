// NODE_PATH=$(npm root -g) CHROME=... TMPV=frames_dir node record.cjs, then encode.sh   Real clicks on the real site; captions beside it.
const P = require('puppeteer-core'), http = require('http'), fs = require('fs'), path = require('path');
const site = path.join(__dirname, '../../site'), T = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript' }, tmp = process.env.TMPV; fs.mkdirSync(tmp, { recursive: true });
const zz = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const s = http.createServer((q, r) => { const n = q.url.split('?')[0], f = n === '/stage' ? path.join(__dirname, 'stage.html') : path.join(site, n === '/' ? 'index.html' : path.basename(n)); fs.existsSync(f) ? (r.setHeader('content-type', T[path.extname(f)] || ''), r.end(fs.readFileSync(f))) : (r.statusCode = 404, r.end()); }).listen(0);
  const b = await P.launch({ executablePath: process.env.CHROME, headless: true, args: ['--no-sandbox', '--hide-scrollbars'] }), p = await b.newPage(), errs = []; p.on('pageerror', e => errs.push('' + e));
  await p.setViewport({ width: 1920, height: 1080 }); await p.goto(`http://localhost:${s.address().port}/stage`); let fr = p.frames().find(f => f !== p.mainFrame()); await fr.waitForSelector('.pet');
  const list = []; let n = 0, cx = 560, cy = 940, total = 0;
  const snap = async d => { await p.$eval('#c', (c, o) => c.style.opacity = o, d >= 1 ? 0 : 1); const f = path.join(tmp, `${String(n++).padStart(4, '0')}.jpg`); await p.screenshot({ path: f, type: 'jpeg', quality: 92 }); list.push([f, d]); total += d; };
  const say = (h, t = '', x = '') => p.evaluate((h, t, x) => { document.querySelector('#h').textContent = h; document.querySelector('#p').textContent = t; document.querySelector('#x').innerHTML = x; }, h, t, x);
  const at = async sel => { const r = await fr.$eval(sel, e => { const q = e.getBoundingClientRect(); return [q.x + q.width / 2, q.y + Math.min(q.height / 2, 120)]; }); return [162 + r[0] * 1.2, 45 + r[1] * 1.2]; };
  const cur = (x, y, d) => p.evaluate((x, y, d) => { const c = document.querySelector('#c'); c.style.left = x + 'px'; c.style.top = y + 'px'; c.className = d ? 'd' : ''; }, x, y, d);
  const tap = async (sel, steps = 7) => { const [x, y] = await at(sel), x0 = cx, y0 = cy; for (let i = 1; i <= steps; i++) { const e = 1 - (1 - i / steps) ** 3; await cur(x0 + (x - x0) * e, y0 + (y - y0) * e); await snap(.05); } cx = x; cy = y; await cur(x, y, true); await snap(.15);
    await p.$eval('#c', c => c.style.display = 'none'); await p.mouse.click(x, y); await p.$eval('#c', c => c.style.display = ''); await cur(x, y); await zz(450); };
  const scroll = async (to, steps = 8) => { const a = await fr.evaluate(() => scrollY); for (let i = 1; i <= steps; i++) { await fr.evaluate(y => scrollTo(0, y), a + (to - a) * (1 - (1 - i / steps) ** 2)); await snap(.05); } };
  const right = i => fr.evaluate(async i => { const c = await import('./core.js'), [a, b] = c.daily(c.dayKey())[i]; return c.predict(a) > c.predict(b) ? 0 : 1; }, i);
  const pet = async (i, ok) => { const k = await right(i); return `.pet[data-k="${ok ? k : 1 - k}"]`; };

  await say('Which pet will find a home sooner?', 'Home First is a five-round daily game. Playing it raises sponsor money for rescue animals, and the player pays nothing.'); await snap(7);
  await zz(900); await tap(await pet(0, true)); await say('A model sets the answers.', 'It learned from 11,565 past PetFinder.my listings and estimates each pet’s chance of a home in 30 days. The game marks the facts that mattered most.'); await snap(9);
  await tap('.go', 4); await say('Five pairs, and each is harder.', 'We checked this on real pairs. The model’s favourite was home first 84% of the time in round-one pairs and 60% in round-five pairs.'); await snap(3);
  for (const [i, ok] of [[1, true], [2, true], [3, false], [4, true]]) { await zz(900 + 250 * i); await tap(await pet(i, ok), 5); await snap(1.6); await tap('.go', 4); if (i < 4) await snap(1); }
  await fr.waitForSelector('.bowl'); await fr.evaluate(() => scrollTo(0, 0)); await say('A sponsor pays 1.5 cents per game.', 'Forty games fill one bowl. The money goes to the pet with the longest predicted wait of the day.'); await snap(8);
  const bar = (l, v, on) => `<div class="b ${on ? 'on' : ''}"><span>${l}</span><i style="width:${v * 1.25}%">${v}%</i></div>`;
  await say('Does it pick pets that really wait?', 'We picked one of ten real pets, 20,000 times. This share still had no home after 100 days:', bar('Random pet', 27) + bar('Oldest pet', 37) + bar('Home First', 51, true)); await snap(10);
  await tap('#gift', 6); await say('Players can also give.', 'Eight bowls cost $4.80. Payments are simulated in this demo.'); await snap(5);
  await say('Rescuers can test a new listing.', 'Type in any dog or cat. The estimate updates at once and nothing leaves the device.'); await fr.$eval('details', d => d.open = true); await scroll(await fr.$eval('details', d => d.getBoundingClientRect().top + scrollY - 20)); await snap(3.5);
  for (const v of [6, 60]) { await tap('[name=Age]', 5); await fr.$eval('[name=Age]', (e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }, v); await snap(2.5); }
  // rushed game
  await fr.evaluate(() => { localStorage.clear(); location.reload(); }); await zz(900); fr = p.frames().find(f => f !== p.mainFrame()); await fr.waitForSelector('.pet'); await say('Rushed games earn nothing.', 'A game that is too fast or too regular does not count for the sponsor. A bot that copies human timing can still pass, so our price rules also cap the daily bill.'); await snap(1);
  for (let i = 0; i < 5; i++) { const q = async sel => { const [x, y] = await at(sel); await p.$eval('#c', c => c.style.display = 'none'); await p.mouse.click(x, y); await p.$eval('#c', c => c.style.display = ''); await cur(x, y); [cx, cy] = [x, y]; }; await q('.pet'); await zz(350); await snap(.25); await q('.go'); await zz(60); await snap(.15); }
  await fr.waitForSelector('.bowl'); await fr.evaluate(() => scrollTo(0, 0)); const rushed = await fr.$eval('#stage', e => /too quick/.test(e.textContent)); await snap(6);
  await say('It costs almost nothing to run.', 'The model is a 34 KB file that runs in the browser. For 1,000 monthly players, our base estimate is:', '<div class="n"><span><b>$65</b>raised per month</span><span><b>$0.09</b>hosting</span><span><b>$0</b>inference</span></div>'); await snap(9);
  await say('Play today’s five pairs.', 'taka52208-glitch.github.io/home-first', '<div style="font-size:30px;line-height:1.5;max-width:900px">Pets shown are fictional. Income figures are estimates, and no sponsor has signed yet. The notebook, code and limits are in the writeup.</div>'); await snap(8);
  await b.close(); s.close();
  const lf = path.join(tmp, 'list.txt'); fs.writeFileSync(lf, list.map(([f, d]) => `file '${f}'\nduration ${d}`).join('\n') + `\nfile '${list.at(-1)[0]}'\n`);
  console.log({ frames: n, seconds: +total.toFixed(1), rushed, errs });
})().catch(e => { console.error(e); process.exit(1); });
