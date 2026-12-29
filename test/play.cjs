// 使い方: NODE_PATH=$(npm root -g) CHROME=$(which google-chrome) node test/play.cjs 出力先
const P = require('puppeteer-core'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '../site'), T = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
(async () => {
  const s = http.createServer((q, r) => { const f = path.join(root, path.normalize(q.url === '/' ? 'index.html' : q.url)); fs.existsSync(f) ? (r.setHeader('content-type', T[path.extname(f)] || ''), r.end(fs.readFileSync(f))) : (r.statusCode = 404, r.end()); }).listen(0);
  const b = await P.launch({ executablePath: process.env.CHROME, headless: true, args: ['--no-sandbox'] }), url = 'http://localhost:' + s.address().port + '/', errs = [];
  await Promise.all([['sp', 390, 844], ['pc', 1280, 800]].map(async ([n, w, h]) => {
    const c = await b.createBrowserContext(), p = await c.newPage(); p.on('pageerror', e => errs.push(n + e)); p.on('console', m => m.type() === 'error' && !/favicon|404/.test(m.text()) && errs.push(n + m.text()));
    await p.setViewport({ width: w, height: h, isMobile: n === 'sp', hasTouch: n === 'sp' }); await p.goto(url); await p.waitForSelector('.pet');
    const shot = k => p.screenshot({ path: `${process.argv[2]}/${n}_${k}.png`, fullPage: true });
    await shot('1start');
    for (let i = 0; i < 5; i++) { await new Promise(r => setTimeout(r, process.env.FAST ? 0 : 1300 + 350 * i)); await p.click('.pet'); if (i === 0) await shot('2answer'); await p.click('.go'); }
    await p.waitForSelector('.bowl'); await p.evaluate(() => document.querySelectorAll('details').forEach(d => d.open = true)); await shot('3end');
    const before = await p.$eval('#res', e => e.textContent); await p.$eval('[name=Age]', e => { e.value = 60; e.dispatchEvent(new Event('input', { bubbles: true })); });
    const after = await p.$eval('#res', e => e.textContent), over = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    await p.reload(); const kept = !!(await p.waitForSelector('.bowl', { timeout: 3000 }).catch(() => 0)); const total = await (await p.$eval('.bar', e => e.getAttribute('aria-label'))) + (await p.$eval('#stage', e => /too (quick|regular)/.test(e.textContent)) ? ' NOT COUNTED' : ' counted'); await p.click('#gift'); const gift = await p.$eval('.bar', e => e.getAttribute('aria-label')) + ' / ' + await p.$eval('#gm', e => e.textContent);
    console.log(n, { before, after, over, kept, total, gift }); await c.close();
  }));
  console.log('errors', errs); await b.close(); s.close();
})().catch(e => { console.error(e); process.exit(1); });
