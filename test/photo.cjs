// Browser photo result against Python. node test/photo.cjs <image folder> <expected.json {file: [13 facts, probability]}> <screenshot folder>
const P = require('puppeteer-core'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '../site'), T = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
const [dir, exp, out] = process.argv.slice(2), want = JSON.parse(fs.readFileSync(exp));
(async () => {
  const s = http.createServer((q, r) => { const f = path.join(root, path.normalize(q.url === '/' ? 'index.html' : q.url)); fs.existsSync(f) ? (r.setHeader('content-type', T[path.extname(f)] || ''), fs.createReadStream(f).pipe(r)) : (r.statusCode = 404, r.end()); }).listen(0);
  const b = await P.launch({ executablePath: process.env.CHROME, headless: true, args: ['--no-sandbox'] }), p = await b.newPage(), errs = [], seen = [];
  p.on('pageerror', e => errs.push('' + e)); p.on('console', m => ['error', 'warn'].includes(m.type()) && errs.push(m.text())); p.on('request', q => seen.push([q.method(), q.url()]));
  await p.setViewport({ width: 390, height: 844, isMobile: true, hasTouch: true }); await p.goto('http://localhost:' + s.address().port + '/'); await p.waitForSelector('.pet');
  const early = seen.filter(q => /vendor|photo_model/.test(q[1])).length;
  await p.evaluate(() => document.querySelectorAll('details')[0].open = true); await p.evaluate(() => { document.body.insertAdjacentHTML('beforeend', '<input type="file" id="tst">'); });
  const inp = await p.$('#tst'), d = []; let first = 0, t;
  for (const [f, [x, prob]] of Object.entries(want)) {
    await inp.uploadFile(path.join(dir, f)); t = Date.now();
    const q = await p.evaluate(async x => { const m = await import('./photo.js'), c = await import('./core.js'); return m.predictPhoto(Object.fromEntries(c.F.map((k, i) => [k, x[i]])), await m.readPhoto(document.querySelector('#tst').files[0])); }, x);
    first ||= Date.now() - t; d.push(Math.abs(q - prob));
  }
  d.sort((a, b) => a - b); console.log('photos', d.length, 'difference in points: median', (100 * d[d.length >> 1]).toFixed(1), 'max', (100 * d.at(-1)).toFixed(1), '| first ms', first, 'last ms', Date.now() - t, '| photo files loaded before use', early);
  await p.evaluate(() => document.querySelector('#tst').remove()); const ui = await p.$('#ph'), txt = s => p.$eval(s, e => e.textContent), a = await txt('#res');
  await ui.uploadFile(path.join(dir, Object.keys(want)[0])); await p.waitForFunction(() => /could not|Photo read/.test(document.querySelector('#ps').textContent), { timeout: 60000 });
  console.log({ a, b: await txt('#res'), status: await txt('#ps'), over: await p.evaluate(() => document.documentElement.scrollWidth - innerWidth) });
  await (await p.$('details')).screenshot({ path: out + '/photo_sp.png' });
  fs.writeFileSync(out + '/bad.jpg', 'not an image'); await ui.uploadFile(out + '/bad.jpg'); await p.waitForFunction(() => /could not/.test(document.querySelector('#ps').textContent)); console.log('bad file:', await txt('#res'));
  console.log('non-GET or outside requests', seen.filter(q => q[0] !== 'GET' || !/^(http:\/\/localhost|blob:|data:)/.test(q[1])), 'errors', errs); await b.close(); s.close();
})().catch(e => { console.error(e); process.exit(1); });
