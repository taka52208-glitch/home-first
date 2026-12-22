// NODE_PATH=$(npm root -g) CHROME=... node cover.cjs out.png   Cover image, 1120x560 at 2x, drawn with the site's own art.
const P = require('puppeteer-core'), http = require('http'), fs = require('fs'), path = require('path');
const html = `<!DOCTYPE html><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;width:1120px;height:560px;background:#1f6f5c;color:#fff6e6;font-family:system-ui,"Segoe UI",sans-serif;display:grid;grid-template-columns:500px 1fr;gap:40px;padding:0 60px;align-items:center;overflow:hidden}
h1{font-size:74px;line-height:1;margin:0;font-weight:800;white-space:nowrap}p{font-size:33px;line-height:1.35;margin:26px 0 0}
#c{display:flex;gap:22px}.k{flex:1;background:#fff;color:#2b2320;border-radius:24px;padding:22px 20px;border:6px solid #e7d5b8}.k.w{border-color:#f6b73c}.k svg{width:100%;height:170px;display:block}.k b{display:block;font-size:30px;margin-top:10px}.k span{display:block;font-size:24px}.k strong{display:block;font-size:58px;line-height:1.1;margin-top:10px}
</style><div><h1>Home First</h1><p>Guess who finds a home sooner. A sponsor feeds the pet that waits the longest.</p></div><div id="c"></div>
<script type="module">import {daily,predict,art,ageText} from './core.js';const q=daily(20261223)[0].slice(0,2),v=q.map(predict);
document.querySelector('#c').innerHTML=q.map((p,i)=>'<div class="k '+(v[i]===Math.max(...v)?'w':'')+'">'+art(p)+'<b>'+(p.name||p.Name||'')+'</b><span>'+ageText(p.Age)+' old</span><strong>'+Math.round(v[i]*100)+'%</strong><span>in 30 days</span></div>').join('');document.body.dataset.ok=1</script>`;
(async () => {
  const s = http.createServer((q, r) => { const n = path.basename(q.url); if (q.url === '/') { r.setHeader('content-type', 'text/html'); return r.end(html); } const f = path.join(__dirname, '../site', n); if (!fs.existsSync(f)) { r.statusCode = 404; return r.end(); } r.setHeader('content-type', 'text/javascript'); r.end(fs.readFileSync(f)); }).listen(0);
  const b = await P.launch({ executablePath: process.env.CHROME, headless: true, args: ['--no-sandbox'] }), p = await b.newPage(); p.on('pageerror', e => console.log('ERR', '' + e));
  await p.setViewport({ width: 1120, height: 560, deviceScaleFactor: 2 }); await p.goto(`http://localhost:${s.address().port}/`); await p.waitForSelector('body[data-ok]', { timeout: 8000 });
  await p.screenshot({ path: process.argv[2] }); await b.close(); s.close();
})().catch(e => { console.error(e); process.exit(1); });
