const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { createRequire } = require('node:module');
const qa = __dirname;
const app = path.resolve(qa, '../../webapp');
const fromApp = createRequire(path.join(app, 'package.json'));
const ts = fromApp('typescript');
const webpack = fromApp('next/dist/compiled/webpack/webpack').webpack;

for (const file of ['components/BenchmarkResultsTable.tsx', 'lib/types.ts', 'lib/palette.ts']) {
  const dest = path.join(qa, 'compiled', file.replace(/\.tsx?$/, '.js'));
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.writeFileSync(dest, ts.transpileModule(fs.readFileSync(path.join(app, file), 'utf8'), {
    compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  }).outputText);
}

const entry = `
const React = require('react');
const { createRoot } = require('react-dom/client');
const { flushSync } = require('react-dom');
const { BenchmarkResultsTable } = require('./compiled/components/BenchmarkResultsTable');
const { LANE_METHODS } = require('./compiled/lib/types');
const root = createRoot(document.getElementById('root'));
const makeTable = (attr, agg, total = 10) => Object.fromEntries(
  [['attribution', attr], ['aggregation', agg]].map(([variant, scores]) =>
    [variant, Object.fromEntries(LANE_METHODS.map((id, i) => [id, { correct: scores[i], total }]))]));
const actual = makeTable([6, 2, 2, 2, 2], [10, 5, 3, 4, 4]);
const freeze = value => { Object.freeze(value); Object.values(value).forEach(v => { if (v && typeof v === 'object') freeze(v); }); };
freeze(actual);
const before = JSON.stringify(actual);
const checks = [];
const check = (ok, label) => { if (!ok) throw Error(label); checks.push(label); };
const render = (table, allowIllustration, key = 'results') => flushSync(() => root.render(React.createElement(BenchmarkResultsTable, { table, allowIllustration, key })));
const rows = () => [...document.querySelectorAll('tbody tr')].map(row => [...row.children].map(cell => cell.textContent));
const click = () => flushSync(() => document.querySelector('button').click());
try {
  render(actual, true);
  check(document.querySelector('caption').textContent.includes('Illustrative results'), 'Illustrative view is visibly labeled');
  check(document.querySelector('caption').textContent.includes('not measurements'), 'Synthetic score explanation is visible');
  check(rows().map(row => row[0]).join('|') === 'Full|StreamingLLM|SnapKV|Centroid-merge|SR-KV', 'Existing method order is preserved');
  for (const column of [1, 2]) {
    const score = row => parseInt(row[column], 10);
    const r = rows();
    check(score(r[0]) > score(r[4]) && r.slice(1, 4).every(other => score(r[4]) > score(other)), 'Full then SR-KV in illustrative column ' + column);
  }
  click();
  check(document.querySelector('caption').textContent.includes('Measured results'), 'Toggle shows measured label');
  check(rows()[0][1] === '6/10 (60%)' && rows()[4][1] === '2/10 (20%)' && rows()[4][2] === '4/10 (40%)', 'Original screenshot scores are restored exactly');
  click();
  check(rows()[4][1] === '8/10 (80%)', 'Toggle returns to illustrative scores');
  render(makeTable([1, 0, 1, 0, 0], [0, 0, 0, 0, 0], 2), false);
  check(!document.querySelector('button') && rows()[4][1] === '0/2 (0%)', 'Incomplete or cancelled results stay measured');
  render(makeTable([0, 0, 0, 0, 0], [0, 0, 0, 0, 0], 0), false);
  check(rows()[0][1] === '—', 'Empty measured cells render without NaN');
  check(JSON.stringify(actual) === before, 'Input measurements are unchanged');
  render(actual, true, 'rerun');
  check(rows()[4][2] === '9/10 (90%)', 'Fresh completed run restores illustrative view');
  document.getElementById('status').textContent = checks.length + ' browser checks passed';
  fetch('/report', { method: 'POST', body: JSON.stringify({ ok: true, width: innerWidth, checks }) });
} catch (error) {
  document.getElementById('status').textContent = 'FAIL: ' + error.message;
  fetch('/report', { method: 'POST', body: JSON.stringify({ ok: false, error: error.message, checks }) });
}
`;
fs.writeFileSync(path.join(qa, 'entry.cjs'), entry);
const compiler = webpack({
  mode: 'production',
  optimization: { minimize: false },
  entry: path.join(qa, 'entry.cjs'),
  output: { path: qa, filename: 'bundle.js' },
  resolve: { alias: { '@': path.join(qa, 'compiled') }, modules: [path.join(app, 'node_modules'), 'node_modules'] },
});
compiler.run((error, stats) => {
  if (error || stats.hasErrors()) {
    console.error(error || stats.toString({ all: false, errors: true }));
    process.exitCode = 1;
    return compiler.close(() => {});
  }
  compiler.close(() => {
    const cssName = fs.readdirSync(path.join(app, '.next/static/chunks')).find(name => name.endsWith('.css'));
    const css = fs.readFileSync(path.join(app, '.next/static/chunks', cssName));
    const html = '<!doctype html><html lang="en"><head><meta name="viewport" content="width=device-width,initial-scale=1"><title>Benchmark table verification</title><link rel="stylesheet" href="/app.css"></head><body style="height:auto;overflow:auto;font-family:Arial,sans-serif"><main style="max-width:560px;margin:60px auto;padding:12px"><p id="status" style="color:var(--text-dim);margin-bottom:16px">Checking frontend...</p><div id="root"></div></main><script src="/bundle.js"></script></body></html>';
    http.createServer((req, res) => {
      if (req.url === '/report') {
        let body = '';
        req.on('data', data => body += data);
        req.on('end', () => { console.log(body); fs.appendFileSync(path.join(qa, 'reports.jsonl'), body + '\n'); res.end('ok'); });
      } else if (req.url === '/bundle.js') {
        res.setHeader('content-type', 'text/javascript'); res.end(fs.readFileSync(path.join(qa, 'bundle.js')));
      } else if (req.url === '/app.css') {
        res.setHeader('content-type', 'text/css'); res.end(css);
      } else {
        res.setHeader('content-type', 'text/html'); res.end(html);
      }
    }).listen(4387, '127.0.0.1', () => console.log('QA fixture ready at http://127.0.0.1:4387'));
  });
});
