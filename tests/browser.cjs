/* Optional Playwright check of both standalone calculators, with networking disabled.
 * Run at the project root. No credentials or running HTTP server are required. */
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {readFileSync} = require('node:fs');
const {resolve} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

const python = process.env.PYTHON || 'python3';
const inputs = JSON.parse(execFileSync(python, ['-c', `
import csv, json
with open("derived/capacity.csv", encoding="utf-8") as f:
    print(json.dumps([
        dict(device=r["device"], gpu=r["reference_run"].split("-")[0],
             model=r["key"], streams=int(r["streams"]), rate=float(r["pc_tps"]),
             target=float(r["reference_tps"]), replicas=int(r["replicas"]),
             fixed=float(r["fixed_demand_tps"]), reached=bool(r["fixed_demand_pcs"]))
        for r in csv.DictReader(f)
    ]))
`], {encoding: 'utf8'}));
const paired = JSON.parse(execFileSync(python, ['-c', `
import csv, json
with open("derived/paired.csv", encoding="utf-8") as f:
    print(json.dumps([dict(model=r["key"], streams=int(r["per_pc"]),
                           total=int(r["total_concurrency"]), rate=float(r["paired_tps"]),
                           summed=float(r["projected"]), ratio=float(r["ratio"]))
                      for r in csv.DictReader(f)]))
`], {encoding: 'utf8'}));
const memory = JSON.parse(execFileSync(python, ['-c', `
import csv, json
with open("derived/memory-control.csv", encoding="utf-8") as f:
    print(json.dumps([dict(c=int(r["concurrency"]), old=float(r["tps_57"]),
                           current=float(r["tps_85"]), ratio=float(r["speedup"]))
                      for r in csv.DictReader(f) if r["key"]=="qwen35"]))
`], {encoding: 'utf8'}));
const slug = JSON.parse(readFileSync('intelinside/website.json', 'utf8')).directory;
const siteMember = 'frontend/public/docs/' + slug + '/index.html';
const publicPage = execFileSync(python, ['-c', `
import sys, zipfile
with zipfile.ZipFile("intelinside/website.zip") as archive:
    sys.stdout.buffer.write(archive.read(sys.argv[1]))
`, siteMember], {encoding: 'utf8', maxBuffer: 4 * 1024 * 1024});

// No importing the calculator's data or helpers. Interact with the rendered DOM.
function verifyMatrix({points, paired, memory, preview}) {
  const byId = id => document.getElementById(id);
  function same(actual, expected, field) {
    if (actual !== expected) throw new Error(field + ': ' + actual + ' vs ' + expected);
  }
  function set(id, value, event = 'input') {
    const box = byId(id);
    box.value = value;
    box.dispatchEvent(new Event(event, {bubbles: true}));
    if (event === 'change') same(box.value, value, id);
  }
  const names = {
    alpha: {label: 'Panther Lake 1', title: 'Panther Lake Machine 1 (PTL 1)', os: 'Ubuntu'},
    beta: {label: 'Panther Lake 2', title: 'Panther Lake Machine 2 (PTL 2)', os: 'Windows 11'},
    lunar: {label: 'Lunar Lake', title: 'Lunar Lake', os: 'Windows 11'},
  };
  const cash = n => '$' + n.toLocaleString('en-US');
  same(byId('pcPrice').value, '1700', 'unit budget');
  same(byId('gpuPrice').value, '25000', 'reference budget');
  same(byId('baseDelta').textContent, '$8,000 less (32%)', 'headline savings');
  same(byId('costTop').textContent.includes('$17,000 at $1,700 per PC'), true, 'above the fold');
  same(byId('sensitivityDelta').textContent, '$6,300 less (25.2%)', '90% retention');
  same(byId('loadCost').textContent.includes('$30,600 ($5,600 more)'), true, '64-stream crossover');
  same(byId('shardRows').children.length, 7, 'lab models');
  same(byId('historicalRows').children.length, 7, 'other studies');
  const lab = [...byId('shardRows').children];
  same(lab.at(-1).cells[1].textContent, 'Doesn’t fit', '70B size check');
  same(lab.at(-1).cells[3].textContent, '40/40', '70B split');
  same(byId('shardChoice').options.length,9,'model placements');
  same(byId('splitSummary').textContent.includes('20.94 tok/s'),true,'split headline');
  same(byId('splitSummary').textContent.includes('197.89 tok/s'),true,'independent copies');
  set('shardChoice','llama70','change');
  same(byId('splitSummary').textContent.includes('37.7 GB'),true,'70B placement');
  same(byId('splitSummary').textContent.includes(lab.at(-1).cells[4].textContent+' tok/s'),true,'70B rate');
  same(byId('model').value,'qwen30','no H100 rate invented');
  set('shardChoice','qwen122','change');
  same(byId('splitSummary').textContent.includes('10.54 tok/s'),true,'122B choice');
  set('shardChoice','inkling975','change');
  same(byId('splitSummary').textContent.includes('60.29 tok/s'),true,'975B choice');
  byId('costRows').children[2].querySelector('button').click();
  same(byId('model').value,'oss20','cost table model selector');
  same(byId('costTop').textContent.includes('$15,800 more'),true,'premium label');
  set('model','qwen30','change');
  same(byId('shardChoice').value,'qwen30','reset placement selection');
  const ecg = [...byId('historicalRows').children].find(r => r.cells[0].textContent.includes('122B'));
  same(ecg.cells[4].textContent, '10.54', '122B rate');
  same(ecg.cells[5].textContent, '$5,100', 'three-PC price');
  const cost64=()=>byId('historicalRows').lastElementChild.cells[5].textContent;
  same(cost64(), '$25,300', 'separate 64 GB budget');
  set('largePrice',2500);
  same(cost64(), '$27,500', '64 GB quote');
  same(byId('baseDelta').textContent.includes('$8,000'),true,'64 GB quote leaves 32 GB prices unchanged');
  set('largePrice',-3);
  same(cost64(), '—', 'invalid price hidden');
  same(byId('largeError').hidden, false,'invalid 64 GB quote');
  set('largePrice',2300);
  set('shardChoice','qwen14','change');
  same(byId('splitSummary').textContent.includes('chat template'),true,'chat control');
  set('shardChoice','qwen30','change');
  set('pcPrice',2500);
  same(byId('baseDelta').textContent, 'Same cost', 'purchase parity');
  same(byId('shardRows').lastElementChild.cells[6].textContent, '$5,000', 'two-PC override');
  set('gpuPrice',20000);
  same(byId('baseDelta').textContent, '$5,000 more (25%)', 'premium');
  set('pcPrice',0);
  same(byId('baseDelta').textContent, '$20,000 less (100%)', 'owned PC scenario');
  for (const [id, bad] of [['pcPrice',-1],['pcPrice',''],['pcPrice',1.5],['gpuPrice',0],['gpuPrice','']]) {
    byId('resetPrices').click();
    set(id,bad);
    same(byId('priceError').hidden, false, 'invalid price alert');
    same(byId('priceResults').hidden, true, 'hide invalid estimate');
    same(byId('costTop').hidden, true, 'hide invalid headline');
    same(byId('costRows').children.length, 0, 'clear invalid costs');
    same(byId('baseDelta').textContent, '', 'clear invalid result');
  }
  byId('resetPrices').click();
  same(byId('pairLabel').textContent, 'Panther Lake 1 (Ubuntu) + Panther Lake 2 (Windows 11)', 'paired names');
  same(byId('memoryTitle').textContent, 'Qwen3.6 35B on Panther Lake 2 · Windows 11', 'retest machine');
  same(byId('wideRate').textContent, 'Panther Lake 1 tok/s', 'high load machine');
  same(/\b(Alpha|Beta|PC A|PC B)\b/.test(document.body.innerText), false, 'old label');
  const panels = [...byId('memBars').children];
  same(panels.length, memory.length, 'Windows memory comparison count');
  same(byId('memoryCheck').hidden, false, 'Windows chart');
  for (const [index, m] of memory.entries()) {
    const panel = panels[index];
    same(panel.querySelector('strong').textContent, m.ratio.toFixed(2) + '× faster', 'speedup');
    const marks = [...panel.querySelectorAll('.memLine')];
    same(marks[0].lastElementChild.textContent, m.old.toFixed(2), 'original rate');
    same(marks[1].lastElementChild.textContent, m.current.toFixed(2), 'new rate');
  }
  const rows = [...byId('pairRows').children];
  same(rows.length, paired.length, 'number of measured two-PC points');
  for (const [i, p] of paired.entries()) {
    const actual = [...rows[i].cells].map(c => c.textContent);
    const label = [...byId('model').options].find(o => o.value === p.model).textContent;
    const expected = [label, String(p.streams), String(p.total), p.rate.toFixed(2),
                      p.summed.toFixed(2), (100 * p.ratio).toFixed(2) + '%'];
    same(JSON.stringify(actual), JSON.stringify(expected), 'measured pair');
  }
  let checks = 0;
  for (const p of points) {
    const aliases = {alpha: 'panther-lake-1', beta: 'panther-lake-2'};
    const device = preview ? (aliases[p.device] || p.device) : p.device;
    set('model', p.model, 'change');
    set('pc', device, 'change');
    document.querySelector('input[name="load"][value="' + p.streams + '"]').click();
    set('reference', p.gpu, 'change');
    const {label, title, os} = names[p.device];
    same(byId('pc').selectedOptions[0].textContent, label + ' · ' + os, 'name and OS');
    same(byId('machine').textContent, title, 'machine name and abbreviation');
    same(byId('scenario').textContent.replace(/\s+/g, ' ').includes(label), true, 'estimate');
    const wideOption = [...byId('widePc').options].find(o => o.value === device);
    same(wideOption.textContent, label + ' · ' + os, 'higher load selector');
    same(byId('board').value, p.gpu, 'board');
    same(byId('estimate').textContent,
         p.replicas.toLocaleString() + (p.replicas === 1 ? ' PC' : ' PCs'), 'PC count');
    same(byId('rate').textContent, p.rate.toFixed(2), 'PC rate');
    same(byId('target').value, p.target.toFixed(2), 'GPU rate');
    const priced = p.device !== 'lunar' && p.gpu === 'h100';
    same(byId('priceResults').hidden, !priced, 'H100 on Panther Lake only');
    same(byId('costTop').hidden, !priced, 'headline applicability');
    if (priced) {
      const cost = byId('costRows').querySelector('tr.pick');
      same(cost.cells[1].textContent, String(p.replicas), 'cost count');
      same(cost.cells[2].textContent, String(p.streams*p.replicas), 'cost requests');
      same(cost.cells[3].textContent, cash(1700*p.replicas), 'fleet price');
      const saving = 25000-1700*p.replicas;
      same(cost.cells[4].textContent, cash(Math.abs(saving))+(saving<0?' more':' less'), 'savings');
    }
    if (p.model === 'qwen35' && p.device === 'beta') {
      const m = memory.find(row => row.c === p.streams);
      same(byId('detail').textContent.includes(m.old.toFixed(2) + ' tok/s at 57%'), true, '35B baseline');
    }
    const together = paired.find(r => r.model === p.model && r.streams === p.streams);
    const showPair = Boolean(together) && ['alpha', 'beta'].includes(p.device);
    same(byId('measuredPair').hidden, !showPair, 'paired systems');
    if (showPair) {
      const label = byId('measuredPair').textContent;
      same(label.includes(together.rate.toFixed(2) + ' tok/s'), true, 'measured pair rate');
      same(label.includes(together.total + ' total requests'), true, 'pair request count');
    }
    const row = [...byId('sizing').children].find(r =>
      r.dataset.k === p.model && r.dataset.d === device);
    same(row.cells[1].textContent, label, 'machine in grid');
    same(row.children[3 + Math.log2(p.streams)].textContent, String(p.replicas), 'grid');
    if (p.streams > 1) {
      const fixed = byId('fixed').textContent;
      same(fixed.includes(p.fixed.toFixed(2) + ' tok/s'), true, 'fixed rate');
      same(fixed.includes('Target out of reach'), !p.reached, 'fixed reachability');
    }
    for (const step of [1, 60, 90, 100]) {
      set('efficiency', step);
      const count = Math.ceil(p.target / (p.rate * (step / 100)));
      same(byId('whatif').textContent.startsWith(count.toLocaleString() + ' PC'), true, 'scenario');
      same(byId('kept').textContent, step + '%', 'percentage');
      if (priced) {
        same(byId('sensitivityDetail').textContent.startsWith(count + ' PCs for ' + cash(count*1700)), true, 'retained cost');
      }
      checks++;
    }
  }
  set('reference', 'manual', 'change');
  same(byId('priceResults').hidden, true, 'unpriced manual target');
  for (const v of ['', '0', '-1', '100000001']) {
    set('target', v);
    same(byId('estimate').textContent, '—', 'invalid target');
    same(byId('assumption').hidden, true, 'scenario visibility');
  }
  set('target', '1');
  same(byId('estimate').textContent, '1 PC', 'small target');
  set('model', 'qwen30', 'change');
  set('pc', preview ? 'panther-lake-1' : 'alpha', 'change');
  document.querySelector('input[name="load"][value="8"]').click();
  set('reference','h100','change');
  return {count: points.length, checks};
}

async function main() {
  const options = {headless: true};
  if (process.env.CHROME) options.executablePath = process.env.CHROME;
  const browser = await chromium.launch(options);
  try {
    for (const preview of [false, true]) {
      const page = await browser.newPage({offline: true, viewport: {width: 1230, height: 940}});
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      page.on('request', request => {
        if (!request.url().startsWith('file:')) errors.push('unexpected network request');
      });
      if (preview) await page.setContent(publicPage);
      else await page.goto(pathToFileURL(resolve('report/capacity.html')).href);
      const result = await page.evaluate(verifyMatrix, {points: inputs, paired, memory, preview});
      for (const width of [1200, 390, 320]) {
        await page.setViewportSize({width, height: 900});
        assert.ok(await page.evaluate(() =>
          document.documentElement.clientWidth === document.documentElement.scrollWidth));
      }
      assert.deepEqual(errors, []);
      console.log(preview ? 'Preview' : 'Private', result.count,
                  'comparisons and', result.checks, 'scenarios passed.');
      await page.close();
    }
  } finally {
    await browser.close();
  }
}
main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
