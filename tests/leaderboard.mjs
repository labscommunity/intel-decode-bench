/* Rehearse the real batch format in the site's disposable PGlite test database.
 * The local test handler receives Request objects directly. Nothing calls fetch.
 * Run at the benchmark root with a trusted checkout of the site as argument. */
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readdirSync, readFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

assert.ok([3, 4].includes(process.argv.length),
          'node tests/leaderboard.mjs SITE_CHECKOUT [RESULTS_FOLDER]');
const folder = process.argv[3] || 'intelinside/results/t8';
const curves = readdirSync(folder).filter(name => name.endsWith('.json')).sort()
  .map(name => JSON.parse(readFileSync(join(folder, name), 'utf8')));
assert.ok(curves.length, 'No JSON curves');
const script = resolve(process.argv[2], 'frontend/scripts/agent-api/harness.mjs');
const {startHarness} = await import(pathToFileURL(script));
const python = process.env.PYTHON || 'python3';
const readStudy = (program, data = {}) => JSON.parse(execFileSync(
  python, ['-B', '-c', `
import json, sys
sys.path.insert(0, "scripts")
from intelinside import OUT, batch, key_for, proposal, catalog_gaps, verify_rig
data = json.load(sys.stdin)
def operation(path, body):
    return dict(path=path, body=body, tag=key_for(path, body))
` + program], {input: JSON.stringify(data), encoding: 'utf8', maxBuffer: 4 * 1024 * 1024,
               env: {PATH: process.env.PATH, PYTHONUTF8: '1'}}));

const local = await startHarness();
try {
  assert.equal(new URL(local.origin).hostname, '127.0.0.1');
  // Site migrations alone contain an older catalog. Seed the disposable database
  // from the checked-out source just as a new local site installation would.
  const seed = execFileSync(process.execPath, ['scripts/generate-catalog-seed.mjs'], {
    cwd: resolve(process.argv[2], 'frontend'), encoding: 'utf8', env: {PATH: process.env.PATH},
    maxBuffer: 4 * 1024 * 1024,
  });
  await local.db.exec(seed);
  async function call(path, token, body, tag) {
    const headers = {};
    if (token) headers.authorization = 'Bearer ' + token;
    if (body) headers['content-type'] = 'application/json';
    if (tag) headers['idempotency-key'] = tag;
    const request = new Request(local.origin + path, {
      method: body ? 'POST' : 'GET', headers, body: body ? JSON.stringify(body) : undefined,
    });
    const response = await local.handler(request);
    const json = await response.json();
    if (!response.ok) {
      throw new Error(path + ' returned ' + response.status + ' ' + JSON.stringify(json.error));
    }
    return json;
  }
  const catalog = await call('/api/v1/catalog');
  // Fixture user provided by the site's test harness. No real account or secret is used.
  const {key} = await call('/api/keys', 'alice-test-session',
    {name: 'Local decode rehearsal', scopes: ['read', 'write']});
  const submit = op => call('/api/v1' + op.path, key, op.body, op.tag);
  const proposals = readStudy(`
rigs = {}
known = [json.loads(f.read_text()) for f in (OUT/"results/t8").glob("*.json")]
assert all(curve in known for curve in data), "Unknown or modified result"
for f in sorted((OUT/"rigs").glob("*.json")):
    body = proposal(f.stem)
    assert body == json.loads(f.read_text())
    if any(curve["rig"] == body["name"] for curve in data):
        rigs[f.stem] = operation("/rigs", body)
print(json.dumps(rigs))
`, curves);
  const rigs = {};
  for (const [device, op] of Object.entries(proposals)) {
    const created = await submit(op);
    rigs[device] = await call('/api/v1/rigs/' + created.id, key);
  }
  const owned = await call('/api/v1/rigs?owner=me&limit=100', key);
  assert.equal(owned.items.length, Object.keys(proposals).length);
  const operations = readStudy(`
ops = []
for curve in data["curves"]:
    dev, = [d for d, rig in data["rigs"].items() if rig["name"] == curve["rig"]]
    rig = data["rigs"][dev]
    verify_rig(rig, dev)
    gaps = catalog_gaps(data["catalog"], dev, curve)
    assert not gaps, f"Apply the study catalog patch first. Missing {gaps}"
    ops.append(operation("/results/batch", batch(curve, rig["id"])))
print(json.dumps(ops))
`, {rigs, catalog, curves});
  const runs = new Set(), ids = new Set();
  for (const op of operations) {
    const first = await submit(op);
    assert.deepEqual(await submit(op), first, 'repeat submission returned different records');
    assert.equal(first.items.length, op.body.items.length);
    const run = first.items[0].runId;
    assert.ok(run && !runs.has(run));
    runs.add(run);
    for (const [i, result] of first.items.entries()) {
      assert.ok(result.url && result.id && !ids.has(result.id));
      ids.add(result.id);
      assert.equal(result.runId, run);
      const item = op.body.items[i];
      for (const field of ['rigId', 'componentId', 'modelId', 'runtimeId', 'quant',
                           'decodeTps', 'decodeTpsMin', 'decodeTpsMax', 'concurrency',
                           'inputTokens', 'outputTokens', 'decodeMethod', 'modelSha256']) {
        assert.equal(result[field], item[field], field);
      }
      if (item.concurrency > 1) assert.equal(result.decodeScope, 'total');
    }
  }
  const {rows: [counts]} = await local.db.query(
    'select count(*)::int as points, count(distinct run_id)::int as runs from public.results');
  assert.equal(counts.points, ids.size);
  assert.equal(counts.runs, runs.size);
  assert.equal(ids.size, operations.length * 4);
  console.log('Disposable site database verified', owned.items.length, 'rigs,', runs.size,
              'curves and', ids.size, 'points. Retrying all batches added no rows.');
} finally {
  await local.close();
}
