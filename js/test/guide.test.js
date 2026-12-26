import assert from 'node:assert/strict';
import test from 'node:test';
import * as ub from '../src/index.js';
import { count, extent, field, fit, frame, limit, methods, sample, shares, votes } from '../../docs/guide/experiment.mjs';
import { example } from '../../docs/guide/reading.mjs';

test('the guide lists rough methods in publication order', () => {
  const order = ['rcm', 'rscm', 'rmcm', 'rmcm2'];
  assert.deepEqual(methods.map(m => m.id).filter(id => order.includes(id)), order);
  for (const group of [ub.steps, ub.apply, ub.steps.apply]) {
    assert.deepEqual(Object.keys(group).filter(id => order.includes(id)), order);
  }
});

test('the guide uses reproducible data within its visible bounds', () => {
  for (const name of ['blobs', 'moons', 'rings', 'streaks']) {
    const points = sample(name, 12);
    assert.equal(points.length, count);
    assert.deepEqual(points, sample(name, 12));
    assert.notDeepEqual(points, sample(name, 13));
    assert.ok(points.every(p => p.every((x, d) => Math.abs(x) < extent[d])));
  }
});

test('the single-point illustration uses the advertised memberships', () => {
  assert.deepEqual(votes(1), [1, 0.8, 1]);
  assert.deepEqual(votes(1.5), [1, 0.5, 0.5]);
  assert.deepEqual(votes(2), [0, 0.2, 0]);
});

test('guide frames follow the fitting API and score the updated centers', () => {
  const points = sample('blobs', 12).slice(0, 80);
  for (const { id, map, params } of methods) {
    const run = fit(points, 4, id, params);
    const last = frame(run, limit);
    assert.deepEqual(last.centers, ub[id](points, map ? [4, 4] : 4, run.options).centers, id);
    assert.equal(last.nIter, run.frames.length);
    for (const r of run.frames) {
      const C = ub.toRows(r.centers);
      const distances = points.map(([x, y]) => Math.min(...C.map(([u, v]) => (x - u) ** 2 + (y - v) ** 2)));
      assert.ok(Math.abs(r.mse - distances.reduce((a, b) => a + b) / points.length) < 1e-12, id);
      assert.ok(Math.abs(shares(r, 0).reduce((a, b) => a + b) - 1) < 1e-12, id);
    }
    const first = frame(run, 1);
    const background = field(run, first, points);
    if (['fcm', 'efcm', 'rcm'].includes(id)) assert.deepEqual(background.membership, first.membership);
    else assert.equal(background, null);
  }
});

test('switching STVQ coordinates preserves the fit and updates every frame and example', () => {
  const points = sample('blobs', 12).slice(0, 80);
  const params = { sigma: 0.65, lam: 0.45, continuous: false };
  const run = fit(points, 4, 'stvq', params);
  const memberships = run.frames.map(r => r.membership);
  for (const enabled of [false, true, false]) {
    run.setContinuous(enabled);
    assert.equal(run.options.continuous, enabled);
    assert.ok(example([run], 4, false).includes('continuous: ' + enabled));
    const expected = [...ub.steps.stvq(points, [4, 4], run.options)];
    assert.equal(run.frames.length, expected.length);
    run.frames.forEach((r, i) => {
      assert.equal(r.membership, memberships[i]);
      assert.deepEqual(r.embedding, expected[i].result().embedding);
    });
  }
});

test('code examples use the selected options and language', () => {
  const points = sample('rings', 12).slice(0, 40);
  const run = fit(points, 3, 'fcm', { m: 1.75 });
  assert.match(example([run], 3, true), /ub\.fcm\(data\["X"\], 3, init=data\["init"\], m=1.75, max_iter=20\)/);
  assert.match(example([run], 3, false), /m: 1.75, maxIter: 20/);
  const map = fit(points, 3, 'batchSom', { sigma: 1.1 });
  assert.match(example([map], 3, true), /ub\.batch_som\(data\["X"\], \[3, 3\], sigma=1.1, epochs=20\)/);
});
