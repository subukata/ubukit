import assert from 'node:assert/strict';
import test from 'node:test';
import { rmcm2Assignment } from '../src/cluster.js';
import * as ub from '../src/index.js';
import { X, nearestError } from './helpers.js';

for (const [name, fit] of [
  ['kmeans', () => ub.kmeans(X, 3, { seed: 0 })],
  ['fcm', () => ub.fcm(X, 3, { seed: 0 })],
  ['fcm m=1.000001', () => ub.fcm(X, 3, { m: 1.000001, seed: 0 })],
  ['efcm', () => ub.efcm(X, 3, { seed: 0 })],
  ['rcm', () => ub.rcm(X, 3, { seed: 0 })],
  ['exrcm', () => ub.rcm(X, 3, { p: 2, beta: 0.3, seed: 0 })],
  ['rscm', () => ub.rscm(X, 3, { delta: 0.5, seed: 0 })],
  ['rmcm', () => ub.rmcm(X, 3, { delta: 0.5, seed: 0 })],
  ['rmcm2', () => ub.rmcm2(X, 3, { delta: 0.5, seed: 0 })],
]) {
  test(`${name} recovers the blobs`, () => {
    const r = fit();
    assert.equal(r.stopReason, 'tol');
    assert.ok(nearestError(r.centers) < 0.2);
    if (r.membership) {
      for (const row of ub.toRows(r.membership)) assert.ok(Math.abs(row.reduce((a, b) => a + b) - 1) < 1e-12);
    }
  });
}

test('kmeans iterates are lloyds', () => {
  // Hamerly's bounds only skip work: compare with a plain Lloyd loop.
  for (const k of [1, 2, 7, 40]) {
    const init = X.filter((_, i) => i % Math.floor(X.length / k) === 0).slice(0, k).map(r => r.map(v => v + 0.01));
    let V = init.map(r => r.slice()), labels = [], history = [];
    for (let t = 0; t < 300; t++) {
      labels = X.map(x => V.reduce((b, v, j) => (x.reduce((s, xf, f) => s + (xf - v[f]) ** 2, 0) < x.reduce((s, xf, f) => s + (xf - V[b][f]) ** 2, 0) ? j : b), 0));
      history.push(X.reduce((s, x, i) => s + x.reduce((a, xf, f) => a + (xf - V[labels[i]][f]) ** 2, 0), 0));
      const next = V.map((v, c) => {
        const members = X.filter((_, i) => labels[i] === c);
        return members.length ? v.map((_, f) => members.reduce((s, m) => s + m[f], 0) / members.length) : v;
      });
      if (next.every((v, c) => v.every((a, f) => a === V[c][f]))) break;
      V = next;
    }
    const r = ub.kmeans(X, k, { init });
    assert.deepEqual(Array.from(r.labels), labels);
    assert.equal(r.nIter, history.length);
    ub.toRows(r.centers).forEach((row, c) => row.forEach((a, f) => assert.ok(Math.abs(a - V[c][f]) < 1e-9)));
    r.history.forEach((h, t) => assert.ok(Math.abs(h - history[t]) <= 1e-9 * history[t]));
  }
});

test('default seeding rarely merges separated blobs', () => {
  // Greedy k-means++ keeps the best of 2 + ln k draws per seed (18 of 20 seeds
  // recover these blobs exactly; single draws recovered 4).
  let s = 11;
  const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  const g = () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
  const blobCenters = Array.from({ length: 10 }, () => Array.from({ length: 16 }, () => r() * 10 - 5));
  const y = Array.from({ length: 2000 }, (_, i) => i % 10);
  const data = y.map(c => blobCenters[c].map(v => v + g()));
  let perfect = 0;
  for (let seed = 0; seed < 20; seed++) perfect += ub.ari(y, ub.kmeans(data, 10, { seed }).labels) === 1;
  assert.ok(perfect >= 13, `${perfect} of 20`);
});

test('fcm with a large fuzzifier keeps moving', () => {
  const m = 1000, r = ub.fcm(X, 3, { m, seed: 0, maxIter: 1000 });
  assert.ok(r.stopReason === 'tol' && r.nIter > 1);
  // Centers are the u^m-weighted means; u^m underflows, so weigh with logarithms.
  const U = ub.toRows(r.membership), C = ub.toRows(r.centers);
  for (let c = 0; c < 3; c++) {
    const L = U.map(u => m * Math.log(u[c])), top = Math.max(...L), w = L.map(l => Math.exp(l - top));
    const total = w.reduce((a, b) => a + b);
    for (let f = 0; f < 2; f++) {
      const mean = X.reduce((s, x, i) => s + w[i] * x[f], 0) / total;
      assert.ok(Math.abs(mean - C[c][f]) < 1e-9, `${mean} vs ${C[c][f]}`);
    }
  }
});

test('history is the objective of the memberships', () => {
  // The history uses an identity that holds at the memberships of the
  // distances; one iteration from given centers checks it against the definition.
  const init = [[1, 1], [4, 1], [1, 4]];
  const D = X.map(x => init.map(v => (x[0] - v[0]) ** 2 + (x[1] - v[1]) ** 2));
  for (const [fit, options, term] of [
    [ub.rmcm2, { delta: 0.8 }, (u, d) => u * d],
    [ub.fcm, { m: 1.5 }, (u, d) => u ** 1.5 * d],
    [ub.fcm, { m: 2 }, (u, d) => u * u * d],
    [ub.fcm, { m: 3 }, (u, d) => u ** 3 * d],
    [ub.efcm, { tau: 0.7 }, (u, d) => u * d + (u > 0 ? 0.7 * u * Math.log(u) : 0)],
  ]) {
    const r = fit(X, 3, { init, maxIter: 1, ...options });
    const J = ub.toRows(r.membership).reduce((s, row, i) => s + row.reduce((t, u, c) => t + term(u, D[i][c]), 0), 0);
    assert.ok(Math.abs(r.history[0] - J) <= 1e-10 * J, `${fit.name} ${JSON.stringify(options)}: ${r.history[0]} vs ${J}`);
  }
});

test('a point on a center gets all of its membership, shared among centers on it', () => {
  const P = [[0, 0], [0, 0], [1, 1], [1, 1]];
  const U = ub.toRows(ub.fcm(P, 3, { init: [P[0], P[0], P[2]], maxIter: 1 }).membership);
  const expected = [[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1], [0, 0, 1]];
  U.forEach((row, i) => row.forEach((u, c) => assert.ok(Math.abs(u - expected[i][c]) <= 1e-300, `${i},${c}: ${u}`)));
});

test('rscm weights each represented cluster once per point', () => {
  // At 2 the neighborhood is {0, 2, 3}, split 1 to 2 between the centers.
  const points = [[0], [2], [3], [6]], options = { init: [[5], [0]], delta: 2, maxIter: 1 };
  assert.deepEqual(ub.toRows(ub.rmcm(points, 2, options).membership)[1], [1 / 3, 2 / 3]);
  const r = ub.rscm(points, 2, options);
  assert.deepEqual(ub.toRows(r.membership), [[0, 1], [0.5, 0.5], [0.5, 0.5], [1, 0]]);
  assert.deepEqual(ub.toRows(r.centers), [[4.25], [1.25]]);
  assert.deepEqual(Array.from(r.labels), [1, 0, 0, 0]);
  assert.equal(r.history.length, 0);
});

test('rmcm2 weights incoming costs by the degrees of their sources', () => {
  // The undirected graph has degrees 2, 3, 3, 2. P D would change the vote at 2.
  const r = ub.rmcm2([[0], [2], [3], [5]], 2, { init: [[0], [3]], delta: 2, maxIter: 1 });
  assert.deepEqual(ub.toRows(r.membership), [[1, 0], [2/3, 1/3], [1/3, 2/3], [0, 1]]);
  assert.deepEqual(Array.from(r.labels), [0, 0, 1, 1]);
  assert.ok(Math.abs(r.centers.data[0] - 7/6) < 1e-12 && Math.abs(r.centers.data[1] - 23/6) < 1e-12);
  assert.equal(r.history.length, 1);
  assert.ok(Math.abs(r.history[0] - 10) < 1e-12);
  assert.equal(r.stopReason, 'limit');
});

test('rmcm2 sends costs and gathers votes on directed edges', () => {
  // Self plus one nearest neighbor on [0, 1, 3, 6], centers [0, 2].
  const graph = { offsets: Int32Array.of(0, 2, 4, 6, 8), neighbors: Int32Array.of(0, 1, 1, 0, 2, 1, 3, 2) };
  const D = ub.matrix([[0, 4], [1, 1], [9, 1], [36, 16]]);
  const { U, value } = rmcm2Assignment({ graph }, D);
  assert.deepEqual(ub.toRows(U), [[0.5, 0.5], [0.5, 0.5], [0, 1], [0, 1]]);
  assert.equal(value, 20);
});

test('rmcm2 sends tied costs to the first center and retains the empty center', () => {
  const r = ub.rmcm2([[0], [2]], 2, { init: [[0], [2]], delta: 2 });
  assert.deepEqual(ub.toRows(r.membership), [[1, 0], [1, 0]]);
  assert.deepEqual(ub.toRows(r.centers), [[1], [2]]);
  assert.deepEqual(Array.from(r.history), [4, 2]);
});

test('fewer distinct points than clusters', () => {
  // k-means++ must repeat a seed; its empty cell keeps it and the centers stay on the data
  // (efcm's soft weights, e^-20 from the other point, leave them about 1e-8 away).
  const P = [...Array(6).fill([0, 0]), ...Array(4).fill([1, 1])];
  for (const k of [3, 5]) {
    for (const [name, fit] of [
      ['kmeans', () => ub.kmeans(P, k, { seed: 0 })], ['fcm', () => ub.fcm(P, k, { seed: 0 })],
      ['efcm', () => ub.efcm(P, k, { seed: 0, tau: 0.1 })], ['rcm', () => ub.rcm(P, k, { seed: 0 })],
      ['rscm', () => ub.rscm(P, k, { delta: 0.5, seed: 0 })],
      ['rmcm', () => ub.rmcm(P, k, { delta: 0.5, seed: 0 })],
      ['rmcm2', () => ub.rmcm2(P, k, { delta: 0.5, seed: 0 })],
    ]) {
      const r = fit();
      for (const c of ub.toRows(r.centers)) assert.ok(Math.min(Math.hypot(c[0], c[1]), Math.hypot(c[0] - 1, c[1] - 1)) < 1e-6, `${name} k=${k}: ${c}`);
      if (r.membership) for (const row of ub.toRows(r.membership)) assert.ok(Math.abs(row.reduce((a, b) => a + b) - 1) < 1e-12);
    }
  }
});

test('objective never increases', () => {
  for (const r of [
    ub.kmeans(X, 4, { seed: 1 }), ub.fcm(X, 4, { m: 1.7, seed: 1 }), ub.efcm(X, 4, { tau: 0.5, seed: 1 }),
    ub.rmcm2(X, 4, { delta: 0.8, seed: 1 }),
  ]) {
    for (let t = 1; t < r.history.length; t++) assert.ok(r.history[t] <= r.history[t - 1] * (1 + 1e-12));
  }
});

test('efcm reaches k-means as tau vanishes', () => {
  // Costs over tau beyond float64 (data of the largest allowed scale, or a
  // subnormal tau) give hard memberships, the limit, not NaN that stops with "tol".
  const init = [[1, 1], [4, 1], [1, 4]];
  for (const [scale, tau] of [[1, 1e-320], [1e148, 1e-12]]) {
    const Y = X.map(r => r.map(v => v * scale)), start = init.map(r => r.map(v => v * scale));
    const r = ub.efcm(Y, 3, { tau, init: start }), hard = ub.kmeans(Y, 3, { init: start });
    assert.ok(r.membership.data.every(u => u === 0 || u === 1) && r.history.every(Number.isFinite), `scale ${scale}`);
    r.centers.data.forEach((c, i) => assert.ok(Math.abs(c - hard.centers.data[i]) <= 1e-12 * Math.abs(hard.centers.data[i]), `scale ${scale}`));
  }
});

test('rcm with a p whose reciprocal overflows gives what Python does', () => {
  // (1 + 0)^(1/p) is 1, but 1 ** Infinity is NaN in JavaScript: the memberships
  // were NaN and the run reported 'tol'. The fixtures hold Python's values too.
  const r = ub.rcm([[0], [1], [2]], 2, { init: [[0], [2]], p: 1e-320 });
  assert.deepEqual(Array.from(r.membership.data), [1, 0, 0.5, 0.5, 0, 1]);
});
