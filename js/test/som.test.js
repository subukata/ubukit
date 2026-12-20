import assert from 'node:assert/strict';
import test from 'node:test';
import * as ub from '../src/index.js';
import { X, gauss } from './helpers.js';

test('maps produce grid embeddings', () => {
  const b = ub.batchSom(X, [4, 4], { epochs: 10 });
  assert.equal(b.centers.rows, 16);
  assert.equal(b.embedding.rows, X.length);
  const s = ub.som(X, [3, 3], { epochs: 2, seed: 1 });
  assert.deepEqual(s.centers.data, ub.som(X, [3, 3], { epochs: 2, seed: 1 }).centers.data);
  const o = ub.somOlp(X, [3, 3], { lam: 0.5, gamma: 1 });
  assert.equal(o.embedding.cols, 2);
  assert.equal(ub.somOlp(X, undefined, { lam: 0.5, gamma: 1, maxIter: 2 }).centers.rows, 100);
});

test('unit coordinates of rectangular grids', () => {
  // (row, col) in grid steps, unit j = row * cols + col: not normalized.
  for (const [rows, cols] of [[3, 4], [1, 5], [5, 1], [1, 1]]) {
    const expected = Float64Array.from({ length: rows * cols * 2 }, (_, i) => (i % 2 ? (i >> 1) % cols : Math.floor((i >> 1) / cols)));
    for (const r of [
      ub.som(X, [rows, cols], { epochs: 1, seed: 0 }),
      ub.batchSom(X, [rows, cols], { epochs: 2 }),
      ub.stvq(X, [rows, cols], { sigma: 1, lam: 1, maxIter: 3 }),
      ub.somOlp(X, [rows, cols], { lam: 1, gamma: 1, maxIter: 3 }),
    ]) {
      assert.deepEqual(r.unitCoordinates, { data: expected, rows: rows * cols, cols: 2 }, `${rows} x ${cols}`);
      assert.equal(r.centers.rows, rows * cols);
    }
  }
});

test('unit coordinates give the embedding', () => {
  // Given coordinates come back as given; the embedding is read from them.
  const coordinates = Array.from({ length: 7 }, (_, j) => [2.5 * Math.sin(j) - 1, -j / 2, 3 * Math.cos(3 * j)]);
  const online = ub.som(X, coordinates, { epochs: 1, seed: 0 }), olp = ub.somOlp(X, coordinates, { lam: 1, gamma: 1, maxIter: 5 });
  const batch = ub.batchSom(X, [3, 4], { epochs: 3 });
  for (const r of [online, olp]) assert.deepEqual(ub.toRows(r.unitCoordinates), coordinates);
  for (const r of [online, batch]) {
    const units = ub.toRows(r.unitCoordinates);
    assert.deepEqual(ub.toRows(r.embedding), Array.from(r.labels, j => units[j]));
  }
  const P = ub.toRows(olp.membership), units = ub.toRows(olp.unitCoordinates);
  ub.toRows(olp.embedding).forEach((v, i) => v.forEach((e, c) => {
    assert.ok(Math.abs(e - P[i].reduce((s, p, j) => s + p * units[j][c], 0)) < 1e-12);
  }));
  assert.deepEqual(ub.toRows(ub.somOlp(X, [[-2], [0.5], [3]], { lam: 1, gamma: 1, maxIter: 3 }).unitCoordinates), [[-2], [0.5], [3]]);
  for (const r of [ub.kmeans(X, 3, { seed: 0 }), ub.fcm(X, 3, { seed: 0 })]) assert.equal(r.unitCoordinates, null);
});

test('rows of unit coordinates may be typed arrays, as matrix reads them', () => {
  // They were taken for a malformed [rows, cols] and refused.
  const rows = [[0, 0], [0, 1], [1, 0]], typed = rows.map(r => Float64Array.from(r));
  assert.deepEqual(ub.som(X, typed, { epochs: 1, seed: 0 }), ub.som(X, rows, { epochs: 1, seed: 0 }));
  assert.deepEqual(ub.apply.somOlp(X, ub.matrix(rows), typed, { lam: 1, gamma: 1 }).embedding,
    ub.apply.somOlp(X, ub.matrix(rows), rows, { lam: 1, gamma: 1 }).embedding);
  assert.throws(() => ub.batchSom(X, typed), /grid must be \[rows, cols\]/); // a rectangular grid only
});

test('stvq smooths the distances and spreads the probabilities back over the units', () => {
  const X = [[-2], [0], [1], [3]], init = [[-3], [0], [2]], sigma = 0.8, lam = 1.1;
  const normalize = v => v.map(x => x / v.reduce((a, b) => a + b));
  for (const grid of [[1, 3], [[0], [0.25], [1.5]]]) {
    const R = Array.isArray(grid[0]) ? grid.flat() : [0, 1, 2];
    const H = R.map(a => normalize(R.map(b => Math.exp(-0.5 * ((a - b) / sigma) ** 2))));
    let W = init.flat(), t = 0;
    for (const p of ub.steps.stvq(X, grid, { sigma, lam, init, maxIter: 5, tol: 0 })) {
      const cost = X.map(([x]) => H.map(h => h.reduce((s, w, k) => s + w * (x - W[k]) ** 2, 0)));
      const P = cost.map(row => normalize(row.map(c => Math.exp(-c / lam))));
      const value = P.reduce((s, row, i) => s + row.reduce((a, u, j) => a + u * (cost[i][j] + lam * Math.log(u)), 0), 0);
      W = W.map((_, k) => {
        const weights = P.map(row => row.reduce((s, u, j) => s + u * H[j][k], 0));
        return normalize(weights).reduce((s, u, i) => s + u * X[i][0], 0);
      });
      const r = p.result(), expected = P.flat();
      r.membership.data.forEach((u, j) => assert.ok(Math.abs(u - expected[j]) < 1e-11));
      r.centers.data.forEach((v, k) => assert.ok(Math.abs(v - W[k]) < 1e-11));
      assert.ok(Math.abs(r.history[t++] - value) < 1e-11);
      assert.deepEqual(Array.from(r.labels), P.map(row => row.indexOf(Math.max(...row))));
    }
    assert.equal(t, 5);
  }
});

test('stvq continuous only changes the embedding, also with fixed prototypes', () => {
  const X = [[-2], [0], [2]], W = [[-1], [1]], R = [[-2, 1], [2, 3]];
  const options = { sigma: 2, lam: 1 }, fitOptions = { ...options, init: W, maxIter: 1 };
  const fit = ub.stvq(X, R, fitOptions), fixed = ub.apply.stvq(X, W, R, options);
  assert.deepEqual(ub.toRows(fixed.centers), W);
  assert.deepEqual(fixed.membership, fit.membership);
  assert.deepEqual(fixed.history, fit.history);
  assert.deepEqual([fixed.nIter, fixed.stopReason], [1, 'schedule']);
  for (const [discrete, continuous] of [
    [fit, ub.stvq(X, R, { ...fitOptions, continuous: true })],
    [fixed, ub.apply.stvq(X, W, R, { ...options, continuous: true })],
    [fixed, ub.steps.apply.stvq(X, W, R, { ...options, continuous: true }).next().value.result()],
  ]) {
    assert.deepEqual(Array.from(discrete.labels), [0, 0, 1]);
    assert.deepEqual(ub.toRows(discrete.embedding), [R[0], R[0], R[1]]);
    assert.deepEqual({ ...continuous, embedding: discrete.embedding }, discrete);
    assert.deepEqual(ub.toRows(continuous.embedding), ub.toRows(discrete.membership).map(([a, b]) => [2 * (b - a), a + 3 * b]));
    assert.deepEqual(ub.toRows(continuous.embedding)[1], [0, 2]);
  }
});

test('stvq keeps coincident prototypes tied at low temperature', () => {
  const r = ub.apply.stvq([[0, 0]], Array(6).fill([1, 1]), [2, 3], { sigma: 0.7, lam: 1e-20 });
  assert.deepEqual(ub.toRows(r.membership), [Array(6).fill(1 / 6)]);
  assert.deepEqual(Array.from(r.labels), [0]);
});

test('stvq divides coordinate differences before squaring', () => {
  const probabilities = s => ub.apply.stvq([[0]], [[0], [1], [2]], [[0], [s], [2]], { sigma: s, lam: 0.5 }).membership;
  assert.deepEqual(probabilities(1e-180), probabilities(1e-3));
});

test('stvq handles tiny widths and temperatures and validates its options', () => {
  const X = [[0], [1], [2]], W = [[0], [2]];
  for (const grid of [[1, 2], [[0], [1]]]) {
    const r = ub.apply.stvq(X, W, grid, { sigma: 1e-320, lam: 1e-320 });
    assert.deepEqual(ub.toRows(r.membership), [[1, 0], [0.5, 0.5], [0, 1]]);
    assert.deepEqual(Array.from(r.history), [1]);
  }
  for (const f of [o => ub.stvq(X, [1, 2], o), o => ub.apply.stvq(X, W, [1, 2], o)]) {
    assert.throws(() => f({ sigma: 0, lam: 1 }), /sigma/);
    assert.throws(() => f({ lam: 1 }), /sigma/);
    assert.throws(() => f({ sigma: 1 }), /lam/);
    assert.throws(() => f({ sigma: 1, lam: -1 }), /lam/);
    assert.throws(() => f({ sigma: 1, lam: 1, continuous: 1 }), /continuous/);
  }
});

test('somOlp history is the objective', () => {
  // Two iterations from given prototypes, against the definition (the history
  // uses an identity that holds at the memberships of the costs).
  const lam = 0.7, gamma = 0.5, R = Array.from({ length: 12 }, (_, j) => [Math.floor(j / 4), j % 4]);
  const W0 = R.map(([a, b]) => [a + 0.3, b - 0.2]);
  const sq = (a, b) => a.reduce((s, v, f) => s + (v - b[f]) ** 2, 0);
  const softmax = row => {
    const top = Math.max(...row), e = row.map(v => Math.exp(v - top)), s = e.reduce((a, b) => a + b);
    return e.map(v => v / s);
  };
  const J = (P, C) => P.reduce((s, row, i) => s + row.reduce((t, p, j) => t + p * C[i][j] + (p > 0 ? lam * p * Math.log(p) : 0), 0), 0);
  let C = X.map(x => W0.map(w => sq(x, w))), P = C.map(row => softmax(row.map(c => -c / lam)));
  const expected = [J(P, C)];
  const W = R.map((_, j) => {
    const mass = P.reduce((s, row) => s + row[j], 0);
    return [0, 1].map(f => P.reduce((s, row, i) => s + row[j] * X[i][f], 0) / mass);
  });
  const V = P.map(row => [0, 1].map(c => row.reduce((s, p, j) => s + p * R[j][c], 0)));
  C = X.map((x, i) => W.map((w, j) => sq(x, w) + gamma * sq(V[i], R[j])));
  P = C.map(row => softmax(row.map(c => -c / lam)));
  expected.push(J(P, C));
  const r = ub.somOlp(X, [3, 4], { lam, gamma, init: W0, maxIter: 2, tol: 0 });
  expected.forEach((e, t) => assert.ok(Math.abs(r.history[t] - e) <= 1e-9 * Math.abs(e), `${r.history[t]} vs ${e}`));
});

test('pca orientation does not depend on rounding', () => {
  // Standardized 2-D data have axes (1, +-1)/sqrt(2) whose components tie in
  // magnitude; reordering the rows changes only the rounding.
  const fit = A => ub.somOlp(A, [3, 4], { lam: 1, gamma: 0, maxIter: 1 }).membership.data;
  for (let t = 0; t < 20; t++) {
    const Z = Array.from({ length: 200 }, () => { const a = gauss(), b = gauss(); return [a, 0.6 * a + 0.8 * b]; });
    const S = Z.map(z => z.slice());
    for (let f = 0; f < 2; f++) {
      const mean = Z.reduce((s, z) => s + z[f], 0) / Z.length;
      const sd = Math.sqrt(Z.reduce((s, z) => s + (z[f] - mean) ** 2, 0) / Z.length);
      S.forEach(z => (z[f] = (z[f] - mean) / sd));
    }
    const order = S.map((_, i) => (i * 37) % S.length);
    const a = fit(S), b = fit(order.map(i => S[i]));
    order.forEach((i, r) => { for (let j = 0; j < 12; j++) assert.ok(Math.abs(a[i * 12 + j] - b[r * 12 + j]) < 1e-9); });
  }
});

test('tiny widths and temperatures reach their limits', () => {
  // A width whose square underflows moves the winner alone, and a subnormal
  // temperature gives hard memberships; neither gives NaN or stands still.
  const W0 = Array.from({ length: 9 }, (_, j) => [Math.floor(j / 3) * 2 - 1, (j % 3) * 2 - 1]);
  const tiny = { sigma: 1e-200, sigmaEnd: 1e-200 };
  const sq = (a, b) => a.reduce((s, v, f) => s + (v - b[f]) ** 2, 0);
  const bmu = (x, W) => W.reduce((b, w, j) => (sq(x, w) < sq(x, W[b]) ? j : b), 0);
  const batch = ub.toRows(ub.batchSom(X, [3, 3], { epochs: 1, init: W0, ...tiny }).centers);
  W0.forEach((w, j) => {
    const cell = X.filter(x => bmu(x, W0) === j);
    const mean = cell.length ? w.map((_, f) => cell.reduce((s, x) => s + x[f], 0) / cell.length) : w;
    mean.forEach((m, f) => assert.ok(Math.abs(batch[j][f] - m) < 1e-12, `batch unit ${j}`));
  });
  const ref = W0.map(w => w.slice()), steps = X.length;
  X.forEach((x, t) => {
    const eta = 0.5 * (0.01 / 0.5) ** (t / (steps - 1)), b = bmu(x, ref);
    ref[b] = ref[b].map((v, f) => v + eta * (x[f] - v));
  });
  const online = ub.toRows(ub.som(X, [3, 3], { epochs: 1, init: W0, shuffle: false, ...tiny }).centers);
  ref.forEach((w, j) => w.forEach((v, f) => assert.ok(Math.abs(online[j][f] - v) < 1e-12, `online unit ${j}`)));
  const olp = ub.somOlp(X, [3, 3], { lam: 1e-320, gamma: 1, init: W0, maxIter: 3 });
  assert.ok(olp.membership.data.every(p => p === 0 || p === 1));
});

test('gamma keeps the latent costs finite', () => {
  // gamma times the squared extent of the units above 1e300 overflowed the
  // latent costs: the memberships were NaN, and the run reported 'tol'.
  const P = [[0], [1]], R = [[0], [4]];
  assert.throws(() => ub.somOlp(P, R, { lam: 1, gamma: 1e308 }), /gamma is too large/);
  assert.throws(() => ub.apply.somOlp([[0.5]], [[0], [1]], R, { lam: 1, gamma: 1e308 }), /gamma is too large/);
  // Up to the bound (extent 16 here) the costs stay finite.
  const r = ub.somOlp(P, R, { init: [[0], [0]], lam: 1, gamma: 6e298, maxIter: 3 });
  assert.ok(r.membership.data.every(Number.isFinite) && r.history.every(Number.isFinite));
  // Units far from the origin: the latent costs come from coordinates
  // centered after subtracting the first unit, so coincident units cost
  // nothing wherever they are, and give what they give at the origin.
  // (Centered by their mean alone, units at 1e50 left a residual of 1e34
  // that became costs of 1e37.)
  const X = [[0], [0.7], [2]], options = { lam: 0.7, gamma: 1, init: Array.from({ length: 6 }, (_, j) => [j / 3]), maxIter: 3, tol: 0 };
  const far = ub.somOlp(X, Array(6).fill([1e50]), options), near = ub.somOlp(X, Array(6).fill([0]), options);
  assert.deepEqual([far.history, far.membership], [near.history, near.membership]);
  // Their extent is 0, so no gamma is too large for them.
  assert.ok(ub.somOlp(X, Array(6).fill([1e50]), { ...options, gamma: 1e308 }).history.every(Number.isFinite));
});

test('the start and the objective stay in float64', () => {
  // A PCA start spread beyond the scale contract, and a temperature whose
  // objective (about -N T log K) overflows, gave NaN or -Infinity and 'tol'.
  // The start passes the scale check a given start passes, the lower bound
  // included: pcaScale = 1e-160 gave memberships of 1/2 and 'tol'.
  for (const [pcaScale, word] of [[1e200, 'large'], [1e-160, 'small']]) {
    assert.throws(() => ub.somOlp([[-1], [1]], [2, 1], { lam: 1, gamma: 0, pcaScale }), new RegExp(`pcaScale gives is too ${word} in scale`));
  }
  const points = [[0], [1], [2]];
  assert.throws(() => ub.somOlp(points, points, { lam: 1e308, gamma: 1, init: points }), /lam = 1e\+308 is too large/);
  assert.throws(() => ub.efcm(points, 3, { tau: 1e308, init: points }), /tau = 1e\+308 is too large/);
});

test('the start does not depend on the scale of the data', () => {
  // Scaled data, with the temperature scaled alike, give the same memberships:
  // the squares in the norms of the principal axes overflowed at 1e80 and
  // underflowed at 1e-100, and the axes were lost.
  const P = [[-3, -1], [-1, 2], [1, -2], [3, 1]], base = ub.somOlp(P, [3, 3], { lam: 1, gamma: 0, maxIter: 1 }).membership.data;
  for (const scale of [1e80, 1e-100]) {
    const scaled = ub.somOlp(P.map(r => r.map(v => v * scale)), [3, 3], { lam: scale ** 2, gamma: 0, maxIter: 1 }).membership.data;
    scaled.forEach((u, i) => assert.ok(Math.abs(u - base[i]) <= 1e-12, `scale ${scale}: ${u} vs ${base[i]}`));
  }
});

test('far-apart schedule ends stay finite', () => {
  // sigma from 1e200 to 1e-200 (and lr from 1e-320 to 1): the ratio of the
  // ends over- or underflows, but the schedule never forms it.
  for (const r of [
    ub.som(X, [3, 3], { epochs: 2, sigma: 1e200, sigmaEnd: 1e-200, seed: 0 }),
    ub.som(X, [3, 3], { epochs: 2, lr: 1e-320, lrEnd: 1, seed: 0 }),
    ub.batchSom(X, [3, 3], { epochs: 3, sigma: 1e200, sigmaEnd: 1e-200 }),
  ]) assert.ok(r.centers.data.every(Number.isFinite) && r.stopReason === 'schedule');
});
