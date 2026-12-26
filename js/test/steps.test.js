import assert from 'node:assert/strict';
import test from 'node:test';
import * as ub from '../src/index.js';
import { X } from './helpers.js';

// Four clusters for three blobs, so that every method takes several iterations.
const converging = {
  kmeans: n => ub.steps.kmeans(X, 4, { seed: 1, maxIter: n }),
  fcm: n => ub.steps.fcm(X, 4, { seed: 1, maxIter: n }),
  efcm: n => ub.steps.efcm(X, 4, { seed: 1, tau: 0.5, maxIter: n }),
  rcm: n => ub.steps.rcm(X, 4, { seed: 1, maxIter: n }),
  rscm: n => ub.steps.rscm(X, 4, { delta: 0.5, seed: 1, maxIter: n }),
  rmcm: n => ub.steps.rmcm(X, 4, { delta: 0.5, seed: 1, maxIter: n }),
  rmcm2: n => ub.steps.rmcm2(X, 4, { delta: 0.5, seed: 1, maxIter: n }),
  somOlp: n => ub.steps.somOlp(X, [3, 3], { lam: 0.5, gamma: 1, maxIter: n }),
  stvq: n => ub.steps.stvq(X, [3, 3], { sigma: 0.6, lam: 0.5, maxIter: n }),
};

test('progress results are the run stopped at that iteration', () => {
  // result() at iteration t has the iterates of the run with maxIter = t, even
  // when called after the loop has moved on (spreading the generator runs it to
  // the end). The stop reasons follow each run's own settings: the run with
  // maxIter = t reaches its limit at t while this one goes on (null), until
  // both meet the tolerance at the last iteration.
  for (const [name, start] of Object.entries(converging)) {
    const results = [...start(1000)].map(p => p.result());
    assert.ok(results.length > 1, name);
    for (const t of new Set([1, 2, results.length])) {
      const snapshot = results[t - 1], stopped = ub.run(start(t)), last = t === results.length;
      assert.deepEqual({ ...snapshot, stopReason: null }, { ...stopped, stopReason: null }, `${name} at ${t}`);
      assert.deepEqual([snapshot.stopReason, stopped.stopReason], last ? ['tol', 'tol'] : [null, 'limit'], `${name} at ${t}`);
    }
    assert.deepEqual(results.at(-1), ub.run(start(1000)), name);
  }
  // Scheduled maps: the last epoch is the result; earlier ones are not complete.
  for (const start of [() => ub.steps.som(X, [3, 3], { epochs: 3, seed: 2 }), () => ub.steps.batchSom(X, [3, 3], { epochs: 4 })]) {
    const results = [...start()].map(p => p.result());
    assert.deepEqual(results.at(-1), ub.run(start()));
    assert.deepEqual(results.map(r => r.stopReason), [...results.slice(1).map(() => null), 'schedule']);
  }
});

test('stop reasons', () => {
  // 'tol' before the limit, 'limit' without the tolerance, 'tol' when both hold
  // at the same iteration, and 'tol' with no limit.
  const free = ub.fcm(X, 4, { seed: 1 });
  assert.ok(free.stopReason === 'tol' && free.nIter > 2);
  assert.equal(ub.fcm(X, 4, { seed: 1, maxIter: 2 }).stopReason, 'limit');
  assert.equal(ub.fcm(X, 4, { seed: 1, maxIter: free.nIter }).stopReason, 'tol');
  assert.equal(ub.fcm(X, 4, { seed: 1, maxIter: Infinity }).stopReason, 'tol');
  // Identical points: the prototypes never move, yet a schedule runs every
  // epoch and reports 'schedule', not 'tol'.
  const same = Array.from({ length: 20 }, () => [1, 1]);
  for (const fit of [ub.som, ub.batchSom]) {
    const r = fit(same, [2, 2], { epochs: 4 });
    assert.deepEqual([r.nIter, r.stopReason], [4, 'schedule'], fit.name);
  }
});

test('new data after the tolerance holds continue the run; the limit ends it', () => {
  // A Progress result records the rule that holds at its iteration; rows
  // passed then continue the run, and the recorded result does not change.
  const shifted = X.map(([a, b]) => [a + 0.5, b - 0.5]);
  let run = ub.steps.fcm(X, 3, { seed: 0, maxIter: Infinity }), p = run.next().value;
  while (p.result().stopReason === null) p = run.next().value;
  const held = p.result(), after = run.next(shifted).value.result();
  assert.equal(held.stopReason, 'tol');
  assert.equal(after.nIter, held.nIter + 1);
  assert.deepEqual(p.result(), held);
  // The limit and the schedule end the run whatever the reason; identical
  // points meet the tolerance at the limit.
  const same = Array.from({ length: 5 }, () => [1, 1]);
  for (const [start, reason] of [
    [() => ub.steps.fcm(X, 3, { seed: 0, maxIter: 1 }), 'limit'],
    [() => ub.steps.fcm(same, 2, { seed: 0, maxIter: 1 }), 'tol'],
    [() => ub.steps.batchSom(X, [2, 2], { epochs: 1 }), 'schedule'],
  ]) {
    run = start();
    const first = run.next().value.result(), end = run.next(shifted);
    assert.ok(end.done, reason);
    assert.deepEqual([first.stopReason, end.value.stopReason], [reason, reason]);
  }
});

test('somOlp memberships can move after the tolerance holds', () => {
  // tol = 0 says only that the prototypes did not move: on identical points
  // they stay put, yet the latent positions of the first memberships move the
  // next ones along the grid.
  const P = Array.from({ length: 10 }, () => [0, 0]), zeros = [[0, 0], [0, 0], [0, 0]];
  const run = ub.steps.somOlp(P, [[0], [1], [2]], { lam: 0.5, gamma: 1, init: zeros, tol: 0 });
  const first = run.next().value.result(), second = run.next(P).value.result();
  assert.equal(first.stopReason, 'tol');
  assert.deepEqual(second.centers, first.centers);
  assert.ok(second.membership.data.some((u, i) => Math.abs(u - first.membership.data[i]) > 0.4));
});

test('changing a progress result leaves the run unchanged', () => {
  // A Result shares no arrays with the run: SOM-OLP's next step reads the
  // memberships, so changing them in place used to change the run, and the
  // maps' steps read their unit coordinates.
  const all = {
    ...converging,
    som: () => ub.steps.som(X, [3, 3], { epochs: 6, seed: 2 }),
    batchSom: () => ub.steps.batchSom(X, [3, 3], { epochs: 6 }),
  };
  for (const [name, start] of Object.entries(all)) {
    const run = start(1000), first = run.next().value.result();
    first.labels.fill(0);
    first.membership?.data.fill(1 / first.membership.cols);
    first.unitCoordinates?.data.fill(0);
    assert.deepEqual(ub.run(run), ub.run(start(1000)), name);
  }
  // Nor does changing the rows of coordinates passed in, after the first iteration.
  for (const start of [
    R => ub.steps.som(X, R, { epochs: 3, seed: 2 }),
    R => ub.steps.somOlp(X, R, { lam: 1, gamma: 1, maxIter: 4 }),
    R => ub.steps.stvq(X, R, { sigma: 0.6, lam: 0.5, maxIter: 4 }),
  ]) {
    const R = Array.from({ length: 7 }, (_, j) => [(j % 3) - 1, Math.floor(j / 3) * 0.5, -j]);
    const expected = [...start(R.map(r => r.slice()))].map(p => p.result());
    const run = start(R), first = run.next().value;
    R.forEach(r => r.fill(100));
    assert.deepEqual([first, ...run].map(p => p.result()), expected);
  }
});

/** Results equal to 1e-10 in centers, labels, memberships, embeddings and unit coordinates. */
function assertClose(a, b, label) {
  for (const field of ['centers', 'labels', 'membership', 'embedding', 'unitCoordinates']) {
    const x = a[field], y = b[field];
    if (x === null || y === null) { assert.equal(x, y, `${label} ${field}`); continue; }
    const p = x.data ?? x, q = y.data ?? y;
    assert.equal(p.length, q.length, `${label} ${field}`);
    for (let i = 0; i < p.length; i++) assert.ok(Math.abs(p[i] - q[i]) <= 1e-10 * (1 + Math.abs(q[i])), `${label} ${field}[${i}]: ${p[i]} vs ${q[i]}`);
  }
}

const maps = {
  som: () => ub.steps.som(X, [3, 3], { epochs: 6, seed: 2 }),
  batchSom: () => ub.steps.batchSom(X, [3, 3], { epochs: 6 }),
};
const moved = X.map(([a, b], i) => [a + 2 + 0.3 * Math.sin(i), b - 1 + 0.3 * Math.cos(i)]);

test('sending the same data changes nothing', () => {
  // The data are an input of every iteration; passing them again carries the
  // prototypes and kept state over, so the iterates are the same.
  const starts = { ...Object.fromEntries(Object.entries(converging).map(([k, f]) => [k, () => f(1000)])), ...maps };
  for (const [name, start] of Object.entries(starts)) {
    const plain = [...start()].map(p => p.result());
    const run = start(), fed = [run.next().value.result()];
    for (let t = 1; t < plain.length; t++) fed.push(run.next(X).value.result());
    plain.forEach((r, t) => assertClose(fed[t], r, `${name} at ${t + 1}`));
  }
});

test('new data continue from the current prototypes', () => {
  // These methods carry only their prototypes (maps with constant schedules),
  // so the iteration after new data, here moved and shifted, equals one
  // iteration on them started from where the run had got to.
  const steady = { sigma: 1, sigmaEnd: 1 };
  const cases = {
    kmeans: [(Y, o) => ub.steps.kmeans(Y, 4, { seed: 1, ...o }), { maxIter: 1 }],
    fcm: [(Y, o) => ub.steps.fcm(Y, 4, { seed: 1, ...o }), { maxIter: 1 }],
    efcm: [(Y, o) => ub.steps.efcm(Y, 4, { seed: 1, tau: 0.5, ...o }), { maxIter: 1 }],
    rcm: [(Y, o) => ub.steps.rcm(Y, 4, { seed: 1, ...o }), { maxIter: 1 }],
    rscm: [(Y, o) => ub.steps.rscm(Y, 4, { delta: 0.5, seed: 1, ...o }), { maxIter: 1 }],
    rmcm: [(Y, o) => ub.steps.rmcm(Y, 4, { delta: 0.5, seed: 1, ...o }), { maxIter: 1 }],
    rmcm2: [(Y, o) => ub.steps.rmcm2(Y, 4, { delta: 0.5, seed: 1, ...o }), { maxIter: 1 }],
    stvq: [(Y, o) => ub.steps.stvq(Y, [3, 3], { sigma: 0.6, lam: 0.5, ...o }), { maxIter: 1 }],
    som: [(Y, o) => ub.steps.som(Y, [3, 3], { ...steady, lr: 0.1, lrEnd: 0.1, shuffle: false, ...o }), { epochs: 1 }],
    batchSom: [(Y, o) => ub.steps.batchSom(Y, [3, 3], { ...steady, ...o }), { epochs: 1 }],
  };
  for (const [name, [start, one]] of Object.entries(cases)) {
    const run = start(X, {}), saved = run.next().value, before = saved.result();
    const after = run.next(moved).value.result();
    assertClose(after, ub.run(start(moved, { init: before.centers, ...one })), name);
    run.return();
    assert.deepEqual(saved.result(), before, name);
  }
});

test('somOlp keeps memberships for the same points', () => {
  // The latent positions come from the previous memberships while the number
  // of rows stays the same; with another number there are none, as in the
  // first iteration.
  const options = { lam: 0.5, gamma: 1 };
  const run = ub.steps.somOlp(X, [3, 3], options);
  const first = run.next().value.result(), kept = run.next(X).value.result();
  const once = ub.somOlp(X, [3, 3], { ...options, init: first.centers, maxIter: 1 });
  assert.ok(kept.centers.data.some((v, i) => Math.abs(v - once.centers.data[i]) > 1e-6), 'the latent term was used');
  const fewer = X.slice(0, -30);
  const restarted = run.next(fewer).value.result();
  assertClose(restarted, ub.somOlp(fewer, [3, 3], { ...options, init: kept.centers, maxIter: 1 }), 'fewer points');
});

test('new data are checked, and no iteration limit runs to convergence', () => {
  let run = ub.steps.fcm(X, 3, { seed: 0 });
  run.next();
  assert.throws(() => run.next([[1, 2, 3]]), /features/);
  run = ub.steps.fcm(X, 3, { seed: 0 });
  run.next();
  assert.throws(() => run.next(X.map(() => [NaN, 0])), /finite/);
  assertClose(ub.fcm(X, 3, { seed: 0, maxIter: Infinity }), ub.fcm(X, 3, { seed: 0, maxIter: 10_000 }), 'maxIter');
});

test('arguments are checked before the data', () => {
  // The data are invalid too: a wrong argument is reported before any work
  // on the data (centering, seeding, the PCA start).
  const bad = X.map(() => [NaN, 0]);
  for (const [call, name] of [
    [() => ub.kmeans(bad, 3, { maxIter: 0 }), /maxIter/], [() => ub.fcm(bad, 3, { tol: -1 }), /tol/],
    [() => ub.efcm(bad, 3, { maxIter: 0 }), /maxIter/], [() => ub.rcm(bad, 3, { maxIter: 0 }), /maxIter/],
    [() => ub.rscm(bad, 3, { delta: 0.5, maxIter: 0 }), /maxIter/],
    [() => ub.rmcm(bad, 3, { delta: 0.5, maxIter: 0 }), /maxIter/],
    [() => ub.rmcm2(bad, 3, { delta: 0.5, maxIter: 0 }), /maxIter/],
    [() => ub.som(bad, [3, 3], { epochs: 0 }), /epochs/],
    [() => ub.batchSom(bad, [3, 3], { sigma: 0 }), /sigma/],
    [() => ub.somOlp(bad, [3, 3], { lam: 1, gamma: 1, tol: -1 }), /tol/],
    // k, a named init and the seed were checked after the data.
    [() => ub.kmeans(bad, 0), /^k must/], [() => ub.rscm(bad, 0, { delta: 0.5 }), /^k must/],
    [() => ub.rmcm(bad, 0, { delta: 0.5 }), /^k must/],
    [() => ub.rmcm2(bad, 0, { delta: 0.5 }), /^k must/],
    [() => ub.fcm(bad, 3, { init: 'random' }), /^init must/], [() => ub.efcm(bad, 3, { seed: -1 }), /^seed must/],
    [() => ub.som(bad, [3, 3], { seed: -1 }), /^seed must/], [() => ub.batchSom(bad, [3, 3], { init: 'random' }), /^init must/],
    [() => ub.somOlp(bad, [3, 3], { lam: 1, gamma: 1, init: 'random' }), /^init must/],
  ]) assert.throws(call, { message: name });
});

test('runAsync reports progress and honors abort', async () => {
  const seen = [];
  const r = await ub.runAsync(ub.steps.fcm(X, 3, { seed: 0 }), { onProgress: p => seen.push(p.iteration) });
  assert.equal(seen.length, r.nIter);
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(ub.runAsync(ub.steps.kmeans(X, 3), { signal: controller.signal }), { name: 'AbortError' });
});

test('runAsync gives the event loop its turn between iterations', async () => {
  // With no time budget it yields after every iteration, so a timer set
  // before the run fires while the run is still going, and an abort from
  // that timer stops it.
  let fired = 0, seenAfter = 0;
  setTimeout(() => (fired = 1), 0);
  const r = await ub.runAsync(ub.steps.som(X, [3, 3], { epochs: 5, seed: 0 }), { budgetMs: 0, onProgress: () => (seenAfter += fired) });
  assert.equal(seenAfter, r.nIter - 1, `${seenAfter} of ${r.nIter}`);
  const controller = new AbortController();
  setTimeout(() => controller.abort(), 0);
  await assert.rejects(ub.runAsync(ub.steps.som(X, [3, 3], { epochs: 5, seed: 0 }), { budgetMs: 0, signal: controller.signal }), { name: 'AbortError' });
  // A budget that is not a finite number >= 0 would never let the event loop
  // in (NaN, Infinity), so it is refused.
  for (const budgetMs of [NaN, Infinity, -1, '5']) {
    await assert.rejects(ub.runAsync(ub.steps.som(X, [3, 3], { epochs: 1 }), { budgetMs }), /budgetMs/, String(budgetMs));
  }
});
