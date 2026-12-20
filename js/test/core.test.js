import assert from 'node:assert/strict';
import test from 'node:test';
import * as ub from '../src/index.js';
import { X, largeAllocations } from './helpers.js';

test('matrix input accepts {data, rows, cols} and validates', () => {
  const m = ub.matrix(X);
  assert.deepEqual(ub.kmeans(m, 3, { seed: 2 }).centers, ub.kmeans(X, 3, { seed: 2 }).centers);
  assert.throws(() => ub.kmeans([[1, NaN]], 1), RangeError);
  assert.throws(() => ub.kmeans([[1, 2], [3]], 1), RangeError);
  assert.throws(() => ub.matrix({ data: new Float64Array(5), rows: 2.5, cols: 2 }), RangeError);
  assert.throws(() => ub.kmeans(X.map(row => row.map(v => v * 1e200)), 3), /scale/);
  assert.throws(() => ub.kmeans(X.map(row => row.map(v => v * 1e-170)), 3), /scale/);
  assert.deepEqual(Array.from(ub.fcm([[1, 1], [1, 1], [1, 1]], 2, { seed: 0 }).centers.data), [1, 1, 1, 1]);
  assert.throws(() => ub.rscm(X, 3, { delta: 0, maxEdges: 10 }), /maxEdges/);
  assert.throws(() => ub.rmcm(X, 3, { delta: 0, maxEdges: 10 }), /maxEdges/);
  assert.throws(() => ub.rmcm2(X, 3, { delta: 0, maxEdges: 10 }), /maxEdges/);
  assert.throws(() => ub.somOlp(X, [3, 3], { lam: 1, gamma: 1, pcaScale: 0 }), RangeError);
  assert.throws(() => ub.kmeans(X, 0), RangeError);
  assert.throws(() => ub.fcm(X, 3, { m: 1 }), RangeError);
  assert.throws(() => ub.rscm(X, 3, { delta: 100, maxEdges: 1000 }), /maxEdges/);
  assert.throws(() => ub.rmcm(X, 3, { delta: 100, maxEdges: 1000 }), /maxEdges/);
  assert.throws(() => ub.rmcm2(X, 3, { delta: 100, maxEdges: 1000 }), /maxEdges/);
  assert.throws(() => ub.kmeans(X, 3, { init: 'random' }), RangeError);
  assert.throws(() => ub.som(X, [3, 3], { init: 'random' }), /init/);
  assert.throws(() => ub.somOlp(X, [3, 3], { lam: 0, gamma: 1 }), RangeError);
});

test('toRows takes only a matrix whose data hold its rows', () => {
  assert.throws(() => ub.toRows({ data: new Float64Array(0), rows: 2 ** 40, cols: 0 }), TypeError);
  assert.throws(() => ub.toRows({ data: new Float64Array(3), rows: 2, cols: 2 }), TypeError);
  assert.deepEqual(ub.toRows(ub.matrix([[1, 2], [3, 4]])), [[1, 2], [3, 4]]);
});

test('rows are checked before the matrix is allocated', () => {
  // An object claiming a huge length is refused as a row (TypeError) before
  // any copy is allocated; allocating first raised RangeError from the typed
  // array constructor, after asking for 2^40 elements.
  assert.throws(() => ub.matrix([{ length: 2 ** 40 }]), TypeError);
  assert.throws(() => ub.matrix([[1, 2], 'ab']), TypeError);
  assert.throws(() => ub.matrix([null]), TypeError);
  assert.deepEqual(ub.matrix([Float64Array.of(1, 2), [3, 4]]).data, Float64Array.of(1, 2, 3, 4));
  // A sparse row has a length but no entries: every() skipped its holes, so
  // the copy was allocated at its claimed length before the values were refused.
  const sparse = () => ub.matrix([new Array(5e6)]);
  assert.throws(sparse, { name: 'TypeError', message: 'X rows must be arrays of numbers' });
  assert.deepEqual(largeAllocations(sparse), []);
});

test('an unknown option is an error, as an unknown keyword is in Python', async () => {
  // It was ignored: fcm(X, 3, { max_iter: 1 }) ran to convergence.
  const space = { x: ub.uniform(0, 1) };
  const calls = {
    kmeans: o => ub.kmeans(X, 3, o), fcm: o => ub.fcm(X, 3, o), efcm: o => ub.efcm(X, 3, o), rcm: o => ub.rcm(X, 3, o),
    rscm: o => ub.rscm(X, 3, { delta: 0.5, ...o }),
    rmcm: o => ub.rmcm(X, 3, { delta: 0.5, ...o }),
    rmcm2: o => ub.rmcm2(X, 3, { delta: 0.5, ...o }),
    som: o => ub.som(X, [2, 2], o), batchSom: o => ub.batchSom(X, [2, 2], o),
    stvq: o => ub.stvq(X, [2, 2], { sigma: 1, lam: 1, ...o }),
    somOlp: o => ub.somOlp(X, [2, 2], { lam: 1, gamma: 1, ...o }), ami: o => ub.ami([0, 1], [1, 0], o),
    integer: o => ub.integer(1, 3, o), TPE: o => new ub.TPE(space, o),
  };
  const error = { name: 'TypeError', message: 'unknown option max_iter (options are camelCase: maxIter)' };
  for (const [name, call] of Object.entries(calls)) assert.throws(() => call({ max_iter: 1 }), error, name);
  await assert.rejects(ub.minimize(() => 0, space, { nTrials: 2, n_startup: 2 }), /n_startup \(options are camelCase: nStartup\)/);
  await assert.rejects(ub.runAsync(ub.steps.fcm(X, 3), { budgetMS: 0 }), { name: 'TypeError', message: 'unknown option budgetMS' });
});

test('options that are not an object are an error, not the defaults', async () => {
  // A number has no keys of its own, so it read as no options at all:
  // minimize(f, space, 20), with Python's positional n_trials, ran 100 trials,
  // and integer(1, 8, true) searched on a linear scale.
  const space = { x: ub.uniform(0, 1) }, C = [[0, 0], [5, 5]], W = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const calls = {
    kmeans: () => ub.kmeans(X, 3, 300), fcm: () => ub.fcm(X, 3, 1.5), efcm: () => ub.efcm(X, 3, 0.5),
    rcm: () => ub.rcm(X, 3, 1.2), rscm: () => ub.rscm(X, 3, 0.5),
    rmcm: () => ub.rmcm(X, 3, 0.5),
    rmcm2: () => ub.rmcm2(X, 3, 0.5),
    som: () => ub.som(X, [2, 2], 5),
    batchSom: () => ub.batchSom(X, [2, 2], 5), somOlp: () => ub.somOlp(X, [2, 2], 0.5), steps: () => ub.steps.fcm(X, 3, 1.5).next(),
    'apply.kmeans': () => ub.apply.kmeans(X, C, 1), 'apply.fcm': () => ub.apply.fcm(X, C, 1.5),
    'apply.efcm': () => ub.apply.efcm(X, C, 0.5), 'apply.rcm': () => ub.apply.rcm(X, C, 1.2),
    'apply.rscm': () => ub.apply.rscm(X, C, 0.5),
    'apply.rmcm': () => ub.apply.rmcm(X, C, 0.5),
    'apply.rmcm2': () => ub.apply.rmcm2(X, C, 0.5),
    'apply.som': () => ub.apply.som(X, W, [2, 2], 1),
    stvq: () => ub.stvq(X, [2, 2], 1), 'apply.stvq': () => ub.apply.stvq(X, W, [2, 2], 1),
    'apply.somOlp': () => ub.apply.somOlp(X, W, [2, 2], 0.5), ami: () => ub.ami([0, 1], [1, 0], 'max'),
    integer: () => ub.integer(1, 8, true), TPE: () => new ub.TPE(space, 0), array: () => ub.fcm(X, 3, [1.5]),
  };
  const error = { name: 'TypeError', message: /^options must be an object of named options, not / };
  for (const [name, call] of Object.entries(calls)) assert.throws(call, error, name);
  await assert.rejects(ub.minimize(() => 0, space, 20), { ...error, message: /not 20$/ });
  await assert.rejects(ub.runAsync(ub.steps.fcm(X, 3), 0), error);
  // No options at all are still the defaults (batchSom: no random start).
  assert.deepEqual(ub.batchSom(X, [2, 2], undefined), ub.batchSom(X, [2, 2]));
});

test('only the own options of an object count', () => {
  // Destructuring read inherited options too, so an option set on
  // Object.prototype by any code changed every call, and rejectUnknown, which
  // sees own keys only, let it through.
  const plain = ub.fcm(X, 3, { seed: 0 });
  assert.deepEqual(ub.fcm(X, 3, Object.assign(Object.create({ m: 50 }), { seed: 0 })), plain);
  /** @type {any} */ (Object.prototype).maxIter = 1;
  try {
    assert.deepEqual(ub.fcm(X, 3, { seed: 0 }), plain);
  } finally {
    delete (/** @type {any} */ (Object.prototype)).maxIter;
  }
  // An own __proto__ key, as JSON.parse makes it, is an unknown option.
  assert.throws(() => ub.fcm(X, 3, JSON.parse('{"__proto__": {"m": 50}}')), { name: 'TypeError', message: 'unknown option __proto__' });
});

test('row entries must be numbers', () => {
  // The copy into a Float64Array read null as 0 (Python rejects None), true
  // as 1 and '3' as 3; a BigInt made it throw an unrelated error.
  for (const v of [null, true, '3', 1n]) assert.throws(() => ub.matrix([[v], [2]]), /rows must be arrays of numbers/);
  assert.throws(() => ub.kmeans([[0], [null], [2]], 2), TypeError);
});
