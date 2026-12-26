import assert from 'node:assert/strict';
import test from 'node:test';
import * as ub from '../src/index.js';
import { X, largeAllocations } from './helpers.js';

test('metrics edge cases', () => {
  assert.equal(ub.ari([0, 0, 1, 1], [5, 5, 3, 3]), 1);
  assert.equal(ub.ami(['a', 'b'], ['x', 'y']), 1);
  assert.equal(ub.ari([], []), 1);
  assert.throws(() => ub.ami([0, 1], [0, 1], { average: 'median' }), RangeError);
  // Names every object inherits are not averages either.
  for (const average of ['toString', 'constructor', 'hasOwnProperty', '__proto__']) {
    assert.throws(() => ub.ami([0, 1], [0, 1], { average }), RangeError, average);
  }
  assert.throws(() => ub.ami(5, 7), TypeError);
  assert.throws(() => ub.ari('ab', 'ab'), TypeError);
  assert.throws(() => ub.trustworthiness(X, X, 200), RangeError);
});

// Ties in both spaces: duplicated inputs and an integer grid embedding.
const P = X.map((x, i) => (i % 10 === 0 ? X[0] : x)), G = X.map(([a, b]) => [Math.round(a), Math.round(b)]);

test('several k give the values of separate calls, in their order', () => {
  for (const metric of [ub.trustworthiness, ub.continuity]) {
    const ks = [7, 2, 4], values = metric(P, G, ks);
    assert.ok(values instanceof Float64Array);
    assert.deepEqual(values, Float64Array.from(ks.map(k => metric(P, G, k))), metric.name);
  }
});

test('a Neighborhood gives the values of its points', () => {
  const nP = new ub.Neighborhood(P), nG = new ub.Neighborhood(G);
  for (const metric of [ub.trustworthiness, ub.continuity]) {
    const expected = metric(P, G, [5, 1, 9]);
    for (const [A, B] of [[nP, G], [P, nG], [nP, nG]]) assert.deepEqual(metric(A, B, [5, 1, 9]), expected, metric.name);
    assert.equal(metric(nP, G), metric(P, G));
  }
  // It keeps the distances it was built with, and cannot be changed.
  const rows = P.map(r => r.slice()), reference = new ub.Neighborhood(rows), before = ub.trustworthiness(reference, G, 5);
  rows.forEach(r => r.fill(0));
  assert.equal(ub.trustworthiness(reference, G, 5), before);
  assert.ok(Object.isFrozen(reference));
});

test('neighborhoods and lists of k are checked', () => {
  const reference = new ub.Neighborhood(X);
  assert.throws(() => ub.trustworthiness(reference, X.slice(1)), /same number of rows/);
  assert.throws(() => ub.continuity(X.slice(1), reference), /same number of rows/);
  assert.throws(() => ub.trustworthiness(reference, X, []), RangeError);
  assert.throws(() => ub.trustworthiness(reference, X, [5, 200]), /n \/ 2/);
  assert.throws(() => ub.trustworthiness(reference, X, [5, 2.5]), RangeError);
  assert.throws(() => ub.fcm(reference, 2), TypeError); // not data
});

test('labels are checked before anything is allocated for them', () => {
  // An object claiming a length is not a labeling (TypeError) and sizes no
  // allocation; the old check accepted it, asked for 2^40 codes (RangeError)
  // and scored two such objects as identical.
  for (const metric of [ub.ari, ub.ami]) {
    assert.throws(() => metric({ length: 2 ** 40 }, { length: 2 ** 40 }), TypeError);
    assert.throws(() => metric({ length: 3 }, { length: 3 }), TypeError);
  }
  assert.equal(ub.ari(Int32Array.of(0, 0, 1), [5, 5, 3]), 1);
});

test('labels are values, as in Python', () => {
  // Arrays as labels were compared by identity, each a cluster of its own,
  // so two labelings of nothing but distinct arrays scored 1; Python refuses
  // labels that are not 1-D.
  for (const metric of [ub.ari, ub.ami]) {
    assert.throws(() => metric([[0], [0], [1]], [[0], [0], [1]]), { name: 'TypeError', message: 'labels must hold numbers, strings or booleans' });
    assert.throws(() => metric([0, null], [0, 1]), TypeError);
    assert.throws(() => metric([0, 1], [{}, {}]), TypeError);
  }
  assert.equal(ub.ari([true, true, false], ['a', 'a', 'b']), 1);
});

test('a labeling holds values of one kind, as in Python', () => {
  // Python's arrays make [0, '0'] two equal strings and [true, 1] two equal
  // integers, where this kept them apart: ARI 0 there and 1 here.
  const message = 'labels must be values of one kind: numbers, strings or booleans';
  for (const mixed of [[0, '0'], [true, 1], [1, 1n]]) {
    for (const metric of [ub.ari, ub.ami]) {
      assert.throws(() => metric(mixed, [0, 1]), { name: 'TypeError', message });
      assert.throws(() => metric([0, 1], mixed), { name: 'TypeError', message });
    }
  }
  assert.equal(ub.ari([1, 1.0, 2], ['a', 'a', 'b']), 1);
});

test('sparse labels and lists of k are refused before anything is allocated for them', () => {
  // Their holes were skipped or checked late, so the encoding of the labels
  // and the copy of k were sized by the claimed length.
  for (const call of [() => ub.ari(new Array(5e6), new Array(5e6)), () => ub.ami(new Array(5e6), new Array(5e6))]) {
    assert.throws(call, { name: 'TypeError', message: 'labels must hold numbers, strings or booleans' });
    assert.deepEqual(largeAllocations(call), []);
  }
  assert.throws(() => ub.trustworthiness(P, G, new Array(2 ** 32 - 1)), /k must be an integer/);
});

test('any number of k', () => {
  // Math.max(...ks) overflowed the stack for 200,000 of them.
  const values = ub.trustworthiness(P, G, Array(200_000).fill(3)), one = ub.trustworthiness(P, G, 3);
  assert.equal(values.length, 200_000);
  assert.ok(values.every(v => v === one)); // one reference: computing it per entry took minutes
});

test('large neighborhood penalties follow the full distance and index order', () => {
  const n = 101, ks = [50, 1, 7, 50];
  const a = Array.from({ length: n }, (_, i) => [i % 5]);
  const b = a.map((_, i) => [i * i % 23]);
  const order = (X, i) => X.map((_, j) => j).filter(j => j !== i)
    .sort((j, k) => Math.abs(X[j][0] - X[i][0]) - Math.abs(X[k][0] - X[i][0]) || j - k);
  function reference(X, Y, k) {
    let penalty = 0;
    for (let i = 0; i < n; i++) {
      const ranks = order(X, i);
      for (const j of order(Y, i).slice(0, k)) penalty += Math.max(0, ranks.indexOf(j) + 1 - k);
    }
    return 1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1));
  }
  const scores = ub.neighborhoodScores(a, new ub.Neighborhood(b), ks);
  assert.deepEqual(scores.trustworthiness, Float64Array.from(ks, k => reference(a, b, k)));
  assert.deepEqual(scores.continuity, Float64Array.from(ks, k => reference(b, a, k)));
});

test('one local pass gives all four scores, including tied and repeated k', () => {
  const ks = [8, 3, 1, 3], a = new ub.Neighborhood(P), b = new ub.Neighborhood(G);
  const scores = ub.neighborhoodScores(a, b, Int32Array.from(ks));
  for (const key of ['knnRecall', 'lcmc', 'trustworthiness', 'continuity']) {
    assert.deepEqual(scores[key], Float64Array.from(ks, k => ub[key](P, G, k)));
    assert.deepEqual(ub[key](a, G, ks), scores[key]);
    assert.deepEqual(ub[key](P, b, ks), scores[key]);
    assert.equal(ub.neighborhoodScores(P, G)[key], ub[key](a, b, 5));
  }
  assert.equal(ub.knnRecall(a, b, P.length - 1), 1);
  assert.equal(ub.lcmc(a, b, P.length - 1), 0);
  assert.equal(ub.knnRecall(P, P, 2), 1);
  // The original neighbors [1,0,1] overlap [2,2,0] nowhere and [2,0,0] once.
  const x = [[0], [1], [4]], y = [[0], [4], [1]], z = [[1], [4], [0]];
  assert.equal(ub.knnRecall(x, y, 1), 0);
  assert.equal(ub.lcmc(x, y, 1), -1 / 2);
  assert.equal(ub.knnRecall(x, z, 1), 1 / 3);
  assert.equal(ub.lcmc(x, z, 1), 1 / 3 - 1 / 2);
});

test('distance and class-center correlations average tied ranks', () => {
  // Upper triangles [1,3,5,2,4,2] and [1,2,4,1,3,2].
  const a = [[0], [1], [3], [5]], b = [[0], [1], [2], [4]];
  const expected = 0.9254762227411247;
  assert.ok(Math.abs(ub.distanceSpearman(a, b) - expected) < 1e-12);
  assert.equal(ub.distanceSpearman(a, b), ub.distanceSpearman(new ub.Neighborhood(a), b));
  assert.ok(Math.abs(ub.centroidSpearman(
    [[-1], [1], [1], [3], [5]], [[0], [0], [1], [2], [4]], ['a', 'a', 'b', 'c', 'd'],
  ) - expected) < 1e-12);
});

test('DEMaP handles zero edges, disconnected components and changing k', () => {
  const a = [[0, 0], [0, 0], [1, 0], [2, 1], [3, 1], [20, 20], [21, 20], [24, 21]];
  const b = [[0], [1], [5], [7], [10], [2], [5], [6]];
  const x = new ub.Neighborhood(a), y = new ub.Neighborhood(b);
  // Independently checked with Floyd-Warshall in test_metrics.py.
  const expected = [0.21265345759491278, 0.514077395128222, -0.10288675651012441, -0.10713512766637472];
  for (const [i, k] of [1, 2, 4, 7].entries()) {
    assert.ok(Math.abs(ub.demap(x, y, k) - expected[i]) < 1e-12);
    assert.equal(ub.demap(x, y, k), ub.demap(a, b, k));
  }
  assert.ok(Math.abs(ub.demap(x, y, 1) - expected[0]) < 1e-12);
});

test('prepared scores reuse neighbor lists, pair ranks and shortest paths', () => {
  const x = P.map(r => r.slice()), a = new ub.Neighborhood(x), b = new ub.Neighborhood(G);
  x.forEach(r => r.fill(0));
  ub.neighborhoodScores(a, b, [5, 10]);
  assert.equal(ub.distanceSpearman(a, b), ub.distanceSpearman(P, G));
  // All points are reachable at this k, so the embedding ranks are shared.
  const k = P.length - 1;
  assert.equal(ub.demap(a, b, k), ub.demap(P, G, k));
  const again = () => [ub.distanceSpearman(a, b), ub.demap(a, b, k), ub.neighborhoodScores(a, b, 5)];
  assert.deepEqual(largeAllocations(again, P.length * 2), []);
  assert.deepEqual(again()[2], ub.neighborhoodScores(P, G, 5));
});

test('embedding metrics reject invalid k, labels and undefined correlations', () => {
  for (const metric of [ub.knnRecall, ub.lcmc, ub.neighborhoodScores, ub.demap]) {
    for (const k of [0, 1.5, true, P.length, [], new Array(2 ** 32 - 1)]) {
      assert.throws(() => metric(P, G, k), RangeError);
    }
    assert.throws(() => metric(P, G.slice(1), 2), /same number/);
  }
  assert.throws(() => ub.neighborhoodScores(P, G, P.length / 2), /n \/ 2/);
  assert.throws(() => ub.demap(P, G, [3]), /integer/);
  assert.throws(() => ub.distanceSpearman(P, G.slice(1)), /same number/);
  assert.throws(() => ub.centroidSpearman(P, G, [1, 2]), /one label/);
  assert.throws(() => ub.centroidSpearman(P, G, P.map((_, i) => i % 2)), /three classes/);
  assert.throws(() => ub.centroidSpearman(P, G, P.map((_, i) => i % 2 ? 0 : 'a')), /one kind/);
  assert.throws(() => ub.distanceSpearman([[0], [0], [0]], [[0], [1], [3]]), /distinct/);
  assert.throws(() => ub.demap([[0], [1], [10], [11]], [[0], [2], [3], [6]], 1), /distinct/);
});
