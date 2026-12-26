/** External agreement and local and global embedding quality. */
import { checkInt, isList, matrix, named, rejectUnknown, rowSqdist } from './core.js';

/** @typedef {ArrayLike<number | bigint | string | boolean>} Labels A labeling: an array or typed array of values. */

const AVERAGES = {
  arithmetic: (a, b) => (a + b) / 2,
  geometric: (a, b) => Math.sqrt(a * b),
  min: Math.min,
  max: Math.max,
};

/**
 * Adjusted Rand index (Hubert & Arabie, 1985).
 * @param {Labels} labelsTrue
 * @param {Labels} labelsPred
 */
export function ari(labelsTrue, labelsPred) {
  const { n, a, b, cells } = contingency(labelsTrue, labelsPred);
  /** @type {(v: number[]) => bigint} */
  const square = v => v.reduce((s, x) => s + BigInt(x) * BigInt(x), 0n);
  const N = BigInt(n), sa = square(a), sb = square(b), s = square([...cells.values()]);
  const tp = s - N, fp = sb - s, fn = sa - s, tn = N * N - sa - sb + s;
  // This expression and its fn = fp = 0 case follow scikit-learn (BSD-3-Clause; see THIRD_PARTY_NOTICES.txt).
  if (fp === 0n && fn === 0n) return 1;
  return Number(2n * (tp * tn - fn * fp)) / Number((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn));
}

/**
 * Adjusted mutual information (Vinh, Epps & Bailey, 2010).
 * @param {Labels} labelsTrue
 * @param {Labels} labelsPred
 * @param {{ average?: 'arithmetic' | 'geometric' | 'min' | 'max' }} [options]
 */
export function ami(labelsTrue, labelsPred, options) {
  const { average = 'arithmetic', ...unknown } = named(options);
  rejectUnknown(unknown);
  if (!Object.hasOwn(AVERAGES, average)) throw new RangeError(`average must be one of ${Object.keys(AVERAGES).join(', ')}`);
  const { n, a, b, cells } = contingency(labelsTrue, labelsPred);
  // The single-cluster case and the signed epsilon below follow scikit-learn
  // (BSD-3-Clause; see THIRD_PARTY_NOTICES.txt).
  if (a.length === b.length && a.length <= 1) return 1;
  let mi = 0;
  for (const [key, nij] of cells) {
    const i = Math.floor(key / b.length), j = key % b.length;
    mi += (nij / n) * (Math.log(nij) + Math.log(n) - Math.log(a[i]) - Math.log(b[j]));
  }
  const emi = expectedMutualInformation(n, a, b);
  let denominator = AVERAGES[average](entropy(a, n), entropy(b, n)) - emi;
  denominator = denominator < 0 ? Math.min(denominator, -Number.EPSILON) : Math.max(denominator, Number.EPSILON);
  return (mi - emi) / denominator;
}

/** Private storage scoped to the explicit snapshot, never to a mutable input array. */
const STORED = new WeakMap();

/**
 * A snapshot for scoring many embeddings or using several metrics.
 * Stores squared distances in 8 N² bytes. On demand it also retains the
 * largest requested neighbor list, pairwise ranks and geodesic ranks for
 * the last DEMaP k. Raw points retain no work between calls.
 */
export class Neighborhood {
  /** @param {import('./core.js').MatrixLike} X */
  constructor(X) {
    const M = matrix(X), n = M.rows, data = new Float64Array(n * n);
    for (let i = 0; i < n; i++) distances(M, i, data.subarray(i * n, (i + 1) * n));
    STORED.set(this, { n, data });
    Object.freeze(this);
  }
}

/** @typedef {import('./core.js').MatrixLike | Neighborhood} Points */
/**
 * @template T
 * @typedef {{trustworthiness: T, continuity: T, knnRecall: T, lcmc: T}} Scores
 */

/**
 * @overload
 * @param {Points} X @param {Points} Y @param {number} [k]
 * @returns {number}
 */
/**
 * @overload
 * @param {Points} X @param {Points} Y @param {ArrayLike<number>} k
 * @returns {Float64Array}
 */
/**
 * Trustworthiness of embedding Y of X (Venna & Kaski, 2001): penalizes the k
 * nearest neighbors in Y that are not among those in X, by their rank in X.
 * Distance ties are ordered by sample index. k may be an array, giving one
 * value per entry, in its order, for the work of the largest. X or Y may be
 * a Neighborhood of the points, whose distances are then not computed again.
 * @param {Points} X @param {Points} Y @param {number | ArrayLike<number>} [k]
 * @returns {number | Float64Array}
 */
export function trustworthiness(X, Y, k = 5) {
  return local(X, Y, k, 'trustworthiness');
}

/**
 * @overload
 * @param {Points} X @param {Points} Y @param {number} [k]
 * @returns {number}
 */
/**
 * @overload
 * @param {Points} X @param {Points} Y @param {ArrayLike<number>} k
 * @returns {Float64Array}
 */
/**
 * Continuity of embedding Y of X, trustworthiness with the roles swapped.
 * @param {Points} X @param {Points} Y @param {number | ArrayLike<number>} [k]
 * @returns {number | Float64Array}
 */
export function continuity(X, Y, k = 5) {
  return local(Y, X, k, 'trustworthiness');
}

/**
 * @overload
 * @param {Points} X @param {Points} Y @param {number} [k]
 * @returns {number}
 */
/**
 * @overload
 * @param {Points} X @param {Points} Y @param {ArrayLike<number>} k
 * @returns {Float64Array}
 */
/**
 * Mean fraction of the k nearest neighbors in X retained in Y. One k or an array, 1 <= k < N.
 * @param {Points} X @param {Points} Y @param {number | ArrayLike<number>} [k]
 * @returns {number | Float64Array}
 */
export function knnRecall(X, Y, k = 5) {
  return local(X, Y, k, 'knnRecall');
}

/**
 * @overload
 * @param {Points} X @param {Points} Y @param {number} [k]
 * @returns {number}
 */
/**
 * @overload
 * @param {Points} X @param {Points} Y @param {ArrayLike<number>} k
 * @returns {Float64Array}
 */
/**
 * Local continuity meta-criterion, k-NN recall minus k / (N - 1). One k or an array, 1 <= k < N.
 * @param {Points} X @param {Points} Y @param {number | ArrayLike<number>} [k]
 * @returns {number | Float64Array}
 */
export function lcmc(X, Y, k = 5) {
  return local(X, Y, k, 'lcmc');
}

/**
 * @overload
 * @param {Points} X @param {Points} Y @param {number} [k]
 * @returns {Scores<number>}
 */
/**
 * @overload
 * @param {Points} X @param {Points} Y @param {ArrayLike<number>} k
 * @returns {Scores<Float64Array>}
 */
/**
 * Trustworthiness, continuity, k-NN recall and LCMC in one pass.
 * Each value is a number for one k or a Float64Array in the supplied order
 * for several. Each k must satisfy 1 <= k < N / 2.
 * @param {Points} X @param {Points} Y @param {number | ArrayLike<number>} [k]
 * @returns {Scores<number> | Scores<Float64Array>}
 */
export function neighborhoodScores(X, Y, k = 5) {
  return local(X, Y, k, 'all');
}

function points(Z, name) {
  const stored = STORED.get(Z);
  if (stored) return stored;
  const M = matrix(Z, name);
  return { n: M.rows, M };
}

function pair(X, Y) {
  const a = points(X, 'X'), b = points(Y, 'Y');
  if (a.n !== b.n) throw new RangeError('X and Y must have the same number of rows');
  return [a, b];
}

function neighborCounts(k, n, penalize) {
  // Check each entry, including sparse holes, before copying any array.
  const list = isList(k) ? k : [k];
  if (!list.length) throw new RangeError('k must be a number or a non-empty array of numbers');
  for (let e = 0; e < list.length; e++) {
    checkInt(list[e], 'k', 1);
    if (penalize && 2 * list[e] >= n) throw new RangeError('k must satisfy 1 <= k < n / 2');
    if (list[e] >= n) throw new RangeError('k must satisfy 1 <= k < n');
  }
  return list;
}

/** Squared distances from i, excluding the query itself. */
function distances(M, i, out) {
  rowSqdist(M.data, i * M.cols, M.data, M.rows, M.cols, out, 0);
  out[i] = Infinity;
  return out;
}

function row(a, i, buffer) {
  return a.data ? a.data.subarray(i * a.n, (i + 1) * a.n) : distances(a.M, i, buffer);
}

// Stable insertion in index order. A single top list serves every smaller k.
function nearest(d, out) {
  const top = out.length;
  let size = 0, limit = Infinity;
  for (let j = 0; j < d.length; j++) {
    if (d[j] >= limit) continue;
    let p = Math.min(size, top - 1);
    while (p > 0 && d[out[p - 1]] > d[j]) out[p] = out[p - 1], p--;
    out[p] = j;
    size = Math.min(size + 1, top);
    if (size === top) limit = d[out[top - 1]];
  }
  return out;
}

// Prepared spaces keep the largest list. Raw input uses just one row of scratch space.
function neighborRows(a, top) {
  if (!a.data) {
    const buffer = new Int32Array(top);
    return (i, d) => nearest(d, buffer);
  }
  if (!a.neighbors || a.top < top) {
    const indices = new Int32Array(a.n * top);
    for (let i = 0; i < a.n; i++) nearest(row(a, i, null), indices.subarray(i * top, (i + 1) * top));
    a.neighbors = indices;
    a.top = top;
  }
  return i => a.neighbors.subarray(i * a.top, i * a.top + top);
}

// Sort just the requested neighbors in the other space. Count each point
// at the first neighbor it precedes in (distance, index) order. Prefix
// sums then give all their ranks in one pass over the row.
function rankPenalties(top, ks) {
  const order = Int32Array.from({ length: top }, (_, i) => i);
  const targets = new Float64Array(top), counts = new Int32Array(top);
  return (d, neighbors, penalty, hits) => {
    if (top > 1) {
      order.sort((a, b) => d[neighbors[a]] - d[neighbors[b]] || neighbors[a] - neighbors[b]);
    }
    for (let i = 0; i < top; i++) targets[i] = d[neighbors[order[i]]];
    const last = neighbors[order[top - 1]], limit = d[last];
    counts.fill(0);
    for (let j = 0; j < d.length; j++) {
      const v = d[j];
      if (v > limit || (v === limit && j >= last)) continue;
      let lo = 0, hi = top - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (v < targets[mid] || (v === targets[mid] && j < neighbors[order[mid]])) hi = mid;
        else lo = mid + 1;
      }
      counts[lo]++;
    }
    let rank = 1;
    for (let i = 0; i < top; i++) {
      const r = order[i];
      rank += counts[i];
      for (let e = 0; e < ks.length; e++) if (r < ks[e]) penalty[e] += Math.max(rank - ks[e], 0);
      if (hits && rank <= top) hits[Math.max(rank, r + 1)]++;
    }
  };
}

function local(X, Y, k, metric) {
  const [a, b] = pair(X, Y), n = a.n;
  const both = metric === 'all', penalize = both || metric === 'trustworthiness';
  const list = neighborCounts(k, n, penalize);
  const ks = Array.from(new Set(list)), top = ks.reduce((a, b) => Math.max(a, b));
  const trust = ks.map(() => 0), cont = ks.map(() => 0);
  const hits = new Float64Array(top + 1);
  const ax = both || !penalize ? neighborRows(a, top) : null, by = neighborRows(b, top);
  const x = new Float64Array(n), y = new Float64Array(n);
  const positions = penalize ? null : new Int32Array(n);
  const addPenalties = penalize ? rankPenalties(top, ks) : null;
  for (let i = 0; i < n; i++) {
    const da = row(a, i, x), db = row(b, i, y), ny = by(i, db);
    if (addPenalties) {
      addPenalties(da, ny, trust, both ? hits : null);
      if (both) addPenalties(db, ax(i, da), cont, null);
    } else {
      const nx = ax(i, da);
      for (let j = 0; j < top; j++) positions[nx[j]] = j + 1;
      for (let j = 0; j < top; j++) {
        const rank = positions[ny[j]];
        if (rank) hits[Math.max(rank, j + 1)]++;
      }
      for (let j = 0; j < top; j++) positions[nx[j]] = 0;
    }
  }
  function result(fn) {
    if (!isList(k)) return fn(ks[0], 0);
    const values = new Map(ks.map((q, i) => [q, fn(q, i)]));
    return Float64Array.from(list, q => values.get(q));
  }
  const score = penalty => result((q, e) => 1 - 2 * penalty[e] / (n * q * (2 * n - 3 * q - 1)));
  if (metric === 'trustworthiness') return score(trust);
  for (let j = 1; j <= top; j++) hits[j] += hits[j - 1];
  const recall = q => hits[q] / (n * q), adjusted = q => recall(q) - q / (n - 1);
  if (metric === 'knnRecall') return result(recall);
  if (metric === 'lcmc') return result(adjusted);
  return { trustworthiness: score(trust), continuity: score(cont), knnRecall: result(recall), lcmc: result(adjusted) };
}

/** Centered average ranks. The group [lo, hi) has centered rank (lo+hi-n)/2. */
function midranks(values) {
  const n = values.length, order = new Uint32Array(n), ranks = new Float64Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((i, j) => values[i] - values[j]);
  if (n < 2 || values[order[0]] === values[order[n - 1]]) {
    throw new RangeError('Spearman correlation requires at least two distinct distances per space');
  }
  for (let lo = 0; lo < n;) {
    let hi = lo + 1;
    while (hi < n && values[order[hi]] === values[order[lo]]) hi++;
    const rank = (lo + hi - n) / 2;
    for (let i = lo; i < hi; i++) ranks[order[i]] = rank;
    lo = hi;
  }
  return ranks;
}

function correlation(a, b) {
  let aa = 0, bb = 0, ab = 0;
  for (let i = 0; i < a.length; i++) {
    aa += a[i] * a[i];
    bb += b[i] * b[i];
    ab += a[i] * b[i];
  }
  return Math.max(-1, Math.min(1, ab / Math.sqrt(aa * bb)));
}

// Strict upper triangle in row order. Squared distances have the same ranks.
function pairRanks(a, pairs = null) {
  if (!pairs && a.ranks) return a.ranks;
  const { n, M } = a, values = new Float64Array(n * (n - 1) / 2);
  let offset = 0;
  for (let i = 0; i < n - 1; i++) {
    if (a.data) values.set(a.data.subarray(i * n + i + 1, (i + 1) * n), offset);
    else rowSqdist(M.data, i * M.cols, M.data.subarray((i + 1) * M.cols), n - i - 1, M.cols, values, offset);
    offset += n - i - 1;
  }
  // Unreachable pairs change the population, so rank the subset from scratch.
  if (pairs) return midranks(Float64Array.from(pairs, i => values[i]));
  const ranks = midranks(values);
  if (a.data) a.ranks = ranks;
  return ranks;
}

/**
 * Spearman correlation of Euclidean distances of all unordered pairs in X
 * and Y. Ties get average ranks. Constant distances have no correlation.
 * @param {Points} X @param {Points} Y
 * @returns {number}
 */
export function distanceSpearman(X, Y) {
  const [a, b] = pair(X, Y);
  return correlation(pairRanks(a), pairRanks(b));
}

/**
 * Spearman correlation of distances between class means. Supply original
 * points and one label per row, with at least three classes.
 * @param {import('./core.js').MatrixLike} X
 * @param {import('./core.js').MatrixLike} Y
 * @param {Labels} labels
 * @returns {number}
 */
export function centroidSpearman(X, Y, labels) {
  const a = matrix(X), b = matrix(Y, 'Y');
  if (a.rows !== b.rows) throw new RangeError('X and Y must have the same number of rows');
  if (!isList(labels)) throw new TypeError('labels must be arrays');
  if (labels.length !== a.rows) throw new RangeError('labels must have one label per row');
  checkLabels(labels);
  const { codes, counts } = encode(labels);
  if (counts.length < 3) throw new RangeError('centroidSpearman requires at least three classes');
  function means({ data, rows, cols }) {
    const sums = new Float64Array(counts.length * cols);
    for (let i = 0; i < rows; i++) {
      const offset = codes[i] * cols;
      for (let j = 0; j < cols; j++) sums[offset + j] += data[i * cols + j];
    }
    for (let c = 0; c < counts.length; c++) {
      for (let j = 0; j < cols; j++) sums[c * cols + j] /= counts[c];
    }
    return { data: sums, rows: counts.length, cols };
  }
  return distanceSpearman(means(a), means(b));
}

// Undirected union, with Euclidean edge lengths (including zero for duplicates).
function graph(a, k) {
  const edges = Array.from({ length: a.n }, () => new Map());
  const near = neighborRows(a, k), buffer = new Float64Array(a.n);
  for (let i = 0; i < a.n; i++) {
    const d = row(a, i, buffer);
    for (const j of near(i, d)) {
      const w = Math.sqrt(d[j]);
      edges[i].set(j, w);
      edges[j].set(i, w);
    }
  }
  // Pack each row for the many shortest-path scans.
  return edges.map(e => ({ index: Int32Array.from(e.keys()), length: Float64Array.from(e.values()) }));
}

// Dijkstra with an indexed binary heap. One entry per vertex and the same
// scratch space for every source. Only the upper triangle is retained.
function shortestPaths(edges) {
  const n = edges.length, paths = new Float64Array(n * (n - 1) / 2);
  const d = new Float64Array(n), heap = new Int32Array(n), position = new Int32Array(n);
  let offset = 0;
  for (let source = 0; source < n - 1; source++) {
    d.fill(Infinity);
    position.fill(-1);
    d[source] = 0;
    heap[0] = source;
    let size = 1;
    while (size) {
      const i = heap[0], tail = heap[--size];
      if (size) {
        let p = 0;
        while (2 * p + 1 < size) {
          let c = 2 * p + 1;
          if (c + 1 < size && d[heap[c + 1]] < d[heap[c]]) c++;
          if (d[tail] <= d[heap[c]]) break;
          position[heap[c]] = p;
          heap[p] = heap[c];
          p = c;
        }
        heap[p] = tail;
        position[tail] = p;
      }
      const { index, length } = edges[i];
      for (let e = 0; e < index.length; e++) {
        const j = index[e], distance = d[i] + length[e];
        if (distance >= d[j]) continue;
        d[j] = distance;
        let p = position[j] < 0 ? size++ : position[j];
        while (p) {
          const parent = (p - 1) >> 1;
          if (d[heap[parent]] <= distance) break;
          position[heap[parent]] = p;
          heap[p] = heap[parent];
          p = parent;
        }
        heap[p] = j;
        position[j] = p;
      }
    }
    paths.set(d.subarray(source + 1), offset);
    offset += n - source - 1;
  }
  return paths;
}

function geodesicRanks(a, k) {
  if (a.geodesic?.k === k) return a.geodesic;
  const paths = shortestPaths(graph(a, k));
  let count = 0;
  for (let i = 0; i < paths.length; i++) if (Number.isFinite(paths[i])) count++;
  const pairs = count === paths.length ? null : new Uint32Array(count);
  if (pairs) {
    let p = 0;
    for (let i = 0; i < paths.length; i++) {
      if (Number.isFinite(paths[i])) {
        pairs[p] = i;
        paths[p++] = paths[i];
      }
    }
  }
  const result = { k, pairs, ranks: midranks(paths.subarray(0, count)) };
  if (a.data) a.geodesic = result;
  return result;
}

/**
 * DEMaP (Moon et al., 2019). Spearman correlation between shortest-path
 * distances on the undirected Euclidean k-NN graph of X and Euclidean
 * distances in Y for reachable pairs. Supply one k, 1 <= k < N.
 * @param {Points} X @param {Points} Y @param {number} [k]
 * @returns {number}
 */
export function demap(X, Y, k = 10) {
  const [a, b] = pair(X, Y);
  const { pairs, ranks } = geodesicRanks(a, checkInt(k, 'k', 1, a.n - 1));
  return correlation(ranks, pairRanks(b, pairs));
}

const LABEL_TYPES = new Set(['number', 'string', 'boolean', 'bigint']);

function checkLabels(labels) {
  // Every label, holes of a sparse array too, is checked before anything is
  // allocated for n of them. A label is a value, as in Python's 1-D labels:
  // an array or object would be compared by identity, each a cluster of its own.
  // One kind per labeling, as Python's arrays hold: Python would read [0, '0']
  // as two equal strings and [true, 1] as two equal integers.
  for (let i = 0; i < labels.length; i++) {
    if (!LABEL_TYPES.has(typeof labels[i])) throw new TypeError('labels must hold numbers, strings or booleans');
    if (typeof labels[i] !== typeof labels[0]) throw new TypeError('labels must be values of one kind: numbers, strings or booleans');
  }
}

function encode(labels) {
  const n = labels.length;
  const ids = new Map(), codes = new Int32Array(n), counts = [];
  for (let i = 0; i < n; i++) {
    let id = ids.get(labels[i]);
    if (id === undefined) ids.set(labels[i], (id = counts.length)), counts.push(0);
    codes[i] = id;
    counts[id]++;
  }
  return { codes, counts };
}

function contingency(labelsTrue, labelsPred) {
  // Arrays only: the length of anything else would size the encoding unchecked.
  if (!isList(labelsTrue) || !isList(labelsPred)) throw new TypeError('labels must be arrays');
  const n = labelsTrue.length;
  if (n !== labelsPred.length) throw new RangeError('labels must have equal length');
  checkLabels(labelsTrue);
  checkLabels(labelsPred);
  const u = encode(labelsTrue), v = encode(labelsPred), kb = v.counts.length, cells = new Map();
  for (let i = 0; i < n; i++) {
    const key = u.codes[i] * kb + v.codes[i];
    cells.set(key, (cells.get(key) ?? 0) + 1);
  }
  return { n, a: u.counts, b: v.counts, cells };
}

function entropy(counts, n) {
  return -counts.reduce((s, c) => s + (c / n) * Math.log(c / n), 0);
}

/**
 * E[MI] under the hypergeometric model, grouped by distinct marginal sizes.
 * Each sum runs over n_ij within sqrt(35 min(x, y)) of its mean x y / n; by
 * Hoeffding's inequality the mass outside is below 2 exp(-70), so the result
 * equals the full sum to rounding.
 */
function expectedMutualInformation(n, a, b) {
  const histogram = counts => counts.reduce((m, c) => m.set(c, (m.get(c) ?? 0) + 1), new Map());
  const ha = histogram(a), hb = histogram(b);
  const lf = new Float64Array(n + 1); // log t! for t = 0..n, looked up below
  for (let t = 0; t <= n; t++) lf[t] = lgamma(t + 1);
  let emi = 0;
  for (const [x, cx] of ha) for (const [y, cy] of hb) {
    const base = lf[x] + lf[y] + lf[n - x] + lf[n - y] - lf[n];
    const mean = (x * y) / n, width = Math.sqrt(35 * Math.min(x, y));
    const high = Math.min(x, y, Math.floor(mean + width));
    let sum = 0;
    for (let nij = Math.max(1, x + y - n, Math.ceil(mean - width)); nij <= high; nij++) {
      const logP = base - lf[nij] - lf[x - nij] - lf[y - nij] - lf[n - x - y + nij];
      sum += (nij / n) * Math.log((n * nij) / (x * y)) * Math.exp(logP);
    }
    emi += cx * cy * sum;
  }
  return emi;
}

const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
  1.5056327351493116e-7,
];

/** log Gamma(x) for x >= 0.5 (Lanczos, g = 7); here only for log-factorials, x >= 1. */
function lgamma(x) {
  x -= 1;
  let sum = LANCZOS[0];
  for (let i = 1; i < 9; i++) sum += LANCZOS[i] / (x + i);
  const t = x + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(sum);
}
