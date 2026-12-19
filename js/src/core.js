/**
 * Shared numerics: matrices, validation, distances, initialization and the
 * engine. Every iterative method runs in one loop, iterate, which repeats the
 * method's step until the prototypes stop moving; it is a generator so callers
 * can observe, pause or cancel it. The fuzzy and rough c-means use the
 * standard step lloyd, D = ||x_i - v_c||^2 -> U = assign(D) -> V = update(U);
 * k-means (with Hamerly's bounds) and the maps, whose iterations have other
 * shapes, supply their own steps.
 */

/** @typedef {{ data: Float64Array, rows: number, cols: number }} Matrix */
/** @typedef {ArrayLike<number>[] | Matrix} MatrixLike Rows (arrays or typed arrays of numbers), or a matrix. */
/**
 * For clusterings, STVQ and SOM-OLP, labels and membership come from the last
 * assignment step, i.e. for the prototypes before the final update; they
 * coincide at a fixed point. For som and batchSom, labels are the
 * best-matching units of the final prototypes.
 * @typedef {object} Result
 * @property {Matrix} centers (K, D) prototypes.
 * @property {Int32Array} labels strongest membership (nearest prototype for kmeans, best-matching unit for som and batchSom).
 * @property {Matrix | null} membership (N, K) memberships; null for hard methods.
 * @property {number} nIter iterations performed (epochs for SOMs).
 * @property {StopReason | null} stopReason the stopping rule that holds at this iteration, under the
 *   run's own settings: 'tol' (no prototype coordinate moved more than tol times the RMS radius of the
 *   data; with tol 0, none moved at all; for apply.somOlp, no membership changed by more than tol),
 *   'schedule' (som and batchSom: every epoch has run; the other apply functions: their one assignment
 *   has run) or 'limit' (maxIter reached without 'tol'); null in a Progress result where none holds.
 *   It says nothing about the quality of the result.
 * @property {Float64Array} history the objective at each assignment, one per iteration; empty for rcm, rmcm, rscm,
 *   som and batchSom, which have none.
 * @property {Matrix | null} embedding (N, Q) map coordinates for SOMs: the unit coordinates of the
 *   labels for som and batchSom, membership times unit coordinates for somOlp.
 *   STVQ uses the former by default and the latter with continuous: true.
 * @property {Matrix | null} unitCoordinates (K, Q) coordinates of a map's units as the run used them,
 *   not normalized: (row, col) on a rectangular grid, unit j = row * cols + col, or the coordinates
 *   given; row j of centers is the prototype of unit j. null for clusterings.
 */
/** @typedef {'tol' | 'schedule' | 'limit'} StopReason */
/**
 * Yielded after every iteration (epoch for SOMs); result() is the Result of
 * the run at this iteration: the one it would return had it stopped there,
 * with the stopReason that holds there under the run's own settings (null
 * while none does and the run goes on). It shares no arrays with the run, so
 * changing it leaves the iterations that follow unchanged. Passing rows to the
 * generator's next(X) runs the following iterations on them.
 * @typedef {{ iteration: number, result: () => Result }} Progress
 */

/** Smallest positive normal float64. */
export const TINY = 2.2250738585072014e-308;
// "Ordinary scale": row norms below 1e150 keep every squared distance between
// data, prototypes and grid points (~1e301 at most) far from float64 overflow,
// and some feature spanning at least 1e-150 (unless all rows are equal) keeps
// the squared distances of the data from underflowing to zero.
export const MAX_SQ_NORM = 1e300;
const MIN_SPAN = 1e-150;

/**
 * Copy rows or a {data, rows, cols} matrix into a validated Float64 matrix
 * that is finite, non-empty and of ordinary scale.
 * @param {MatrixLike} values
 * @returns {Matrix}
 */
export function matrix(values, name = 'X') {
  /** @type {Matrix} */
  let out;
  if (Array.isArray(values)) {
    // Every row is checked before the copy is allocated, so its size never
    // exceeds that of the rows given (an object claiming a length of 1e9 is
    // not a row). Its entries must be numbers: the copy would turn null into
    // 0, so a missing value would enter the fit silently.
    const rows = values.length;
    const cols = rows ? values[0]?.length : 0;
    for (const row of values) {
      if (!isList(row)) throw new TypeError(`${name} rows must be arrays of numbers`);
      if (row.length !== cols) throw new RangeError(`${name} rows must have equal length`);
      // Every entry, holes too: every() skips the holes of a sparse array,
      // whose claimed length would then size the copy.
      for (let c = 0; c < cols; c++) if (typeof row[c] !== 'number') throw new TypeError(`${name} rows must be arrays of numbers`);
    }
    out = { data: new Float64Array(rows * cols), rows, cols };
    values.forEach((row, i) => out.data.set(row, i * cols));
  } else if (values && ArrayBuffer.isView(values.data)) {
    out = { data: Float64Array.from(values.data), rows: values.rows, cols: values.cols };
  } else {
    throw new TypeError(`${name} must be an array of rows or {data, rows, cols}`);
  }
  if (!isMatrix(out)) throw new RangeError(`${name} must be a non-empty rows x cols matrix`);
  checkScale(out, name);
  return out;
}

/**
 * Refuse a matrix that is not finite or not of ordinary scale: some row norm
 * at 1e150 or more, or a spread that is not 0 but below 1e-150 in every feature.
 * @param {Matrix} M @param {string} name @param {string} [advice]
 */
export function checkScale(M, name, advice = 'standardize it') {
  const { rows, cols, data } = M;
  const lo = new Float64Array(cols).fill(Infinity), hi = new Float64Array(cols).fill(-Infinity);
  for (let i = 0; i < rows; i++) {
    let norm = 0;
    for (let c = 0; c < cols; c++) {
      const v = data[i * cols + c];
      if (!Number.isFinite(v)) throw new RangeError(`${name} must contain only finite values`);
      norm += v * v;
      lo[c] = Math.min(lo[c], v);
      hi[c] = Math.max(hi[c], v);
    }
    if (!(norm < MAX_SQ_NORM)) throw new RangeError(`${name} is too large in scale for float64 distances; ${advice}`);
  }
  let span = 0;
  for (let c = 0; c < cols; c++) span = Math.max(span, hi[c] - lo[c]);
  if (span > 0 && span < MIN_SPAN) throw new RangeError(`${name} is too small in scale for float64 distances; ${advice}`);
}

/**
 * Whether a value is a list whose length is its own: an array or a typed
 * array, as a matrix row or a labeling must be. An object merely claiming a
 * length is not one, so no allocation is sized by it.
 * @param {unknown} value
 */
export function isList(value) {
  return Array.isArray(value) || (ArrayBuffer.isView(value) && !(value instanceof DataView));
}

/**
 * Whether M is a {data, rows, cols} matrix whose data hold exactly
 * rows x cols >= 1 values.
 * @param {any} M
 */
function isMatrix(M) {
  return Boolean(M) && ArrayBuffer.isView(M.data) && Number.isSafeInteger(M.rows) && Number.isSafeInteger(M.cols)
    && M.rows > 0 && M.cols > 0 && M.data.length === M.rows * M.cols;
}

/**
 * Rows of a matrix as plain arrays.
 * @param {Matrix} m
 * @returns {number[][]}
 */
export function toRows(m) {
  if (!isMatrix(m)) throw new TypeError('toRows needs a {data, rows, cols} matrix');
  return Array.from({ length: m.rows }, (_, i) => Array.from(m.data.subarray(i * m.cols, (i + 1) * m.cols)));
}

/**
 * Validate a safe integer in [low, high].
 * @param {number} value @param {string} name @param {number} low @param {number} [high]
 * @returns {number}
 */
export function checkInt(value, name, low, high = Infinity) {
  if (!Number.isSafeInteger(value) || value < low || value > high) {
    throw new RangeError(`${name} must be an integer ${high === Infinity ? `>= ${low}` : `in [${low}, ${high}]`}`);
  }
  return value;
}

/**
 * Validate a finite number >= low (> low when strict).
 * @param {number} value @param {string} name @param {number} [low] @param {boolean} [strict]
 * @returns {number}
 */
export function checkNumber(value, name, low = -Infinity, strict = false) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < low || (strict && value === low)) {
    throw new RangeError(`${name} must be a finite number${low === -Infinity ? '' : ` ${strict ? '>' : '>='} ${low}`}`);
  }
  return value;
}

/**
 * Validate a boolean: a string such as 'false' is truthy.
 * @param {boolean} value @param {string} name
 * @returns {boolean}
 */
export function checkBoolean(value, name) {
  if (typeof value !== 'boolean') throw new RangeError(`${name} must be a boolean`);
  return value;
}

/**
 * Reject the options a function does not take, as Python rejects an unknown
 * keyword: an ignored option (max_iter, the Python name of maxIter) would
 * leave its default in force without a word.
 * @param {object} unknown the options left after the known ones are destructured
 */
export function rejectUnknown(unknown) {
  const [name] = Object.keys(unknown);
  if (name === undefined) return;
  // max_iter -> maxIter; a name such as __proto__ has no camelCase spelling.
  const camel = name.replace(/(?<=[a-z0-9])_([a-z])/g, (_, c) => c.toUpperCase());
  throw new TypeError(`unknown option ${name}${camel === name ? '' : ` (options are camelCase: ${camel})`}`);
}

/**
 * The named options of a call: an object, or none. A number or boolean where
 * the options go, such as Python's positional n_trials in
 * minimize(f, space, 20), has no keys of its own, so destructuring it would
 * run the call with every default. Only the object's own options count, as
 * rejectUnknown sees them: destructuring would also read inherited ones, so
 * an option set on Object.prototype, by any code, changed every call.
 * @template T
 * @param {T} options
 * @returns {T}
 */
export function named(options) {
  if (options === undefined) return /** @type {T} */ ({});
  if (typeof options !== 'object' || options === null || Array.isArray(options)) {
    throw new TypeError(`options must be an object of named options, not ${typeof options === 'string' ? JSON.stringify(options) : String(options)}`);
  }
  return /** @type {T} */ ({ __proto__: null, ...options });
}

/** The seed given, checked to be an integer in [0, 2^32), or a fresh one when omitted. */
export function resolveSeed(seed) {
  return seed === undefined ? (Math.random() * 2 ** 32) >>> 0 : checkInt(seed, 'seed', 0, 2 ** 32 - 1);
}

/** Seeded uniform [0, 1) generator (Mulberry32); random seed when omitted. */
export function random(seed) {
  let s = resolveSeed(seed);
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Center the columns of X; returns the centered copy and the mean. */
export function center(X) {
  const { rows: n, cols: d, data } = X;
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let f = 0; f < d; f++) mean[f] += data[i * d + f];
  for (let f = 0; f < d; f++) mean[f] /= n;
  const out = new Float64Array(data.length);
  for (let i = 0; i < n; i++) for (let f = 0; f < d; f++) out[i * d + f] = data[i * d + f] - mean[f];
  return { X: { data: out, rows: n, cols: d }, mean };
}

/** A copy of a matrix. */
export function copyMatrix(M) {
  return { data: M.data.slice(), rows: M.rows, cols: M.cols };
}

/** Add a row vector to every row (new matrix). */
export function shift(M, v) {
  const data = M.data.slice();
  for (let i = 0; i < data.length; i++) data[i] += v[i % M.cols];
  return { data, rows: M.rows, cols: M.cols };
}

/**
 * Squared distances from the row of x at offset a to the k rows of c (row
 * length d), written to out from offset o, from direct differences. One pass
 * over the row serves four centers, then two, then one: their sums advance
 * side by side instead of each waiting on its own last addition, which
 * makes the loop up to 1.9x faster, and each sum still runs over the
 * features in order, so the distances are those of one center at a time,
 * bit for bit.
 * @param {Float64Array} x @param {number} a @param {Float64Array} c
 * @param {number} k @param {number} d @param {Float64Array} out @param {number} o
 */
export function rowSqdist(x, a, c, k, d, out, o) {
  let j = 0;
  for (; j + 4 <= k; j += 4) {
    const b0 = j * d, b1 = b0 + d, b2 = b1 + d, b3 = b2 + d;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (let f = 0; f < d; f++) {
      const v = x[a + f], t0 = v - c[b0 + f], t1 = v - c[b1 + f], t2 = v - c[b2 + f], t3 = v - c[b3 + f];
      s0 += t0 * t0, s1 += t1 * t1, s2 += t2 * t2, s3 += t3 * t3;
    }
    out[o + j] = s0, out[o + j + 1] = s1, out[o + j + 2] = s2, out[o + j + 3] = s3;
  }
  if (j + 2 <= k) {
    const b0 = j * d, b1 = b0 + d;
    let s0 = 0, s1 = 0;
    for (let f = 0; f < d; f++) {
      const v = x[a + f], t0 = v - c[b0 + f], t1 = v - c[b1 + f];
      s0 += t0 * t0, s1 += t1 * t1;
    }
    out[o + j] = s0, out[o + j + 1] = s1;
    j += 2;
  }
  if (j < k) {
    const b0 = j * d;
    let s0 = 0;
    for (let f = 0; f < d; f++) {
      const t0 = x[a + f] - c[b0 + f];
      s0 += t0 * t0;
    }
    out[o + j] = s0;
  }
}

/** Squared Euclidean distances (N, K) from direct differences. */
export function sqdist(X, C) {
  const { rows: n, cols: d } = X, k = C.rows, out = new Float64Array(n * k);
  for (let i = 0; i < n; i++) rowSqdist(X.data, i * d, C.data, k, d, out, i * k);
  return { data: out, rows: n, cols: k };
}

/**
 * Index of the nearest row of C for each row of X, ties to the lowest index:
 * argminRows(sqdist(X, C)) without the (N, K) matrix.
 */
export function nearest(X, C) {
  const { rows: n, cols: d } = X, k = C.rows, dist = new Float64Array(k), out = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    rowSqdist(X.data, i * d, C.data, k, d, dist, 0);
    let best = Infinity;
    for (let j = 0; j < k; j++) if (dist[j] < best) best = dist[j], out[i] = j;
  }
  return out;
}

/** Index of the smallest entry per row; ties go to the lowest index. */
export function argminRows(D) {
  const { rows: n, cols: k, data } = D, out = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let j = 1; j < k; j++) if (data[i * k + j] < data[i * k + best]) best = j;
    out[i] = best;
  }
  return out;
}

/** Index of the largest entry per row. */
export function argmaxRows(U) {
  const { rows: n, cols: k, data } = U, out = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let j = 1; j < k; j++) if (data[i * k + j] > data[i * k + best]) best = j;
    out[i] = best;
  }
  return out;
}

/**
 * Memberships p_ij proportional to exp(-c_ij / T), and the sum of the rows'
 * soft minima c_min - T log sum_j exp(-(c_ij - c_min) / T). A soft minimum
 * equals sum_j p_ij c_ij + T p_ij log p_ij at these memberships, the
 * entropy-regularized objective; it comes from the row minima and sums that
 * the normalization computes. Each row's minimum is subtracted before the
 * division, so every exponent lies in [-inf, 0] and any T > 0, however small
 * against the costs, gives finite memberships: the hard ones of its limit. A
 * huge T leaves the objective, about -N T log K, beyond float64, which throws
 * an error naming the temperature (name).
 * @param {Matrix} C @param {number} temperature @param {string} name
 * @returns {{ U: Matrix, value: number }}
 */
export function softmin(C, temperature, name) {
  const { rows: n, cols: k, data: c } = C, out = new Float64Array(n * k);
  let value = 0;
  for (let i = 0; i < n; i++) {
    let low = Infinity, sum = 0;
    for (let j = 0; j < k; j++) low = Math.min(low, c[i * k + j]);
    for (let j = 0; j < k; j++) sum += out[i * k + j] = Math.exp(-(c[i * k + j] - low) / temperature);
    for (let j = 0; j < k; j++) out[i * k + j] /= sum;
    value += low - temperature * Math.log(sum);
  }
  if (!Number.isFinite(value)) throw new RangeError(`${name} = ${temperature} is too large: the objective overflows float64`);
  return { U: { data: out, rows: n, cols: k }, value };
}

/** Map every entry (new matrix). */
export function mapMatrix(M, fn) {
  // A plain loop: TypedArray callbacks (map, reduce, forEach) are several times slower.
  const out = new Float64Array(M.data.length);
  for (let i = 0; i < out.length; i++) out[i] = fn(M.data[i], i);
  return { data: out, rows: M.rows, cols: M.cols };
}

/** Means of X weighted by the columns of W; columns without mass keep V. */
export function weightedMean(X, W, V) {
  const { sums, mass } = weightedSums(X, W);
  return divide(sums, mass, V);
}

/** Per-unit sums and masses before division, for maps that smooth both. */
export function weightedSums(X, W) {
  const { rows: n, cols: d } = X, k = W.cols, sums = new Float64Array(k * d), mass = new Float64Array(k);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < k; j++) {
      const w = W.data[i * k + j];
      if (w === 0) continue;
      mass[j] += w;
      for (let f = 0; f < d; f++) sums[j * d + f] += w * X.data[i * d + f];
    }
  }
  return { sums, mass };
}

/** Per-label sums of X rows and label counts. */
export function labelSums(X, labels, k) {
  const d = X.cols, sums = new Float64Array(k * d), counts = new Float64Array(k);
  for (let i = 0; i < labels.length; i++) {
    const j = labels[i];
    counts[j]++;
    for (let f = 0; f < d; f++) sums[j * d + f] += X.data[i * d + f];
  }
  return { sums, counts };
}

/** Per-label means of X; empty labels keep V. */
export function labelMean(X, labels, V) {
  const { sums, counts } = labelSums(X, labels, V.rows);
  return divide(sums, counts, V);
}

export function divide(sums, mass, V) {
  const d = V.cols, out = V.data.slice();
  for (let j = 0; j < V.rows; j++) {
    if (mass[j] > 0) for (let f = 0; f < d; f++) out[j * d + f] = sums[j * d + f] / mass[j];
  }
  return { data: out, rows: V.rows, cols: d };
}

/**
 * Greedy k-means++ seeding (Arthur & Vassilvitskii, 2007): each new seed is the
 * best, by the resulting sum of squared distances to the nearest seed, of
 * 2 + floor(ln k) candidates drawn in proportion to that squared distance.
 */
function kmeansPlusPlus(X, k, rand) {
  const { rows: n, cols: d } = X, chosen = [Math.floor(rand() * n)], trials = 2 + Math.floor(Math.log(k));
  const row = i => ({ data: X.data.subarray(i * d, (i + 1) * d), rows: 1, cols: d });
  let closest = sqdist(X, row(chosen[0])).data;
  while (chosen.length < k) {
    let total = 0;
    for (const v of closest) total += v;
    let best = -1, bestSum = Infinity, bestClosest = closest;
    for (let trial = 0; trial < trials; trial++) {
      let i = n - 1;
      if (total > 0) {
        let target = rand() * total;
        for (let j = 0; j < n; j++) if ((target -= closest[j]) < 0) { i = j; break; }
      } else i = Math.floor(rand() * n);
      const next = sqdist(X, row(i)).data;
      let sum = 0;
      for (let j = 0; j < n; j++) sum += next[j] = Math.min(closest[j], next[j]);
      if (sum < bestSum) best = i, bestSum = sum, bestClosest = next;
    }
    chosen.push(best);
    closest = bestClosest;
  }
  const V = new Float64Array(k * d);
  chosen.forEach((i, j) => V.set(row(i).data, j * d));
  return { data: V, rows: k, cols: d };
}

/**
 * The input of an iteration: the rows centered on their mean, and the RMS
 * norm of the centered rows, the scale of tol.
 * @typedef {{ X: Matrix, mean: Float64Array, radius: number }} Data
 */

/**
 * Validate and center X as the input of an iteration.
 * @param {MatrixLike} X @param {number} [nFeatures] the feature count of the data a run started on
 * @returns {Data}
 */
export function asData(X, nFeatures) {
  const M = matrix(X);
  if (nFeatures !== undefined && M.cols !== nFeatures) {
    throw new RangeError(`X must have ${nFeatures} features, like the data the run started on`);
  }
  const { X: Xc, mean } = center(M);
  let s = 0;
  for (const v of Xc.data) s += v * v;
  return { X: Xc, mean, radius: Math.sqrt(s / Xc.rows) };
}

/**
 * The data and the initial centers (centered like the data) of a clustering.
 * k, a named init and the seed are checked before any work on the data; only
 * the bound of k by the number of rows waits for them.
 * @param {MatrixLike} X @param {number} k @param {'k-means++' | MatrixLike} [init] @param {number} [seed]
 * @param {(X: MatrixLike, nFeatures?: number) => Data} [prepare]
 * @returns {{ data: Data, V: Matrix }}
 */
export function start(X, k, init = 'k-means++', seed, prepare = asData) {
  checkInt(k, 'k', 1);
  if (typeof init === 'string' && init !== 'k-means++') throw new RangeError("init must be 'k-means++' or a (k, nFeatures) matrix");
  const rand = random(seed);
  const data = prepare(X), Xc = data.X;
  checkInt(k, 'k', 1, Xc.rows);
  if (init === 'k-means++') {
    const V = kmeansPlusPlus(Xc, k, rand);
    // Start from the seeds' cell means: a center on a data point gives that
    // point full weight, and for large m stalls there (docs/algorithms.md).
    return { data, V: labelMean(Xc, nearest(Xc, V), V) };
  }
  const V = matrix(init, 'init');
  if (V.rows !== k || V.cols !== Xc.cols) throw new RangeError(`init must have shape (${k}, ${Xc.cols})`);
  return { data, V: shift(V, data.mean.map(v => -v)) };
}

/**
 * The data, centered prototypes and fixed prototypes of an application. The
 * prototypes are copied, so the run owns them, and kept as given: the loop
 * centers them afresh for new data and puts a copy in every Result, so they
 * never drift. units, for a map, is the number of its units.
 * @param {MatrixLike} X @param {MatrixLike} centers @param {number | null} [units]
 * @param {(X: MatrixLike, nFeatures?: number) => Data} [prepare]
 * @returns {{ data: Data, V: Matrix, fixed: Matrix }}
 */
export function startFixed(X, centers, units = null, prepare = asData) {
  const fixed = matrix(centers, 'centers');
  if (units !== null && fixed.rows !== units) throw new RangeError(`centers must have ${units} rows, one per unit`);
  const data = prepare(X);
  if (fixed.cols !== data.X.cols) throw new RangeError(`centers must have ${data.X.cols} columns, like X`);
  return { data, V: shift(fixed, data.mean.map(v => -v)), fixed };
}

/** An iteration limit >= 1, or Infinity for none (a run fed new data until it converges). */
export function checkMaxIter(value) {
  return value === Infinity ? value : checkInt(value, 'maxIter', 1);
}

/**
 * A step maps (data, prototypes, state, t) to { V, state, value }: new
 * prototypes, the state the method carries (null at first) and an objective
 * value or null. Steps read the data from their argument, never keep it.
 * @typedef {(data: Data, V: Matrix, state: any, t: number) => { V: Matrix, state: any, value: number | null }} Step
 */

/**
 * What the loop has reached: the data, prototypes, the step's state,
 * iterations, the stopping rule that holds at the last one, the objective
 * history, and the prototypes of an application as given (fixed, else null).
 * @typedef {{ data: Data, V: Matrix, state: any, nIter: number, stopReason: StopReason | null, history: Float64Array,
 *   fixed: Matrix | null }} Loop
 */

/**
 * How a method's runs end; the loop applies it. A tolerance run ends when no
 * prototype coordinate moves more than tol times the RMS radius of the data,
 * or after maxIter iterations (Infinity: no limit); a steady run measures the
 * change of the memberships instead (never at the first iteration, which has
 * nothing to compare), for prototypes held fixed while memberships still move
 * (somOlp applied); a schedule runs a fixed number of iterations (the maps'
 * epochs, or the one assignment of an application).
 * @typedef {{ kind: 'tolerance' | 'steady', tol: number, maxIter: number } | { kind: 'schedule', length: number }} Stopping
 */

/** @param {number} tol @param {number} maxIter @returns {Stopping} */
export const tolerance = (tol, maxIter) => ({ kind: 'tolerance', tol, maxIter });

/** @param {number} tol @param {number} maxIter @returns {Stopping} */
export const steady = (tol, maxIter) => ({ kind: 'steady', tol, maxIter });

/** @param {number} length @returns {Stopping} */
export const schedule = length => ({ kind: 'schedule', length });

/**
 * The stopping rule that holds after iteration t ('tol' before 'limit').
 * @param {Stopping} stopping @param {number} t @param {Matrix} V @param {Matrix} previous
 * @param {any} state @param {any} statePrevious @param {number} radius
 * @returns {StopReason | null}
 */
function reasonAt(stopping, t, V, previous, state, statePrevious, radius) {
  if (stopping.kind === 'schedule') return t === stopping.length ? 'schedule' : null;
  const [now, before, bound] = stopping.kind === 'steady'
    ? [state?.data, statePrevious?.data, stopping.tol]
    : [V.data, previous.data, stopping.tol * radius];
  if (before) {
    let move = 0;
    for (let i = 0; i < now.length; i++) move = Math.max(move, Math.abs(now[i] - before[i]));
    if (move <= bound) return 'tol';
  }
  return t === stopping.maxIter ? 'limit' : null;
}

/** Whether iteration t ends the run whatever the data: the schedule's end or the limit. */
function isLast(stopping, t) {
  return t === (stopping.kind === 'schedule' ? stopping.length : stopping.maxIter);
}

/**
 * The one loop: repeat step until the method's stopping rule ends the run.
 *
 * The data are an input of every iteration: rows passed to the generator's
 * next(X) are prepared by prepare and used from the next iteration on. The
 * prototypes carry over (shifted to the new data's centering), and so does
 * the state that keep(state, data) returns; without keep the state starts
 * again, as caches of the old data must. The schedule (t) goes on. An
 * application passes its prototypes as given (fixed), which its steps never
 * move: they are centered afresh for new data and copied into every Result,
 * so they never drift.
 *
 * A tolerance run ends when no prototype coordinate moves more than tol times
 * the RMS radius of the data and no new data arrive (tol = 0: the prototypes
 * did not move at all), or after maxIter iterations; a steady run measures the
 * change of the memberships instead; a schedule ends when its iterations are
 * complete. Each loop records the rule that holds at its iteration
 * (stopReason). It returns view(loop), the method's Result. After
 * every step it yields { iteration, result }, where result() builds the
 * Result of the run at that iteration; it costs nothing unless called and
 * stays valid as the loop goes on, because steps never modify a state they
 * have returned, and it shares no arrays with the run, because views copy the
 * state they put in a Result.
 * @param {Data} data @param {Matrix} V @param {Step} step
 * @param {{ stopping: Stopping, view: (loop: Loop) => Result,
 *   prepare?: (X: MatrixLike, nFeatures?: number) => Data, keep?: ((state: any, data: Data) => any) | null,
 *   fixed?: Matrix | null }} options
 * @returns {Generator<Progress, Result, MatrixLike | undefined>}
 */
export function* iterate(data, V, step, { stopping, view, prepare = asData, keep = null, fixed = null }) {
  const history = [];
  let state = null;
  for (let t = 1; ; t++) {
    const previous = V, statePrevious = state, next = step(data, V, state, t - 1);
    ({ V, state } = next);
    if (next.value !== null) history.push(next.value);
    const reason = reasonAt(stopping, t, V, previous, state, statePrevious, data.radius);
    const loop = { data, V, state, nIter: t, stopReason: reason, fixed }, length = history.length;
    const result = () => view({ ...loop, history: Float64Array.from(history.slice(0, length)) });
    const rows = yield { iteration: t, result };
    if (isLast(stopping, t)) return result();
    if (rows !== undefined && rows !== null) {
      const fresh = prepare(rows, V.cols);
      V = fixed ? shift(fixed, fresh.mean.map(v => -v)) : shift(V, data.mean.map((m, f) => m - fresh.mean[f]));
      state = keep ? keep(state, fresh) : null;
      data = fresh;
    } else if (reason === 'tol') return result();
  }
}

/**
 * The Result of a loop with the labels, memberships, embedding and unit
 * coordinates of its method (arrays the view has made or copied for it).
 * @param {Loop} loop @param {Int32Array} labels @param {Matrix | null} [membership] @param {Matrix | null} [embedding]
 * @param {Matrix | null} [unitCoordinates]
 * @returns {Result}
 */
export function fitted({ data, V, nIter, stopReason, history, fixed }, labels, membership = null, embedding = null, unitCoordinates = null) {
  const centers = fixed ? copyMatrix(fixed) : shift(V, data.mean);
  return { centers, labels, membership, nIter, stopReason, history, embedding, unitCoordinates };
}

/** The standard update: the means of the data weighted by the memberships. */
export function means(data, U, V) {
  return weightedMean(data.X, U, V);
}

/** The update of an application: the prototypes stay where they are. */
export function unchanged(data, U, V) {
  return V;
}

/**
 * The standard step: D = ||x - v||^2, { U, value } = assign(data, D), V = update(data, U, V).
 * assign gives the memberships U for these distances, the step's state
 * (which the method's view reads), and the method's objective at them, one
 * history value (null for a method without one). The memberships minimize
 * the objective for the given prototypes, and the quantities that compute
 * them give its value, so it costs almost nothing. update defaults to the
 * means weighted by U.
 * @returns {Step}
 */
export function lloyd({ assign, update = means }) {
  return (data, V) => {
    const { U, value } = assign(data, sqdist(data.X, V));
    return { V: update(data, U, V), state: U, value };
  };
}

/**
 * Run a step generator to completion.
 * @template T
 * @param {Generator<Progress, T>} steps
 * @returns {T}
 */
export function run(steps) {
  for (;;) {
    const { value, done } = steps.next();
    if (done) return value;
  }
}

/**
 * Run a step generator cooperatively, yielding to the event loop about every
 * budgetMs (a finite number >= 0; 0 yields after every iteration) and
 * stopping when signal aborts. The signal is read between iterations, so an
 * abort takes effect when the current iteration ends.
 * @template T
 * @param {Generator<Progress, T>} steps
 * @param {{ signal?: AbortSignal, onProgress?: (p: Progress) => void, budgetMs?: number }} [options]
 * @returns {Promise<T>}
 */
export async function runAsync(steps, options) {
  const { signal, onProgress, budgetMs = 12, ...unknown } = named(options);
  rejectUnknown(unknown);
  checkNumber(budgetMs, 'budgetMs', 0);
  let deadline = performance.now() + budgetMs;
  try {
    for (;;) {
      signal?.throwIfAborted();
      const { value, done } = steps.next();
      if (done) return value;
      onProgress?.(/** @type {Progress} */ (value));
      if (performance.now() >= deadline) {
        await new Promise(resolve => setTimeout(resolve, 0));
        deadline = performance.now() + budgetMs;
      }
    }
  } finally {
    steps.return(undefined);
  }
}
