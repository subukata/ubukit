// How typed code calls UbuKit: checked by tsc in strict mode against the
// published declarations (types/, from "npm run build:types"), never run;
// "npm run check" runs it. Each @ts-expect-error marks a call that must be
// rejected; tsc reports a directive that is not needed, so a part of the API
// that loses its types (a broken JSDoc becomes `any`) fails the check, and so
// does an option missing from a function's declared options.
import * as ub from '../types/index.js';

const X = [[0, 0], [1, 1], [5, 5]];

/** @returns {number} */
export function fit() {
  return ub.fcm(X, 2, { m: 2, seed: 0 }).nIter;
}

/** The unit coordinates of the first point's unit. @returns {number[]} */
export function unitOfFirstPoint() {
  const m = ub.batchSom(X, [2, 2]), coordinates = m.unitCoordinates; // null for clusterings
  if (coordinates === null) throw new Error('a map has unit coordinates');
  return ub.toRows(coordinates)[m.labels[0]];
}

/** Trained prototypes placed on new points. @returns {ub.Result} */
export function placeNewPoints() {
  const m = ub.somOlp(X, [2, 2], { lam: 0.5, gamma: 1 });
  ub.steps.apply.fcm(X, m.centers, { m: 1.5 }).next();
  return ub.apply.somOlp(X, m.centers, [2, 2], { lam: 0.5, gamma: 1, maxIter: 50, tol: 1e-9 });
}

/** @returns {boolean} */
export function stoppedByTolerance() {
  /** @type {'tol' | 'schedule' | 'limit' | null} */
  const reason = ub.fcm(X, 2).stopReason;
  return reason === 'tol';
}

/** @returns {ub.Result} */
export function followMovingData() {
  const run = ub.steps.somOlp(X, [2, 2], { lam: 0.5, gamma: 1, maxIter: Infinity });
  run.next();
  const { value, done } = run.next(X.map(([a, b]) => [a + 1, b]));
  return done ? value : value.result();
}

/** The classes Python exports are types of the package entry. @param {ub.Progress} p @returns {ub.Result} */
export function resultOf(p) {
  return p.result();
}

/** @returns {Promise<ub.TPEResult>} */
export function search() {
  return ub.minimize(p => Number(p.x), { x: ub.uniform(0, 1) });
}

/** A search resumes from its seed and its trials. @param {ub.TPEResult} done @returns {ub.TPE} */
export function resume(done) {
  const tpe = new ub.TPE({ x: ub.uniform(0, 1) }, { seed: done.seed });
  done.params.forEach((params, i) => tpe.tell(params, done.values[i]));
  return tpe;
}

/** One Neighborhood of X scores many embeddings, at one k or several. @returns {number} */
export function scoreManyLayouts() {
  const reference = new ub.Neighborhood(X);
  const one = ub.trustworthiness(reference, X, 1);
  /** @type {Float64Array} */
  const several = ub.continuity(reference, X, [1, 1]);
  const scores = ub.neighborhoodScores(reference, X, [1, 1]);
  const recall = ub.knnRecall(reference, X, 1);
  /** @type {Float64Array} */
  const adjusted = ub.lcmc(X, reference, [1]);
  const rho = ub.distanceSpearman(reference, X) + ub.demap(reference, X, 1);
  return one + several[0] + scores.knnRecall[0] + recall + adjusted[0] + rho + ub.centroidSpearman(X, X, ['a', 'b', 'c']);
}

export async function everyOption() {
  const init = [[0, 0], [5, 5]];
  ub.kmeans(X, 2, { init, maxIter: 10, seed: 0 });
  ub.fcm(X, 2, { m: 1.5, init, maxIter: 10, tol: 1e-6, seed: 0 });
  ub.efcm(X, 2, { tau: 1, init, maxIter: 10, tol: 1e-6, seed: 0 });
  ub.rcm(X, 2, { alpha: 1.2, beta: 0.1, p: 2, init, maxIter: 10, seed: 0 });
  ub.rscm(X, 2, { delta: 1, init, maxIter: 10, maxEdges: 100, seed: 0 });
  ub.rmcm(X, 2, { delta: 1, init, maxIter: 10, maxEdges: 100, seed: 0 });
  ub.rmcm2(X, 2, { delta: 1, init, maxIter: 10, maxEdges: 100, seed: 0 });
  ub.som(X, [2, 2], { epochs: 2, sigma: 1, sigmaEnd: 0.5, lr: 0.5, lrEnd: 0.01, init: 'pca', shuffle: false, seed: 0 });
  ub.batchSom(X, [2, 2], { epochs: 2, sigma: 1, sigmaEnd: 0.5, init: 'pca' });
  ub.somOlp(X, [2, 2], { lam: 0.5, gamma: 1, init: 'pca', pcaScale: 2, maxIter: 10, tol: 1e-6 });
  ub.ami([0, 1], [1, 0], { average: 'max' });
  const space = { m: ub.uniform(1.1, 3), k: ub.integer(2, 8, { log: true }) };
  new ub.TPE(space, { seed: 0, nStartup: 5, nCandidates: 8, gamma: 0.2 });
  await ub.minimize(p => Number(p.m), space, { nTrials: 5, seed: 0, nStartup: 2, nCandidates: 8, gamma: 0.2 });
  await ub.runAsync(ub.steps.fcm(X, 2), { signal: AbortSignal.timeout(100), onProgress: p => p.result(), budgetMs: 0 });
  const C = [[0, 0], [5, 5]], W = [[0, 0], [1, 1], [4, 4], [5, 5]];
  ub.apply.kmeans(X, C);
  ub.apply.fcm(X, C, { m: 1.5 });
  ub.apply.efcm(X, C, { tau: 1 });
  ub.apply.rcm(X, C, { alpha: 1.2, beta: 0.1, p: 2 });
  ub.apply.rscm(X, C, { delta: 1, maxEdges: 100 });
  ub.apply.rmcm(X, C, { delta: 1, maxEdges: 100 });
  ub.apply.rmcm2(X, C, { delta: 1, maxEdges: 100 });
  ub.apply.som(X, W, [2, 2]);
  ub.apply.batchSom(X, W, [[0, 0], [0, 1], [1, 0], [1, 1]]);
  ub.apply.somOlp(X, W, [2, 2], { lam: 0.5, gamma: 1, maxIter: 10, tol: 1e-6 });
  ub.stvq(X, [2, 2], { sigma: 1, lam: 0.5, init: 'pca', pcaScale: 2, maxIter: 10, tol: 1e-6, continuous: true });
  ub.steps.stvq(X, undefined, { sigma: 1, lam: 0.5 });
  ub.apply.stvq(X, W, [2, 2], { sigma: 1, lam: 0.5, continuous: false });
  ub.steps.apply.stvq(X, W, [2, 2], { sigma: 1, lam: 0.5 });
  await ub.runAsync(ub.steps.apply.somOlp(X, W, [2, 2], { lam: 0.5, gamma: 1 }), { budgetMs: 0 });
}

/** Inputs the functions accept besides arrays of numbers. @returns {number} */
export function otherInputs() {
  const rows = [Float64Array.of(0, 0), Float64Array.of(1, 1), Float64Array.of(5, 5)];
  ub.som(rows, [Float64Array.of(0, 0), Float64Array.of(0, 1)], { epochs: 1 });
  return ub.fcm(rows, 2).nIter + ub.ari([true, false, true], ['a', 'b', 'a']) + ub.ami([1n, 2n, 1n], Int32Array.of(0, 1, 0));
}

export function wrongArguments() {
  // @ts-expect-error k is a number
  ub.fcm(X, '2');
  // @ts-expect-error unknown option
  ub.kmeans(X, 2, { maxIterations: 3 });
  // @ts-expect-error lam is required
  ub.steps.somOlp(X, [2, 2], { gamma: 1 });
  // @ts-expect-error the generator takes rows or matrices
  ub.steps.fcm(X, 2).next('rows');
  // @ts-expect-error unknown average
  ub.ami([0, 1], [1, 0], { average: 'median' });
  // @ts-expect-error trustworthiness takes a number of neighbors
  ub.trustworthiness(X, X, '1');
  // @ts-expect-error DEMaP accepts one neighbor count
  ub.demap(X, X, [1]);
  // @ts-expect-error scores have named fields
  ub.neighborhoodScores(X, X, 1).missing;
  // @ts-expect-error class centers require coordinates
  ub.centroidSpearman(new ub.Neighborhood(X), X, [0, 1, 2]);
  // @ts-expect-error a Neighborhood is not data to fit
  ub.fcm(new ub.Neighborhood(X), 2);
  // @ts-expect-error converged was replaced by stopReason
  ub.fcm(X, 2).converged;
  // @ts-expect-error unitCoordinates may be null
  ub.batchSom(X, [2, 2]).unitCoordinates.data;
  // @ts-expect-error apply takes no training options
  ub.apply.fcm(X, X, { maxIter: 3 });
  // @ts-expect-error apply.kmeans takes no options at all
  ub.apply.kmeans(X, X, { maxIter: 3 });
  // @ts-expect-error lam is required
  ub.apply.somOlp(X, X, [2, 2], { gamma: 1 });
  // @ts-expect-error the number of trials is an option, { nTrials: 20 }
  ub.minimize(p => Number(p.x), { x: ub.uniform(0, 1) }, 20);
  // @ts-expect-error delta is an option, { delta: 1 }
  ub.rscm(X, 2, 1);
  // @ts-expect-error delta is required
  ub.apply.rscm(X, X, {});
  // @ts-expect-error delta is an option, { delta: 1 }
  ub.rmcm(X, 2, 1);
  // @ts-expect-error delta is required
  ub.apply.rmcm(X, X, {});
  // @ts-expect-error delta is an option, { delta: 1 }
  ub.rmcm2(X, 2, 1);
  // @ts-expect-error delta is required
  ub.apply.rmcm2(X, X, {});
  // @ts-expect-error sigma is required
  ub.stvq(X, [2, 2], { lam: 1 });
  // @ts-expect-error lam is required
  ub.apply.stvq(X, X, [2, 2], { sigma: 1 });
  // @ts-expect-error continuous is boolean
  ub.steps.stvq(X, [2, 2], { sigma: 1, lam: 1, continuous: 1 });
  // @ts-expect-error m is required, as trained
  ub.apply.fcm(X, X);
  // @ts-expect-error and p
  ub.apply.rcm(X, X, { alpha: 1.2, beta: 0 });
  // @ts-expect-error the settings of a TPE are read-only
  new ub.TPE({ x: ub.uniform(0, 1) }).gamma = 0.5;
  // @ts-expect-error and so is its seed
  new ub.TPE({ x: ub.uniform(0, 1) }).seed = 1;
  // @ts-expect-error dimensions are frozen
  ub.uniform(0, 1).low = 5;
  // @ts-expect-error and so are their options
  ub.choice('a', 'b').options = ['c'];
  // @ts-expect-error labels are values
  ub.ari([[0], [1]], [[0], [1]]);
  // @ts-expect-error 'max_iter' is not a stop reason
  if (ub.fcm(X, 2).stopReason === 'max_iter') return;
}
