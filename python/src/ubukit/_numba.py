"""Numba kernels for ``engine="numba"``: compiled loops for the hot steps.

Each kernel computes what the NumPy code it replaces computes, which stays
the reference; tests/test_numba.py requires the same results. Most
transcribe that code loop for loop; where NumPy uses BLAS products, a kernel
takes direct differences instead, which agree to rounding (k-means). This
module is imported only when a caller asks for ``engine="numba"`` and caches
nothing on disk, so each kernel compiles on its first call in a process.
Parallel kernels split the work by rows whose results are independent; a
sum over rows runs in one thread, in row order, or in NumPy, so the results
do not depend on the number of threads.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

TINY = float(np.finfo(np.float64).tiny)  # as _core.TINY, a compile-time constant


@njit(cache=False)
def _row_sqdist(X, i, W, out):
    """Squared distances from row i of X to every row of W, into ``out``.

    One pass over the row serves four rows of W, then two, then one: their
    sums advance side by side instead of each waiting on its last addition,
    and each still runs over the features in order, so the distances are
    those of one row at a time, bit for bit.
    """
    k, d = W.shape
    u = 0
    while u + 4 <= k:
        a0 = a1 = a2 = a3 = 0.0
        for c in range(d):
            x = X[i, c]
            t0, t1, t2, t3 = x - W[u, c], x - W[u + 1, c], x - W[u + 2, c], x - W[u + 3, c]
            a0 += t0 * t0
            a1 += t1 * t1
            a2 += t2 * t2
            a3 += t3 * t3
        out[u], out[u + 1], out[u + 2], out[u + 3] = a0, a1, a2, a3
        u += 4
    if u + 2 <= k:
        a0 = a1 = 0.0
        for c in range(d):
            x = X[i, c]
            t0, t1 = x - W[u, c], x - W[u + 1, c]
            a0 += t0 * t0
            a1 += t1 * t1
        out[u], out[u + 1] = a0, a1
        u += 2
    if u < k:
        a0 = 0.0
        for c in range(d):
            t0 = X[i, c] - W[u, c]
            a0 += t0 * t0
        out[u] = a0


@njit(cache=False)
def som_epoch(X, W, R, order, start, steps, s0, s1, lr, lr_end):
    """One epoch of ``som``: update the prototypes W by the samples in ``order``."""
    d = X.shape[1]
    k, q = R.shape
    W = W.copy()
    dist = np.empty(k)
    for j in range(order.shape[0]):
        i = order[j]
        f = (start + j) / (steps - 1) if steps > 1 else 0.0
        s, eta = s0 ** (1.0 - f) * s1**f, lr ** (1.0 - f) * lr_end**f
        _row_sqdist(X, i, W, dist)
        bmu, best = 0, np.inf
        for u in range(k):
            if dist[u] < best:
                bmu, best = u, dist[u]
        for u in range(k):
            g = 0.0
            for c in range(q):
                t = (R[u, c] - R[bmu, c]) / s
                g += t * t
            h = eta * math.exp(-0.5 * g)
            # x - w before this unit's update: the difference its distance came from.
            for c in range(d):
                W[u, c] += h * (X[i, c] - W[u, c])
    return W


CHUNK = 256  # rows per parallel task, each with its own buffer


@njit(parallel=True, cache=False)
def hamerly_assign(X, V, labels, lower, half):
    """The assignment of ``kmeans``'s step with Hamerly's bounds, in place.

    Each point's squared distance to its center; where that does not prove
    the center nearest (it is not below the larger of ``half`` of its
    center and the point's ``lower`` bound, less 1e-9), the full search,
    which sets the label and the lower bound (the second-nearest distance).
    Returns the squared distances to the centers. Distances are direct
    differences summed over the features in order; the full search reads
    the centers transposed, so the sums of all centers advance together
    feature by feature, which vectorizes, and each keeps that order.
    """
    n, d = X.shape
    k = V.shape[0]
    VT = np.ascontiguousarray(V.T)
    own = np.empty(n)
    for c in prange((n + CHUNK - 1) // CHUNK):
        sums = np.empty(k)
        for i in range(c * CHUNK, min(n, (c + 1) * CHUNK)):
            label = labels[i]
            s = 0.0
            for f in range(d):
                t = X[i, f] - V[label, f]
                s += t * t
            bound = max(half[label], lower[i]) * (1.0 - 1e-9)
            if s >= bound * bound:
                sums[:] = 0.0
                for f in range(d):
                    x = X[i, f]
                    for j in range(k):
                        t = x - VT[f, j]
                        sums[j] += t * t
                best, second, label = np.inf, np.inf, 0
                for j in range(k):
                    if sums[j] < best:
                        best, second, label = sums[j], best, j
                    elif sums[j] < second:
                        second = sums[j]
                labels[i], lower[i], s = label, math.sqrt(second), best
            own[i] = s
    return own


@njit(cache=False)
def label_sums(X, labels, k):
    """Per-label sums of the rows of X and the label counts, as ``_core.label_sums``.

    One thread adds the rows in order, as that sparse product does.
    """
    n, d = X.shape
    sums = np.zeros((k, d))
    counts = np.zeros(k, np.int64)
    for i in range(n):
        label = labels[i]
        counts[label] += 1
        for f in range(d):
            sums[label, f] += X[i, f]
    return sums, counts


@njit(cache=False)
def fcm_memberships(D, m):
    """FCM's memberships for the squared distances D, as ``_cluster._fcm``.

    Each row's ratios d_min / d (d clipped at the smallest normal number) to
    the power 1/(m - 1), normalized. Returns them with each row's d_min and
    the sum that normalized it, from which NumPy computes the objective.
    """
    n, k = D.shape
    U, low, total = np.empty((n, k)), np.empty(n), np.empty(n)
    e = 1.0 / (m - 1.0)
    for i in prange(n):
        d_min = np.inf
        for j in range(k):
            d_min = min(d_min, max(D[i, j], TINY))
        s = 0.0
        for j in range(k):
            u = d_min / max(D[i, j], TINY)
            # NumPy's fast paths for these exponents: m = 2, 1.5 and 3.
            u = u if e == 1.0 else u * u if e == 2.0 else math.sqrt(u) if e == 0.5 else u**e
            U[i, j] = u
            s += u
        for j in range(k):
            U[i, j] /= s
        low[i], total[i] = d_min, s
    return U, low, total


@njit(cache=False)
def fcm_weights(U, scale, m):
    """The weights of FCM's update, (U / scale)^m, for the column maxima ``scale``."""
    n, k = U.shape
    W = np.empty((n, k))
    for i in prange(n):
        for j in range(k):
            w = U[i, j] / scale[j]
            W[i, j] = w * w if m == 2.0 else w**m  # NumPy's fast path
    return W


@njit(cache=False)
def softmin(C, temperature):
    """The memberships of ``_core.softmin`` for the costs C, by rows.

    Returns them with each row's minimum and the sum that normalized it, from
    which NumPy computes the objective.
    """
    n, k = C.shape
    P, low, total = np.empty((n, k)), np.empty(n), np.empty(n)
    for i in prange(n):
        c_min = np.inf
        for j in range(k):
            c_min = min(c_min, C[i, j])
        s = 0.0
        for j in range(k):
            p = math.exp((C[i, j] - c_min) / -temperature)
            P[i, j] = p
            s += p
        for j in range(k):
            P[i, j] /= s
        low[i], total[i] = c_min, s
    return P, low, total


@njit(cache=False)
def olp_costs(cost, P, Rc, rr, gamma):
    """Add SOM-OLP's latent costs to ``cost`` in place, as ``_som._olp``.

    Each point's latent position v = sum_j p_j r_j over the centered unit
    coordinates Rc, and gamma ||v - r_j||^2 by the Gram identity with the
    squared norms rr, clipped at zero, as ``_core.sqdist`` computes it.
    """
    n, k = cost.shape
    q = Rc.shape[1]
    v = np.empty(q)
    for i in range(n):
        vv = 0.0
        for c in range(q):
            s = 0.0
            for j in range(k):
                s += P[i, j] * Rc[j, c]
            v[c] = s
            vv += s * s
        for j in range(k):
            dot = 0.0
            for c in range(q):
                dot += v[c] * Rc[j, c]
            cost[i, j] += gamma * max(-2.0 * dot + vv + rr[j], 0.0)


@njit(cache=False)
def rcm_memberships(D, alpha, beta, p):
    """RCM's memberships for the squared distances D, as ``_cluster._rcm``.

    An equal share of each cluster within the row's radius
    ((alpha d_min)^p + beta^p)^(1/p), computed in scaled form.
    """
    n, k = D.shape
    U = np.empty((n, k))
    for i in prange(n):
        d_min = np.inf
        for j in range(k):
            d_min = min(d_min, math.sqrt(D[i, j]))
        a = alpha * d_min
        large, small = max(a, beta), min(a, beta)
        ratio = small / large if large > 0 else 0.0
        radius = large * (1.0 + ratio**p) ** (1.0 / p)
        count = 0
        for j in range(k):
            if math.sqrt(D[i, j]) <= radius:
                count += 1
        for j in range(k):
            U[i, j] = (1.0 if math.sqrt(D[i, j]) <= radius else 0.0) / count
    return U


@njit(cache=False)
def _distances(A, i):
    """Squared distances from row i to every row of A, by direct differences; inf at i."""
    n, d = A.shape
    out = np.empty(n)
    for j in range(n):
        s = 0.0
        for f in range(d):
            t = A[i, f] - A[j, f]
            s += t * t
        out[j] = s
    out[i] = np.inf
    return out


@njit(parallel=True, cache=False)
def trustworthiness_penalties(A, a_stored, B, b_stored, ks):
    """Per point i and each k in ks, the sum over its k nearest neighbors j in B of
    max(rank of j in A - k, 0); A stores distances and B neighbor indices when prepared.

    Neighbors and ranks follow the (distance, index) order, as in ``trustworthiness``.
    """
    n = A.shape[0]
    top = ks.max()
    penalty = np.zeros((n, ks.shape[0]), np.int64)
    for i in prange(n):
        da = A[i] if a_stored else _distances(A, i)
        nearest = np.empty(top, np.int64)
        if b_stored:
            for r in range(top):
                nearest[r] = B[i, r]
        else:
            db = _distances(B, i)
            # The top smallest of db, kept sorted by insertion: the k nearest for
            # each k are the first k.
            size = 0
            limit = np.inf
            for j in range(n):
                if db[j] >= limit:
                    continue
                p = min(size, top - 1)
                while p > 0 and db[nearest[p - 1]] > db[j]:
                    nearest[p] = nearest[p - 1]
                    p -= 1
                nearest[p] = j
                size = min(size + 1, top)
                if size == top:
                    limit = db[nearest[top - 1]]
        for r in range(top):
            j = nearest[r]
            # The compiled reduction counts predecessors directly without
            # forming a comparison matrix or copying a prepared row.
            target = da[j]
            rank = 1
            for m in range(n):
                rank += (da[m] < target) | ((da[m] == target) & (m < j))
            for q in range(ks.shape[0]):
                if r < ks[q]:
                    penalty[i, q] += max(rank - ks[q], 0)
    return penalty


@njit(parallel=True, cache=False)
def expected_mi_terms(n, av, ac, bv, bc, lf):
    """The terms of ``_expected_mutual_information``, one per distinct size in ``av``.

    ``lf[t]`` is log t! for t = 0..n.
    """
    terms = np.zeros(av.shape[0])
    for a in prange(av.shape[0]):
        x = av[a]
        for b in range(bv.shape[0]):
            y = bv[b]
            mean, width = x * y / n, math.sqrt(35 * min(x, y))
            low = max(1, x + y - n, math.ceil(mean - width))
            high = min(x, y, math.floor(mean + width))
            base = lf[x] + lf[y] + lf[n - x] + lf[n - y] - lf[n]
            total = 0.0
            for nij in range(low, high + 1):
                log_p = base - lf[nij] - lf[x - nij] - lf[y - nij] - lf[n - x - y + nij]
                total += nij / n * math.log(n * nij / (x * y)) * math.exp(log_p)
            terms[a] += ac[a] * bc[b] * total
    return terms
