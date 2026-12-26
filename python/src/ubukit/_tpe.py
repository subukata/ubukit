"""Tree-structured Parzen Estimator for small mixed search spaces.

Multivariate TPE (Bergstra et al., 2011; Falkner et al., 2018): finished
trials are split into the best ``gamma`` fraction and the rest, each side is
modeled by a Parzen mixture whose components keep the dimensions of one trial
together, and the sampled candidate maximizing l(x) / g(x) is proposed.
Numeric dimensions live on [0, 1]; categorical ones use smoothed one-hot kernels.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any, TypedDict, Unpack

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from ._core import MAX_INT, check_bool, check_float, check_int, check_seed, is_boolean


class _Dimension:
    """A dimension of a search space, as uniform, loguniform, integer and choice make.

    The common base lets a type checker read a mixed space, such as
    ``{"x": uniform(0, 1), "kind": choice("a", "b")}``, as a mapping of
    dimensions rather than of ``object``.
    """

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class _Numeric(_Dimension):
    low: float
    high: float
    log: bool
    integer: bool

    def _bounds(self) -> tuple[float, float]:
        lo, hi = (self.low - 0.5, self.high + 0.5) if self.integer else (self.low, self.high)
        return (math.log(lo), math.log(hi)) if self.log else (lo, hi)

    def encode(self, x: Any) -> float:
        v = float(x) if isinstance(x, Real) and not isinstance(x, bool) else math.nan
        if not self.low <= v <= self.high or (self.integer and v != round(v)):
            kind = "an integer" if self.integer else "a number"
            raise ValueError(f"{x!r} is not {kind} in [{self.low}, {self.high}]")
        lo, hi = self._bounds()
        return ((math.log(v) if self.log else v) - lo) / (hi - lo)

    def decode(self, u: float):
        lo, hi = self._bounds()
        x = lo + float(u) * (hi - lo)
        x = math.exp(x) if self.log else x
        if self.integer:
            return int(min(max(round(x), self.low), self.high))
        return min(max(x, self.low), self.high)


@dataclass(frozen=True, slots=True)
class _Choice(_Dimension):
    options: tuple

    def encode(self, x) -> float:
        # The option itself first, as ask gives it. Then one equal to x, a
        # boolean matching only a boolean, as in JavaScript: True is not the
        # option 1. An == that gives no boolean, as for arrays, is no match.
        for i, option in enumerate(self.options):
            if option is x:
                return float(i)
        for i, option in enumerate(self.options):
            if is_boolean(option) == is_boolean(x):
                same = option == x
                if is_boolean(same) and same:
                    return float(i)
        raise ValueError(f"{x!r} is not an option")

    def decode(self, u: float):
        return self.options[int(u)]


def uniform(low: float, high: float) -> _Numeric:
    """Real values in [low, high]."""
    return _numeric(low, high, log=False, integer=False)


def loguniform(low: float, high: float) -> _Numeric:
    """Positive real values in [low, high], searched on a log scale."""
    return _numeric(low, high, log=True, integer=False)


def integer(low: int, high: int, *, log: bool = False) -> _Numeric:
    """Integers in [low, high], optionally searched on a log scale."""
    low = check_int(low, "low", -MAX_INT, MAX_INT)
    high = check_int(high, "high", low, MAX_INT)
    return _numeric(low, high, check_bool(log, "log"), True)


def choice(*options: Any) -> _Choice:
    """One of the given options (compared with ``==``; a boolean only with a boolean)."""
    if not options:
        raise ValueError("choice needs at least one option")
    return _Choice(tuple(options))


def _numeric(low, high, log, integer) -> _Numeric:
    low = check_float(low, "low", 0.0, strict=True) if log else check_float(low, "low")
    high = check_float(high, "high", low, strict=not integer)
    if not math.isfinite(high - low):
        raise ValueError("high - low must be finite")
    dim = _Numeric(low, high, log, integer)
    # Values are searched as positions between the ends, in logarithms on a
    # log scale, where ends close together can coincide.
    lo, hi = dim._bounds()
    if not lo < hi:
        raise ValueError(f"[{low}, {high}] is too narrow to search on a log scale")
    return dim


# A search space: names mapped to uniform, loguniform, integer or choice. A
# Mapping, not a dict, so that a space kept in a variable, whose values a
# type checker reads as one kind of dimension, is accepted too.
type Space = Mapping[str, _Dimension]


class _Options(TypedDict, total=False):
    """The options of TPE that minimize passes on."""

    n_startup: int
    n_candidates: int
    gamma: float


@dataclass(frozen=True, slots=True, eq=False)
class TPEResult:
    """Best trial, the full history in evaluation order, and the seed of the search."""

    best_params: dict[str, Any]
    best_value: float
    params: list[dict[str, Any]]
    values: np.ndarray
    seed: int


class TPE:
    """Ask/tell TPE minimizer.

    The proposals after each tell come from a random stream of the seed and
    the number of trials told, so a TPE with the same space, settings and
    seed, told the same trials in the same order, asks next what this one
    asked first after its last tell: a search resumes from ``result()``.

    Args:
        space: mapping of names to ``uniform``, ``loguniform``, ``integer`` or ``choice``.
        seed: random seed; ``None`` draws one, kept in ``seed``.
        n_startup: random trials before the model is used.
        n_candidates: candidates drawn from l(x) per proposal.
        gamma: fraction of trials treated as good.
    """

    def __init__(
        self,
        space: Space,
        *,
        seed: int | None = None,
        n_startup: int = 10,
        n_candidates: int = 24,
        gamma: float = 0.15,
    ) -> None:
        if not isinstance(space, Mapping) or not space:
            raise ValueError("space must be a non-empty mapping")
        self._space: dict[str, _Numeric | _Choice] = {}
        for name, dim in space.items():
            if not isinstance(dim, _Numeric | _Choice):
                raise ValueError(
                    f"space[{name!r}] must come from uniform/loguniform/integer/choice"
                )
            self._space[name] = dim
        seed = check_seed(seed)
        self._seed = (
            int(np.random.default_rng().integers(MAX_INT, endpoint=True)) if seed is None else seed
        )
        self._rng: np.random.Generator | None = None  # the trials' stream, made by ask
        self._n_startup = check_int(n_startup, "n_startup", 2)
        self._n_candidates = check_int(n_candidates, "n_candidates", 1)
        self._gamma = check_float(gamma, "gamma", 0.0, strict=True)
        if self._gamma >= 1:
            raise ValueError("gamma must be < 1")
        self._encoded: list[np.ndarray] = []
        self._params: list[dict] = []
        self._values: list[float] = []

    # The settings are read-only: a value set later would skip the checks above.
    @property
    def seed(self) -> int:
        """The random seed, given or drawn."""
        return self._seed

    @property
    def n_startup(self) -> int:
        """Random trials before the model is used."""
        return self._n_startup

    @property
    def n_candidates(self) -> int:
        """Candidates drawn from l(x) per proposal."""
        return self._n_candidates

    @property
    def gamma(self) -> float:
        """Fraction of trials treated as good."""
        return self._gamma

    def ask(self) -> dict[str, Any]:
        """Propose parameters to evaluate next."""
        if self._rng is None:
            spawn = np.random.SeedSequence(self._seed, spawn_key=(len(self._values),))
            self._rng = np.random.default_rng(spawn)
        rng = self._rng
        if len(self._values) < self.n_startup:
            u = [
                float(rng.integers(len(d.options))) if isinstance(d, _Choice) else rng.random()
                for d in self._dims
            ]
        else:
            u = self._propose(rng).tolist()
        return {name: dim.decode(x) for (name, dim), x in zip(self._space.items(), u, strict=True)}

    def tell(self, params: Mapping[str, Any], value: float) -> None:
        """Record the objective value of ``params`` (lower is better)."""
        if set(params) != set(self._space):
            raise ValueError("params must have exactly the keys of the space")
        value = check_float(value, "value")
        self._encoded.append(np.array([dim.encode(params[k]) for k, dim in self._space.items()]))
        self._params.append(dict(params))
        self._values.append(value)
        self._rng = None

    def result(self) -> TPEResult:
        if not self._values:
            raise ValueError("no trials have been told")
        best = int(np.argmin(self._values))
        return TPEResult(
            dict(self._params[best]),
            self._values[best],
            [dict(p) for p in self._params],
            np.array(self._values),
            self._seed,
        )

    @property
    def _dims(self):
        return list(self._space.values())

    def _propose(self, rng: np.random.Generator) -> np.ndarray:
        X, y = np.array(self._encoded), np.array(self._values)
        n_good = min(len(y) - 1, max(1, math.ceil(self.gamma * len(y))))
        order = np.argsort(y, kind="stable")
        good = _Parzen(X[order[:n_good]], self._dims)
        bad = _Parzen(X[order[n_good:]], self._dims)
        candidates = good.sample(rng, self.n_candidates)
        return candidates[np.argmax(good.logpdf(candidates) - bad.logpdf(candidates))]


def minimize(
    f: Callable[[dict[str, Any]], float],
    space: Space,
    n_trials: int = 100,
    *,
    seed: int | None = None,
    **options: Unpack[_Options],
) -> TPEResult:
    """Minimize ``f(params)`` over ``space`` with TPE; negate ``f`` to maximize.

    ``options`` are those of ``TPE``: ``n_startup``, ``n_candidates`` and ``gamma``.
    """
    tpe = TPE(space, seed=seed, **options)
    for _ in range(check_int(n_trials, "n_trials", 1)):
        params = tpe.ask()
        tpe.tell(params, f(params))
    return tpe.result()


class _Parzen:
    """Equal-weight mixture of one component per observation plus a wide prior:
    a truncated normal of width 1 at 0.5 on a numeric dimension, and uniform
    over the options of a categorical one."""

    def __init__(self, obs: np.ndarray, dims: list):
        m = len(obs)
        self.num = [j for j, d in enumerate(dims) if isinstance(d, _Numeric)]
        self.log_weight = -math.log(m + 1)
        # Numeric kernels: truncated normals on [0, 1] whose width is the larger
        # gap to the neighboring centers (Bergstra et al.); the prior is wide.
        self.mu = np.vstack([obs[:, self.num], np.full((1, len(self.num)), 0.5)])
        order = np.argsort(self.mu, axis=0)
        s = np.take_along_axis(self.mu, order, axis=0)
        gaps = np.diff(s, axis=0, prepend=0.0, append=1.0)
        width = np.clip(np.maximum(gaps[:-1], gaps[1:]), max(0.03, (m + 1) ** -2.0), 1.0)
        self.sigma = np.empty_like(self.mu)
        np.put_along_axis(self.sigma, order, width, axis=0)
        self.sigma[-1] = 1.0
        self.cdf_lo = ndtr(-self.mu / self.sigma)
        self.cdf_hi = ndtr((1 - self.mu) / self.sigma)
        self.log_norm = np.log(self.sigma * math.sqrt(2 * math.pi) * (self.cdf_hi - self.cdf_lo))
        # Each categorical kernel puts 1 - eps on its own option and spreads
        # eps uniformly. Store just the index of that option per observation.
        self.eps = 1.0 / (m + 1)
        self.cat = [
            (j, len(d.options), obs[:, j].astype(np.intp))
            for j, d in enumerate(dims)
            if isinstance(d, _Choice)
        ]

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        comp = rng.integers(len(self.mu), size=size)
        out = np.empty((size, len(self.num) + len(self.cat)))
        lo, hi = self.cdf_lo[comp], self.cdf_hi[comp]
        z = self.mu[comp] + self.sigma[comp] * ndtri(lo + rng.random(lo.shape) * (hi - lo))
        out[:, self.num] = np.clip(z, 0.0, 1.0)
        for j, k, own in self.cat:
            # Accumulate only the sampled components, in the original option
            # order so even draws at a rounding boundary stay reproducible.
            cum = np.full((size, k), self.eps / k)
            observed = comp < len(own)
            cum[observed, own[comp[observed]]] += 1 - self.eps
            cum[~observed] = 1.0 / k
            np.cumsum(cum, axis=1, out=cum)
            out[:, j] = np.minimum((cum < rng.random((size, 1))).sum(axis=1), k - 1)
        return out

    def logpdf(self, Z: np.ndarray) -> np.ndarray:
        t = (Z[:, None, self.num] - self.mu) / self.sigma
        L = np.sum(-0.5 * t * t - self.log_norm, axis=2)
        for j, k, own in self.cat:
            match = Z[:, j, None] == own
            L[:, :-1] += np.log(self.eps / k + (1 - self.eps) * match)
            L[:, -1] += np.log(1.0 / k)  # uniform prior
        return logsumexp(L + self.log_weight, axis=1)
