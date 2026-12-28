"""Exact (epsilon, delta) accounting for the client-level local DP defense.

WHAT IS BEING PROTECTED
-----------------------
The unit of privacy is ONE CLIENT'S ENTIRE DATASET, and the guarantee holds in
the LOCAL model: the client noises its own update before transmission, so the
guarantee is against the *server itself*. That is the only granularity that
means anything here — LOKI's adversary IS the aggregator, so central DP (noise
added after aggregation) would be adding noise on the attacker's honour.

The functions below `noise_std_for_eps` are a different mechanism: per-example
DP-SGD, Poisson subsampling, RDP. They are not used by the client-level GDP
calibration above, and the GDP functions are not used by per-example DP.

Client-level DP is strictly stronger than example-level: if the server cannot
tell whether client k held dataset D or D', it certainly cannot reconstruct an
individual image out of D. So an epsilon reported here upper-bounds the
example-level epsilon that the gradient-inversion literature usually quotes.

WHY GDP AND NOT AN RDP ACCOUNTANT
---------------------------------
Every client participates in every round (fraction_fit=1.0), so there is no
subsampling amplification, and each round releases the SAME mechanism: a
Gaussian applied to an L2-clipped vector. For that setting Gaussian DP is
*exact* (Dong, Roth & Su 2022), whereas RDP would introduce conversion slack
for no reason. Composition is closed-form:

  * a Gaussian mechanism with L2 sensitivity D and per-coordinate noise std
    sigma is mu-GDP with mu = D / sigma                        (DRS Thm. 2.7)
  * T-fold composition of mu_i-GDP is sqrt(sum_i mu_i^2)-GDP   (DRS Cor. 3.3)
    => T identical rounds give mu_total = sqrt(T) * D / sigma

so the whole T-round transcript seen by the server is mu_total-GDP, and the
(eps, delta) curve of mu-GDP is closed-form (DRS Cor. 2.13):

  delta(eps) = Phi(mu/2 - eps/mu) - e^eps * Phi(-mu/2 - eps/mu)

Note this is identical to Balle & Wang's (2018) analytic Gaussian mechanism at
T = 1 — i.e. it is the tight Gaussian calibration, not the loose classical
sigma = D*sqrt(2 ln(1.25/delta))/eps, which is only valid for eps < 1 anyway
and would badly misreport the large-eps end of a sweep.

SENSITIVITY CONVENTION
----------------------
`SENSITIVITY_MULTIPLIER = 2` — neighbouring datasets are "client k's data
replaced wholesale". Both the real and the counterfactual update are clipped to
C, so ||u - u'|| <= 2C. An add/remove convention would give 1*C and therefore
roughly half the noise for the same epsilon; papers differ, so it is stated
explicitly rather than buried in a constant.
"""
from __future__ import annotations

import math

from scipy.special import binom, log_ndtr

# Neighbouring relation: replace-one-client => L2 sensitivity is 2*C.
SENSITIVITY_MULTIPLIER = 2.0


def gdp_delta(eps: float, mu: float) -> float:
    """delta(eps) for a mu-GDP mechanism. Exact; monotone increasing in mu.

    The e^eps term is evaluated in log space: a sweep that reaches eps ~ 1e6
    (which this defense needs before the model trains at all) would overflow a
    naive math.exp(eps).
    """
    if mu <= 0.0:
        return 0.0
    t1 = math.exp(log_ndtr(mu / 2.0 - eps / mu))
    log_t2 = eps + log_ndtr(-mu / 2.0 - eps / mu)
    t2 = math.exp(log_t2) if log_t2 < 700.0 else math.inf
    return max(0.0, t1 - t2)


def _bisect(fn, target: float, lo: float, hi: float, increasing: bool,
            tol: float = 1e-12, iters: int = 200) -> float:
    """Bisect fn(x) == target on [lo, hi]. fn must be monotone."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        hit = fn(mid) < target
        if hit == increasing:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, lo):
            break
    return 0.5 * (lo + hi)


def _expand(fn, target: float, start: float, increasing: bool) -> float:
    """Grow a bracket until fn crosses target. Beats a hard-coded upper bound:
    this sweep reaches eps ~ 1e24, which needs mu ~ 1e12, and a fixed ceiling
    would silently return the cap instead of the answer."""
    hi = start
    for _ in range(200):
        crossed = (fn(hi) >= target) if increasing else (fn(hi) <= target)
        if crossed:
            return hi
        hi *= 2.0
    raise RuntimeError(f"could not bracket target={target}: reached {hi}")


def mu_for_eps_delta(eps: float, delta: float) -> float:
    """Largest mu whose (eps, delta) curve still satisfies the target."""
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    # delta is increasing in mu, from 0 (mu->0) to 1 (mu->inf).
    hi = _expand(lambda m: gdp_delta(eps, m), delta, 1.0, increasing=True)
    return _bisect(lambda m: gdp_delta(eps, m), delta, 1e-12, hi, increasing=True)


def noise_multiplier_for_eps(eps: float, delta: float, rounds: int) -> float:
    """z = sigma / sensitivity needed to hit (eps, delta) over `rounds` rounds."""
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    mu_total = mu_for_eps_delta(eps, delta)
    # mu_total = sqrt(T)/z  =>  z = sqrt(T)/mu_total
    return math.sqrt(rounds) / mu_total


def noise_std_for_eps(eps: float, delta: float, rounds: int, clip: float) -> float:
    """Absolute per-coordinate Gaussian std for a target (eps, delta)."""
    if clip <= 0.0:
        raise ValueError(f"clip must be > 0, got {clip}")
    sensitivity = SENSITIVITY_MULTIPLIER * clip
    return noise_multiplier_for_eps(eps, delta, rounds) * sensitivity


def client_noise_std(z: float, clip: float) -> float:
    """Per-client Gaussian std of the implemented local mechanism.

    `_apply_client_noise` draws N(0, sigma^2) with
    sigma = noise_std_for_eps(...) = SENSITIVITY_MULTIPLIER * z * C.
    """
    if clip <= 0.0:
        raise ValueError(f"clip must be > 0, got {clip}")
    if z < 0.0:
        raise ValueError(f"noise multiplier must be >= 0, got {z}")
    return SENSITIVITY_MULTIPLIER * float(z) * float(clip)


def local_avg_noise_std(z: float, clip: float, n_clients: int) -> float:
    """Std of the mean of K independent local Gaussians: sigma / sqrt(K).

    Each client adds its own independent N(0, sigma^2 I) with
    sigma = SENSITIVITY_MULTIPLIER * z * C. FedAvg averages those K
    releases, so the aggregate noise std falls as 1/sqrt(K). Matching a
    reference noise scale therefore needs K to grow with the square of
    the z ratio.
    """
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1, got {n_clients}")
    return client_noise_std(z, clip) / math.sqrt(n_clients)


def clients_for_local_avg_noise(z_target: float, z_ref: float, n_ref: int) -> float:
    """K such that sigma(z_target)/sqrt(K) equals sigma(z_ref)/sqrt(n_ref)."""
    if n_ref < 1:
        raise ValueError(f"n_ref must be >= 1, got {n_ref}")
    if z_ref <= 0.0:
        raise ValueError(f"z_ref must be > 0, got {z_ref}")
    if z_target < 0.0:
        raise ValueError(f"z_target must be >= 0, got {z_target}")
    ratio = float(z_target) / float(z_ref)
    return float(n_ref) * ratio * ratio


def central_avg_noise_std(z: float, clip: float, n_clients: int) -> float:
    """Central-DP convention: noise added once to the aggregate mean.

    Replacing one client's clipped update changes the mean by at most
    SENSITIVITY_MULTIPLIER * C / K, so the Gaussian std is
    z * SENSITIVITY_MULTIPLIER * C / K. This is not the implemented
    mechanism; it is reported so the two conventions can be compared.
    """
    if n_clients < 1:
        raise ValueError(f"n_clients must be >= 1, got {n_clients}")
    return client_noise_std(z, clip) / float(n_clients)


def clients_for_central_avg_noise(z_target: float, z_ref: float, n_ref: int) -> float:
    """K such that z_target / K equals z_ref / n_ref (central-DP convention)."""
    if n_ref < 1:
        raise ValueError(f"n_ref must be >= 1, got {n_ref}")
    if z_ref <= 0.0:
        raise ValueError(f"z_ref must be > 0, got {z_ref}")
    if z_target < 0.0:
        raise ValueError(f"z_target must be >= 0, got {z_target}")
    return float(n_ref) * float(z_target) / float(z_ref)


# ---------------------------------------------------------------------------
# Example-level accountant: Poisson-subsampled Gaussian (RDP)
# ---------------------------------------------------------------------------
#
# One local step is one Poisson lot. Every trainable leaf is clipped to the
# same radius C. With K such leaves the concatenated per-example gradient has
# L2 sensitivity C * sqrt(K) (add/remove one example). The K layer sums, each
# noised by N(0, (z_joint * sqrt(K) * C)^2 I), are identically one subsampled
# Gaussian release of that concatenated query with noise multiplier z_joint.
# Dividing by the lot size is post-processing and is not a second query.
#
# The K layers share one Poisson draw: an example is in every layer or in
# none. Treating those K releases as K independent subsampled Gaussians, and
# composing T * K steps, is invalid and undercounts epsilon. The accountant's
# step count is the number of lots T, not T * K.
#
# The lot is a Poisson sample of the client's dataset at rate
# q = expected_lot / client_dataset_size (0.0256 for a lot of 256 out of
# 10,000). Composition is over every local step of every round, not once per
# round.
#
# RDP of the sampled Gaussian is Mironov, Talwar, Zhang (arXiv:1908.10530),
# converted to (eps, delta) with Balle et al. 2020, Theorem 21 — the same
# conversion Opacus uses. Orders include (1, 2], so the bound is tighter than
# the integer-only alpha>=2 conversion. That looser conversion is what priced
# z=0.4273 at eps=300 for 2,000 steps; it is checked below and is not the
# number this solver returns.

_RDP_CACHE: dict = {}


def _default_rdp_orders() -> list:
    fine = [1.01, 1.02, 1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5]
    coarse = list(range(3, 17)) + [20, 24, 32, 48, 64]
    return fine + coarse


def _log_add(logx: float, logy: float) -> float:
    a, b = (logx, logy) if logx < logy else (logy, logx)
    if a == -math.inf:
        return b
    return math.log1p(math.exp(a - b)) + b


def _log_sub(logx: float, logy: float) -> float:
    if logx < logy:
        raise ValueError("log_sub of a negative value")
    if logy == -math.inf:
        return logx
    if logx == logy:
        return -math.inf
    try:
        return math.log(math.expm1(logx - logy)) + logy
    except OverflowError:
        return logx


def _log_a_int(q: float, sigma: float, alpha: int) -> float:
    """log(A_alpha) for integer alpha. Mironov et al. 2019, Sec. 3.3."""
    log_a = -math.inf
    log_q = math.log(q)
    log_1q = math.log(1.0 - q)
    inv = 1.0 / (2.0 * sigma * sigma)
    log_coef = 0.0  # log C(alpha, 0)
    for i in range(alpha + 1):
        s = log_coef + i * log_q + (alpha - i) * log_1q + (i * i - i) * inv
        log_a = _log_add(log_a, s)
        if i < alpha:
            log_coef += math.log(alpha - i) - math.log(i + 1)
    return log_a


def _log_erfc(x: float) -> float:
    """log(erfc(x)) = log(2) + log_ndtr(-x * sqrt(2)). Stable for large x."""
    return math.log(2.0) + float(log_ndtr(-x * math.sqrt(2.0)))


def _log_a_frac(q: float, sigma: float, alpha: float) -> float:
    """log(A_alpha) for non-integer alpha. Mironov et al. 2019, Sec. 3.3.

    Same series as the TF-privacy / Opacus accountant: two incomplete-Gaussian
    integrals, binomial coefficients in log space, stopped once both terms
    drop below exp(-30).
    """
    log_a0, log_a1 = -math.inf, -math.inf
    log_q = math.log(q)
    log_1q = math.log(1.0 - q)
    inv = 1.0 / (2.0 * sigma * sigma)
    sqrt2_sigma = math.sqrt(2.0) * sigma
    z0 = sigma * sigma * math.log(1.0 / q - 1.0) + 0.5
    i = 0
    while True:
        coef = float(binom(alpha, i))
        if coef == 0.0:
            break
        log_coef = math.log(abs(coef))
        j = alpha - i
        log_t0 = log_coef + i * log_q + j * log_1q
        log_t1 = log_coef + j * log_q + i * log_1q
        # log(0.5 * erfc(x)), the Opacus _log_erfc reduction.
        log_e0 = math.log(0.5) + _log_erfc((i - z0) / sqrt2_sigma)
        log_e1 = math.log(0.5) + _log_erfc((z0 - j) / sqrt2_sigma)
        log_s0 = log_t0 + (i * i - i) * inv + log_e0
        log_s1 = log_t1 + (j * j - j) * inv + log_e1
        if coef > 0.0:
            log_a0 = _log_add(log_a0, log_s0)
            log_a1 = _log_add(log_a1, log_s1)
        else:
            log_a0 = _log_sub(log_a0, log_s0)
            log_a1 = _log_sub(log_a1, log_s1)
        i += 1
        if i > 100000:
            raise RuntimeError(
                "sampled-Gaussian series did not converge at "
                f"alpha={alpha}, sigma={sigma}"
            )
        if max(log_s0, log_s1) < -30.0:
            break
    return _log_add(log_a0, log_a1)


def _rdp_one(q: float, sigma: float, alpha: float) -> float:
    """RDP of one sampled-Gaussian step at order alpha."""
    if q == 0.0:
        return 0.0
    if sigma == 0.0:
        return math.inf
    if q == 1.0:
        return alpha / (2.0 * sigma * sigma)
    if float(alpha).is_integer():
        log_a = _log_a_int(q, sigma, int(alpha))
    else:
        log_a = _log_a_frac(q, sigma, alpha)
    return log_a / (alpha - 1.0)


def _eps_from_rdp(rdp: float, alpha: float, delta: float) -> float:
    """Balle et al. conversion of one RDP value to (eps, delta)-DP."""
    return (
        rdp
        - (math.log(delta) + math.log(alpha)) / (alpha - 1.0)
        + math.log((alpha - 1.0) / alpha)
    )


def subsampled_gaussian_epsilon(
    q: float, noise_multiplier: float, steps: int, delta: float,
    orders: list | None = None,
) -> tuple:
    """(eps, best_alpha) of `steps` Poisson-subsampled Gaussian releases.

    `noise_multiplier` is z = sigma / C for a query of L2 sensitivity C.
    `q` is the Poisson include probability of one example.
    """
    if not (0.0 < q <= 1.0):
        raise ValueError(f"sample rate q must be in (0, 1], got {q}")
    if noise_multiplier < 0.0:
        raise ValueError(f"noise multiplier must be >= 0, got {noise_multiplier}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if orders is None:
        orders = _default_rdp_orders()
    best_eps = math.inf
    best_alpha = orders[0]
    for alpha in orders:
        rdp = _rdp_one(q, noise_multiplier, float(alpha)) * steps
        eps = _eps_from_rdp(rdp, float(alpha), delta)
        if eps < best_eps:
            best_eps = eps
            best_alpha = float(alpha)
    return best_eps, best_alpha


def noise_multiplier_for_subsampled_gaussian(
    eps: float, delta: float, steps: int, q: float,
    orders: list | None = None,
) -> float:
    """Smallest z such that `steps` subsampled-Gaussian releases meet (eps, delta).

    Cached on (eps, delta, steps, q): every client recomputes this from public
    hyperparameters, and the search does not depend on the data.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if orders is None:
        orders = _default_rdp_orders()
    key = (float(eps), float(delta), int(steps), float(q), tuple(orders))
    hit = _RDP_CACHE.get(key)
    if hit is not None:
        return hit

    def at(z: float) -> float:
        got, _ = subsampled_gaussian_epsilon(q, z, steps, delta, orders)
        return got

    # More noise, smaller eps. Expand until the bracket contains the target.
    # lo stays infeasible (eps still too big) and hi stays feasible.
    lo = 1e-3
    if at(lo) <= eps:
        # Already under the budget at a tiny multiplier. Keep going down so a
        # very large eps does not sit on an arbitrary floor.
        hi = lo
        lo = 1e-6
        if at(lo) <= eps:
            _RDP_CACHE[key] = lo
            return lo
    else:
        hi = lo
        for _ in range(60):
            if at(hi) <= eps:
                break
            hi *= 2.0
        else:
            raise RuntimeError(
                f"no noise multiplier meets eps={eps} at q={q}, steps={steps}"
            )
    # lo is infeasible (epsilon still too large) and hi is feasible. Return hi,
    # which is the smallest feasible point in the final bracket. Returning the
    # midpoint can sit just over the budget, and jumping back to the coarse
    # expansion bound would add far too much noise.
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if at(mid) > eps:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-8 * max(1.0, lo):
            break
    z = hi
    _RDP_CACHE[key] = z
    return z


def layer_noise_multiplier(z_joint: float, n_layers: int) -> float:
    """Per-layer Gaussian multiplier for K uniformly clipped leaves.

    Independent noise N(0, (z_layer C)^2 I) on each layer sum, with
    z_layer = z_joint * sqrt(K), is one Gaussian of multiplier z_joint on
    the concatenated query of sensitivity C * sqrt(K).
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if z_joint < 0.0:
        raise ValueError(f"noise multiplier must be >= 0, got {z_joint}")
    return float(z_joint) * math.sqrt(n_layers)


def eps_for_noise_std(sigma: float, delta: float, rounds: int, clip: float) -> float:
    """Inverse of `noise_std_for_eps`: the eps a given noise std actually buys.

    Places a run described by its absolute noise std on the eps axis — provided
    a clip norm is named for it, since without one there is no bounded
    sensitivity and hence no epsilon at all.
    """
    if sigma <= 0.0:
        return math.inf
    sensitivity = SENSITIVITY_MULTIPLIER * clip
    mu_total = math.sqrt(rounds) * sensitivity / sigma
    # delta is decreasing in eps at fixed mu.
    hi = _expand(lambda e: gdp_delta(e, mu_total), delta, 1.0, increasing=False)
    return _bisect(lambda e: gdp_delta(e, mu_total), delta, 1e-9, hi, increasing=False)


if __name__ == "__main__":
    # Self-checks: each states what would be wrong if it failed.
    # 1. At T=1 the formula must reproduce Balle & Wang's analytic Gaussian
    #    mechanism. Hand-computed: D=1, sigma=1 => mu=1; delta(eps=1) =
    #    Phi(-0.5) - e*Phi(-1.5).
    from scipy.stats import norm
    want = norm.cdf(-0.5) - math.e * norm.cdf(-1.5)
    got = gdp_delta(1.0, 1.0)
    assert abs(got - want) < 1e-12, f"GDP curve wrong at mu=1: {got} vs {want}"

    # 2. Round-trip: eps -> sigma -> eps must be the identity. The large end is
    #    load-bearing, not decoration: the LOKI sweep lives at eps ~ 1e16..1e24
    #    (a trap-dominated update norm makes the honest window that expensive),
    #    and a fixed bisection ceiling silently returns the cap instead of
    #    failing, which reads as a plausible sigma.
    for eps in (0.5, 1.0, 8.0, 1e3, 1e5, 1e16, 1e20, 1e24):
        s = noise_std_for_eps(eps, 1e-5, rounds=100, clip=1.0)
        back = eps_for_noise_std(s, 1e-5, rounds=100, clip=1.0)
        assert abs(back - eps) / eps < 1e-3, f"round-trip broke: {eps} -> {s} -> {back}"

    # 2b. sigma must be strictly decreasing in eps across that whole span.
    sigmas = [noise_std_for_eps(e, 1e-5, 100, 1e6)
              for e in (1e16, 1e18, 1e20, 1e22, 1e24)]
    assert all(a > b for a, b in zip(sigmas, sigmas[1:])), f"not monotone: {sigmas}"

    # 3. More rounds must cost privacy: sigma grows as sqrt(T).
    s1 = noise_std_for_eps(8.0, 1e-5, rounds=1, clip=1.0)
    s100 = noise_std_for_eps(8.0, 1e-5, rounds=100, clip=1.0)
    assert abs(s100 / s1 - 10.0) < 1e-6, f"sqrt(T) scaling broke: {s100 / s1}"

    # 4. Sampled Gaussian, integer order 2 only. This is the conversion that
    #    priced a 2,000-step prefix at eps=300 for z=0.4273, q=256/10000,
    #    delta=1e-5. The measured value is 300.13. Training does not use this
    #    order set; the check pins the historical figure.
    q_hist = 256 / 10000
    eps_a2, alpha_a2 = subsampled_gaussian_epsilon(
        q_hist, 0.4273, 2000, 1e-5, orders=[2.0],
    )
    assert alpha_a2 == 2.0, alpha_a2
    assert abs(eps_a2 - 300.13) < 0.2, f"alpha=2 historical eps {eps_a2}"
    z_a2 = noise_multiplier_for_subsampled_gaussian(
        300.0, 1e-5, 2000, q_hist, orders=[2.0],
    )
    assert abs(z_a2 - 0.4273) < 1e-3, f"alpha=2 inverse {z_a2}"

    # 5. Tight orders, including (1, 2], are a valid upper bound and are
    #    tighter than alpha=2 in this amplification regime. Previously
    #    measured: z=0.4273, T=2000 -> eps about 81.6 at alpha 1.3.
    eps_tight, alpha_tight = subsampled_gaussian_epsilon(
        q_hist, 0.4273, 2000, 1e-5,
    )
    assert eps_tight < eps_a2, (eps_tight, eps_a2)
    assert 80.0 < eps_tight < 84.0, (eps_tight, alpha_tight)
    assert alpha_tight == 1.3, alpha_tight

    # 6. Full horizon is 100 rounds * 5 local epochs * 39 steps. The inverse
    #    must meet the budget it was asked for, and a tighter budget must
    #    ask for more noise. Previously measured: eps=30 -> z about 1.032,
    #    eps=10 -> z about 2.048.
    steps_full = 100 * 5 * 39
    z30 = noise_multiplier_for_subsampled_gaussian(30.0, 1e-5, steps_full, q_hist)
    back30, _ = subsampled_gaussian_epsilon(q_hist, z30, steps_full, 1e-5)
    assert abs(back30 - 30.0) / 30.0 < 1e-3, (z30, back30)
    assert 1.02 < z30 < 1.05, z30
    z10 = noise_multiplier_for_subsampled_gaussian(10.0, 1e-5, steps_full, q_hist)
    assert 2.00 < z10 < 2.10, z10
    assert z10 > z30
    z30_again = noise_multiplier_for_subsampled_gaussian(
        30.0, 1e-5, steps_full, q_hist,
    )
    assert z30_again == z30

    # 7. Joint Poisson accounting. K layers on one lot share one subsample
    #    draw, so they are one release of sensitivity C*sqrt(K), not K
    #    independent subsampled Gaussians. Solving z on T*K steps for
    #    eps=30 at K=49, q=256/10000, T=19500 returns z≈5.66. Using that
    #    z as the per-layer multiplier leaves joint multiplier z/sqrt(K)
    #    and actual joint epsilon ≈ 52.8 under the tight orders used here
    #    (≈ 56.4 at alpha=2), well above 30. The same invalid solve for
    #    eps=8 realises about 8.55. The valid solver uses T lots and
    #    z_layer = z_joint * sqrt(K).
    k_joint = 49
    t_joint = 19500
    z_bad30 = noise_multiplier_for_subsampled_gaussian(
        30.0, 1e-5, t_joint * k_joint, q_hist,
    )
    assert 5.64 < z_bad30 < 5.68, z_bad30
    eps_bad30, _ = subsampled_gaussian_epsilon(
        q_hist, z_bad30 / math.sqrt(k_joint), t_joint, 1e-5,
    )
    assert 52.0 < eps_bad30 < 54.0, eps_bad30
    eps_bad30_a2, _ = subsampled_gaussian_epsilon(
        q_hist, z_bad30 / math.sqrt(k_joint), t_joint, 1e-5, orders=[2.0],
    )
    assert 56.0 < eps_bad30_a2 < 57.0, eps_bad30_a2
    z_bad8 = noise_multiplier_for_subsampled_gaussian(
        8.0, 1e-5, t_joint * k_joint, q_hist,
    )
    eps_bad8, _ = subsampled_gaussian_epsilon(
        q_hist, z_bad8 / math.sqrt(k_joint), t_joint, 1e-5,
    )
    assert 8.4 < eps_bad8 < 8.7, eps_bad8
    z_joint30 = noise_multiplier_for_subsampled_gaussian(
        30.0, 1e-5, t_joint, q_hist,
    )
    z_layer30 = layer_noise_multiplier(z_joint30, k_joint)
    assert abs(z_layer30 - z_joint30 * math.sqrt(k_joint)) < 1e-12
    back_joint, _ = subsampled_gaussian_epsilon(q_hist, z_joint30, t_joint, 1e-5)
    assert abs(back_joint - 30.0) / 30.0 < 1e-3, (z_joint30, back_joint)
    z_joint8 = noise_multiplier_for_subsampled_gaussian(
        8.0, 1e-5, t_joint, q_hist,
    )
    back8, _ = subsampled_gaussian_epsilon(q_hist, z_joint8, t_joint, 1e-5)
    assert abs(back8 - 8.0) / 8.0 < 1e-3, (z_joint8, back8)

    print("dp_accounting: self-checks passed\n")
    print(f"{'eps':>10} {'mu_total':>10} {'z':>12} {'sigma/C':>12}")
    for eps in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6):
        mu = mu_for_eps_delta(eps, 1e-5)
        z = noise_multiplier_for_eps(eps, 1e-5, 100)
        print(f"{eps:>10g} {mu:>10.4g} {z:>12.4g} {2.0 * z:>12.4g}")
    print(
        f"sampled Gaussian alpha=2 prefix: eps={eps_a2:.4f} "
        f"(z=0.4273, T=2000, q={q_hist})"
    )
    print(
        f"sampled Gaussian tight prefix: eps={eps_tight:.4f} alpha={alpha_tight} "
        f"full-horizon z(eps=30)={z30:.4f} z(eps=10)={z10:.4f}"
    )
    print(
        f"invalid T*K solve: z={z_bad30:.4f} actual joint eps={eps_bad30:.4f} "
        f"(alpha=2 {eps_bad30_a2:.4f}, eps=30); z={z_bad8:.4f} "
        f"actual joint eps={eps_bad8:.4f} (eps=8)"
    )
    print(
        f"joint T-lot solve: z_joint(eps=30)={z_joint30:.4f} "
        f"z_layer={z_layer30:.4f} z_joint(eps=8)={z_joint8:.4f}"
    )

    # 8. Client-count scaling for the implemented local mechanism.
    #    Each client adds N(0, sigma^2) with sigma = 2 z C. Averaging K
    #    independent copies leaves std sigma/sqrt(K), so K grows with
    #    (z_tight / z_vac)^2. The central-DP convention (noise once on
    #    the mean) is linear in the z ratio and is checked separately.
    z_vac = noise_multiplier_for_eps(1e18, 1e-5, 100)
    z_tight = noise_multiplier_for_eps(100.0, 1e-5, 100)
    sigma_client = client_noise_std(z_tight, 1e6)
    assert abs(sigma_client - noise_std_for_eps(100.0, 1e-5, 100, 1e6)) < 1e-6
    local_std = local_avg_noise_std(z_vac, 1e6, 5)
    assert abs(local_std - (SENSITIVITY_MULTIPLIER * z_vac * 1e6) / math.sqrt(5)) < 1e-18
    k_local = clients_for_local_avg_noise(z_tight, z_vac, 5)
    k_central = clients_for_central_avg_noise(z_tight, z_vac, 5)
    assert abs(k_local - 5.0 * (z_tight / z_vac) ** 2) < 1e-6
    assert abs(k_central - 5.0 * (z_tight / z_vac)) < 1e-9
    assert k_local > k_central > 5.0
    print(
        f"client-count local: multiplier={SENSITIVITY_MULTIPLIER:g} "
        f"z(eps=1e18,T=100)={z_vac:.6g} z(eps=100,T=100)={z_tight:.6g} "
        f"avg_std(K=5,eps=1e18)={local_std:.6g} "
        f"K_local={k_local:.6g} K_central={k_central:.6g}"
    )
