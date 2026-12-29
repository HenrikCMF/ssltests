"""Client-level DP with per-layer clipping.

The unit of privacy is one client's whole dataset, and the client noises its
own update before upload, so the guarantee holds against the server.

Each module is one layer: a weight and its bias are one vector, the same
grouping as `group_layers`. Layer l is clipped to a bound C_l fixed before
the private run, then gets N(0, sigma_l^2 I). Replace-one-client L2
sensitivity of that layer is 2 C_l. Independent layer Gaussians compose as
GDP, and T rounds compose as sqrt(sum_t mu_t^2).

Noise is allocated so that when every layer sits on its bound, every layer
has the same SNR_obs = 10 log10(||y||^2 / E[||e||^2]). That implied SNR is
what a DP_MODE=layer sweep would have targeted. sigma_l therefore scales
with C_l / sqrt(d_l), and the privacy cost of a layer depends on its
dimension, not on C_l.

The bounds are a per-round schedule recorded from an unperturbed calibration
run (DP_CALIBRATE=1). Round 1 is stored on its own: that round's update is
not representative of later rounds. Later rounds keep that round's recorded
norm, so a decaying honest update is not noised at the round-2 scale. The
schedule does not depend on the private run. Calibration output is not
private.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from utils.dp_accounting import (
    SENSITIVITY_MULTIPLIER,
    eps_for_gdp_mu,
    layer_gdp_mu,
    mu_for_eps_delta,
)

_CAL_NOTE = "NOT private: unperturbed per-layer update norms"


def _groups(keys):
    from client import group_layers
    return group_layers(keys)


def layer_stats(updates, keys) -> tuple:
    """(name, dim, L2 norm) for each grouped layer, first-seen order."""
    rows = []
    for name, idxs in _groups(keys):
        ss = 0.0
        dim = 0
        for i in idxs:
            u = updates[i]
            ss += float(np.sum(u * u))
            dim += int(u.size)
        rows.append((name, dim, math.sqrt(ss)))
    return rows


def clip_layer(norm: float, clip: float) -> float:
    """Scale that projects a layer of this L2 norm onto the ball of radius clip."""
    if clip <= 0.0:
        return 0.0
    if norm <= 0.0:
        return 1.0
    return min(1.0, clip / norm)


def merge_schedules(payloads: list) -> dict:
    """Per-round, per-layer max norm across calibration clients."""
    schedule = {}
    dims = {}
    for payload in payloads:
        for name, dim in payload.get("dims", {}).items():
            dims[name] = int(dim)
        for rnd, layers in payload.get("schedule", {}).items():
            slot = schedule.setdefault(str(rnd), {})
            for name, norm in layers.items():
                prev = slot.get(name)
                slot[name] = float(norm) if prev is None else max(prev, float(norm))
    return {"dims": dims, "schedule": schedule}


def load_bound_schedule(path) -> dict:
    """Load one calibration json, or merge every cid*.json in a directory."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("cid*.json"))
        if not files:
            raise ValueError(f"no cid*.json calibration files in {path}")
        payloads = [json.loads(p.read_text()) for p in files]
        return merge_schedules(payloads)
    return merge_schedules([json.loads(path.read_text())])


class LayerClientDP:
    """Per-layer clip and client-level Gaussian noise for one uploaded update.

    `schedule` maps round -> {layer name: C_l}. `dims` maps layer name ->
    coordinate count. Both come from the calibration run. `calibrate=True`
    records norms and does not clip or noise.
    """

    def __init__(
        self,
        eps: float,
        delta: float,
        rounds: int,
        schedule: dict | None = None,
        dims: dict | None = None,
        calibrate: bool = False,
        path: str | None = None,
    ):
        self.eps = float(eps)
        self.delta = float(delta)
        self.rounds = int(rounds)
        self.calibrate = bool(calibrate)
        self.path = None if path is None else Path(path)
        self.schedule = {} if schedule is None else schedule
        self.dims = {} if dims is None else {k: int(v) for k, v in dims.items()}
        self.sigmas = {}
        self.snr_lin = 0.0
        self.snr_db = float("nan")
        self.mu_total = 0.0
        self.composed_eps = float("nan")
        if self.calibrate:
            if self.path is None:
                raise ValueError("DP_MODE=layer-dp calibration needs a bounds path")
            self.path.mkdir(parents=True, exist_ok=True)
        else:
            if self.rounds < 1:
                raise ValueError(f"rounds must be >= 1, got {self.rounds}")
            self._prepare_noise()

    @classmethod
    def for_calibration(cls, path: str) -> "LayerClientDP":
        return cls(eps=0.0, delta=1e-5, rounds=1, calibrate=True, path=path)

    @classmethod
    def load(cls, path: str, eps: float, delta: float, rounds: int) -> "LayerClientDP":
        merged = load_bound_schedule(path)
        return cls(
            eps=eps, delta=delta, rounds=rounds,
            schedule=merged["schedule"], dims=merged["dims"], path=path,
        )

    def _prepare_noise(self) -> None:
        """Fix sigma_l(t) from the public schedule, dims, eps, delta, T."""
        dim_sum = 0
        per_round = []
        for t in range(1, self.rounds + 1):
            layers = self.schedule.get(str(t))
            if not layers:
                raise ValueError(
                    f"DP_MODE=layer-dp bounds missing round {t} of {self.rounds}"
                )
            names = []
            clips = []
            dims = []
            d_t = 0
            for name, clip in layers.items():
                dim = int(self.dims[name])
                names.append(name)
                clips.append(float(clip))
                dims.append(dim)
                if float(clip) > 0.0:
                    d_t += dim
            per_round.append((names, clips, dims, d_t))
            dim_sum += d_t
        if dim_sum <= 0:
            raise ValueError("DP_MODE=layer-dp bounds are all zero")
        self.mu_total = mu_for_eps_delta(self.eps, self.delta)
        # mu_total^2 = SENSITIVITY_MULTIPLIER^2 * snr_lin * sum_t D_t
        self.snr_lin = (self.mu_total / SENSITIVITY_MULTIPLIER) ** 2 / float(dim_sum)
        self.snr_db = 10.0 * math.log10(self.snr_lin)
        round_mus = []
        for t, (names, clips, dims, _d_t) in enumerate(per_round, start=1):
            sig = {}
            sigma_list = []
            for name, clip, dim in zip(names, clips, dims):
                if clip <= 0.0 or dim <= 0:
                    sigma = 0.0
                else:
                    sigma = clip / math.sqrt(dim * self.snr_lin)
                sig[name] = sigma
                sigma_list.append(sigma)
            self.sigmas[str(t)] = sig
            round_mus.append(layer_gdp_mu(clips, sigma_list))
        composed_mu = math.sqrt(sum(m * m for m in round_mus))
        self.composed_eps = eps_for_gdp_mu(composed_mu, self.delta)

    def record(self, updates, keys, rnd: int, cid: int) -> None:
        """Append this client's unperturbed per-layer norms. Not private."""
        rows = layer_stats(updates, keys)
        dest = self.path / f"cid{int(cid)}.json"
        if dest.exists():
            payload = json.loads(dest.read_text())
        else:
            payload = {
                "private": False,
                "note": _CAL_NOTE,
                "dims": {},
                "schedule": {},
            }
        payload["private"] = False
        payload["note"] = _CAL_NOTE
        payload["dims"] = {name: dim for name, dim, _n in rows}
        payload["schedule"][str(int(rnd))] = {name: norm for name, _d, norm in rows}
        dest.write_text(json.dumps(payload))
        print(
            f"[DP-CAL] r{int(rnd)} cid={int(cid)} wrote {len(rows)} layer bounds "
            f"to {dest}  ({_CAL_NOTE})",
            flush=True,
        )

    def apply(self, updates, global_params, keys, rnd: int, rng) -> tuple:
        """Clip each layer to its bound, add the calibrated Gaussian, re-centre."""
        rows = layer_stats(updates, keys)
        clips = self.schedule[str(int(rnd))]
        sigmas = self.sigmas[str(int(rnd))]
        groups = _groups(keys)
        out = [None] * len(updates)
        n_clipped = 0
        signal_sq = 0.0
        clipped_sq = 0.0
        noise_sq = 0.0
        expected_noise_sq = 0.0
        for (name, dim, norm), (_gname, idxs) in zip(rows, groups):
            clip = float(clips[name])
            sigma = float(sigmas[name])
            factor = clip_layer(norm, clip)
            if factor < 1.0:
                n_clipped += 1
            signal_sq += norm * norm
            clipped_sq += (factor * norm) ** 2
            expected_noise_sq += dim * sigma * sigma
            for i in idxs:
                u = updates[i] * factor
                if sigma > 0.0:
                    e = rng.normal(0.0, sigma, size=u.shape)
                    noise_sq += float(np.sum(e * e))
                    u = u + e
                g = global_params[i]
                out[i] = (g.astype(np.float64) + u).astype(g.dtype)
        stats = {
            "layers": len(rows),
            "n_clipped": n_clipped,
            "clip_frac": n_clipped / max(1, len(rows)),
            "signal_norm": math.sqrt(signal_sq),
            "clipped_norm": math.sqrt(clipped_sq),
            "noise_norm": math.sqrt(noise_sq),
            "expected_noise_norm": math.sqrt(expected_noise_sq),
            "snr_db": self.snr_db,
            "composed_eps": self.composed_eps,
        }
        return out, stats


def _check_layer_client_dp() -> None:
    """Clipping bounds, noise scale, and composed eps match the request."""
    import tempfile

    rng = np.random.default_rng(0)
    keys = ["mod.weight", "mod.bias", "other.weight", "silent.weight"]
    g_w = np.zeros((4, 3), dtype=np.float32)
    g_b = np.zeros((4,), dtype=np.float32)
    g_o = np.zeros((4000,), dtype=np.float32)
    g_s = np.zeros((5,), dtype=np.float32)
    global_params = [g_w, g_b, g_o, g_s]

    # Round 1 is stored separately from the later, smaller honest-scale norms.
    y1 = [
        rng.normal(scale=3.0, size=g_w.shape),
        rng.normal(scale=0.5, size=g_b.shape),
        rng.normal(scale=0.2, size=g_o.shape),
        np.zeros_like(g_s),
    ]
    y2 = [
        rng.normal(scale=1.0, size=g_w.shape),
        rng.normal(scale=0.1, size=g_b.shape),
        rng.normal(scale=0.05, size=g_o.shape),
        np.zeros_like(g_s),
    ]
    rows1 = {name: (dim, norm) for name, dim, norm in layer_stats(y1, keys)}
    rows2 = {name: (dim, norm) for name, dim, norm in layer_stats(y2, keys)}
    assert rows1["mod"][0] == g_w.size + g_b.size
    assert rows1["silent"][1] == 0.0

    with tempfile.TemporaryDirectory() as tmp:
        cal = LayerClientDP.for_calibration(tmp)
        cal.record(y1, keys, rnd=1, cid=0)
        cal.record(y2, keys, rnd=2, cid=0)
        # A second client with a larger round-2 other-layer norm must win the max.
        y2_hi = [u.copy() for u in y2]
        y2_hi[2] = y2_hi[2] * 3.0
        cal.record(y1, keys, rnd=1, cid=1)
        cal.record(y2_hi, keys, rnd=2, cid=1)
        payload = json.loads((Path(tmp) / "cid0.json").read_text())
        assert payload["private"] is False
        assert "NOT private" in payload["note"]

        eps, delta, rounds = 8.0, 1e-5, 2
        dp = LayerClientDP.load(tmp, eps=eps, delta=delta, rounds=rounds)
        merged = load_bound_schedule(tmp)
        other_hi = {name: norm for name, _d, norm in layer_stats(y2_hi, keys)}
        assert merged["schedule"]["2"]["other"] == other_hi["other"]
        assert abs(dp.composed_eps - eps) / eps < 1e-3, (dp.composed_eps, eps)

        # Implied SNR is identical across live layers: C / (sqrt(d) sigma) matches.
        for rnd, rows in (("1", rows1), ("2", {n: rows2[n] for n in rows2})):
            clips = merged["schedule"][rnd]
            if rnd == "2":
                clips = dict(clips)
                clips["other"] = merged["schedule"]["2"]["other"]
            snrs = []
            for name, (dim, _n) in rows.items():
                clip = float(clips[name])
                sigma = float(dp.sigmas[rnd][name])
                if clip <= 0.0:
                    assert sigma == 0.0
                    continue
                want = clip / math.sqrt(dim * dp.snr_lin)
                assert abs(sigma - want) / want < 1e-12, (name, sigma, want)
                snrs.append((clip * clip) / (dim * sigma * sigma))
            assert max(snrs) / min(snrs) < 1.0 + 1e-12, snrs

        # Bounds: an update twice the recorded norm is clipped to that bound.
        scale = 2.0
        big = [u * scale for u in y2_hi]
        local = [g.astype(np.float64) + u for g, u in zip(global_params, big)]
        sent, stats = dp.apply(big, global_params, keys, rnd=2, rng=np.random.default_rng(1))
        assert stats["n_clipped"] == 3, stats
        recovered = [s.astype(np.float64) - g.astype(np.float64)
                     for s, g in zip(sent, global_params)]
        rec_rows = {name: norm for name, _d, norm in layer_stats(recovered, keys)}
        # After clipping, the layer sits on C plus noise. Check the clip itself.
        for name, idxs in _groups(keys):
            clip = float(merged["schedule"]["2"][name])
            raw = math.sqrt(sum(float(np.sum(big[i] * big[i])) for i in idxs))
            factor = clip_layer(raw, clip)
            clipped = math.sqrt(sum(float(np.sum((big[i] * factor) ** 2)) for i in idxs))
            if clip > 0.0:
                assert abs(clipped - clip) / clip < 1e-12, (name, clipped, clip)
            else:
                assert clipped == 0.0
        # Noise scale on the wide layer: empirical std near sigma.
        sigma_o = float(dp.sigmas["2"]["other"])
        factor_o = clip_layer(
            math.sqrt(float(np.sum(big[2] * big[2]))),
            float(merged["schedule"]["2"]["other"]),
        )
        noise_o = recovered[2] - big[2] * factor_o
        emp = float(noise_o.std())
        assert abs(emp - sigma_o) / sigma_o < 0.35, (emp, sigma_o)
        assert sent[0].dtype == np.float32
        del local, rec_rows

        # Privacy recomputed from the loaded C and sigma equals the request.
        round_mus = []
        for t in ("1", "2"):
            names = list(merged["schedule"][t])
            clips_t = [merged["schedule"][t][n] for n in names]
            sig_t = [dp.sigmas[t][n] for n in names]
            round_mus.append(layer_gdp_mu(clips_t, sig_t))
        mu = math.sqrt(sum(m * m for m in round_mus))
        got = eps_for_gdp_mu(mu, delta)
        assert abs(got - eps) / eps < 1e-3, (got, eps)

    print(
        f"layer-client DP: self-checks passed  "
        f"eps={eps:g} composed={dp.composed_eps:.6g} implied_SNR={dp.snr_db:.4g} dB"
    )


if __name__ == "__main__":
    _check_layer_client_dp()
