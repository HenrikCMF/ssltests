"""CPU checks for the TMLR DP negative-result suite.

Prints the client-count scaling, the mixed-BN vs public-only neighbor
gradients on ResNet-18 BYOL, and smoke-tests NORM_GROUPS=1 and LR_SCALE.
"""
from __future__ import annotations

import os
import subprocess
import sys

import torch
import torch.nn as nn

from utils.architectures import NORM_GROUPS, build_models
from utils.dp_accounting import (
    SENSITIVITY_MULTIPLIER,
    central_avg_noise_std,
    client_noise_std,
    clients_for_central_avg_noise,
    clients_for_local_avg_noise,
    local_avg_noise_std,
    noise_multiplier_for_eps,
)
from utils.example_dp import ExampleDP, _flat, _micro_grads, _two_view_loss
from utils.public_dp import PublicOnlyBN


DELTA = 1e-5
ROUNDS = 100
N_CLIENTS = 5
CLIP = 1e6
EPS_VACUOUS = 1e18
EPS_TIGHT = (8.0, 100.0)


def _flat_grads(module: nn.Module) -> torch.Tensor:
    parts = []
    for p in module.parameters():
        if p.requires_grad:
            g = p.grad
            parts.append(
                torch.zeros(p.numel(), dtype=torch.float64)
                if g is None
                else g.detach().flatten().double().cpu()
            )
    return torch.cat(parts)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double()
    b = b.double()
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


class ClientCountScaling:
    """Analytical K required to match a 5-client vacuous sigma_eff."""

    def __init__(
        self,
        delta: float = DELTA,
        rounds: int = ROUNDS,
        n_clients: int = N_CLIENTS,
        clip: float = CLIP,
        eps_vacuous: float = EPS_VACUOUS,
        eps_tight: tuple = EPS_TIGHT,
    ):
        self.delta = float(delta)
        self.rounds = int(rounds)
        self.n_clients = int(n_clients)
        self.clip = float(clip)
        self.eps_vacuous = float(eps_vacuous)
        self.eps_tight = tuple(float(e) for e in eps_tight)

    def z(self, eps: float) -> float:
        return noise_multiplier_for_eps(eps, self.delta, self.rounds)

    def report(self) -> dict:
        z_vac = self.z(self.eps_vacuous)
        sigma_client = client_noise_std(z_vac, self.clip)
        local_vac = local_avg_noise_std(z_vac, self.clip, self.n_clients)
        central_vac = central_avg_noise_std(z_vac, self.clip, self.n_clients)
        rows = []
        print(
            f"client-count: T={self.rounds} delta={self.delta:g} "
            f"C={self.clip:g} K={self.n_clients} "
            f"sensitivity_multiplier={SENSITIVITY_MULTIPLIER:g}",
            flush=True,
        )
        print(
            "  implemented local mechanism: each client adds "
            "N(0, sigma^2) with sigma = multiplier * z * C; "
            "FedAvg of K independent copies has std sigma/sqrt(K)",
            flush=True,
        )
        print(
            f"  eps={self.eps_vacuous:g} z={z_vac:.6g} "
            f"sigma_client={sigma_client:.6g} "
            f"avg_std={local_vac:.6g}",
            flush=True,
        )
        print(
            "  central-DP convention (not implemented): noise added once "
            "to the aggregate mean, std = multiplier * z * C / K",
            flush=True,
        )
        print(
            f"  eps={self.eps_vacuous:g} central_avg_std={central_vac:.6g}",
            flush=True,
        )
        for eps in self.eps_tight:
            z = self.z(eps)
            k_local = clients_for_local_avg_noise(z, z_vac, self.n_clients)
            k_central = clients_for_central_avg_noise(z, z_vac, self.n_clients)
            local_std = local_avg_noise_std(z, self.clip, self.n_clients)
            central_std = central_avg_noise_std(z, self.clip, self.n_clients)
            print(
                f"  eps={eps:g} z={z:.6g} "
                f"local_avg_std(K={self.n_clients})={local_std:.6g} "
                f"K_required_local={k_local:.6g} "
                f"central_avg_std(K={self.n_clients})={central_std:.6g} "
                f"K_required_central={k_central:.6g}",
                flush=True,
            )
            rows.append({
                "eps": eps,
                "z": z,
                "k_required": k_local,
                "k_required_central": k_central,
            })
        return {
            "z_vacuous": z_vac,
            "sigma_vacuous": local_vac,
            "rows": rows,
        }


class NeighborIndependence:
    """Neighbor-gradient cosine on ResNet-18 BYOL under two BN constructions."""

    def __init__(self, batch: int = 4, public: int = 8, seed: int = 0):
        self.batch = int(batch)
        self.public = int(public)
        self.seed = int(seed)

    def _build(self):
        torch.manual_seed(self.seed)
        encoder, _ema, predictor = build_models(
            emb_dim=32, ssl_method="byol", norm="bn",
        )
        encoder.train()
        predictor.train()
        return encoder, predictor

    def _views(self):
        torch.manual_seed(self.seed + 1)
        x1 = torch.randn(self.batch, 3, 32, 32)
        x2 = torch.randn(self.batch, 3, 32, 32)
        pub = torch.randn(self.public, 3, 32, 32)
        alt1 = x1.clone()
        alt2 = x2.clone()
        alt1[1:].mul_(-0.4)
        alt2[1:].mul_(0.7)
        x1[0].fill_(0.2)
        x2[0].fill_(-0.1)
        alt1[0].fill_(0.2)
        alt2[0].fill_(-0.1)
        return x1, x2, alt1, alt2, pub

    def _loss0(self, encoder, predictor, x1, x2, prefix: int) -> torch.Tensor:
        z1 = encoder(x1, normalize=False)[prefix:]
        z2 = encoder(x2, normalize=False)[prefix:]
        p1 = predictor(z1)
        p2 = predictor(z2)
        p1 = nn.functional.normalize(p1, dim=-1)
        p2 = nn.functional.normalize(p2, dim=-1)
        z1 = nn.functional.normalize(z1, dim=-1)
        z2 = nn.functional.normalize(z2, dim=-1)
        per = (2 - 2 * (p1 * z2.detach()).sum(dim=-1)) + (
            2 - 2 * (p2 * z1.detach()).sum(dim=-1)
        )
        return per[0]

    def _grad0(self, encoder, predictor, x1, x2, prefix: int) -> torch.Tensor:
        encoder.zero_grad(set_to_none=True)
        predictor.zero_grad(set_to_none=True)
        self._loss0(encoder, predictor, x1, x2, prefix).backward()
        return torch.cat([_flat_grads(encoder), _flat_grads(predictor)])

    def mixed_cosine(self) -> float:
        encoder, predictor = self._build()
        x1, x2, alt1, alt2, pub = self._views()
        encoder.train()
        predictor.train()
        g0 = self._grad0(
            encoder, predictor,
            torch.cat([pub, x1], 0), torch.cat([pub, x2], 0), self.public,
        )
        g0_alt = self._grad0(
            encoder, predictor,
            torch.cat([pub, alt1], 0), torch.cat([pub, alt2], 0), self.public,
        )
        return _cosine(g0, g0_alt)

    def public_only_cosine(self) -> float:
        encoder, predictor = self._build()
        x1, x2, alt1, alt2, pub = self._views()
        helper = PublicOnlyBN(encoder, predictor)

        def refresh():
            encoder(pub, normalize=False)
            predictor(encoder(pub, normalize=False))

        helper.refresh(refresh)
        g0 = self._grad0(encoder, predictor, x1, x2, 0)
        helper.refresh(refresh)
        g0_alt = self._grad0(encoder, predictor, alt1, alt2, 0)
        return g0, g0_alt

    def report(self) -> dict:
        mixed = self.mixed_cosine()
        g0, g0_alt = self.public_only_cosine()
        public = _cosine(g0, g0_alt)
        max_abs = float((g0 - g0_alt).abs().max())
        print(f"neighbor cosine mixed train-mode BN={mixed:.6f}", flush=True)
        print(
            f"neighbor cosine PublicOnlyBN={public:.6f} "
            f"max_abs={max_abs:.6g} (float64)",
            flush=True,
        )
        assert mixed < 0.999, mixed
        # Identical neighbor gradients are the independence claim. Cosine of
        # two long float32 vectors can land outside [0, 1] from reduction
        # error even when the vectors match, so the pass test is the
        # float64 max-abs difference.
        assert max_abs < 1e-6, max_abs
        return {"mixed": mixed, "public_only": public, "public_max_abs": max_abs}


class GroupNormOneSmoke:
    """NORM_GROUPS=1 builds, ghosts, and evaluates a GN ResNet-18 BYOL."""

    def run(self) -> None:
        assert NORM_GROUPS == 1, NORM_GROUPS
        encoder, _ema, predictor = build_models(
            emb_dim=32, ssl_method="byol", norm="gn", weight_std=False,
        )
        gn_layers = [
            m for m in list(encoder.modules()) + list(predictor.modules())
            if isinstance(m, nn.GroupNorm)
        ]
        assert gn_layers, "GN model has no GroupNorm"
        assert all(m.num_groups == 1 for m in gn_layers), [
            m.num_groups for m in gn_layers
        ]
        x = torch.randn(2, 3, 32, 32)
        encoder.train()
        predictor.train()
        z = encoder(x, normalize=False)
        predictor(z)
        encoder.eval()
        predictor.eval()
        with torch.no_grad():
            encoder(x, normalize=False)

        class _GN1(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(2, 4, 3, padding=1, bias=False)
                self.gn = nn.GroupNorm(1, 4)
                self.fc = nn.Linear(4 * 4 * 4, 3)

            def forward(self, x):
                h = self.gn(self.conv(x)).relu()
                return self.fc(h.flatten(1))

        net = _GN1()
        net.train()
        x1 = torch.randn(4, 2, 4, 4)
        x2 = torch.randn(4, 2, 4, 4)
        micro = _micro_grads(net, x1, x2)
        dp = ExampleDP(clip=1e6, noise_multiplier=0.0, lot_size=4)
        dp.attach(net)
        norms = dp.private_backward(_two_view_loss(net, x1, x2))
        assert torch.allclose(norms.cpu(), micro.norm(dim=1), rtol=1e-5, atol=1e-6), (
            f"NORM_GROUPS=1 ghost norms {norms.cpu()} vs {micro.norm(dim=1)}"
        )
        assert torch.allclose(_flat(net), micro.mean(dim=0), rtol=1e-5, atol=1e-5)
        dp.close()

        encoder.train()
        predictor.train()
        dp_r = ExampleDP(clip=1e6, noise_multiplier=0.0, lot_size=2)
        dp_r.attach(encoder, predictor)
        x1 = torch.randn(2, 3, 32, 32)
        x2 = torch.randn(2, 3, 32, 32)
        z1 = encoder(x1, normalize=False)
        z2 = encoder(x2, normalize=False)
        p1 = predictor(z1)
        p2 = predictor(z2)
        per = (p1 - z2.detach()).pow(2).sum(dim=-1) + (p2 - z1.detach()).pow(2).sum(dim=-1)
        norms = dp_r.private_backward(per)
        assert torch.isfinite(norms).all()
        assert "gn" in dp_r._paths, dp_r._paths
        dp_r.close()
        print(
            f"NORM_GROUPS=1: {len(gn_layers)} GroupNorm layers, "
            f"ghost clip matches microbatch, ResNet-18 step finite",
            flush=True,
        )


class LearningRateKnob:
    """LR_SCALE defaults to 1 and multiplies BYOL_BASE_LR."""

    def _base_lr(self, extra_env: dict) -> float:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [os.getcwd(), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        env.update(extra_env)
        if "LR_SCALE" not in extra_env:
            env.pop("LR_SCALE", None)
        out = subprocess.check_output(
            [sys.executable, "-c", "import FedEMA_run as r; print(repr(r.BYOL_BASE_LR))"],
            env=env,
            cwd=os.getcwd(),
        )
        return float(out.decode().strip())

    def run(self) -> None:
        default = self._base_lr({})
        scaled = self._base_lr({"LR_SCALE": "0.3"})
        assert default == 0.032, default
        assert abs(scaled - 0.032 * 0.3) < 1e-15, scaled
        print(f"LR_SCALE: default BYOL_BASE_LR={default}  0.3x={scaled}", flush=True)


def _run_groups1() -> None:
    GroupNormOneSmoke().run()


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--groups1"]:
        _run_groups1()
        return
    ClientCountScaling().report()
    NeighborIndependence().report()
    LearningRateKnob().run()
    env = os.environ.copy()
    env["NORM_GROUPS"] = "1"
    env["NORM"] = "gn"
    env["PYTHONPATH"] = os.pathsep.join(
        [os.getcwd(), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    subprocess.check_call(
        [sys.executable, __file__, "--groups1"],
        env=env,
        cwd=os.getcwd(),
    )
    print("tmlr_dp_checks: all CPU checks passed", flush=True)


if __name__ == "__main__":
    main()
