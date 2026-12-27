"""Per-example DP-SGD for one local BYOL step.

The lot is a Poisson sample of the client's dataset at rate
q = expected_lot / dataset_size. Empty lots skip the optimizer step and
release nothing.

GroupNorm (and locked or public-reference BatchNorm) keep example i's
gradient independent of example j, which is what makes the per-example clip
well defined. GroupNorm is the training default under DP: it has no batch
statistics, so the clip does not depend on a public reference set.

Each example is clipped in a weighted L2 ball. Backbone and predictor
parameters use radius C. When a LOKI trap is present its parameters use
radius C_trap, so a CSF-scaled trap cannot consume the whole clip and erase
the backbone gradient. The clipped backbone sum has sensitivity C and the
clipped trap sum has sensitivity C_trap. Each group is noised with its own
Gaussian, and the two releases compose.

Noise multiplier z means a group sum is noised by N(0, (z C_group)^2 I).
Dividing by the expected lot size is post-processing, so the optimizer
gradient has per-coordinate std z*C_group/L. Momentum and the EMA target
only see these already-noised steps. There is no second noise on the
uploaded round delta.

Ghost clipping (Goodfellow; Bu et al.) computes ||∇ℓ_i|| without forming the
per-example gradient. Both BYOL views share the weights, so the norm is
||g_view1 + g_view2||, cross terms included. Per layer the cheaper of the
explicit per-example weight gradient and the Gram identity is used. Norm
reductions run in fp32. Under bf16 autocast the ghost norm can disagree with
a fp32 microbatch by about 1e-3 relative; C is not shrunk for that.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


_LEAF_TYPES = (nn.Conv2d, nn.Linear, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)
_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d)
_WS_TYPES = ("WSConv2d", "WSLinear")


def lock_batchnorm(module: nn.Module) -> None:
    """Force every BatchNorm1d/2d onto fixed, data-independent buffers.

    Eval mode uses running_mean and running_var and does not update them.
    The buffers are reset to 0 and 1 (PyTorch's initialization). train() is
    replaced so a parent module.train() cannot turn batch statistics back on.

    momentum=0 is not a substitute. Train mode would still normalize by this
    batch, and example i's loss would depend on example j. Affine weight and
    bias are left trainable.
    """
    for m in module.modules():
        if not isinstance(m, _BN_TYPES):
            continue
        if m.running_mean is None or m.running_var is None:
            raise RuntimeError(
                f"{m.__class__.__name__} has no running stats; "
                "example DP needs fixed buffers"
            )
        m.running_mean.fill_(0)
        m.running_var.fill_(1)
        nn.Module.train(m, False)

        def _stay_eval(mode=True, _m=m):
            return nn.Module.train(_m, False)

        m.train = _stay_eval


def assert_batchnorm_buffers_fixed(module: nn.Module) -> None:
    """Refuse to upload BatchNorm buffers that moved off the constant init.

    A lagged update of running_mean or running_var from the private batch is
    a second release. Leaving it un-noised voids the epsilon.
    """
    for name, m in module.named_modules():
        if not isinstance(m, _BN_TYPES):
            continue
        where = name or m.__class__.__name__
        if m.training:
            raise RuntimeError(
                f"{where} BatchNorm left eval mode during the private step"
            )
        if m.running_mean is None or m.running_var is None:
            raise RuntimeError(f"{where} BatchNorm lost its running buffers")
        mean_fixed = torch.equal(m.running_mean, torch.zeros_like(m.running_mean))
        var_fixed = torch.equal(m.running_var, torch.ones_like(m.running_var))
        if not (mean_fixed and var_fixed):
            raise RuntimeError(
                f"{where} BatchNorm buffers moved off the data-independent "
                "init (mean 0, variance 1). Uploading them would be a second release."
            )


def _drop_module_hooks(module: nn.Module) -> None:
    handles = getattr(module, "_example_dp_hook_handles", None)
    if not handles:
        return
    for handle in handles:
        handle.remove()
    try:
        delattr(module, "_example_dp_hook_handles")
    except AttributeError:
        pass


class ExampleDP:
    """Per-example clip and subsampled-Gaussian noise for a BYOL step.

    `clip` is the L2 radius C of the backbone+predictor part of ∇ℓ_i, where
    ℓ_i is the unreduced per-example loss (both views), not ∇(ℓ_i / B).
    `clip_trap`, when set, is the radius of the LOKI-trap part of the same
    gradient. `noise_multiplier` is z in N(0, (z C_group)^2 I) on each
    group's sum of clipped gradients. `calibrate=True` records the norms and
    takes an ordinary mean backward: no clip, no noise, not private.
    `lot_size` is the expected Poisson lot L used to average the noised sum.
    `generator`, when set, must live on the same device as the parameters.
    """

    def __init__(
        self,
        clip: float,
        noise_multiplier: float,
        calibrate: bool = False,
        generator: torch.Generator | None = None,
        lot_size: int | None = None,
        public_prefix: int = 0,
        clip_trap: float | None = None,
        poisson: bool = False,
        sample_rate: float | None = None,
    ):
        self.clip = float(clip)
        self.z = float(noise_multiplier)
        self.calibrate = bool(calibrate)
        self.generator = generator
        self.lot_size = None if lot_size is None else int(lot_size)
        self.clip_trap = None if clip_trap is None else float(clip_trap)
        self.poisson = bool(poisson)
        self.sample_rate = None if sample_rate is None else float(sample_rate)
        # Davody et al. (arXiv:2006.10919): the forward batch carries `public_prefix`
        # fixed public images ahead of the private lot. They receive gradient only
        # through BatchNorm's statistics, so their per-example norm is not part of the
        # private release and must be sliced off before any norm is formed. Zero for
        # the plain (no public block) path, where this is a no-op.
        self.public_prefix = int(public_prefix)
        if self.public_prefix < 0:
            raise ValueError(f"public_prefix must be >= 0, got {self.public_prefix}")
        if not self.calibrate and self.clip <= 0.0:
            raise ValueError(f"clip C must be > 0, got {self.clip}")
        if self.clip_trap is not None and self.clip_trap <= 0.0:
            raise ValueError(f"trap clip C must be > 0, got {self.clip_trap}")
        if self.z < 0.0:
            raise ValueError(f"noise multiplier must be >= 0, got {self.z}")
        if self.poisson:
            if self.sample_rate is None or not (0.0 < self.sample_rate <= 1.0):
                raise ValueError(
                    f"Poisson DP needs sample_rate in (0, 1], got {self.sample_rate}"
                )
            if self.lot_size is None or self.lot_size < 1:
                raise ValueError("Poisson DP needs a positive expected lot size")
        self._attached = False
        self._roots: list[nn.Module] = []
        self._leaves: list[nn.Module] = []
        self._handles: list = []
        self._captured: dict = {}
        self._params: list[torch.nn.Parameter] = []
        self._trap_param_ids: set[int] = set()
        self._trap_leaf_ids: set[int] = set()
        self._norm_log: list[torch.Tensor] = []
        self._trap_norm_log: list[torch.Tensor] = []
        self._paths: list[str] = []
        self._recording = False
        self.last_norms: torch.Tensor | None = None
        self.last_trap_norms: torch.Tensor | None = None

    def attach(self, *roots: nn.Module, trap_module: nn.Module | None = None) -> None:
        """Hook every trainable Conv, Linear, BatchNorm, and GroupNorm under `roots`.

        Call this before the forward. The target network is not a root: it
        does not require grad. A second attach drops the previous hooks, so a
        cached module is not double-counted. `trap_module`, when set, is the
        LOKI submodule whose parameters use `clip_trap`.
        """
        if not roots:
            raise ValueError("attach() needs the modules whose parameters are clipped")
        self.close()
        self._roots = list(roots)
        self._params = []
        seen = set()
        for root in roots:
            for p in root.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    self._params.append(p)
            for sub in root.modules():
                _drop_module_hooks(sub)
        trap_ids = set()
        if trap_module is not None:
            if self.clip_trap is None and not self.calibrate:
                raise ValueError("trap_module requires clip_trap")
            for p in trap_module.parameters():
                if p.requires_grad:
                    trap_ids.add(id(p))
                    self._trap_param_ids.add(id(p))
        self._leaves = []
        self._captured = {}
        for root in roots:
            for sub in root.modules():
                if type(sub).__name__ in _WS_TYPES:
                    self.close()
                    raise RuntimeError(
                        "example DP cannot clip weight-standardized layers: the "
                        "stored parameter is not the weight used in the forward"
                    )
                if not isinstance(sub, _LEAF_TYPES):
                    continue
                local = [p for p in sub.parameters(recurse=False) if p.requires_grad]
                if not local:
                    continue
                self._hook_leaf(sub)
                self._leaves.append(sub)
                if any(id(p) in trap_ids for p in local):
                    self._trap_leaf_ids.add(id(sub))
        owned = set()
        for leaf in self._leaves:
            for p in leaf.parameters(recurse=False):
                if p.requires_grad:
                    owned.add(id(p))
        missing = []
        for root in roots:
            for name, p in root.named_parameters():
                if p.requires_grad and id(p) not in owned:
                    missing.append(name)
        if missing:
            self.close()
            raise RuntimeError(
                "example DP's clip does not cover: " + ", ".join(missing)
            )
        self._attached = True

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for root in self._roots:
            for sub in root.modules():
                if hasattr(sub, "_example_dp_hook_handles"):
                    delattr(sub, "_example_dp_hook_handles")
        self._leaves.clear()
        self._captured.clear()
        self._params.clear()
        self._trap_param_ids.clear()
        self._trap_leaf_ids.clear()
        self._roots.clear()
        self._attached = False
        self._recording = False

    def private_backward(self, per_example_loss: torch.Tensor) -> torch.Tensor:
        """Clip, average, and noise `per_example_loss` of shape [B].

        The first backward only reads per-example norms. The parameter
        gradient left for the optimizer is the noised average of the clipped
        gradients. Returns the per-example L2 norms.
        """
        if not self._attached:
            raise RuntimeError("ExampleDP.attach() must run before private_backward")
        if per_example_loss.dim() != 1:
            raise RuntimeError(
                "example DP expects an unreduced per-example loss of shape [B], "
                f"got {tuple(per_example_loss.shape)}"
            )
        batch = int(per_example_loss.shape[0])
        if batch < 1:
            raise RuntimeError("example DP got an empty lot")
        for key in self._captured:
            self._captured[key].clear()
        self._recording = True
        try:
            per_example_loss.sum().backward(retain_graph=True)
            if not any(self._captured.values()):
                raise RuntimeError(
                    "example DP saw no per-example activations. "
                    "attach() has to run before the forward that produced this loss."
                )
            norms, trap_norms = self._norms_from_captured(batch, per_example_loss.device)
            self.last_norms = norms.detach()
            self.last_trap_norms = None if trap_norms is None else trap_norms.detach()
            self._norm_log.append(norms.detach().float().cpu())
            if trap_norms is not None:
                self._trap_norm_log.append(trap_norms.detach().float().cpu())
            for key in self._captured:
                self._captured[key].clear()
            self._zero_grads()
            self._recording = False
            if self.calibrate:
                per_example_loss.mean().backward()
                return norms
            coef = self._clip_coefficients(norms, trap_norms)
            (per_example_loss * coef).sum().backward()
            self._average_and_noise()
            return norms
        finally:
            self._recording = False
            for key in self._captured:
                self._captured[key].clear()

    def consume_stats(self) -> dict:
        """Median, p90, max, and clip fraction of the norms since the last call."""
        empty = {
            "median": float("nan"),
            "p90": float("nan"),
            "max": float("nan"),
            "clip_frac": 0.0,
            "n": 0,
            "trap_median": float("nan"),
            "trap_p90": float("nan"),
            "trap_max": float("nan"),
        }
        if not self._norm_log:
            self._trap_norm_log.clear()
            return empty
        norms = torch.cat(self._norm_log)
        self._norm_log.clear()
        clip_frac = float((norms > self.clip).float().mean())
        stats = {
            "median": float(torch.quantile(norms, 0.5)),
            "p90": float(torch.quantile(norms, 0.9)),
            "max": float(norms.max()),
            "clip_frac": clip_frac,
            "n": int(norms.numel()),
            "trap_median": float("nan"),
            "trap_p90": float("nan"),
            "trap_max": float("nan"),
        }
        if self._trap_norm_log:
            trap = torch.cat(self._trap_norm_log)
            stats["trap_median"] = float(torch.quantile(trap, 0.5))
            stats["trap_p90"] = float(torch.quantile(trap, 0.9))
            stats["trap_max"] = float(trap.max())
        self._trap_norm_log.clear()
        return stats

    def _clip_coefficients(
        self, norms: torch.Tensor, trap_norms: torch.Tensor | None
    ) -> torch.Tensor:
        if trap_norms is None or self.clip_trap is None:
            return (self.clip / norms.clamp_min(1e-12)).clamp(max=1).detach()
        weighted = torch.sqrt(
            (norms / self.clip).pow(2) + (trap_norms / self.clip_trap).pow(2)
        )
        return (1.0 / weighted.clamp_min(1e-12)).clamp(max=1).detach()

    def _hook_leaf(self, module: nn.Module) -> None:
        module_id = id(module)
        self._captured[module_id] = []
        dp = self

        def _forward(mod, inputs, output):
            x = inputs[0]
            if not torch.is_tensor(x) or not torch.is_tensor(output):
                return None
            if not output.requires_grad:
                return None
            # Save the input the weight gradient is a function of. A later
            # inplace ReLU or residual add must not overwrite it.
            saved = x.detach()
            if saved.dtype != torch.float32:
                saved = saved.float()
            saved = saved.clone()

            def _grab(grad, activation=saved):
                # Fires once per backward. The second backward applies the
                # clip and must not record another norm.
                if not dp._recording or grad is None:
                    return None
                g = grad.detach()
                if g.dtype != torch.float32:
                    g = g.float()
                dp._captured[module_id].append((activation, g.clone()))
                return None

            # A full backward hook wraps the output in a custom Function, and
            # the backbone's inplace residual add then refuses to write it.
            # Cloning here and hooking the clone leaves that add a normal
            # inplace on an ordinary tensor. The hook sees dL/d(module output)
            # because the clone's backward is the identity.
            cloned = output.clone()
            cloned.register_hook(_grab)
            return cloned

        handle = module.register_forward_hook(_forward)
        module._example_dp_hook_handles = [handle]
        self._handles.append(handle)

    def _zero_grads(self) -> None:
        for p in self._params:
            p.grad = None

    def _strip_public(self, pairs, batch: int):
        """Drop the public prefix rows from captured (activation, grad) pairs.

        With a public block the forward batch is public_prefix + batch, but only the
        private rows contribute to the loss. Their activation/grad still reaches here
        (BN statistics carry it), so slicing keeps every norm below shape-compatible
        with the loss and out of the private release. No-op when prefix is 0.
        """
        if self.public_prefix == 0:
            return pairs
        p = self.public_prefix
        out = []
        for act, grad in pairs:
            if act.shape[0] < p + batch or grad.shape[0] < p + batch:
                raise RuntimeError(
                    f"public prefix {p} + lot {batch} exceeds captured batch "
                    f"{act.shape[0]}/{grad.shape[0]}"
                )
            out.append((act[p:p + batch], grad[p:p + batch]))
        return out

    def _norms_from_captured(
        self, batch: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        backbone_sq = torch.zeros(batch, device=device, dtype=torch.float32)
        trap_sq = torch.zeros(batch, device=device, dtype=torch.float32)
        saw_trap = False
        for module in self._leaves:
            pairs = self._strip_public(self._captured.get(id(module)) or [], batch)
            if not pairs:
                continue
            if isinstance(module, nn.Linear):
                part = self._linear_norm_sq(module, pairs, batch)
            elif isinstance(module, nn.Conv2d):
                part = self._conv_norm_sq(module, pairs, batch)
            elif isinstance(module, _BN_TYPES):
                part = self._bn_norm_sq(module, pairs, batch)
            elif isinstance(module, nn.GroupNorm):
                part = self._gn_norm_sq(module, pairs, batch)
            else:
                raise RuntimeError(f"no per-example norm for {type(module).__name__}")
            if id(module) in self._trap_leaf_ids:
                trap_sq = trap_sq + part
                saw_trap = True
            else:
                backbone_sq = backbone_sq + part
        backbone = torch.sqrt(backbone_sq.clamp_min(0))
        trap = torch.sqrt(trap_sq.clamp_min(0)) if saw_trap else None
        return backbone, trap

    def _check_batch(self, tensor: torch.Tensor, batch: int, what: str) -> None:
        if tensor.shape[0] != batch:
            raise RuntimeError(
                f"{what} has batch {tensor.shape[0]}, loss has batch {batch}"
            )

    def _linear_norm_sq(self, module: nn.Linear, pairs, batch: int) -> torch.Tensor:
        xs = []
        gs = []
        for x, grad in pairs:
            self._check_batch(x, batch, "linear input")
            self._check_batch(grad, batch, "linear grad")
            x = x.reshape(batch, -1, x.shape[-1])
            grad = grad.reshape(batch, -1, grad.shape[-1])
            if x.shape[1] != grad.shape[1]:
                raise RuntimeError(
                    f"linear tokens {x.shape[1]} vs grad tokens {grad.shape[1]}"
                )
            xs.append(x)
            gs.append(grad)
        act = torch.cat(xs, dim=1).contiguous()
        gout = torch.cat(gs, dim=1).contiguous()
        if module.weight is not None and module.weight.requires_grad:
            # ||sum_t g_t x_t^T||^2 = <XX^T, GG^T>, views stacked on t.
            xx = torch.bmm(act, act.transpose(1, 2))
            gg = torch.bmm(gout, gout.transpose(1, 2))
            norm_sq = (xx * gg).sum(dim=(1, 2))
        else:
            norm_sq = torch.zeros(batch, device=act.device, dtype=torch.float32)
        if module.bias is not None and module.bias.requires_grad:
            bias_g = gout.sum(dim=1)
            norm_sq = norm_sq + bias_g.pow(2).sum(dim=1)
        self._paths.append("linear")
        return norm_sq

    def _conv_norm_sq(self, module: nn.Conv2d, pairs, batch: int) -> torch.Tensor:
        if module.groups != 1:
            raise RuntimeError(
                "example DP supports Conv2d groups=1 only, "
                f"got groups={module.groups}"
            )
        xs = []
        gs = []
        for x, grad in pairs:
            if x.dim() != 4 or grad.dim() != 4:
                raise RuntimeError(
                    "Conv2d expected NCHW activations, "
                    f"got {tuple(x.shape)} and {tuple(grad.shape)}"
                )
            self._check_batch(x, batch, "conv input")
            self._check_batch(grad, batch, "conv grad")
            unf = F.unfold(
                x,
                kernel_size=module.kernel_size,
                dilation=module.dilation,
                padding=module.padding,
                stride=module.stride,
            )
            grad_flat = grad.reshape(batch, grad.shape[1], -1)
            if unf.shape[-1] != grad_flat.shape[-1]:
                raise RuntimeError(
                    f"unfold length {unf.shape[-1]} != grad spatial {grad_flat.shape[-1]}"
                )
            xs.append(unf)
            gs.append(grad_flat)
        act = torch.cat(xs, dim=2).contiguous()   # [B, K, T]
        gout = torch.cat(gs, dim=2).contiguous()  # [B, Cout, T]
        tokens = act.shape[-1]
        n_weight = gout.shape[1] * act.shape[1]
        if module.weight is None or not module.weight.requires_grad:
            norm_sq = torch.zeros(batch, device=act.device, dtype=torch.float32)
        elif tokens * tokens <= n_weight:
            # Gram is the smaller temporary. Late ResNet layers land here.
            self._paths.append("gram")
            xx = torch.bmm(act.transpose(1, 2), act)
            gg = torch.bmm(gout.transpose(1, 2), gout)
            norm_sq = (xx * gg).sum(dim=(1, 2))
        else:
            # Explicit per-example weight gradient. The stem lands here:
            # spatial tokens dwarf the 3x3 kernel.
            self._paths.append("explicit")
            per_example = torch.bmm(gout, act.transpose(1, 2))
            norm_sq = per_example.pow(2).sum(dim=(1, 2))
        if module.bias is not None and module.bias.requires_grad:
            bias_g = gout.sum(dim=2)
            norm_sq = norm_sq + bias_g.pow(2).sum(dim=1)
        return norm_sq

    def _bn_norm_sq(self, module: nn.Module, pairs, batch: int) -> torch.Tensor:
        if module.training and self.public_prefix == 0:
            raise RuntimeError(
                "BatchNorm is in train mode, so this batch's statistics mix "
                "examples. lock_batchnorm() has to run after module.train()."
            )
        if module.training:
            # Public-reference path (Davody et al.). BN is intentionally in train
            # mode, so the gradient w.r.t. the affine parameters flows through BATCH
            # statistics, which the private lot still influences at order B/(B+M).
            # Using the running statistics here is therefore an APPROXIMATION of the
            # affine gradient, not the exact per-example one: it treats the
            # normalisation as if it were fixed at the pre-round values. The error
            # shrinks as M grows (measured: dependence falls 17x at M=128 vs M=0 in
            # the test harness) but never reaches zero, which is precisely why the
            # paper's guarantee is approximate. Recorded so it is not overclaimed.
            self._paths.append("bn-approx")
        if module.running_mean is None or module.running_var is None:
            raise RuntimeError("BatchNorm has no running buffers")
        mean = module.running_mean.detach().float()
        inv_std = torch.rsqrt(module.running_var.detach().float() + float(module.eps))
        weight_g = None
        bias_g = None
        for x, grad in pairs:
            self._check_batch(x, batch, "bn input")
            x = x.float()
            grad = grad.float()
            if isinstance(module, nn.BatchNorm2d):
                if x.dim() != 4:
                    raise RuntimeError(
                        f"BatchNorm2d expected NCHW, got {tuple(x.shape)}"
                    )
                shape = (1, -1, 1, 1)
                reduce = (2, 3)
            elif x.dim() == 2:
                shape = (1, -1)
                reduce = None
            elif x.dim() == 3:
                shape = (1, -1, 1)
                reduce = (2,)
            else:
                raise RuntimeError(
                    f"BatchNorm1d expected 2D or 3D, got {tuple(x.shape)}"
                )
            xhat = (x - mean.view(shape)) * inv_std.view(shape)
            dw = grad * xhat
            db = grad
            if reduce is not None:
                dw = dw.sum(dim=reduce)
                db = db.sum(dim=reduce)
            weight_g = dw if weight_g is None else weight_g + dw
            bias_g = db if bias_g is None else bias_g + db
        norm_sq = torch.zeros(batch, device=weight_g.device, dtype=torch.float32)
        if module.weight is not None and module.weight.requires_grad:
            norm_sq = norm_sq + weight_g.pow(2).sum(dim=1)
        if module.bias is not None and module.bias.requires_grad:
            norm_sq = norm_sq + bias_g.pow(2).sum(dim=1)
        self._paths.append("bn")
        return norm_sq

    def _gn_norm_sq(self, module: nn.GroupNorm, pairs, batch: int) -> torch.Tensor:
        groups = int(module.num_groups)
        eps = float(module.eps)
        weight_g = None
        bias_g = None
        for x, grad in pairs:
            self._check_batch(x, batch, "gn input")
            x = x.float()
            grad = grad.float()
            if x.shape[1] % groups != 0:
                raise RuntimeError(
                    f"GroupNorm channels {x.shape[1]} not divisible by {groups} groups"
                )
            grouped = x.reshape(batch, groups, -1)
            mean = grouped.mean(dim=2, keepdim=True)
            var = grouped.var(dim=2, keepdim=True, unbiased=False)
            xhat = ((grouped - mean) * torch.rsqrt(var + eps)).reshape_as(x)
            dw = grad * xhat
            db = grad
            if x.dim() > 2:
                reduce = tuple(range(2, x.dim()))
                dw = dw.sum(dim=reduce)
                db = db.sum(dim=reduce)
            weight_g = dw if weight_g is None else weight_g + dw
            bias_g = db if bias_g is None else bias_g + db
        norm_sq = torch.zeros(batch, device=weight_g.device, dtype=torch.float32)
        if module.weight is not None and module.weight.requires_grad:
            norm_sq = norm_sq + weight_g.pow(2).sum(dim=1)
        if module.bias is not None and module.bias.requires_grad:
            norm_sq = norm_sq + bias_g.pow(2).sum(dim=1)
        self._paths.append("gn")
        return norm_sq

    def _average_and_noise(self) -> None:
        # Sensitivity of each group sum is that group's clip. z is the
        # multiplier on the sum. The averaged gradient's noise std is z*C/L.
        if self.lot_size is None:
            raise RuntimeError("example DP needs lot_size to average the noised sum")
        scale = 1.0 / float(self.lot_size)
        for p in self._params:
            if p.grad is None:
                continue
            p.grad.mul_(scale)
            clip = self.clip_trap if id(p) in self._trap_param_ids else self.clip
            noise_std = self.z * clip * scale
            if noise_std > 0.0:
                if self.generator is None:
                    noise = torch.randn(
                        p.grad.shape, dtype=p.grad.dtype, device=p.grad.device,
                    )
                else:
                    noise = torch.randn(
                        p.grad.shape,
                        dtype=p.grad.dtype,
                        device=p.grad.device,
                        generator=self.generator,
                    )
                p.grad.add_(noise, alpha=noise_std)


class PoissonLotSampler:
    """Draw a fixed number of Poisson lots from a map-style dataset.

    Each step includes every example independently with probability
    `sample_rate`. The accountant's q is that rate. An empty draw yields
    nothing: the step releases no gradient and is omitted from the optimizer,
    which is conservative relative to counting a zero release.
    """

    def __init__(self, dataset, sample_rate: float, steps: int, generator=None):
        if not (0.0 < float(sample_rate) <= 1.0):
            raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate}")
        if int(steps) < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        self.dataset = dataset
        self.sample_rate = float(sample_rate)
        self.steps = int(steps)
        self.generator = generator

    def __iter__(self):
        n = len(self.dataset)
        for _ in range(self.steps):
            if self.generator is None:
                mask = torch.rand(n) < self.sample_rate
            else:
                mask = torch.rand(n, generator=self.generator) < self.sample_rate
            idx = mask.nonzero(as_tuple=False).flatten().tolist()
            if not idx:
                continue
            views1 = []
            views2 = []
            for i in idx:
                item = self.dataset[i]
                if isinstance(item, (list, tuple)) and len(item) == 2 and torch.is_tensor(item[0]):
                    x1, x2 = item
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    (x1, x2), _ = item
                else:
                    raise ValueError("Poisson BYOL lots need (x1, x2) pairs")
                views1.append(x1)
                views2.append(x2)
            yield torch.stack(views1, 0), torch.stack(views2, 0)


def _flat(module: nn.Module) -> torch.Tensor:
    parts = []
    for p in module.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            parts.append(torch.zeros(p.numel()))
        else:
            parts.append(p.grad.detach().flatten().float().cpu())
    return torch.cat(parts)


def _two_view_loss(module, x1, x2):
    y1 = module(x1)
    y2 = module(x2)
    return (y1 - y2.detach()).pow(2).sum(dim=-1) + (y2 - y1.detach()).pow(2).sum(dim=-1)


class _Tiny(nn.Module):
    """One explicit-path conv, one gram-path conv, linear bias, and BatchNorm."""

    def __init__(self):
        super().__init__()
        # 8x8, k=3 → 64 tokens per view. n_weight=9. Two views stay explicit.
        self.conv_e = nn.Conv2d(1, 1, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(1)
        self.relu = nn.ReLU(inplace=True)
        self.lift = nn.Conv2d(1, 8, kernel_size=1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d(2)
        # 2x2, k=3, pad=1 → 4 tokens per view, 8 after stacking.
        # n_weight=576, so T^2=64 takes the gram path.
        self.conv_g = nn.Conv2d(8, 8, 3, padding=1, bias=True)
        self.fc = nn.Linear(8 * 2 * 2, 5, bias=True)
        self.bn1 = nn.BatchNorm1d(5)
        self.relu2 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(5, 3, bias=False)
        self.frozen = nn.Linear(3, 3, bias=False)
        self.frozen.weight.requires_grad_(False)

    def forward(self, x):
        # Inplace residual on the BatchNorm output, then inplace ReLU.
        # Same pattern as the ResNet block's `out += identity`.
        h = self.bn2(self.conv_e(x))
        h += x
        h = self.relu(h)
        h = self.pool(self.lift(h))
        h = self.conv_g(h).flatten(1)
        h = self.relu2(self.bn1(self.fc(h)))
        z = self.fc2(h)
        return z + self.frozen(z)


def _micro_grads(module, x1, x2):
    params = [p for p in module.parameters() if p.requires_grad]
    grads = []
    for i in range(x1.shape[0]):
        module.zero_grad(set_to_none=True)
        _two_view_loss(module, x1[i : i + 1], x2[i : i + 1]).sum().backward()
        grads.append(torch.cat([p.grad.detach().flatten().float().cpu().clone() for p in params]))
    return torch.stack(grads)


def _check_example_dp() -> None:
    torch.manual_seed(0)
    net = _Tiny()
    lock_batchnorm(net)
    net.train()
    for m in net.modules():
        if isinstance(m, _BN_TYPES):
            assert m.training is False, "parent.train() unlocked BatchNorm"
            assert torch.equal(m.running_mean, torch.zeros_like(m.running_mean))
            assert torch.equal(m.running_var, torch.ones_like(m.running_var))

    x1 = torch.randn(4, 1, 8, 8)
    x2 = torch.randn(4, 1, 8, 8)
    x1[0].fill_(0.1)
    x2[0].fill_(-0.2)
    x1[1:].fill_(4.0)
    x2[1:].fill_(-3.0)

    # Per-example gradients exist only while BatchNorm ignores the batch.
    def index0(module, a, b):
        module.zero_grad(set_to_none=True)
        _two_view_loss(module, a, b)[0].backward()
        return _flat(module)

    # Same example 0, different neighbours. Eval BatchNorm must ignore the
    # neighbours. Train-mode BatchNorm normalizes by the whole batch, so it
    # cannot: a batch of 1 is illegal there, which is the same coupling.
    x1_alt = x1.clone()
    x2_alt = x2.clone()
    x1_alt[1:].mul_(-0.3)
    x2_alt[1:].mul_(0.4)
    g_full = index0(net, x1, x2)
    g_alt = index0(net, x1_alt, x2_alt)
    assert torch.allclose(g_full, g_alt, rtol=1e-5, atol=1e-6), "locked BN still couples examples"

    raw = _Tiny()
    other = _Tiny()
    other.load_state_dict(raw.state_dict())
    raw.train()
    other.train()
    coupled = index0(raw, x1, x2)
    alone = index0(other, x1_alt, x2_alt)
    assert not torch.allclose(coupled, alone, rtol=1e-3, atol=1e-4), (
        "train-mode BatchNorm did not couple examples"
    )

    net.zero_grad(set_to_none=True)
    _two_view_loss(net, x1, x2).sum().backward()
    joint = _flat(net)
    total = torch.zeros_like(joint)
    for i in range(x1.shape[0]):
        net.zero_grad(set_to_none=True)
        _two_view_loss(net, x1[i : i + 1], x2[i : i + 1]).sum().backward()
        total = total + _flat(net)
    assert torch.allclose(total, joint, rtol=1e-5, atol=1e-6), "per-example grads do not sum to the joint grad"

    micro = _micro_grads(net, x1, x2)
    view1 = []
    view2 = []
    params = [p for p in net.parameters() if p.requires_grad]
    for i in range(x1.shape[0]):
        net.zero_grad(set_to_none=True)
        y1 = net(x1[i : i + 1])
        y2 = net(x2[i : i + 1])
        (y1 - y2.detach()).pow(2).sum().backward()
        view1.append(torch.cat([p.grad.detach().flatten().float().cpu().clone() for p in params]))
        net.zero_grad(set_to_none=True)
        y1 = net(x1[i : i + 1])
        y2 = net(x2[i : i + 1])
        (y2 - y1.detach()).pow(2).sum().backward()
        view2.append(torch.cat([p.grad.detach().flatten().float().cpu().clone() for p in params]))
    view1 = torch.stack(view1)
    view2 = torch.stack(view2)
    both_sq = micro.pow(2).sum(dim=1)
    separate_sq = view1.pow(2).sum(dim=1) + view2.pow(2).sum(dim=1)
    assert not torch.allclose(both_sq, separate_sq, rtol=1e-3, atol=1e-5), (
        "two-view cross term is zero; the ghost test would not catch a missing one"
    )

    dp = ExampleDP(clip=1e6, noise_multiplier=0.0, lot_size=4)
    dp.attach(net)
    dp.attach(net)  # a second attach must not double-count the hooks
    loss = _two_view_loss(net, x1, x2)
    norms = dp.private_backward(loss)
    assert torch.allclose(norms.cpu(), micro.norm(dim=1), rtol=1e-5, atol=1e-6), (
        f"ghost norms {norms.cpu()} vs microbatch {micro.norm(dim=1)}"
    )
    assert "explicit" in dp._paths and "gram" in dp._paths, dp._paths
    assert "linear" in dp._paths and "bn" in dp._paths, dp._paths
    got = _flat(net)
    mean = micro.mean(dim=0)
    assert torch.allclose(got, mean, rtol=1e-5, atol=1e-6), "unclipped average is not the mean gradient"
    assert_batchnorm_buffers_fixed(net)

    # Inputs 1..3 are identical, so the four norms need not straddle the median.
    # Half the smallest norm clips every example.
    clip = float(micro.norm(dim=1).min()) * 0.5
    coef = (clip / micro.norm(dim=1)).clamp(max=1)
    manual = (micro * coef[:, None]).sum(dim=0) / x1.shape[0]
    dp_clip = ExampleDP(clip=clip, noise_multiplier=0.0, lot_size=4)
    dp_clip.attach(net)
    dp_clip.private_backward(_two_view_loss(net, x1, x2))
    assert torch.allclose(_flat(net), manual, rtol=1e-5, atol=1e-6), "clipped average mismatch"
    stats = dp_clip.consume_stats()
    assert stats["n"] == 4
    assert stats["clip_frac"] == 1.0, stats
    assert stats["median"] == stats["median"]

    z = 0.5
    gen = torch.Generator()
    gen.manual_seed(123)
    dp_noise = ExampleDP(clip=clip, noise_multiplier=z, generator=gen, lot_size=4)
    dp_noise.attach(net)
    dp_noise.private_backward(_two_view_loss(net, x1, x2))
    replay = torch.Generator()
    replay.manual_seed(123)
    noise_std = z * clip / x1.shape[0]
    offset = 0
    expected = manual.clone()
    for p in params:
        n = p.numel()
        noise = torch.randn(p.shape, generator=replay).flatten() * noise_std
        expected[offset : offset + n] = expected[offset : offset + n] + noise
        offset += n
    # The clipped grad matches `manual` up to fp32 rounding. A wrong scale
    # (noise std z*C on the average, or a missed /B) is many times larger.
    assert torch.allclose(_flat(net), expected, rtol=1e-5, atol=1e-5), (
        "noise draw does not match the replay"
    )

    # Calibration reads the norm and leaves the ordinary mean gradient.
    dp_cal = ExampleDP(clip=clip, noise_multiplier=0.0, calibrate=True, lot_size=4)
    dp_cal.attach(net)
    dp_cal.private_backward(_two_view_loss(net, x1, x2))
    assert torch.allclose(_flat(net), micro.mean(dim=0), rtol=1e-5, atol=1e-6)
    dp_cal.close()

    class _Bare(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(2, 2)
            self.extra = nn.Parameter(torch.zeros(2))

        def forward(self, x):
            return self.fc(x)

    try:
        ExampleDP(1.0, 0.0).attach(_Bare())
    except RuntimeError as err:
        assert "does not cover" in str(err), err
    else:
        raise AssertionError("an unhooked parameter was accepted into the clip")

    class _Grouped(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 2, 3, padding=1, groups=2)

        def forward(self, x):
            return self.conv(x).flatten(1).sum(dim=-1)

    grouped = _Grouped()
    gdp = ExampleDP(1.0, 0.0, lot_size=2)
    gdp.attach(grouped)
    try:
        gdp.private_backward(grouped(torch.randn(2, 2, 5, 5)))
    except RuntimeError as err:
        assert "groups" in str(err), err
    else:
        raise AssertionError("grouped conv was clipped")
    gdp.close()

    class _GNTiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 4, 3, padding=1, bias=False)
            self.gn = nn.GroupNorm(2, 4)
            self.fc = nn.Linear(4 * 4 * 4, 3)

        def forward(self, x):
            h = self.gn(self.conv(x)).relu()
            return self.fc(h.flatten(1))

    gn_net = _GNTiny()
    gn_x1 = torch.randn(4, 2, 4, 4)
    gn_x2 = torch.randn(4, 2, 4, 4)
    gn_micro = _micro_grads(gn_net, gn_x1, gn_x2)
    gn_dp = ExampleDP(clip=1e6, noise_multiplier=0.0, lot_size=4)
    gn_dp.attach(gn_net)
    gn_norms = gn_dp.private_backward(_two_view_loss(gn_net, gn_x1, gn_x2))
    assert torch.allclose(gn_norms.cpu(), gn_micro.norm(dim=1), rtol=1e-5, atol=1e-6), (
        f"GroupNorm ghost norms {gn_norms.cpu()} vs microbatch {gn_micro.norm(dim=1)}"
    )
    assert "gn" in gn_dp._paths, gn_dp._paths
    gn_dp.close()

    # Neighbours must not change example 0's GroupNorm gradient.
    def gn_index0(a, b):
        gn_net.zero_grad(set_to_none=True)
        _two_view_loss(gn_net, a, b)[0].backward()
        return _flat(gn_net)

    gn_alt1 = gn_x1.clone()
    gn_alt2 = gn_x2.clone()
    gn_alt1[1:].mul_(-0.3)
    gn_alt2[1:].mul_(0.4)
    assert torch.allclose(gn_index0(gn_x1, gn_x2), gn_index0(gn_alt1, gn_alt2), rtol=1e-5, atol=1e-6)

    sampler = PoissonLotSampler(
        [(gn_x1[i], gn_x2[i]) for i in range(4)], sample_rate=1.0, steps=3
    )
    lots = list(sampler)
    assert len(lots) == 3
    assert lots[0][0].shape[0] == 4

    class _TrapNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.trap = nn.Linear(4, 4, bias=False)
            self.backbone = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.backbone(self.trap(x))

    trap_net = _TrapNet()
    trap_x1 = torch.randn(4, 4)
    trap_x2 = torch.randn(4, 4)
    trap_dp = ExampleDP(clip=1.0, noise_multiplier=0.0, lot_size=4, clip_trap=100.0, calibrate=True)
    trap_dp.attach(trap_net, trap_module=trap_net.trap)
    trap_loss = _two_view_loss(trap_net, trap_x1, trap_x2)
    trap_dp.private_backward(trap_loss)
    assert trap_dp.last_trap_norms is not None
    assert trap_dp.last_norms is not None
    trap_dp.close()

    # bf16 autocast still produces a finite clipped step. The norm itself is
    # allowed to move relative to fp32; that slack is not a C adjustment.
    cast_net = _Tiny()
    lock_batchnorm(cast_net)
    cast_dp = ExampleDP(clip=1.0, noise_multiplier=0.0, lot_size=4)
    cast_dp.attach(cast_net)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        cast_loss = _two_view_loss(cast_net, x1, x2)
    cast_norms = cast_dp.private_backward(cast_loss)
    assert torch.isfinite(cast_norms).all()
    assert torch.isfinite(_flat(cast_net)).all()
    assert_batchnorm_buffers_fixed(cast_net)
    cast_dp.close()
    dp.close()
    print("example_dp: self-checks passed")


def _check_byol_wiring() -> None:
    """The BYOL step locks BatchNorm, clips, and refuses a moved buffer."""
    from BYOL import SimpleBYOL

    torch.manual_seed(1)

    class _Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(2)
            self.relu = nn.ReLU(inplace=True)
            self.fc = nn.Linear(2 * 4 * 4, 3)

        def forward(self, x, normalize=False):
            h = self.relu(self.bn(self.conv(x)))
            return self.fc(h.flatten(1))

    online = _Enc()
    target = _Enc()
    target.load_state_dict(online.state_dict())
    predictor = nn.Sequential(
        nn.Linear(3, 4),
        nn.BatchNorm1d(4),
        nn.ReLU(inplace=True),
        nn.Linear(4, 3),
    )
    for module in (online, target, predictor):
        for m in module.modules():
            if isinstance(m, _BN_TYPES):
                m.running_mean.fill_(5)
                m.running_var.fill_(2)

    dp = ExampleDP(clip=0.5, noise_multiplier=0.25, lot_size=4)
    trainer = SimpleBYOL(
        online_encoder=online,
        target_encoder=target,
        predictor=predictor,
        lr=0.01,
        local_epochs=1,
        dataset_len=2,
        total_rounds=1,
        example_dp=dp,
    )
    before = online.fc.weight.detach().clone()
    batch = torch.randn(4, 1, 4, 4)
    loss = trainer.train([(batch, batch), (batch, batch)], epochs=1, server_round=1.0)
    assert loss == loss and loss > 0.0
    assert not torch.equal(online.fc.weight, before)
    assert_batchnorm_buffers_fixed(online)
    assert_batchnorm_buffers_fixed(target)
    assert_batchnorm_buffers_fixed(predictor)
    stats = dp.consume_stats()
    assert stats["n"] == 8, stats
    assert online.training is True
    assert online.bn.training is False
    # Hooks were closed, so a plain backward is not double-counted.
    online.zero_grad(set_to_none=True)
    trainer.example_dp = None
    plain = trainer.train([(batch, batch)], epochs=1, server_round=1.0)
    assert plain == plain
    print("example_dp: BYOL wiring passed")


if __name__ == "__main__":
    _check_example_dp()
    _check_byol_wiring()
