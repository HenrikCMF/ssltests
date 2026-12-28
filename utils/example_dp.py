"""Per-example DP-SGD for one local BYOL step.

The lot is a Poisson sample of the client's dataset at rate
q = expected_lot / dataset_size. Empty lots skip the optimizer step and
release nothing.

GroupNorm keeps example i's gradient independent of example j, which is what
makes the per-example clip well defined. GroupNorm is the default when no
public set is given: it has no batch statistics. With a public reference
block, BatchNorm uses public-only mean and variance, so the affine clip is
exact and neighbor-independent.

Each trainable leaf module is one layer. For every example, that layer's
gradient is clipped to the same radius C. A high-norm layer therefore cannot
rescale any other layer. With K clipped leaves the concatenated per-example
gradient has L2 sensitivity C*sqrt(K) (add or remove one example). The K
layers share one Poisson draw, so the lot is one joint subsampled-Gaussian
release. The accountant solves z_joint for that release over T lots. Each
layer sum is noised by N(0, (z_layer C)^2 I) with z_layer = z_joint*sqrt(K),
which is the same mechanism as one Gaussian of multiplier z_joint on the
concatenated query.

Dividing by the expected lot size is post-processing, so the optimizer
gradient has per-coordinate std z_layer*C/L. Momentum and the EMA target only
see these already-noised steps. There is no second noise on the uploaded
round delta. The clip never inspects module names or special-cases any
submodule.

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
from torch.utils.data import DataLoader


_LEAF_TYPES = (nn.Conv2d, nn.Linear, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)
_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d)
_WS_TYPES = ("WSConv2d", "WSLinear")
_CONV_BATCH_CHUNK = 32


def count_clip_layers(*roots: nn.Module) -> int:
    """Number of trainable leaf modules clipped by ExampleDP."""
    seen = set()
    n = 0
    for root in roots:
        for sub in root.modules():
            if id(sub) in seen or not isinstance(sub, _LEAF_TYPES):
                continue
            if any(p.requires_grad for p in sub.parameters(recurse=False)):
                seen.add(id(sub))
                n += 1
    return n


class ExampleDP:
    """Per-example, per-layer clip and subsampled-Gaussian noise for a BYOL step.

    `clip` is the L2 radius C of each layer's ∇ℓ_i, where ℓ_i is the
    unreduced per-example loss (both views), not ∇(ℓ_i / B). Every layer
    uses that same C. `noise_multiplier` is the per-layer z_layer in
    N(0, (z_layer C)^2 I) on each layer's sum of clipped gradients. With K
    layers that is z_joint * sqrt(K), so the concatenated release has
    multiplier z_joint and sensitivity C*sqrt(K). `calibrate=True` records
    the norms and takes an ordinary mean backward: no clip, no noise, not
    private. `lot_size` is the expected Poisson lot L used to average the
    noised sum. `generator`, when set, must live on the same device as the
    parameters.
    """

    def __init__(
        self,
        clip: float,
        noise_multiplier: float,
        calibrate: bool = False,
        generator: torch.Generator | None = None,
        lot_size: int | None = None,
        poisson: bool = False,
        sample_rate: float | None = None,
    ):
        self.clip = float(clip)
        self.z = float(noise_multiplier)
        self.calibrate = bool(calibrate)
        self.generator = generator
        self.lot_size = None if lot_size is None else int(lot_size)
        self.poisson = bool(poisson)
        self.sample_rate = None if sample_rate is None else float(sample_rate)
        if not self.calibrate and self.clip <= 0.0:
            raise ValueError(f"clip C must be > 0, got {self.clip}")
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
        self._norm_log: list[torch.Tensor] = []
        self._layer_norm_log: list[torch.Tensor] = []
        self._paths: list[str] = []
        self._recording = False
        self.last_norms: torch.Tensor | None = None
        self.last_layer_norms: torch.Tensor | None = None
        self.n_layers = 0

    def attach(self, *roots: nn.Module) -> None:
        """Hook every trainable Conv, Linear, BatchNorm, and GroupNorm under `roots`.

        Call this before the forward. The target network is not a root: it
        does not require grad. A second attach drops the previous hooks, so a
        cached module is not double-counted.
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
        self.n_layers = len(self._leaves)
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
        self._roots.clear()
        self._attached = False
        self._recording = False
        self.n_layers = 0

    def private_backward(self, per_example_loss: torch.Tensor) -> torch.Tensor:
        """Clip, average, and noise `per_example_loss` of shape [B].

        One backward captures activations and output gradients. Per-layer
        norms and the clipped summed gradients are formed from those tensors.
        The parameter gradient left for the optimizer is the noised average
        of the clipped gradients. Returns the full per-example L2 norms.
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
        self._paths.clear()
        self._captured = {id(leaf): [] for leaf in self._leaves}
        self._recording = True
        try:
            # The capture backward is the last use of the graph unless
            # calibration needs a second mean backward on the same loss.
            per_example_loss.sum().backward(retain_graph=self.calibrate)
            if not any(self._captured.values()):
                raise RuntimeError(
                    "example DP saw no per-example activations. "
                    "attach() has to run before the forward that produced this loss."
                )
            # Drop the unclipped joint grads before the leaf loop so they do
            # not coexist with captured activations. Calibration still needs
            # the graph for a later mean backward, so it zeros afterwards.
            if not self.calibrate:
                self._zero_grads()
            norms, layer_norms = self._clip_from_captured(batch, per_example_loss.device)
            self.last_norms = norms.detach()
            self.last_layer_norms = layer_norms.detach()
            self._norm_log.append(norms.detach().float().cpu())
            self._layer_norm_log.append(layer_norms.detach().float().cpu())
            self._recording = False
            if self.calibrate:
                self._zero_grads()
                per_example_loss.mean().backward()
                return norms
            self._average_and_noise()
            return norms
        finally:
            self._recording = False
            self._captured = {id(leaf): [] for leaf in self._leaves}

    def consume_stats(self) -> dict:
        """Median, p90, max, and clip fraction of the norms since the last call."""
        empty = {
            "median": float("nan"),
            "p90": float("nan"),
            "max": float("nan"),
            "clip_frac": 0.0,
            "n": 0,
            "layer_median": float("nan"),
            "layer_p90": float("nan"),
            "layer_max": float("nan"),
        }
        if not self._norm_log:
            self._layer_norm_log.clear()
            return empty
        norms = torch.cat(self._norm_log)
        self._norm_log.clear()
        stats = {
            "median": float(torch.quantile(norms, 0.5)),
            "p90": float(torch.quantile(norms, 0.9)),
            "max": float(norms.max()),
            "clip_frac": 0.0,
            "n": int(norms.numel()),
            "layer_median": float("nan"),
            "layer_p90": float("nan"),
            "layer_max": float("nan"),
        }
        if self._layer_norm_log:
            layers = torch.cat(self._layer_norm_log)
            stats["clip_frac"] = float((layers > self.clip).float().mean())
            stats["layer_median"] = float(torch.quantile(layers, 0.5))
            stats["layer_p90"] = float(torch.quantile(layers, 0.9))
            stats["layer_max"] = float(layers.max())
        self._layer_norm_log.clear()
        return stats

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
            saved = x.detach().clone()

            def _grab(grad, activation=saved):
                # Fires once per backward. Later backwards apply the clip
                # and must not record another norm.
                if not dp._recording or grad is None:
                    return None
                dp._captured[module_id].append((activation, grad.detach().clone()))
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

    def _layer_stats(self, module: nn.Module, pairs, batch: int):
        if isinstance(module, nn.Linear):
            return self._linear_stats(module, pairs, batch)
        if isinstance(module, _BN_TYPES):
            return self._bn_stats(module, pairs, batch)
        if isinstance(module, nn.GroupNorm):
            return self._gn_stats(module, pairs, batch)
        raise RuntimeError(f"no per-example norm for {type(module).__name__}")

    def _clip_from_captured(
        self, batch: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-leaf norms, and clipped grads unless calibrating.

        Each leaf pops its captured pairs, forms that leaf's norms, optionally
        writes the clipped sum, then drops the pairs before the next leaf.
        """
        full_sq = torch.zeros(batch, device=device, dtype=torch.float32)
        layer_norms = []
        for module in self._leaves:
            raw = self._captured.pop(id(module), None) or []
            if not raw:
                layer_norms.append(torch.zeros(batch, device=device, dtype=torch.float32))
                continue
            if isinstance(module, nn.Conv2d):
                part = self._conv_clip(module, raw, batch)
                payload = None
            else:
                part, payload = self._layer_stats(module, raw, batch)
            full_sq = full_sq + part
            layer_norm = torch.sqrt(part.clamp_min(0))
            layer_norms.append(layer_norm)
            if not self.calibrate and not isinstance(module, nn.Conv2d):
                coef = (self.clip / layer_norm.clamp_min(1e-12)).clamp(max=1)
                if isinstance(module, nn.Linear):
                    self._linear_clipped_grad(module, payload, coef)
                elif isinstance(module, (_BN_TYPES, nn.GroupNorm)):
                    self._affine_clipped_grad(module, payload, coef)
                else:
                    raise RuntimeError(f"no clipped gradient for {type(module).__name__}")
        return torch.sqrt(full_sq.clamp_min(0)), torch.stack(layer_norms, dim=1)

    def _assign_grad(self, param: torch.nn.Parameter | None, value: torch.Tensor) -> None:
        if param is None or not param.requires_grad:
            return
        param.grad = value.reshape_as(param).to(dtype=param.dtype)

    def _check_batch(self, tensor: torch.Tensor, batch: int, what: str) -> None:
        if tensor.shape[0] != batch:
            raise RuntimeError(
                f"{what} has batch {tensor.shape[0]}, loss has batch {batch}"
            )

    def _linear_stats(self, module: nn.Linear, pairs, batch: int):
        xs = []
        gs = []
        for x, grad in pairs:
            self._check_batch(x, batch, "linear input")
            self._check_batch(grad, batch, "linear grad")
            x = x.float().reshape(batch, -1, x.shape[-1])
            grad = grad.float().reshape(batch, -1, grad.shape[-1])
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
        return norm_sq, (act, gout)

    def _conv_chunk(self, module: nn.Conv2d, pairs, start: int, end: int):
        """Unfold one batch chunk from raw captured (act, grad) pairs."""
        chunk = end - start
        xs = []
        gs = []
        for x, grad in pairs:
            if x.dim() != 4 or grad.dim() != 4:
                raise RuntimeError(
                    "Conv2d expected NCHW activations, "
                    f"got {tuple(x.shape)} and {tuple(grad.shape)}"
                )
            x = x[start:end].float()
            grad = grad[start:end].float()
            if x.shape[0] != chunk or grad.shape[0] != chunk:
                raise RuntimeError(
                    f"conv chunk [{start}:{end}] got {x.shape[0]}/{grad.shape[0]} rows"
                )
            unf = F.unfold(
                x,
                kernel_size=module.kernel_size,
                dilation=module.dilation,
                padding=module.padding,
                stride=module.stride,
            )
            grad_flat = grad.reshape(chunk, grad.shape[1], -1)
            if unf.shape[-1] != grad_flat.shape[-1]:
                raise RuntimeError(
                    f"unfold length {unf.shape[-1]} != grad spatial {grad_flat.shape[-1]}"
                )
            xs.append(unf)
            gs.append(grad_flat)
        act = torch.cat(xs, dim=2).contiguous()   # [Bc, K, T]
        gout = torch.cat(gs, dim=2).contiguous()  # [Bc, Cout, T]
        return act, gout

    def _conv_clip(self, module: nn.Conv2d, pairs, batch: int) -> torch.Tensor:
        """Norm and, unless calibrating, clip one Conv2d leaf in a single chunk loop."""
        if module.groups != 1:
            raise RuntimeError(
                "example DP supports Conv2d groups=1 only, "
                f"got groups={module.groups}"
            )
        for x, grad in pairs:
            self._check_batch(x, batch, "conv input")
            self._check_batch(grad, batch, "conv grad")
        device = pairs[0][0].device
        norm_sq = torch.zeros(batch, device=device, dtype=torch.float32)
        has_weight = module.weight is not None and module.weight.requires_grad
        has_bias = module.bias is not None and module.bias.requires_grad
        path = None
        weight_acc = None
        bias_acc = None
        for start in range(0, batch, _CONV_BATCH_CHUNK):
            end = min(start + _CONV_BATCH_CHUNK, batch)
            act_c, gout_c = self._conv_chunk(module, pairs, start, end)
            tokens = act_c.shape[-1]
            n_weight = gout_c.shape[1] * act_c.shape[1]
            per_example = None
            if not has_weight:
                chunk_sq = torch.zeros(end - start, device=device, dtype=torch.float32)
            elif tokens * tokens <= n_weight:
                # Gram is the smaller temporary. Late ResNet layers land here.
                path = "gram"
                xx = torch.bmm(act_c.transpose(1, 2), act_c)
                gg = torch.bmm(gout_c.transpose(1, 2), gout_c)
                chunk_sq = (xx * gg).sum(dim=(1, 2))
            else:
                # Explicit per-example weight gradient. The stem lands here:
                # spatial tokens dwarf the 3x3 kernel.
                path = "explicit"
                per_example = torch.bmm(gout_c, act_c.transpose(1, 2))
                chunk_sq = per_example.pow(2).sum(dim=(1, 2))
            if has_bias:
                bias_g = gout_c.sum(dim=2)
                chunk_sq = chunk_sq + bias_g.pow(2).sum(dim=1)
            norm_sq[start:end] = chunk_sq
            if self.calibrate:
                continue
            coef_c = (self.clip / torch.sqrt(chunk_sq.clamp_min(0)).clamp_min(1e-12)).clamp(max=1)
            if per_example is not None:
                chunk_w = torch.einsum("b,bok->ok", coef_c, per_example)
                weight_acc = chunk_w if weight_acc is None else weight_acc + chunk_w
                if has_bias:
                    gout_c.mul_(coef_c[:, None, None])
                    chunk_b = gout_c.sum(dim=(0, 2))
                    bias_acc = chunk_b if bias_acc is None else bias_acc + chunk_b
            else:
                gout_c.mul_(coef_c[:, None, None])
                if has_weight:
                    chunk_w = torch.matmul(
                        gout_c.permute(1, 0, 2).reshape(gout_c.shape[1], -1),
                        act_c.permute(0, 2, 1).reshape(-1, act_c.shape[1]),
                    )
                    weight_acc = chunk_w if weight_acc is None else weight_acc + chunk_w
                if has_bias:
                    chunk_b = gout_c.sum(dim=(0, 2))
                    bias_acc = chunk_b if bias_acc is None else bias_acc + chunk_b
        if path is not None:
            self._paths.append(path)
        if not self.calibrate:
            self._assign_grad(module.weight, weight_acc)
            self._assign_grad(module.bias, bias_acc)
        return norm_sq

    def _bn_stats(self, module: nn.Module, pairs, batch: int):
        if module.training:
            raise RuntimeError(
                "BatchNorm is in train mode, so this batch's statistics mix "
                "examples. Example DP with BatchNorm needs public-only statistics."
            )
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
        return norm_sq, (weight_g, bias_g)

    def _gn_stats(self, module: nn.GroupNorm, pairs, batch: int):
        groups = int(module.num_groups)
        eps = float(module.eps)
        weight_g = None
        bias_g = None
        for x, grad in pairs:
            self._check_batch(x, batch, "gn input")
            x = x.float()
            grad = grad.float()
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
        return norm_sq, (weight_g, bias_g)

    def _linear_clipped_grad(self, module: nn.Linear, payload, coef: torch.Tensor) -> None:
        act, gout = payload
        gout = gout * coef[:, None, None]
        weight_acc = None
        bias_acc = None
        if module.weight is not None and module.weight.requires_grad:
            weight_acc = torch.einsum("bto,bti->oi", gout, act)
        if module.bias is not None and module.bias.requires_grad:
            bias_acc = gout.sum(dim=(0, 1))
        self._assign_grad(module.weight, weight_acc)
        self._assign_grad(module.bias, bias_acc)

    def _affine_clipped_grad(self, module: nn.Module, payload, coef: torch.Tensor) -> None:
        weight_g, bias_g = payload
        weight_acc = None
        bias_acc = None
        if module.weight is not None and module.weight.requires_grad:
            weight_acc = (weight_g * coef[:, None]).sum(dim=0)
        if module.bias is not None and module.bias.requires_grad:
            bias_acc = (bias_g * coef[:, None]).sum(dim=0)
        self._assign_grad(module.weight, weight_acc)
        self._assign_grad(module.bias, bias_acc)

    def _average_and_noise(self) -> None:
        # z is the per-layer multiplier z_layer = z_joint * sqrt(K). Each
        # layer sum is noised by N(0, (z C)^2 I). The averaged gradient's
        # noise std is z*C/L. The concatenated query has multiplier z_joint
        # and sensitivity C*sqrt(K).
        if self.lot_size is None:
            raise RuntimeError("example DP needs lot_size to average the noised sum")
        scale = 1.0 / float(self.lot_size)
        noise_std = self.z * self.clip * scale
        for p in self._params:
            if p.grad is None:
                continue
            p.grad.mul_(scale)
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


class PoissonBatchSampler:
    """Yield Poisson index lists for a map-style dataset.

    Each step includes every example independently with probability
    `sample_rate`. The accountant's q is that rate. An empty draw yields an
    empty list: the step releases no gradient and is omitted from the
    optimizer, which is conservative relative to counting a zero release.
    """

    def __init__(
        self,
        dataset_size: int,
        sample_rate: float,
        steps: int,
        generator: torch.Generator | None = None,
    ):
        if not (0.0 < float(sample_rate) <= 1.0):
            raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate}")
        if int(steps) < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if int(dataset_size) < 1:
            raise ValueError(f"dataset_size must be >= 1, got {dataset_size}")
        self.dataset_size = int(dataset_size)
        self.sample_rate = float(sample_rate)
        self.steps = int(steps)
        self.generator = generator

    def __iter__(self):
        n = self.dataset_size
        for _ in range(self.steps):
            if self.generator is None:
                mask = torch.rand(n) < self.sample_rate
            else:
                mask = torch.rand(n, generator=self.generator) < self.sample_rate
            yield mask.nonzero(as_tuple=False).flatten().tolist()

    def __len__(self) -> int:
        return self.steps


class _EmptySafeCollate:
    """Picklable collate that turns an empty Poisson draw into None."""

    def __init__(self, collate):
        self.collate = collate

    def __call__(self, batch):
        if not batch:
            return None
        return self.collate(batch)


def poisson_loader(
    train_loader: DataLoader,
    sample_rate: float,
    steps: int,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """DataLoader of Poisson lots that keeps the source loader's workers."""
    sampler = PoissonBatchSampler(
        len(train_loader.dataset), sample_rate, steps, generator
    )
    kwargs = {
        "dataset": train_loader.dataset,
        "batch_sampler": sampler,
        "num_workers": train_loader.num_workers,
        "collate_fn": _EmptySafeCollate(train_loader.collate_fn),
        "pin_memory": train_loader.pin_memory,
    }
    if train_loader.num_workers > 0:
        kwargs["prefetch_factor"] = train_loader.prefetch_factor
        kwargs["persistent_workers"] = train_loader.persistent_workers
    return DataLoader(**kwargs)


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


def _flat_params(params) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is None:
            parts.append(torch.zeros(p.numel()))
        else:
            parts.append(p.grad.detach().flatten().float().cpu())
    return torch.cat(parts)


def _two_view_loss(module, x1, x2):
    y1 = module(x1)
    y2 = module(x2)
    return (y1 - y2.detach()).pow(2).sum(dim=-1) + (y2 - y1.detach()).pow(2).sum(dim=-1)


class _TinyGN(nn.Module):
    """One explicit-path conv, one gram-path conv, linear bias, and GroupNorm."""

    def __init__(self):
        super().__init__()
        # 8x8, k=3 → 64 tokens per view. n_weight=9. Two views stay explicit.
        self.conv_e = nn.Conv2d(1, 1, 3, padding=1, bias=True)
        self.gn2 = nn.GroupNorm(1, 1)
        self.relu = nn.ReLU(inplace=True)
        self.lift = nn.Conv2d(1, 8, kernel_size=1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d(2)
        # 2x2, k=3, pad=1 → 4 tokens per view, 8 after stacking.
        # n_weight=576, so T^2=64 takes the gram path.
        self.conv_g = nn.Conv2d(8, 8, 3, padding=1, bias=True)
        self.fc = nn.Linear(8 * 2 * 2, 5, bias=True)
        self.gn1 = nn.GroupNorm(1, 5)
        self.relu2 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(5, 3, bias=False)
        self.frozen = nn.Linear(3, 3, bias=False)
        self.frozen.weight.requires_grad_(False)

    def forward(self, x):
        h = self.gn2(self.conv_e(x))
        h += x
        h = self.relu(h)
        h = self.pool(self.lift(h))
        h = self.conv_g(h).flatten(1)
        h = self.relu2(self.gn1(self.fc(h)))
        z = self.fc2(h)
        return z + self.frozen(z)


def _per_layer_clipped_mean(module, x1, x2, clip: float) -> torch.Tensor:
    leaves = []
    for sub in module.modules():
        if isinstance(sub, _LEAF_TYPES) and any(
            p.requires_grad for p in sub.parameters(recurse=False)
        ):
            leaves.append(sub)
    params = [p for p in module.parameters() if p.requires_grad]
    acc = [torch.zeros(p.numel()) for p in params]
    index = {id(p): i for i, p in enumerate(params)}
    for i in range(x1.shape[0]):
        module.zero_grad(set_to_none=True)
        _two_view_loss(module, x1[i : i + 1], x2[i : i + 1]).sum().backward()
        for leaf in leaves:
            local = [p for p in leaf.parameters(recurse=False) if p.requires_grad]
            vec = torch.cat([p.grad.detach().flatten().float().cpu() for p in local])
            coef = min(1.0, clip / max(float(vec.norm()), 1e-12))
            for p in local:
                acc[index[id(p)]] += coef * p.grad.detach().flatten().float().cpu()
    return torch.cat(acc) / float(x1.shape[0])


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
    net = _TinyGN()
    net.train()

    x1 = torch.randn(4, 1, 8, 8)
    x2 = torch.randn(4, 1, 8, 8)
    x1[0].fill_(0.1)
    x2[0].fill_(-0.2)
    x1[1:].fill_(4.0)
    x2[1:].fill_(-3.0)

    def index0(module, a, b):
        module.zero_grad(set_to_none=True)
        _two_view_loss(module, a, b)[0].backward()
        return _flat(module)

    x1_alt = x1.clone()
    x2_alt = x2.clone()
    x1_alt[1:].mul_(-0.3)
    x2_alt[1:].mul_(0.4)
    assert torch.allclose(index0(net, x1, x2), index0(net, x1_alt, x2_alt), rtol=1e-5, atol=1e-5), (
        "GroupNorm still couples examples"
    )

    net.zero_grad(set_to_none=True)
    _two_view_loss(net, x1, x2).sum().backward()
    joint = _flat(net)
    total = torch.zeros_like(joint)
    for i in range(x1.shape[0]):
        net.zero_grad(set_to_none=True)
        _two_view_loss(net, x1[i : i + 1], x2[i : i + 1]).sum().backward()
        total = total + _flat(net)
    assert torch.allclose(total, joint, rtol=1e-5, atol=1e-5), "per-example grads do not sum to the joint grad"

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
    assert torch.allclose(norms.cpu(), micro.norm(dim=1), rtol=1e-5, atol=1e-5), (
        f"ghost norms {norms.cpu()} vs microbatch {micro.norm(dim=1)}"
    )
    assert "explicit" in dp._paths and "gram" in dp._paths, dp._paths
    assert "linear" in dp._paths and "gn" in dp._paths, dp._paths
    got = _flat(net)
    mean = micro.mean(dim=0)
    assert torch.allclose(got, mean, rtol=1e-5, atol=1e-5), "unclipped average is not the mean gradient"

    clip = float(micro.norm(dim=1).min()) * 0.5
    manual = _per_layer_clipped_mean(net, x1, x2, clip)
    dp_clip = ExampleDP(clip=clip, noise_multiplier=0.0, lot_size=4)
    dp_clip.attach(net)
    dp_clip.private_backward(_two_view_loss(net, x1, x2))
    assert torch.allclose(_flat(net), manual, rtol=1e-5, atol=1e-5), "clipped average mismatch"
    stats = dp_clip.consume_stats()
    assert stats["n"] == 4
    assert stats["clip_frac"] > 0.0, stats
    assert stats["layer_max"] == stats["layer_max"]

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
    assert torch.allclose(_flat(net), expected, rtol=1e-5, atol=1e-5), (
        "noise draw does not match the replay"
    )

    dp_cal = ExampleDP(clip=clip, noise_multiplier=0.0, calibrate=True, lot_size=4)
    dp_cal.attach(net)
    dp_cal.private_backward(_two_view_loss(net, x1, x2))
    assert torch.allclose(_flat(net), micro.mean(dim=0), rtol=1e-5, atol=1e-5)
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

    def gn_index0(a, b):
        gn_net.zero_grad(set_to_none=True)
        _two_view_loss(gn_net, a, b)[0].backward()
        return _flat(gn_net)

    gn_alt1 = gn_x1.clone()
    gn_alt2 = gn_x2.clone()
    gn_alt1[1:].mul_(-0.3)
    gn_alt2[1:].mul_(0.4)
    assert torch.allclose(gn_index0(gn_x1, gn_x2), gn_index0(gn_alt1, gn_alt2), rtol=1e-5, atol=1e-6)

    sampler = PoissonBatchSampler(4, sample_rate=1.0, steps=3)
    lots = list(sampler)
    assert len(lots) == 3
    assert lots[0] == [0, 1, 2, 3]

    class _WideNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.wide = nn.Linear(4, 4, bias=False)
            self.small = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            wide = self.wide(x)
            small = self.small(x + wide.detach())
            return small + 100.0 * wide.mean(dim=-1, keepdim=True)

    wide_net = _WideNet()
    wide_x1 = torch.randn(4, 4)
    wide_x2 = torch.randn(4, 4)
    small_params = [p for p in wide_net.small.parameters() if p.requires_grad]
    wide_params = [p for p in wide_net.wide.parameters() if p.requires_grad]
    small_micro = []
    wide_micro = []
    for i in range(4):
        wide_net.zero_grad(set_to_none=True)
        _two_view_loss(wide_net, wide_x1[i : i + 1], wide_x2[i : i + 1]).sum().backward()
        small_micro.append(_flat_params(small_params))
        wide_micro.append(_flat_params(wide_params))
    small_micro = torch.stack(small_micro)
    wide_micro = torch.stack(wide_micro)
    assert float(wide_micro.norm(dim=1).median()) > 50.0 * float(small_micro.norm(dim=1).median())
    C = 1.0
    ref_small = (
        small_micro * (C / small_micro.norm(dim=1).clamp_min(1e-12)).clamp(max=1)[:, None]
    ).sum(0) / 4
    wide_dp = ExampleDP(clip=C, noise_multiplier=0.0, lot_size=4)
    wide_dp.attach(wide_net)
    wide_dp.private_backward(_two_view_loss(wide_net, wide_x1, wide_x2))
    got_small = _flat_params(small_params)
    assert torch.allclose(got_small, ref_small, rtol=1e-5, atol=1e-5), (
        f"per-layer clip let the wide layer rescale the small layer {(got_small - ref_small).norm()}"
    )
    wide_dp.close()

    # Joint sensitivity: K layers clipped to C, concatenated L2 <= C*sqrt(K).
    # Per-layer noise z_joint*sqrt(K)*C is one Gaussian of multiplier z_joint
    # on that concatenated query.
    leaves = [
        sub for sub in net.modules()
        if isinstance(sub, _LEAF_TYPES) and any(
            p.requires_grad for p in sub.parameters(recurse=False)
        )
    ]
    k_layers = len(leaves)
    assert k_layers == count_clip_layers(net)
    C_joint = 0.7
    concat_norms = []
    for i in range(x1.shape[0]):
        net.zero_grad(set_to_none=True)
        _two_view_loss(net, x1[i : i + 1], x2[i : i + 1]).sum().backward()
        parts = []
        for leaf in leaves:
            local = [p for p in leaf.parameters(recurse=False) if p.requires_grad]
            vec = torch.cat([p.grad.detach().flatten().float().cpu() for p in local])
            coef = min(1.0, C_joint / max(float(vec.norm()), 1e-12))
            parts.append(coef * vec)
        concat_norms.append(float(torch.cat(parts).norm()))
    bound = C_joint * (k_layers ** 0.5)
    assert max(concat_norms) <= bound + 1e-5, (max(concat_norms), bound, k_layers)
    z_joint = 1.3
    z_layer = z_joint * (k_layers ** 0.5)
    assert abs(z_layer * C_joint - z_joint * C_joint * (k_layers ** 0.5)) < 1e-12
    joint_dp = ExampleDP(clip=C_joint, noise_multiplier=z_layer, lot_size=4)
    joint_dp.attach(net)
    assert joint_dp.n_layers == k_layers
    joint_dp.close()

    _check_loki_noise()

    # Eval-mode BatchNorm affine norms, used only by the public-reference path.
    class _BNTiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 4, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(4)
            self.fc = nn.Linear(4 * 4 * 4, 3)

        def forward(self, x):
            h = self.bn(self.conv(x)).relu()
            return self.fc(h.flatten(1))

    bn_net = _BNTiny()
    bn_net.eval()
    bn_x1 = torch.randn(4, 2, 4, 4)
    bn_x2 = torch.randn(4, 2, 4, 4)
    bn_micro = _micro_grads(bn_net, bn_x1, bn_x2)
    bn_dp = ExampleDP(clip=1e6, noise_multiplier=0.0, lot_size=4)
    bn_dp.attach(bn_net)
    bn_norms = bn_dp.private_backward(_two_view_loss(bn_net, bn_x1, bn_x2))
    assert torch.allclose(bn_norms.cpu(), bn_micro.norm(dim=1), rtol=1e-5, atol=1e-6), (
        f"eval BatchNorm ghost norms {bn_norms.cpu()} vs microbatch {bn_micro.norm(dim=1)}"
    )
    bn_dp.close()

    # bf16 autocast still produces a finite clipped step. The norm itself is
    # allowed to move relative to fp32; that slack is not a C adjustment.
    cast_net = _TinyGN()
    cast_dp = ExampleDP(clip=1.0, noise_multiplier=0.0, lot_size=4)
    cast_dp.attach(cast_net)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        cast_loss = _two_view_loss(cast_net, x1, x2)
    cast_norms = cast_dp.private_backward(cast_loss)
    assert torch.isfinite(cast_norms).all()
    assert torch.isfinite(_flat(cast_net)).all()
    cast_dp.close()
    dp.close()
    print("example_dp: self-checks passed")


def _check_loki_noise() -> None:
    """A high-norm leak layer must not rescale the backbone, and noise must hide it."""
    from attacks import Loki, LokiConfig

    torch.manual_seed(0)
    cfg = LokiConfig(
        image_shape=(3, 8, 8),
        num_clients=1,
        local_dataset_size=8,
        fc_multiplier=4,
        csf=1e5,
        fedavg=True,
        device="cpu",
        rel_floor=0.0,
    )
    loki = Loki(cfg)

    class _Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
            self.gn = nn.GroupNorm(2, 8)
            self.fc = nn.Linear(8, 4)

        def forward(self, x):
            h = self.gn(self.conv(x)).relu().mean(dim=(2, 3))
            return self.fc(h)

    class _Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.leak = loki.build_module(active_cid=0)
            self.net = _Backbone()

        def forward(self, x):
            return self.net(self.leak(x, residual=True))

    images = []
    for brightness in (0.15, 0.35, 0.55, 0.75):
        images.append(torch.full((3, 8, 8), brightness))
    x = torch.stack(images).clamp(0, 1)
    y = torch.tensor([0, 1, 2, 3])

    def cosine(a, b):
        a = a.reshape(-1).float()
        b = b.reshape(-1).float()
        return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))

    def fired_cosine(weight_update):
        frags, mass = loki.reconstruct_with_fired(weight_update, target_cid=0)
        fired = loki.fired_mask(mass, rel_floor=0.0)
        scores = []
        for i in range(x.shape[0]):
            best = 0.0
            for j in range(frags.shape[0]):
                if bool(fired[j]):
                    best = max(best, abs(cosine(frags[j], x[i])))
            scores.append(best)
        return sum(scores) / len(scores)

    def run(clip, z):
        enc = _Enc()
        enc.train()
        before_fc1 = enc.leak.fc1.weight.detach().clone()
        before_bb = enc.net.conv.weight.detach().clone()
        dp = ExampleDP(clip=clip, noise_multiplier=z, lot_size=4)
        dp.attach(enc)
        per = torch.nn.functional.cross_entropy(enc(x), y, reduction="none")
        dp.private_backward(per)
        with torch.no_grad():
            for p in enc.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-1.0)
        recon = fired_cosine(before_fc1 - enc.leak.fc1.weight.detach())
        bb = float((enc.net.conv.weight.detach() - before_bb).norm())
        dp.close()
        return recon, bb

    clean, _ = run(1e9, 0.0)
    clipped, bb_clip = run(1.0, 0.0)
    noisy, _ = run(1.0, 2.4)
    assert clean > 0.95, f"armed leak did not reconstruct: {clean}"
    assert clipped > 0.95, f"clipping alone hid the leak: {clipped}"
    assert noisy < 0.5, f"DP noise left the leak readable: {noisy}"

    torch.manual_seed(0)
    plain = _Backbone()
    plain.train()
    before = plain.conv.weight.detach().clone()
    dp = ExampleDP(clip=1.0, noise_multiplier=0.0, lot_size=4)
    dp.attach(plain)
    per = torch.nn.functional.cross_entropy(plain(x), y, reduction="none")
    dp.private_backward(per)
    with torch.no_grad():
        plain.conv.weight.add_(plain.conv.weight.grad, alpha=-1.0)
    bb_plain = float((plain.conv.weight.detach() - before).norm())
    dp.close()
    assert bb_clip > 0.2 * bb_plain, (
        f"high-norm leak crushed the backbone update {bb_clip} vs {bb_plain}"
    )
    print(
        f"example_dp: leak check clean={clean:.3f} clipped={clipped:.3f} "
        f"noisy={noisy:.3f} backbone={bb_clip:.3f}/{bb_plain:.3f}"
    )


def _check_byol_wiring() -> None:
    """The BYOL step clips GroupNorm lots and leaves the non-DP path alone."""
    from BYOL import SimpleBYOL

    torch.manual_seed(1)

    class _Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, 3, padding=1, bias=False)
            self.gn = nn.GroupNorm(1, 2)
            self.relu = nn.ReLU(inplace=True)
            self.fc = nn.Linear(2 * 4 * 4, 3)

        def forward(self, x, normalize=False):
            h = self.relu(self.gn(self.conv(x)))
            return self.fc(h.flatten(1))

    online = _Enc()
    target = _Enc()
    target.load_state_dict(online.state_dict())
    predictor = nn.Sequential(
        nn.Linear(3, 4),
        nn.GroupNorm(1, 4),
        nn.ReLU(inplace=True),
        nn.Linear(4, 3),
    )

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
    stats = dp.consume_stats()
    assert stats["n"] == 8, stats
    online.zero_grad(set_to_none=True)
    trainer.example_dp = None
    plain = trainer.train([(batch, batch)], epochs=1, server_round=1.0)
    assert plain == plain
    print("example_dp: BYOL wiring passed")


def _bn_buffers(roots):
    out = []
    for root in roots:
        for module in root.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                tracked = (
                    None if module.num_batches_tracked is None
                    else module.num_batches_tracked.detach().clone()
                )
                out.append((
                    module.running_mean.detach().clone(),
                    module.running_var.detach().clone(),
                    tracked,
                ))
    return out


def _check_byol_public_bn() -> None:
    """Public-only BatchNorm: private lots of any size, public running stats."""
    from BYOL import SimpleBYOL
    from utils.public_dp import PublicOnlyBN

    torch.manual_seed(2)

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

    class _PublicStub:
        def __init__(self, block):
            self.block = block

        def fixed_block(self):
            return self.block

    def build():
        online = _Enc()
        target = _Enc()
        target.load_state_dict(online.state_dict())
        predictor = nn.Sequential(
            nn.Linear(3, 4),
            nn.BatchNorm1d(4),
            nn.ReLU(inplace=True),
            nn.Linear(4, 3),
        )
        public = _PublicStub(torch.randn(3, 1, 4, 4))
        dp = ExampleDP(clip=1.0, noise_multiplier=0.0, lot_size=4)
        trainer = SimpleBYOL(
            online_encoder=online,
            target_encoder=target,
            predictor=predictor,
            lr=0.05,
            weight_decay=0.0,
            local_epochs=1,
            dataset_len=2,
            total_rounds=1,
            example_dp=dp,
            public_source=public,
        )
        return trainer, dp, online, target, predictor, public

    trainer, dp, online, target, predictor, public = build()
    before = [p.detach().clone() for p in list(online.parameters()) + list(predictor.parameters())]
    lots = [
        (torch.randn(5, 1, 4, 4), torch.randn(5, 1, 4, 4)),
        (torch.randn(2, 1, 4, 4), torch.randn(2, 1, 4, 4)),
    ]
    loss = trainer.train(lots, epochs=1, server_round=1.0)
    assert loss == loss and loss > 0.0
    stats = dp.consume_stats()
    assert stats["n"] == 7, stats
    after = list(online.parameters()) + list(predictor.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after)), (
        "trainable weights did not update"
    )
    moved = False
    for mean, var, _tracked in _bn_buffers((online, predictor, target)):
        if not torch.equal(mean, torch.zeros_like(mean)) or not torch.equal(var, torch.ones_like(var)):
            moved = True
    assert moved, "public-only BatchNorm left running stats at the init values"
    print("example_dp: public-only BatchNorm step passed")

    # Same init, lr=0, two private datasets: uploaded BN buffers match.
    torch.manual_seed(2)
    trainer_a, dp_a, online_a, target_a, pred_a, public_a = build()
    trainer_a.lr = 0.0
    for g in trainer_a.optimizer.param_groups:
        g["lr"] = 0.0
    torch.manual_seed(2)
    trainer_b, dp_b, online_b, target_b, pred_b, public_b = build()
    trainer_b.lr = 0.0
    for g in trainer_b.optimizer.param_groups:
        g["lr"] = 0.0
    public_b.block = public_a.block
    lots_a = [
        (torch.randn(5, 1, 4, 4), torch.randn(5, 1, 4, 4)),
        (torch.randn(2, 1, 4, 4), torch.randn(2, 1, 4, 4)),
    ]
    lots_b = [
        (torch.randn(5, 1, 4, 4) * 3.0, torch.randn(5, 1, 4, 4) * -2.0),
        (torch.randn(4, 1, 4, 4), torch.randn(4, 1, 4, 4)),
    ]
    trainer_a.train(lots_a, epochs=1, server_round=1.0)
    trainer_b.train(lots_b, epochs=1, server_round=1.0)
    buf_a = _bn_buffers((online_a, pred_a, target_a))
    buf_b = _bn_buffers((online_b, pred_b, target_b))
    for (ma, va, ta), (mb, vb, tb) in zip(buf_a, buf_b):
        assert torch.equal(ma, mb) and torch.equal(va, vb), (
            "uploaded BatchNorm stats changed with the private dataset"
        )
        if ta is not None:
            assert torch.equal(ta, tb)
    dp_a.close()
    dp_b.close()
    print("example_dp: public BatchNorm buffers invariant to private data")

    # Neighbor independence and ghost-clip match on public-only eval BN.
    class _BNNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(2)
            self.fc = nn.Linear(2 * 4 * 4, 3)

        def forward(self, x):
            h = self.bn(self.conv(x)).relu()
            return self.fc(h.flatten(1))

    torch.manual_seed(4)
    net = _BNNet()
    pub = torch.randn(6, 1, 4, 4)
    helper = PublicOnlyBN(net)
    helper.refresh(lambda: net(pub))
    x1 = torch.randn(4, 1, 4, 4)
    x2 = torch.randn(4, 1, 4, 4)
    x1[0].fill_(0.2)
    x2[0].fill_(-0.1)

    def index0(a, b):
        net.zero_grad(set_to_none=True)
        _two_view_loss(net, a, b)[0].backward()
        return _flat(net)

    alt1 = x1.clone()
    alt2 = x2.clone()
    alt1[1:].mul_(-0.4)
    alt2[1:].mul_(0.7)
    g0 = index0(x1, x2)
    g0_alt = index0(alt1, alt2)
    cosine = float(torch.dot(g0, g0_alt) / (g0.norm() * g0_alt.norm() + 1e-12))
    max_abs = float((g0 - g0_alt).abs().max())
    assert cosine == 1.0 or abs(cosine - 1.0) < 1e-6, cosine
    assert max_abs < 1e-6, max_abs

    micro = _micro_grads(net, x1, x2)
    clip = float(micro.norm(dim=1).median())
    manual = _per_layer_clipped_mean(net, x1, x2, clip)
    bn_dp = ExampleDP(clip=clip, noise_multiplier=0.0, lot_size=4)
    bn_dp.attach(net)
    norms = bn_dp.private_backward(_two_view_loss(net, x1, x2))
    assert torch.allclose(norms.cpu(), micro.norm(dim=1), rtol=1e-5, atol=1e-6), (
        f"public-only BN ghost norms {norms.cpu()} vs microbatch {micro.norm(dim=1)}"
    )
    assert torch.allclose(_flat(net), manual, rtol=1e-5, atol=1e-5), (
        "public-only BN clipped grads diverged from the microbatch clip"
    )
    assert "bn" in bn_dp._paths, bn_dp._paths
    bn_params = [p for n, p in net.named_parameters() if "bn" in n]
    bn_micro = []
    for i in range(x1.shape[0]):
        net.zero_grad(set_to_none=True)
        _two_view_loss(net, x1[i : i + 1], x2[i : i + 1]).sum().backward()
        bn_micro.append(_flat_params(bn_params))
    bn_micro = torch.stack(bn_micro)
    bn_clip = ExampleDP(clip=1e6, noise_multiplier=0.0, lot_size=4)
    bn_clip.attach(net)
    bn_clip.private_backward(_two_view_loss(net, x1, x2))
    assert torch.allclose(_flat_params(bn_params), bn_micro.mean(dim=0), rtol=1e-5, atol=1e-6), (
        "public-only BN affine grads diverged from the microbatch mean"
    )
    bn_dp.close()
    bn_clip.close()
    print(
        f"example_dp: public-only BN neighbor cosine={cosine:.6f} max_abs={max_abs:.3g}"
    )


def _check_calibrate_public_bn() -> None:
    """DP_CALIBRATE path: public-only BN, no clip, no noise, weights move."""
    from BYOL import SimpleBYOL

    torch.manual_seed(5)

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

    class _PublicStub:
        def __init__(self, block):
            self.block = block

        def fixed_block(self):
            return self.block

    online = _Enc()
    target = _Enc()
    target.load_state_dict(online.state_dict())
    predictor = nn.Sequential(
        nn.Linear(3, 4),
        nn.BatchNorm1d(4),
        nn.ReLU(inplace=True),
        nn.Linear(4, 3),
    )
    dp = ExampleDP(clip=1.0, noise_multiplier=0.0, calibrate=True, lot_size=4)
    trainer = SimpleBYOL(
        online_encoder=online,
        target_encoder=target,
        predictor=predictor,
        lr=0.05,
        local_epochs=1,
        dataset_len=1,
        total_rounds=1,
        example_dp=dp,
        public_source=_PublicStub(torch.randn(4, 1, 4, 4)),
    )
    before = online.fc.weight.detach().clone()
    batch = torch.randn(4, 1, 4, 4)
    loss = trainer.train([(batch, batch)], epochs=1, server_round=1.0)
    assert loss == loss and loss > 0.0
    assert not torch.equal(online.fc.weight, before)
    stats = dp.consume_stats()
    assert stats["n"] == 4, stats
    print("example_dp: public-only BN calibrate passed")


def _synthetic_public_block(augment: bool, n: int = 6, seed: int = 11) -> torch.Tensor:
    """Build a public block with the same transforms PUBLIC_AUG selects."""
    import random

    import numpy as np
    from PIL import Image
    from dataloader import CIFAR10BYOLClientData

    tfm = CIFAR10BYOLClientData._build_byol_transform(train=augment, strong_aug=False)
    rng = np.random.default_rng(seed)
    py_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        imgs = []
        for _ in range(n):
            arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            imgs.append(tfm(Image.fromarray(arr)))
        return torch.stack(imgs)
    finally:
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)


def _check_public_aug_modes() -> None:
    """PUBLIC_AUG=0/1: public-only BN stays neighbor-independent and exact."""
    from BYOL import SimpleBYOL
    from utils.public_dp import PublicOnlyBN, parse_public_aug

    assert parse_public_aug("0") is False
    assert parse_public_aug("1") is True

    unaug = _synthetic_public_block(augment=False)
    aug = _synthetic_public_block(augment=True)
    assert unaug.shape == aug.shape == (6, 3, 32, 32)
    assert not torch.equal(unaug, aug), "PUBLIC_AUG=1 block matched the unaugmented block"

    class _Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(4)
            self.relu = nn.ReLU(inplace=True)
            self.pool = nn.AdaptiveAvgPool2d(4)
            self.fc = nn.Linear(4 * 4 * 4, 3)

        def forward(self, x, normalize=False):
            h = self.pool(self.relu(self.bn(self.conv(x))))
            return self.fc(h.flatten(1))

    class _PublicStub:
        def __init__(self, block):
            self.block = block

        def fixed_block(self):
            return self.block

    def build(block):
        online = _Enc()
        target = _Enc()
        target.load_state_dict(online.state_dict())
        predictor = nn.Sequential(
            nn.Linear(3, 4),
            nn.BatchNorm1d(4),
            nn.ReLU(inplace=True),
            nn.Linear(4, 3),
        )
        public = _PublicStub(block)
        dp = ExampleDP(clip=1.0, noise_multiplier=0.0, lot_size=4)
        trainer = SimpleBYOL(
            online_encoder=online,
            target_encoder=target,
            predictor=predictor,
            lr=0.0,
            weight_decay=0.0,
            local_epochs=1,
            dataset_len=2,
            total_rounds=1,
            example_dp=dp,
            public_source=public,
        )
        trainer.lr = 0.0
        for g in trainer.optimizer.param_groups:
            g["lr"] = 0.0
        return trainer, dp, online, target, predictor

    for name, block in (("PUBLIC_AUG=0", unaug), ("PUBLIC_AUG=1", aug)):
        torch.manual_seed(6)
        trainer_a, dp_a, online_a, target_a, pred_a = build(block)
        torch.manual_seed(6)
        trainer_b, dp_b, online_b, target_b, pred_b = build(block)
        lots_a = [
            (torch.randn(5, 3, 32, 32), torch.randn(5, 3, 32, 32)),
            (torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)),
        ]
        lots_b = [
            (torch.randn(5, 3, 32, 32) * 3.0, torch.randn(5, 3, 32, 32) * -2.0),
            (torch.randn(4, 3, 32, 32), torch.randn(4, 3, 32, 32)),
        ]
        trainer_a.train(lots_a, epochs=1, server_round=1.0)
        trainer_b.train(lots_b, epochs=1, server_round=1.0)
        buf_a = _bn_buffers((online_a, pred_a, target_a))
        buf_b = _bn_buffers((online_b, pred_b, target_b))
        for (ma, va, ta), (mb, vb, tb) in zip(buf_a, buf_b):
            assert torch.equal(ma, mb) and torch.equal(va, vb), (
                f"{name}: uploaded BatchNorm stats changed with the private dataset"
            )
            if ta is not None:
                assert torch.equal(ta, tb)
        dp_a.close()
        dp_b.close()

        class _BNNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
                self.bn = nn.BatchNorm2d(4)
                self.pool = nn.AdaptiveAvgPool2d(4)
                self.fc = nn.Linear(4 * 4 * 4, 3)

            def forward(self, x):
                h = self.pool(self.bn(self.conv(x)).relu())
                return self.fc(h.flatten(1))

        torch.manual_seed(7)
        net = _BNNet()
        helper = PublicOnlyBN(net)
        helper.refresh(lambda: net(block))
        x1 = torch.randn(4, 3, 32, 32)
        x2 = torch.randn(4, 3, 32, 32)
        x1[0].fill_(0.2)
        x2[0].fill_(-0.1)

        def index0(a, b):
            net.zero_grad(set_to_none=True)
            _two_view_loss(net, a, b)[0].backward()
            return _flat(net)

        alt1 = x1.clone()
        alt2 = x2.clone()
        alt1[1:].mul_(-0.4)
        alt2[1:].mul_(0.7)
        g0 = index0(x1, x2)
        g0_alt = index0(alt1, alt2)
        cosine = float(torch.dot(g0, g0_alt) / (g0.norm() * g0_alt.norm() + 1e-12))
        max_abs = float((g0 - g0_alt).abs().max())
        assert cosine == 1.0 or abs(cosine - 1.0) < 1e-6, (name, cosine)
        assert max_abs < 1e-6, (name, max_abs)

        micro = _micro_grads(net, x1, x2)
        clip = float(micro.norm(dim=1).median())
        manual = _per_layer_clipped_mean(net, x1, x2, clip)
        bn_dp = ExampleDP(clip=clip, noise_multiplier=0.0, lot_size=4)
        bn_dp.attach(net)
        norms = bn_dp.private_backward(_two_view_loss(net, x1, x2))
        assert torch.allclose(norms.cpu(), micro.norm(dim=1), rtol=1e-5, atol=1e-6), (
            f"{name}: ghost norms {norms.cpu()} vs microbatch {micro.norm(dim=1)}"
        )
        assert torch.allclose(_flat(net), manual, rtol=1e-5, atol=1e-5), (
            f"{name}: clipped grads diverged from the microbatch clip"
        )
        bn_dp.close()
        print(
            f"example_dp: {name} neighbor cosine={cosine:.6f} max_abs={max_abs:.3g}"
        )


def _captured_tensors(dp: ExampleDP) -> list:
    held = []
    for pairs in dp._captured.values():
        for pair in pairs:
            held.extend(pair)
    return held


def _check_chunked_conv() -> None:
    """Chunked Conv2d matches the microbatch reference across a chunk boundary."""
    torch.manual_seed(3)

    class _ConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            # 8x8, k=3 → 64 tokens/view. Two views stay on the explicit path.
            self.conv_e = nn.Conv2d(2, 3, 3, padding=1, bias=True)
            self.gn = nn.GroupNorm(1, 3)
            self.pool = nn.AdaptiveAvgPool2d(2)
            # 2x2, k=3 → 4 tokens/view. T^2 takes the gram path.
            self.conv_g = nn.Conv2d(3, 8, 3, padding=1, bias=True)
            self.fc = nn.Linear(8 * 2 * 2, 4)

        def forward(self, x):
            h = self.gn(self.conv_e(x)).relu()
            h = self.conv_g(self.pool(h)).flatten(1)
            return self.fc(h)

    batch = 37
    assert batch > _CONV_BATCH_CHUNK

    def run(dtype, rtol, atol):
        net = _ConvNet().to(dtype=dtype)
        net.train()
        x1 = torch.randn(batch, 2, 8, 8, dtype=dtype)
        x2 = torch.randn(batch, 2, 8, 8, dtype=dtype)
        micro = _micro_grads(net, x1, x2)
        clip = float(micro.norm(dim=1).median())
        manual = _per_layer_clipped_mean(net, x1, x2, clip)
        dp = ExampleDP(clip=clip, noise_multiplier=0.0, lot_size=batch)
        dp.attach(net)
        norms = dp.private_backward(_two_view_loss(net, x1, x2))
        assert torch.allclose(norms.cpu().float(), micro.norm(dim=1), rtol=rtol, atol=atol), (
            f"{dtype} chunked norms {norms.cpu()} vs microbatch {micro.norm(dim=1)}"
        )
        assert torch.allclose(_flat(net), manual, rtol=rtol, atol=atol), (
            f"{dtype} chunked clipped grads diverged from the microbatch clip"
        )
        assert "explicit" in dp._paths and "gram" in dp._paths, dp._paths
        assert dp._paths.count("explicit") == 1 and dp._paths.count("gram") == 1, dp._paths
        assert not _captured_tensors(dp), "captured tensors lingered after private_backward"
        dp_cal = ExampleDP(clip=clip, noise_multiplier=0.0, calibrate=True, lot_size=batch)
        dp_cal.attach(net)
        cal_norms = dp_cal.private_backward(_two_view_loss(net, x1, x2))
        assert torch.allclose(cal_norms.cpu().float(), norms.cpu().float(), rtol=rtol, atol=atol)
        assert not _captured_tensors(dp_cal), "captured tensors lingered after calibrate"
        dp.close()
        dp_cal.close()

    run(torch.float32, 1e-5, 1e-5)
    run(torch.bfloat16, 2e-2, 2e-2)
    print("example_dp: chunked Conv2d passed")


if __name__ == "__main__":
    _check_example_dp()
    _check_chunked_conv()
    _check_byol_wiring()
    _check_byol_public_bn()
    _check_calibrate_public_bn()
    _check_public_aug_modes()
