import os
import sys
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torchvision.models.resnet import ResNet, BasicBlock
from torchvision import datasets, transforms, models

# lives in utils/ but imports the repo-root attacks.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attacks import LokiModule

ORCHESTRA_PROJ_DIM = 512

# GroupNorm group count. It divides every width this file builds:
# ResNet-18 channels 64/128/256/512, the BYOL MLP's 4096, and Orchestra's 512.
# Default is 32. NORM_GROUPS=16 matches Richemond et al. (arXiv:2010.10241) Sec.
# 3.3, which is the setting their GN+WS BYOL was measured at. NORM_GROUPS=1 is
# LayerNorm-equivalent: each example is normalized over all channels.
NORM_GROUPS = int(os.getenv("NORM_GROUPS", "32"))
if NORM_GROUPS < 1:
    raise ValueError(f"NORM_GROUPS must be >= 1, got {NORM_GROUPS}")

_NORM_ALIASES = {
    "bn": "bn",
    "batchnorm": "bn",
    "batch_norm": "bn",
    "gn": "gn",
    "groupnorm": "gn",
    "group_norm": "gn",
}


def parse_norm(raw) -> str:
    """Map a NORM string to 'bn' or 'gn'. Empty means BatchNorm."""
    key = str(raw if raw is not None else "").strip().lower()
    if key == "":
        return "bn"
    if key not in _NORM_ALIASES:
        known = "bn/batchnorm, gn/groupnorm"
        raise ValueError(f"NORM must be one of {known}, got {raw!r}")
    return _NORM_ALIASES[key]


def norm_from_env() -> str:
    """NORM env value. Unset is BatchNorm, so an old command line is unchanged."""
    return parse_norm(os.getenv("NORM", "bn"))


def make_norm(num_channels: int, *, kind: str, dim: int, affine: bool = True) -> nn.Module:
    """BatchNorm or GroupNorm for `num_channels`.

    `dim` is 1 or 2 and only selects BatchNorm1d/2d. GroupNorm has no running
    statistics and applies to either layout. `kind` is the output of parse_norm.
    """
    if kind == "bn":
        cls = nn.BatchNorm1d if dim == 1 else nn.BatchNorm2d
        return cls(num_channels, affine=affine)
    if kind != "gn":
        raise ValueError(f"norm kind must be 'bn' or 'gn', got {kind!r}")
    if num_channels % NORM_GROUPS != 0:
        raise ValueError(
            f"GroupNorm uses {NORM_GROUPS} groups, which does not divide "
            f"{num_channels} channels"
        )
    # num_groups may equal num_channels (G=C is instance norm); nn.GroupNorm
    # accepts that, and 16 divides 64/128/256/512/4096/512 as 32 does.
    return nn.GroupNorm(NORM_GROUPS, num_channels, affine=affine)


# Qiao et al. / Richemond et al.: per-output-channel mean and std of the raw
# weight, applied in the forward only. eps is the one from the BYOL-without-BN setup.
WS_EPS = 1e-4


def weight_standardize(weight: torch.Tensor, eps: float = WS_EPS) -> torch.Tensor:
    """Zero-mean, unit-variance each output channel. Differentiable in `weight`."""
    flat = weight.view(weight.shape[0], -1)
    mean = flat.mean(dim=1, keepdim=True)
    var = flat.var(dim=1, keepdim=True, unbiased=False)
    flat = (flat - mean) * torch.rsqrt(var + eps)
    return flat.view_as(weight)


class WSConv2d(nn.Conv2d):
    """Conv2d that convolves with the standardized weight. The stored parameter is raw."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            weight_standardize(self.weight),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class WSLinear(nn.Linear):
    """Linear that multiplies by the standardized weight. The stored parameter is raw."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight_standardize(self.weight), self.bias)


def _ws_conv_from(conv: nn.Conv2d) -> WSConv2d:
    if conv.padding_mode != "zeros":
        raise ValueError(
            f"weight standardization uses F.conv2d, which has no padding_mode "
            f"{conv.padding_mode!r}"
        )
    ws = WSConv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        ws.weight.copy_(conv.weight)
        if conv.bias is not None:
            ws.bias.copy_(conv.bias)
    return ws


def _ws_linear_from(linear: nn.Linear) -> WSLinear:
    ws = WSLinear(
        linear.in_features, linear.out_features, bias=linear.bias is not None
    )
    with torch.no_grad():
        ws.weight.copy_(linear.weight)
        if linear.bias is not None:
            ws.bias.copy_(linear.bias)
    return ws


def apply_weight_standardization(module: nn.Module) -> None:
    """Swap Conv2d and Linear for the weight-standardized subclasses.

    LokiModule is skipped. Its conv is a scaled identity and its FC rows are
    constant, so per-row standardization would replace the trap with zeros
    and the reconstruction identity would no longer hold.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, LokiModule):
            continue
        if type(child) is nn.Conv2d:
            setattr(module, name, _ws_conv_from(child))
        elif type(child) is nn.Linear:
            setattr(module, name, _ws_linear_from(child))
        else:
            apply_weight_standardization(child)


def _bn_for_rank(gn: nn.GroupNorm, device) -> nn.Module:
    """A BatchNorm of the right rank for a GroupNorm replacement.

    The backbone GNs see NCHW (BatchNorm2d); the projector/predictor GNs see NC
    (BatchNorm1d). The rank is discovered by `_probe_gn_ranks` before the swap, and
    cached on the module as `_dp_norm_rank`.
    """
    rank = getattr(gn, "_dp_norm_rank", 4)
    cls = nn.BatchNorm2d if rank == 4 else nn.BatchNorm1d
    return cls(gn.num_channels).to(device)


def _probe_gn_ranks(model: nn.Module, predictor: nn.Module | None, x) -> None:
    """Record the input rank each GroupNorm sees, for the BN swap.

    One forward pass with capture hooks. No gradients, no state change.
    """
    handles = []
    targets = [model] + ([predictor] if predictor is not None else [])

    def make_hook(gn):
        def _hook(_mod, inputs):
            t = inputs[0]
            gn._dp_norm_rank = int(t.dim())
        return _hook

    for root in targets:
        for _, mod in root.named_modules():
            if isinstance(mod, nn.GroupNorm):
                handles.append(mod.register_forward_pre_hook(make_hook(mod)))
    try:
        with torch.no_grad():
            h = model(x)
            if predictor is not None:
                predictor(h)
    finally:
        for hd in handles:
            hd.remove()


def _norm_stems(root: nn.Module, prefix: str = "") -> list:
    """(dotted path, module) for every GroupNorm/BatchNorm under `root`."""
    return [(prefix + n, m) for n, m in root.named_modules()
            if isinstance(m, (nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d))]


def _owner_of(root: nn.Module, dotted: str):
    """Resolve the parent module and attribute name for a dotted path."""
    parent, _, attr = dotted.rpartition(".")
    obj = root
    for part in parent.split("."):
        if part:
            obj = getattr(obj, part)
    return obj, attr


@torch.no_grad()
def init_norm_from_batchnorm(model: nn.Module, predictor: nn.Module | None,
                             loader, device, max_batches: int = 10) -> dict:
    """Richemond et al. (arXiv:2010.10241) Sec. 3.2 BN-statistics initialisation.

    Paper protocol, verbatim: "compute per-activation BN statistics for each layer
    by running a single forward pass of the network with BN on a batch of augmented
    data. We then remove the batch normalization layers, but retain the scale and
    offset parameters gamma and beta trainable, and initialize them as

        gamma_init = gamma / sigma        beta_init = -mu * gamma_init"

    In this tree GNs stay (GN is batch-independent already); what the init repairs
    is the **initial per-channel scale/shift of the signal**, which the paper
    identifies as the real reason BN is needed. Each GN is temporarily replaced by
    a width-matched BatchNorm, forward passes are run, and the measured mu/sigma is
    folded into the GN affine:

        gamma <- gamma / sigma            beta <- beta - mu / sigma

    So training runs pure GroupNorm (no batch statistics anywhere), but starts from
    the activation statistics an equivalent BN network would have produced.

    PRIVACY: reads the private batch. This is a data-dependent initialisation and
    MUST be accounted for if the run is reported as private -- see `stats_source`
    and `batches` in the return value, which the caller uses to price it.
    """
    groups = _norm_stems(model)
    if predictor is not None:
        groups = groups + [(f"__pred__.{n}", m) for n, m in _norm_stems(predictor)]
    groups = [(n, m) for n, m in groups if isinstance(m, nn.GroupNorm)]
    if not groups:
        return {}

    # Discover each GN's input rank (NC vs NCHW) so the BN stand-in matches.
    first_x = None
    for _b in loader:
        first_x = _b[0] if isinstance(_b, (list, tuple)) else _b
        if isinstance(first_x, (list, tuple)):
            first_x = first_x[0]
        break
    if first_x is None:
        return {}
    _probe_gn_ranks(model, predictor, first_x.to(device)[:2])

    swaps = []
    for path, gn in groups:
        if path.startswith("__pred__."):
            owner_root, rel = predictor, path[len("__pred__."):]
        else:
            owner_root, rel = model, path
        owner, attr = _owner_of(owner_root, rel)
        if not attr or not hasattr(owner, attr):
            continue
        bn = _bn_for_rank(gn, device)
        setattr(owner, attr, bn)
        swaps.append((owner, attr, gn, bn))
    if not swaps:
        return {}

    batches = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.to(device, non_blocking=True)
        with autocast(device_type="cuda", enabled=False):
            h = model(x)
            if predictor is not None:
                predictor(h)
        batches += 1

    for owner, attr, gn, bn in swaps:
        mu = bn.running_mean.detach().float()
        sigma = torch.sqrt(bn.running_var.detach().float() + float(bn.eps))
        # The GN's affine must live on the same device as the activations it will
        # normalise, or torch.compile's fake-tensor propagation fails with
        # "found two different devices cuda:0, cpu".
        dev = gn.weight.device if gn.weight is not None else mu.device
        mu = mu.to(dev)
        sigma = sigma.to(dev)
        if not gn.affine:
            gn.affine = True
            gn.weight = nn.Parameter(torch.ones(gn.num_channels, device=dev))
            gn.bias = nn.Parameter(torch.zeros(gn.num_channels, device=dev))
        gn.weight.copy_(gn.weight * (1.0 / sigma))
        gn.bias.copy_(gn.bias - mu / sigma)
        setattr(owner, attr, gn)

    return {"layers": len(swaps), "batches": batches,
            "stats_source": "private_client_data"}


def build_models(emb_dim=2048, loki=False, loki_image_shape=(3, 32, 32),
                 loki_fc_size=1024, loki_num_kernels=3, ssl_method="byol",
                 norm="bn", weight_std=None):
    """
    Build the SSL encoders (and the BYOL predictor). When `loki=True` the
    encoders are wrapped so a LOKI attack module (conv identity-map + 2 FC
    layers) is prepended at the network input — this is what gives the malicious
    server a fully-connected layer that sees the raw image, enabling linear-layer
    leakage. The module is shape-preserving (residual passthrough), so with an
    all-zero / inert module the encoder behaves exactly like the benign ResNet18.
    When `loki=False` the function returns the original benign architecture
    unchanged.

    `ssl_method`:
      "byol"      — current projector (512→4096→emb_dim) + predictor.
      "orchestra" — paper/official 2-layer 512-d projector, no predictor.

    `norm`:
      "bn" — BatchNorm, the training default. Running stats are part of the
             uploaded state dict.
      "gn" — GroupNorm with NORM_GROUPS groups and no running stats, plus
             weight standardization on the encoder and predictor conv/linear
             layers. The stored weights stay raw; the forward standardizes them.
             The LOKI module is not standardized. Checkpoints are not
             interchangeable with "bn". Pass weight_std=False to keep GroupNorm
             without that rewrite, which per-example DP needs.
    """
    if ssl_method not in ("byol", "orchestra"):
        raise ValueError(f"ssl_method must be 'byol' or 'orchestra', got {ssl_method!r}")
    norm = parse_norm(norm)
    if weight_std is None:
        weight_std = norm == "gn"
    projector = "orchestra" if ssl_method == "orchestra" else "byol"
    enc_emb = ORCHESTRA_PROJ_DIM if ssl_method == "orchestra" else emb_dim

    def make_encoder():
        if loki:
            return LokiEncoder(
                enc_emb, loki_image_shape, loki_fc_size, loki_num_kernels,
                projector=projector, norm=norm, weight_std=weight_std,
            )
        return ResNet18Projv3(
            emb_dim=enc_emb, projector=projector, norm=norm, weight_std=weight_std,
        )

    EMA = make_encoder()
    model = make_encoder()
    if ssl_method == "orchestra":
        return model, EMA, None
    predictor = nn.Sequential(
            nn.Linear(emb_dim, 4096),
            make_norm(4096, kind=norm, dim=1),
            nn.ReLU(inplace=True),
            nn.Linear(4096, emb_dim),
            #nn.BatchNorm1d(emb_dim, affine=False)
            )
    if weight_std:
        # Encoder standardization happens inside ResNet18Projv3. The predictor
        # is built here, and the LOKI module is not part of either.
        apply_weight_standardization(predictor)
    # p_model / p_predictor dropped: the trainer never read them. Building the
    # 3rd encoder wasted ~1 GB/client (a full LokiEncoder). Previous return:
    # return model, EMA, predictor, p_model, p_predictor
    return model, EMA, predictor


class CIFARResNet18Backbone(ResNet):
    def __init__(self, norm="bn"):
        norm = parse_norm(norm)
        # Default BatchNorm stays torchvision's own norm_layer so an unset NORM
        # builds the same module tree as before this switch existed.
        norm_layer = None
        if norm == "gn":
            def norm_layer(channels, _kind=norm):
                return make_norm(channels, kind=_kind, dim=2)
        super().__init__(
            block=BasicBlock, layers=[2, 2, 2, 2], num_classes=10,
            norm_layer=norm_layer,
        )
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.maxpool = nn.Identity()
        # Adaptive pooling so the backbone accepts sub-32px inputs too. On 32px
        # inputs (4x4 feature map) this equals AvgPool2d(4, 4) exactly.
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Identity()

    def forward(self, x):
        # Standard ResNet forward, but returns 512-d features
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x  # [B, 512]

class projection_MLP_orchestra(nn.Module):
    """Official Orchestra projector (Lubana et al. ICML 2022 / akhilmathurs/orchestra).

    2-layer MLP with 512 units, SimCLR-style: Linear(bias=False)→BN→ReLU then
    Linear(bias=False)→BN(affine=False). Output dim is 512.
    """

    def __init__(self, in_dim=512, hidden_dim=512, out_dim=512, norm="bn"):
        super().__init__()
        norm = parse_norm(norm)
        self.layer1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.layer1_bn = make_norm(hidden_dim, kind=norm, dim=1, affine=True)
        self.layer2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.layer2_bn = make_norm(out_dim, kind=norm, dim=1, affine=False)

    def forward(self, x):
        x = F.relu(self.layer1_bn(self.layer1(x)))
        x = self.layer2_bn(self.layer2(x))
        return x


class ResNet18Projv3(nn.Module):
    def __init__(self, emb_dim=2048, projector="byol", norm="bn", weight_std=None):
        super().__init__()
        norm = parse_norm(norm)
        if weight_std is None:
            weight_std = norm == "gn"
        self.norm = norm
        self.backbone = CIFARResNet18Backbone(norm=norm)
        if projector == "orchestra":
            self.proj = projection_MLP_orchestra(
                in_dim=512, hidden_dim=ORCHESTRA_PROJ_DIM, out_dim=ORCHESTRA_PROJ_DIM,
                norm=norm,
            )
        else:
            self.proj = nn.Sequential(
                nn.Linear(512, 4096),
                make_norm(4096, kind=norm, dim=1),
                nn.ReLU(inplace=True),
                nn.Linear(4096, emb_dim),
            )
        if weight_std:
            apply_weight_standardization(self)

    def forward(self, x, normalize=False):
        h = self.backbone(x)          # [B,512]
        z = self.proj(h)
        return F.normalize(z, dim=1) if normalize else z

    @torch.no_grad()
    def encode_backbone(self, x, normalize=False):
        h = self.backbone(x)
        return F.normalize(h, dim=1) if normalize else h


class LokiEncoder(nn.Module):
    """
    A benign ResNet18 encoder with a LOKI attack module prepended at the input.

    The submodule order matters: `loki` is declared first so its parameters lead
    the state-dict (the malicious server arms/reads exactly the first four float
    arrays — conv.weight, fc1.weight, fc1.bias, fc2.weight). The module is a
    residual passthrough; when its weights are all zero it is fully inert (output
    == input, zero gradient), so a non-target client trains the benign network
    untouched. When armed with trap weights it leaks the target's images through
    fc1's weight gradient while still passing the (near-unchanged) image to the
    backbone for normal training. Mirrors ResNet18Projv3's interface so BYOL,
    Orchestra, FedEMA and the kNN eval use it unchanged.
    """

    def __init__(self, emb_dim=2048, image_shape=(3, 32, 32), fc_size=1024,
                 num_kernels=3, projector="byol", norm="bn", weight_std=None):
        super().__init__()
        self.loki = LokiModule(image_shape, fc_size, num_kernels, fedavg=True)
        self.net = ResNet18Projv3(
            emb_dim=emb_dim, projector=projector, norm=norm, weight_std=weight_std,
        )

    def forward(self, x, normalize=False):
        return self.net(self.loki(x, residual=True), normalize=normalize)

    @torch.no_grad()
    def encode_backbone(self, x, normalize=False):
        return self.net.encode_backbone(self.loki(x, residual=True), normalize=normalize)
