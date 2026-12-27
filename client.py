import math
import os
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Suffix appended to every fixed output path so two runs can share the filesystem
# (dp_eps_sweep.py runs one point per GPU concurrently). Empty => unchanged paths.
RUN_TAG = os.getenv("RUN_TAG", "")
LOCAL_WEIGHTS = f"local_weights{RUN_TAG}"
import numpy as np
import torch
import flwr as fl
from pathlib import Path
from dataloader import CIFAR10BYOLClientData, CIFAR100BYOLClientData, TinyImageNetBYOLClientData
from utils.architectures import (
    build_models, init_norm_from_batchnorm, ORCHESTRA_PROJ_DIM, parse_norm,
)
from BYOL import SimpleBYOL
from orchestra import SimpleOrchestra, pack_centroids, unpack_centroids
from utils.dp_accounting import (
    noise_multiplier_for_subsampled_gaussian,
    noise_std_for_eps,
    subsampled_gaussian_epsilon,
)
from utils.example_dp import ExampleDP
import pickle

# DP_MODE values. "1" stays the client-wise clip+noise mechanism so existing
# sweeps that export DP_MODE=1 keep that behavior.
_DP_MODE_ALIASES = {
    "0": "off",
    "off": "off",
    "none": "off",
    "false": "off",
    "1": "client",
    "client": "client",
    "client-wise": "client",
    "clientwise": "client",
    "layer": "layer",
    "layer-wise": "layer",
    "layerwise": "layer",
    "example": "example",
    "per-example": "example",
    "perexample": "example",
    "per_example": "example",
}


def parse_dp_mode(raw) -> str:
    """Map a DP_MODE string to 'off', 'client', 'layer', or 'example'."""
    key = str(raw).strip().lower()
    if key not in _DP_MODE_ALIASES:
        known = "off/0, client/1, layer, example/per-example"
        raise ValueError(f"DP_MODE must be one of {known}, got {raw!r}")
    return _DP_MODE_ALIASES[key]


# Last component of a state-dict key that belongs to the module above it.
# loki.fc1.weight and loki.fc1.bias are one layer, not two.
_LAYER_LEAVES = frozenset({"weight", "bias", "running_mean", "running_var"})


def layer_group_name(key: str) -> str:
    """Module that owns this tensor. A bare name is its own layer."""
    parent, dot, leaf = str(key).rpartition(".")
    if dot and leaf in _LAYER_LEAVES:
        return parent
    return str(key)


def group_layers(keys: list) -> list:
    """(layer name, parameter indices) in first-seen order."""
    order = []
    groups = {}
    for i, key in enumerate(keys):
        name = layer_group_name(key)
        if name not in groups:
            groups[name] = []
            order.append(name)
        groups[name].append(i)
    return [(name, groups[name]) for name in order]


def layer_noise_std(signal_sq: float, n_coords: int, snr_db: float) -> float:
    """Per-coordinate Gaussian std that hits a target SNR_obs in expectation.

    SNR_obs = 10 log10(||y||^2 / ||e||^2). With e ~ N(0, sigma^2 I_d),
    E[||e||^2] = d * sigma^2, so
        sigma = ||y|| / sqrt(d * 10^(SNR_obs/10)).
    y and d are the whole layer (every tensor in the module concatenated).
    A silent layer gets no noise.
    """
    if n_coords <= 0 or not (signal_sq > 0.0):
        return 0.0
    if not math.isfinite(snr_db):
        raise ValueError(f"DP_SNR must be a finite number of dB, got {snr_db}")
    power_ratio = 10.0 ** (snr_db / 10.0)  # ||y||^2 / E[||e||^2]
    if not math.isfinite(power_ratio) or power_ratio <= 0.0:
        raise ValueError(
            f"DP_SNR={snr_db} dB is outside the range this noise scale can represent"
        )
    var = signal_sq / (n_coords * power_ratio)
    if not math.isfinite(var) or var < 0.0:
        raise ValueError(
            f"DP_SNR={snr_db} dB produced a non-finite per-coordinate variance"
        )
    return math.sqrt(var)


def snr_obs_db(signal_sq: float, noise_sq: float) -> float:
    """SNR_obs = 10 log10(sum ||y_i||^2 / sum ||e_i||^2), in dB.

    The sums are the caller's. This is the scalar ratio of those two energies.
    """
    if not (signal_sq > 0.0) or not math.isfinite(signal_sq):
        return float("nan")
    if not (noise_sq > 0.0) or not math.isfinite(noise_sq):
        return float("inf")
    return 10.0 * math.log10(signal_sq / noise_sq)

DATA_DIR = Path(__file__).resolve().parent / "data"

# Reference batch size at which the base learning rate was tuned. The LR is
# scaled linearly off this (lr = base_lr * batch_size / REF_BATCH), so larger
# batches stay well-tuned. BYOL's base LR was tuned at 128.
BYOL_REF_BATCH = 128

# CIFAR-10 download/integrity check is only needed once per worker process; after
# the first client is built we pass download=False to skip torchvision's repeated
# ~390ms MD5 verification on every subsequent round.
_DATASET_VERIFIED = False

# Per-process cache of client data objects (loaders + workers + partition) keyed
# by the config that determines them. Flower rebuilds FedClient every round, but
# the data object is a deterministic function of cid + config, so we build it once
# per process and reuse it — avoiding the ~579ms CIFAR reload and worker respawn.
_DATA_CACHE = {}

# Per-process cache of the built (and, when use_compile, torch.compiled) model
# triple (online, target, predictor-or-None), keyed on the architecture signature.
# Flower reuses each Ray actor process across rounds, so building + compiling ONCE
# here and handing the SAME module objects to every round's trainer is what lets
# torch.compile keep its graph: the weight-update paths (SimpleBYOL._set_sd_floats
# / SimpleOrchestra._set_sd_floats and load_state_dict) copy in place, preserving
# every parameter tensor's identity and metadata, so no Dynamo guard is invalidated
# and no recompile happens after round 1. Capacity 1 (the arch key is constant
# within a run): on any signature change the old triple is dropped first, so at
# most one — possibly large — compiled model set is resident per actor. That also
# removes the model-stacking release_gpu guarded against, since each client loads
# its weights into these same resident tensors instead of allocating a fresh model.
_MODEL_CACHE = {}


def _build_or_get_models(dataset: str, embedding_size: int, loki: bool,
                         loki_fc_size: int, loki_num_kernels: int,
                         loki_image_shape, use_compile: bool,
                         ssl_method: str = "byol", norm: str = "bn",
                         weight_std: bool | None = None):
    """Return the (online, target, predictor-or-None) triple for this architecture.

    With use_compile the triple is built + compiled once per process and reused
    every round (see _MODEL_CACHE). Without it, a fresh triple is built each round
    and nothing is cached — byte-for-byte the pre-existing behavior."""
    if not use_compile:
        return build_models(
            emb_dim=embedding_size, loki=loki, loki_image_shape=loki_image_shape,
            loki_fc_size=loki_fc_size, loki_num_kernels=loki_num_kernels,
            ssl_method=ssl_method, norm=norm, weight_std=weight_std,
        )

    key = (dataset, embedding_size, loki, loki_fc_size, loki_num_kernels,
           ssl_method, norm, weight_std)
    triple = _MODEL_CACHE.get(key)
    if triple is None:
        # Drop any resident triple for a different arch first so we never hold two
        # (compiled) model sets on the GPU at once.
        _MODEL_CACHE.clear()
        model, ema, predictor = build_models(
            emb_dim=embedding_size, loki=loki, loki_image_shape=loki_image_shape,
            loki_fc_size=loki_fc_size, loki_num_kernels=loki_num_kernels,
            ssl_method=ssl_method, norm=norm, weight_std=weight_std,
        )
        # Compile IN PLACE (nn.Module.compile) rather than reassigning to a
        # torch.compile(...) wrapper: in place keeps the same object, class and
        # state_dict keys, so _sd_float_keys / get_parameters / the server's
        # array-count split / the DP key mapping all stay byte-for-byte identical.
        # dynamic=False locks the fixed (drop_last=True) batch shape to one static
        # graph. Compilation is lazy — it traces on the first CUDA forward inside
        # train(), after the trainer has moved these to the GPU. The online encoder
        # (and predictor, when present) are always uniform fp32 and safe to compile;
        # the target encoder is compiled only when NOT loki, because a loki target
        # carries a deliberately bf16 trap sub-module (mixed dtype) and is left eager.
        model.compile(dynamic=False)
        if predictor is not None:
            predictor.compile(dynamic=False)
        if not loki:
            ema.compile(dynamic=False)
        triple = (model, ema, predictor)
        _MODEL_CACHE[key] = triple
    return triple


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()


class FedClient(fl.client.NumPyClient):
    def __init__(self, cid: int, num_partitions: int, local_epochs: int,
                 batch_size: int, total_rounds: int, embedding_size: int,
                 byol_base_lr: float = 0.032,
                 byol_wd: float = 5e-4,
                 byol_ema: float = 0.99,
                 loki: bool = False, loki_fc_size: int = 1024,
                 loki_num_kernels: int = 3,
                 dataset: str = "cifar10", classes_per_client: int = 2,
                 data_fraction: float = 1.0,
                 strong_aug: bool = False,
                 dp: bool = False,
                 dp_eps: float = 0.0,
                 dp_delta: float = 1e-5,
                 dp_clip: float = 0.0,
                 dp_calibrate: bool = False,
                 dp_mode: str | None = None,
                 dp_snr: float | None = None,
                 use_autoscaler: bool = False,
                 use_compile: bool = False,
                 use_async_save: bool = False,
                 ssl_method: str = "byol",
                 orchestra_base_lr: float = 0.01,
                 orchestra_n_local: int = 8,
                 orchestra_n_global: int = 64,
                 orchestra_memory_size: int = 2048,
                 orchestra_temperature: float = 0.1,
                 orchestra_ema: float = 0.99,
                 norm: str = "bn",
                 norm_init: bool = False,
                 public_dataset: str = "none",
                 public_batch: int = 128,
                 dp_clip_trap: float | None = None):
        self.cid          = int(cid)
        self.local_epochs = local_epochs
        # Rounds this client will participate in. fraction_fit=1.0 means every
        # client is sampled every round, so this is exactly the number of
        # compositions the "eps" scheme must account for (no amplification).
        self.total_rounds = int(total_rounds)
        self.tau          = 0.7
        self.lambda_k     = None
        self.NUM_ROUND    = 0.0
        # Differential-privacy mode. Two mechanisms, selected by dp_mode:
        #   client — the WHOLE update vector is clipped to dp_clip, then one
        #     Gaussian (dp_accounting, dp_eps over total_rounds) is added to
        #     every coordinate. CLIENT-level and LOCAL: the client noises its
        #     own update, so the guarantee holds against the malicious server.
        #   layer  — each module (weight and bias together, not each tensor)
        #     gets one additive Gaussian. The per-coordinate std is set so
        #     that layer's expected SNR_obs equals dp_snr (dB). See
        #     _apply_layer_noise. This scale follows the observed update, so
        #     it is not an (eps, delta) guarantee.
        #   example — per-example DP-SGD on every local BYOL step. Each lot
        #     is a Poisson sample. GroupNorm keeps examples independent.
        #     Backbone and LOKI-trap gradients are clipped on their own radii,
        #     then each sum is noised. The upload is not noised again.
        # Passing dp=True with dp_mode left unset keeps the client mechanism.
        if dp_mode is None:
            dp_mode = "client" if dp else "off"
        else:
            dp_mode = parse_dp_mode(dp_mode)
        self.dp_mode             = dp_mode
        self.dp                  = dp_mode != "off"
        self.dp_eps              = float(dp_eps)
        self.dp_delta            = float(dp_delta)
        self.dp_clip             = float(dp_clip)
        self.dp_snr              = None if dp_snr is None else float(dp_snr)
        # Calibration mode: measure and report the update norms, transmit the
        # update UNCHANGED (no clip, no noise). Exists because DP_CLIP cannot be
        # read off a live eps run — sigma scales with C, so widening C to disable
        # the clip also inflates the noise. The run is therefore a plain no-DP run
        # plus logging, which is exactly what a public a-priori choice of C should
        # be based on. NEVER report a run made in this mode as private.
        self.dp_calibrate        = bool(dp_calibrate)
        # Calibrate eps -> noise std ONCE. This must not depend on the data (a
        # data-dependent noise scale would void the guarantee), so it is fixed
        # here from public hyperparameters only.
        self.dp_sigma = 0.0
        if self.dp_mode == "client" and not self.dp_calibrate:
            if self.dp_clip <= 0.0:
                raise ValueError(
                    "DP_MODE=client requires DP_CLIP > 0: with no clip the update "
                    "has unbounded L2 sensitivity and no epsilon exists."
                )
            self.dp_sigma = noise_std_for_eps(
                eps=self.dp_eps, delta=self.dp_delta,
                rounds=self.total_rounds, clip=self.dp_clip,
            )
        elif self.dp_mode == "layer" and not self.dp_calibrate:
            if self.dp_snr is None or not math.isfinite(self.dp_snr):
                raise ValueError(
                    "DP_MODE=layer requires DP_SNR, the target SNR_obs in dB "
                    "(10*log10 of signal energy over noise energy). "
                    "Example: DP_MODE=layer DP_SNR=10"
                )
        # Fresh RNG per client instance. FedClient is rebuilt every round, so this
        # draws new OS entropy each round — noise must never repeat across rounds.
        self._dp_rng = np.random.default_rng()
        # FedEMA divergence-aware autoscaler toggle. When False, blending uses
        # mu = 1 (the pure-global fast path == FedBYOL). When True, mu is the
        # dynamic per-client value from paper Eq. 3 and the corrected blend runs.
        # Orchestra uses FedAvg of the online encoder (mu=1); the FedEMA
        # autoscaler is a BYOL-only toggle.
        self.use_autoscaler = bool(use_autoscaler) and ssl_method != "orchestra"
        # torch.compile the encoders/predictor once per process and reuse them
        # across rounds so the compiled graph never has to be rebuilt. See
        # _build_or_get_models / _MODEL_CACHE and SimpleBYOL.release_gpu.
        self.use_compile = bool(use_compile)
        self.example_dp = None
        self.norm = parse_norm(norm)
        if self.dp_mode == "example":
            if ssl_method != "byol":
                raise ValueError(
                    "DP_MODE=example applies per-example DP-SGD to the BYOL loss only. "
                    f"SSL_METHOD={ssl_method!r} is not supported."
                )
            if norm_init:
                raise ValueError(
                    "NORM_INIT reads the private batch and is not part of the "
                    "per-example DP release. Leave NORM_INIT=0 for DP_MODE=example."
                )
            # Per-example clipping registers autograd hooks. torch.compile
            # (dynamic=False, fixed batch) does not keep those hooks.
            self.use_compile = False
        self.dp_clip_trap = None if dp_clip_trap is None else float(dp_clip_trap)
        # Weight standardization stores a raw weight and convolves with a
        # standardized copy. Ghost clipping sees the raw parameter, so DP uses
        # GroupNorm without that rewrite.
        self.weight_std = self.norm == "gn" and self.dp_mode != "example"
        # Overlap the ~2.25 GB per-client model save with the next client's
        # load+train by writing it on a background thread (trainer.save).
        self.use_async_save = bool(use_async_save)
        if ssl_method not in ("byol", "orchestra"):
            raise ValueError(f"ssl_method must be 'byol' or 'orchestra', got {ssl_method!r}")
        self.ssl_method = ssl_method
        # When True the BYOL encoder carries a (gated) LOKI attack module at its
        # input; the malicious server arms it for this client only if it is the
        # attack target (see server.FedEMAStrategyWithKnn).
        self.loki             = bool(loki)
        self.loki_fc_size     = loki_fc_size
        self.loki_num_kernels = loki_num_kernels

        self._weight_prefix = f"{LOCAL_WEIGHTS}/client{self.cid}"
        self._lambda_path   = f"{LOCAL_WEIGHTS}/lambda{self.cid}.pkl"

        # Reuse the per-process data object across rounds (see _DATA_CACHE).
        cache_key = (self.cid, num_partitions, batch_size, dataset, data_fraction,
                     strong_aug, ssl_method)
        data_obj = _DATA_CACHE.get(cache_key)
        if data_obj is None:
            global _DATASET_VERIFIED
            download = not _DATASET_VERIFIED
            _DATASET_VERIFIED = True

            _dataset_cls = {
                "tiny_imagenet": TinyImageNetBYOLClientData,
                "cifar100": CIFAR100BYOLClientData,
            }.get(dataset, CIFAR10BYOLClientData)
            data_obj = _dataset_cls(
                num_clients=num_partitions,
                cid=self.cid,
                classes_per_client=classes_per_client,
                batch_size=batch_size,
                num_workers=4,
                keep_labels=False,
                data_dir="./data",
                seed=12345,
                device=DEVICE,
                download=download,
                data_fraction=data_fraction,
                strong_aug=strong_aug,
                ssl_method=ssl_method,
            )
            _DATA_CACHE[cache_key] = data_obj
        self.train_loader, self.val_loader = data_obj.get_loaders()
        # Davody et al. (arXiv:2006.10919) public reference block, built once per
        # process and shared by every round. Only valid with per-example DP, and it
        # requires BatchNorm (a GroupNorm encoder has no batch statistics to fix).
        self.public_source = None
        key = str(public_dataset or "").strip().lower()
        if key not in ("", "none", "off", "0"):
            if self.dp_mode != "example":
                raise ValueError(
                    "PUBLIC_DATASET only applies to DP_MODE=example: it supplies the "
                    "fixed statistics that make per-example gradients well defined."
                )
            if self.norm != "bn":
                raise ValueError(
                    f"PUBLIC_DATASET needs NORM=bn, got {self.norm}: a batch-independent "
                    "normalisation has no batch statistics for the block to stabilise."
                )
            from utils.public_dp import PublicBatchSource, build_public_batch
            # The public block must match the PRIVATE input geometry, because it is
            # concatenated onto the private lot and shares BatchNorm statistics with
            # it. That is derived from the private dataset, not from the public one.
            _private_img = 64 if dataset == "tiny_imagenet" else 32
            _pub = build_public_batch(
                dataset=key, size=public_batch, img_size=_private_img,
                data_dir="./data", device=DEVICE,
            )
            if _pub is not None:
                self.public_source = PublicBatchSource(_pub)
                if self.cid == 0:
                    print(f"[DP-PUBLIC] M={_pub.shape[0]} public images from "
                          f"{key} at {_pub.shape[-1]}px (feeds BatchNorm, excluded "
                          f"from the loss)", flush=True)
        if self.dp_mode == "example" and self.norm == "bn" and self.public_source is None:
            raise ValueError(
                "DP_MODE=example with NORM=bn requires PUBLIC_DATASET. "
                "The default DP normalisation is NORM=gn."
            )
        if self.dp_mode == "example":
            self._setup_example_dp(batch_size)

        loki_image_shape = (3, 64, 64) if dataset == "tiny_imagenet" else (3, 32, 32)
        model, ema, predictor = _build_or_get_models(
            dataset=dataset,
            embedding_size=embedding_size,
            loki=self.loki,
            loki_fc_size=self.loki_fc_size,
            loki_num_kernels=self.loki_num_kernels,
            loki_image_shape=loki_image_shape,
            use_compile=self.use_compile,
            ssl_method=ssl_method,
            norm=self.norm,
            weight_std=self.weight_std,
        )
        # Richemond et al. Sec. 3.2 BN-statistics initialisation. NOT private on
        # its own: it reads this client's private batch. Only meaningful for
        # NORM=gn (a BatchNorm model gets these statistics for free). See
        # utils/architectures.init_norm_from_batchnorm for the privacy note.
        if norm_init and self.norm == "gn":
            # The trainer moves these to DEVICE later; do it now so the measured
            # statistics and the folded GN affine live on one device (mixing
            # CPU parameters with CUDA activations breaks torch.compile).
            model.to(DEVICE)
            if predictor is not None:
                predictor.to(DEVICE)
            info = init_norm_from_batchnorm(
                model, predictor, self.train_loader, DEVICE, max_batches=10,
            )
            if self.cid == 0 and info:
                print(f"[NORM-INIT] cid0 Sec.3.2 init: layers={info['layers']} "
                      f"batches={info['batches']} (data-dependent, NOT private)",
                      flush=True)
            # The target encoder is the EMA of the online one; mirror the init so
            # the very first EMA update does not pull it back toward the
            # uninitialised scale.
            if ema is not None and info:
                ema.load_state_dict(model.state_dict(), strict=False)
        if ssl_method == "orchestra":
            orchestra_lr = orchestra_base_lr * batch_size / 256
            self.trainer = SimpleOrchestra(
                online_encoder=model,
                target_encoder=ema,
                lr=orchestra_lr,
                moving_average_decay=orchestra_ema,
                local_epochs=local_epochs,
                dataset_len=len(self.train_loader),
                total_rounds=total_rounds,
                persist_models=self.use_compile,
                use_async_save=self.use_async_save,
                n_local=orchestra_n_local,
                n_global=orchestra_n_global,
                memory_size=orchestra_memory_size,
                temperature=orchestra_temperature,
                proj_dim=ORCHESTRA_PROJ_DIM,
            )
        else:
            # Linear LR scaling rule (BYOL): lr grows with batch size off a
            # reference of BYOL_REF_BATCH, so larger batches stay well-tuned.
            byol_lr = byol_base_lr * batch_size / BYOL_REF_BATCH
            self.trainer = SimpleBYOL(
                online_encoder=model,
                target_encoder=ema,
                predictor=predictor,
                lr=byol_lr,
                moving_average_decay=byol_ema,
                weight_decay=byol_wd,
                use_ema=True,
                local_epochs=local_epochs,
                dataset_len=len(self.train_loader),
                total_rounds=total_rounds,
                persist_models=self.use_compile,
                use_async_save=self.use_async_save,
                example_dp=self.example_dp,
                public_source=getattr(self, "public_source", None),
            )

    def _setup_example_dp(self, batch_size: int) -> None:
        """Calibrate z from the full horizon and build the per-step mechanism.

        q and the step count come from this client's loader. Non-IID shards
        are not all the same size, and drop_last makes the step count
        floor(N / B). The horizon is total_rounds, not a truncated SIM_ROUNDS:
        fewer executed rounds spend strictly less than the budget z was built for.
        """
        n = len(self.train_loader.dataset)
        steps_per_epoch = len(self.train_loader)
        lot = int(self.train_loader.batch_size or batch_size)
        if n < 1 or steps_per_epoch < 1:
            raise ValueError(
                f"DP_MODE=example needs a non-empty loader, got N={n}, "
                f"steps_per_epoch={steps_per_epoch}"
            )
        if lot < 1 or lot > n:
            raise ValueError(
                f"DP_MODE=example lot size {lot} does not fit a dataset of {n}"
            )
        q = float(lot) / float(n)
        # One Poisson step releases the backbone sum. A LOKI trap is a second
        # Gaussian release with its own clip, so the accountant sees two
        # compositions per local step.
        releases = 2 if self.loki else 1
        steps = self.total_rounds * self.local_epochs * steps_per_epoch * releases
        self.example_n = n
        self.example_batch = lot
        self.example_q = q
        self.example_steps = steps
        self.example_releases = releases
        if self.dp_calibrate:
            self.example_z = 0.0
            self.example_eps = float("nan")
            self.example_alpha = float("nan")
        else:
            if self.dp_clip <= 0.0:
                raise ValueError(
                    "DP_MODE=example requires DP_CLIP > 0: with no clip the "
                    "per-example gradient has unbounded L2 sensitivity."
                )
            if self.loki and (self.dp_clip_trap is None or self.dp_clip_trap <= 0.0):
                raise ValueError(
                    "DP_MODE=example with LOKI requires DP_CLIP_TRAP > 0 so the "
                    "trap gradient has its own bounded sensitivity."
                )
            announce = (
                self.cid == 0
                and not getattr(FedClient._setup_example_dp, "_announced", False)
            )
            if announce:
                print(
                    f"[DP-EXAMPLE] accounting subsampled Gaussian over {steps} steps "
                    f"q={q:.6g} eps={self.dp_eps:g} delta={self.dp_delta:g}",
                    flush=True,
                )
            self.example_z = noise_multiplier_for_subsampled_gaussian(
                self.dp_eps, self.dp_delta, steps, q,
            )
            proved, alpha = subsampled_gaussian_epsilon(
                q, self.example_z, steps, self.dp_delta,
            )
            self.example_eps = float(proved)
            self.example_alpha = float(alpha)
            if announce:
                FedClient._setup_example_dp._announced = True
                noise = self.example_z * self.dp_clip / lot
                print(
                    f"[DP-EXAMPLE] q={q:.6g} N={n} batch={lot} steps={steps} "
                    f"C={self.dp_clip:g} C_trap={self.dp_clip_trap} "
                    f"z={self.example_z:.6g} "
                    f"eps={self.example_eps:.6g} alpha={self.example_alpha:g} "
                    f"grad_noise_std={noise:.6g} "
                    f"norm={self.norm} poisson=1 releases={self.example_releases}",
                    flush=True,
                )
        self.example_dp = ExampleDP(
            clip=self.dp_clip,
            noise_multiplier=self.example_z,
            calibrate=self.dp_calibrate,
            lot_size=lot,
            # Public reference block (Davody et al.): these rows ride along in the
            # forward for BatchNorm but are outside the private release, so the norm
            # machinery must not include them. The prefix is the public block size M.
            public_prefix=(0 if self.public_source is None
                           else len(self.public_source)),
            clip_trap=(self.dp_clip_trap if self.loki else None),
            poisson=True,
            sample_rate=q,
        )

    def _log_example_dp(self, stats=None) -> None:
        """Client-0 line: the composition, and this round's per-example norms."""
        if stats is None:
            stats = {
                "median": float("nan"),
                "p90": float("nan"),
                "max": float("nan"),
                "clip_frac": 0.0,
                "n": 0,
                "trap_median": float("nan"),
                "trap_p90": float("nan"),
            }
        z = self.example_z
        clip = self.dp_clip
        lot = self.example_batch
        noise = z * clip / lot
        rnd = int(self.NUM_ROUND)
        if self.dp_calibrate:
            trap_med = stats.get("trap_median", float("nan"))
            trap_p90 = stats.get("trap_p90", float("nan"))
            print(
                f"[DP-CAL] r{rnd} example |g| median={stats['median']:.4g} "
                f"p90={stats['p90']:.4g} max={stats['max']:.4g} n={stats['n']} "
                f"C={clip:g} would_clip={stats['clip_frac']:.3f} "
                f"trap_median={trap_med:.4g} trap_p90={trap_p90:.4g} "
                f"q={self.example_q:.6g} N={self.example_n} steps={self.example_steps} "
                "(no clip, no noise; not private)",
                flush=True,
            )
            return
        print(
            f"[DP-EXAMPLE] r{rnd} q={self.example_q:.6g} N={self.example_n} "
            f"batch={lot} steps={self.example_steps} C={clip:g} z={z:.6g} "
            f"eps={self.example_eps:.6g} alpha={self.example_alpha:g} "
            f"grad_noise_std={noise:.6g} "
            f"median={stats['median']:.4g} p90={stats['p90']:.4g} "
            f"max={stats['max']:.4g} clip_frac={stats['clip_frac']:.3f} "
            f"trap_median={stats['trap_median']:.4g} trap_p90={stats['trap_p90']:.4g} "
            f"n={stats['n']} norm={self.norm} poisson=1 sensitivity=C",
            flush=True,
        )

    # ------------------------------------------------------------------ #
    # Flower interface
    # ------------------------------------------------------------------ #

    def fit(self, parameters, config):
        selected_prev  = bool(int(config.get("selected_prev", 0)))
        self.NUM_ROUND = float(config.get("server_round", -1.0))

        has_local = self._load_local()

        # Lambda is now computed and distributed by the server (paper Alg. 1;
        # see server.FedEMAStrategy.aggregate_fit / configure_fit). The client
        # just consumes the value the server sent in this round's config; a
        # negative value is the server's "null" (uncalibrated) sentinel. This is
        # read after _load_local so the server value always takes precedence over
        # any stale local copy.
        lam_cfg = float(config.get("lambda_k", -1.0))
        self.lambda_k = None if lam_cfg < 0 else lam_cfg

        if self.ssl_method == "orchestra":
            blob = config.get("global_centroids", b"")
            n_g = int(config.get("n_global", 0) or 0)
            d = int(config.get("proj_dim", 0) or 0)
            if blob and n_g > 0 and d > 0:
                self.trainer.set_global_centroids(unpack_centroids(blob, n_g, d))

        if not has_local or not selected_prev:
            # Case A: first round, or not selected last round — hard reset to global.
            self.trainer.reset_to_global(parameters)
        else:
            if self.use_autoscaler:
                div = self.trainer.divergence_from_global(parameters)
                mu_local = min(self.lambda_k * div, 1.0)
                mu = 1.0 - mu_local
                #mu=0.95
            else:
                mu = 1  # FedBYOL: pure global

            div = self.trainer.blend_with_global(parameters, mu=mu)
            # Lambda is set by the server now; local computation disabled.
            # if self.lambda_k is None:
            #     # FedBYOL branch still records a lambda_k from the divergence.
            #     self.lambda_k = self.tau / div

            if self.cid == 0:
                print(f"r{int(self.NUM_ROUND)} div={div:.4f} mu(global)={mu:.4f} "
                      f"lambda={self.lambda_k}")

        train_loss = self.trainer.train(
            self.train_loader, epochs=self.local_epochs, server_round=self.NUM_ROUND
        )
        self._save_local()
        # DIAGNOSTIC: per-client worker RSS to localize the steady host-RAM climb.
        #from server import log_mem
        #log_mem(f"client {self.cid} fit r{int(self.NUM_ROUND)}")
        out_params = self.trainer.get_parameters()
        if self.dp_mode == "example":
            # Every client took noised steps. The upload is not a second query.
            # cid 0 prints the round's per-example norms; the others just drop
            # the buffer.
            stats = self.example_dp.consume_stats()
            if self.cid == 0:
                self._log_example_dp(stats)
        elif self.dp:
            # Perturb the transmitted update (local - global). `parameters` is
            # the global model this round, aligned array-for-array with
            # get_parameters() (same encoder+predictor split).
            out_params = self._apply_dp(parameters, out_params)
        metrics = {"train_loss": train_loss, "cid": self.cid}
        if self.ssl_method == "orchestra":
            local_c = self.trainer.get_local_centroids()
            metrics["local_centroids"] = pack_centroids(local_c)
            metrics["n_local"] = int(local_c.shape[0])
            metrics["proj_dim"] = int(local_c.shape[1])
        result = (
            out_params,
            len(self.train_loader.dataset),
            # Report the partition id so the (malicious) server can map Flower's
            # opaque ClientProxy ids to partitions and target a specific client.
            metrics,
        )
        # The result above is CPU numpy and all state is on disk (_save_local), so
        # this trainer's GPU models/grad/optimizer are now disposable. The actor
        # runs the clients sequentially and rebuilds a fresh trainer next round;
        # releasing here keeps the next client from stacking its ~5 GB on top of
        # this one (the round-13 OOM was that doubled high-water mark).
        self.trainer.release_gpu()
        return result

    def evaluate(self, parameters, config):
        self.trainer.set_parameters(parameters)
        loss = 1
        return float(loss), len(self.val_loader.dataset), {"val_loss": float(loss)}

    # ------------------------------------------------------------------ #
    # Differential privacy
    # ------------------------------------------------------------------ #

    def _param_keys(self, n: int) -> list:
        """State-dict names aligned with get_parameters(), or array[i] fallbacks."""
        try:
            keys = self.trainer._sd_float_keys(self.trainer.online_encoder)
            pred = getattr(self.trainer, "predictor", None)
            if pred is not None:
                keys = keys + self.trainer._sd_float_keys(pred)
        except Exception:
            keys = None
        if not keys or len(keys) != n:
            return [f"array[{i}]" for i in range(n)]
        return keys

    def _apply_dp(self, global_params, local_params):
        """Perturb the transmitted update. Dispatches on dp_mode.

        Both modes send global + (update + noise), where update = local - global.
        'client' is the flat clip + one sigma (see below). 'layer' noises each
        tensor on its own (see _apply_layer_noise).
        """
        updates = [l.astype(np.float64) - g.astype(np.float64)
                   for l, g in zip(local_params, global_params)]
        total_norm = float(np.sqrt(sum(float(np.sum(u * u)) for u in updates)))

        if self.dp_calibrate:
            if self.cid == 0:
                self._report_calibration(updates, total_norm)
            return local_params

        if self.dp_mode == "layer":
            return self._apply_layer_noise(updates, global_params)

        return self._apply_client_noise(updates, global_params, total_norm)

    def _apply_client_noise(self, updates, global_params, total_norm):
        """Client-level local DP with a real (eps, delta) guarantee.

        The mechanism, in order:
          1. u = local - global, over the FULL parameter vector (all arrays).
          2. Clip: u <- u * min(1, C/||u||_2). This is what creates a bounded
             L2 sensitivity — without it no epsilon exists at any noise level.
          3. Add N(0, sigma^2) to every coordinate, sigma calibrated from
             dp_eps in __init__ (see dp_accounting).
          4. Re-centre on the global model and send.

        Steps 2-4 are post-processing of the client's data, so the released
        update is (dp_eps, dp_delta)-DP at CLIENT level against the server over
        all total_rounds rounds combined — not per round.

        Caveat worth knowing when reading the sweep: the clip is applied to the
        whole vector, and LOKI's CSF-scaled trap dominates ||u||. So a C small
        enough to be a meaningful bound also scales the honest weights down by
        the same factor, acting like a large LR cut. That coupling is a property
        of flat clipping under LOKI, not an accounting error.
        """
        factor = min(1.0, self.dp_clip / total_norm) if total_norm > 0.0 else 1.0

        out = []
        for u, g in zip(updates, global_params):
            u = u * factor + self._dp_rng.normal(0.0, self.dp_sigma, size=u.shape)
            out.append((g.astype(np.float64) + u).astype(g.dtype))

        if self.cid == 0:
            print(f"r{int(self.NUM_ROUND)} dp(eps): eps={self.dp_eps:g} "
                  f"delta={self.dp_delta:g} rounds={self.total_rounds} "
                  f"C={self.dp_clip:g} sigma={self.dp_sigma:.4g}  "
                  f"|update|={total_norm:.4g} clip_factor={factor:.4g}")
            if factor > 0.999:
                print(f"r{int(self.NUM_ROUND)} dp(eps): note clip inactive "
                      f"(|update| < C) -> sensitivity bound is loose; a smaller C "
                      f"would buy the same eps with less noise")

            # float32 transmission fidelity. Parameters go over the wire as
            # ABSOLUTE weights (g + u), not as u, so each layer's update is
            # rounded at the quantum of |g| — and on the CSF-scaled trap layer
            # |g| ~ 1e5 puts that quantum near 1e-2. Clipping multiplies every
            # update by `factor` (~1e-4 once the trap dominates ||u||), which can
            # push both the honest deltas and the noise under that quantum.
            #
            # This does NOT void the epsilon: rounding is a data-independent
            # function of an already-noised value, i.e. post-processing, so the
            # guarantee survives it. What it does void is the EXPERIMENT — if the
            # transmitted update is mostly quantization error, the run measures
            # float32 rounding rather than the DP mechanism, and any drop in
            # extraction success cannot be attributed to eps.
            realized = float(np.sqrt(sum(
                float(np.sum((o.astype(np.float64) - g.astype(np.float64)) ** 2))
                for o, g in zip(out, global_params))))
            d = sum(u.size for u in updates)
            expected = float(np.sqrt((factor * total_norm) ** 2 + d * self.dp_sigma ** 2))
            if expected > 0.0 and realized < 0.99 * expected:
                lost = 100.0 * (1.0 - realized / expected)
                print(f"r{int(self.NUM_ROUND)} dp(eps): *** WARNING float32 "
                      f"transmission lost {lost:.1f}% of the update norm "
                      f"(realized={realized:.4g} vs expected={expected:.4g}) -> "
                      f"clipped update/noise is below the float32 quantum on the "
                      f"large-|g| layers. eps still holds (post-processing), but "
                      f"utility/extraction at this eps are CONFOUNDED by rounding; "
                      f"raise C or lower LOKI_CSF before reading the sweep ***")
        return out

    def _apply_layer_noise(self, updates, global_params):
        """Per-layer additive Gaussian at a target SNR_obs.

        A layer is one module. loki.fc1.weight and loki.fc1.bias are a single
        vector y, not two. For that concatenated update draw one
            e ~ N(0, sigma^2 I),  sigma^2 = ||y||^2 / (d * 10^(SNR/10))
        and add it to every coordinate of the layer, then send global + y + e.
        SNR is dp_snr, in dB. In expectation every layer, and the sum over
        layers, satisfies

            SNR_obs = 10 log10( sum_i ||y_i||^2 / sum_i ||e_i||^2 ).

        sigma tracks that layer's own ||y||, so the trap and the backbone do
        not share a scale. The scale is data-dependent: this is not an
        (eps, delta) mechanism. A silent layer is left alone.
        """
        keys = self._param_keys(len(updates))
        snr_db = self.dp_snr
        out = [None] * len(updates)
        signal_sq = 0.0
        noise_sq = 0.0
        honest_signal = 0.0
        honest_noise = 0.0
        trap_rows = []
        # cid 0 also checks that float32 transmission did not eat y+e.
        check_cast = self.cid == 0
        pre_sq = 0.0
        post_sq = 0.0

        for name, idxs in group_layers(keys):
            ss = 0.0
            n_coords = 0
            for i in idxs:
                u = updates[i]
                ss += float(np.sum(u * u))
                n_coords += int(u.size)
            sigma = layer_noise_std(ss, n_coords, snr_db)
            es = 0.0
            for i in idxs:
                u = updates[i]
                g = global_params[i]
                if sigma > 0.0:
                    e = self._dp_rng.normal(0.0, sigma, size=u.shape)
                    es += float(np.sum(e * e))
                    pre = u + e
                else:
                    pre = u
                g64 = g.astype(np.float64)
                sent = (g64 + pre).astype(g.dtype)
                if check_cast:
                    pre_sq += float(np.sum(pre * pre))
                    got = sent.astype(np.float64) - g64
                    post_sq += float(np.sum(got * got))
                out[i] = sent
            signal_sq += ss
            noise_sq += es
            is_trap = ("loki" in name.lower()) or ("trap" in name.lower())
            if is_trap:
                trap_rows.append((name, ss, es, sigma, n_coords, len(idxs)))
            else:
                honest_signal += ss
                honest_noise += es

        if self.cid == 0:
            realized = snr_obs_db(signal_sq, noise_sq)
            print(f"r{int(self.NUM_ROUND)} dp(layer): SNR_obs target={snr_db:g} dB  "
                  f"realized={realized:.4g} dB  |update|={math.sqrt(signal_sq):.4g}  "
                  f"layers={len(group_layers(keys))}")
            for name, ss, es, sigma, n, n_tensors in trap_rows:
                hint = ""
                if name == "fc1" or name.endswith(".fc1"):
                    hint = "  (fc1.weight fragment noise std ~= sigma/m_fired)"
                print(f"r{int(self.NUM_ROUND)} dp(layer): trap {name}  "
                      f"|y|={math.sqrt(ss):.4g}  sigma={sigma:.4g}  d={n}  "
                      f"tensors={n_tensors}  snr={snr_obs_db(ss, es):.4g} dB"
                      f"{hint}")
            if honest_signal > 0.0:
                print(f"r{int(self.NUM_ROUND)} dp(layer): honest SNR_obs="
                      f"{snr_obs_db(honest_signal, honest_noise):.4g} dB  "
                      f"|y|={math.sqrt(honest_signal):.4g}")
            pre_n = math.sqrt(pre_sq)
            post_n = math.sqrt(post_sq)
            if pre_n > 0.0 and post_n < 0.99 * pre_n:
                lost = 100.0 * (1.0 - post_n / pre_n)
                print(f"r{int(self.NUM_ROUND)} dp(layer): *** WARNING float "
                      f"transmission lost {lost:.1f}% of |y+e| "
                      f"(realized={post_n:.4g} vs "
                      f"expected={pre_n:.4g}) -> the noised update "
                      f"is below the quantum of the stored weights on some "
                      f"layers. The SNR above is the pre-cast mechanism ***")
        return out

    def _report_calibration(self, updates, total_norm):
        """Report what a flat clip would be bounding, and what it would cost.

        The decisive number is `honest |update|` vs the total: flat clipping scales
        the WHOLE vector by C/||u||, so whatever fraction of the norm the LOKI trap
        owns is the factor by which the honest weights get crushed for free. If the
        trap owns essentially all of it, no C both bounds sensitivity and leaves the
        real model trainable, and that is a property of the attack, not of the
        accounting.
        """
        # Name the arrays: get_parameters() is encoder state-dict floats followed by
        # predictor state-dict floats, so the same key order reproduces the layout.
        keys = self._param_keys(len(updates))

        norms = [float(np.sqrt(np.sum(u * u))) for u in updates]
        # The trap tensors live under the encoder's LOKI module; everything else is
        # the honest model whose training we care about preserving.
        is_trap = [("loki" in k.lower() or "trap" in k.lower()) for k in keys]
        honest_sq = sum(n * n for n, t in zip(norms, is_trap) if not t)
        trap_sq = sum(n * n for n, t in zip(norms, is_trap) if t)
        honest = float(np.sqrt(honest_sq))
        trap = float(np.sqrt(trap_sq))

        print(f"\n[DP-CAL] r{int(self.NUM_ROUND)} total |update| = {total_norm:.6g}"
              f"   (NOT private: no clip, no noise applied)")
        if any(is_trap):
            share = 100.0 * trap_sq / (total_norm ** 2) if total_norm > 0 else 0.0
            print(f"[DP-CAL] r{int(self.NUM_ROUND)} LOKI-trap |update| = {trap:.6g} "
                  f"({share:.4f}% of the squared norm)   "
                  f"honest |update| = {honest:.6g}")
            print(f"[DP-CAL] r{int(self.NUM_ROUND)} => C = {total_norm:.4g} leaves the "
                  f"clip inactive; C = {honest:.4g} (honest-only scale) would scale the "
                  f"honest update by {min(1.0, honest / total_norm):.4g}")
        order = sorted(range(len(norms)), key=lambda i: norms[i], reverse=True)[:6]
        print(f"[DP-CAL] r{int(self.NUM_ROUND)} top arrays by |update|:")
        for i in order:
            print(f"[DP-CAL]     {norms[i]:>12.6g}  {str(updates[i].shape):>18}  {keys[i]}")

        # Per-array update RMS distribution. Unlike the honest/trap split above this
        # needs NO key names, so it is what a client could actually compute about its
        # own update: the trap sits ~6 decades above every honest array in per-coord
        # RMS. That makes the anomaly blind-DETECTABLE — which is anomaly detection,
        # not DP, and does not rescue the clip (see DP_CLIP_CALIBRATION.md).
        rms = np.array([n / np.sqrt(u.size) for n, u in zip(norms, updates)
                        if n > 0.0 and u.size > 0])
        if rms.size:
            pct = np.percentile(rms, [0, 10, 50, 90, 100])
            below = {t: int((rms < t).sum()) for t in (1e-4, 1e-3, 1e-2)}
            print(f"[DP-CAL] r{int(self.NUM_ROUND)} layer-RMS (n={rms.size}): "
                  f"min={pct[0]:.3g} p10={pct[1]:.3g} median={pct[2]:.3g} "
                  f"p90={pct[3]:.3g} max={pct[4]:.3g}  "
                  f"#layers<1e-4={below[1e-4]} <1e-3={below[1e-3]} <1e-2={below[1e-2]}")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def _load_local(self) -> bool:
        ok = self.trainer.load(self._weight_prefix)
        return ok

    def _save_local(self) -> None:
        self.trainer.save(self._weight_prefix)


# Kept for backward compatibility with FedEMA_run.py (used by sd_float_arrays_bn).
def _state_dict_keys_float(module: torch.nn.Module):
    sd = module.state_dict()
    return [k for k, v in sd.items()
            if torch.is_tensor(v) and v.is_floating_point()
            and "running_mean" not in k and "running_var" not in k]


def _check_layer_noise() -> None:
    """SNR_obs of per-layer Gaussian noise lands on the target."""
    assert parse_dp_mode("0") == "off"
    assert parse_dp_mode("1") == "client"
    assert parse_dp_mode("layer-wise") == "layer"
    assert parse_dp_mode("example") == "example"
    assert parse_dp_mode("per-example") == "example"
    assert parse_dp_mode("perexample") == "example"
    assert parse_dp_mode("per_example") == "example"
    try:
        parse_dp_mode("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("parse_dp_mode accepted an unknown mode")
    try:
        parse_dp_mode("2")
    except ValueError:
        pass
    else:
        raise AssertionError("parse_dp_mode mapped '2'")

    rng = np.random.default_rng(0)
    target = 10.0  # dB; signal energy is 10x noise energy
    specs = [(200_000, 3.0), (50_000, 1e-3), (80_000, 0.0)]
    signal_sq = 0.0
    noise_sq = 0.0
    for n, scale in specs:
        y = rng.normal(scale=scale, size=n)
        ss = float(np.sum(y * y))
        sigma = layer_noise_std(ss, n, target)
        if scale == 0.0:
            assert sigma == 0.0
            continue
        e = rng.normal(0.0, sigma, size=n)
        es = float(np.sum(e * e))
        got = snr_obs_db(ss, es)
        assert abs(got - target) < 0.15, f"layer SNR {got} != {target}"
        signal_sq += ss
        noise_sq += es
    pooled = snr_obs_db(signal_sq, noise_sq)
    assert abs(pooled - target) < 0.15, f"pooled SNR_obs {pooled} != {target}"

    # -10 dB: noise energy is 10x the signal energy.
    y = rng.normal(size=200_000)
    ss = float(np.sum(y * y))
    sigma = layer_noise_std(ss, y.size, -10.0)
    e = rng.normal(0.0, sigma, size=y.shape)
    got = snr_obs_db(ss, float(np.sum(e * e)))
    assert abs(got - (-10.0)) < 0.15, f"negative SNR {got}"
    assert layer_noise_std(0.0, 10, 10.0) == 0.0
    assert layer_group_name("loki.fc1.weight") == "loki.fc1"
    assert layer_group_name("loki.fc1.bias") == "loki.fc1"
    assert layer_group_name("net.bn1.running_mean") == "net.bn1"
    assert layer_group_name("net.layer1.0.conv1.weight") == "net.layer1.0.conv1"
    assert group_layers(
        ["loki.fc1.weight", "net.conv1.weight", "loki.fc1.bias"]
    ) == [("loki.fc1", [0, 2]), ("net.conv1", [1])]

    # Weight and bias of fc1 are one layer, so they share one sigma taken from
    # the concatenated update. The bias signal is tiny; per-weight noise would
    # have left it near the target SNR, per-layer noise drowns it.
    class _Keys:
        online_encoder = None
        predictor = None

        @staticmethod
        def _sd_float_keys(_module):
            return ["loki.fc1.weight", "loki.fc1.bias", "net.conv1.weight"]

    bare = FedClient.__new__(FedClient)
    bare.dp_mode = "layer"
    bare.dp_calibrate = False
    bare.dp_snr = target
    bare.cid = 0
    bare.NUM_ROUND = 2.0
    bare._dp_rng = np.random.default_rng(2)
    bare.trainer = _Keys()
    g_w = np.zeros((2000, 32), dtype=np.float32)
    g_b = np.zeros((2000,), dtype=np.float32)
    g_c = np.zeros((8000,), dtype=np.float32)
    y_w = rng.normal(scale=50.0, size=g_w.shape).astype(np.float32)
    y_b = rng.normal(scale=1e-4, size=g_b.shape).astype(np.float32)
    y_c = rng.normal(scale=1e-2, size=g_c.shape).astype(np.float32)
    sent = bare._apply_dp([g_w, g_b, g_c], [y_w, y_b, y_c])

    def _err(sent_a, g, y):
        return sent_a.astype(np.float64) - (g.astype(np.float64) + y.astype(np.float64))

    e_w, e_b, e_c = _err(sent[0], g_w, y_w), _err(sent[1], g_b, y_b), _err(sent[2], g_c, y_c)
    y_w64, y_b64, y_c64 = y_w.astype(np.float64), y_b.astype(np.float64), y_c.astype(np.float64)
    fc1 = snr_obs_db(
        float(np.sum(y_w64 * y_w64) + np.sum(y_b64 * y_b64)),
        float(np.sum(e_w * e_w) + np.sum(e_b * e_b)),
    )
    conv = snr_obs_db(float(np.sum(y_c64 * y_c64)), float(np.sum(e_c * e_c)))
    bias = snr_obs_db(float(np.sum(y_b64 * y_b64)), float(np.sum(e_b * e_b)))
    assert abs(fc1 - target) < 0.25, f"fc1 layer SNR {fc1}"
    assert abs(conv - target) < 0.25, f"conv layer SNR {conv}"
    assert bias < -20.0, f"bias kept its own SNR {bias}; weight and bias were split"
    sw, sb = float(e_w.std()), float(e_b.std())
    assert abs(sw - sb) / sw < 0.2, f"weight std {sw} and bias std {sb} differ"
    assert sent[0].dtype == np.float32 and sent[0].shape == g_w.shape
    try:
        FedClient(cid=0, num_partitions=1, local_epochs=1, batch_size=8,
                  total_rounds=1, embedding_size=8, dp_mode="layer")
    except ValueError as err:
        assert "DP_SNR" in str(err), err
    else:
        raise AssertionError("DP_MODE=layer without DP_SNR was accepted")
    print("layer noise: self-checks passed")


if __name__ == "__main__":
    _check_layer_noise()
