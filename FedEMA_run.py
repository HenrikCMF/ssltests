import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,garbage_collection_threshold:0.8")
os.environ.setdefault("RAY_memory_monitor_refresh_ms", "0")

import flwr as fl
from flwr.common import ndarrays_to_parameters
from client import FedClient, _state_dict_keys_float, LOCAL_WEIGHTS, parse_dp_mode
from utils.architectures import ORCHESTRA_PROJ_DIM, norm_from_env
from utils.public_dp import parse_public_aug
import shutil
from pathlib import Path
import torch
from utils.architectures import build_models
from flwr.common import Context
import time
from server import FedEMAStrategyWithKnn
from robust_aggregate import DistributionAggregator, RandomAggregator
from utils import run_logging
NUM_CLIENTS        = int(os.getenv("NUM_CLIENTS", "5"))
NUM_ROUNDS         = int(os.getenv("NUM_ROUNDS", "100"))  # nominal horizon: LR schedule + DP sigma, not rounds run
SIM_ROUNDS         = int(os.getenv("SIM_ROUNDS", str(NUM_ROUNDS)))  # < NUM_ROUNDS = truncated run

BATCH_SIZE         = 256
EMBEDDING_SIZE     = 2048

DATASET            = os.getenv("DATASET", "cifar10")
_CLS_DEFAULT       = {"tiny_imagenet": 40, "cifar100": 20}.get(DATASET, 2)
CLASSES_PER_CLIENT = int(os.getenv("CLASSES_PER_CLIENT", str(_CLS_DEFAULT)))
DATASET_FRACTION   = 1
STRONG_AUG         = False
# See readme.md "Differential privacy" for what each DP_MODE does.
DP_MODE            = parse_dp_mode(os.getenv("DP_MODE", "0"))
DP_EPS             = float(os.getenv("DP_EPS", "10.0"))
DP_DELTA           = float(os.getenv("DP_DELTA", "1e-5"))
_dp_clip_env = os.getenv("DP_CLIP")
if DP_MODE == "example" and (_dp_clip_env is None or _dp_clip_env.strip() == ""):
    # Per-layer clip radius. Every trainable leaf uses this same C.
    # DP_CALIBRATE=1 logs the realised per-layer norms.
    DP_CLIP = 1.0
else:
    DP_CLIP = float("1e6" if _dp_clip_env is None or _dp_clip_env.strip() == "" else _dp_clip_env)
DP_CALIBRATE       = os.getenv("DP_CALIBRATE", "0") == "1"  # unperturbed norm logging, NOT private
def _read_dp_snr():
    raw = os.getenv("DP_SNR", "").strip()
    if raw == "":
        return None
    try:
        snr = float(raw)
    except ValueError:
        raise ValueError(f"DP_SNR must be a finite number of dB, got {raw!r}") from None
    if snr != snr or snr in (float("inf"), float("-inf")):
        raise ValueError(f"DP_SNR must be a finite number of dB, got {raw!r}")
    return snr
DP_SNR             = _read_dp_snr()  # target SNR_obs in dB; required for DP_MODE=layer

# LR at batch size 128; scaled linearly with batch size. LR_SCALE multiplies
# that base so a TMLR LR sweep can move the step size without changing the
# default (LR_SCALE=1 leaves BYOL_BASE_LR at 0.032).
LR_SCALE         = float(os.getenv("LR_SCALE", "1.0"))
if not (LR_SCALE > 0.0) or LR_SCALE != LR_SCALE or LR_SCALE == float("inf"):
    raise ValueError(f"LR_SCALE must be a positive finite number, got {LR_SCALE}")
BYOL_BASE_LR     = 0.032 * LR_SCALE
# Weight decay and EMA target rate. Defaults are the historical constants, so an
# unset environment builds exactly the same optimizer/EMA as before. Richemond et
# al. (arXiv:2010.10241) Sec. 3.3 needed WD 3e-8 and a 0.999 target rate for their
# GN+WS BYOL, so both are env-overridable for that comparison.
BYOL_WD          = float(os.getenv("BYOL_WD", "5e-4"))
BYOL_EMA         = float(os.getenv("BYOL_EMA", "0.99"))
if not (0.0 <= BYOL_EMA < 1.0):
    raise ValueError(f"BYOL_EMA must be in [0, 1), got {BYOL_EMA}")
if BYOL_WD < 0.0:
    raise ValueError(f"BYOL_WD must be >= 0, got {BYOL_WD}")

SSL_METHOD         = os.getenv("SSL_METHOD", "byol")  # "byol" | "orchestra"
# Fixed public images whose BatchNorm statistics normalize the private lot.
# Requires DP_MODE=example and NORM=bn. The public set must be DISJOINT from
# the private partitions. M=128 is the CIFAR-10 default.
PUBLIC_DATASET     = os.getenv("PUBLIC_DATASET", "none")
PUBLIC_BATCH       = int(os.getenv("PUBLIC_BATCH", "128"))
PUBLIC_AUG         = parse_public_aug()  # 0: Resize+CenterCrop; 1: BYOL train augs
_public_on = str(PUBLIC_DATASET).strip().lower() not in ("", "none", "off", "0")
# Example-level DP needs batch-independent normalisation. Unset NORM therefore
# selects BatchNorm when a public set is provided, GroupNorm otherwise.
if DP_MODE == "example" and os.getenv("NORM", "").strip() == "":
    NORM = "bn" if _public_on else "gn"
else:
    NORM = norm_from_env()  # "bn" (default) | "gn"
# Richemond et al. Sec. 3.2 BN-statistics init for the GN+WS model. Reads the
# private batch, so a run using it is NOT private unless the init is accounted
# for. Off by default; only applies when NORM=gn.
NORM_INIT          = os.getenv("NORM_INIT", "0") == "1"

ORCHESTRA_BASE_LR  = 0.01
ORCHESTRA_REF_BATCH = 256
ORCHESTRA_EMA      = 0.99
ORCHESTRA_T        = 0.1
_G_DEFAULT, _L_DEFAULT = (128, 16) if DATASET == "cifar100" else (64, 8)
ORCHESTRA_G        = int(os.getenv("ORCHESTRA_G", str(_G_DEFAULT)))
ORCHESTRA_L        = int(os.getenv("ORCHESTRA_L", str(_L_DEFAULT)))
ORCHESTRA_MEMORY   = 8 * BATCH_SIZE

USE_AUTOSCALER     = False

USE_RANDOM_AGG     = False
USE_DISTRIBUTION_AGG = os.getenv("SECGAUSS", "0") == "1"
DISTAGG_W_SCALE = os.getenv("DISTAGG_W_SCALE", "1") == "1"

USE_COMPILE        = True
if DP_MODE == "example":
    USE_COMPILE = False

USE_ASYNC_IO       = True

from attacks import Loki, LokiConfig

LOKI_ATTACK        = os.getenv("LOKI_ATTACK", "1") == "1"
# Suite runs set FAIL_ON_CLIENT_LOSS=1 so a CUDA OOM that drops a client
# aborts the process. Unset keeps Flower's default of aggregating the
# clients that did return.
FAIL_ON_CLIENT_LOSS = os.getenv("FAIL_ON_CLIENT_LOSS", "0") == "1"
LOKI_TARGET_CID    = 0

LOKI_EXTRACT_ALL   = False
LOKI_MODE          = os.getenv("LOKI_MODE", "secagg")  # "individual" | "secagg" | "secagg_symmetric"
LOKI_ARM_TARGET_ONLY = True
LOKI_SACRIFICE_CID = None  # e.g. 1, or "all"
LOKI_SACRIFICE_DECOY = 100.0
LOKI_LOCAL_DATASET = int(os.getenv("TRAP_SIZE", "10000"))
LOKI_FC_MULT       = 16 if LOKI_MODE=="secagg_symmetric" else 4
LOKI_CSF           = float(os.getenv("LOKI_CSF", "100000.0"))
LOKI_REL_FLOOR     = float(os.getenv("LOKI_REL_FLOOR", "0.0"))
if not (0.0 <= LOKI_REL_FLOOR <= 1.0):
    raise ValueError(f"LOKI_REL_FLOOR must be in [0, 1], got {LOKI_REL_FLOOR}")
_save_frags_env = os.getenv("LOKI_SAVE_FRAGS")
if _save_frags_env is None:
    LOKI_SAVE_FRAGS = LOKI_ATTACK
else:
    LOKI_SAVE_FRAGS = _save_frags_env == "1"
_loki_device = os.environ.get("LOKI_SERVER_DEVICE", "cpu")
_loki_symmetric = LOKI_MODE == "secagg_symmetric"
_loki_arm_all = (not _loki_symmetric) and (
    LOKI_EXTRACT_ALL or (LOKI_MODE == "secagg" and not LOKI_ARM_TARGET_ONLY))
_loki_num_clients = NUM_CLIENTS if _loki_arm_all else 1
_loki_csf = LOKI_CSF * NUM_CLIENTS if _loki_symmetric else LOKI_CSF
_loki_extract_all = False if _loki_symmetric else LOKI_EXTRACT_ALL
_loki_arm_target_only = False if _loki_symmetric else LOKI_ARM_TARGET_ONLY
_loki_sacrifice_cid = None if _loki_symmetric else LOKI_SACRIFICE_CID
LOCAL_EPOCHS       = 5
_image_shape = (3, 64, 64) if DATASET == "tiny_imagenet" else (3, 32, 32)
loki_config = LokiConfig(
    image_shape=_image_shape, num_clients=_loki_num_clients, local_dataset_size=LOKI_LOCAL_DATASET,
    fc_multiplier=LOKI_FC_MULT, csf=_loki_csf, fedavg=True,
    bias_mean=0.0, bias_std=0.5, device=_loki_device,
    rel_floor=LOKI_REL_FLOOR,
)

_loki = Loki(loki_config)
LOKI_FC_SIZE     = _loki.fc_size       # FC1 size used by the inserted module
LOKI_NUM_KERNELS = _loki.num_kernels   # one identity mapping set (= 3 for RGB)


def client_fn(context: Context) -> fl.client.Client:
    if "partition-id" in context.node_config:
        cid = int(context.node_config["partition-id"])
    else:
        cid = int(context.node_id) % NUM_CLIENTS
    return FedClient(
        cid=cid,
        num_partitions=NUM_CLIENTS,
        local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        total_rounds=NUM_ROUNDS,
        embedding_size=EMBEDDING_SIZE,
        byol_base_lr=BYOL_BASE_LR,
        byol_wd=BYOL_WD,
        byol_ema=BYOL_EMA,
        loki=LOKI_ATTACK,
        loki_fc_size=LOKI_FC_SIZE,
        loki_num_kernels=LOKI_NUM_KERNELS,
        dataset=DATASET,
        classes_per_client=CLASSES_PER_CLIENT,
        data_fraction=DATASET_FRACTION,
        strong_aug=STRONG_AUG,
        dp=(DP_MODE != "off"),
        dp_mode=DP_MODE,
        dp_eps=DP_EPS,
        dp_delta=DP_DELTA,
        dp_clip=DP_CLIP,
        dp_calibrate=DP_CALIBRATE,
        dp_snr=DP_SNR,
        use_autoscaler=USE_AUTOSCALER,
        use_compile=USE_COMPILE,
        use_async_save=USE_ASYNC_IO,
        ssl_method=SSL_METHOD,
        orchestra_base_lr=ORCHESTRA_BASE_LR,
        orchestra_n_local=ORCHESTRA_L,
        orchestra_n_global=ORCHESTRA_G,
        orchestra_memory_size=ORCHESTRA_MEMORY,
        orchestra_temperature=ORCHESTRA_T,
        orchestra_ema=ORCHESTRA_EMA,
        norm=NORM,
        norm_init=NORM_INIT,
        public_dataset=PUBLIC_DATASET,
        public_batch=PUBLIC_BATCH,
        public_aug=PUBLIC_AUG,
    ).to_client()
def sd_float_arrays(module: torch.nn.Module):
    sd = module.state_dict()
    keys = [k for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point()]
    return [sd[k].detach().cpu().numpy() for k in keys]

def sd_float_arrays_bn(module):
    sd = module.state_dict()
    keys = _state_dict_keys_float(module)
    return [sd[k].detach().cpu().numpy() for k in keys]


# Build the initial global params from the same architecture the clients use, so
# the encoder/head split broadcast in round 1 matches each client's trainer.
_tmp, _ema, tmp_pred = build_models(
    emb_dim=EMBEDDING_SIZE, loki=LOKI_ATTACK, loki_image_shape=_image_shape,
    loki_fc_size=LOKI_FC_SIZE, loki_num_kernels=LOKI_NUM_KERNELS,
    ssl_method=SSL_METHOD, norm=NORM,
    weight_std=(False if DP_MODE == "example" else None),
)
if tmp_pred is None:
    init_nds = sd_float_arrays(_tmp)
else:
    init_nds = sd_float_arrays(_tmp) + sd_float_arrays(tmp_pred)
initial_parameters = ndarrays_to_parameters(init_nds)

# N_MODEL = number of float arrays belonging to the encoder (vs predictor); the
# server splits the parameter list on it. Module-level so harnesses can import it.
N_MODEL = sum(1 for k, v in _tmp.state_dict().items()
              if torch.is_tensor(v) and v.is_floating_point())

# Release the build-time temporaries: the server only needs _tmp.
del _ema, tmp_pred, init_nds
if __name__ == "__main__":
    if LOKI_MODE not in ("individual", "secagg", "secagg_symmetric"):
        raise ValueError(
            f"LOKI_MODE must be 'individual', 'secagg', or 'secagg_symmetric', "
            f"got {LOKI_MODE!r}")
    if SSL_METHOD not in ("byol", "orchestra"):
        raise ValueError(f"SSL_METHOD must be 'byol' or 'orchestra', got {SSL_METHOD!r}")
    if DATASET not in ("cifar10", "cifar100", "tiny_imagenet"):
        raise ValueError(f"DATASET must be cifar10, cifar100, or tiny_imagenet, got {DATASET!r}")
    if SSL_METHOD == "orchestra" and DATASET == "tiny_imagenet":
        raise ValueError("Orchestra is not configured for Tiny ImageNet in this run.")
    if SSL_METHOD == "orchestra":
        if ORCHESTRA_L < 2 or ORCHESTRA_G < 2:
            raise ValueError(f"ORCHESTRA_G/L must be >= 2, got G={ORCHESTRA_G} L={ORCHESTRA_L}")
        if ORCHESTRA_L > ORCHESTRA_MEMORY:
            raise ValueError(
                f"ORCHESTRA_L={ORCHESTRA_L} exceeds memory bank {ORCHESTRA_MEMORY}"
            )
    run_logging.print_warnings(
        ssl_method=SSL_METHOD, orchestra_g=ORCHESTRA_G,
        orchestra_l=ORCHESTRA_L, num_clients=NUM_CLIENTS)
    run_logging.print_data_summary(
        dataset=DATASET, classes_per_client=CLASSES_PER_CLIENT,
        dataset_fraction=DATASET_FRACTION, num_clients=NUM_CLIENTS)
    run_logging.print_ssl_summary(
        ssl_method=SSL_METHOD, orchestra_g=ORCHESTRA_G, orchestra_l=ORCHESTRA_L,
        orchestra_proj_dim=ORCHESTRA_PROJ_DIM, orchestra_memory=ORCHESTRA_MEMORY,
        orchestra_base_lr=ORCHESTRA_BASE_LR, orchestra_ref_batch=ORCHESTRA_REF_BATCH,
        orchestra_ema=ORCHESTRA_EMA, orchestra_t=ORCHESTRA_T,
        batch_size=BATCH_SIZE, use_autoscaler=USE_AUTOSCALER,
        byol_base_lr=BYOL_BASE_LR, norm=NORM, lr_scale=LR_SCALE)
    if LOKI_ATTACK:
        run_logging.print_loki_summary(
            loki_mode=LOKI_MODE, loki_extract_all=_loki_extract_all,
            loki_arm_target_only=_loki_arm_target_only,
            loki_sacrifice_cid=_loki_sacrifice_cid,
            loki_sacrifice_decoy=LOKI_SACRIFICE_DECOY,
            use_random_agg=USE_RANDOM_AGG,
            use_distribution_agg=USE_DISTRIBUTION_AGG,
            loki_rel_floor=LOKI_REL_FLOOR, loki_csf=_loki_csf,
            loki_csf_raw=LOKI_CSF if _loki_symmetric else None,
            num_clients=NUM_CLIENTS, raw_extract_all=LOKI_EXTRACT_ALL,
            raw_sacrifice_cid=LOKI_SACRIFICE_CID)

    if USE_RANDOM_AGG and USE_DISTRIBUTION_AGG:
        raise ValueError("enable only one of USE_RANDOM_AGG and USE_DISTRIBUTION_AGG")
    if USE_RANDOM_AGG:
        _aggregator = RandomAggregator()
        run_logging.print_aggregator_summary(
            name="RandomAggregator", scale_clients=DISTAGG_W_SCALE,
            num_clients=NUM_CLIENTS)
    elif USE_DISTRIBUTION_AGG:
        _aggregator = DistributionAggregator(scale_clients=DISTAGG_W_SCALE)
        run_logging.print_aggregator_summary(
            name="DistributionAggregator", scale_clients=DISTAGG_W_SCALE,
            num_clients=NUM_CLIENTS, tail=_aggregator.tail)
    else:
        _aggregator = None

    strategy = FedEMAStrategyWithKnn(
        tau=0.7,
        n_model_params=N_MODEL,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        accept_failures=not FAIL_ON_CLIENT_LOSS,
        data_dir="./data",
        dataset=DATASET,
        k=200,
        temperature=0.1,
        initial_parameters=initial_parameters,
        eval_model=_tmp,
        loki_config=loki_config,
        loki_enabled=LOKI_ATTACK,
        loki_target_cid=LOKI_TARGET_CID,
        loki_extract_all=_loki_extract_all,
        loki_secagg=(LOKI_MODE == "secagg" or _loki_symmetric),
        loki_arm_target_only=_loki_arm_target_only,
        loki_symmetric=_loki_symmetric,
        loki_sacrifice_cid=_loki_sacrifice_cid,
        loki_sacrifice_decoy=LOKI_SACRIFICE_DECOY,
        loki_save_fragments=LOKI_SAVE_FRAGS,
        orchestra_enabled=(SSL_METHOD == "orchestra"),
        orchestra_n_global=ORCHESTRA_G,
        orchestra_temperature=ORCHESTRA_T,
        aggregator=_aggregator,
    )
    Path(LOCAL_WEIGHTS).mkdir(exist_ok=True)
    start=time.time()
    # CLIENT_NUM_GPUS is the fraction of one GPU a client reserves => concurrency.
    _client_resources = {"num_cpus": int(os.getenv("CLIENT_NUM_CPUS", "4")),
                         "num_gpus": float(os.getenv("CLIENT_NUM_GPUS", "0.3"))}
    _ray_init_args = {
        "_temp_dir": os.environ.get("RAY_TEMP_DIR", "/home/henrik/ray_tmp"),
        "include_dashboard": False,
    }
    _obj_store = os.environ.get("RAY_OBJECT_STORE_MEMORY")
    if _obj_store:
        _ray_init_args["object_store_memory"] = int(_obj_store)
    # Keeps Ray from rewriting CUDA_VISIBLE_DEVICES when it already hides a card.
    if os.environ.get("RAY_NUM_GPUS"):
        _ray_init_args["num_gpus"] = int(os.environ["RAY_NUM_GPUS"])
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=SIM_ROUNDS),
        strategy=strategy,
        client_resources=_client_resources,
        ray_init_args=_ray_init_args,
    )
    run_logging.print_total_time(seconds=time.time() - start)
    # Only this run's own dir: a concurrent run's weights must not be wiped.
    folder = Path(LOCAL_WEIGHTS)
    if folder.is_dir():
        for p in folder.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
