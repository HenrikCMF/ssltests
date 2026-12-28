"""
Startup banner printing for FedEMA_run.py.

All the human-readable configuration lines that `FedEMA_run.py` used to print
inline live here, so the entry point only calls one function per run phase:

    print_warnings(...)             # non-fatal config warnings
    print_data_summary(...)         # [data] one line
    print_ssl_summary(...)          # [SSL] one line
    print_loki_summary(...)         # [LOKI] mode + effective (post-override) flags
    print_aggregator_summary(...)   # [agg] the aggregator actually built

Every function takes the *effective* values (i.e. after the `secagg_symmetric`
overrides have been applied), so the banner never claims a flag is active when
the strategy ignores it. Validation stays in FedEMA_run.py: these helpers only
report, they never raise.

NOTE the module is NOT called utils/logging.py on purpose — that filename would
shadow the stdlib `logging` package for anything imported from inside utils/
(utils/example_dp.py and utils/dp_accounting.py both `import logging`, and
`python utils/<script>.py` puts utils/ at sys.path[0]).
"""
import os
import sys

# Same bootstrap as the other utils modules: when this file is imported after
# `python utils/<script>.py` the repo root has to be on sys.path for `utils.*`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# matches the {n_classes / 2} convention used in FedEMA_run for CLASSES_PER_CLIENT
NUM_CLASSES = {"cifar100": 100, "tiny_imagenet": 200}


def num_classes(dataset):
    """Class count of `dataset`; anything unknown is treated as a 10-class set.

    FedEMA_run.py used `{"cifar100": 100, "tiny_imagenet": 200}.get(DATASET, 10)`,
    which silently accepted a typo'd dataset name — the DATASET whitelist check
    in the entry point now runs first, so the default is only a safety net.
    """
    return NUM_CLASSES.get(dataset, 10)


def print_warnings(*, ssl_method, orchestra_g, orchestra_l, num_clients, out=print):
    """Warn about configurations that run but are probably not what was meant."""
    if ssl_method == "orchestra":
        n_seen = num_clients * orchestra_l
        if orchestra_g > n_seen:
            out(f"[orchestra] warning: G={orchestra_g} > {num_clients}*L={n_seen} "
                f"local centroids the server will see; global clustering is "
                f"underdetermined. Raise L or drop G.")


def print_data_summary(*, dataset, classes_per_client, dataset_fraction, num_clients,
                       out=print):
    partition = "iid" if classes_per_client >= num_classes(dataset) else "non-iid"
    out(f"[data] dataset={dataset} classes_per_client={classes_per_client} "
        f"fraction={dataset_fraction} partition={partition} "
        f"clients={num_clients}")


def print_ssl_summary(*, ssl_method, orchestra_g, orchestra_l, orchestra_proj_dim,
                      orchestra_memory, orchestra_base_lr, orchestra_ref_batch,
                      orchestra_ema, orchestra_t, batch_size, use_autoscaler,
                      byol_base_lr, norm="bn", lr_scale=1.0, out=print):
    if ssl_method == "orchestra":
        tls = (f"  G={orchestra_g} L={orchestra_l} D={orchestra_proj_dim} "
               f"mem={orchestra_memory} "
               f"lr={orchestra_base_lr}*{batch_size}/{orchestra_ref_batch} "
               f"ema={orchestra_ema} T={orchestra_t}")
    else:
        tls = (f"  autoscaler={use_autoscaler} lr={byol_base_lr}*{batch_size}/128"
               f" lr_scale={lr_scale:g}")
    extra = ""
    if norm == "gn":
        from utils.architectures import NORM_GROUPS
        extra = f" groups={NORM_GROUPS}"
    out(f"[SSL] method={ssl_method}" + tls + f"  norm={norm}{extra}")


def print_loki_summary(*, loki_mode, loki_extract_all, loki_arm_target_only,
                       loki_sacrifice_cid, loki_sacrifice_decoy, use_random_agg,
                       use_distribution_agg, loki_rel_floor, loki_csf,
                       loki_csf_raw=None, num_clients=None,
                       raw_extract_all=None, raw_sacrifice_cid=None, out=print):
    """Print the effective LOKI configuration.

    `loki_csf` is the CSF actually used (already scaled by `num_clients` in
    secagg_symmetric). Pass `loki_csf_raw` (the un-scaled env value) together
    with `num_clients` to have the scaling shown inline as `csf=<scaled>
    (<raw>*<K>)`.

    `raw_extract_all` / `raw_sacrifice_cid` are the values the *user* set (the
    pre-override ones). They only decide whether the "secagg_symmetric ignores
    ..." notices are printed; the summary line always shows the effective
    `loki_extract_all` / `loki_sacrifice_cid` that the strategy will use.
    """
    symmetric = loki_mode == "secagg_symmetric"
    if symmetric and raw_extract_all:
        out("[LOKI] secagg_symmetric ignores LOKI_EXTRACT_ALL "
            "(disjoint identity sets are different models)")
    if symmetric and raw_sacrifice_cid is not None:
        out("[LOKI] secagg_symmetric ignores LOKI_SACRIFICE_CID "
            "(decoys are a different model per client)")
    if symmetric and loki_csf_raw is not None and num_clients is not None:
        csf_note = f" csf={loki_csf:g} ({loki_csf_raw:g}*{num_clients})"
    else:
        csf_note = ""
    out(f"[LOKI] mode={loki_mode} extract_all={loki_extract_all} "
        f"arm_target_only={loki_arm_target_only} "
        f"sacrifice={loki_sacrifice_cid} decoy={loki_sacrifice_decoy:g} "
        f"random_agg={use_random_agg} "
        f"distribution_agg={use_distribution_agg} "
        f"rel_floor={loki_rel_floor:g}{csf_note}")


def distribution_agg_weight(*, scale_clients, num_clients):
    """Client weight the DistributionAggregator tail applies (mirrors its own
    2/sqrt(K-1) normalisation when `scale_clients` is set)."""
    return (2.0 / (num_clients - 1) ** 0.5) if scale_clients and num_clients > 1 else 1.0


def print_aggregator_summary(*, name, scale_clients, num_clients, tail=None, out=print):
    """`name` is "DistributionAggregator" (tail/scale args used) or any other
    aggregator name, for which the line degrades to just the name."""
    if name == "DistributionAggregator":
        w = distribution_agg_weight(scale_clients=scale_clients, num_clients=num_clients)
        out(f"[agg] DistributionAggregator tail={tail} "
            f"w_scale={scale_clients} w={w:.6g} K={num_clients}")
    else:
        out(f"[agg] {name}")


def print_total_time(*, seconds, out=print):
    out(f"Total training time: {seconds:.2f} seconds")
