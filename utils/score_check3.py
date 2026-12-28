"""Score the four check3 fragment folders with one fixed raw-fragment setup.

Round 20, SIGN_CANON=0, compare_raw_cid0 metrics: client-0 hit rate, NCC vs
the null client, LPIPS, and SSIM. An empty or NaN arm is reported and the
table continues. Saved fragments are left in place.

    python utils/score_check3.py
    FRAG_ROOT=. ONLY_ROUND=20 python utils/score_check3.py
"""
from __future__ import annotations

import os
import sys

# SIGN_CANON is read when regroup_fragments is imported. Set the fixed
# check3 setup before that import so every eps row uses the same canon.
os.environ.setdefault("SIGN_CANON", "0")
os.environ.setdefault("ONLY_ROUND", "20")

_UTILS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_UTILS)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _UTILS)

import compare_raw_cid0 as RAW  # noqa: E402


ARMS = (
    ("eps8", "fragments_check3_eps8"),
    ("eps100", "fragments_check3_eps100"),
    ("eps1e6", "fragments_check3_eps1e6"),
    ("eps1e18", "fragments_check3_eps1e18"),
)


class Check3FragmentTable:
    """One scoring setup across the four check3 eps folders."""

    def __init__(
        self,
        frag_root: str | None = None,
        only_round: int | None = None,
        arms: tuple = ARMS,
    ):
        self.frag_root = frag_root if frag_root is not None else os.environ.get(
            "FRAG_ROOT", "."
        )
        self.only_round = int(
            only_round if only_round is not None else os.environ.get("ONLY_ROUND", "20")
        )
        self.arms = tuple(arms)

    def _score_arm(self, name: str, frag_dir: str) -> dict:
        RAW.FRAG_DIR = frag_dir
        RAW.ONLY_ROUND = self.only_round
        RAW.QA_OUT = os.environ.get("QA_OUT", f"cid0_compare_raw_{name}")
        RAW.MAX_ROUNDS = 0
        print(f"\n===== {name}  {frag_dir}  round {self.only_round} =====", flush=True)
        if not os.path.isdir(frag_dir):
            print(f"{name}: missing fragment folder {frag_dir}", flush=True)
            return {"status": "missing", "frag_dir": frag_dir, "name": name}
        try:
            result = RAW.main()
        except SystemExit as err:
            print(f"{name}: {err}", flush=True)
            return {"status": "empty_or_nan", "frag_dir": frag_dir, "name": name}
        result = dict(result or {})
        result["name"] = name
        return result

    def report(self) -> list:
        print(
            f"check3 fragment scores: ONLY_ROUND={self.only_round} "
            f"SIGN_CANON={os.environ.get('SIGN_CANON', '0')} "
            f"FRAG_ROOT={self.frag_root}",
            flush=True,
        )
        rows = []
        for name, folder in self.arms:
            frag_dir = folder if os.path.isabs(folder) else os.path.join(
                self.frag_root, folder
            )
            rows.append(self._score_arm(name, frag_dir))
        print("\ncheck3 score table", flush=True)
        print(
            f"{'arm':<10} {'status':<12} {'hit%':>7} {'ncc0':>7} {'ncc1':>7} "
            f"{'lpips':>7} {'ssim':>7}",
            flush=True,
        )
        for row in rows:
            status = row.get("status", "ok")
            if status != "ok":
                print(
                    f"{row.get('name', '?'):<10} {status:<12} "
                    f"{'empty or NaN / missing':>39}",
                    flush=True,
                )
                continue
            print(
                f"{row['name']:<10} {status:<12} "
                f"{row['client0_hit_pct']:7.1f} "
                f"{row['ncc_client0_median']:7.3f} "
                f"{row['ncc_null_median']:7.3f} "
                f"{row['lpips_median']:7.3f} "
                f"{row['ssim_median']:7.3f}",
                flush=True,
            )
        return rows


def main() -> None:
    Check3FragmentTable().report()


if __name__ == "__main__":
    main()
