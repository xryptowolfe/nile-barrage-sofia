"""Run the Sofia-style V&V gate suite and write results/vv/vv_report_<device>_<level>.json."""
import argparse
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="quick", choices=["quick", "full"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vv"))
    ap.add_argument("--precision", default="mixed", choices=["f32", "mixed", "f64"],
                    help="mixed = production; f64 verifies the same generated kernels below the float32 round-off floor")
    a = ap.parse_args()
    import warp as wp
    wp.config.quiet = True
    wp.init()
    from sofia_nile import solver, verify
    solver.DEFAULT_PRECISION = a.precision
    t0 = time.time()
    rep = verify.run_all(a.level)
    rep["precision"] = a.precision
    rep["total_wall_s"] = round(time.time() - t0, 1)
    rep["platform"] = {"python": platform.python_version(), "warp": wp.__version__, "machine": platform.machine(),
                       "gpu": (wp.get_device("cuda:0").name if wp.is_cuda_available() else None)}
    dev = "gpu" if wp.is_cuda_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"vv_report_{dev}_{a.level}{'' if a.precision == 'f32' else '_' + a.precision}.json")
    with open(p, "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    bad = [k for k, g in rep["gates"].items() if g["status"] == "FAIL"]
    print("wrote", p, "| FAIL:", bad or "none")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
