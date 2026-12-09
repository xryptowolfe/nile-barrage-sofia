"""Write colab/nile_sofia_t4_selfcontained.ipynb: the repository code embedded as a base64 tarball, so the
notebook runs on a fresh Colab T4 without cloning or uploading (terrain comes from public AWS open data).
Each cell prints a compact @@TAG@@{json}@@END@@ summary that can be copied back into results/gpu/."""
import base64
import io
import json
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLUDE = ["sofia_nile", "scripts", "configs", "data/ground_truth", "results/siting", "pyproject.toml"]


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in INCLUDE:
            tf.add(os.path.join(ROOT, p), arcname=p,
                   filter=lambda ti: None if ("__pycache__" in ti.name or ("/generated/" in ti.name and ti.name.endswith(".py"))) else ti)
    return base64.b64encode(buf.getvalue()).decode()


def main(vv_only=False, diag=False, mixed=False):
    cells = []
    md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip().splitlines(True)})
    code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                   "source": t.strip().splitlines(True)})
    md("# sofia-nile on a T4 (self-contained)\nRuntime → T4 GPU, then Run all. Code is embedded; terrain is fetched from AWS open data.")
    code(f'''import base64, io, tarfile, os, subprocess, sys, json, time
os.makedirs("/content/nile", exist_ok=True); os.chdir("/content/nile")
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{bundle()}")), mode="r:gz").extractall(".")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "warp-lang", "rasterio", "scikit-image"], check=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
from sofia_nile import blind
print("seal ok:", blind.verify_seal("results/siting/predictions.json", "results/siting/SEAL.json")["sha256"][:16])''')
    steps = [
        ("VV64", '[sys.executable, "scripts/run_vv.py", "--level", "full", "--precision", "f64", "--out", "results/gpu"]',
         "results/gpu/vv_report_gpu_full_f64.json"),
        ("VV", '[sys.executable, "scripts/run_vv.py", "--level", "full", "--out", "results/gpu"]', "results/gpu/vv_report_gpu_full.json"),
        ("DATA", None, None),
        ("GCI", '[sys.executable, "scripts/run_nile_reach.py", "gci", "--grids", "106.1,106.1;75,75;53,53", "--out", "results/gpu/gci_assiut_fine.json"]',
         "results/gpu/gci_assiut_fine.json"),
        ("STEADY", '[sys.executable, "scripts/run_nile_reach.py", "steady", "--ds", "75", "--dn", "75", "--hours", "288", "--snap-hours", "24", "--command", "--out", "results/gpu/steady_75.json"]',
         "results/gpu/steady_75.json"),
    ]
    if vv_only:
        steps = steps[:2]
    if diag:  # mixed-precision fix: gates + 150 m whole river to the outlet, with the float64 reference
        # (step 1-2 cells, 75 m f32/f64 and 150 m f32, ran 2026-12-08/09; see results/diag/README.md)
        D = '[sys.executable, "scripts/diag_mass_front.py", '
        steps = [("VVMIX", '[sys.executable, "scripts/run_vv.py", "--level", "full", "--precision", "mixed", "--out", "results/gpu"]',
                  "results/gpu/vv_report_gpu_full_mixed.json"),
                 ("DATA", None, None),
                 ("DIAG150MIX", D + '"--ds", "150", "--dn", "150", "--precision", "mixed", "--hours", "900", "--snap-hours", "24", "--stop-balance", "0.01", "--max-wall-s", "3600", "--out", "results/gpu/diag_150_mixed.json"]', "results/gpu/diag_150_mixed.json"),
                 ("DIAG150F64", D + '"--ds", "150", "--dn", "150", "--precision", "f64", "--hours", "900", "--snap-hours", "24", "--stop-balance", "0.01", "--max-wall-s", "5400", "--out", "results/gpu/diag_150_f64.json"]', "results/gpu/diag_150_f64.json")]
    if mixed:  # production precision since 2026-12-09: GCI rerun, 150 m 5-scenario donor, warm-started 75 m
        R = '[sys.executable, "scripts/run_nile_reach.py", '
        steps = [("DATA", None, None),
                 ("GCIMIX", R + '"gci", "--grids", "106.1,106.1;75,75;53,53", "--out", "results/gpu/gci_assiut_mixed.json"]',
                  "results/gpu/gci_assiut_mixed.json"),
                 ("DONOR150", R + '"steady", "--ds", "150", "--dn", "150", "--hours", "1600", "--snap-hours", "24", "--stop-balance", "0.01", "--max-wall-s", "4800", "--out", "results/gpu/steady_150_mixed.json"]',
                  "results/gpu/steady_150_mixed.json"),
                 ("STEADY75", R + '"steady", "--ds", "75", "--dn", "75", "--warm-from", "results/gpu/steady_150_mixed_state.npz", "--hours", "720", "--snap-hours", "12", "--stop-balance", "0.01", "--max-wall-s", "7800", "--command", "--out", "results/gpu/steady_75_mixed.json"]',
                  "results/gpu/steady_75_mixed.json")]
    for tag, cmd, out in steps:
        if tag == "DATA":
            grids = "150,150" if diag else "106.1,106.1;75,75;53,53;150,150" if mixed else "106.1,106.1;75,75;53,53"
            code(f'''GRIDS = "{grids}"
for c in (["bash", "scripts/fetch_dem90.sh", "data_cache/dem90"], [sys.executable, "scripts/build_corridor.py"],
          [sys.executable, "scripts/run_nile_reach.py", "strip", "--grids", GRIDS]):
    r = subprocess.run(c, capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-800:])''')
            continue
        code(f'''t0 = time.time()
r = subprocess.run({cmd}, capture_output=True, text=True)
print("\\n".join(l for l in r.stdout.splitlines() if not l.startswith("Module"))[-5000:], r.stderr[-1500:])
def slim(o):
    if isinstance(o, dict): return {{k: slim(v) for k, v in o.items() if k not in ("profile", "section", "source_terms", "s_km", "level_2d", "level_1d", "discharge", "zlw", "zfp", "thalweg")}}
    if isinstance(o, list): return [slim(v) for v in o]
    return o
print("@@{tag}@@" + json.dumps(slim(json.load(open("{out}"))), default=float) + "@@END@@")
print("wall", round(time.time() - t0), "s")''')
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    if mixed:   # decimated level / discharge profiles of the 75 m run (the summary above drops them)
        code('''d = json.load(open("results/gpu/steady_75_mixed.json")); k = 4
prof = {"s_km": d["s_km"][::k], "zlw": d["zlw"][::k], "thalweg": d["thalweg"][::k],
        "scenarios": {n: {f: r[f][::k] for f in ("level_2d", "level_1d", "discharge")} for n, r in d["scenarios"].items()}}
print("@@PROF75@@" + json.dumps(prof) + "@@END@@")''')
    p = os.path.join(ROOT, "colab", "nile_sofia_mixed.ipynb" if mixed else "nile_sofia_diag.ipynb" if diag else "nile_sofia_vv_only.ipynb" if vv_only else "nile_sofia_t4_selfcontained.ipynb")
    json.dump(nb, open(p, "w"))
    print(p, os.path.getsize(p))


if __name__ == "__main__":
    main(vv_only="--vv-only" in sys.argv, diag="--diag" in sys.argv, mixed="--mixed" in sys.argv)
