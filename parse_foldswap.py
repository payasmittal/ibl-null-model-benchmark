"""
parse_foldswap.py  --  read IBL's own pipeline output, both fold schemes
 
*** RUNS IN prior_env (or ibl_env -- it only needs numpy/pandas/scipy) ***
 
    cd C:\\IBL_PROJECT
    prior_env\\Scripts\\Activate.ps1
    python parse_foldswap.py
 
Takes seconds. Reads only; changes nothing.
 
WHAT IT DOES
    run_foldswap.py ran IBL's published pipeline twice over the same 12
    sessions, changing one configuration line: shuffle True (interleaved
    folds) then False (time-respecting).  Their code wrote one .pkl per
    region per session per condition.
 
    This reads those files and computes, per region, the same statistic
    we compute ourselves: the real score against its own surrogate
    distribution.
 
WHERE THE NUMBERS COME FROM (traced in their source, commit 380e7e6)
    Each .pkl is a dict:
        region      list of Beryl acronyms
        N_units     units that went into the decode
        fit         list of per-fit dicts
    and each fit dict carries:
        pseudo_id           -1 for the real session, 1..N for surrogates
        scores_test_full    pooled out-of-fold R2 (fit_data.py line 903)
        Rsquared_test_full  same thing via r2_score (line 906)
        scores_test         per-fold scores (line 905)
 
    So their "scores_test_full" is the same quantity as our r2 columns:
    r2_score on out-of-fold predictions pooled across folds.
 
WHY THIS RUN MATTERS
    Every other number in this project came from OUR decoder.  A reviewer
    will ask whether the effect is an artefact of our implementation.
    This is the same effect measured inside their published code, with
    one config line changed and nothing else.
 
OUTPUT
    E:/IBL_PROJECT/exports/foldswap/foldswap_regions.csv
    plus a SUMMARY BLOCK to paste back.
"""
 
import pickle
from pathlib import Path
 
import numpy as np
import pandas as pd
 
ROOT = Path("E:/IBL_PROJECT/exports/foldswap")
CONDITIONS = {"shuffled": "interleaved", "contiguous": "time-respecting"}
ALPHA = 0.05
OUT_CSV = ROOT / "foldswap_regions.csv"
 
 
def score_of(fit):
    """Their pooled out-of-fold R2, with a fallback."""
    for key in ("scores_test_full", "Rsquared_test_full"):
        v = fit.get(key)
        if v is not None and np.isfinite(v):
            return float(v)
    per_fold = fit.get("scores_test")
    if per_fold:
        return float(np.mean(per_fold))
    return np.nan
 
 
def read_pkl(path):
    with open(path, "rb") as fh:
        d = pickle.load(fh)
 
    region = d.get("region")
    if isinstance(region, (list, tuple, np.ndarray)):
        region = "_".join(str(r) for r in region)
    region = str(region)
 
    fits = d.get("fit") or []
    real, null = [], []
    for f in fits:
        if not isinstance(f, dict):
            continue
        s = score_of(f)
        if not np.isfinite(s):
            continue
        (real if f.get("pseudo_id", -1) == -1 else null).append(s)
 
    if not real or not null:
        return None
 
    real_score = float(np.mean(real))
    null = np.asarray(null, dtype=float)
    p = (1 + int((null >= real_score).sum())) / (1 + len(null))
 
    nu = d.get("N_units")
    if isinstance(nu, (list, tuple, np.ndarray)):
        nu = int(np.sum(nu))
 
    return {
        "eid": str(d.get("eid")),
        "subject": str(d.get("subject")),
        "probe": str(d.get("probe")),
        "region": region,
        "n_units": nu,
        "r2": real_score,
        "nullmean": float(null.mean()),
        "n_null": int(len(null)),
        "p": p,
        "file": path.name,
    }
 
 
def main():
    rows, unreadable = [], []
    for folder, label in CONDITIONS.items():
        base = ROOT / folder
        if not base.exists():
            raise SystemExit(f"missing {base} -- has that condition run?")
        files = sorted(base.rglob("*.pkl"))
        print(f"{folder:12s}: {len(files)} pkl files")
        for f in files:
            try:
                r = read_pkl(f)
            except Exception as e:
                unreadable.append((f.name, f"{type(e).__name__}: {e}"))
                continue
            if r is None:
                unreadable.append((f.name, "no real or no surrogate fits"))
                continue
            r["condition"] = folder
            r["scheme"] = label
            rows.append(r)
 
    if not rows:
        raise SystemExit("nothing readable -- send me the error list above")
 
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
 
    # pair the two conditions on the same region-session
    key = ["eid", "probe", "region"]
    a = df[df.condition == "contiguous"].set_index(key)
    b = df[df.condition == "shuffled"].set_index(key)
    both = a.join(b, lsuffix="_cont", rsuffix="_shuf", how="inner")
 
    print()
    print("=" * 64)
    print("SUMMARY BLOCK -- COPY EVERYTHING BELOW THIS LINE AND SEND IT")
    print("=" * 64)
    print("IBL's OWN PIPELINE, one config line changed (shuffle True/False)")
    print(f"surrogates per region : {int(df.n_null.median())}  "
          f"(smallest reportable p = {1/(1+df.n_null.median()):.4f})")
    print()
    for folder, label in CONDITIONS.items():
        sub = df[df.condition == folder]
        k = int((sub.p <= ALPHA).sum())
        print(f"  {label:16s} {len(sub):3d} region-sessions, "
              f"{k:3d} significant ({100*k/max(len(sub),1):.1f}%)")
    print()
    print(f"paired on the same region-session: n = {len(both)}")
    if len(both):
        c = both.p_cont <= ALPHA
        s = both.p_shuf <= ALPHA
        print(f"  significant with time-respecting folds : {int(c.sum())}")
        print(f"  significant with interleaved folds     : {int(s.sum())}")
        print(f"  both {int((c&s).sum())} | time-respecting only {int((c&~s).sum())} "
              f"| interleaved only {int((~c&s).sum())} | neither {int((~c&~s).sum())}")
        d = both.r2_shuf - both.r2_cont
        print()
        print(f"  raw R2 higher under interleaving : "
              f"{int((d>0).sum())}/{len(both)}  median change {d.median():+.4f}")
        dn = both.nullmean_shuf - both.nullmean_cont
        print(f"  their surrogates' mean gain      : {dn.median():+.4f}")
        print(f"  real labels' gain                : {d.median():+.4f}")
        print(f"  surrogates minus real            : {(dn-d).median():+.4f}")
        print("    (near zero = inflation cancels, which is our finding)")
    if unreadable:
        print()
        print(f"unreadable: {len(unreadable)}")
        for n, why in unreadable[:5]:
            print(f"  {n}: {why}")
    print("=" * 64)
    print(f"written: {OUT_CSV}")
 
 
if __name__ == "__main__":
    main()
 