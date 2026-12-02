"""
positive_control_region.py  --  CAN THE PIPELINE DETECT ANYTHING AT ALL?
 
*** RUNS IN ibl_env (NOT prior_env) ***
 
    cd C:\\IBL_PROJECT
    ibl_env\\Scripts\\Activate.ps1
    python positive_control_region.py --smoke     <- 3 insertions, ~2 min
    python positive_control_region.py             <- the real run, ~2 h
 
WHY THIS RUN EXISTS
    Our headline is partly a statement about things we did NOT detect:
    the prior shows up in only about 1 region in 10.  The obvious
    objection is that our pipeline simply cannot detect anything, and
    that every non-detection is our own failure rather than a fact about
    the brain.
 
    So we point the identical pipeline at something the brain
    demonstrably does encode -- the visual stimulus itself -- and check
    that it lights up.  If it does, then a non-detection of the prior in
    a region where the stimulus IS detected becomes meaningful evidence
    rather than a shrug.
 
    This is the lit match held under the smoke alarm.
 
WHAT CHANGES FROM run_per_region.py, AND WHAT DOES NOT
 
    CHANGED -- the window moves to AFTER the stimulus:
        main run  : -0.6 to -0.1 s  (before onset: the mouse's expectation)
        this run  :  0.0 to +0.2 s  (after onset: the stimulus itself)
 
    CHANGED -- the target is the signed stimulus contrast:
        contrastRight - contrastLeft, absent sides counted as zero.
        Negative = stimulus on the left, positive = on the right,
        magnitude = how visible it was.
 
    CHANGED -- only ONE null model, naive permutation, and that is the
        CORRECT choice here.  Contrast is drawn independently on every
        trial, so it has no block structure and no autocorrelation.
        There is nothing for a structure-preserving null to preserve.
        Using pseudosession here would be a category error -- it
        reproduces block structure that this target does not have.
 
    UNCHANGED -- and this is deliberate -- the trial filter, the unit
        filter, the Beryl region labelling, the decoder, the alpha grid,
        the fold schemes, the 1,000 draws.  Same trials, same units, same
        regions as the main run, so the two are directly comparable:
        "in region X we detected the stimulus but not the prior" is then
        an apples-to-apples statement.
 
        Note this means we keep the probabilityLeft != 0.5 filter even
        though the stimulus exists in unbiased blocks too.  We lose some
        trials; we gain exact comparability. That trade is worth it.
 
OUTPUT
    E:/IBL_PROJECT/exports/perregion/positive_control_region.csv
"""
 
import argparse
import warnings
from datetime import datetime
from pathlib import Path
 
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
 
warnings.filterwarnings("ignore")
 
# ======================================================================
N_NULL = 1000
SEED = 20261015
MIN_UNITS = 10
MIN_TRIALS = 150
WIN = (0.0, 0.2)            # <-- AFTER stimulus onset. the one real change.
MIN_RT = 0.08
ALPHAS = np.logspace(-2, 5, 20)
N_JOBS = 7
CHUNK = 125
SCHEMES = ((False, "contiguous"), (True, "shuffled"))
 
OUT = Path("E:/IBL_PROJECT/exports/perregion")
LOGS = Path("E:/IBL_PROJECT/logs")
OUT.mkdir(parents=True, exist_ok=True)
LIST_CSV = LOGS / "benchmark_insertion_list.csv"
RESULTS_CSV = OUT / "positive_control_region.csv"
JUNK = {"void", "root", "", "nan", "None"}
 
 
def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
 
 
def decode_score(X, y, shuffle_folds):
    cv = KFold(n_splits=5, shuffle=shuffle_folds,
               random_state=42 if shuffle_folds else None)
    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    return r2_score(y, cross_val_predict(mdl, X, y, cv=cv))
 
 
def _score_chunk(X, ys, shuffle_folds):
    return [decode_score(X, y, shuffle_folds) for y in ys]
 
 
def degenerate_folds(y, shuffle_folds):
    """Here a fold is unusable if its training or test set has no variance
    in the target at all (constant y), which r2_score cannot handle."""
    cv = KFold(n_splits=5, shuffle=shuffle_folds,
               random_state=42 if shuffle_folds else None)
    bad = 0
    for tr, te in cv.split(np.arange(len(y))):
        if np.std(y[tr]) == 0 or np.std(y[te]) == 0:
            bad += 1
    return bad
 
 
# ---------------- loading, identical to run_per_region.py -------------
def load_trials(one, eid):
    attempts = []
    for ds in ("alf/_ibl_trials.table.pqt", "alf/_ibl_trials.table.npy"):
        try:
            df = one.load_dataset(eid, ds)
            if isinstance(df, pd.DataFrame) and len(df):
                return df
            attempts.append(f"{ds}: not a table")
        except Exception as e:
            attempts.append(f"{ds}: {type(e).__name__}")
    for kw in ({"collection": "alf"}, {}):
        try:
            obj = one.load_object(eid, "trials", **kw)
            cols = {k: np.asarray(v) for k, v in dict(obj).items()
                    if np.asarray(v).ndim == 1}
            if cols:
                n = min(len(v) for v in cols.values())
                df = pd.DataFrame({k: v[:n] for k, v in cols.items()})
                if len(df):
                    return df
            attempts.append(f"load_object{kw}: empty")
        except Exception as e:
            attempts.append(f"load_object{kw}: {type(e).__name__}")
    raise ValueError("no trials: " + " | ".join(attempts[:4]))
 
 
def column(df, name, one=None, eid=None, required=True):
    if name in df.columns:
        return np.asarray(df[name], dtype=float)
    if one is not None and eid is not None:
        try:
            v = np.asarray(one.load_dataset(
                eid, f"alf/_ibl_trials.{name}.npy"), dtype=float)
            if len(v) >= len(df):
                return v[:len(df)]
        except Exception:
            pass
    if required:
        raise ValueError(f"trials has no '{name}' column")
    return np.full(len(df), np.nan)
 
 
def beryl_regions(one, eid, probe, good, br):
    col = f"alf/{probe}/pykilosort"
    try:
        ch = np.asarray(one.load_dataset(eid, f"{col}/clusters.channels.npy"))[good]
        ids = np.asarray(one.load_dataset(
            eid, f"{col}/channels.brainLocationIds_ccf_2017.npy"))
        return np.asarray(br.id2acronym(ids[ch], mapping="Beryl")).astype(str), "ids"
    except Exception:
        pass
    acr = np.asarray(one.load_dataset(
        eid, f"{col}/clusters.brainLocationAcronyms_ccf_2017.npy")).astype(str)[good]
    out = []
    for a in acr:
        try:
            m = np.atleast_1d(np.asarray(
                br.acronym2acronym(a, mapping="Beryl"))).astype(str)
            m = [x for x in m if x not in JUNK]
            out.append(m[0] if m else "void")
        except Exception:
            out.append("void")
    return np.array(out), "acronyms"
 
 
def build_matrix(one, eid, probe, br):
    trials = load_trials(one, eid)
    stim = column(trials, "stimOn_times", one, eid)
    choice = column(trials, "choice", one, eid)
    pleft = column(trials, "probabilityLeft", one, eid)
    firstmove = column(trials, "firstMovement_times", one, eid, required=False)
    cl = column(trials, "contrastLeft", one, eid, required=False)
    cr = column(trials, "contrastRight", one, eid, required=False)
 
    rt = firstmove - stim
    keep = (np.isfinite(stim) & (choice != 0) & np.isfinite(rt)
            & (rt >= MIN_RT) & (pleft != 0.5))
    if keep.sum() < MIN_TRIALS:
        raise ValueError(f"only {int(keep.sum())} trials after filtering")
 
    # THE TARGET: signed contrast. negative = left, positive = right.
    signed = np.nan_to_num(cr) - np.nan_to_num(cl)
    y = signed[keep]
    if np.std(y) == 0:
        raise ValueError("signed contrast has no variance")
 
    col = f"alf/{probe}/pykilosort"
    metrics = one.load_dataset(eid, f"{col}/clusters.metrics.pqt")
    if "label" not in metrics.columns:
        raise ValueError("clusters.metrics.pqt has no 'label' column")
    good = np.flatnonzero(np.asarray(metrics["label"]) == 1)
    if len(good) < MIN_UNITS:
        raise ValueError(f"only {len(good)} good units")
 
    acr, route = beryl_regions(one, eid, probe, good, br)
 
    st = np.asarray(one.load_dataset(eid, f"{col}/spikes.times.npy"))
    sc = np.asarray(one.load_dataset(eid, f"{col}/spikes.clusters.npy"))
    if st.size == 0:
        raise ValueError("spike times array is empty")
 
    stim_k = stim[keep]
    lookup = np.full(int(sc.max()) + 2, -1, dtype=np.int64)
    lookup[good] = np.arange(len(good))
    i0 = np.searchsorted(st, stim_k + WIN[0], side="left")
    i1 = np.searchsorted(st, stim_k + WIN[1], side="right")
 
    X = np.zeros((len(stim_k), len(good)), dtype=np.float64)
    for t in range(len(stim_k)):
        if i1[t] <= i0[t]:
            continue
        c = sc[i0[t]:i1[t]]
        c = c[c < len(lookup)]
        cols = lookup[c]
        cols = cols[cols >= 0]
        if cols.size:
            np.add.at(X[t], cols, 1.0)
 
    return X, y, acr, route
 
 
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    args = ap.parse_args()
 
    n_draws = args.draws or (50 if args.smoke else N_NULL)
    results_csv = (OUT / "positive_control_SMOKE.csv") if args.smoke else RESULTS_CSV
 
    from one.api import ONE
    from iblatlas.regions import BrainRegions
    one = ONE(base_url="https://openalyx.internationalbrainlab.org",
              password="international", silent=True)
    br = BrainRegions()
 
    inserts = pd.read_csv(LIST_CSV)
    if args.smoke:
        inserts = inserts.head(3)
 
    done = set()
    if results_csv.exists():
        done = set(pd.read_csv(results_csv).pid.astype(str))
        log(f"resuming -- {len(done)} insertions already finished")
 
    log(f"POSITIVE CONTROL: window {WIN}, target = signed contrast")
    log(f"{len(inserts)} insertions, {n_draws} draws, {args.jobs} workers")
 
    all_rows, failures = [], []
    with Parallel(n_jobs=args.jobs, backend="loky") as pool:
        for i, rec in enumerate(inserts.itertuples(index=False), 1):
            d = dict(rec._asdict())
            pid = str(list(d.values())[0])
            eid = d.get("eid") or d.get("session")
            probe = d.get("probe") or d.get("probe_name") or d.get("pname")
            if pid in done or eid is None or probe is None:
                continue
 
            t0 = datetime.now()
            log(f"[{i}/{len(inserts)}] {pid[:8]} ...")
            try:
                X, y, acr, route = build_matrix(one, eid, probe, br)
                rng = np.random.default_rng(SEED)
                bank = [rng.permutation(y) for _ in range(n_draws)]
 
                vals, counts = np.unique(acr, return_counts=True)
                usable = [v for v, c in zip(vals, counts)
                          if c >= MIN_UNITS and v not in JUNK]
                rows = []
                for region in usable:
                    mask = (acr == region)
                    Xr = X[:, mask]
                    out = {"pid": pid, "eid": eid, "probe": probe,
                           "region": region, "region_route": route,
                           "n_units": int(mask.sum()), "n_trials": int(len(y)),
                           "n_draws": int(n_draws)}
                    for shuf, label in SCHEMES:
                        real = decode_score(Xr, y, shuf)
                        chunks = [bank[k:k + CHUNK]
                                  for k in range(0, len(bank), CHUNK)]
                        scores = pool(delayed(_score_chunk)(Xr, c, shuf)
                                      for c in chunks)
                        dist = np.array([s for sub in scores for s in sub])
                        out[f"r2_{label}"] = real
                        out[f"p_{label}"] = (1 + int((dist >= real).sum())) / (1 + len(dist))
                        out[f"nullmean_{label}"] = float(dist.mean())
                        out[f"badfolds_{label}"] = degenerate_folds(y, shuf)
                    rows.append(out)
                    log(f"    {region:10s} {int(mask.sum()):3d} units  "
                        f"r2 cont {out['r2_contiguous']:+.3f} / shuf {out['r2_shuffled']:+.3f}  "
                        f"p {out['p_contiguous']:.4f} / {out['p_shuffled']:.4f}")
 
                if not rows:
                    failures.append((pid, f"no region reached {MIN_UNITS} units"))
                else:
                    all_rows.extend(rows)
                    pd.DataFrame(all_rows).to_csv(
                        results_csv,
                        mode="a" if results_csv.exists() and done else "w",
                        header=not (results_csv.exists() and done), index=False)
                    done.add(pid)
                    all_rows = []
                log(f"    done in {(datetime.now()-t0).seconds}s")
            except Exception as e:
                failures.append((pid, f"{type(e).__name__}: {e}"))
                log(f"    SKIPPED {type(e).__name__}: {e}")
 
    log("=" * 60)
    if results_csv.exists():
        f = pd.read_csv(results_csv)
        print("")
        print("=" * 62)
        print("SUMMARY BLOCK -- COPY EVERYTHING BELOW THIS LINE AND SEND IT")
        print("=" * 62)
        print(f"POSITIVE CONTROL, window {WIN}, target = signed contrast")
        print(f"region-sessions : {len(f)}   insertions : {f.pid.nunique()}   "
              f"regions : {f.region.nunique()}")
        for label in ("contiguous", "shuffled"):
            k = int((f[f'p_{label}'] <= 0.05).sum())
            print(f"  {label:11s} detected {k:4d}/{len(f)} ({100*k/len(f):5.1f}%)  "
                  f"median r2 {f['r2_'+label].median():+.3f}")
        print(f"detected under BOTH schemes : "
              f"{int(((f.p_contiguous<=0.05)&(f.p_shuffled<=0.05)).sum())}/{len(f)}")
        print(f"failures: {len(failures)}")
        for pid, why in failures[:5]:
            print(f"  {pid[:8]}: {why}")
        print("=" * 62)
 
 
if __name__ == "__main__":
    main()
 