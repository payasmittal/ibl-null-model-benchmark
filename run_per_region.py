"""
run_per_region.py  --  THE MAIN RUN, one brain region at a time
 
*** RUNS IN ibl_env (NOT prior_env) ***
 
    cd C:\\IBL_PROJECT
    ibl_env\\Scripts\\Activate.ps1
 
    python run_per_region.py --smoke        <- DO THIS FIRST (3 insertions)
    python run_per_region.py                <- then the real thing
 
WHAT IS DIFFERENT FROM run_benchmark.py
    run_benchmark.py pooled every good unit on a probe into ONE decode.
    This splits those units by BRAIN REGION and decodes each region
    separately, which is the unit IBL report.
 
    Regions are labelled at BERYL granularity -- IBL's own parcellation
    (308 regions, built by Steinmetz for this dataset).  Allen leaf
    labels like MOp5 and SCig fragment a probe's units across layers
    until each fragment fails the 10-unit bar.
 
    Everything else -- trial filter, spike window, decoder, alpha grid,
    the three nulls, the two fold schemes -- is IDENTICAL to
    run_benchmark.py on purpose, so the two are comparable.
 
SETTINGS THAT CHANGED, AND WHY
    N_NULL is 1000, not 100.  Last night measured one region decode at
    0.062 s, so 1000 draws costs ~2.5 h on 7 workers.  1000 matches the
    companion paper's own draw count, and it drops the smallest
    reportable p-value from 0.0099 to 0.000999 -- which we need, because
    per-region means many tests and therefore multiple-comparison
    correction.
 
CORRECTED 11 NOVEMBER -- READ THIS
    The first version generated pseudosession surrogates at the FILTERED
    trial count.  That gave them blocks ~1.45x longer than the real
    filtered sequence (measured: 47 against 32.5).  Longer blocks are
    more autocorrelated, so they gain MORE from interleaved folds, and
    that is very likely what produced the apparent pseudosession power
    loss in the first run.
 
    IBL generate at FULL session length and then apply the same trial
    mask to real and surrogate alike.  This version does that.
 
    It also now RECORDS the surrogates' own median block length beside
    the real one (surromb_* columns), so the match can be checked from
    the output instead of taken on trust.
 
    *** The first run's pseudosession numbers should not be used. ***
 
RESUMABLE
    Saves after every insertion.  Re-running skips finished ones.
    This version writes to a DIFFERENT file, so the old results survive
    for comparison.
 
OUTPUT
    E:/IBL_PROJECT/exports/perregion/results_region_v2.csv
        one row per REGION-SESSION, with 6 p-values each
        (3 null methods x 2 fold schemes)
"""
 
import argparse
import sys
import traceback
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
# SETTINGS  -- identical to run_benchmark.py except N_NULL and N_JOBS
# ======================================================================
N_NULL = 1000
SEED = 20261015
MIN_UNITS = 10
MIN_TRIALS = 150
WIN = (-0.6, -0.1)
MIN_RT = 0.08
ALPHAS = np.logspace(-2, 5, 20)
N_JOBS = 7
CHUNK = 125                 # null draws per parallel task
 
NULL_NAMES = ("naive_permutation", "circular_shift", "pseudosession")
SCHEMES = ((False, "contiguous"), (True, "shuffled"))
 
OUT = Path("E:/IBL_PROJECT/exports/perregion")
LOGS = Path("E:/IBL_PROJECT/logs")
OUT.mkdir(parents=True, exist_ok=True)
 
LIST_CSV = LOGS / "benchmark_insertion_list.csv"
RESULTS_CSV = OUT / "results_region_v2.csv"
 
 
def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
 
 
# ======================================================================
# DECODER  -- byte-identical to run_benchmark.py
# ======================================================================
def decode_score(X, y, shuffle_folds):
    cv = KFold(n_splits=5, shuffle=shuffle_folds,
               random_state=42 if shuffle_folds else None)
    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    return r2_score(y, cross_val_predict(mdl, X, y, cv=cv))
 
 
def _score_chunk(X, ys, shuffle_folds):
    """One parallel task: decode a chunk of fake label vectors."""
    return [decode_score(X, y, shuffle_folds) for y in ys]
 
 
def degenerate_folds(y, shuffle_folds):
    """How many of the 5 folds are unusable because the training set (or
    the test set) contains only ONE value of the target.
 
    With contiguous folds and only 5-7 blocks in a session, a fold can
    easily swallow a whole block, so the model never sees 0.2 while
    training and then predicts it catastrophically -- that is where a
    large negative R2 comes from.  It does NOT bias the p-value, because
    surrogates run through the identical folds, but it has to be
    reportable rather than mysterious.
    """
    cv = KFold(n_splits=5, shuffle=shuffle_folds,
               random_state=42 if shuffle_folds else None)
    bad = 0
    for tr, te in cv.split(np.arange(len(y))):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            bad += 1
    return bad
 
 
# ======================================================================
# NULLS  -- same three generators as run_benchmark.py.
# Generated ONCE per insertion and reused across its regions, so every
# region in a session is judged against the same surrogate sequences.
# ======================================================================
def build_null_bank(y, block_lengths, n_draws, keep):
    """{null_name: list of n_draws fake label vectors}
 
    keep : the boolean trial mask used on the REAL data, length = the FULL
           session.  keep.sum() == len(y).
 
    CORRECTION (11 Nov).  The previous version generated pseudosession
    surrogates at the FILTERED trial count, which gave them blocks about
    1.45x longer than the real filtered sequence -- measured median 47
    against 32.5.  Longer blocks are more autocorrelated and therefore
    gain more from interleaved folds, which is very likely why the
    surrogates out-gained the real labels.
 
    IBL generate at FULL session length and then apply the same trial
    mask to real and surrogate alike, so both get chopped identically.
    That is what this now does.
 
    Naive permutation and circular shift are unchanged: both act on the
    real filtered sequence by construction, so neither has this problem.
    Circular shift in particular is the control that proves the point --
    its blocks match the real ones exactly, and its gain matched the real
    labels' gain almost perfectly (+0.166 vs +0.168, p = 0.773).
    """
    bank = {}
    n_full = len(keep)
 
    for nidx, name in enumerate(NULL_NAMES):
        draws = []
        for d in range(n_draws):
            rng = np.random.default_rng([SEED, nidx, d])
 
            if name == "naive_permutation":
                draws.append(rng.permutation(y))
 
            elif name == "circular_shift":
                lo = max(2, int(np.median(block_lengths)))
                if len(y) - lo <= lo:
                    shift = rng.integers(1, len(y))
                else:
                    shift = rng.integers(lo, len(y) - lo)
                draws.append(np.roll(y, shift))
 
            else:  # pseudosession -- generate at FULL length, then mask
                seq = []
                side = rng.choice([0.2, 0.8])
                while len(seq) < n_full:
                    while True:
                        v = 20 + rng.exponential(60.0)
                        if v <= 100:
                            break
                    seq.extend([side] * int(v))
                    side = 0.8 if side == 0.2 else 0.2
                full = np.array(seq[:n_full], dtype=float)
                draws.append(full[keep])
 
        bank[name] = draws
    return bank
 
 
# ======================================================================
# DATA LOADING  -- lifted from run_benchmark.py unchanged
# ======================================================================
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
 
 
JUNK = {"void", "root", "", "nan", "None"}
 
 
def beryl_regions(one, eid, probe, good, br):
    """Beryl acronym per good unit.
 
    Primary route goes through the atlas IDs, which carry the unit's
    position in the Allen hierarchy, so the official remap can collapse
    layers properly.  Falls back to the acronym file if the channel
    files are missing.  Returns (acronyms, route_used).
    """
    col = f"alf/{probe}/pykilosort"
 
    try:
        ch = np.asarray(one.load_dataset(eid, f"{col}/clusters.channels.npy"))[good]
        ids = np.asarray(one.load_dataset(
            eid, f"{col}/channels.brainLocationIds_ccf_2017.npy"))
        acr = np.asarray(br.id2acronym(ids[ch], mapping="Beryl")).astype(str)
        return acr, "ids"
    except Exception:
        pass
 
    acr = np.asarray(one.load_dataset(
        eid, f"{col}/clusters.brainLocationAcronyms_ccf_2017.npy")
    ).astype(str)[good]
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
    """Returns (X over all good units, y, region acronym per unit, route)."""
    trials = load_trials(one, eid)
    stim = column(trials, "stimOn_times", one, eid)
    choice = column(trials, "choice", one, eid)
    pleft = column(trials, "probabilityLeft", one, eid)
    firstmove = column(trials, "firstMovement_times", one, eid, required=False)
 
    if len(stim) < MIN_TRIALS:
        raise ValueError(f"only {len(stim)} trials")
 
    rt = firstmove - stim
    keep = (np.isfinite(stim) & (choice != 0) & np.isfinite(rt)
            & (rt >= MIN_RT) & (pleft != 0.5))
    if keep.sum() < MIN_TRIALS:
        raise ValueError(f"only {int(keep.sum())} trials after filtering")
 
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
    y = pleft[keep]
    if len(np.unique(y)) < 2:
        raise ValueError("target has only one unique value")
    keep_mask = keep.copy()
 
    overlap = max(0.0, min(st[-1], stim_k.max()) - max(st[0], stim_k.min()))
    span = stim_k.max() - stim_k.min()
    if not np.isfinite(overlap) or not np.isfinite(span) or span <= 0:
        raise ValueError("clock check: non-finite spans")
    if overlap / span < 0.8:
        raise ValueError(f"clock misaligned: overlap {overlap / span:.2f}")
 
    lookup = np.full(int(sc.max()) + 2, -1, dtype=np.int64)
    lookup[good] = np.arange(len(good))
    i0 = np.searchsorted(st, stim_k + WIN[0], side="left")
    i1 = np.searchsorted(st, stim_k + WIN[1], side="right")
 
    X = np.zeros((len(stim_k), len(good)), dtype=np.float64)
    for t in range(len(stim_k)):
        if i1[t] <= i0[t]:
            continue
        cl = sc[i0[t]:i1[t]]
        cl = cl[cl < len(lookup)]
        cols = lookup[cl]
        cols = cols[cols >= 0]
        if cols.size:
            np.add.at(X[t], cols, 1.0)
 
    return X, y, acr, route, keep_mask
 
 
# ======================================================================
# ONE INSERTION -> several region rows
# ======================================================================
def median_block(v):
    c = np.flatnonzero(np.diff(v) != 0) + 1
    return float(np.median(np.diff(np.concatenate(([0], c, [len(v)])))))
 
 
def analyse_insertion(X, y, acr, pid, eid, probe, route, n_draws, pool, keep):
    changes = np.flatnonzero(np.diff(y) != 0) + 1
    block_lengths = np.diff(np.concatenate(([0], changes, [len(y)])))
    bank = build_null_bank(y, block_lengths, n_draws, keep)
 
    # Record what the surrogates' block structure ACTUALLY looks like next
    # to the real one, so the match is measured rather than assumed.
    surro_mb = {nn: float(np.median([median_block(d) for d in bank[nn][:200]]))
                for nn in NULL_NAMES}
 
    vals, counts = np.unique(acr, return_counts=True)
    usable = [v for v, c in zip(vals, counts)
              if c >= MIN_UNITS and v not in JUNK]
 
    rows = []
    for region in usable:
        mask = (acr == region)
        Xr = X[:, mask]
 
        out = {"pid": pid, "eid": eid, "probe": probe, "region": region,
               "region_route": route, "n_units": int(mask.sum()),
               "n_trials": int(len(y)), "n_blocks": int(len(block_lengths)),
               "median_block": int(np.median(block_lengths)),
               "n_draws": int(n_draws),
               "surromb_naive": surro_mb["naive_permutation"],
               "surromb_shift": surro_mb["circular_shift"],
               "surromb_pseudo": surro_mb["pseudosession"],
               "n_trials_full": int(len(keep))}
 
        real = {}
        for shuf, label in SCHEMES:
            real[label] = decode_score(Xr, y, shuf)
            out[f"r2_{label}"] = real[label]
            out[f"badfolds_{label}"] = degenerate_folds(y, shuf)
 
        for nname in NULL_NAMES:
            draws = bank[nname]
            for shuf, label in SCHEMES:
                chunks = [draws[i:i + CHUNK]
                          for i in range(0, len(draws), CHUNK)]
                scores = pool(delayed(_score_chunk)(Xr, c, shuf)
                              for c in chunks)
                dist = np.array([s for sub in scores for s in sub])
                p = (1 + int((dist >= real[label]).sum())) / (1 + len(dist))
                out[f"p_{nname}_{label}"] = p
                out[f"nullmean_{nname}_{label}"] = float(dist.mean())
 
        rows.append(out)
        log(f"    {region:10s} {int(mask.sum()):3d} units  "
            f"r2 cont {real['contiguous']:+.3f}  shuf {real['shuffled']:+.3f}  "
            f"pseudo p {out['p_pseudosession_contiguous']:.4f} / "
            f"{out['p_pseudosession_shuffled']:.4f}")
    return rows
 
 
# ======================================================================
# MAIN
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="3 insertions, 50 draws -- a sanity check, not a result")
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    args = ap.parse_args()
 
    n_draws = args.draws or (50 if args.smoke else N_NULL)
    results_csv = (OUT / "results_region_SMOKE.csv") if args.smoke else RESULTS_CSV
 
    from one.api import ONE
    from iblatlas.regions import BrainRegions
    one = ONE(base_url="https://openalyx.internationalbrainlab.org",
              password="international", silent=True)
    br = BrainRegions()
 
    if not LIST_CSV.exists():
        raise SystemExit(f"cannot find {LIST_CSV}")
    inserts = pd.read_csv(LIST_CSV)
    if args.smoke:
        inserts = inserts.head(3)
 
    done = set()
    if results_csv.exists():
        prev = pd.read_csv(results_csv)
        done = set(prev.pid.astype(str))
        log(f"resuming -- {len(done)} insertions already finished")
 
    log(f"{len(inserts)} insertions, {n_draws} draws, {args.jobs} workers")
    log(f"writing to {results_csv}")
 
    all_rows, failures = [], []
    with Parallel(n_jobs=args.jobs, backend="loky", verbose=0) as pool:
        for i, rec in enumerate(inserts.itertuples(index=False), 1):
            d = dict(rec._asdict())
            pid = str(list(d.values())[0])
            eid = d.get("eid") or d.get("session")
            probe = d.get("probe") or d.get("probe_name") or d.get("pname")
 
            if pid in done:
                continue
            if eid is None or probe is None:
                failures.append((pid, "list csv lacks eid/probe"))
                continue
 
            t0 = datetime.now()
            log(f"[{i}/{len(inserts)}] {pid[:8]} ...")
            try:
                X, y, acr, route, keep = build_matrix(one, eid, probe, br)
                rows = analyse_insertion(X, y, acr, pid, eid, probe,
                                         route, n_draws, pool, keep)
                if not rows:
                    failures.append((pid, f"no region reached {MIN_UNITS} units"))
                    log(f"    no usable region")
                else:
                    all_rows.extend(rows)
                    pd.DataFrame(all_rows).to_csv(
                        results_csv,
                        mode="a" if results_csv.exists() and done else "w",
                        header=not (results_csv.exists() and done),
                        index=False)
                    done.add(pid)
                    all_rows = []
                log(f"    done in {(datetime.now() - t0).seconds}s")
            except Exception as e:
                failures.append((pid, f"{type(e).__name__}: {e}"))
                log(f"    SKIPPED {type(e).__name__}: {e}")
 
    log("=" * 60)
    if results_csv.exists():
        final = pd.read_csv(results_csv)
        log(f"{len(final)} region-sessions written, "
            f"{final.pid.nunique()} insertions, "
            f"{final.region.nunique()} distinct regions")
        for nn in NULL_NAMES:
            c = (final[f"p_{nn}_contiguous"] <= 0.05).sum()
            s = (final[f"p_{nn}_shuffled"] <= 0.05).sum()
            log(f"  {nn:20s} contiguous {c:4d}/{len(final)}   "
                f"shuffled {s:4d}/{len(final)}")
        if "region_route" in final.columns:
            log(f"  region labels via: {final.region_route.value_counts().to_dict()}")
    log(f"failures: {len(failures)}")
    for pid, why in failures[:5]:
        log(f"  {pid[:8]}: {why}")
 
 
if __name__ == "__main__":
    main()
 