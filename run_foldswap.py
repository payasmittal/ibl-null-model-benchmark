"""
run_foldswap.py  --  RUN IBL'S OWN PIPELINE BOTH WAYS
 
*** RUNS IN prior_env (Python 3.10), NOT ibl_env ***
 
    cd C:\\IBL_PROJECT
    prior_env\\Scripts\\Activate.ps1
 
    python run_foldswap.py --probe                     <- DO THIS FIRST (~5 min)
    python run_foldswap.py --shuffle true  --sessions 12
    python run_foldswap.py --shuffle false --sessions 12
 
WHY THIS IS THE MOST IMPORTANT RUN IN THE PROJECT
    Everything so far used OUR decoder.  A reviewer's first objection
    will be that our implementation differs from theirs somewhere we
    have not noticed, and that the effect is an artefact of that.
 
    This runs the effect inside IBL's own published code, changing one
    configuration line and nothing else.  If the effect shows up there
    too, that objection is gone.
 
HOW THE SWITCH WORKS
    prior_localization reads config.yml ONCE, at import time
    (fit_data.py line 37: config = check_config()).  So editing the yaml
    while their code is loaded does nothing.  This script rewrites the
    yaml BEFORE importing their package, which is why the two conditions
    must be two separate runs of this script rather than one.
 
    shuffle controls both their outer CV (line 736, KFold(50) for Ridge)
    and their inner CV (line 784, KFold(5)).
 
RESUMABLE
    One output folder per session per condition.  A session whose folder
    already exists is skipped, so you can stop and restart freely.
"""
 
import argparse
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
 
import pandas as pd
 
PROJECT = Path("C:/IBL_PROJECT")
OUT_ROOT = Path("E:/IBL_PROJECT/exports/foldswap")
LOGS = Path("E:/IBL_PROJECT/logs")
LIST_CSV = LOGS / "benchmark_insertion_list.csv"
 
# their repo, editable-installed into prior_env
CONFIG_YML = PROJECT / "prior-localization" / "prior_localization" / "config.yml"
 
N_PSEUDO = 50          # surrogates per session. floor on p is 1/(1+50) = 0.0196
N_RUNS = 1             # repeats of their nested CV. 1, not their default 10.
 
 
def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
 
 
# ======================================================================
# THE ONE LINE WE CHANGE  -- must happen before importing their package
# ======================================================================
def find_config():
    if CONFIG_YML.exists():
        return CONFIG_YML
    # fall back: locate it next to the installed package
    for base in sys.path:
        p = Path(base) / "prior_localization" / "config.yml"
        if p.exists():
            return p
    raise SystemExit(
        "cannot find prior_localization/config.yml.\n"
        f"looked in {CONFIG_YML} and on sys.path.\n"
        "Edit CONFIG_YML at the top of this script to point at it.")
 
 
def set_shuffle(path, value):
    """Rewrite exactly the shuffle line. Everything else untouched."""
    backup = path.with_suffix(".yml.ORIGINAL")
    if not backup.exists():
        shutil.copy2(path, backup)
        log(f"saved a pristine copy at {backup.name}")
 
    lines = path.read_text().splitlines(keepends=True)
    hits = [i for i, l in enumerate(lines) if l.strip().startswith("shuffle:")]
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one 'shuffle:' line, found {len(hits)}")
 
    before = lines[hits[0]].strip()
    lines[hits[0]] = f"shuffle: {'True' if value else 'False'}\n"
    path.write_text("".join(lines))
    log(f"config.yml: '{before}'  ->  'shuffle: {'True' if value else 'False'}'")
 
 
# ======================================================================
def session_list(n):
    if not LIST_CSV.exists():
        raise SystemExit(f"cannot find {LIST_CSV}")
    df = pd.read_csv(LIST_CSV)
    recs = []
    for rec in df.itertuples(index=False):
        d = dict(rec._asdict())
        pid = str(list(d.values())[0])
        eid = d.get("eid") or d.get("session")
        probe = d.get("probe") or d.get("probe_name") or d.get("pname")
        if eid and probe:
            recs.append((pid, eid, probe))
        if n and len(recs) >= n:
            break
    return recs
 
 
def run_one(one, fit_session_ephys, eid, probe, outdir, n_pseudo):
    details = one.get_details(eid)
    subject = details["subject"] if isinstance(details, dict) else details.subject
    pseudo_ids = [-1] + list(range(1, n_pseudo + 1)) if n_pseudo else [-1]
    t0 = time.time()
    paths = fit_session_ephys(
        one=one,
        session_id=eid,
        subject=subject,
        probe_name=probe,
        output_dir=outdir,
        pseudo_ids=pseudo_ids,
        target="pLeft",
        model="optBay",
        n_runs=N_RUNS,
    )
    return time.time() - t0, (len(paths) if paths else 0)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="time ONE session with 10 surrogates and extrapolate")
    ap.add_argument("--shuffle", choices=["true", "false"],
                    help="interleaved (true) or time-respecting (false) folds")
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--pseudo", type=int, default=N_PSEUDO)
    ap.add_argument("--max-hours", type=float, default=7.0,
                    help="stop launching new sessions past this many hours")
    args = ap.parse_args()
 
    cfg = find_config()
 
    if args.probe:
        set_shuffle(cfg, True)
    else:
        if args.shuffle is None:
            raise SystemExit("give --shuffle true  or  --shuffle false")
        set_shuffle(cfg, args.shuffle == "true")
 
    # IMPORT ONLY NOW -- the config is read at import time
    from one.api import ONE
    from prior_localization.fit_data import fit_session_ephys
    from prior_localization.fit_data import config as loaded_config
    log(f"their loaded config has shuffle = {loaded_config['shuffle']}  "
        f"(this must match what we just set)")
 
    one = ONE(base_url="https://openalyx.internationalbrainlab.org",
              password="international", silent=True)
 
    # ---------------- probe mode ----------------
    if args.probe:
        pid, eid, probe = session_list(1)[0]
        outdir = OUT_ROOT / "_probe"
        if outdir.exists():
            shutil.rmtree(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        log(f"timing one session with 10 surrogates: {pid[:8]}")
        secs, nfiles = run_one(one, fit_session_ephys, eid, probe, outdir, 10)
        log(f"took {secs:.0f}s for 11 fits (1 real + 10 surrogate), "
            f"{nfiles} files written")
 
        print()
        print("=" * 62)
        print("SUMMARY BLOCK -- COPY EVERYTHING BELOW THIS LINE AND SEND IT")
        print("=" * 62)
        per_fit = secs / 11
        print(f"one session, 10 surrogates : {secs:.0f} s")
        print(f"approx seconds per fit     : {per_fit:.1f} s")
        print("")
        print("projected wall time for BOTH conditions:")
        for ns in (8, 12, 20, 30):
            for npseudo in (50, 100):
                hrs = 2 * ns * (1 + npseudo) * per_fit / 3600
                print(f"  {ns:2d} sessions x {npseudo:3d} surrogates : {hrs:5.1f} h")
        print("=" * 62)
        return
 
    # ---------------- real run ----------------
    cond = "shuffled" if args.shuffle == "true" else "contiguous"
    outroot = OUT_ROOT / cond
    outroot.mkdir(parents=True, exist_ok=True)
    sessions = session_list(args.sessions)
    log(f"condition '{cond}', {len(sessions)} sessions, "
        f"{args.pseudo} surrogates each")
    log(f"writing under {outroot}")
 
    deadline = datetime.now() + timedelta(hours=args.max_hours)
    rows, done, failed = [], 0, 0
 
    for i, (pid, eid, probe) in enumerate(sessions, 1):
        outdir = outroot / pid
        if outdir.exists() and any(outdir.rglob("*.pkl")):
            log(f"[{i}/{len(sessions)}] {pid[:8]} already done, skipping")
            done += 1
            continue
        if datetime.now() > deadline:
            log(f"reached --max-hours; stopping with {done} finished")
            break
 
        outdir.mkdir(parents=True, exist_ok=True)
        log(f"[{i}/{len(sessions)}] {pid[:8]} ...")
        try:
            secs, nfiles = run_one(one, fit_session_ephys, eid, probe,
                                   outdir, args.pseudo)
            rows.append({"pid": pid, "eid": eid, "probe": probe,
                         "condition": cond, "seconds": secs, "files": nfiles})
            done += 1
            log(f"    {secs:.0f}s, {nfiles} files")
        except Exception as e:
            failed += 1
            log(f"    FAILED {type(e).__name__}: {e}")
        if rows:
            pd.DataFrame(rows).to_csv(outroot / "_timing.csv", index=False)
 
    log("=" * 60)
    log(f"condition '{cond}': {done} done, {failed} failed")
    log(f"results under {outroot}")
    log("when BOTH conditions have run, send me the folder listing and "
        "I will write the parser")
 
 
if __name__ == "__main__":
    main()
 