"""Exp 20: analyses added in response to peer review (December 2026).

Each mode writes to analysis/results/revision/. All modes reuse the released table, the
soil-property grouping of hm_data.load(), the reconstructed source blocks of exp15 and the
principal random forest (01_benchmark20.models()['RF']; 500 trees, square-root features).

Modes (python 20_revision_analyses.py <mode>)
  trace         traceability tables: record -> soil-property group, source block, element,
                multi-record and conflicting cells, descriptor precision
  grouping      grouping sensitivity of the principal RF comparison: conflicting cells removed,
                multi-record groups removed, low-precision groups removed, coarser matching;
                three fold seeds; group-bootstrap interval of the gain
  availability  which-elements-were-measured baseline: companion availability indicators and
                context count, without observed classes; property-group and source-block holdout
  balanced      element-balanced and priority-metal evaluation of the existing seed-42 OOF
                predictions (RF without context vs principal conditional RF)
  residual      class-indicator (nominal) residual associations compared with ordinal residuals
  descriptive   Co/Fe/Mn common subset, Pb pH support, conflicting-cell profile, actual number
                of visible companion elements at each nominal budget, singleton shares
  screening     binary P(F1)+P(F2) threshold rule versus the class-conditioned contiguous set
                rule (same fitting/temperature/calibration/test partitions as exp5b)
  gaps          simulated source-block gaps for the seven priority metals (no-total model;
                separate fitting, calibration and test blocks)
  support       context-configuration support for completed cells and its relation to
                held-out coverage on observed records
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
os.environ.setdefault("SENT_LEARNER", "RF")

import importlib.util
import itertools
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

from hm_data import DATA, FEATS, RES, SOIL, TOTAL, load, ordinal_metrics

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = RES / "revision"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
METALS = ["Cd", "Pb", "Zn", "Cu", "Ni", "Cr", "As"]
NJ = int(os.environ.get("REV_JOBS", "8"))


def _mod(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b1 = _mod("b1", "01_benchmark20.py")
e6 = _mod("e6", "06_sentinel_context.py")
e11 = _mod("e11", "11_models_with_sentinels.py")
e15 = _mod("e15", "15_pseudostudy.py")
e19 = _mod("e19", "19_completion_atlas.py")
SENT = e6.SENTINELS


def _rf_sent(seed=SEED):
    """exp6 RF learner (500 trees, sqrt features, seed 42) with parallel trees."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=NJ, random_state=seed)


if os.environ.get("SENT_LEARNER") == "RF":
    e6.lgb = _rf_sent  # identical estimator; only the number of worker threads differs


def rf_pipe():
    """Principal RF pipeline (log1p of CEC, OC and total; 500 trees); n_jobs only changes speed."""
    m = clone(b1.models()["RF"])
    m.set_params(randomforestclassifier__n_jobs=NJ)
    return m


def oof(X, y, folds, make=rf_pipe):
    P = np.zeros((len(y), 4))
    for tr, te in folds:
        P[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])
    return P


def group_boot(y, Pa, Pb, groups, B=1000, seed=0, metric="MacroF1"):
    """Percentile interval of metric(Pb) - metric(Pa) resampling whole groups."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    rows = [np.where(inv == k)[0] for k in range(len(ug))]
    d = []
    for _ in range(B):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(ug), len(ug))])
        a = f1_score(y[idx], Pa[idx].argmax(1), average="macro")
        b = f1_score(y[idx], Pb[idx].argmax(1), average="macro")
        d.append(b - a)
    return np.percentile(d, [2.5, 97.5])


def decimals():
    """Number of decimal places of each soil descriptor as written in the released CSV."""
    raw = pd.read_csv(DATA, dtype=str)
    out = {}
    for c in SOIL:
        s = raw[c].str.strip()
        out[c] = s.str.split(".").str[1].fillna("").str.len().values
    return pd.DataFrame(out)


def base_frame():
    df = load()
    lab, _ = e15.pseudo_studies(df)
    df["block"] = lab[df["soil_id"].values]
    dec = decimals()
    df["max_decimals"] = dec.max(1).values
    cell = df.groupby(["soil_id", "element"])["y"]
    df["cell_n"] = cell.transform("size")
    df["cell_conflict"] = cell.transform("nunique") > 1
    g = df.groupby("soil_id")
    df["group_multi_record"] = (g["element"].transform("size") > g["element"].transform("nunique"))
    df["group_has_conflict"] = g["cell_conflict"].transform("any")
    df["group_low_precision"] = g["max_decimals"].transform("max") <= 1
    return df


# ------------------------------------------------------------------------------------- trace
def mode_trace():
    df = base_frame()
    t = pd.DataFrame({
        "record_index": np.arange(len(df)), "element": df["element"],
        "soil_property_group": df["soil_id"], "source_block": df["block"],
        "class_F": "F" + (df["y"] + 1).astype(str), "Clay": df["Clay"], "pH": df["pH"],
        "CEC": df["CEC"], "OC": df["OC"], "max_descriptor_decimals": df["max_decimals"],
        "records_in_cell": df["cell_n"], "conflicting_cell": df["cell_conflict"],
        "multi_record_group": df["group_multi_record"],
        "low_precision_group": df["group_low_precision"]})
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                 .split(df[FEATS], df["y"], df["soil_id"]))
    t["outer_fold_seed42"] = -1
    for k, (_, te) in enumerate(folds):
        t.loc[te, "outer_fold_seed42"] = k
    t.to_csv(OUT / "trace_record_assignment.csv", index=False)
    emap = (df.groupby("element")[["CovalentRadius", "MeltingT", "ElectronAffinity", "NfValence"]]
            .first().join(df.groupby("element").size().rename("records"))
            .join(df.groupby("element")["soil_id"].nunique().rename("groups")))
    emap.to_csv(OUT / "trace_element_mapping.csv")
    conf = (df[df.cell_conflict].groupby(["soil_id", "element"])
            .agg(block=("block", "first"), records=("y", "size"),
                 classes=("y", lambda s: "/".join("F" + str(v + 1) for v in sorted(set(s)))),
                 pH=("pH", "first"), OC=("OC", "first"), CEC=("CEC", "first"),
                 Clay=("Clay", "first")).reset_index())
    conf.to_csv(OUT / "trace_conflicting_cells.csv", index=False)
    blocks = (df.groupby("block").agg(groups=("soil_id", "nunique"), records=("y", "size"),
                                      elements=("element", "nunique"))
              .reset_index())
    blocks.to_csv(OUT / "trace_source_blocks.csv", index=False)
    audit = [
        ("released records", len(df)),
        ("elements recovered from descriptor pairs", df["element"].nunique()),
        ("completely duplicated rows retained", int(pd.read_csv(DATA).duplicated().sum())),
        ("soil-property groups (exact match of Clay, pH, CEC, OC)", df["soil_id"].nunique()),
        ("groups with >=2 different elements", int((df.groupby("soil_id")["element"].nunique() >= 2).sum())),
        ("records with >=1 co-measured element", int(df.groupby("soil_id")["element"].transform("nunique").ge(2).sum())),
        ("group-element cells", int(df.groupby(["soil_id", "element"]).ngroups)),
        ("cells with >1 record", int((df.groupby(["soil_id", "element"]).size() > 1).sum())),
        ("cells with conflicting classes", int(conf.shape[0])),
        ("groups with repeated records of one element", int(df.loc[df.group_multi_record, "soil_id"].nunique())),
        ("records in those groups", int(df.group_multi_record.sum())),
        ("groups with all descriptors at <=1 decimal", int(df.loc[df.group_low_precision, "soil_id"].nunique())),
        ("records in those groups", int(df.group_low_precision.sum())),
        ("reconstructed source blocks", df["block"].nunique()),
    ]
    pd.DataFrame(audit, columns=["step", "count"]).to_csv(OUT / "trace_audit_counts.csv", index=False)
    print(pd.DataFrame(audit, columns=["step", "count"]).to_string(index=False))


# ---------------------------------------------------------------------------------- grouping
def regroup(df, keys):
    d = df.copy()
    d["soil_id"] = d.groupby(keys, sort=True).ngroup()
    return d


def run_variant(name, d, seeds=(42, 7, 2026), boot=True):
    d = d.reset_index(drop=True)
    y = d["y"].values
    X0 = d[FEATS].values.astype(float)
    Xc = np.column_stack([X0, e11.context_matrix(d, y)])
    g = d["soil_id"].values
    has = d.groupby("soil_id")["element"].transform("nunique").values >= 2
    rows = []
    for s in seeds:
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X0, y, g))
        P0, P1 = oof(X0, y, folds), oof(Xc, y, folds)
        a, b = ordinal_metrics(y, P0), ordinal_metrics(y, P1)
        r = dict(variant=name, seed=s, records=len(y), groups=int(len(np.unique(g))),
                 records_with_context=int(has.sum()),
                 macroF1_none=a["MacroF1"], macroF1_context=b["MacroF1"],
                 gain=b["MacroF1"] - a["MacroF1"], logloss_none=a["LogLoss"],
                 logloss_context=b["LogLoss"], recallF3_none=a["Recall_F3"],
                 recallF3_context=b["Recall_F3"])
        if boot and s == 42:
            lo, hi = group_boot(y, P0, P1, g)
            r.update(gain_lo=lo, gain_hi=hi)
        rows.append(r)
        print(name, s, round(a["MacroF1"], 4), round(b["MacroF1"], 4), flush=True)
    return rows


def mode_grouping():
    df = base_frame()
    rows = []
    rows += run_variant("original", df)
    rows += run_variant("conflicting cells removed", df[~df.cell_conflict])
    rows += run_variant("multi-record groups removed", df[~df.group_multi_record])
    rows += run_variant("low-precision groups removed", df[~df.group_low_precision])
    rows += run_variant("all three screens", df[~(df.cell_conflict | df.group_multi_record |
                                                    df.group_low_precision)])
    c1 = df.assign(Clay_r=df.Clay.round(0), pH_r=df.pH.round(1), CEC_r=df.CEC.round(0),
                   OC_r=df.OC.round(1))
    rows += run_variant("coarser matching (Clay, CEC 0 dp; pH, OC 1 dp)",
                        regroup(c1, ["Clay_r", "pH_r", "CEC_r", "OC_r"]))
    c2 = df.assign(Clay_r=(df.Clay / 5).round(), pH_r=(df.pH / 0.5).round(),
                   CEC_r=(df.CEC / 5).round(), OC_r=(df.OC / 0.5).round())
    rows += run_variant("broad bins (Clay, CEC 5 units; pH, OC 0.5)",
                        regroup(c2, ["Clay_r", "pH_r", "CEC_r", "OC_r"]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "grouping_sensitivity_folds.csv", index=False)
    summ = out.groupby("variant", sort=False).agg(
        records=("records", "first"), groups=("groups", "first"),
        with_context=("records_with_context", "first"),
        none_seed42=("macroF1_none", "first"), context_seed42=("macroF1_context", "first"),
        gain_seed42=("gain", "first"), gain_lo=("gain_lo", "first"), gain_hi=("gain_hi", "first"),
        gain_mean3=("gain", "mean"), gain_min3=("gain", "min"),
        recallF3_none=("recallF3_none", "first"), recallF3_context=("recallF3_context", "first"))
    summ.to_csv(OUT / "grouping_sensitivity_summary.csv")
    # stratified view of the original seed-42 OOF predictions
    y = df["y"].values
    P0 = np.load(RES / "RF" / "exp6A_oof.npz")["None"]
    P1 = np.load(RES / "exp13_oof_RF.npz")["GBM_S"]
    strata = []
    for nm, m in [("all", np.ones(len(y), bool)),
                  ("in groups with conflicting cells", df.group_has_conflict.values),
                  ("outside groups with conflicting cells", ~df.group_has_conflict.values),
                  ("in multi-record groups", df.group_multi_record.values),
                  ("in low-precision groups", df.group_low_precision.values),
                  ("in higher-precision groups", ~df.group_low_precision.values)]:
        a, b = ordinal_metrics(y[m], P0[m]), ordinal_metrics(y[m], P1[m])
        strata.append(dict(stratum=nm, records=int(m.sum()), macroF1_none=a["MacroF1"],
                           macroF1_context=b["MacroF1"], gain=b["MacroF1"] - a["MacroF1"]))
    pd.DataFrame(strata).to_csv(OUT / "grouping_strata_seed42.csv", index=False)
    print(summ.round(4).to_string())
    print(pd.DataFrame(strata).round(4).to_string(index=False))


# ------------------------------------------------------------------------------ availability
def availability_matrix(df, all_elements=False):
    """Companion availability (no classes): per sentinel (or every element) 1 if another record
    of that element is present in the group, plus the companion count and a presence flag."""
    els = df["element"].values
    names = sorted(df["element"].unique()) if all_elements else SENT
    ix = {e: k for k, e in enumerate(names)}
    A = np.zeros((len(df), len(names) + 2))
    for _, idx in df.groupby("soil_id").indices.items():
        e_ = els[idx]
        for j, i in enumerate(idx):
            other = idx[e_ != e_[j]]
            if len(other) == 0:
                continue
            A[i, -2] = len(other)
            A[i, -1] = 1.0
            for r in other:
                if els[r] in ix:
                    A[i, ix[els[r]]] = 1.0
    return A


def mode_availability():
    df = base_frame()
    y = df["y"].values
    X0 = df[FEATS].values.astype(float)
    C = e11.context_matrix(df, y)
    A15 = availability_matrix(df)
    A52 = availability_matrix(df, all_elements=True)
    variants = {"independent": X0,
                "availability (15 sentinels + count)": np.column_stack([X0, A15]),
                "availability (all elements + count)": np.column_stack([X0, A52]),
                "full conditional": np.column_stack([X0, C]),
                "full conditional + all-element availability": np.column_stack([X0, C, A52[:, :-2]])}
    rows, store = [], {}
    for split in ["soil-property group", "reconstructed source block"]:
        grp = df["soil_id"].values if split.startswith("soil") else df["block"].values
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X0, y, grp))
        for name, X in variants.items():
            P = oof(X, y, folds)
            store[(split, name)] = P
            m = ordinal_metrics(y, P)
            rows.append(dict(split=split, model=name, MacroF1=m["MacroF1"],
                             Accuracy=m["Accuracy"], LogLoss=m["LogLoss"],
                             Recall_F3=m["Recall_F3"]))
            print(split, name, round(m["MacroF1"], 4), flush=True)
    out = pd.DataFrame(rows)
    for split in out.split.unique():
        k = (split, "availability (all elements + count)")
        lo, hi = group_boot(y, store[k], store[(split, "full conditional")],
                            df["soil_id"].values if split.startswith("soil") else df["block"].values)
        out.loc[(out.split == split) & (out.model == "full conditional"),
                ["gain_over_availability_lo", "gain_over_availability_hi"]] = [lo, hi]
    out.to_csv(OUT / "availability_baseline.csv", index=False)
    print(out.round(4).to_string(index=False))


# ---------------------------------------------------------------------------------- balanced
def element_scores(y, P, els, min_n=1):
    rows = []
    for e in np.unique(els):
        m = els == e
        if m.sum() < min_n:
            continue
        yh = P[m].argmax(1)
        rows.append(dict(element=e, n=int(m.sum()), classes=int(len(np.unique(y[m]))),
                         accuracy=(yh == y[m]).mean(),
                         macroF1=f1_score(y[m], yh, average="macro"),
                         balanced_acc=balanced_accuracy_score(y[m], yh)))
    return pd.DataFrame(rows)


def mode_balanced():
    df = base_frame()
    y, els, g = df["y"].values, df["element"].values, df["soil_id"].values
    P0 = np.load(RES / "RF" / "exp6A_oof.npz")["None"]
    P1 = np.load(RES / "exp13_oof_RF.npz")["GBM_S"]
    a, b = element_scores(y, P0, els), element_scores(y, P1, els)
    E = a.merge(b, on=["element", "n", "classes"], suffixes=("_none", "_context"))
    for k in ["accuracy", "macroF1", "balanced_acc"]:
        E[f"d_{k}"] = E[f"{k}_context"] - E[f"{k}_none"]
    E.to_csv(OUT / "balanced_per_element.csv", index=False)
    rows = []
    for nm, sub in [("all 52 elements", E), ("elements with >=30 records", E[E.n >= 30]),
                    ("elements with >=100 records", E[E.n >= 100])]:
        rows.append(dict(set=nm, elements=len(sub),
                         **{f"mean_{k}_{v}": sub[f"{k}_{v}"].mean() for k in
                            ["macroF1", "balanced_acc", "accuracy"] for v in ["none", "context"]},
                         elements_improved_macroF1=int((sub.d_macroF1 > 0).sum()),
                         elements_declined_macroF1=int((sub.d_macroF1 < 0).sum())))
    # element-balanced bootstrap (resample groups; equal element weights) for >=30 records
    rng = np.random.default_rng(1)
    keep = E[E.n >= 30].element.values
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    diffs = []
    for _ in range(500):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        ee = els[idx]
        vals = []
        for e in keep:
            m = idx[ee == e]
            if len(m) < 5:
                continue
            vals.append(f1_score(y[m], P1[m].argmax(1), average="macro") -
                        f1_score(y[m], P0[m].argmax(1), average="macro"))
        diffs.append(np.mean(vals))
    rows[1].update(dict(boot_lo=np.percentile(diffs, 2.5), boot_hi=np.percentile(diffs, 97.5)))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "balanced_summary.csv", index=False)
    # priority metals with group-bootstrap intervals of the macro-F1 difference
    pr = []
    for e in METALS + ["Hg"]:
        m = els == e
        lo, hi = group_boot(y[m], P0[m], P1[m], g[m], B=1000, seed=2)
        r = E[E.element == e].iloc[0].to_dict()
        ll0 = ordinal_metrics(y[m], P0[m])["LogLoss"]
        ll1 = ordinal_metrics(y[m], P1[m])["LogLoss"]
        r.update(dict(d_macroF1_lo=lo, d_macroF1_hi=hi, logloss_none=ll0, logloss_context=ll1))
        pr.append(r)
    pd.DataFrame(pr).to_csv(OUT / "balanced_priority_metals.csv", index=False)
    # element-class recall changes for combinations with >=30 observed records
    ec = []
    for e in np.unique(els):
        for c in range(4):
            m = (els == e) & (y == c)
            if m.sum() < 30:
                continue
            ec.append(dict(element=e, cls=f"F{c+1}", n=int(m.sum()),
                           recall_none=(P0[m].argmax(1) == c).mean(),
                           recall_context=(P1[m].argmax(1) == c).mean()))
    EC = pd.DataFrame(ec)
    EC["d_recall"] = EC.recall_context - EC.recall_none
    EC.to_csv(OUT / "balanced_element_class_recall.csv", index=False)
    print(S.round(4).to_string(index=False))
    print(pd.DataFrame(pr)[["element", "n", "macroF1_none", "macroF1_context", "d_macroF1_lo",
                            "d_macroF1_hi", "balanced_acc_none", "balanced_acc_context",
                            "accuracy_none", "accuracy_context", "logloss_none",
                            "logloss_context"]].round(3).to_string(index=False))
    print("element-class combinations", len(EC), "improved", int((EC.d_recall > 0).sum()),
          "unchanged", int((EC.d_recall == 0).sum()), "declined", int((EC.d_recall < 0).sum()))
    print(EC.groupby("cls").d_recall.agg(["size", "median", lambda s: (s > 0).sum(),
                                          lambda s: (s < 0).sum()]).round(3))


# ---------------------------------------------------------------------------------- residual
def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def mode_residual():
    df = base_frame()
    y = df["y"].values
    P = np.load(RES / "RF" / "exp6A_oof.npz")["None"]
    df["r_ord"] = y - P @ np.arange(4)
    for c in range(4):
        df[f"r{c}"] = (y == c).astype(float) - P[:, c]
    cols = ["r_ord"] + [f"r{c}" for c in range(4)]
    G = df.groupby(["soil_id", "element"])[cols].mean()
    mats = {c: G[c].unstack() for c in cols}
    keep = [e for e in mats["r_ord"].columns if mats["r_ord"][e].notna().sum() >= 30]
    rng = np.random.default_rng(0)
    NPERM = 2000
    rows = []
    for a, b in itertools.combinations(keep, 2):
        m = mats["r_ord"][a].notna() & mats["r_ord"][b].notna()
        n = int(m.sum())
        if n < 15:
            continue
        xa = mats["r_ord"].loc[m, a].values
        xb = mats["r_ord"].loc[m, b].values
        if xa.std() < 1e-9 or xb.std() < 1e-9:
            continue
        perm_idx = np.argsort(rng.random((NPERM, n)), axis=1)
        rec = dict(a=a, b=b, n_shared=n)
        stat_obs, stat_perm = [], []
        for c in cols:
            ua, ub = mats[c].loc[m, a].values, mats[c].loc[m, b].values
            if ua.std() < 1e-9 or ub.std() < 1e-9:
                rec[f"rho_{c}"] = np.nan
                rec[f"p_{c}"] = np.nan
                if c != "r_ord":
                    stat_perm.append(np.zeros(NPERM))
                    stat_obs.append(0.0)
                continue
            ra, rb = rankdata(ua), rankdata(ub)
            ra = (ra - ra.mean()) / ra.std()
            rb = (rb - rb.mean()) / rb.std()
            rho = (ra * rb).mean()
            perm = (rb[perm_idx] * ra).mean(1)
            rec[f"rho_{c}"] = rho
            rec[f"p_{c}"] = (np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (NPERM + 1)
            if c != "r_ord":
                stat_obs.append(abs(rho))
                stat_perm.append(np.abs(perm))
        # nominal omnibus: max |rho| over the four class indicators, same permutations
        T = max(stat_obs)
        Tp = np.max(np.vstack(stat_perm), axis=0)
        rec["T_nominal"] = T
        rec["p_nominal"] = (np.sum(Tp >= T - 1e-12) + 1) / (NPERM + 1)
        rec["dominant_class_indicator"] = ["F1", "F2", "F3", "F4"][int(np.argmax(stat_obs))]
        rows.append(rec)
    E = pd.DataFrame(rows)
    E["q_ord"] = bh(E["p_r_ord"].values)
    E["q_nominal"] = bh(E["p_nominal"].values)
    E.to_csv(OUT / "residual_nominal_all_pairs.csv", index=False)
    main = E[E.n_shared >= 100].copy()
    main.to_csv(OUT / "residual_nominal_main_pairs.csv", index=False)
    sig_o = main.q_ord < 0.05
    sig_n = main.q_nominal < 0.05
    summ = dict(pairs_all=len(E), pairs_main=len(main), sig_ordinal=int(sig_o.sum()),
                sig_nominal=int(sig_n.sum()), sig_both=int((sig_o & sig_n).sum()),
                ordinal_only=int((sig_o & ~sig_n).sum()), nominal_only=int((~sig_o & sig_n).sum()),
                pearson_rho_ordinal_vs_F4_indicator=np.corrcoef(main.rho_r_ord, main.rho_r3)[0, 1])
    pd.Series(summ).to_csv(OUT / "residual_nominal_summary.csv")
    print(pd.Series(summ))
    focus = [("Cr", "V"), ("Ni", "V"), ("As", "Sb"), ("Cu", "Zn"), ("Cd", "Pb"), ("Co", "Mn"),
             ("Fe", "Pb"), ("Co", "Fe")]
    sel = E[[(min(a, b), max(a, b)) in {(min(x, z), max(x, z)) for x, z in focus}
             for a, b in zip(E.a, E.b)]]
    print(sel[["a", "b", "n_shared", "rho_r_ord", "q_ord", "rho_r0", "rho_r1", "rho_r2", "rho_r3",
               "q_nominal", "dominant_class_indicator"]].round(3).to_string(index=False))


# ------------------------------------------------------------------------------- descriptive
def modal_labels(df):
    return df.groupby(["soil_id", "element"])["y"].agg(lambda s: s.mode().iloc[0]).unstack()


def mode_descriptive():
    df = base_frame()
    L = modal_labels(df)
    rows = []
    # Co vs Mn and Co vs Fe in all eligible groups and in the common Co-Fe-Mn subset
    for subset, mask in [("pairwise eligible", None),
                         ("Co, Fe and Mn all measured", L["Co"].notna() & L["Fe"].notna() & L["Mn"].notna())]:
        for comp in ["Mn", "Fe"]:
            m = L["Co"].notna() & L[comp].notna()
            if mask is not None:
                m &= mask
            sub = L[m]
            f2 = sub[comp] == 1
            rows.append(dict(subset=subset, target="Co", companion=comp, groups=int(m.sum()),
                             groups_companion_F2=int(f2.sum()),
                             P_CoF2_given_compF2=(sub.loc[f2, "Co"] == 1).mean(),
                             P_CoF2_given_compOther=(sub.loc[~f2, "Co"] == 1).mean()))
    # Pb versus Fe for completeness
    m = L["Pb"].notna() & L["Fe"].notna()
    sub = L[m]
    f2 = sub["Fe"] == 1
    rows.append(dict(subset="pairwise eligible", target="Pb", companion="Fe", groups=int(m.sum()),
                     groups_companion_F2=int(f2.sum()),
                     P_CoF2_given_compF2=(sub.loc[f2, "Pb"] == 1).mean(),
                     P_CoF2_given_compOther=(sub.loc[~f2, "Pb"] == 1).mean()))
    co = pd.DataFrame(rows).rename(columns={"P_CoF2_given_compF2": "P_targetF2_given_companionF2",
                                            "P_CoF2_given_compOther": "P_targetF2_given_companionOther"})
    co.to_csv(OUT / "desc_co_fe_mn.csv", index=False)
    print(co.round(3).to_string(index=False))
    # Pb support across pH
    pb = df[df.element == "Pb"]
    bins = [0, 5, 6, 6.5, 7, 7.5, 8, 8.5, 14]
    pb = pb.assign(pH_bin=pd.cut(pb.pH, bins, right=False))
    pbt = pb.groupby("pH_bin", observed=False).agg(
        records=("y", "size"), groups=("soil_id", "nunique"), source_blocks=("block", "nunique"),
        F2_share=("y", lambda s: (s == 1).mean()), F4_share=("y", lambda s: (s == 3).mean()))
    pbt.to_csv(OUT / "desc_pb_pH_support.csv")
    print(pbt.round(3).to_string())
    # conflicting cells
    conf = df[df.cell_conflict]
    cc = conf.groupby(["soil_id", "element"]).agg(block=("block", "first"),
                                                 multi=("group_multi_record", "first")).reset_index()
    prof = dict(conflicting_cells=len(cc), records=len(conf), elements=cc.element.nunique(),
                groups=cc.soil_id.nunique(), source_blocks=cc.block.nunique(),
                share_cells_top3_blocks=cc.block.value_counts().head(3).sum() / len(cc),
                cells_in_multi_record_groups=int(cc.multi.sum()),
                median_pH_conflict_groups=df[df.group_has_conflict].groupby("soil_id").pH.first().median(),
                median_pH_other_groups=df[~df.group_has_conflict].groupby("soil_id").pH.first().median(),
                median_OC_conflict_groups=df[df.group_has_conflict].groupby("soil_id").OC.first().median(),
                median_OC_other_groups=df[~df.group_has_conflict].groupby("soil_id").OC.first().median(),
                median_records_conflict_groups=df[df.group_has_conflict].groupby("soil_id").size().median(),
                median_records_other_groups=df[~df.group_has_conflict].groupby("soil_id").size().median())
    pd.Series(prof).to_csv(OUT / "desc_conflict_profile.csv")
    print(pd.Series(prof))
    print(cc.element.value_counts().to_string())
    print(cc.block.value_counts().head(8).to_string())
    # actual distinct visible companions at each nominal budget (exp10 test masks, seeds 100-102)
    e10 = _mod("e10", "10_amortized_masking.py")
    y = df["y"].values
    els = df["element"].values
    has = df.groupby("soil_id")["element"].transform("nunique").values >= 2
    brow = []
    for m in [1, 2, 3, 5, None]:
        counts = []
        for r in range(3):
            vis = e10.random_visibility(df, np.random.default_rng(100 + r), m)
            for s, idx in df.groupby("soil_id").indices.items():
                for i in idx:
                    if not has[i]:
                        continue
                    o = idx[(els[idx] != els[i]) & vis[idx]]
                    counts.append(len(set(els[o])))
        c = np.array(counts)
        brow.append(dict(nominal_budget="all" if m is None else m, median=np.median(c),
                         q25=np.percentile(c, 25), q75=np.percentile(c, 75), min=c.min(),
                         max=c.max(), share_zero=(c == 0).mean(), share_equal_m=(c == m).mean() if m else np.nan,
                         share_m_plus_1=(c == (m + 1)).mean() if m else np.nan))
    bt = pd.DataFrame(brow)
    bt.to_csv(OUT / "desc_budget_visible_counts.csv", index=False)
    print(bt.round(3).to_string(index=False))
    # singleton shares of completed cells per metal
    at = pd.read_csv(RES / "exp19_atlas_summary.csv")
    at["singleton_pct"] = 100 * at.singleton / at.completed
    at["in_domain_pct"] = 100 * at.in_domain / at.completed
    at.to_csv(OUT / "desc_completion_singleton_pct.csv", index=False)
    print(at[["element", "completed", "singleton", "singleton_pct", "in_domain_pct"]].round(1).to_string(index=False))


# --------------------------------------------------------------------------------- screening
def mode_screening():
    c5 = _mod("c5", "05_conformal.py")
    e5b = _mod("e5b", "05b_conformal_calibrated.py")
    df = load()
    y, g = df["y"].values, df["soil_id"].values
    X = df[FEATS].values.astype(float)
    dist, _, sent = e6.build_context(df, y)
    Xc = np.column_stack([X, dist, sent])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
    mob = y <= 1
    res = {b: dict(S=np.zeros((len(y), 4), bool), s=np.zeros(len(y)),
                   flag95=np.zeros(len(y), bool), flag90=np.zeros(len(y), bool),
                   flagmatch=np.zeros(len(y), bool)) for b in ["Nominal", "Sentinel"]}
    for k, (tr, te) in enumerate(folds):
        fit_i, rest = next(GroupShuffleSplit(1, test_size=0.25, random_state=SEED + k).split(X[tr], y[tr], g[tr]))
        fit_i, rest = tr[fit_i], tr[rest]
        t_i, c_i = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED + 10 + k).split(X[rest], y[rest], g[rest]))
        t_i, c_i = rest[t_i], rest[c_i]
        for base, M in [("Nominal", X), ("Sentinel", Xc)]:
            m = e6.lgb().fit(M[fit_i], y[fit_i])
            pt, pc, pe = m.predict_proba(M[t_i]), m.predict_proba(M[c_i]), m.predict_proba(M[te])
            T = e5b.fit_T(pt, y[t_i])
            pc, pe = e5b.temp(pc, T), e5b.temp(pe, T)
            S = c5.build_sets(pc, y[c_i], pe, 0.10)
            Sm = e5b.contig(S["Mondrian"])
            res[base]["S"][te] = Sm
            sc, se = pc[:, :2].sum(1), pe[:, :2].sum(1)
            res[base]["s"][te] = se
            cal_mob = np.sort(sc[y[c_i] <= 1])
            n = len(cal_mob)
            for tgt, key in [(0.95, "flag95"), (0.90, "flag90")]:
                # conformal lower quantile: P(score >= t) >= tgt for an exchangeable F1/F2 record
                kidx = max(int(np.floor((1 - tgt) * (n + 1))) - 1, 0)
                t = cal_mob[kidx]
                res[base][key][te] = se >= t
            # threshold matching the calibration sensitivity of the set rule
            Sc = e5b.contig(c5.build_sets(pc, y[c_i], pc, 0.10)["Mondrian"])
            sens_cal = Sc[y[c_i] <= 1][:, :2].any(1).mean()
            kidx = max(int(np.floor((1 - sens_cal) * (n + 1))) - 1, 0)
            res[base]["flagmatch"][te] = se >= cal_mob[kidx]
        print("fold", k, flush=True)
    rows = []
    for base, r in res.items():
        auc = roc_auc_score(mob, r["s"])
        for rule, flag in [("set rule (class-conditioned contiguous, alpha 0.10)", r["S"][:, :2].any(1)),
                           ("binary threshold, target sensitivity 0.95", r["flag95"]),
                           ("binary threshold, target sensitivity 0.90", r["flag90"]),
                           ("binary threshold, calibration-matched to set rule", r["flagmatch"])]:
            rows.append(dict(model="context-free" if base == "Nominal" else "contextual", rule=rule,
                             sensitivity=flag[mob].mean(), sens_F1=flag[y == 0].mean(),
                             sens_F2=flag[y == 1].mean(), flag_rate=flag.mean(),
                             false_flag_rate_F3F4=flag[~mob].mean(), AUC_F1F2_score=auc))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "screening_rules.csv", index=False)
    print(out.round(4).to_string(index=False))


# -------------------------------------------------------------------------------------- gaps
def mondrian_from(P, y, els, alpha=0.10, nmin=30):
    return e19.mondrian_q_el(P, y, els, alpha, nmin)


def mode_gaps():
    df = base_frame()
    y, els, blk = df["y"].values, df["element"].values, df["block"].values
    noT = [c for c in FEATS if c != TOTAL]
    X0 = df[noT].values.astype(float)
    dist, _, sent = e6.build_context(df, y)
    C = e19.encode(dist, sent)
    Xc = np.column_stack([X0, C])
    hasctx = ~np.isnan(dist[:, 0])

    def rf():
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=NJ,
                                      random_state=42)
    rows, per_block = [], []
    for metal in METALS:
        mb = np.unique(blk[els == metal])
        gkf = GroupKFold(5)
        order = np.random.default_rng(11).permutation(len(mb))
        fold_of = {b: k % 5 for k, b in zip(range(len(mb)), mb[order])}
        P0 = np.full((len(y), 4), np.nan)
        P1 = np.full((len(y), 4), np.nan)
        S1 = np.zeros((len(y), 4), bool)
        S0 = np.zeros((len(y), 4), bool)
        test_all = np.zeros(len(y), bool)
        for k in range(5):
            test_blocks = [b for b in mb if fold_of[b] == k]
            te = np.isin(blk, test_blocks) & (els == metal)
            pool = ~np.isin(blk, test_blocks)
            pool_idx = np.where(pool)[0]
            fit_i, cal_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=100 + k)
                                .split(pool_idx, groups=blk[pool_idx]))
            fit_i, cal_i = pool_idx[fit_i], pool_idx[cal_i]
            for X, P, S in [(X0, P0, S0), (Xc, P1, S1)]:
                m = rf().fit(X[fit_i], y[fit_i])
                pc = m.predict_proba(X[cal_i])
                pe = m.predict_proba(X[te])
                Q, q = mondrian_from(pc, y[cal_i], els[cal_i])
                P[te] = pe
                S[te] = e19.sets_el(pe, els[te], Q, q)
            test_all |= te
        for model, P, S in [("independent (no total)", P0, S0), ("conditional (no total)", P1, S1)]:
            for sub, msk in [("all masked records", test_all), ("masked records with context", test_all & hasctx)]:
                yy, pp, ss = y[msk], P[msk], S[msk]
                met = ordinal_metrics(yy, pp)
                cov = ss[np.arange(len(yy)), yy]
                mob = yy <= 1
                rows.append(dict(metal=metal, model=model, subset=sub, records=int(msk.sum()),
                                 source_blocks=int(len(np.unique(blk[msk]))),
                                 groups=int(df.loc[msk, "soil_id"].nunique()),
                                 accuracy=met["Accuracy"], macroF1=met["MacroF1"],
                                 balanced_acc=met["BalancedAcc"], logloss=met["LogLoss"],
                                 coverage=cov.mean(), mean_set_size=ss.sum(1).mean(),
                                 singleton_pct=100 * (ss.sum(1) == 1).mean(),
                                 F1F2_sensitivity=ss[mob][:, :2].any(1).mean() if mob.any() else np.nan,
                                 F1F2_flag_rate=ss[:, :2].any(1).mean(),
                                 obs_F1F2_share=mob.mean(), pred_F1F2_share=pp[:, :2].sum(1).mean()))
        print(metal, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaps_source_block_masking.csv", index=False)
    print(out[out.subset == "all masked records"].drop(columns="subset").round(3).to_string(index=False))


# ----------------------------------------------------------------------------------- support
def pairs_of(dist_row, sent_row):
    return frozenset((SENT[j], int(sent_row[j])) for j in range(len(SENT)) if not np.isnan(sent_row[j]))


def jaccard_nn(query, refs):
    if not refs:
        return 1.0
    best = 1.0
    for r in refs:
        u = len(query | r)
        d = 1.0 - (len(query & r) / u if u else 1.0)
        if d < best:
            best = d
            if best == 0:
                break
    return best


def mode_support():
    df = base_frame()
    y, els = df["y"].values, df["element"].values
    dist, _, sent = e6.build_context(df, y)
    obs_pairs = [pairs_of(dist[i], sent[i]) for i in range(len(df))]
    obs_panel = [frozenset(e for e, _ in p) for p in obs_pairs]
    # completed cells: rebuild their contexts as in exp19
    at = pd.read_csv(RES / "exp19_atlas_cells.csv")
    soils = df.groupby("soil_id")
    from hm_data import ELEM
    props = soils[SOIL].first()
    desc = df.groupby("element")[ELEM].first()
    aug = at[["soil_id", "element"]].join(props, on="soil_id").join(desc, on="element")
    full = pd.concat([df[["soil_id", "element"] + SOIL + ELEM], aug], ignore_index=True)
    yy = np.concatenate([y, np.zeros(len(aug), int)])
    real = np.r_[np.ones(len(df), bool), np.zeros(len(aug), bool)]
    d2, _, s2 = e6.build_context(full, yy, reveal=real)
    cell_pairs = [pairs_of(d2[i], s2[i]) for i in np.where(~real)[0]]
    cell_panel = [frozenset(e for e, _ in p) for p in cell_pairs]
    # observed two-half coverage sets (exp19 rule) to relate support to reliability
    P_oof = np.load(RES / "exp17_oof.npz")["RFpS_no_total"]
    rng = np.random.default_rng(0)
    us = df["soil_id"].unique()
    half = np.isin(df["soil_id"].values, rng.choice(us, len(us) // 2, replace=False))
    S_oof = np.zeros_like(P_oof, bool)
    for a, b in [(half, ~half), (~half, half)]:
        Qa, qa = e19.mondrian_q_el(P_oof[a], y[a], els[a], 0.10)
        S_oof[b] = e19.sets_el(P_oof[b], els[b], Qa, qa)
    cov = S_oof[np.arange(len(y)), y]
    rows, cell_flags = [], np.zeros(len(at), bool)
    cell_panel_n = np.zeros(len(at), int)
    obs_rows = []
    for m in METALS:
        idx = np.where((els == m) & ~np.isnan(dist[:, 0]))[0]
        refs = [obs_pairs[i] for i in idx]
        ref_groups = df["soil_id"].values[idx]
        from collections import Counter
        panel_counts = Counter(obs_panel[i] for i in idx)
        # leave-own-group-out NN distance among observed records of the metal
        dself = np.array([jaccard_nn(obs_pairs[i], [refs[j] for j in range(len(idx))
                                                     if ref_groups[j] != df.soil_id.values[i]])
                          for i in idx])
        thr = np.quantile(dself, 0.95)
        inside_obs = dself <= thr
        for flag, nm in [(inside_obs, "supported"), (~inside_obs, "unsupported")]:
            if flag.sum():
                yy_, pp_ = y[idx][flag], P_oof[idx][flag]
                obs_rows.append(dict(metal=m, context_support=nm, records=int(flag.sum()),
                                     coverage=cov[idx][flag].mean(),
                                     accuracy=(pp_.argmax(1) == yy_).mean(),
                                     mean_set_size=S_oof[idx][flag].sum(1).mean()))
        k = np.where(at.element.values == m)[0]
        dc = np.array([jaccard_nn(cell_pairs[i], refs) for i in k])
        cell_flags[k] = dc <= thr
        cell_panel_n[k] = [int(panel_counts.get(cell_panel[i], 0)) for i in k]
        sub = at.iloc[k]
        rows.append(dict(metal=m, completed=len(k), context_threshold=thr,
                         context_supported_pct=100 * cell_flags[k].mean(),
                         panel_seen_ge5_pct=100 * (cell_panel_n[k] >= 5).mean(),
                         soil_in_domain_pct=100 * sub.in_domain.mean(),
                         both_pct=100 * (cell_flags[k] & sub.in_domain.values).mean(),
                         neither_pct=100 * (~cell_flags[k] & ~sub.in_domain.values).mean()))
        print(m, flush=True)
    out = pd.DataFrame(rows)
    tot = dict(metal="All seven", completed=len(at), context_threshold=np.nan,
               context_supported_pct=100 * cell_flags.mean(),
               panel_seen_ge5_pct=100 * (cell_panel_n >= 5).mean(),
               soil_in_domain_pct=100 * at.in_domain.mean(),
               both_pct=100 * (cell_flags & at.in_domain.values).mean(),
               neither_pct=100 * (~cell_flags & ~at.in_domain.values).mean())
    out = pd.concat([out, pd.DataFrame([tot])], ignore_index=True)
    out.to_csv(OUT / "support_completed_cells.csv", index=False)
    ob = pd.DataFrame(obs_rows)
    ob.to_csv(OUT / "support_observed_reliability.csv", index=False)
    at2 = at.assign(context_supported=cell_flags, panel_occurrences=cell_panel_n)
    at2.to_csv(OUT / "support_completed_cells_flags.csv", index=False)
    print(out.round(1).to_string(index=False))
    print(ob.round(3).to_string(index=False))


# ------------------------------------------------------------- availability-controlled extras
def mode_screening_avail():
    """Screening comparison with an availability-only base, under property-group and
    reconstructed source-block holdout (same partition logic as exp5b)."""
    c5 = _mod("c5", "05_conformal.py")
    e5b = _mod("e5b", "05b_conformal_calibrated.py")
    df = base_frame()
    y = df["y"].values
    X = df[FEATS].values.astype(float)
    dist, _, sent = e6.build_context(df, y)
    bases = {"context-free": X, "availability only": np.column_stack([X, availability_matrix(df)]),
             "contextual": np.column_stack([X, dist, sent])}
    mob = y <= 1
    rows = []
    for split in ["soil-property group", "reconstructed source block"]:
        g = df["soil_id"].values if split.startswith("soil") else df["block"].values
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
        S = {b: np.zeros((len(y), 4), bool) for b in bases}
        F = {b: np.zeros(len(y), bool) for b in bases}
        sc_all = {b: np.zeros(len(y)) for b in bases}
        for k, (tr, te) in enumerate(folds):
            fit_i, rest = next(GroupShuffleSplit(1, test_size=0.25, random_state=SEED + k).split(X[tr], y[tr], g[tr]))
            fit_i, rest = tr[fit_i], tr[rest]
            t_i, c_i = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED + 10 + k).split(X[rest], y[rest], g[rest]))
            t_i, c_i = rest[t_i], rest[c_i]
            for b, M in bases.items():
                m = e6.lgb().fit(M[fit_i], y[fit_i])
                pt, pc, pe = m.predict_proba(M[t_i]), m.predict_proba(M[c_i]), m.predict_proba(M[te])
                T = e5b.fit_T(pt, y[t_i])
                pc, pe = e5b.temp(pc, T), e5b.temp(pe, T)
                S[b][te] = e5b.contig(c5.build_sets(pc, y[c_i], pe, 0.10)["Mondrian"])
                cal = np.sort(pc[y[c_i] <= 1][:, :2].sum(1))
                kidx = max(int(np.floor(0.05 * (len(cal) + 1))) - 1, 0)
                F[b][te] = pe[:, :2].sum(1) >= cal[kidx]
                sc_all[b][te] = pe[:, :2].sum(1)
            print(split, "fold", k, flush=True)
        for b in bases:
            for rule, flag in [("set rule", S[b][:, :2].any(1)), ("binary 0.95", F[b])]:
                rows.append(dict(split=split, model=b, rule=rule, sensitivity=flag[mob].mean(),
                                 sens_F1=flag[y == 0].mean(), sens_F2=flag[y == 1].mean(),
                                 flag_rate=flag.mean(), AUC=roc_auc_score(mob, sc_all[b])))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "screening_availability.csv", index=False)
    print(out.round(4).to_string(index=False))


def mode_sentinel_presence():
    """Single-sentinel informativeness with a presence-only control (exp6C design, RF)."""
    df = base_frame()
    y, els = df["y"].values, df["element"].values
    X0 = df[FEATS].values.astype(float)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X0, y, df["soil_id"]))
    P0 = np.load(RES / "RF" / "exp6A_oof.npz")["None"]
    rows = []
    for s in SENT:
        vis = els == s
        dist, _, _ = e6.build_context(df, y, vis)
        has = (~np.isnan(dist[:, 0])) & (els != s)
        if has.sum() < 50:
            continue
        Xcls = np.column_stack([X0, dist[:, :4]])
        Xpres = np.column_stack([X0, (~np.isnan(dist[:, 0])).astype(float)])
        Pc = e6.cv_predict(Xcls, y, folds)
        Pp = e6.cv_predict(Xpres, y, folds)
        a = ordinal_metrics(y[has], P0[has])
        b = ordinal_metrics(y[has], Pp[has])
        c = ordinal_metrics(y[has], Pc[has])
        rows.append(dict(sentinel=s, n_rows=int(has.sum()), n_groups=int(df.loc[has, "soil_id"].nunique()),
                         logloss_none=a["LogLoss"], logloss_presence=b["LogLoss"], logloss_class=c["LogLoss"],
                         gain_total=a["LogLoss"] - c["LogLoss"], gain_presence=a["LogLoss"] - b["LogLoss"],
                         gain_class_beyond_presence=b["LogLoss"] - c["LogLoss"],
                         macroF1_none=a["MacroF1"], macroF1_presence=b["MacroF1"], macroF1_class=c["MacroF1"]))
        print(s, round(rows[-1]["gain_total"], 3), round(rows[-1]["gain_class_beyond_presence"], 3), flush=True)
    out = pd.DataFrame(rows).sort_values("gain_class_beyond_presence", ascending=False)
    out.to_csv(OUT / "sentinel_presence_control.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    t0 = time.time()
    mode = sys.argv[1]
    {"trace": mode_trace, "grouping": mode_grouping, "availability": mode_availability,
     "balanced": mode_balanced, "residual": mode_residual, "descriptive": mode_descriptive,
     "screening": mode_screening, "gaps": mode_gaps, "support": mode_support,
     "screening_avail": mode_screening_avail, "sentinel_presence": mode_sentinel_presence}[mode]()
    print(f"done {mode} in {time.time() - t0:.0f}s")
