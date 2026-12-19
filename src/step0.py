"""Production family retrieval and semantic selection for Team 12."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "config/sector.yaml").open(encoding="utf-8") as configuration_file:
    CONFIG = yaml.safe_load(configuration_file)
CURRENT_YEAR = CONFIG["CURRENT_YEAR"]
CSV_SEP = CONFIG["CSV_SEP"]
START_YEAR = CONFIG["START_YEAR"]
MODEL_ID = CONFIG["MODEL_ID"]
BATCH_SIZE = CONFIG["BATCH_SIZE"]
DB_CHUNK = CONFIG["DB_CHUNK"]
N_SAMPLE = CONFIG["N_SAMPLE"]
RANDOM_SEED = CONFIG["RANDOM_SEED"]
SIMILARITY_GRID = CONFIG["SIMILARITY_GRID"]
MARGIN_GRID = CONFIG["MARGIN_GRID"]
CPC_DIRECT = CONFIG["CPC_DIRECT"]
CPC_BROAD_STORAGE = CONFIG["CPC_BROAD_STORAGE"]
CPC_GRID_CONTEXT = CONFIG["CPC_GRID_CONTEXT"]
SECTOR_KEYWORDS = CONFIG["SECTOR_KEYWORDS"]
ANCHORS_PHYSICAL_PLANT = CONFIG["ANCHORS_PHYSICAL_PLANT"]
ANCHORS_GRID_SOFTWARE = CONFIG["ANCHORS_GRID_SOFTWARE"]
ANCHORS_OUT_OF_SCOPE = CONFIG["ANCHORS_OUT_OF_SCOPE"]
def configure_environment(environment):
    """Use one PATSTAT environment for both the database and output paths."""
    if environment not in {"TEST", "PROD"}:
        raise ValueError(f"Unknown PATSTAT environment: {environment!r}. Choose TEST or PROD.")
    global PATSTAT_ENV, AUDIT_DIR, CHECKPOINT, REVIEW_FILE
    PATSTAT_ENV = environment
    AUDIT_DIR = ROOT / "outputs" / environment
    CHECKPOINT = AUDIT_DIR / "pre_similarity_scored.csv.gz"
    REVIEW_FILE = AUDIT_DIR / "manual_labels_300.csv"


configure_environment(CONFIG["PATSTAT_ENV"])


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def citation_counts(edges):
    backward = edges.groupby("citing_fam").cited_fam.nunique().reset_index(name="backward_citations")
    forward = edges.groupby("cited_fam").citing_fam.nunique().reset_index(name="forward_citations")
    return backward, forward

def prepare():
    from sqlalchemy import func, or_, and_, case

    from epo.tipdata.patstat import PatstatClient
    from epo.tipdata.patstat.database.models import (
        TLS201_APPLN,
        TLS202_APPLN_TITLE,
        TLS203_APPLN_ABSTR,
        TLS206_PERSON,
        TLS207_PERS_APPLN,
        TLS224_APPLN_CPC,
    )
    from sentence_transformers import SentenceTransformer, util

    def cpc_condition(prefixes):
        symbol = func.replace(TLS224_APPLN_CPC.cpc_class_symbol, " ", "")
        return or_(*[symbol.like(prefix + "%") for prefix in prefixes])

    def keyword_condition(column):
        return or_(*[func.lower(column).like("%" + kw + "%") for kw in SECTOR_KEYWORDS])

    def chunks(values, size=DB_CHUNK):
        for i in range(0, len(values), size):
            yield values[i:i + size]
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if REVIEW_FILE.exists():
        raise FileExistsError(f"Prepared run exists in {AUDIT_DIR}. Use finalize or archive this directory for a fresh extraction.")
    patstat = PatstatClient(env=PATSTAT_ENV)
    db = patstat.orm()
    def read_query(query):
        rows = db.execute(query.statement)
        return pd.DataFrame(rows.fetchall(), columns=list(rows.keys()))

    direct = cpc_condition(CPC_DIRECT)
    broad = cpc_condition(CPC_BROAD_STORAGE)
    grid = cpc_condition(CPC_GRID_CONTEXT)

    cpc_flags = (
        db.query(
            TLS224_APPLN_CPC.appln_id.label("appln_id"),
            func.max(case((direct, 1), else_=0)).label("direct"),
            func.max(case((broad, 1), else_=0)).label("broad"),
            func.max(case((grid, 1), else_=0)).label("grid"),
        )
        .filter(or_(direct, broad, grid))
        .group_by(TLS224_APPLN_CPC.appln_id).subquery()
    )

    english_title = and_(TLS201_APPLN.appln_id == TLS202_APPLN_TITLE.appln_id,
                         TLS202_APPLN_TITLE.appln_title_lg == "en")
    english_abstract = and_(TLS201_APPLN.appln_id == TLS203_APPLN_ABSTR.appln_id,
                            TLS203_APPLN_ABSTR.appln_abstract_lg == "en")

    query = (
        db.query(TLS201_APPLN.docdb_family_id)
        .outerjoin(TLS202_APPLN_TITLE, english_title)
        .outerjoin(TLS203_APPLN_ABSTR, english_abstract)
        .outerjoin(cpc_flags, TLS201_APPLN.appln_id == cpc_flags.c.appln_id)
        .filter(
            TLS201_APPLN.ipr_type == "PI",
            TLS201_APPLN.docdb_family_id > 0,
            TLS201_APPLN.earliest_filing_year >= START_YEAR,
            TLS201_APPLN.earliest_filing_year <= CURRENT_YEAR,
            or_(
                cpc_flags.c.direct == 1,
                and_(cpc_flags.c.broad == 1, cpc_flags.c.grid == 1),
                keyword_condition(TLS202_APPLN_TITLE.appln_title),
                keyword_condition(TLS203_APPLN_ABSTR.appln_abstract),
            ),
        )
        .distinct()
    )
    family_ids = sorted(read_query(query)["docdb_family_id"].astype(int).unique().tolist())
    print(f"Candidate DOCDB families: {len(family_ids):,}")
    if not family_ids:
        raise ValueError("No candidates in this PATSTAT environment.")

    app_parts = []
    for ids in chunks(family_ids):
        q = (
            db.query(
                TLS201_APPLN.appln_id, TLS201_APPLN.docdb_family_id,
                TLS201_APPLN.appln_auth, TLS201_APPLN.appln_filing_year,
                TLS201_APPLN.earliest_filing_year, TLS201_APPLN.earliest_publn_year,
                TLS201_APPLN.earliest_publn_date, TLS201_APPLN.granted, TLS202_APPLN_TITLE.appln_title,
                TLS202_APPLN_TITLE.appln_title_lg, TLS203_APPLN_ABSTR.appln_abstract,
                TLS203_APPLN_ABSTR.appln_abstract_lg,
            )
            .outerjoin(TLS202_APPLN_TITLE, english_title)
            .outerjoin(TLS203_APPLN_ABSTR, english_abstract)
            .filter(TLS201_APPLN.docdb_family_id.in_(ids), TLS201_APPLN.ipr_type == "PI")
        )
        app_parts.append(read_query(q))
    df_apps = pd.concat(app_parts, ignore_index=True)
    del app_parts
    assert df_apps["docdb_family_id"].nunique() == len(family_ids)
    print(f"Family member applications: {df_apps['appln_id'].nunique():,}")
    from sqlalchemy.orm import aliased
    from epo.tipdata.patstat.database.models import (
        TLS211_PAT_PUBLN,
        TLS212_CITATION,
    )

    app_dfs, cpc_dfs, cit_dfs = [], [], []

    # Aliases for citing and cited patent publications
    p_citing = aliased(TLS211_PAT_PUBLN)
    p_cited = aliased(TLS211_PAT_PUBLN)
    a_from = aliased(TLS201_APPLN)
    a_to = aliased(TLS201_APPLN)

    if not df_apps.empty:

        appln_ids = [
            int(x) for x in df_apps["appln_id"].unique()
        ]

        print("[3/5] Estrazione Applicants, CPC completi e Citazioni...")

        for chunk in chunks(appln_ids):

            # 1. Applicants
            q_app = (
                db.query(
                    TLS207_PERS_APPLN.appln_id,
                    TLS206_PERSON.person_id, TLS206_PERSON.psn_sector, TLS206_PERSON.han_name,
                    TLS206_PERSON.psn_name,
                    TLS206_PERSON.person_name,
                    TLS206_PERSON.person_ctry_code,
                )
                .join(
                    TLS206_PERSON,
                    TLS207_PERS_APPLN.person_id
                    == TLS206_PERSON.person_id
                )
                .filter(
                    TLS207_PERS_APPLN.appln_id.in_(chunk),
                    TLS207_PERS_APPLN.applt_seq_nr > 0
                )
            )

            app_dfs.append(
                read_query(q_app)
            )

            # 2. CPC codes
            q_cpc = (
                db.query(
                    TLS224_APPLN_CPC.appln_id,
                    TLS224_APPLN_CPC.cpc_class_symbol,
                )
                .filter(
                    TLS224_APPLN_CPC.appln_id.in_(chunk)
                )
            )

            cpc_dfs.append(
                read_query(q_cpc)
            )

            # 3. Forward and backward citations
            q_cit = (
                db.query(
                    p_citing.appln_id.label("citing_appln_id"),
                    p_cited.appln_id.label("cited_appln_id"),
                    a_from.docdb_family_id.label("citing_fam"),
                    a_to.docdb_family_id.label("cited_fam"),
                    p_citing.publn_date.label("citing_publn_date"),
                    p_cited.publn_date.label("cited_publn_date"),
                    TLS212_CITATION.citn_origin,
                )
                .select_from(TLS212_CITATION)
                .join(
                    p_citing,
                    TLS212_CITATION.pat_publn_id
                    == p_citing.pat_publn_id
                )
                .join(
                    p_cited,
                    TLS212_CITATION.cited_pat_publn_id
                    == p_cited.pat_publn_id
                )
                .join(a_from, a_from.appln_id == p_citing.appln_id)
                .join(a_to, a_to.appln_id == p_cited.appln_id)
                .filter(
                    or_(
                        p_citing.appln_id.in_(chunk),
                        p_cited.appln_id.in_(chunk),
                    )
                )
                .distinct()
            )

            cit_dfs.append(
                read_query(q_cit)
            )


    # Merge results
    df_applicants = (
        pd.concat(app_dfs, ignore_index=True).drop_duplicates()
        if app_dfs
        else pd.DataFrame()
    )

    df_cpcs = (
        pd.concat(cpc_dfs, ignore_index=True).drop_duplicates()
        if cpc_dfs
        else pd.DataFrame()
    )

    df_cit = (
        pd.concat(cit_dfs, ignore_index=True).drop_duplicates()
        if cit_dfs
        else pd.DataFrame(
            columns=["citing_appln_id", "cited_appln_id"]
        )
    )

    del app_dfs, cpc_dfs, cit_dfs
    db.close()
    # Extraction summary
    print(f"Applicant records: {len(df_applicants):,}")
    print(f"CPC records: {len(df_cpcs):,}")
    print(f"Citation pairs: {len(df_cit):,}")
    if not df_applicants.empty:
        df_applicants["clean_applicant"] = (
            df_applicants["han_name"]
            .replace("", np.nan)
            .fillna(df_applicants["psn_name"].replace("", np.nan))
            .fillna(df_applicants["person_name"])
            .fillna("UNKNOWN")
            .str.upper()
            .str.strip()
        )
        app_grp = df_applicants.groupby("appln_id").agg(
            applicants=("clean_applicant", lambda x: " | ".join(sorted(set(x)))),
            applicant_countries=("person_ctry_code", lambda x: " | ".join(sorted(set(c for c in x if pd.notna(c) and c)))),
        ).reset_index()
        df_apps = df_apps.merge(app_grp, on="appln_id", how="left")
    else:
        df_apps["applicants"], df_apps["applicant_countries"] = None, None

    if not df_cpcs.empty:
        cpc_grp = df_cpcs.groupby("appln_id")["cpc_class_symbol"].apply(
            lambda x: " | ".join(sorted(set(s.replace(" ", "") for s in x.dropna())))
        ).reset_index(name="cpc_list")
        df_apps = df_apps.merge(cpc_grp, on="appln_id", how="left")
    else:
        df_apps["cpc_list"] = ""

    df_edges = df_cit.loc[df_cit.citing_fam.gt(0) & df_cit.cited_fam.gt(0) &
                          df_cit.citing_fam.ne(df_cit.cited_fam)].copy()
    df_edges.to_csv(AUDIT_DIR / "patent_citation_edges.csv.gz", index=False)
    bwd_fam, fwd_fam = citation_counts(df_edges)
    df_applicants.to_csv(AUDIT_DIR / "applicants.csv.gz", index=False)
    df_apps.drop(columns=["appln_title","appln_abstract"]).to_csv(AUDIT_DIR / "applications.csv.gz",index=False)

    def union_values(values):
        return " | ".join(sorted({v for text in values.dropna() for v in text.split(" | ") if v}))

    df_apps["priority_year_clean"] = df_apps["earliest_filing_year"].replace(9999, np.nan)
    df_apps["earliest_publn_year_clean"] = df_apps["earliest_publn_year"].replace(9999, np.nan)
    df_apps["full_text"] = (
        df_apps["appln_title"].fillna("") + ". " + df_apps["appln_abstract"].fillna("")
    ).str.strip()
    df_apps["has_title"] = df_apps["appln_title"].fillna("").str.strip().str.len() > 0
    df_apps["has_abstract"] = df_apps["appln_abstract"].fillna("").str.strip().str.len() > 0
    df_apps["auth_prio"] = df_apps["appln_auth"].isin(["WO", "EP", "US"])
    df_apps["text_len"] = df_apps["full_text"].str.len()

    meta = df_apps.groupby("docdb_family_id", as_index=False).agg(
        earliest_priority_year=("priority_year_clean", "min"),
        earliest_publn_year=("earliest_publn_year_clean", "min"),
        family_size=("appln_id", "nunique"),
        filing_offices=("appln_auth",union_values),
        office_count=("appln_auth",lambda offices: offices[offices.ne("WO")].nunique()),
        is_granted=("granted", lambda x: int((x == "Y").any())),
        cpc_codes=("cpc_list", union_values),
        applicants=("applicants", union_values),
        countries=("applicant_countries", union_values),
    )
    outside = ~meta.earliest_priority_year.between(START_YEAR, CURRENT_YEAR)
    meta.loc[outside].to_csv(AUDIT_DIR / "outside_family_window.csv.gz", index=False)
    n_outside = int(outside.sum())
    meta = meta.loc[~outside].copy()
    representatives = (
        df_apps.loc[df_apps["has_abstract"]]
        .sort_values(["docdb_family_id", "has_title", "auth_prio", "text_len", "appln_id", "full_text"],
                     ascending=[True, False, False, False, True, True])
        .drop_duplicates("docdb_family_id")
        [["docdb_family_id", "appln_id", "appln_title", "appln_abstract", "full_text"]]
        .rename(columns={"appln_id": "representative_appln_id", "appln_title": "title",
                         "appln_abstract": "abstract"})
    )

    df_families = meta.merge(representatives, on="docdb_family_id", how="inner", validate="one_to_one")
    n_no_english = len(meta) - len(df_families)
    df_families = (
        df_families.merge(bwd_fam, left_on="docdb_family_id", right_on="citing_fam", how="left")
        .drop(columns=["citing_fam"])
        .merge(fwd_fam, left_on="docdb_family_id", right_on="cited_fam", how="left")
        .drop(columns=["cited_fam"])
    )
    df_families[["backward_citations", "forward_citations"]] = (
        df_families[["backward_citations", "forward_citations"]].fillna(0).astype(int)
    )
    df_families["is_truncated_lag"] = df_families["earliest_priority_year"] >= (CURRENT_YEAR - 2)

    # Grid-connected microgrids and vehicle-to-grid can be relevant. Let text scoring decide.
    df_families = df_families.sort_values("docdb_family_id").reset_index(drop=True)
    meta.loc[~meta.docdb_family_id.isin(df_families.docdb_family_id)].to_csv(
        AUDIT_DIR / "families_without_usable_english.csv.gz",index=False)
    assert df_families["docdb_family_id"].is_unique

    # Keep original text/case; no lead-only storage keyword gate and no BMS/converter veto.
    text_clean = df_families["full_text"].str.replace(r"\s+", " ", regex=True).str.strip()

    flow = pd.DataFrame({
        "stage": [
            "retrieved",
            "outside family window",
            "no usable English abstract",
        
            "semantic pool"
        ],
        "families": [
            len(family_ids),
            n_outside,
            n_no_english,
        
            len(df_families)
        ],
    })
    flow.to_csv(AUDIT_DIR / "retrieval_flow.csv", sep=CSV_SEP, index=False)
    print(flow)
    if df_families.empty:
        raise ValueError("No usable English abstracts after cleaning.")
    from huggingface_hub import snapshot_download
    model_path = snapshot_download(MODEL_ID, revision=CONFIG.get("MODEL_REVISION", "main"))
    model = SentenceTransformer(model_path)
    print("Model:", MODEL_ID, "| max tokens:", model.max_seq_length)
    anchor_sets = {
        "sim_physical_plant": ANCHORS_PHYSICAL_PLANT,
        "sim_grid_software": ANCHORS_GRID_SOFTWARE,
        "sim_out_of_scope": ANCHORS_OUT_OF_SCOPE,
    }
    anchor_embeddings = {
        name: model.encode(values, convert_to_tensor=True, normalize_embeddings=True)
        for name, values in anchor_sets.items()
    }
    scores = {name: [] for name in anchor_sets}
    from tqdm.auto import tqdm
    texts = text_clean.tolist()
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Encoding families"):
        emb = model.encode(texts[start:start+BATCH_SIZE], batch_size=BATCH_SIZE,
                           convert_to_tensor=True, normalize_embeddings=True,
                           show_progress_bar=False)
        for name, refs in anchor_embeddings.items():
            scores[name].extend(util.cos_sim(emb, refs).max(dim=1).values.cpu().numpy())
    for name, values in scores.items():
        df_families[name] = np.asarray(values, dtype=np.float32)

    df_families["physical_margin"] = df_families["sim_physical_plant"] - df_families["sim_out_of_scope"]
    df_families["software_margin"] = df_families["sim_grid_software"] - df_families["sim_out_of_scope"]
    EXPORT_COLS = [
        "docdb_family_id",
        "representative_appln_id",
        "earliest_priority_year",
        "earliest_publn_year",
        "is_truncated_lag",
        "family_size",
        "filing_offices", "office_count",
        "is_granted",
        "backward_citations",
        "forward_citations",
        "applicants",
        "countries",
        "cpc_codes",
        "title",
        "abstract",
        "sim_physical_plant",
        "sim_grid_software",
        "sim_out_of_scope",
    ]


    pool = df_families[EXPORT_COLS + ["physical_margin", "software_margin"]].copy()
    assert pool["docdb_family_id"].notna().all() and pool["docdb_family_id"].is_unique
    assert np.isfinite(pool[list(scores)]).all().all()
    pool.to_csv(CHECKPOINT, index=False)
    # Save run configuration and file identity so old labels cannot silently be reused.
    checkpoint_hash = checksum(CHECKPOINT)
    run_config = {
        "model_revision": Path(model_path).name, "patstat_env": PATSTAT_ENV, "model": MODEL_ID, "start_year": START_YEAR,
        "current_year": CURRENT_YEAR, "cpc_direct": CPC_DIRECT,
        "cpc_broad_storage": CPC_BROAD_STORAGE, "cpc_grid_context": CPC_GRID_CONTEXT,
        "keywords": SECTOR_KEYWORDS, "domain_exclusion": None,
        "anchor_sets": anchor_sets, "sample_size": N_SAMPLE, "random_seed": RANDOM_SEED,
        "checkpoint_sha256": checkpoint_hash,
    }
    (AUDIT_DIR / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(f"Saved {len(pool):,} scored families: {CHECKPOINT}")
    print(pool[list(scores) + ["physical_margin", "software_margin"]].quantile([0, .1, .25, .5, .75, .9, 1]))

    review_cols = ["docdb_family_id", "representative_appln_id", "title", "abstract", "cpc_codes"]
    review = (pool.sort_values("docdb_family_id")
              .sample(n=min(N_SAMPLE, len(pool)), random_state=RANDOM_SEED)[review_cols]
              .fillna("").reset_index(drop=True))
    review["manual_label"] = ""
    review["notes"] = ""
    review.to_csv(REVIEW_FILE, sep=CSV_SEP, index=False, encoding="utf-8")

    print(f"Manual review: {len(review)} unique families -> {REVIEW_FILE}")
    if len(review) < N_SAMPLE:
        print("Fewer than 300 families: run on a larger environment before calibration.")
def threshold_masks(data, min_similarity, min_margin):
    physical = ((data["sim_physical_plant"] >= min_similarity)
                & (data["physical_margin"] >= min_margin))
    software = ((data["sim_grid_software"] >= min_similarity)
                & (data["software_margin"] >= min_margin))
    return physical, software

def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"accuracy": (tp+tn)/len(y), "precision": precision, "recall": recall,
            "f1": f1, "balanced_accuracy": (recall+specificity)/2,
            "TP": tp, "FP": fp, "TN": tn, "FN": fn}

def calibrate(pool, review, sim_grid, margin_grid, seed=42):
    if len(review) != N_SAMPLE or not review["docdb_family_id"].is_unique:
        raise ValueError("Exactly 300 unique reviewed families are required.")
    if not pool["docdb_family_id"].is_unique:
        raise ValueError("Checkpoint family IDs are not unique.")
    labels = review["manual_label"].str.strip().str.upper()
    if not labels.isin(["CORE", "ENABLING", "OUT_OF_SCOPE"]).all():
        raise ValueError("Complete all 300 labels using CORE, ENABLING or OUT_OF_SCOPE.")
    expected_ids = set(pool.sort_values("docdb_family_id").sample(n=N_SAMPLE, random_state=seed)["docdb_family_id"])
    if set(review["docdb_family_id"]) != expected_ids:
        raise ValueError("Review IDs do not match the checkpoint's deterministic sample.")
    review_cols = ["docdb_family_id", "representative_appln_id", "title", "abstract", "cpc_codes"]
    expected = pool.loc[pool["docdb_family_id"].isin(expected_ids), review_cols].sort_values("docdb_family_id")
    actual = review[review_cols].sort_values("docdb_family_id")
    if not expected.fillna("").astype(str).reset_index(drop=True).equals(
        actual.fillna("").astype(str).reset_index(drop=True)
    ):
        raise ValueError("Review texts do not match checkpoint; do not reuse labels for changed records.")
    data = review[["docdb_family_id"]].assign(y=labels.isin(["CORE", "ENABLING"]).astype(int))
    data = data.merge(pool, on="docdb_family_id", validate="one_to_one").sort_values("docdb_family_id")
    if len(data) != N_SAMPLE or data["y"].value_counts().reindex([0,1], fill_value=0).min() < 3:
        raise ValueError("Both classes need at least three examples for a stratified holdout.")
    train, test = train_test_split(data, test_size=N_SAMPLE // 3, random_state=seed, stratify=data["y"])
    if train["y"].nunique() != 2 or test["y"].nunique() != 2:
        raise ValueError("Both classes must be represented in both subsets.")
    rows = []
    for sim, margin in product(sim_grid, margin_grid):
        p, sw = threshold_masks(train, sim, margin)
        all_p, all_sw = threshold_masks(pool, sim, margin)
        n_accepted = int((all_p | all_sw).sum())
        rows.append({"min_similarity": sim, "min_margin": margin,
                     **metrics(train["y"], p | sw), "n_accepted": n_accepted,
                     "retention_rate": n_accepted / len(pool)})
    results = pd.DataFrame(rows).sort_values(
        ["f1", "balanced_accuracy", "precision", "min_similarity", "min_margin"],
        ascending=[False, False, False, True, True]).reset_index(drop=True)
    best = results.iloc[0]
    p, sw = threshold_masks(test, best["min_similarity"], best["min_margin"])
    holdout = pd.DataFrame([{"min_similarity": best["min_similarity"],
                             "min_margin": best["min_margin"],
                             **metrics(test["y"], p | sw), "n_holdout": len(test)}])
    split = pd.concat([train[["docdb_family_id"]].assign(split="calibration"),
                       test[["docdb_family_id"]].assign(split="holdout")])
    return results, holdout, split


def finalize():
    run_config = json.loads((AUDIT_DIR / "run_config.json").read_text())
    if run_config["patstat_env"] != PATSTAT_ENV:
        raise ValueError(f"Checkpoint manifest belongs to {run_config['patstat_env']}, expected {PATSTAT_ENV}.")
    if checksum(CHECKPOINT) != run_config["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since preparation.")
    pool = pd.read_csv(CHECKPOINT, keep_default_na=False, low_memory=False)
    review = pd.read_csv(REVIEW_FILE, sep=CSV_SEP, keep_default_na=False,
                         dtype={"docdb_family_id": pool["docdb_family_id"].dtype})
    results, holdout, split = calibrate(pool, review, SIMILARITY_GRID, MARGIN_GRID, RANDOM_SEED)
    results.to_csv(AUDIT_DIR / "grid_results.csv", sep=CSV_SEP, index=False)
    holdout.to_csv(AUDIT_DIR / "holdout_metrics.csv", sep=CSV_SEP, index=False)
    split.to_csv(AUDIT_DIR / "validation_split.csv", sep=CSV_SEP, index=False)
    selected = {"min_similarity": float(results.iloc[0]["min_similarity"]),
                "min_margin": float(results.iloc[0]["min_margin"])}

    selected["checkpoint_sha256"] = run_config["checkpoint_sha256"]
    (AUDIT_DIR / "selected_thresholds.json").write_text(json.dumps(selected, indent=2))
    print("Calibration grid (200 families):")
    print(results)
    print("Held-out evaluation of selected configuration (100 families):")
    print(holdout)
    accept_physical, accept_software = threshold_masks(
        pool, selected["min_similarity"], selected["min_margin"]
    )
    mask_final = accept_physical | accept_software
    df_final_out = (
        pool.loc[mask_final].drop(columns=["physical_margin", "software_margin"])
        .assign(_sort_key=lambda d: d[["sim_physical_plant", "sim_grid_software"]].max(axis=1))
        .sort_values(["_sort_key","docdb_family_id"], ascending=[False, True])
        .drop(columns="_sort_key").reset_index(drop=True)
    )
    OUTPUT_FILE = AUDIT_DIR / "step0_utility_scale_storage_dataset.csv"
    df_final_out.to_csv(OUTPUT_FILE, sep=CSV_SEP, index=False, encoding="utf-8")
    print("Selected thresholds:", selected["min_similarity"], selected["min_margin"])
    print("Physical only:", int((accept_physical & ~accept_software).sum()))
    print("Software only:", int((accept_software & ~accept_physical).sum()))
    print("Both:", int((accept_physical & accept_software).sum()))
    print("Rejected:", int((~mask_final).sum()))
    print(f"Final dataset: {len(df_final_out):,} / {len(pool):,} -> {OUTPUT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "finalize"])
    parser.add_argument("--env", choices=["TEST", "PROD"], default=CONFIG["PATSTAT_ENV"],
                        help="PATSTAT environment and output directory (default: %(default)s)")
    args = parser.parse_args()
    configure_environment(args.env)
    print(f"PATSTAT {PATSTAT_ENV} | {AUDIT_DIR}")
    if args.stage == "prepare":
        prepare()
    else:
        finalize()
