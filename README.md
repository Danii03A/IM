# Utility-scale electricity storage · Innovation Management

**Which storage technologies and patent owners should Enel prioritize for utility-scale deployment, and which company merits a partnership or acquisition review?** Team 12 uses PATSTAT DOCDB families to trace sector growth, identify competitors, compare established portfolio strength with recent technological potential, and recommend a partner for technical diligence.

## Reproduce the analysis

Use **CPython 3.12**. From the repository root, create a virtual environment and install the versions used for the cleaned-extract run.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

The last command runs Steps 1–6 in order, starting with the final Step 0 family extract. It regenerates the analysis tables and figures under `outputs/PROD/` and stops on the first failure. Each script locates the repository from its own file path. From another working directory, use the absolute path to the runner or script. Figures render without a display or Jupyter kernel. Rerunning writes the same output paths.

### Inputs for the cleaned-extract run

Place the following files from **one PROD extraction** directly in `outputs/PROD/`.

| File | Purpose |
| --- | --- |
| `step0_utility_scale_storage_dataset.csv` or `dataset.csv` | One row per selected DOCDB family. The longer filename takes precedence if both exist. |
| `applications.csv.gz`, `applicants.csv.gz` | Member applications, filing offices, dates, grants and applicant identities. |
| `patent_citation_edges.csv.gz` | Publication dates, citation provenance and links between distinct families. |
| `manual_labels_300.csv`, `validation_split.csv` | Step 3 checks the stationary relevance screen against the Step 0 manual review. |
| `patstat_first_ever_psn.csv.gz` | Include the cached all-field history to reproduce the first-time patentee results. Missing history produces unknown classifications. |

The family and validation CSVs use semicolons. The compressed input tables use commas. Keep bulk PATSTAT extracts local when refreshing data. This repository already tracks some historical extracts. New raw extracts and regenerated outputs are ignored by default.

### Run individual steps

Run these commands in sequence when rebuilding from cleaned data. Paths in the output column are relative to `outputs/PROD/`.

| Command | Analysis | Key outputs |
| --- | --- | --- |
| `python src/sector.py` | Sector volumes, classifications, growth, geography and protection | `step1/tables/window_growth.csv`, `subclass_credit.csv` and four figures under `step1/figures/` |
| `python src/landscape.py` | Applicant harmonization, concentration, entry, retention and company shortlist | `step2/tables/family_entity_links.csv`, `entry_by_category.csv`, `step3_company_shortlist.csv`, plus `step2/step2_manifest.json` |
| `python src/present_score.py` | Focused mature cohorts, four present-strength dimensions, ranking sensitivity and uncertainty | `step3/tables/step4_handoff.csv`, `panel_families.csv`, `rank_checks.csv` |
| `python src/future_score.py` | Time-separated publication signals, impact prediction, recipe and validation | `step4/step5_handoff.csv`, `family_bootstrap.csv`, `validation.csv` |
| `python src/quadrant.py` | Median-split quadrant, placement uncertainty and alternative future scores | `step5/quadrant_positions.csv`, `quadrant_sensitivity.csv`, `magic_quadrant.png` |
| `python src/analysis.py` | Shortlist, specialization, deployment reach and Enel overlap | `step6/tables/core_competences.csv`, `technology_specialization.csv`, `step6/figures/` |

Step 1's notebook displays its tables and plots inline. Its script also exports seven tables and the four plots for use outside Jupyter. Steps 2–6 use the notebook export layouts. Company handoffs use the harmonized `entity` key, and family-level joins use `docdb_family_id`.

### Rebuild the cleaned extract on TIP

A fresh extraction requires an authorized **EPO TIP / PATSTAT PROD** environment, its platform-provided `epo.tipdata` client, and access to the configured embedding model. The single requirements file includes the extraction and embedding packages. Retain the platform's compatible SQLAlchemy version. For a fresh run, archive the previous extraction directory first. Preparation refuses to overwrite an existing review.

```bash
python -m pip install -r requirements.txt
python src/extraction.py prepare --env PROD
# Complete manual_label in outputs/PROD/manual_labels_300.csv.
python src/extraction.py finalize --env PROD
python run_all.py
```

`prepare` saves the scored pool, member extracts, citation edges, review sample and extraction manifest. `finalize` can run offline from `pre_similarity_scored.csv.gz`, `manual_labels_300.csv` and `run_config.json`. It validates the checkpoint and review IDs, calibrates the similarity and margin grid, evaluates the held-out labels, and writes the family dataset and validation tables. Keep all auxiliary extracts when transferring the dataset. The all-field applicant history is a separate cache. With TIP access, `ENABLE_PATSTAT_EXTRA=1 python src/landscape.py` can obtain it if absent. Step 3 attempts live first-publication, family-member and blocking-citation lookups on TIP. Offline it logs their omission and uses the citing-document date. Live database updates can change these diagnostics.

### Interactive extraction

Open [Step 0](notebooks/step0.ipynb) in Jupyter from the repository root or the notebooks directory. Its query, model revision, anchors and calibration settings are embedded in the notebook. The command-line scripts read their settings from `config/sector.yaml`.

With the original checkpoint, manifest and completed review in place, Run All reproduces the calibration, holdout and final dataset offline. In a fresh TIP workspace, run through the manual-review section, label the sample, then continue with the validation cells. Use a separate output directory for a fresh extraction. The supplied [Step 3](notebooks/step3.ipynb) records a TIP run, so its live citation diagnostics may differ from an offline run.

## Repository and configuration

| Location | Role |
| --- | --- |
| `config/sector.yaml` | Step 0 retrieval and embedding settings, CPC and keyword lists, manual sample and threshold grid. The `analysis` section holds SQL, date windows, tagging rules, applicant rules, eligibility thresholds, scoring weights, model settings and uncertainty parameters. Existing notebook configuration remains available. |
| `notebooks/step0.ipynb` through `step6.ipynb` | Executed analysis, methodological discussion and interpretation. |
| `src/` | Standalone Python entry points. |
| `run_all.py` | Ordered analysis run from cleaned PROD extracts. |
| `outputs/PROD/` | Input extracts at the top level and step-specific handoffs, tables and figures below. |

Use the same configuration and extraction snapshot across steps. Changing the retrieval scope requires new extracts. Changes to date windows must respect the publication cutoff and the observation horizon required by each outcome. Steps 3–6 consume earlier handoffs, so rerun downstream steps after changing a selection or scoring parameter.

## Main results

- **Sector.** The cleaned sample contains 63,352 DOCDB families and 98,402 applications. Of these, 42,144 families fall in complete priority cohorts through 2023. Family volume rose from 9,678 in 2016–2019 to 21,524 in 2020–2023. ENABLING inventions accounted for 8,679 of the 11,846 additional families.
- **Present strength.** Step 3 uses 5,129 focused families from 2010–2018 as the sector denominator. ESS Tech leads the nine-firm panel at 87.22 points, based on 12 mature families. Volume, influence, grant success and geographical reach carry weights of 20%, 30%, 20% and 30%.
- **Future potential.** For the 2021–2022 publication cohort, Sungrow has the highest panel mean predicted probability of exceptional three-year citation impact, 28.93% across 29 families. Panasonic IP Management has no scored recent family and remains unplaced.
- **Decision for Enel.** General Electric is the Leader, with a present score of 79.07 and a future estimate of 22.71% based on three recent families. Enel has eight distinct families in the broader dataset and zero inside the focused perimeter. Step 6 recommends a pilot partnership with the verified holder of GE's relevant rights, conditional on title, freedom-to-operate and operating checks. Sungrow is the integration alternative. The thin recent GE sample matters when interpreting the quadrant.

The technical appendix accompanies the submission separately. GE Vernova is a prospective engineering contact for the site pilot, subject to rights verification. See its [Supernode project](https://www.gevernova.com/news/press-releases/ge-vernova-supports-quinbrook-deliver-all-three-stages-one-australias-largest).

For the underlying evidence, read the [sector notebook](notebooks/step1.ipynb), [Magic Quadrant](notebooks/step5.ipynb) and [strategic recommendation](notebooks/step6.ipynb).
