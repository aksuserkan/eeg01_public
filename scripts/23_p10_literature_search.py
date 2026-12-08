"""Phase 10: run the logged queries (configs/literature.yaml); save counts and screening candidates.

Outputs: docs/reports/literature/search_runs/<UTC date>/{search_counts.csv, screening_candidates.csv,
new_since_[redacted: internal project].csv, search_meta.json}; raw API responses under <data_root>/logs/literature/<UTC date>/ (large).
new_since_[redacted: internal project].csv = candidates (2023-2026) not among the [redacted: internal project] Q1 run's 951 screened records (DOI/title match).
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from eeg02.config import data_root, docs_root, load_config  # noqa: E402
from eeg02.literature import RECORD_FIELDS, SEARCHERS, dedupe, norm_doi, norm_title, query_text  # noqa: E402
from eeg02.train import git_info  # noqa: E402

[redacted: internal project]_CAND = Path("[redacted: local path]/results/q1_extension/20261027T103208Z_e532cf0_e4e845cefdfb/"
                  "literature/screening_candidates.csv")
cfg = load_config()
code = Path(cfg["paths"]["code_root"])
lcfg = yaml.safe_load((code / "configs" / "literature.yaml").read_text())
stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
out = docs_root(cfg) / "reports" / "literature" / "search_runs" / stamp
raw_dir = data_root(cfg) / "logs" / "literature" / stamp
out.mkdir(parents=True, exist_ok=True); raw_dir.mkdir(parents=True, exist_ok=True)
counts, records = [], []
for qid, q in lcfg["queries"].items():
    for db in lcfg["databases"]:
        text = query_text(q, db)
        row = dict(query_id=qid, database=db, query=text)
        try:
            n_win, recs, raw = SEARCHERS[db](text, lcfg["window"], lcfg["max_records"]); time.sleep(1.0)
            n_all, _, _ = SEARCHERS[db](text, None, 1); time.sleep(1.0)
            row.update(n_window=n_win, n_all_years=n_all, n_saved=len(recs), error="")
            records += [dict(database=db, query_id=qid, **r) for r in recs]
            (raw_dir / f"{qid}__{db}.json").write_text(json.dumps(raw, ensure_ascii=False))
        except Exception as e:  # reported, not hidden
            row.update(n_window=None, n_all_years=None, n_saved=0, error=f"{type(e).__name__}: {e}")
        counts.append(row)
        print(f"{qid:26s} {db:10s} window={row['n_window']} all={row['n_all_years']} {row['error']}", flush=True)
pd.DataFrame(counts).to_csv(out / "search_counts.csv", index=False)
cand = pd.DataFrame(dedupe(records)).sort_values(["n_hits", "year"], ascending=False)
cand.to_csv(out / "screening_candidates.csv", index=False)
old = pd.read_csv([redacted: internal project]_CAND)
old_keys = {norm_doi(d) for d in old.doi.fillna("") if d} | {norm_title(t) for t in old.title.fillna("")}
new = cand[[not ((norm_doi(d) and norm_doi(d) in old_keys) or norm_title(t) in old_keys)
            for d, t in zip(cand.doi.fillna(""), cand.title.fillna(""))]]
new.to_csv(out / "new_since_[redacted: internal project].csv", index=False)
(out / "search_meta.json").write_text(json.dumps(dict(
    searched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), git=git_info(cfg),
    window=lcfg["window"], n_records=len(records), n_unique=len(cand), n_new_vs_[redacted: internal project]=len(new),
    [redacted: internal project]_baseline=str([redacted: internal project]_CAND), raw_dir=str(raw_dir),
    not_queried={"Scopus": "subscription required", "Web of Science": "subscription required",
                 "IEEE Xplore": "API key required"}), indent=2))
print(f"{len(cand)} unique, {len(new)} new vs [redacted: internal project] -> {out}")
