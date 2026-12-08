"""Phase 10: query free bibliographic APIs (PubMed, Europe PMC, OpenAlex, arXiv) and normalise the records.

Port of [redacted: internal project] `eegbench.q1.literature` (same queries/semantics). Only metadata is collected; screening and
full-text reading are manual and recorded in docs/reports/literature/. Generic client name, no personal contact.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "eeg02-literature-search/1.0 (academic research script)"}
RECORD_FIELDS = ["database", "query_id", "rank", "year", "title", "doi", "venue", "db_id"]


def _get(url: str, retries: int = 3) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def norm_doi(doi: str | None) -> str:
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (doi or "").strip()).lower()


def norm_title(title: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _years(window: dict) -> tuple[int, int]:
    return int(window["from_year"]), int(window["to_year"])


def pubmed(query: str, window: dict | None, max_records: int):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    params = dict(db="pubmed", term=query, retmode="json", retmax=max_records)
    if window:
        params.update(datetype="pdat", mindate=_years(window)[0], maxdate=_years(window)[1])
    res = json.loads(_get(base + "esearch.fcgi?" + urllib.parse.urlencode(params)))
    ids, count = res["esearchresult"]["idlist"], int(res["esearchresult"]["count"])
    recs, raw = [], {"esearch": res}
    if ids:
        time.sleep(0.4)
        summ = json.loads(_get(base + "esummary.fcgi?" + urllib.parse.urlencode(
            dict(db="pubmed", id=",".join(ids), retmode="json"))))
        raw["esummary"] = summ
        for rank, pmid in enumerate(ids, 1):
            d = summ["result"].get(pmid, {})
            doi = next((a["value"] for a in d.get("articleids", []) if a.get("idtype") == "doi"), "")
            recs.append(dict(rank=rank, year=(d.get("pubdate") or "")[:4], title=d.get("title", ""), doi=doi,
                             venue=d.get("fulljournalname", ""), db_id=f"pmid:{pmid}"))
    return count, recs, raw


def europepmc(query: str, window: dict | None, max_records: int):
    q = query if not window else f"({query}) AND (PUB_YEAR:[{_years(window)[0]} TO {_years(window)[1]}])"
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        dict(query=q, format="json", pageSize=min(max_records, 1000), resultType="lite"))
    res = json.loads(_get(url))
    recs = [dict(rank=i, year=r.get("pubYear", ""), title=r.get("title", ""), doi=r.get("doi", ""),
                 venue=r.get("journalTitle", r.get("source", "")), db_id=f"{r.get('source')}:{r.get('id')}")
            for i, r in enumerate(res.get("resultList", {}).get("result", []), 1)]
    return int(res.get("hitCount", 0)), recs, res


def openalex(query: str, window: dict | None, max_records: int):
    params = dict(search=query, per_page=min(max_records, 200), select="id,doi,title,publication_year,primary_location")
    if window:
        params["filter"] = f"publication_year:{_years(window)[0]}-{_years(window)[1]}"
    res = json.loads(_get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))
    recs = []
    for i, r in enumerate(res.get("results", []), 1):
        src = ((r.get("primary_location") or {}).get("source") or {})
        recs.append(dict(rank=i, year=r.get("publication_year", ""), title=r.get("title") or "",
                         doi=norm_doi(r.get("doi")), venue=src.get("display_name", ""), db_id=r.get("id", "")))
    return int(res.get("meta", {}).get("count", 0)), recs, res


def arxiv(query: str, window: dict | None, max_records: int):
    q = query
    if window:
        q += f" AND submittedDate:[{_years(window)[0]}01010000 TO {_years(window)[1]}12312359]"
    xml = _get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        dict(search_query=q, max_results=max_records)))
    ns = {"a": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/",
          "ax": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(xml)
    recs = []
    for i, e in enumerate(root.findall("a:entry", ns), 1):
        doi = e.find("ax:doi", ns)
        recs.append(dict(rank=i, year=(e.findtext("a:published", "", ns))[:4],
                         title=" ".join(e.findtext("a:title", "", ns).split()), doi=doi.text if doi is not None else "",
                         venue="arXiv", db_id="arxiv:" + e.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1]))
    return int(root.findtext("os:totalResults", "0", ns)), recs, {"atom": xml.decode("utf-8", "replace")}


SEARCHERS = {"pubmed": pubmed, "europepmc": europepmc, "openalex": openalex, "arxiv": arxiv}


def query_text(q: dict, db: str) -> str:
    return q.get(db, q["text"])


def dedupe(records: list[dict]) -> list[dict]:
    """Merge records by DOI (else normalised title); keep first-seen fields and list every database/query hit."""
    merged: dict[str, dict] = {}
    for r in records:
        key = "doi:" + norm_doi(r["doi"]) if r["doi"] else "title:" + norm_title(r["title"])
        if key in ("doi:", "title:"):
            continue
        m = merged.setdefault(key, {**r, "hits": set()})
        m["hits"].add(f"{r['database']}/{r['query_id']}")
        for f in ("doi", "venue", "year"):
            m[f] = m[f] or r[f]
    return [{**{k: m[k] for k in ("year", "title", "doi", "venue", "db_id")}, "n_hits": len(m["hits"]),
             "hits": ";".join(sorted(m["hits"]))} for m in merged.values()]
