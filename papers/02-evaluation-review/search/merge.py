"""Merge and deduplicate the Paper 2 database exports.

Input:  search/raw/<source>/*.ris for sources
        scopus, web_of_science, ieee_xplore (main search) and
        supplementary_scopus, supplementary_web_of_science,
        supplementary_ieee_xplore (dataset-name search).
Output: search/processed/records.csv      full records for ASReview (gitignored:
                                          contains licensed abstracts)
        search/records_index.csv          identifiers only (committed)
        search/prisma_counts.json         identification counts (committed)
        search/known_item_recall.csv      validation check (committed)

Deduplication: two records are the same study if their DOIs match, or if
their normalised titles match (>= 30 characters) and publication years differ
by at most 1 (online-first vs issue year). Matches are merged transitively;
the kept record is the one with the longest abstract, and the sources of all
merged records are listed.

Usage: python -I papers/02-evaluation-review/search/merge.py
"""

import collections
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROCESSED = HERE / "processed"
SOURCES = ["scopus", "web_of_science", "ieee_xplore",
           "supplementary_scopus", "supplementary_web_of_science", "supplementary_ieee_xplore"]
KNOWN = HERE.parent / "known_items.csv"


def parse_ris(path):
    recs, cur, last = [], collections.defaultdict(list), None
    for line in path.open(encoding="utf-8-sig", errors="replace"):
        line = line.rstrip("\r\n")
        m = re.match(r"^([A-Z][A-Z0-9])  - ?(.*)$", line)
        if m:
            tag, val = m.groups()
            if tag == "ER":
                recs.append(cur)
                cur, last = collections.defaultdict(list), None
                continue
            cur[tag].append(val.strip())
            last = tag
        elif line.strip() and last:
            cur[last][-1] += " " + line.strip()
    return recs


def first(r, *tags):
    for t in tags:
        if r.get(t):
            return r[t][0]
    return ""


def norm_doi(s):
    m = re.search(r"10\.\d{4,9}/\S+", s or "")
    return m.group(0).lower().rstrip(".,;") if m else ""


def norm_title(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def to_row(r, source, file):
    year = re.search(r"(19|20)\d{2}", first(r, "PY", "Y1", "DA"))
    return {
        "title": first(r, "TI", "T1"),
        "abstract": " ".join(r.get("AB", [])),
        "authors": "; ".join(r.get("AU", []) or r.get("A1", [])),
        "year": int(year.group(0)) if year else None,
        "venue": first(r, "T2", "JO", "JF", "SO"),
        "type": first(r, "TY"),
        "doi": norm_doi(first(r, "DO") or " ".join(r.get("UR", []))),
        "keywords": "; ".join(r.get("KW", [])),
        "source": source,
        "file": file,
    }


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def main():
    rows, counts = [], {}
    for src in SOURCES:
        files = sorted((RAW / src).glob("*.ris"))
        n = 0
        for f in files:
            for r in parse_ris(f):
                rows.append(to_row(r, src, f.name))
                n += 1
        counts[src] = {"files": len(files), "records": n}

    uf = UnionFind(len(rows))
    by_doi, by_title = {}, collections.defaultdict(list)
    for i, r in enumerate(rows):
        if r["doi"]:
            if r["doi"] in by_doi:
                uf.union(i, by_doi[r["doi"]])
            else:
                by_doi[r["doi"]] = i
        t = norm_title(r["title"])
        if len(t) >= 30:
            for j in by_title[t]:
                yi, yj = r["year"], rows[j]["year"]
                if yi is None or yj is None or abs(yi - yj) <= 1:
                    uf.union(i, j)
            by_title[t].append(i)

    groups = collections.defaultdict(list)
    for i in range(len(rows)):
        groups[uf.find(i)].append(i)

    out = []
    for members in groups.values():
        keep = max(members, key=lambda i: (len(rows[i]["abstract"]), rows[i]["doi"] != ""))
        r = dict(rows[keep])
        r["sources"] = ";".join(sorted({rows[i]["source"] for i in members}))
        r["n_merged"] = len(members)
        if not r["doi"]:
            r["doi"] = next((rows[i]["doi"] for i in members if rows[i]["doi"]), "")
        out.append(r)
    out.sort(key=lambda r: (r["year"] or 0, norm_title(r["title"])))
    for k, r in enumerate(out, 1):
        key = r["doi"] or norm_title(r["title"])
        r["record_id"] = f"R{k:05d}-{hashlib.sha1(key.encode()).hexdigest()[:6]}"

    # Records outside the date range are kept for transparency but flagged.
    for r in out:
        r["in_date_range"] = int(r["year"] is not None and r["year"] >= 2018)

    PROCESSED.mkdir(exist_ok=True)
    full_cols = ["record_id", "title", "abstract", "authors", "year", "venue", "type", "doi",
                 "keywords", "sources", "n_merged", "in_date_range"]
    with (PROCESSED / "records.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=full_cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    idx_cols = ["record_id", "year", "doi", "title", "sources", "n_merged", "in_date_range"]
    with (HERE / "records_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=idx_cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(out)

    main_srcs = {"scopus", "web_of_science", "ieee_xplore"}
    only_supp = sum(1 for r in out if not (set(r["sources"].split(";")) & main_srcs))
    prisma = {
        "identified_per_source": counts,
        "identified_total": len(rows),
        "duplicates_removed": len(rows) - len(out),
        "unique_records": len(out),
        "unique_added_by_supplementary_only": only_supp,
        "unique_before_2018_flagged": sum(1 for r in out if not r["in_date_range"]),
        "unique_without_abstract": sum(1 for r in out if not r["abstract"].strip()),
        "unique_without_doi": sum(1 for r in out if not r["doi"]),
        "ieee_identified_by_database": 3151,
        "ieee_note": "top 1,500 of 3,151 by IEEE relevance rank exported (protocol v0.5 deviation)",
    }
    (HERE / "prisma_counts.json").write_text(json.dumps(prisma, indent=2) + "\n")

    # Known-item recall.
    doi_of = {r["doi"]: r for r in out if r["doi"]}
    title_of = {norm_title(r["title"])[:60]: r for r in out}
    rec = []
    for k in csv.DictReader(KNOWN.open()):
        if k["decision"] != "include":
            continue
        hit = doi_of.get(k["doi"].lower()) or title_of.get(norm_title(k["title"])[:60])
        rec.append({"local_id": k["local_id"], "role": k["role"], "doi": k["doi"],
                    "found": int(hit is not None),
                    "record_id": hit["record_id"] if hit else "",
                    "sources": hit["sources"] if hit else ""})
    with (HERE / "known_item_recall.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rec)
    val = [r for r in rec if r["role"] == "validation"]
    print(json.dumps(prisma, indent=2))
    print(f"validation recall: {sum(r['found'] for r in val)}/{len(val)}")
    for r in rec:
        print(f"  {r['local_id']:>3} {r['role']:<10} {'found' if r['found'] else 'MISSING'} {r['sources']}")


if __name__ == "__main__":
    main()
