"""Build manuscript/included.bib from doi.org BibTeX fetched per study (untrusted input dir) + the sheet.

Fetch: for each study, curl -LH "Accept: application/x-bibtex" https://doi.org/<E1_doi> > <dir>/<study_id>.bib
Usage: python -I search/make_included_bib.py <dir> search/labels/extraction.csv manuscript/included.bib
S013 has no DOI; its entry is completed by hand after running (see git history)."""
import csv, re, sys
from pathlib import Path
src, sheet, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
KEEP = ["author", "title", "journal", "booktitle", "year", "volume", "number", "pages", "doi"]
def fields(txt):
    f = {}
    for m in re.finditer(r"(\w+)=\{((?:[^{}]|\{[^{}]*\})*)\}", txt):
        f[m.group(1).lower()] = m.group(2)
    m = re.search(r"\byear=(\d{4})", txt)
    if m: f.setdefault("year", m.group(1))
    return f
def clean(v):
    v = re.sub(r"\s+", " ", v).strip()
    for a, b in [("’", "'"), ("‘", "'"), ("“", "``"), ("”", "''"),
                 ("–", "--"), ("—", "---"), ("‐", "-"), (" ", " ")]:
        v = v.replace(a, b)
    v = re.sub(r"^(\s*and\s+)+|(\s+and\s*)+$", "", v)   # Crossref's empty author slots
    v = re.sub(r"\s+and\s+and\s+", " and ", v)
    v = re.sub(r"(?<!\\)([&%#_$])", r"\\\1", v)
    return v
rows = list(csv.DictReader(open(sheet, encoding="utf-8")))
ents = []
for r in rows:
    sid = r["study_id"]; p = src / f"{sid}.bib"
    if p.exists() and p.stat().st_size > 0:
        txt = p.read_text(encoding="utf-8", errors="replace")
        typ = re.match(r"\s*@(\w+)", txt).group(1).lower()
        f = fields(txt)
    else:
        typ = "article" if r["E1_venue_type"] == "journal" else "inproceedings"
        f = {"title": r["title"], "year": r["E1_year"], ("journal" if typ == "article" else "booktitle"): r["E1_venue"],
             "author": "{Anonymous}"}
    if typ not in ("article", "inproceedings"):
        typ = "article" if "journal" in f else "inproceedings"
    if typ == "inproceedings" and "booktitle" not in f:
        f["booktitle"] = f.pop("journal", r["E1_venue"])
    f["title"] = "{" + f.get("title", r["title"]) + "}"
    body = ",\n".join(f"  {k} = {{{clean(f[k]) if k != 'title' else clean(f[k])}}}" for k in KEEP if k in f)
    ents.append(f"@{typ}{{inc{sid},\n{body}\n}}")
Path(out).write_text("% Included studies, from doi.org metadata (Crossref) on 2026-11-05; keys inc<study_id>.\n\n" + "\n\n".join(ents) + "\n", encoding="utf-8")
print(len(ents))
