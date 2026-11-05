"""Build a local page for the reviewer to verify the full-text proposals.

Usage: python -I papers/02-evaluation-review/search/make_verify_page.py
       python -I papers/02-evaluation-review/search/make_verify_page.py merge <downloaded csv>
Reads  search/labels/fulltext_<period>.csv (both periods)
Writes search/processed/fulltext_verify.html (gitignored)

The page lists every full-text decision with its evidence, uncertain ones
first. For each, click Confirm or Override (new decision, reason, note).
"Save CSV" downloads fulltext_verify.csv; `merge` writes the reviewer's
answers into the verified_by_reviewer / override_note columns and, on an
override, the decision and reason.
"""

import csv
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = HERE / "labels"
PERIODS = ["2018-2020", "2021-2026"]
REASONS = ["design", "publication", "population", "input", "method", "task",
           "duplicate", "not retrievable"]

PAGE = r"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Full-text verification</title>
<style>
body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#1d1d1b}
main{max-width:980px;margin:0 auto;padding:16px 16px 80px}
header{position:sticky;top:0;background:#f6f6f4;padding:8px 0;border-bottom:1px solid #ddd;display:flex;gap:10px;flex-wrap:wrap;align-items:center;z-index:2}
button,select,input{font:inherit}button{padding:4px 10px;border-radius:6px;border:1px solid #bbb;background:#fff;cursor:pointer}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;margin:10px 0}
.card.ok{border-left:6px solid #2f6f5e}.card.ov{border-left:6px solid #b5452f}
.t{font-weight:600}.m{color:#666;font-size:12.5px}.tag{display:inline-block;padding:0 6px;border-radius:4px;font-size:12px;margin-right:4px}
.inc{background:#dcefe6}.exc{background:#f6dcd6}.unc{background:#fbe9b7}.smp{background:#dde6f6}
.ev{margin:6px 0;white-space:pre-wrap}.ov-f{display:none;gap:6px;flex-wrap:wrap;margin-top:6px}.card.ov .ov-f{display:flex}
h2{font-size:16px;margin:22px 0 4px}
</style>
<main><header><b>Full-text verification</b><span id="prog"></span>
<label><input type="checkbox" id="hide"> hide done</label>
<button id="allnr">Confirm all "not retrievable"</button><button id="save">Save CSV</button></header>
<div id="list"></div></main>
<script>
const ROWS=__ROWS__, REASONS=__REASONS__, KEY='ftverify_v1';
let st={};try{st=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const put=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){};prog()};
const groups=[['Uncertain (check these first)',r=>r.unc],['Eligible, in the sample',r=>!r.unc&&r.elig==='1'&&r.smp==='1'],
 ['Eligible, not in the sample (drawn after the stratum reached 50)',r=>!r.unc&&r.elig==='1'&&r.smp!=='1'],
 ['Excluded',r=>!r.unc&&r.elig!=='1'&&r.reason!=='not retrievable'],['Not retrievable',r=>!r.unc&&r.reason==='not retrievable']];
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function render(){let h='';for(const[g,f]of groups){const rs=ROWS.filter(f);if(!rs.length)continue;h+=`<h2>${g} (${rs.length})</h2>`;
 for(const r of rs){const s=st[r.id]||{},cls=s.v==='1'?'ok':s.v==='0'?'ov':'';
 h+=`<div class="card ${cls}" data-id="${r.id}"><div class="t">${esc(r.period)} #${esc(r.pos)} · ${esc(r.title)}</div>
 <div class="m">${esc(r.year)} · ${esc(r.venue)} · <a href="${esc(r.doi)}" target="_blank">${esc(r.doi)}</a></div>
 <div><span class="tag ${r.elig==='1'?'inc':'exc'}">${r.elig==='1'?'INCLUDE':'EXCLUDE: '+esc(r.reason)}</span>${r.unc?'<span class="tag unc">uncertain</span>':''}${r.smp==='1'?'<span class="tag smp">in sample</span>':''}</div>
 <div class="ev"><b>Evidence:</b> ${esc(r.ev)}${r.notes?'\n<b>Notes:</b> '+esc(r.notes):''}</div>
 <button data-a="1">Confirm</button> <button data-a="0">Override</button>
 <div class="ov-f"><select data-f="elig"><option value="">new decision…</option><option value="1">include</option><option value="0">exclude</option></select>
 <select data-f="reason"><option value="">reason…</option>${REASONS.map(x=>`<option${s.reason===x?' selected':''}>${x}</option>`).join('')}</select>
 <input data-f="note" placeholder="why" size="40" value="${esc(s.note||'')}"></div></div>`}}
 document.getElementById('list').innerHTML=h;
 document.querySelectorAll('[data-f=elig]').forEach(e=>{const s=st[e.closest('.card').dataset.id]||{};e.value=s.elig||''});hide();prog()}
function prog(){const d=ROWS.filter(r=>st[r.id]&&st[r.id].v).length,o=ROWS.filter(r=>st[r.id]&&st[r.id].v==='0').length;
 document.getElementById('prog').textContent=`${d} / ${ROWS.length} done · ${o} overridden`}
function hide(){const on=document.getElementById('hide').checked;document.querySelectorAll('.card').forEach(c=>{c.style.display=on&&(st[c.dataset.id]||{}).v==='1'?'none':''})}
document.addEventListener('click',e=>{const a=e.target.dataset.a;if(a===undefined)return;const c=e.target.closest('.card'),id=c.dataset.id;
 st[id]=Object.assign(st[id]||{},{v:a});c.className='card '+(a==='1'?'ok':'ov');put();if(a==='1')setTimeout(hide,250)});
document.addEventListener('change',e=>{const f=e.target.dataset.f;if(!f)return;const id=e.target.closest('.card').dataset.id;st[id]=Object.assign(st[id]||{},{[f]:e.target.value});put()});
document.addEventListener('input',e=>{if(e.target.dataset.f!=='note')return;const id=e.target.closest('.card').dataset.id;st[id]=Object.assign(st[id]||{},{note:e.target.value});try{localStorage.setItem(KEY,JSON.stringify(st))}catch(x){}});
document.getElementById('hide').onchange=hide;
document.getElementById('allnr').onclick=()=>{ROWS.filter(r=>r.reason==='not retrievable'&&!r.unc).forEach(r=>{st[r.id]=Object.assign(st[r.id]||{},{v:'1'})});put();render()};
document.getElementById('save').onclick=()=>{const q=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const L=['period,position,record_id,verified,new_eligible,new_reason,override_note'].concat(ROWS.map(r=>{const s=st[r.id]||{};
 return[r.period,r.pos,r.rid,s.v||'',s.v==='0'?s.elig||'':'',s.v==='0'?s.reason||'':'',s.v==='0'?s.note||'':''].map(q).join(',')}));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([L.join('\n')+'\n'],{type:'text/csv'}));a.download='fulltext_verify.csv';a.click()};
render();
</script>
"""


def rows():
    out = []
    for p in PERIODS:
        for r in csv.DictReader(open(LABELS / f"fulltext_{p}.csv", encoding="utf-8")):
            out.append({
                "id": f"{p}:{r['position']}", "period": p, "pos": r["position"],
                "rid": r["record_id"], "year": r["year"], "title": r["title"],
                "venue": r["venue"], "doi": r["doi_link"],
                "elig": r["eligible (1/0)"].strip(), "reason": r["reason_if_0"].strip(),
                "unc": r["uncertain (1/0)"].strip() == "1",
                "smp": r["in_sample (1/0)"].strip(),
                "ev": r["evidence"], "notes": r["notes"],
            })
    return out


def build():
    data = json.dumps(rows(), ensure_ascii=False).replace("</", "<\\/")
    html = PAGE.replace("__ROWS__", data).replace("__REASONS__", json.dumps(REASONS))
    out = HERE / "processed" / "fulltext_verify.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}")


def merge(path):
    ans = {(a["period"], a["position"]): a
           for a in csv.DictReader(open(path, encoding="utf-8"))}
    today = date.today().isoformat()
    for p in PERIODS:
        f = LABELS / f"fulltext_{p}.csv"
        recs = list(csv.DictReader(open(f, encoding="utf-8")))
        fields = list(recs[0].keys())
        n = o = 0
        for r in recs:
            a = ans.get((p, r["position"]))
            if not a or a["verified"] not in ("0", "1"):
                continue
            assert a["record_id"] == r["record_id"], (p, r["position"])
            n += 1
            if a["verified"] == "1":
                r["verified_by_reviewer (1/0)"] = "1"
            else:
                o += 1
                r["verified_by_reviewer (1/0)"] = "0"
                old = f"proposed eligible={r['eligible (1/0)']} reason={r['reason_if_0'] or '-'}"
                if a["new_eligible"] in ("0", "1"):
                    r["eligible (1/0)"] = a["new_eligible"]
                    r["reason_if_0"] = a["new_reason"] if a["new_eligible"] == "0" else ""
                r["override_note"] = f"{today}: {a['override_note']} ({old})"
        with open(f, "w", encoding="utf-8", newline="") as h:
            w = csv.DictWriter(h, fieldnames=fields)
            w.writeheader()
            w.writerows(recs)
        print(f"{p}: {n} answered, {o} overridden")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "merge":
        merge(sys.argv[2])
    else:
        build()
