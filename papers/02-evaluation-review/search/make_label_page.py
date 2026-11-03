"""Build a local, offline labelling page for a calibration round.

Usage: python -I papers/02-evaluation-review/search/make_label_page.py <name>
  <name> = round1 / round2 (calibration) or a screening batch such as
           screen_2018-2020_b1
Reads  search/processed/<name>.csv (or calibration_<name>.csv)
Writes search/processed/<name>.html (gitignored: embeds abstracts)

Open the HTML file in a browser on this machine. Answers are kept in the
browser while you work and saved with "Save CSV", which downloads
<name>_labels.csv (same columns as the input CSV).
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROCESSED = HERE / "processed"

PAGE = r"""<!doctype html><meta charset="utf-8"><title>__ROUND__</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#1d1d1b}
main{max-width:860px;margin:0 auto;padding:20px 16px 80px}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.bar{flex:1;height:8px;background:#ddd;border-radius:4px;min-width:120px}.bar i{display:block;height:100%;background:#2f6f5e;border-radius:4px}
h1{font-size:19px;margin:8px 0}.meta{color:#666;font-size:13px}
.abs{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px 16px;white-space:pre-wrap}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0;align-items:center}
button{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid #bbb;background:#fff;cursor:pointer}
button.on{background:#2f6f5e;color:#fff;border-color:#2f6f5e}button.ex.on{background:#9b2c2c;border-color:#9b2c2c}
.reasons button{padding:6px 10px}textarea{box-sizing:border-box;width:100%;font:inherit;min-height:44px;border-radius:6px;border:1px solid #bbb;padding:6px}
details{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px 12px;margin-top:18px;font-size:13px}
kbd{border:1px solid #bbb;border-bottom-width:2px;border-radius:3px;padding:0 4px;font-size:12px}
.warn{color:#9b2c2c}
</style>
<main>
<header><b id="pos"></b><div class="bar"><i id="prog"></i></div><span id="done" class="meta"></span>
<button id="save">Save CSV</button></header>
<div class="meta" id="meta"></div><h1 id="title"></h1><div class="abs" id="abs"></div>
<div class="row"><button id="inc">Include <kbd>I</kbd></button><button id="exc" class="ex">Exclude <kbd>E</kbd></button>
<label><input type="checkbox" id="unc"> uncertain <kbd>U</kbd></label></div>
<div class="row reasons" id="reasons"></div>
<textarea id="notes" placeholder="notes (optional)"></textarea>
<div class="row"><button id="prev">← Previous</button><button id="next">Next →</button><span id="msg" class="meta"></span></div>
<details><summary>Six questions (stop at the first “no”) · keys: I / E, 1–6 reason, U uncertain, ← →</summary>
<ol><li><b>design</b>: primary study that trains and evaluates a model?</li><li><b>publication</b>: peer-reviewed journal or full conference paper, English?</li>
<li><b>population</b>: human subjects?</li><li><b>input</b>: structural MRI (or images derived from it)?</li><li><b>method</b>: deep neural network?</li>
<li><b>task</b>: classifies AD, dementia stage, or MCI vs another class?</li></ol>When unsure: include and tick uncertain. Full rules: screening_guide.md.</details>
</main>
<script>
const R=__DATA__, ROUND="__ROUND__", KEY="label_"+ROUND, REASONS=["design","publication","population","input","method","task"];
let L={};try{L=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;const $=id=>document.getElementById(id);
REASONS.forEach((r,k)=>{const b=document.createElement("button");b.textContent=(k+1)+" "+r;b.onclick=()=>{set("reason",r);set("inc",0)};b.dataset.r=r;$("reasons").appendChild(b)});
function cur(){return L[R[i].record_id]||(L[R[i].record_id]={inc:"",reason:"",unc:0,notes:""})}
function set(k,v){cur()[k]=v;if(k==="inc"&&v===1)cur().reason="";store();draw()}
function store(){try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){}}
function complete(r){const l=L[r.record_id];return l&&(l.inc===1||(l.inc===0&&l.reason))}
function draw(){const r=R[i],l=cur();$("pos").textContent=(i+1)+" / "+R.length;
const n=R.filter(complete).length;$("prog").style.width=(100*n/R.length)+"%";$("done").textContent=n+" labelled";
$("meta").textContent=[r.year,r.venue,r.record_id].filter(Boolean).join(" · ");$("title").textContent=r.title;$("abs").textContent=r.abstract||"(no abstract)";
$("inc").classList.toggle("on",l.inc===1);$("exc").classList.toggle("on",l.inc===0);$("unc").checked=!!l.unc;$("notes").value=l.notes||"";
document.querySelectorAll("#reasons button").forEach(b=>b.classList.toggle("on",b.dataset.r===l.reason));
$("reasons").style.opacity=l.inc===0?1:.45;$("msg").textContent=l.inc===0&&!l.reason?"pick a reason":"";$("msg").className=l.inc===0&&!l.reason?"meta warn":"meta"}
$("inc").onclick=()=>set("inc",1);$("exc").onclick=()=>set("inc",0);$("unc").onchange=e=>set("unc",e.target.checked?1:0);
$("notes").oninput=e=>{cur().notes=e.target.value;store()};
$("prev").onclick=()=>{if(i>0){i--;draw()}};$("next").onclick=()=>{if(i<R.length-1){i++;draw()}};
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA")return;const k=e.key.toLowerCase();
if(k==="i")set("inc",1);else if(k==="e")set("inc",0);else if(k==="u")set("unc",cur().unc?0:1);
else if(k>="1"&&k<="6"){set("reason",REASONS[+k-1]);set("inc",0)}else if(e.key==="ArrowRight")$("next").click();else if(e.key==="ArrowLeft")$("prev").click()});
const q=v=>'"'+String(v==null?"":v).replace(/"/g,'""')+'"';
$("save").onclick=()=>{const h=["order","record_id","title","abstract","year","venue","include (1/0)","exclusion_reason_if_0","uncertain (1/0)","notes"];
const rows=R.map(r=>{const l=L[r.record_id]||{};return [r.order,r.record_id,r.title,r.abstract,r.year,r.venue,l.inc===""||l.inc==null?"":l.inc,l.reason||"",l.unc?1:0,l.notes||""].map(q).join(",")});
const blob=new Blob(["﻿"+h.map(q).join(",")+"\n"+rows.join("\n")+"\n"],{type:"text/csv"});
const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=ROUND+"_labels.csv";a.click();
const left=R.length-R.filter(complete).length;$("msg").textContent=left?("saved; "+left+" still unlabelled"):"saved — all 100 labelled";};
let first=R.findIndex(r=>!complete(r));i=first<0?0:first;draw();
</script>
"""


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "round1"
    rnd = arg if (PROCESSED / f"{arg}.csv").exists() else f"calibration_{arg}"
    rows = list(csv.DictReader((PROCESSED / f"{rnd}.csv").open(encoding="utf-8")))
    data = [{k: r[k] for k in ["order", "record_id", "title", "abstract", "year", "venue"]} for r in rows]
    js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out = PROCESSED / f"{rnd}.html"
    out.write_text(PAGE.replace("__DATA__", js).replace("__ROUND__", rnd), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
