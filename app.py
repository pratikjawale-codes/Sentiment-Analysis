from __future__ import annotations

import csv
import io
import os

from flask import Flask, jsonify, render_template_string, request

from src.sentiment_analysis.train import (
    analyze_batch,
    analyze_with_model,
    get_cached_model,
)

app = Flask(__name__)

HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#0d101b">
  <title>Sentiment Studio · Hybrid NLP Analyzer</title>
  <style>
    :root{
      color-scheme:dark;
      --bg:#0d101b;
      --panel:#161a2b;
      --panel-2:#101423;
      --muted:#9aa3b8;
      --ink:#f4f6fc;
      --line:#2b3248;
      --accent:#a996ff;
      --pos:#5ce0b2;
      --neg:#ff7e93;
      --neu:#b7a7ff;
    }
    *{box-sizing:border-box}
    body{
      margin:0;
      min-height:100vh;
      background:
        radial-gradient(ellipse at 12% 0%,#39305e 0,transparent 38%),
        radial-gradient(ellipse at 95% 92%,#16434b 0,transparent 34%),
        var(--bg);
      color:var(--ink);
      font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
    }
    main{width:min(100% - 32px,860px);margin:0 auto;padding:48px 0 56px}
    .topbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px}
    .brand{display:flex;align-items:center;gap:11px;color:#c9bdff;font-size:13px;font-weight:700;letter-spacing:.13em;text-transform:uppercase}
    .mark{display:grid;width:34px;height:34px;place-items:center;border:1px solid #7160b8;border-radius:11px;background:#282342;font-size:18px}
    .model-pill{padding:6px 12px;border:1px solid var(--line);border-radius:999px;background:#141828;color:var(--muted);font-size:12px}
    .model-pill strong{color:#81ddcf}
    h1{margin:24px 0 8px;font-size:clamp(34px,7vw,56px);line-height:1.04;letter-spacing:-.045em}
    h1 span{color:#b8aaff}
    .intro{max-width:600px;margin:0;color:var(--muted);font-size:16px}
    .tabs{display:inline-flex;gap:6px;margin-top:28px;padding:5px;border:1px solid var(--line);border-radius:14px;background:var(--panel-2)}
    .tab{border:0;border-radius:10px;padding:9px 16px;background:transparent;color:var(--muted);font:inherit;font-size:13px;font-weight:650;cursor:pointer;transition:.15s}
    .tab.active{background:#282342;color:#fff}
    .card{
      margin-top:16px;
      padding:clamp(20px,4vw,30px);
      border:1px solid #ffffff16;
      border-radius:22px;
      background:#161a2bea;
      box-shadow:0 24px 80px #0006;
      backdrop-filter:blur(12px);
    }
    .controls-top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px}
    label{font-size:13px;font-weight:650;color:#d8dbea}
    select{
      padding:7px 12px;border:1px solid var(--line);border-radius:10px;
      background:var(--panel-2);color:var(--ink);font:inherit;font-size:13px;outline:none;
    }
    textarea{
      display:block;width:100%;min-height:150px;resize:vertical;padding:16px;
      border:1px solid var(--line);border-radius:14px;outline:none;
      background:var(--panel-2);color:var(--ink);font:inherit;line-height:1.6;
      transition:border-color .2s,box-shadow .2s;
    }
    textarea:focus{border-color:#9885ff;box-shadow:0 0 0 3px #9885ff26}
    textarea::placeholder{color:#6d768c}
    .row{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-top:12px;color:var(--muted);font-size:13px}
    .btn{
      border:0;border-radius:12px;padding:11px 18px;
      background:linear-gradient(110deg,#b8aaff,#81ddcf);color:#141623;
      font:inherit;font-size:13px;font-weight:750;cursor:pointer;transition:transform .15s,filter .15s;
    }
    .btn:hover{transform:translateY(-1px);filter:brightness(1.07)}
    .btn:disabled{opacity:.6;cursor:wait}
    .btn-ghost{background:transparent;border:1px solid var(--line);color:var(--ink)}
    .examples{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:18px}
    .examples span{color:var(--muted);font-size:12px}
    .chip{padding:6px 11px;border:1px solid var(--line);border-radius:999px;background:transparent;color:#d8dbea;font:inherit;font-size:12px;cursor:pointer}
    .chip:hover{border-color:#9483e6;color:#fff}
    .panel{display:none;margin-top:18px;padding:20px;border:1px solid var(--line);border-radius:16px;background:var(--panel-2)}
    .panel.show{display:block;animation:pop .25s ease-out}
    .result-top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px}
    .badge{display:inline-flex;align-items:center;gap:8px;font-size:20px;font-weight:750;text-transform:capitalize}
    .badge:before{content:"";width:10px;height:10px;border-radius:50%;background:currentColor;box-shadow:0 0 14px currentColor}
    .positive{color:var(--pos)}.negative{color:var(--neg)}.neutral{color:var(--neu)}
    .meta{color:var(--muted);font-size:13px}
    .track{height:7px;margin-top:14px;overflow:hidden;border-radius:10px;background:#2b3248}
    .fill{width:0;height:100%;border-radius:inherit;background:linear-gradient(90deg,var(--neg),var(--neu),var(--pos));transition:width .45s}
    .probs{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:16px}
    .prob-box{padding:10px 12px;border:1px solid var(--line);border-radius:12px;background:#141828}
    .prob-box small{display:block;color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em}
    .prob-box strong{font-size:16px}
    .tokens{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
    .tok{padding:4px 10px;border-radius:999px;font-size:12px;border:1px solid var(--line);background:#161b2d}
    .tok.pos{border-color:#5ce0b255;color:var(--pos)}
    .tok.neg{border-color:#ff7e9355;color:var(--neg)}
    .stats-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:16px}
    .stat{padding:12px;border:1px solid var(--line);border-radius:12px;background:#141828}
    .stat small{display:block;color:var(--muted);font-size:11px;text-transform:uppercase}
    .stat strong{font-size:18px}
    table{width:100%;border-collapse:collapse;font-size:13px}
    th,td{padding:10px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
    th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase}
    .error{margin-top:12px;color:#ff9ca8;font-size:13px}
    .hidden{display:none}
    footer{margin-top:24px;color:#798198;font-size:12px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px}
    @keyframes pop{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
    @media(max-width:600px){
      .probs,.stats-grid{grid-template-columns:1fr 1fr}
      .row{flex-direction:column-reverse;align-items:stretch}
      .btn{width:100%}
    }
  </style>
</head>
<body>
<main>
  <div class="topbar">
    <div class="brand"><span class="mark">✳</span> Sentiment Studio</div>
    <div class="model-pill" id="model-pill">ML Engine: <strong>Loading…</strong></div>
  </div>
  <h1>Read the <span>feeling.</span></h1>
  <p class="intro">Hybrid negation-aware lexicon + TF-IDF Logistic Regression analyzer with token attribution and batch CSV scoring.</p>

  <div class="tabs" role="tablist">
    <button class="tab active" data-tab="single" type="button">Single Text</button>
    <button class="tab" data-tab="batch" type="button">Batch / CSV</button>
  </div>

  <section class="card" id="tab-single">
    <form id="form">
      <div class="controls-top">
        <label for="text">Your text</label>
        <select id="mode" aria-label="Analysis engine">
          <option value="hybrid">Engine: Hybrid (Lexicon + ML)</option>
          <option value="lexicon">Engine: Negation-Aware Lexicon</option>
          <option value="ml">Engine: TF-IDF + Logistic Regression</option>
        </select>
      </div>
      <textarea id="text" maxlength="5000" placeholder="“The support team was kind, but the wait was frustrating…”" required></textarea>
      <div class="row">
        <span id="count">0 / 5,000</span>
        <button class="btn" id="submit" type="submit">Analyze sentiment →</button>
      </div>
    </form>
    <div class="examples">
      <span>Try:</span>
      <button class="chip" type="button" data-text="The staff were incredibly helpful and friendly.">Helpful service</button>
      <button class="chip" type="button" data-text="I'm not happy with the long delay and rude support.">Negated praise</button>
      <button class="chip" type="button" data-text="The onboarding was easy, but the pricing feels overpriced.">Mixed contrast</button>
      <button class="chip" type="button" data-text="The package arrived today at noon.">Neutral tone</button>
    </div>

    <section id="result" class="panel" aria-live="polite">
      <div class="result-top">
        <span id="badge" class="badge"></span>
        <span id="confidence" class="meta"></span>
      </div>
      <div class="track"><div id="fill" class="fill"></div></div>
      <div class="probs" id="probs"></div>
      <div class="tokens" id="tokens"></div>
    </section>
    <div id="error" class="error" role="alert"></div>
  </section>

  <section class="card hidden" id="tab-batch">
    <div class="controls-top">
      <label for="batch-text">Paste lines (one review/tweet per line) or upload a CSV</label>
      <input type="file" id="csv-file" accept=".csv,.txt" style="color:var(--muted);font-size:12px">
    </div>
    <textarea id="batch-text" placeholder="I love this airline and the crew was amazing.&#10;The flight was delayed and I missed my connection.&#10;The package arrived today at noon."></textarea>
    <div class="row">
      <span class="meta" id="batch-count">0 lines</span>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="btn btn-ghost hidden" id="export-csv" type="button">Download CSV</button>
        <button class="btn" id="batch-submit" type="button">Run batch analysis →</button>
      </div>
    </div>
    <section id="batch-result" class="panel">
      <div class="stats-grid" id="batch-stats"></div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Text</th><th>Sentiment</th><th>Confidence</th><th>Score</th></tr></thead>
          <tbody id="batch-rows"></tbody>
        </table>
      </div>
    </section>
    <div id="batch-error" class="error" role="alert"></div>
  </section>

  <footer>
    <span>Runs locally · No text is stored or sent externally</span>
    <span>By Pratik Jawale · MIT License</span>
  </footer>
</main>
<script>
  const tabs=document.querySelectorAll('.tab'),singleCard=document.querySelector('#tab-single'),batchCard=document.querySelector('#tab-batch');
  tabs.forEach(t=>t.addEventListener('click',()=>{
    tabs.forEach(x=>x.classList.remove('active'));
    t.classList.add('active');
    const isSingle=t.dataset.tab==='single';
    singleCard.classList.toggle('hidden',!isSingle);
    batchCard.classList.toggle('hidden',isSingle);
  }));

  fetch('/model-info').then(r=>r.json()).then(d=>{
    const cv=d.cv_accuracy!=null?`${Math.round(d.cv_accuracy*100)}% CV`:`${Math.round(d.accuracy*100)}% Acc`;
    document.querySelector('#model-pill').innerHTML=`TF-IDF + LogReg: <strong>${cv}</strong> (${d.dataset_size} samples)`;
  }).catch(()=>{});

  const form=document.querySelector('#form'),input=document.querySelector('#text'),mode=document.querySelector('#mode'),
    count=document.querySelector('#count'),result=document.querySelector('#result'),badge=document.querySelector('#badge'),
    confidence=document.querySelector('#confidence'),fill=document.querySelector('#fill'),probsEl=document.querySelector('#probs'),
    tokensEl=document.querySelector('#tokens'),error=document.querySelector('#error'),submit=document.querySelector('#submit');

  input.addEventListener('input',()=>count.textContent=`${input.value.length.toLocaleString()} / 5,000`);
  document.querySelectorAll('.chip').forEach(btn=>btn.addEventListener('click',()=>{
    input.value=btn.dataset.text;input.dispatchEvent(new Event('input'));input.focus();
  }));

  form.addEventListener('submit',async e=>{
    e.preventDefault();error.textContent='';result.classList.remove('show');
    submit.disabled=true;submit.textContent='Analyzing…';
    try{
      const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:input.value,mode:mode.value})});
      const d=await r.json();
      if(!r.ok)throw Error(d.error||'Could not analyze text.');
      badge.className=`badge ${d.sentiment}`;badge.textContent=d.sentiment;
      confidence.textContent=`${d.confidence}% confidence · score ${d.score} · ${d.engine}`;
      fill.style.width=`${d.confidence}%`;
      probsEl.innerHTML='';
      if(d.probabilities){
        for(const cls of ['positive','neutral','negative']){
          const pct=Math.round((d.probabilities[cls]||0)*100);
          probsEl.innerHTML+=`<div class="prob-box"><small>${cls}</small><strong class="${cls}">${pct}%</strong></div>`;
        }
      }
      tokensEl.innerHTML='';
      if(d.tokens&&d.tokens.length){
        d.tokens.forEach(t=>{
          const cls=t.contribution>=0?'pos':'neg';
          const tag=`${t.negated?'negated ':''}${t.boosted?'boosted ':''}`.trim();
          tokensEl.innerHTML+=`<span class="tok ${cls}">${t.token} (${t.contribution>0?'+':''}${t.contribution})${tag?` · ${tag}`:''}</span>`;
        });
      }else{
        tokensEl.innerHTML='<span class="meta">No strong lexicon polarity tokens detected; scored via ML context.</span>';
      }
      result.classList.add('show');
    }catch(err){error.textContent=err.message||'Request failed.';}
    finally{submit.disabled=false;submit.textContent='Analyze sentiment →';}
  });

  const batchText=document.querySelector('#batch-text'),csvFile=document.querySelector('#csv-file'),
    batchCount=document.querySelector('#batch-count'),batchBtn=document.querySelector('#batch-submit'),
    exportBtn=document.querySelector('#export-csv'),batchResult=document.querySelector('#batch-result'),
    batchStats=document.querySelector('#batch-stats'),batchRows=document.querySelector('#batch-rows'),
    batchError=document.querySelector('#batch-error');
  let lastBatch=[];

  const updateBatchCount=()=>{
    const lines=batchText.value.split(/\\r?\\n/).filter(l=>l.trim()).length;
    batchCount.textContent=`${lines} line${lines===1?'':'s'}`;
  };
  batchText.addEventListener('input',updateBatchCount);

  csvFile.addEventListener('change',async e=>{
    const file=e.target.files[0];if(!file)return;
    const raw=await file.text();
    const lines=raw.split(/\\r?\\n/).map(l=>l.trim()).filter(Boolean);
    if(file.name.toLowerCase().endsWith('.csv')&&lines.length>1){
      const start=lines[0].toLowerCase().startsWith('text')?1:0;
      batchText.value=lines.slice(start).map(l=>l.replace(/^"|"$/g,'').split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/)[0].replace(/^"|"$/g,'')).join('\\n');
    }else{
      batchText.value=lines.join('\\n');
    }
    updateBatchCount();
  });

  batchBtn.addEventListener('click',async()=>{
    batchError.textContent='';batchResult.classList.remove('show');exportBtn.classList.add('hidden');
    const texts=batchText.value.split(/\\r?\\n/).map(l=>l.trim()).filter(Boolean);
    if(!texts.length){batchError.textContent='Please enter at least one line of text.';return;}
    batchBtn.disabled=true;batchBtn.textContent='Scoring…';
    try{
      const r=await fetch('/batch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({texts,mode:mode.value})});
      const d=await r.json();
      if(!r.ok)throw Error(d.error||'Batch analysis failed.');
      lastBatch=d.results||[];
      batchStats.innerHTML=`
        <div class="stat"><small>Total</small><strong>${d.total}</strong></div>
        <div class="stat"><small>Positive</small><strong class="positive">${d.counts.positive||0}</strong></div>
        <div class="stat"><small>Neutral</small><strong class="neutral">${d.counts.neutral||0}</strong></div>
        <div class="stat"><small>Negative</small><strong class="negative">${d.counts.negative||0}</strong></div>`;
      batchRows.innerHTML=lastBatch.map(item=>`<tr>
        <td>${item.text.replace(/</g,'&lt;')}</td>
        <td class="${item.sentiment}" style="text-transform:capitalize;font-weight:650">${item.sentiment}</td>
        <td>${item.confidence}%</td>
        <td>${item.score}</td>
      </tr>`).join('');
      batchResult.classList.add('show');
      if(lastBatch.length)exportBtn.classList.remove('hidden');
    }catch(err){batchError.textContent=err.message;}
    finally{batchBtn.disabled=false;batchBtn.textContent='Run batch analysis →';}
  });

  exportBtn.addEventListener('click',()=>{
    const rows=[['text','sentiment','confidence','score','engine']];
    lastBatch.forEach(i=>rows.push([`"${i.text.replace(/"/g,'""')}"`,i.sentiment,i.confidence,i.score,i.engine]));
    const blob=new Blob([rows.map(r=>r.join(',')).join('\\n')],{type:'text/csv'});
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='sentiment_results.csv';a.click();
  });
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(HTML)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/model-info")
def model_info():
    bundle = get_cached_model()
    return jsonify(
        {
            "accuracy": round(bundle["accuracy"], 4),
            "cv_accuracy": round(bundle["cv_accuracy"], 4) if bundle["cv_accuracy"] is not None else None,
            "dataset_size": bundle["dataset_size"],
            "classes": bundle["classes"],
        }
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    value = payload.get("text", request.form.get("text", ""))
    if not isinstance(value, str) or not value.strip():
        return jsonify({"error": "Please provide some text to analyze."}), 400
    mode = payload.get("mode", "hybrid")
    if mode not in {"hybrid", "lexicon", "ml"}:
        return jsonify({"error": "Mode must be 'hybrid', 'lexicon', or 'ml'."}), 400
    text = value.strip()
    return jsonify({"text": text, **analyze_with_model(text, mode=mode)})


@app.post("/batch")
def batch():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    mode = payload.get("mode", "hybrid")
    if mode not in {"hybrid", "lexicon", "ml"}:
        return jsonify({"error": "Mode must be 'hybrid', 'lexicon', or 'ml'."}), 400

    texts = payload.get("texts")
    if not isinstance(texts, list) or not texts:
        return jsonify({"error": "Provide a non-empty 'texts' list."}), 400
    if len(texts) > 500:
        return jsonify({"error": "Batch limit is 500 items per request."}), 400

    return jsonify(analyze_batch([str(t) for t in texts], mode=mode))


@app.post("/batch-csv")
def batch_csv():
    if "file" not in request.files:
        return jsonify({"error": "Upload a CSV file under form field 'file'."}), 400
    raw = request.files["file"].read().decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(raw))
    if not reader.fieldnames or "text" not in reader.fieldnames:
        return jsonify({"error": "CSV must contain a 'text' column."}), 400
    texts = [row["text"] for row in reader if row.get("text", "").strip()][:500]
    mode = request.form.get("mode", "hybrid")
    return jsonify(analyze_batch(texts, mode=mode))


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False)
