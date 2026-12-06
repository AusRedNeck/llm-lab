const $ = id => document.getElementById(id);
let snapshot = null, runDetail = null, selectedRun = "", viewName = "training", thinkReady = false, compareReady = false;
const palette = {lime:"#c5ef70", orange:"#ffae68", cyan:"#78d9d1", purple:"#a98be8", red:"#f47b83", grid:"#302d3c", muted:"#a29eb0"};

document.querySelectorAll(".nav").forEach(button => button.addEventListener("click", () => {
  viewName = button.dataset.view;
  document.querySelectorAll(".nav").forEach(item => item.classList.toggle("active", item === button));
  $("training-view").classList.toggle("hidden", viewName !== "training");
  $("think-view").classList.toggle("hidden", viewName !== "think");
  $("activity-view").classList.toggle("hidden", viewName !== "activity");
  $("neuro-view").classList.toggle("hidden", viewName !== "neuro");
  $("eval-view").classList.toggle("hidden", viewName !== "eval");
  $("crumb-view").textContent = viewName.toUpperCase();
  if(viewName === "neuro") refreshNeuroStatus();
  if(viewName === "think") {
    if(!thinkReady) loadThink();
    else refreshThinkStatus();
  }
  if(viewName === "eval") loadEvalView();
  if(viewName === "activity") loadActivity();
}));

function addStat(label, value, note) {
  const card = document.createElement("div"); card.className = "stat";
  const name = document.createElement("div"); name.className = "stat-label"; name.textContent = label;
  const number = document.createElement("div"); number.className = "stat-value"; number.textContent = value;
  const detail = document.createElement("div"); detail.className = "stat-note"; detail.textContent = note;
  card.append(name, number, detail); return card;
}
function selected() { return runDetail?.name === selectedRun ? runDetail : null; }
function line(run, key, color, factor=1) {
  return {color, points:(run?.rows || []).map(row=>[Number(row.tokens ?? row.step ?? 0), Number.isFinite(row[key]) ? row[key]*factor : null])};
}

function draw(id, series) {
  const canvas=$(id), box=canvas.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
  canvas.width=Math.max(1,Math.round(box.width*dpr)); canvas.height=Math.round(box.height*dpr);
  const c=canvas.getContext("2d"); c.scale(dpr,dpr);
  const W=box.width,H=box.height,L=38,R=10,T=13,B=25;
  c.clearRect(0,0,W,H);
  const pts=series.flatMap(s=>s.points).filter(p=>p[1]!==null&&Number.isFinite(p[1]));
  c.strokeStyle=palette.grid;c.lineWidth=1;
  for(let i=0;i<4;i++){let y=T+(H-T-B)*i/3;c.beginPath();c.moveTo(L,y);c.lineTo(W-R,y);c.stroke();}
  if(!pts.length){c.fillStyle=palette.muted;c.font="12px system-ui";c.fillText("No data recorded for this run",L+8,H/2);return;}
  let xmin=Math.min(...pts.map(p=>p[0])),xmax=Math.max(...pts.map(p=>p[0]));
  let ymin=Math.min(...pts.map(p=>p[1])),ymax=Math.max(...pts.map(p=>p[1]));
  if(xmin===xmax)xmax=xmin+1;if(ymin===ymax){ymin-=.5;ymax+=.5;}
  const x=v=>L+(v-xmin)/(xmax-xmin)*(W-L-R), y=v=>H-B-(v-ymin)/(ymax-ymin)*(H-T-B);
  series.forEach(s=>{c.strokeStyle=s.color;c.lineWidth=1.8;c.beginPath();let pen=false;
    s.points.forEach(p=>{if(p[1]===null||!Number.isFinite(p[1])){pen=false;return;}pen?c.lineTo(x(p[0]),y(p[1])):c.moveTo(x(p[0]),y(p[1]));pen=true;});c.stroke();});
  c.fillStyle=palette.muted;c.font="10px system-ui";c.fillText(ymax.toFixed(2),3,T+4);c.fillText(ymin.toFixed(2),3,H-B);
  c.fillText(`${(xmax/1e6).toFixed(1)}M tokens`,Math.max(L,W-100),H-5);
}

function renderRun() {
  const meta=(snapshot?.runs||[]).find(item=>item.name===selectedRun), run=selected();
  const select=$("run-select"), runs=snapshot?.runs||[];
  if(select.options.length!==runs.length){select.replaceChildren();runs.forEach(item=>{let o=document.createElement("option");o.value=item.name;o.textContent=item.name;select.append(o);});}
  if(meta){select.value=meta.name;$("run-title").textContent=meta.name;$("run-badge").textContent=meta.live?"LIVE":"RECENT";$("run-badge").classList.toggle("good",!!meta.live);}
  else{$("run-title").textContent="No runs found";$("run-badge").textContent="NO RUN";}
  const selectedRow=(run?.rows||[]).at(-1), seen=meta?.tokens_seen;
  const coverage=seen!=null&&meta?.train_tokens?`${(seen/meta.train_tokens).toFixed(2)}× corpus`:"not recorded";
  const gap=selectedRow?.avg50!=null&&selectedRow?.val_bpb!=null&&run?.bpb_factor!=null
    ?`${(selectedRow.avg50*run.bpb_factor-selectedRow.val_bpb).toFixed(3)} bpb`:"not recorded";
  const age=meta?.last_update_age_s;
  const freshness=age==null?"unknown":age<60?`${age}s ago`:age<3600?`${Math.floor(age/60)}m ago`:`${Math.floor(age/3600)}h ago`;
  $("run-health").replaceChildren(addStat("TOKENS SEEN",seen==null?"not recorded":`${(seen/1e6).toFixed(1)}M`,"step × effective batch × context"),
    addStat("CORPUS PASSES",coverage,"estimated from run tokens / corpus tokens"),
    addStat("TRAIN–VAL GAP",gap,"latest available readings; not a diagnosis"),
    addStat("LAST LOG UPDATE",freshness,meta?.live?"writer active":"stale / stopped"));
  const loss=[];if(run?.bpb_factor)loss.push(line(run,"avg50",palette.lime,run.bpb_factor));loss.push(line(run,"val_bpb",palette.orange));
  draw("loss-chart",loss);draw("stability-chart",[line(run,"gnorm",palette.cyan),line(run,"lmax",palette.orange),line(run,"ent",palette.purple)]);
  draw("loader-chart",[line(run,"served",palette.cyan),line(run,"random_train",palette.red)]);
  const gapPts=(run?.rows||[]).filter(r=>r.tval!=null&&r.train!=null).map(r=>[Number(r.tokens??r.step),r.train-r.tval]);
  draw("gap-chart",[{color:palette.red,points:gapPts}]);
}

function renderArms() {
  const host=$("arms-table"), arms=snapshot?.arms||[], problems=snapshot?.problems||[];
  $("problem-count").textContent=`${problems.length} CHECKS`;
  host.replaceChildren();if(!arms.length){host.textContent="No experiment arms in registry.";return;}
  const table=document.createElement("table"), head=document.createElement("tr");
  ["ARM","VERDICT","BEST BPB","STATUS","GOAL"].forEach(label=>{let th=document.createElement("th");th.textContent=label;head.append(th);});
  const thead=document.createElement("thead");thead.append(head);table.append(thead);
  const body=document.createElement("tbody");
  arms.forEach(arm=>{const tr=document.createElement("tr");
    const values=[arm.id,arm.verdict||"—",arm.best_bpb==null?"—":Number(arm.best_bpb).toFixed(4),arm.live?"LIVE":"RECORDED",arm.goal||""];
    values.forEach((value,i)=>{let td=document.createElement("td");td.textContent=String(value);if(i===1)td.className="verdict "+String(arm.verdict||"");tr.append(td);});body.append(tr);});
  table.append(body);host.append(table);
}

function renderCompareOptions() {
  const runs=snapshot?.runs||[];
  [$("compare-a"),$("compare-b")].forEach(select=>{
    const prior=select.value;
    if(select.options.length===runs.length&&Array.from(select.options).every((o,i)=>o.value===runs[i].name))return;
    select.replaceChildren();runs.forEach(run=>{const option=document.createElement("option");option.value=run.name;option.textContent=run.name;select.append(option);});
    if(runs.some(run=>run.name===prior))select.value=prior;
  });
  if(!compareReady){
    if(runs.some(run=>run.name===selectedRun))$("compare-a").value=selectedRun;
    const a=runs.find(run=>run.name===$("compare-a").value);
    const other=runs.find(run=>run.name!==a?.name&&a?.corpus&&run.corpus===a.corpus)||runs.find(run=>run.name!==a?.name);
    if(other)$("compare-b").value=other.name;
    compareReady=true;
  }else if($("compare-b").value===$("compare-a").value){
    const a=runs.find(run=>run.name===$("compare-a").value);
    const other=runs.find(run=>run.name!==a?.name&&a?.corpus&&run.corpus===a.corpus)||runs.find(run=>run.name!==a?.name);
    if(other)$("compare-b").value=other.name;
  }
}
function compareRuns() {
  const runs=snapshot?.runs||[], a=runs.find(run=>run.name===$("compare-a").value), b=runs.find(run=>run.name===$("compare-b").value);
  const result=$("compare-results");result.replaceChildren();
  if(!a||!b){$("compare-note").textContent="Select two available runs to compare.";return;}
  const keys=["corpus","tokenizer","val_frac"], matches=keys.every(key=>a[key]!=null&&b[key]!=null&&String(a[key])===String(b[key]));
  $("compare-note").textContent=matches
    ?"Logged corpus, tokenizer, and validation fraction match. Confirm both runs used the same held-out slice before treating BPB deltas as a fair ranking."
    :"Not safely comparable on BPB: corpus, tokenizer, or validation fraction differs or is missing. Compare trends, not a winner.";
  const table=document.createElement("table"), head=document.createElement("tr");
  ["METRIC",a.name,b.name].forEach(text=>{const th=document.createElement("th");th.textContent=text;head.append(th);});
  const thead=document.createElement("thead");thead.append(head);table.append(thead);
  const body=document.createElement("tbody");
  const rows=[["Best validation (bpb)",a.best_bpb==null?"not recorded":Number(a.best_bpb).toFixed(4),b.best_bpb==null?"not recorded":Number(b.best_bpb).toFixed(4)],
    ["Best step",a.best_step??"not recorded",b.best_step??"not recorded"],
    ["Tokens seen",a.tokens_seen==null?"not recorded":`${(a.tokens_seen/1e6).toFixed(1)}M`,b.tokens_seen==null?"not recorded":`${(b.tokens_seen/1e6).toFixed(1)}M`],
    ["Parameters (M)",a.params_m??"not recorded",b.params_m??"not recorded"],
    ["Last update",a.last_update_age_s==null?"unknown":`${Math.floor(a.last_update_age_s/60)}m ago`,b.last_update_age_s==null?"unknown":`${Math.floor(b.last_update_age_s/60)}m ago`]];
  rows.forEach(values=>{const tr=document.createElement("tr");values.forEach(value=>{const td=document.createElement("td");td.textContent=String(value);tr.append(td);});body.append(tr);});
  table.append(body);result.append(table);
}
$("compare-runs").addEventListener("click",compareRuns);

function render() {
  const runs=snapshot?.runs||[], live=runs.filter(run=>run.live).length, problems=snapshot?.problems||[];
  $("stats").replaceChildren(addStat("RUNS",runs.length,"indexed from local logs"),addStat("ACTIVE",live,live?"updating now":"no live writers"),addStat("EXPERIMENT ARMS",(snapshot?.arms||[]).length,"from registry"),addStat("REGISTRY FLAGS",problems.length,problems.length?"inspect below":"no detected issues"));
  $("updated-at").textContent=snapshot?.updated_at?new Date(snapshot.updated_at).toLocaleTimeString():"—";
  renderCompareOptions();renderRun();renderArms();
  $("notice").textContent=problems.length?problems.slice(0,3).join(" · "):`Watching ${runs.length} local run${runs.length===1?"":"s"}; refreshed automatically.`;
  $("notice").classList.toggle("error",problems.length>0);
}

async function loadRunDetail(name) {
  if(!name){runDetail=null;return;}
  const response=await fetch(`/api/runs/${encodeURIComponent(name)}`,{cache:"no-store"});
  if(!response.ok)throw new Error(`run detail returned ${response.status}`);
  runDetail=await response.json();
}

$("run-select").addEventListener("change",async event=>{
  selectedRun=event.target.value;runDetail=null;renderRun();
  try{await loadRunDetail(selectedRun);renderRun();}
  catch(error){$("notice").textContent=`Could not read selected run: ${error.message}`;$("notice").classList.add("error");}
});
window.addEventListener("resize",()=>snapshot&&renderRun());

async function refresh() {
  if(refresh.busy)return;refresh.busy=true;
  try{
    const response=await fetch("/api/dashboard",{cache:"no-store"});
    if(!response.ok)throw new Error(`dashboard returned ${response.status}`);
    snapshot=await response.json();
    if(!snapshot.runs.some(run=>run.name===selectedRun))selectedRun=(snapshot.runs.find(run=>run.live)||snapshot.runs[snapshot.runs.length-1])?.name||"";
    await loadRunDetail(selectedRun);
    $("connection").textContent="CONNECTED";render();
  }catch(error){
    $("connection").textContent="RETRYING";$("notice").textContent=`Could not read run data: ${error.message}`;$("notice").classList.add("error");
  }finally{refresh.busy=false;}
}
refresh.busy=false;refresh();window.setInterval(refresh,5000);

let generationBusy=false, latestTrace=null;
async function api(path, options={}) {
  const response=await fetch(path,{cache:"no-store",...options});
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||`request failed (${response.status})`);
  return data;
}
function showModelStatus(state) {
  const loaded=!!state.loaded;
  const dtype=state.dtype?` · ${state.dtype}`:"";
  const context=state.config?.context_length||"?";
  const native=state.config?.native_context_length;
  const contextLabel=native&&native!==context?`ctx ${context} / native ${native}`:`ctx ${context}`;
  const memory=state.device==="mps"&&state.mps_memory
    ?` · MPS ${((state.mps_memory.driver_allocated_bytes||0)/1073741824).toFixed(1)}/${((state.mps_memory.recommended_max_bytes||0)/1073741824).toFixed(1)} GiB`:"";
  $("model-badge").textContent=loaded?`MODEL LOADED · ${state.kind==="huggingface"?"OPEN WEIGHTS":"LAB CHECKPOINT"} · ${String(state.device).toUpperCase()}${dtype}`:"NO MODEL LOADED";
  $("load-model").disabled=!!state.generating;
  $("unload-model").disabled=!loaded||!!state.generating;
  $("generate-button").disabled=!loaded||generationBusy||!!state.generating;
  $("inspect-trace").disabled=!loaded||!!state.generating;
  $("compare-checkpoints").disabled=!thinkReady||!!state.generating||(loaded&&state.device!=="cpu");
  $("model-status").textContent=loaded?`${state.checkpoint_id} · ${state.device}${dtype} · ${state.config?.num_layers||"?"} layers · ${contextLabel}${memory}`:"Choose a trusted local model. CUDA and MPS hold the training lock until unload.";
}
async function loadThink() {
  $("think-notice").textContent="Scanning local checkpoints and device availability…";
  try{
    const [items,devices,state]=await Promise.all([api("/api/checkpoints"),api("/api/devices"),api("/api/model/status")]);
    // Remove legacy HF-only models from items (they come from data/incoming/ catalog, not local)
    const locals = items.filter(i => !i.id.startsWith("hf:"));
    const hf_models = items.filter(i => i.id.startsWith("hf:"));
    const select=$("checkpoint-select");select.replaceChildren();
    locals.concat(hf_models).forEach(item=>{const option=document.createElement("option");option.value=item.id;option.textContent=`${item.label||item.id} · ${(item.size_bytes/1048576).toFixed(0)} MB`;select.append(option);});
    const compareA=$("compare-model-a"),compareB=$("compare-model-b");
    const traceA=$("trace-model-a"),traceB=$("trace-model-b");
    [compareA,compareB,traceA,traceB].forEach(list=>{list.replaceChildren();locals.forEach(item=>{const option=document.createElement("option");option.value=item.id;option.textContent=item.label||item.id;list.append(option);});});
    // Select most recent large local checkpoint as default
    const preferred=locals.length?locals.reduce((best,i)=>i.size_bytes>best.size_bytes?i:best,locals[0]):null;
    if(preferred){
      select.value=preferred.id;
      compareA.value=preferred.id;
    } else if(locals.length > 1) {
      select.value=locals[0].id;
      compareA.value=locals[0].id;
      if(locals[1])compareB.value=locals[1].id;
    }
    const mps=Array.from($("device-select").options).find(o=>o.value==="mps");
    mps.disabled=!devices.mps_available||devices.training_busy;
    mps.textContent=!devices.mps_available?"MPS · unavailable":devices.training_busy?"MPS · training busy":"MPS · available";
    const cuda=Array.from($("device-select").options).find(o=>o.value==="cuda");
    cuda.disabled=!devices.cuda_available||devices.training_busy;
    cuda.textContent=!devices.cuda_available?"CUDA · unavailable":devices.training_busy?"CUDA · training busy":"CUDA · available";
    if(state.loaded&&state.device)$("device-select").value=state.device;
    else if(devices.mps_available&&!devices.training_busy)$("device-select").value="mps";
    thinkReady=true;showModelStatus(state);$("think-notice").classList.remove("error");
    $("think-notice").textContent=devices.training_busy?"A training process owns the shared accelerator. CPU inference remains available.":"Fast generation is ready when a model is loaded.";
  }catch(error){$("think-notice").textContent=`Think workbench unavailable: ${error.message}`;$("think-notice").classList.add("error");}
}
async function compareCheckpoints() {
  const button=$("compare-checkpoints"),output=$("checkpoint-compare-result");
  button.disabled=true;button.textContent="COMPARING…";output.replaceChildren();
  $("checkpoint-compare-note").classList.remove("error");
  try{
    const result=await postJSON("/api/compare",{checkpoint_ids:[$("compare-model-a").value,$("compare-model-b").value],prompt:$("prompt-input").value});
    $("checkpoint-compare-note").textContent=result.token_ids_match
      ?`Tokenization matches (${result.models[0].token_ids.length} prompt tokens). Top-token match: ${result.same_top_prediction?"yes":"no"}.`
      :"Tokenization differs between checkpoints; inspect each distribution separately, not token-for-token.";
    result.models.forEach(model=>{
      const card=document.createElement("article");card.className="model-compare-card";
      const title=document.createElement("h3");title.textContent=model.checkpoint_id;card.append(title);
      const entropy=document.createElement("p");entropy.className="subhead small";entropy.textContent=`Entropy ${model.entropy.toFixed(2)} nats · prompt IDs ${model.token_ids.slice(0,12).join(", ")}${model.token_ids.length>12?" …":""}`;card.append(entropy);
      model.top.forEach(item=>{const row=document.createElement("div");row.className="model-top-token";row.textContent=`${item.text||"∅"} · id ${item.id} · ${(item.probability*100).toFixed(2)}%`;card.append(row);});
      output.append(card);
    });
  }catch(error){$("checkpoint-compare-note").textContent=error.message;$("checkpoint-compare-note").classList.add("error");}
  finally{button.textContent="COMPARE MODELS";await refreshThinkStatus();}
}
$("compare-checkpoints").addEventListener("click",compareCheckpoints);

/* ---------------- Trace diff comparison ---------------- */
let traceDiffResult = null;
async function compareTraces() {
  const button = $("compare-traces-btn"), output = $("trace-compare-result");
  button.disabled = true; button.textContent = "COMPARING…"; output.replaceChildren();
  $("trace-compare-note").classList.remove("error");
  try {
    const result = await postJSON("/api/trace-diff", {
      checkpoint_ids: [$("trace-model-a").value, $("trace-model-b").value],
      prompt: $("prompt-input").value,
      max_context: 64
    });
    traceDiffResult = result;
    const diffs = result.diffs;
    // Summary header
    const header = document.createElement("p");
    header.className = "subhead small";
    header.textContent = `${diffs.checkpoint_a} → ${diffs.checkpoint_b} · focus: "${diffs.focus_token}" · ${diffs.num_layers_compared} layers compared`;
    output.append(header);

    // Layer-by-layer table
    const table = document.createElement("table");
    const head = document.createElement("tr");
    ["LAYER", "HIDDEN Δ", "AVG ATT Δ", "AVG ENTROPY Δ", "TOP HEAD"].forEach(t => {
      const th = document.createElement("th"); th.textContent = t; head.append(th);
    });
    table.append(head);
    const body = document.createElement("tbody");
    diffs.layer_diffs.forEach(ld => {
      const tr = document.createElement("tr");
      const sign = v => v >= 0 ? "+" : "";
      const row = [
        `L${ld.layer}`,
        `${sign(ld.hidden_norm_delta)}${ld.hidden_norm_delta.toFixed(3)}`,
        `${sign(ld.avg_attention_change)}${ld.avg_attention_change.toFixed(4)}`,
        `${sign(ld.avg_entropy_shift)}${ld.avg_entropy_shift.toFixed(3)}`,
      ];
      // Top head by attention change
      const topHead = ld.head_details.reduce((best, h) =>
        h.change > (best?.change || 0) ? h : best, null);
      if(topHead) {
        const hs = v => v >= 0 ? "+" : "";
        row.push(`h${topHead.head}: ${hs(topHead.attn_to_focus_1 - topHead.attn_to_focus_0)}${Math.abs(topHead.attn_to_focus_1 - topHead.attn_to_focus_0).toFixed(3)}`);
      } else {
        row.push("—");
      }
      row.forEach((v, i) => {
        const td = document.createElement("td");
        td.textContent = v;
        if(i >= 1 && v.includes("-")) td.style.color = "#f47b83";
        if(i >= 1 && !v.includes("-") && v !== "—") td.style.color = "#c5ef70";
        tr.append(td);
      });
      body.append(tr);
    });
    table.append(body);
    output.append(table);

    // Per-head detail section
    const detailHead = document.createElement("div"); detailHead.className = "eyebrow";
    detailHead.textContent = "HEAD-LEVEL DETAIL (first 8 heads per layer)";
    output.append(detailHead);
    const grid = document.createElement("div"); grid.className = "diff-detail-grid";
    diffs.layer_diffs.slice(0, 6).forEach(ld => {
      const card = document.createElement("article"); card.className = "diff-card";
      const title = document.createElement("h3"); title.textContent = `Layer ${ld.layer}`;
      card.append(title);
      ld.head_details.forEach(hd => {
        const line = document.createElement("div"); line.className = "diff-row";
        const sign = v => v >= 0 ? "+" : "";
        const delta = hd.attn_to_focus_1 - hd.attn_to_focus_0;
        const barWidth = Math.min(100, Math.abs(delta) * 200);
        const dir = delta >= 0 ? "gain" : "loss";
        line.innerHTML = `<span class="diff-head">h${hd.head}</span>` +
          `<span class="diff-bar-wrap"><span class="diff-bar diff-${dir}" style="width:${barWidth}%"></span></span>` +
          `<span class="diff-val">${delta >= 0 ? '+' : ''}${delta.toFixed(3)}</span>`;
        card.append(line);
      });
      grid.append(card);
    });
    output.append(grid);
  } catch(error) {
    $("trace-compare-note").textContent = error.message;
    $("trace-compare-note").classList.add("error");
  } finally {
    button.textContent = "COMPARE TRACES"; button.disabled = false;
    await refreshThinkStatus().catch(() => {});
  }
}
$("compare-traces-btn").addEventListener("click", compareTraces);

function postJSON(path, body) {
  return api(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
}
function traceMetric(value) { return Array.isArray(value)?value[Number($("trace-token").value)]?.toFixed(2)??"—":"not exposed"; }
function renderTraceSelection() {
  if(!latestTrace)return;
  const tokenIndex=Number($("trace-token").value), layerIndex=Number($("trace-layer").value), headIndex=Number($("trace-head").value);
  const layer=latestTrace.layers[layerIndex];
  const weights=layer.attention_by_head[headIndex]||[];
  const bars=$("attention-bars");bars.replaceChildren();
  weights.forEach((weight,index)=>{
    const row=document.createElement("div");row.className="attention-row";
    const label=document.createElement("span");label.className="attention-label";label.textContent=`${index===tokenIndex?"▶ ":""}${index}: ${latestTrace.tokens[index]} [${latestTrace.token_ids[index]}]`;
    const track=document.createElement("div");track.className="attention-track";
    const fill=document.createElement("div");fill.className="attention-fill";fill.style.width=`${Math.max(0,Math.min(100,weight*100))}%`;track.append(fill);
    const val=document.createElement("span");val.className="attention-value";val.textContent=`${(weight*100).toFixed(1)}%`;
    row.append(label,track,val);bars.append(row);
  });
  const grid=$("pathway-layers");grid.replaceChildren();
  latestTrace.layers.forEach((item,index)=>{
    const cell=document.createElement("div");cell.className="pathway-cell";
    const title=document.createElement("b");title.textContent=`LAYER ${index+1}${index===layerIndex?" · SELECTED":""}`;cell.append(title);
    [["hidden ‖h‖",item.hidden_norms], ["attention Δ",item.attention_delta_norms], ["FFN Δ",item.ffn_delta_norms], ["GELU RMS",item.ffn_activation_rms]].forEach(([label,values])=>{
      const line=document.createElement("span");const value=Array.isArray(values)?values[tokenIndex]?.toFixed(2):"not exposed";line.textContent=`${label}: ${value??"—"}`;cell.append(line);
    });
    grid.append(cell);
  });
  $("trace-note").textContent=`${latestTrace.checkpoint_id} · ${latestTrace.capture_kind}. Attention is a routing measurement, not causal proof.${latestTrace.capture_kind.includes("open-weights")?" Feed-forward branch internals are not exposed by this backend.":""}`;
}
$("inspect-trace").addEventListener("click",async()=>{
  const button=$("inspect-trace");button.disabled=true;button.textContent="CAPTURING…";
  $("trace-note").textContent="Running one bounded, opt-in forward pass…";
  try{
    latestTrace=await postJSON("/api/trace",{prompt:$("prompt-input").value,max_context:128});
    const tokens=$("trace-token");tokens.replaceChildren();
    latestTrace.tokens.forEach((token,index)=>{const option=document.createElement("option");option.value=index;option.textContent=`${index}: ${token||"∅"} [${latestTrace.token_ids[index]}]`;tokens.append(option);});
    tokens.value=String(latestTrace.selected_index);
    const layers=$("trace-layer");layers.replaceChildren();latestTrace.layers.forEach((_,index)=>{const option=document.createElement("option");option.value=index;option.textContent=`Layer ${index+1}`;layers.append(option);});
    const heads=$("trace-head");heads.replaceChildren();(latestTrace.layers[0]?.attention_by_head||[]).forEach((_,index)=>{const option=document.createElement("option");option.value=index;option.textContent=`Head ${index+1}`;heads.append(option);});
    tokens.disabled=layers.disabled=heads.disabled=false;renderTraceSelection();
  }catch(error){$("trace-note").textContent=error.message;$("trace-note").classList.add("error");}
  finally{button.textContent="INSPECT PROMPT";button.disabled=false;await refreshThinkStatus();}
});
$("trace-token").addEventListener("change",renderTraceSelection);
$("trace-layer").addEventListener("change",renderTraceSelection);
$("trace-head").addEventListener("change",renderTraceSelection);
$("load-model").addEventListener("click",async()=>{
  const button=$("load-model");button.disabled=true;$("model-status").textContent="Loading local checkpoint…";
  try{showModelStatus(await postJSON("/api/model/load",{checkpoint_id:$("checkpoint-select").value,device:$("device-select").value}));$("think-notice").textContent="Checkpoint loaded. Ready to generate.";}
  catch(error){$("model-status").textContent=error.message;$("think-notice").classList.add("error");}
  finally{button.disabled=false;}
});
$("unload-model").addEventListener("click",async()=>{
  try{showModelStatus(await postJSON("/api/model/unload",{}));$("think-notice").textContent="Model unloaded; GPU lock released.";}
  catch(error){$("think-notice").textContent=error.message;$("think-notice").classList.add("error");}
});

function appendTokenEvent(event) {
  const card=document.createElement("article");card.className="token-event";
  const head=document.createElement("div");head.className="token-event-head";
  const tok=document.createElement("strong");tok.textContent=`${event.step}. ${event.token||`[${event.token_id}]`}`;
  const certainty=document.createElement("span");certainty.textContent=`p ${(event.probability*100).toFixed(1)}%`;
  head.append(tok,certainty);card.append(head);
  const ent=document.createElement("small");ent.textContent=`token ${event.token_id} · entropy ${event.entropy.toFixed(2)} nats`;card.append(ent);
  const alternatives=document.createElement("div");alternatives.className="alternatives";
  (event.top||[]).forEach(item=>{const pill=document.createElement("span");pill.className="alternative";pill.textContent=item.text||`[${item.id}]`;const p=document.createElement("b");p.textContent=`${(item.probability*100).toFixed(0)}%`;pill.append(p);alternatives.append(pill);});
  card.append(alternatives);$("token-events").append(card);
}

async function generateSample() {
  if(generationBusy)return;
  generationBusy=true;$("generate-button").disabled=true;$("token-events").replaceChildren();
  $("token-count").textContent="0 TOKENS";$("generation-state").textContent="Starting";$("generated-text").textContent="";
  try{
    const task=await postJSON("/api/generations",{prompt:$("prompt-input").value,
      max_new_tokens:Number($("max-tokens").value),temperature:Number($("temperature").value),
      top_k:Number($("top-k").value),seed:Number($("seed").value)});
    let cursor=0,result;
    do{
      await new Promise(resolve=>setTimeout(resolve,250));
      result=await api(`/api/generations/${encodeURIComponent(task.id)}?after=${cursor}`);
      result.events.forEach(appendTokenEvent);cursor=result.cursor;
      $("generated-text").textContent=result.text||"";$("token-count").textContent=`${cursor} TOKENS`;
      $("generation-state").textContent=result.status.toUpperCase();
      if(result.prompt_truncated)$("think-notice").textContent=`Prompt shortened to the last ${result.prompt_tokens} context tokens.`;
      if(result.status==="error")throw new Error(result.error||"generation failed");
    }while(result.status==="running");
    $("think-notice").classList.remove("error");
  }catch(error){$("generation-state").textContent="ERROR";$("think-notice").textContent=error.message;$("think-notice").classList.add("error");}
    finally{generationBusy=false;await refreshThinkStatus();}
}
$("generate-button").addEventListener("click",generateSample);

async function refreshThinkStatus() {
  try {
    const [state, devices] = await Promise.all([api("/api/model/status"), api("/api/devices")]);
    showModelStatus(state);
    const mps=Array.from($("device-select").options).find(o=>o.value==="mps");
    if(mps) {
      mps.disabled=!devices.mps_available||devices.training_busy;
      mps.textContent=!devices.mps_available?"MPS · unavailable":devices.training_busy?"MPS · training busy":"MPS · available";
    }
    const cuda=Array.from($("device-select").options).find(o=>o.value==="cuda");
    if(cuda) {
      cuda.disabled=!devices.cuda_available||devices.training_busy;
      cuda.textContent=!devices.cuda_available?"CUDA · unavailable":devices.training_busy?"CUDA · training busy":"CUDA · available";
    }
    $("think-notice").textContent=devices.training_busy?"A training process owns the shared accelerator. CPU inference remains available.":"Fast generation is ready when a model is loaded.";
    $("think-notice").classList.remove("error");
  } catch(error) {
    $("think-notice").textContent=`Think workbench unavailable: ${error.message}`;
    $("think-notice").classList.add("error");
  }
}
window.setInterval(()=>{if(viewName==="think"&&thinkReady&&!generationBusy)refreshThinkStatus();},5000);

/* ---------------- Activity workspace ---------------- */
const streamColor = {inference:"#c5ef70", tools:"#ffae68", memory:"#78d9d1",
                     cron:"#a98be8", kanban:"#f47b83", mesh:"#7fb3e8", models:"#e8d17f"};
let activityPayload = null, activityBusy = false;

function hhmm(ts) {
  if(ts === null || ts === undefined) return "—";
  const d = new Date(typeof ts === "number" || /^\d+(\.\d+)?$/.test(String(ts)) ? Number(ts) * (String(ts).length > 12 ? 1 : 1000) : ts);
  if(isNaN(d)) { const s = String(ts), i = s.indexOf("T"); return i >= 0 ? s.slice(i + 1, i + 9) : s.slice(0, 8); }
  const now = new Date(), pad = n => String(n).padStart(2, "0");
  const sameDay = d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
  const clock = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  return sameDay ? clock : `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${clock.slice(0, 5)}`;
}
function statCards(target, cards) {
  const box = $(target); box.replaceChildren();
  cards.forEach(([label, value, note]) => box.append(addStat(label, value, note)));
}
function tr(cells, key) {
  const row = document.createElement("tr");
  if(key) row.dataset.key = key;
  cells.forEach(c => { const td = document.createElement("td"); td.textContent = c; row.append(td); });
  return row;
}
function streamDown(prefix, error) {
  $(prefix + "-badge").textContent = "OFFLINE";
  $(prefix + "-badge").classList.remove("good");
  $(prefix + "-feed").replaceChildren();
  $(prefix + "-stats").replaceChildren();
  const n = $(prefix + "-notice");
  n.textContent = `Source unavailable: ${error || "unknown"}`;
  n.classList.add("error");
}

/* Panel registry: add a stream = one entry here + its server collector.
   rowKey must match the Python row_key in viz/activity.py/_build_map. */
const PANEL_DEFS = [
  {key: "inference", eyebrow: "INFERENCE", title: "Model calls",
   cols: ["TIME", "PROVIDER", "MODEL", "TOK", "LAT ms", "¢"],
   row: e => [hhmm(e.ts), e.provider, e.model,
     String((e.tokens_prompt || 0) + (e.tokens_completion || 0)),
     String(e.latency_ms), (e.cost_cents || 0).toFixed(1) + " ¢"],
   stats: s => [["LAST HOUR", String(s.last_hour_count ?? 0), "requests"],
     ["TOKENS", String(s.tokens_total ?? 0), "prompt + completion"],
     ["SPEND", ((s.cost_cents ?? 0) / 100).toFixed(4) + " $", "routed spend"],
     ["ERRORS", String(s.errors ?? 0), "last hour"]],
   foot: s => s.freshness === "LIVE"
     ? "Recent inference records."
     : "Showing the last recorded inference state."},
  {key: "tools", eyebrow: "TOOL CALLS", title: "Agent tools",
   cols: ["TIME", "TOOL", "KIND", "SESSION"],
   row: e => [hhmm(e.iso || e.timestamp), e.tool_name || "—", e.kind,
     (e.session_title || e.session_id || "—")],
   stats: s => { const top = Object.entries(s.by_tool || {}).sort((a, b) => b[1] - a[1])[0];
     return [["EVENTS", String(s.total ?? 0), "in window"],
       ["INVOCATIONS", String(s.invocations ?? 0), "calls made"],
       ["RESULTS", String(s.results ?? 0), "returns"],
       ["TOP TOOL", top ? top[0] : "—", top ? top[1] + " events" : ""]]; },
   foot: () => "Invocation/result pairs from session transcripts."},
  {key: "memory", eyebrow: "MEMORY ACCESS", title: "Mnemosyne",
   cols: ["TIME", "TIER", "MEMORY", "RECALLS"],
   row: e => [hhmm(e.last_recalled || e.timestamp), e.tier, e.preview,
     String(e.recall_count || 0)],
   rowKey: e => "memory:" + e.tier + ":" + e.id,
   stats: s => [["RECALLED", String(s.recalled_total ?? 0), "across window"],
     ["WORKING", String(s.working ?? 0), "events shown"],
     ["EPISODIC", String(s.episodic ?? 0), "events shown"],
     ["GRAPH", String((s.graph_edges ?? 0) + (s.triples ?? 0)), "edges + triples"]],
   foot: () => "Recent memories, most-recalled first in window."},
  {key: "cron", eyebrow: "CRON", title: "Scheduled jobs",
   cols: ["TIME", "JOB", "STATUS", "DELIVERY"],
   row: e => [hhmm(e.ts), e.job, e.status, e.delivery || "—"],
   stats: s => [["RUNS", String(s.total ?? 0), "in window"],
     ["FAILED", String(s.failed ?? 0), "in window"],
     ["OPEN INCIDENTS", String(s.open_incidents ?? 0), "unacked"],
     ["STATUSES", String(Object.keys(s.by_status || {}).length), "kinds seen"]],
   foot: () => "Latest executions from cron/executions.db."},
  {key: "kanban", eyebrow: "KANBAN", title: "Task board",
   cols: ["TIME", "EVENT", "TASK", "ASSIGNEE"],
   row: e => [hhmm(e.ts), e.kind, e.title || e.task_id, e.assignee || "—"],
   stats: s => [["TASKS", String(s.total_tasks ?? 0), "all boards"],
     ["OPEN", String(s.open ?? 0), "not done/archived"],
     ["EVENTS", String(s.events_in_window ?? 0), "in window"],
     ["ARCHIVED", String((s.by_status || {}).archived ?? 0), "settled"]],
   foot: () => "Task events across every board."},
  {key: "mesh", eyebrow: "MESH", title: "Peer boxes",
   cols: ["TIME", "PEER", "STATE", "LAT ms"],
   row: e => [hhmm(e.ts), e.name, e.ok ? "UP" : "DOWN",
     e.ok ? String(e.latency_ms) : "—"],
   stats: s => [["UP", String(s.up ?? 0) + "/" + String(s.total ?? 0), "peers reachable"],
     ["DOWN", String((s.total ?? 0) - (s.up ?? 0)), "or asleep"],
     ["", "", ""], ["", "", ""]],
   foot: () => "Live /health probes of config bot_peers (0.4s timeout). Sleeping Macs read DOWN until they wake."},
  {key: "models", eyebrow: "MODELS", title: "What we're making",
   cols: ["TIME", "CHECKPOINT", "KIND", "SIZE MB"],
   row: e => [hhmm(e.ts), e.name, e.kind, String(e.size_mb)],
   stats: s => [["RUNS", String(s.runs ?? 0), "total"],
     ["LIVE RUNS", String(s.live_runs ?? 0), "log writing now"],
     ["CHECKPOINTS", String(s.checkpoints ?? 0), ".pt files"],
     ["DISK GB", String(s.size_gb ?? 0), "checkpoint storage"]],
   foot: () => "Newest first — run liveness from loss.jsonl mtime (<120s = live)."},
];

function renderStream(def, s) {
  const key = def.key;
  if(!s || !s.ok) return streamDown(key, s && s.error);
  const badge = $(key + "-badge");
  if(key === "inference") {
    const live = s.freshness === "LIVE";
    badge.textContent = live ? "LIVE" : "FILE";
    badge.classList.toggle("good", live);
  } else {
    badge.textContent = "LIVE";
    badge.classList.add("good");
  }
  statCards(key + "-stats", def.stats(s.stats || {}));
  const feed = $(key + "-feed");
  feed.replaceChildren();
  (s.events || []).forEach(e => {
    const rowKey = def.rowKey ? def.rowKey(e)
      : key + ":" + (e.id || e.name || e.ts_epoch_ms || "");
    feed.append(tr(def.row(e), rowKey));
  });
  const n = $(key + "-notice");
  n.classList.remove("error");
  n.textContent = def.foot ? def.foot(s) : "";
}

function highlightRow(key) {
  const row = document.querySelector(`#activity-view tr[data-key="${CSS.escape(key)}"]`);
  if(!row) return;
  row.scrollIntoView({block: "center", behavior: "smooth"});
  row.classList.add("row-flash");
  window.setTimeout(() => row.classList.remove("row-flash"), 1600);
}

function renderActivity(payload) {
  activityPayload = payload;
  $("activity-updated-at").textContent = String(payload.updated_at || "").replace("T", " ").slice(0, 19);
  PANEL_DEFS.forEach(def =>
    renderStream(def, payload[def.key] || {ok: false, error: "missing"}));
  if(typeof drawMap === "function") drawMap(payload.map || {nodes: [], links: []});
  const n = $("activity-notice"); n.classList.remove("error");
  n.textContent = "Three streams · click a node in the map to inspect the event behind it.";
}

async function loadActivity() {
  if(activityBusy) return;
  activityBusy = true;
  try {
    renderActivity(await api("/api/activity"));
  } catch(error) {
    const n = $("activity-notice");
    n.textContent = `Activity unavailable: ${error.message}`;
    n.classList.add("error");
  } finally { activityBusy = false; }
}
window.setInterval(() => { if(viewName === "activity") loadActivity(); }, 5000);

/* ---------------- Neural map canvas ---------------- */
let mapState = null, mapAnim = null, mapMouse = null;

function mapLayout(map) {
  const canvas = $("activity-map");
  const box = canvas.getBoundingClientRect();
  if(!box.width || !box.height) return null;          // view hidden — rebuild next tick
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * dpr);
  canvas.height = Math.round(box.height * dpr);
  const prev = new Map((mapState ? mapState.nodes : []).map(n => [n.id, n]));
  const pods = (map.nodes || []).filter(n => n.kind === "pod");
  const podX = {};                                     // pods spread across the width
  pods.forEach((p, i) => { podX[p.id] = box.width * ((i + 1) / (pods.length + 1)); });
  const nodes = (map.nodes || []).map(raw => {
    const old = prev.get(raw.id);
    const isPod = raw.kind === "pod";
    const px = podX[raw.id] ?? (podX["pod:" + raw.stream] ?? box.width / 2);
    const x = old ? old.x : px + (Math.random() - 0.5) * 60;
    const y = old ? old.y : isPod ? 46 : 120 + Math.random() * (box.height - 180);
    return {...raw, x, y, vx: old ? old.vx : 0, vy: old ? old.vy : 0,
            r: isPod ? 17 : raw.kind === "session" ? 10 : 4.5 + Math.min(3, (raw.detail?.recall_count || 0) / 4),
            px};
  });
  const ids = new Set(nodes.map(n => n.id));
  const links = (map.links || []).filter(l => ids.has(l.source) && ids.has(l.target));
  return {canvas, ctx: canvas.getContext("2d"), w: box.width, h: box.height, dpr,
          nodes, links, byId: new Map(nodes.map(n => [n.id, n])), hover: null, selected: null};
}

function mapStep(st) {
  const nodes = st.nodes;
  for(let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    for(let j = i + 1; j < nodes.length; j++) {
      const b = nodes[j];
      let dx = b.x - a.x, dy = b.y - a.y;
      const d2 = dx * dx + dy * dy || 1;
      if(d2 > 26000) continue;                        // far pairs barely interact
      const f = 900 / d2, d = Math.sqrt(d2);
      dx /= d; dy /= d;
      a.vx -= dx * f; a.vy -= dy * f;
      b.vx += dx * f; b.vy += dy * f;
    }
  }
  st.links.forEach(l => {
    const a = st.byId.get(l.source), b = st.byId.get(l.target);
    if(!a || !b) return;
    const dx = b.x - a.x, dy = b.y - a.y, d = Math.sqrt(dx * dx + dy * dy) || 1;
    const f = (d - 84) * 0.006;
    a.vx += (dx / d) * f; a.vy += (dy / d) * f;
    b.vx -= (dx / d) * f; b.vy -= (dy / d) * f;
  });
  nodes.forEach(n => {                                 // pods anchored, everyone drifts
    n.vx += (n.px - n.x) * (n.kind === "pod" ? 0.05 : 0.006);
    n.vy += ((n.kind === "pod" ? 46 : n.kind === "session" ? 110 : n.vy0 ?? 160) - n.y) * 0.002;
    n.vx *= 0.86; n.vy *= 0.86;
    n.x = Math.max(14, Math.min(st.w - 14, n.x + n.vx));
    n.y = Math.max(14, Math.min(st.h - 14, n.y + n.vy));
  });
}

function mapPaint(st) {
  const {ctx, w, h, dpr} = st;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  st.links.forEach(l => {
    const a = st.byId.get(l.source), b = st.byId.get(l.target);
    if(!a || !b) return;
    ctx.strokeStyle = streamColor[b.stream] + "33";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  });
  st.nodes.forEach(n => {
    const color = streamColor[n.stream] || "#a29eb0";
    const isHover = st.hover === n, isSelected = st.selected === n;
    ctx.beginPath(); ctx.arc(n.x, n.y, n.r + (isSelected ? 3 : 0), 0, Math.PI * 2);
    ctx.fillStyle = n.kind === "event" ? color + "cc" : color + "22";
    ctx.fill();
    ctx.lineWidth = n.kind === "event" ? 1 : 1.5;
    ctx.strokeStyle = color;
    ctx.stroke();
    if(isHover || n.kind !== "event") {
      ctx.fillStyle = isHover ? "#efeef5" : "#c9c4d6";
      ctx.font = n.kind === "pod" ? "600 11px ui-sans-serif" : "10px ui-sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(String(n.label || n.id).slice(0, 26), n.x, n.y - n.r - 6);
    }
  });
}

function mapFrame() {
  if(viewName !== "activity" || !mapState) { mapAnim = null; return; }
  if(!mapState.paused) mapStep(mapState);
  mapPaint(mapState);
  mapAnim = window.requestAnimationFrame(mapFrame);
}

function mapEventAt(ev) {
  if(!mapState) return null;
  const box = mapState.canvas.getBoundingClientRect();
  const x = ev.clientX - box.left, y = ev.clientY - box.top;
  let best = null, bestD = 144;
  mapState.nodes.forEach(n => {
    const d = (n.x - x) ** 2 + (n.y - y) ** 2;
    if(d < bestD) { bestD = d; best = n; }
  });
  return best;
}

function mapInspect(node) {
  const box = $("map-inspector");
  box.replaceChildren();
  const eye = document.createElement("p"); eye.className = "eyebrow";
  eye.textContent = (node.kind + " · " + node.stream).toUpperCase();
  box.append(eye);
  const title = document.createElement("p"); title.className = "subhead small";
  title.textContent = String(node.label || node.id);
  box.append(title);
  const detail = node.detail || {};
  Object.entries(detail).slice(0, 10).forEach(([k, v]) => {
    const kv = document.createElement("div"); kv.className = "kv";
    const key = document.createElement("b"); key.textContent = k;
    const val = document.createElement("span");
    val.textContent = typeof v === "object" && v !== null ? JSON.stringify(v) : String(v);
    kv.append(key, val); box.append(kv);
  });
  if(node.row_key) highlightRow(node.row_key);
}

function drawMap(map) {
  const wasPaused = mapState ? mapState.paused : false;  // survive the 5s rebuild
  mapState = mapLayout(map);
  if(!mapState) return;
  mapState.paused = wasPaused;
  $("map-pause").textContent = wasPaused ? "RESUME" : "PAUSE";
  if(!mapAnim) mapAnim = window.requestAnimationFrame(mapFrame);
}
$("map-pause").addEventListener("click", () => {
  if(!mapState) return;
  mapState.paused = !mapState.paused;
  $("map-pause").textContent = mapState.paused ? "RESUME" : "PAUSE";
});
$("activity-map").addEventListener("mousemove", ev => {
  const node = mapEventAt(ev);
  const key = node ? node.id : null;
  if(mapState) mapState.hover = node;
  ev.currentTarget.style.cursor = node ? "pointer" : "crosshair";
  if(key && mapState && mapState.hoverId !== key) mapState.hoverId = key;
});
$("activity-map").addEventListener("mouseleave", () => { if(mapState) mapState.hover = null; });
$("activity-map").addEventListener("click", ev => {
  const node = mapEventAt(ev);
  if(!node) return;
  if(mapState) mapState.selected = node;
  mapInspect(node);
});

/* ---------------- Neuro map (model topology from /api/trace) ----------------
   Oct-5 plan Part A: layer -> teal pod, block -> green hub, heads/FFN ->
   orange/red somata, residual stream -> dashed gold synapse. Node sizes scale
   with real trace numbers (hidden norm, attention concentration, FFN RMS).
   Open-weights backends omit FFN internals — those somata render as dashed
   "not exposed" outlines instead of pretending to a value.

   Nov 2026 simplification: heads are classified into clusters by attention
   pattern (Focused / Local / Long-range / Flat). Each cluster renders as one
   node sized by cluster count and average peak weight. Clicking a cluster
   expands it in-place to reveal individual head nodes for that layer. Layers
   are independently collapsible via the sidebar toggle. */
const neuroColor = {pod:"#78d9d1", hub:"#8fe388", head:"#ffae68", ffn:"#f47b83", resid:"#e8d17f"};
const clusterColors = {focused:"#c5ef70", local:"#ffae68", long_range:"#a98be8", flat:"#78d9d1"};
let neuroTrace = null, neuroState = null, neuroAnim = null, neuroPaused = false, neuroCheckpoint = null;
let neuroLayersCollapsed = new Set();      // set of layer indices that are collapsed
let neuroLayerExpanded = new Set();        // set of layer indices whose clusters are expanded

async function refreshNeuroStatus() {
  try {
    const state = await api("/api/model/status");
    const badge = $("neuro-badge");
    if(state.loaded) {
      neuroCheckpoint = state.checkpoint_id || null;
      badge.textContent = state.checkpoint_id || "MODEL LOADED";
      badge.classList.add("good");
      $("neuro-inspect").disabled = false;
      const openWeights = neuroTrace?.capture_kind.includes("open-weights");
      $("neuro-notice").textContent = openWeights
        ? `${state.checkpoint_id || "model"} · open-weights backend — attention and hiddens only; FFN somata show as dashed "not exposed".`
        : "Opt-in on-demand forward pass — attention is a routing measurement, not causal proof.";
      $("neuro-notice").classList.remove("error");
    } else {
      badge.textContent = "NO MODEL LOADED";
      badge.classList.remove("good");
      $("neuro-inspect").disabled = true;
      $("neuro-notice").textContent = "Load a checkpoint in Think first — the neuro map renders one opt-in trace of whatever model is resident.";
      $("neuro-notice").classList.add("error");
    }
  } catch(error) {
    $("neuro-notice").textContent = `Think workbench unavailable: ${error.message}`;
    $("neuro-notice").classList.add("error");
  }
}

function neuroEntropy(values) {
  const total = values.reduce((a, b) => a + b, 0);
  if(!total) return 1;
  const h = -values.reduce((a, p) => a + (p > 0 ? (p / total) * Math.log(p / total) : 0), 0);
  return Math.min(1, Math.max(0, h / Math.log(values.length || 2)));  // normalized entropy: 0 = flat, 1 = peaked
}

/* Classify a single attention distribution into pattern clusters.
   Returns {focused, local, long_range, flat} each an array of head indices. */
function classifyAttention(row, contextLength) {
  const maxV = Math.max(...row, 1e-9);
  const peakIdx = row.reduce((best, v, i) => v > row[best] ? i : best, 0);
  // Focused: one token gets >35% of total attention mass
  const total = row.reduce((a,b) => a + b, 0);
  if(maxV / total > 0.35) return "focused";
  // Entropy-based: low entropy = peaked (local), high = flat
  const ent = neuroEntropy(row);
  // Distance to focus token from peak position
  const distFromFocus = Math.abs(peakIdx - 0); // relative position in prompt
  // Local: peaked and peak is within first half of context (the focus token area)
  if(ent < 0.65 && peakIdx < contextLength * 0.7) return "local";
  // Long-range: some spread but still has moderate peaks (not flat)
  if(ent < 0.85) return "long_range";
  return "flat";
}

/* Build Neuro graph with head clustering.
   Heads are classified by attention pattern, grouped into cluster nodes.
   Each layer shows up to 4 cluster nodes instead of 16+ individual heads.
   Cluster nodes can be clicked to expand into individual head view for that layer. */
function buildNeuro(trace, focus) {
  const layers = trace.layers || [];
  if(!layers.length) return null;
  const nodes = [], links = [];
  const allAtt = layers.flatMap(l => (l.attention_by_head || []).map(h => Math.max(...h)));
  const attMax = Math.max(...allAtt, 1e-9);
  const hiddenAll = layers.map(l => (l.hidden_norms || [])[focus] ?? 0);
  const hiddenMax = Math.max(...hiddenAll, 1e-9);
  const gels = layers.map(l => l.ffn_activation_rms ? l.ffn_activation_rms[focus] : null);
  const gelMax = Math.max(...gels.filter(v => v != null), 1e-9);
  const contextLen = trace.tokens?.length || 0;

  layers.forEach((layer, i) => {
    const fx = 0.08 + (layers.length > 1 ? i * 0.84 / (layers.length - 1) : 0.42);
    const pod = {id: "pod" + i, kind: "pod", fx, fy: 0.5, r: 15, label: "L" + (i + 1),
                 data: {layer: i + 1, hidden_norm: layer.hidden_norms?.[focus],
                        attention_delta: layer.attention_delta_norms?.[focus],
                        ffn_delta: layer.ffn_delta_norms?.[focus],
                        ffn_activation_rms: gels[i]}};
    nodes.push(pod);
    const hub = {id: "hub" + i, kind: "hub", fx, fy: 0.40, phase: i,
                 r: 6 + 9 * ((layer.hidden_norms?.[focus] ?? 0) / hiddenMax),
                 data: {layer: i + 1, hidden_norm: layer.hidden_norms?.[focus]}};
    nodes.push(hub);
    links.push({source: hub.id, target: pod.id, kind: "synapse"});

    // Head clustering: classify each head's attention pattern
    const heads = layer.attention_by_head || [];
    const clusters = {focused: [], local: [], long_range: [], flat: []};
    heads.forEach((row, h) => {
      const pat = classifyAttention(row, contextLen);
      clusters[pat].push(h);
    });

    // Create cluster nodes — position them around the hub in quadrants
    const clusterPositions = [
      {dx: -0.05, dy: -0.06, label: "FOCUSED"},   // top-left
      {dx: 0.05, dy: -0.06, label: "LOCAL"},      // top-right
      {dx: -0.05, dy: 0.06, label: "LONG-RANGE"},  // bottom-left
      {dx: 0.05, dy: 0.06, label: "FLAT"},         // bottom-right
    ];
    const clusterNames = ["focused", "local", "long_range", "flat"];

    clusterNames.forEach((cName, ci) => {
      const headIndices = clusters[cName];
      if(!headIndices.length) return; // skip empty clusters

      const pos = clusterPositions[ci];
      const avgPeak = headIndices.reduce((sum, hIdx) =>
        sum + Math.max(...heads[hIdx]), 0) / headIndices.length;
      const avgConc = headIndices.reduce((sum, hIdx) =>
        sum + neuroEntropy(heads[hIdx]), 0) / headIndices.length;
      const count = headIndices.length;

      // Cluster node — size reflects how many heads + average strength
      const clusterNode = {
        id: "clust_" + i + "_" + cName,
        kind: "cluster",
        fx: fx + pos.dx,
        fy: 0.40 + pos.dy,
        phase: i * 5 + ci,
        r: count > 1 ? 5 + Math.min(8, count * 2.5) : 5, // 1 head ≈5px, 4 heads ≈13px max
        data: {
          layer: i + 1,
          clusterType: cName,
          clusterLabel: pos.label,
          headCount: count,
          avgPeakWeight: avgPeak / attMax,
          avgConcentration: avgConc,
          focusToken: trace.tokens?.[focus],
          headIndices: headIndices,
          color: clusterColors[cName]
        }
      };
      nodes.push(clusterNode);
      links.push({source: hub.id, target: clusterNode.id, kind: "synapse_cluster", weight: count / heads.length});

      // If this layer's cluster is expanded, create individual head nodes
      if(neuroLayerExpanded.has(i * 10 + ci)) {
        headIndices.forEach(hIdx => {
          const ang = -Math.PI/2 + (headIndices.length > 1 ? hIdx * 2*Math.PI/headIndices.length : 0);
          const headRow = heads[hIdx];
          const headNode = {
            id: "h" + i + "_" + hIdx,
            kind: "head",
            fx: fx + pos.dx + Math.cos(ang) * 0.03,
            fy: 0.40 + pos.dy + Math.sin(ang) * 0.05,
            phase: i * 3 + hIdx,
            r: 3 + 5 * (Math.max(...headRow) / attMax),
            data: {
              layer: i + 1, head: hIdx,
              attention_to_focus: headRow[focus] ?? 0,
              concentration: neuroEntropy(headRow),
              focus_token: trace.tokens?.[focus],
              parentCluster: clusterNode.id
            }
          };
          nodes.push(headNode);
          links.push({source: clusterNode.id, target: headNode.id, kind: "head_expand"});
        });
      }
    });

    // FFN soma
    const ffn = {id: "ffn" + i, kind: "ffn", fx, fy: 0.74, phase: i * 7,
                 r: gels[i] == null ? 7 : 5 + 8 * (gels[i] / gelMax),
                 dashed: gels[i] == null,
                 data: {layer: i + 1, ffn_activation_rms: gels[i],
                        ffn_delta: layer.ffn_delta_norms?.[focus],
                        exposed: gels[i] != null}};
    nodes.push(ffn);
    links.push({source: hub.id, target: ffn.id, kind: "synapse", weight: ffn.dashed ? 0 : 1});
    if(i > 0) links.push({source: "pod" + (i - 1), target: "pod" + i, kind: "residual"});
  });
  return {nodes, links};
}

function neuroLayout() {
  const canvas = $("neuro-map"), box = canvas.getBoundingClientRect();
  if(!box.width || !box.height) return null;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * dpr);
  canvas.height = Math.round(box.height * dpr);
  return {canvas, ctx: canvas.getContext("2d"), w: box.width, h: box.height, dpr,
          hover: null, selected: null};
}

function neuroPaint(st, graph, t) {
  const {ctx, w, h, dpr} = st;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const at = {};
  graph.nodes.forEach(n => {
    const wob = neuroPaused ? 0 : 1;
    n._x = n.fx * w + Math.sin(t / 900 + (n.phase || 0)) * 3 * wob;
    n._y = n.fy * h + Math.cos(t / 1100 + (n.phase || 0)) * 3 * wob;
    at[n.id] = n;
  });
  graph.links.forEach(l => {
    const a = at[l.source], b = at[l.target];
    if(!a || !b) return;
    if(l.kind === "residual") { ctx.setLineDash([6, 6]); ctx.strokeStyle = neuroColor.resid + "66"; ctx.lineWidth = 2; }
    else if(l.kind === "synapse_cluster") {
      // Thicker colored links from hub to cluster, weighted by head count
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = (b.data?.color || neuroColor.head) + "44";
      ctx.lineWidth = 1 + l.weight * 3;
    }
    else if(l.kind === "head_expand") {
      // Thin dashed lines from cluster to individual heads
      ctx.setLineDash([1, 3]);
      ctx.strokeStyle = "#a29eb022";
      ctx.lineWidth = 0.5;
    }
    else { ctx.setLineDash([3, 5]); ctx.strokeStyle = neuroColor.pod + "30"; ctx.lineWidth = 0.8 + (l.weight || 0) * 1.6; }
    ctx.beginPath(); ctx.moveTo(a._x, a._y); ctx.lineTo(b._x, b._y); ctx.stroke();
    ctx.setLineDash([]);
  });
  graph.nodes.forEach(n => {
    const isCluster = n.kind === "cluster";
    const color = isCluster ? (n.data?.color || neuroColor.head) : neuroColor[n.kind];
    const sel = st.selected === n, hov = st.hover === n;
    ctx.beginPath(); ctx.arc(n._x, n._y, n.r + (sel ? 3 : 0), 0, Math.PI * 2);
    if(n.kind === "pod") { ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke(); }
    else if(n.dashed) { ctx.setLineDash([3, 3]); ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]); }
    else if(isCluster) {
      // Clusters get a filled circle with ring border — clickable expand targets
      ctx.fillStyle = color + (hov || sel ? "ee" : "88"); ctx.fill();
      ctx.strokeStyle = color + "cc"; ctx.lineWidth = 1.5; ctx.stroke();
    }
    else { ctx.fillStyle = color + (hov || sel ? "ff" : "cc"); ctx.fill(); ctx.strokeStyle = color + "55"; ctx.lineWidth = 1; ctx.stroke(); }
    if(n.kind === "pod" || hov || sel) {
      ctx.fillStyle = hov || sel ? "#efeef5" : "#c9c4d6";
      ctx.font = n.kind === "pod" ? "600 11px ui-sans-serif" : (isCluster ? "700 9px ui-sans-serif" : "10px ui-sans-serif");
      ctx.textAlign = "center";
      const label = n.kind === "pod" ? n.label
        : isCluster ? String(n.data?.clusterLabel || n.id).slice(0, 10)
        : String(n.label || n.id);
      ctx.fillText(label, n._x, n._y + n.r + 12);
    }
    // Show head count badge on clusters
    if(isCluster && n.data?.headCount > 1 && (hov || sel || n.r > 7)) {
      ctx.fillStyle = "#0b0e14"; ctx.font = "700 8px system-ui";
      ctx.textAlign = "center";
      ctx.fillText("×" + n.data.headCount, n._x, n._y + 3);
    }
  });
}

function neuroFrame() {
  if(viewName !== "neuro" || !neuroState || !neuroState.graph || !neuroTrace) { neuroAnim = null; return; }
  neuroPaint(neuroState, neuroState.graph, performance.now());
  neuroAnim = window.requestAnimationFrame(neuroFrame);
}

function neuroEventAt(ev) {
  if(!neuroState) return null;
  const box = neuroState.canvas.getBoundingClientRect();
  const x = ev.clientX - box.left, y = ev.clientY - box.top;
  let best = null, bestD = 625;   // ~25px capture radius — somata are small, maps are for clicking
  (neuroState.graph?.nodes || []).forEach(n => {
    const hitR = n.kind === "cluster" ? Math.max((n.r || 6), 10) : (n.r || 4);
    const d = (n._x - x) ** 2 + (n._y - y) ** 2;
    if(d < Math.max(bestD, (hitR + 6) ** 2)) { bestD = d; best = n; }
  });
  return best;
}

/* Expand or collapse a cluster node by clicking it.
   If the cluster is not expanded, expand it (show individual heads).
   If already expanded, collapse back to aggregate view. */
function neuroToggleExpand(node) {
  if(!node || node.kind !== "cluster") return;
  const key = Number(node.data.layer - 1) * 10 + node.data.clusterType.match(/(focused|local|long_range|flat)/)?.index ?? 0;
  if(neuroLayerExpanded.has(key)) {
    neuroLayerExpanded.delete(key);
  } else {
    neuroLayerExpanded.add(key);
  }
  renderNeuro(neuroTrace);
  neuroInspectNode(node);
}

function neuroInspectNode(node) {
  const box = $("neuro-inspector");
  box.replaceChildren();
  const eye = document.createElement("p"); eye.className = "eyebrow";
  if(node.kind === "cluster") {
    // Cluster node inspector — shows classification info and expand hint
    const d = node.data || {};
    eye.textContent = "HEAD CLUSTER · LAYER " + d.layer + " · " + d.clusterLabel;
    box.append(eye);
    const rows = [
      ["type", d.clusterType],
      ["heads", d.headCount],
      ["avg peak → focus", (d.avgPeakWeight * 100).toFixed(1) + "%"],
      ["concentration", d.avgConcentration?.toFixed(3)],
      ["focus token", d.focus_token],
    ];
    rows.forEach(([k, v]) => {
      const kv = document.createElement("div"); kv.className = "kv";
      const key = document.createElement("b"); key.textContent = k;
      const val = document.createElement("span"); val.textContent = v == null ? "—" : String(v);
      kv.append(key, val); box.append(kv);
    });
    const hint = document.createElement("p"); hint.className = "notice small";
    hint.textContent = "Click on the map again to expand into individual heads.";
    box.append(hint);
  } else {
    const kindName = {pod: "LAYER POD", hub: "BLOCK HUB", head: "HEAD SOMA", ffn: "FFN SOMA"}[node.kind] || node.kind;
    eye.textContent = kindName + (node.data?.layer ? " · LAYER " + node.data.layer : "");
    box.append(eye);
    const d = node.data || {};
    const rows = node.kind === "head"
      ? [["head", d.head], ["attn → focus", d.attention_to_focus?.toFixed(4)], ["concentration", d.concentration?.toFixed(3)], ["focus token", d.focus_token]]
      : node.kind === "ffn"
        ? [["ffn activation rms", d.exposed ? d.ffn_activation_rms?.toFixed(4) : "not exposed by this backend"], ["ffn delta ‖·‖", d.ffn_delta?.toFixed(4) ?? "—"]]
        : [["hidden ‖h‖", d.hidden_norm?.toFixed(4) ?? "—"], ["attention delta", d.attention_delta?.toFixed(4) ?? "—"],
           ["ffn delta", d.ffn_delta?.toFixed(4) ?? "—"], ["ffn activation rms", d.ffn_activation_rms?.toFixed(4) ?? "—"]];
    rows.forEach(([k, v]) => {
      const kv = document.createElement("div"); kv.className = "kv";
      const key = document.createElement("b"); key.textContent = k;
      const val = document.createElement("span"); val.textContent = v == null ? "—" : String(v);
      kv.append(key, val); box.append(kv);
    });
  }
}

function renderNeuro(trace) {
  neuroTrace = trace;
  const focus = Number($("neuro-token").value || trace.selected_index || 0);
  const graph = buildNeuro(trace, focus);
  neuroState = neuroLayout();
  if(neuroState && graph) {
    neuroState.graph = graph;
    if(!neuroAnim) neuroAnim = window.requestAnimationFrame(neuroFrame);
  } else {
    $("neuro-notice").textContent = "Trace carried no layers — nothing to draw.";
    $("neuro-notice").classList.add("error");
  }
  $("neuro-title").textContent = `${neuroCheckpoint || "model"} · ${trace.capture_kind} · ${trace.layers?.length || 0} layers`;
}

$("neuro-inspect").addEventListener("click", async () => {
  const button = $("neuro-inspect");
  button.disabled = true; button.textContent = "CAPTURING…";
  $("neuro-notice").textContent = "Running one bounded, opt-in forward pass…";
  $("neuro-notice").classList.remove("error");
  try {
    const trace = await postJSON("/api/trace", {prompt: $("neuro-prompt").value, max_context: 128});
    const tokens = $("neuro-token");
    tokens.replaceChildren();
    trace.tokens.forEach((tok, index) => {
      const option = document.createElement("option");
      option.value = index; option.textContent = `${index}: ${tok || "∅"} [${trace.token_ids[index]}]`;
      tokens.append(option);
    });
    tokens.value = String(trace.selected_index);
    tokens.disabled = false;
    renderNeuro(trace);
    $("neuro-notice").textContent = trace.capture_kind.includes("open-weights")
      ? `${neuroCheckpoint || "model"} · open-weights backend — attention and hiddens only; FFN somata show as dashed "not exposed".`
      : `${neuroCheckpoint || "model"} · ${trace.capture_kind}. Attention is a routing measurement, not causal proof.`;
  } catch(error) {
    $("neuro-notice").textContent = error.message;
    $("neuro-notice").classList.add("error");
  } finally {
    button.disabled = false; button.textContent = "INSPECT PROMPT";
    await refreshNeuroStatus().catch(() => {});
  }
});
$("neuro-token").addEventListener("change", () => { if(neuroTrace) renderNeuro(neuroTrace); });
$("neuro-pause").addEventListener("click", () => {
  neuroPaused = !neuroPaused;
  $("neuro-pause").textContent = neuroPaused ? "RESUME" : "PAUSE";
});
$("neuro-collapse-all").addEventListener("click", () => {
  if(neuroLayerExpanded.size > 0) {
    // Toggle: collapse all if any are expanded, expand all otherwise
    if(neuroLayerExpanded.size >= (neuroState?.graph?.nodes?.length || 999)) {
      neuroLayerExpanded.clear();
      $("neuro-collapse-all").textContent = "EXPAND ALL";
    } else {
      const layers = neuroTrace?.layers?.length || 0;
      // Expand every cluster for every layer
      for(let l = 0; l < layers; l++) {
        for(let ci = 0; ci < 4; ci++) {
          neuroLayerExpanded.add(l * 10 + ci);
        }
      }
      $("neuro-collapse-all").textContent = "COLLAPSE ALL";
    }
    renderNeuro(neuroTrace);
  }
});
$("neuro-map").addEventListener("mousemove", ev => {
  const node = neuroEventAt(ev);
  if(neuroState) neuroState.hover = node;
  ev.currentTarget.style.cursor = node ? "pointer" : "crosshair";
});
$("neuro-map").addEventListener("mouseleave", () => { if(neuroState) neuroState.hover = null; });
$("neuro-map").addEventListener("click", ev => {
  const node = neuroEventAt(ev);
  if(!node) return;
  if(node.kind === "cluster") {
    // Clicking a cluster toggles expansion into individual heads
    neuroToggleExpand(node);
  } else {
    if(neuroState) neuroState.selected = node;
    neuroInspectNode(node);
  }
});

/* ---------------- Eval workspace ──────────────────────────── */
let evalCheckpoints = [];
async function loadEvalView() {
  $("eval-notice").textContent = "Loading checkpoints...";
  try {
    // Load checkpoints (same source as Think)
    const [items, regData] = await Promise.all([
      api("/api/checkpoints"),
      api("/api/model-registry"),
    ]);
    evalCheckpoints = items;
    // Filter HF open-weight out of local selects (use registry for those)
    const locals = items.filter(i => !i.id.startsWith("hf:"));
    const sel = $("eval-checkpoint");
    sel.replaceChildren();
    locals.forEach(item => {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = `${item.label || item.id} · ${(item.size_bytes/1048576).toFixed(0)} MB`;
      sel.append(opt);
    });
    // Show registry
    renderRegistry(regData.models);
    // Load baselines list
    loadBaselinesList();
    $("eval-notice").textContent = "Ready — select a checkpoint and run a sweep.";
  } catch(error) {
    $("eval-notice").textContent = `Eval unavailable: ${error.message}`;
    $("eval-notice").classList.add("error");
  }
}

async function runEvalSweep() {
  const btn = $("run-eval-btn");
  btn.disabled = true;
  btn.textContent = "RUNNING…";
  $("eval-notice").textContent = "Running prompt sweep — this may take a minute…";
  $("eval-result-area").replaceChildren();
  try {
    const result = await postJSON("/api/run-eval-sweep", {
      checkpoint: $("eval-checkpoint").value,
      max_new_tokens: Number($("#eval-max-tokens").value),
      temperature: Number($("#eval-temp").value),
      top_k: 40,
      seed: 0,
      tasks: [],
    });
    displayEvalResult(result);
    // Scroll result area into view and clear running notice
    $("eval-result-area").scrollIntoView({behavior:"smooth", block:"start"});
    $("eval-notice").textContent = `Done — ${result.summary.passed}/${result.summary.total} passed.`;
    // Refresh baselines list
    loadBaselinesList();
  } catch(error) {
    $("eval-notice").textContent = `Error: ${error.message}`;
    $("eval-notice").classList.add("error");
  } finally {
    btn.textContent = "RUN SWEEP";
    btn.disabled = false;
  }
}

$("#run-eval-btn").addEventListener("click", runEvalSweep);

function displayEvalResult(result) {
  const area = $("eval-result-area");
  area.replaceChildren();

  // Success notice above results so user knows where to look
  const notice = document.createElement("p");
  notice.className = "notice";
  notice.style.cssText = "margin:8px 0;color:var(--lime)";
  notice.textContent = `Results below — ${result.checkpoint_id} · ${result.results.length} prompts scored.`;
  area.append(notice);

  // Summary header card
  const s = result.summary;
  const header = document.createElement("div");
  header.className = "stat-group";
  header.innerHTML = `<p class="subhead small">${result.checkpoint_id} · ${s.passed}/${s.total} passed (${s.overall_rate*100|0}%)</p>`;
  area.append(header);

  // Grade breakdown
  const grid = document.createElement("div");
  grid.className = "diff-detail-grid";
  for (const [gtype, counts] of Object.entries(s.by_grade || {})) {
    const card = document.createElement("article");
    card.className = "diff-card";
    const pct = counts.total > 0 ? (counts.passed / counts.total * 100 | 0) : 0;
    card.innerHTML = `<h3>${gtype}</h3>` +
      `<div style="display:flex;align-items:center;gap:6px"><span style="flex:1;height:8px;background:#282532;border-radius:4px;overflow:hidden"><span style="display:block;height:100%;width:${pct}%;background:${pct===100?'var(--lime)':pct>50?'var(--orange)':'var(--red)'};border-radius:4px"></span></span><span style="font:11px ui-monospace;color:var(--muted)">${counts.passed}/${counts.total}</span></div>`;
    grid.append(card);
  }
  area.append(grid);

  // Per-prompt table
  const tbl = document.createElement("table");
  const thead = document.createElement("tr");
  ["TASK", "PROMPT", "GRADE", "RESULT"].forEach(t => {
    const th = document.createElement("th"); th.textContent = t; thead.append(th);
  });
  tbl.append(thead);
  const tbody = document.createElement("tbody");
  result.results.forEach(r => {
    const tr = document.createElement("tr");
    const statusColor = r.grade_passed ? "#c5ef70" : (r.grade_passed === false ? "#f47b83" : "#a29eb0");
    const statusText = r.grade_passed ? "PASS" : (r.grade_passed === false ? "FAIL" : "?");
    tr.innerHTML = `<td>${r.task}</td>` +
      `<td style="max-width:200px;font-size:10px;color:var(--muted)">${(r.prompt||"").slice(0,80)}</td>` +
      `<td style="color:${statusColor};font-weight:600">${statusText}</td>` +
      `<td style="font-size:10px;color:var(--muted)">${(r.generated_text||"[empty]").slice(0,100)}</td>`;
    tbody.append(tr);
  });
  tbl.append(tbody);
  area.append(tbl);
}

function renderRegistry(models) {
  const area = $("registry-area");
  area.replaceChildren();
  if (!models || !models.length) {
    area.innerHTML = '<p class="notice">No models registered yet.</p>';
    return;
  }
  models.forEach(m => {
    const line = document.createElement("div");
    line.style.cssText = "padding:8px 0;border-bottom:1px solid var(--line);font:11px system-ui;display:flex;justify-content:space-between;align-items:start";
    const info = document.createElement("div");
    info.innerHTML = `<b style="color:var(--cyan)">${m.id}</b> <span style="color:var(--muted)">· ${m.label||""}</span>`;
    const meta = document.createElement("span");
    meta.style.cssText = "font-size:9px;color:var(--muted);text-align:right";
    const tags = [m.source, m.status].filter(Boolean).join(" · ");
    const blCount = m.baselines ? m.baselines.length : 0;
    meta.innerHTML = tags + (blCount ? ` · ${blCount} baseline${blCount>1?'s':''}` : "");
    line.append(info, meta);
    area.append(line);
  });
}

async function loadBaselinesList() {
  const listEl = $("baselines-list");
  try {
    const data = await api("/api/eval-baselines");
    const baselines = data.baselines || [];
    listEl.replaceChildren();
    if (!baselines.length) {
      listEl.innerHTML = '<p class="notice">No baselines yet — run a sweep first.</p>';
      return;
    }
    const tbl = document.createElement("table");
    const head = document.createElement("tr");
    ["NAME", "SIZE", "MODIFIED"].forEach(t => {
      const th = document.createElement("th"); th.textContent = t; head.append(th);
    });
    tbl.append(head);
    const body = document.createElement("tbody");
    baselines.forEach(b => {
      const tr = document.createElement("tr");
      tr.style.cursor = "pointer";
      tr.innerHTML = `<td style="font-family:ui-monospace;font-size:11px;color:var(--cyan)">${b.name}</td>` +
        `<td style="font-size:10px">${b.size_kb} KB</td>` +
        `<td style="font-size:10px">${new Date(b.modified_at).toLocaleString()}</td>`;
      tr.addEventListener("click", async () => {
        try {
          const raw = await api(`/api/eval-baselines/${encodeURIComponent(b.name)}`);
          const detail = document.createElement("details");
          detail.style.cssText = "margin:8px 0;border:1px solid var(--line);border-radius:8px;overflow:hidden";
          const summary = document.createElement("summary");
          summary.style.cssText = "padding:8px 12px;cursor:pointer;font:11px ui-monospace;color:var(--cyan)";
          summary.textContent = b.name;
          detail.append(summary);
          const pre = document.createElement("pre");
          pre.style.cssText = "padding:12px;font-size:10px;line-height:1.6;background:#111017;max-height:400px;overflow:auto;white-space:pre-wrap";
          pre.textContent = JSON.stringify(raw, null, 2).slice(0, 3000) + (JSON.stringify(raw, null, 2).length > 3000 ? "\n\n...(truncated)" : "");
          detail.append(pre);
          listEl.prepend(detail);
        } catch(e) {
          listEl.innerHTML = `<p class="notice error">Failed to load: ${e.message}</p>`;
        }
      });
      body.append(tr);
    });
    tbl.append(body);
    listEl.append(tbl);
  } catch(e) {
    listEl.innerHTML = `<p class="notice">Cannot list baselines: ${e.message}</p>`;
  }
}

