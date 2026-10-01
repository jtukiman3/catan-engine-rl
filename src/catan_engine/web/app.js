"use strict";
let view = null;
let selected = null;
let verificationReport = null;
let verificationCheck = 0;
let verificationFrame = 0;
const $ = (id) => document.getElementById(id);
const API = "/api";
const COLORS = ["#e45f4c", "#4389e8", "#f0c94d"];

async function request(path, options = {}) {
  const response = await fetch(API + path, {headers: {"Content-Type": "application/json"}, ...options});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}
function toast(message) { const el=$("toast"); el.textContent=message; el.classList.add("show"); setTimeout(()=>el.classList.remove("show"), 3500); }
function actionLabel(a) {
  switch(a.type) {
    case "BuildRoute": return a.kind==="ROAD" ? "Build road · brick + lumber" : "Build ship · lumber + wool";
    case "MoveShip": return `Move ship → ${a.destination_edge}`;
    case "BuildSettlement": return "Build settlement · brick + lumber + wool + grain";
    case "UpgradeCity": return "Upgrade city · 2 grain + 3 ore";
    case "BuildKnight": return "Recruit knight · wool + ore";
    case "ActivateKnight": return "Activate knight · grain";
    case "PromoteKnight": return "Promote knight · wool + ore";
    case "MoveKnight": return `Move knight → ${a.destination_vertex}`;
    case "ChaseRobber": return `Chase robber → ${a.destination_hex}`;
    case "ChasePirate": return `Chase pirate → ${a.destination_hex}`;
    case "ChooseCityToPillage": return `Pillage city at ${a.vertex}`;
    case "ChooseGoldResource": return `Take ${a.resource.toLowerCase()}`;
    case "EndTurn": return "End turn";
    case "RollDice": return a.red ? `Roll ${a.red} + ${a.yellow} · ${a.event}` : "Roll dice";
    default: return a.type;
  }
}
function actionKey(a) { return JSON.stringify(a); }
async function applyAction(action) {
  try { view=await request(`/sessions/${view.session_id}/actions`, {method:"POST", body:JSON.stringify({revision:view.revision, action})}); selected=null; render(); }
  catch(error) { toast(error.message); if (error.message.includes("stale")) refresh(); }
}
async function refresh() { if(view) { view=await request(`/sessions/${view.session_id}`); render(); } }
async function loadScenario() { try { view=await request("/sessions", {method:"POST", body:JSON.stringify({scenario_id:$("scenario").value})}); selected=null; render(); } catch(error){toast(error.message);} }

function svgEl(tag, attrs={}, text="") { const el=document.createElementNS("http://www.w3.org/2000/svg",tag); for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v); el.textContent=text; return el; }
function polygonPoints(center, radius=64) { return Array.from({length:6},(_,i)=>`${center.x+radius*Math.cos((30+i*60)*Math.PI/180)},${center.y+radius*Math.sin((30+i*60)*Math.PI/180)}`).join(" "); }
function matchesSelection(action) {
  if(!selected) return false;
  return action.edge===selected.id || action.source_edge===selected.id || action.vertex===selected.id || action.source_vertex===selected.id || action.knight_vertex===selected.id;
}
function actionsForEdge(id) {
  if(selected?.kind==="edge") return view.legal_actions.filter(a=>a.type==="MoveShip"&&a.source_edge===selected.id&&a.destination_edge===id);
  return view.legal_actions.filter(a=>a.edge===id || (a.type==="MoveShip"&&a.source_edge===id));
}
function actionsForVertex(id) {
  if(selected?.kind==="vertex") return view.legal_actions.filter(a=>a.source_vertex===selected.id&&a.destination_vertex===id);
  return view.legal_actions.filter(a=>a.vertex===id || a.source_vertex===id || a.knight_vertex===id);
}
function choose(actions, selection) {
  selected = selected && selected.id===selection.id ? null : selection;
  renderBoard(); renderChoices();
}
function renderBoard() {
  const svg=$("board"), state=view.state.board, layout=view.layout;
  const bounds=layout.view_box || {x:0,y:0,width:layout.width,height:layout.height};
  svg.replaceChildren(); svg.setAttribute("viewBox",`${bounds.x} ${bounds.y} ${bounds.width} ${bounds.height}`);
  for(const [id,hex] of Object.entries(state.hexes)) {
    const c=layout.hexes[id]; const hexActions=selected?.kind==="vertex"?view.legal_actions.filter(a=>a.knight_vertex===selected.id&&a.destination_hex===id):[]; const polygon=svgEl("polygon",{points:polygonPoints(c),class:`hex terrain-${hex.terrain} ${hexActions.length?"legal":""}`,"data-id":id}); if(hexActions.length===1) polygon.onclick=()=>applyAction(hexActions[0]); svg.append(polygon);
    svg.append(svgEl("text",{x:c.x,y:c.y-25,class:"hex-name"},id.replaceAll("_"," ")));
    if(hex.number) { svg.append(svgEl("circle",{cx:c.x,cy:c.y,r:18,class:"number-token"})); svg.append(svgEl("text",{x:c.x,y:c.y,class:"number-text"},hex.number)); }
    if(state.robber_hex===id) { svg.append(svgEl("circle",{cx:c.x-28,cy:c.y+27,r:13,class:"marker"})); svg.append(svgEl("text",{x:c.x-28,y:c.y+27,class:"marker-text"},"R")); }
    if(state.pirate_hex===id) { svg.append(svgEl("circle",{cx:c.x+28,cy:c.y+27,r:13,class:"marker"})); svg.append(svgEl("text",{x:c.x+28,y:c.y+27,class:"marker-text"},"P")); }
  }
  for(const [id,edge] of Object.entries(state.edges)) {
    const a=layout.vertices[edge.a], b=layout.vertices[edge.b]; const acts=actionsForEdge(id);
    const base=svgEl("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,class:`edge-base ${acts.length?"legal":""} ${selected?.id===id?"selected":""}`}); svg.append(base);
    const route=state.routes[id]; if(route) svg.append(svgEl("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,class:`route ${route.kind} owner-${route.owner}`}));
    const hit=svgEl("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,class:"edge-hit","data-id":id}); hit.onclick=()=>{if(selected?.kind==="edge"&&selected.id===id){selected=null;renderBoard();renderChoices();return;} const choices=actionsForEdge(id); if(selected?.kind==="edge"&&choices.length===1) applyAction(choices[0]); else if(choices.length) choose(choices,{kind:"edge",id});}; svg.append(hit);
  }
  for(const [id,p] of Object.entries(layout.vertices)) {
    const acts=actionsForVertex(id); const hit=svgEl("circle",{cx:p.x,cy:p.y,r:8,class:`vertex-hit ${acts.length?"legal":""} ${selected?.id===id?"selected":""}`,"data-id":id}); hit.onclick=()=>{if(selected?.kind==="vertex"&&selected.id===id){selected=null;renderBoard();renderChoices();return;} const choices=actionsForVertex(id); if(selected?.kind==="vertex"&&choices.length===1) applyAction(choices[0]); else if(choices.length) choose(choices,{kind:"vertex",id});}; svg.append(hit);
    const building=state.buildings[id]; if(building) { const shape=building.kind==="SETTLEMENT"?"polygon":"rect"; const attrs=shape==="polygon"?{points:`${p.x-10},${p.y+7} ${p.x-10},${p.y-5} ${p.x},${p.y-14} ${p.x+10},${p.y-5} ${p.x+10},${p.y+7}`}:{x:p.x-13,y:p.y-12,width:26,height:20,rx:2}; svg.append(svgEl(shape,{...attrs,class:`building owner-${building.owner}`})); }
    const knight=state.knights[id]; if(knight) { svg.append(svgEl("circle",{cx:p.x,cy:p.y,r:11,class:`knight owner-${knight.owner} ${knight.active?"":"inactive"}`})); svg.append(svgEl("text",{x:p.x,y:p.y,class:"marker-text"},String({BASIC:1,STRONG:2,MIGHTY:3}[knight.level]))); }
  }
  $("selection-help").textContent=selected?`Selected ${selected.kind} ${selected.id}. Choose a highlighted destination or action.`:"Choose a highlighted piece or location.";
}
function renderChoices() {
  const box=$("choice-buttons"), pending=["GOLD_CHOICE","BARBARIAN_LOSS"].includes(view.state.phase);
  let actions=view.legal_actions.filter(a=>pending || a.type==="EndTurn" || matchesSelection(a));
  $("choices").style.display=(actions.length||pending)?"block":"none"; box.replaceChildren();
  for(const action of actions) { const b=document.createElement("button"); b.textContent=actionLabel(action); b.title=actionKey(action); b.onclick=()=>applyAction(action); box.append(b); }
}
function renderPlayers() {
  const root=$("players"); root.replaceChildren();
  for(const p of view.state.players) { const div=document.createElement("div"); div.className=`player ${p.id===view.acting_player?"active":""}`; div.style.borderColor=COLORS[p.id];
    div.innerHTML=`<h3><span>Player ${p.id+1}</span><span>${p.id===view.acting_player?"ACTING":""}</span></h3><div class="hand"></div>`; const hand=div.querySelector(".hand");
    for(const [name,count] of Object.entries({...p.resources,...p.commodities})) hand.insertAdjacentHTML("beforeend",`<span class="chip" title="${name.toLowerCase()}">${name.slice(0,3)}<b>${count}</b></span>`);
    hand.insertAdjacentHTML("beforeend",`<span class="chip" title="Defender victory points">Defender VP<b>${p.defender_points}</b></span><span class="chip" title="Progress-card rewards awaiting a future resolution module">Pending cards<b>${p.pending_progress_draws}</b></span>`); root.append(div);
  }
}
function render() {
  $("scenario-title").textContent=view.scenario.title; $("scenario-help").textContent=view.scenario.instructions; $("turn").textContent=view.state.turn; $("phase").textContent=view.state.phase.replaceAll("_"," "); $("acting").textContent=`Player ${view.acting_player+1}`;
  $("barbarian").textContent=`${view.state.barbarian_distance}/${view.state.barbarian_start_distance}`; $("barbarian-track").innerHTML=Array.from({length:view.state.barbarian_start_distance},(_,i)=>`<i class="${i>=view.state.barbarian_distance?"hot":""}"></i>`).join("");
  $("revision").textContent=`Session revision ${view.revision}`; $("undo").disabled=!view.log.length; $("roll").disabled=view.state.phase!=="BEFORE_ROLL";
  renderBoard(); renderChoices(); renderPlayers();
  const log=$("log"); log.replaceChildren(); for(const item of [...view.log].reverse()) { const li=document.createElement("li"); li.innerHTML=`<code>${actionLabel(item.action)}</code><small>${item.changes.join(" · ")}</small>`; log.append(li); }
  diceChanged();
}
function renderVerificationBoard(frame) {
  const svg=$("verification-board"); svg.replaceChildren();
  if(!frame) return;
  const state=frame.state.board, layout=frame.layout, bounds=layout.view_box||{x:0,y:0,width:layout.width,height:layout.height};
  svg.setAttribute("viewBox",`${bounds.x} ${bounds.y} ${bounds.width} ${bounds.height}`);
  for(const [id,hex] of Object.entries(state.hexes)) {
    const c=layout.hexes[id]; svg.append(svgEl("polygon",{points:polygonPoints(c),class:`hex terrain-${hex.terrain}`}));
    svg.append(svgEl("text",{x:c.x,y:c.y-25,class:"hex-name"},id.replaceAll("_"," ")));
    if(hex.number) { svg.append(svgEl("circle",{cx:c.x,cy:c.y,r:18,class:"number-token"})); svg.append(svgEl("text",{x:c.x,y:c.y,class:"number-text"},hex.number)); }
    if(state.robber_hex===id) { svg.append(svgEl("circle",{cx:c.x-28,cy:c.y+27,r:13,class:"marker"})); svg.append(svgEl("text",{x:c.x-28,y:c.y+27,class:"marker-text"},"R")); }
    if(state.pirate_hex===id) { svg.append(svgEl("circle",{cx:c.x+28,cy:c.y+27,r:13,class:"marker"})); svg.append(svgEl("text",{x:c.x+28,y:c.y+27,class:"marker-text"},"P")); }
  }
  for(const [id,edge] of Object.entries(state.edges)) {
    const a=layout.vertices[edge.a],b=layout.vertices[edge.b]; svg.append(svgEl("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,class:"edge-base"}));
    const route=state.routes[id]; if(route) svg.append(svgEl("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,class:`route ${route.kind} owner-${route.owner}`}));
  }
  for(const [id,p] of Object.entries(layout.vertices)) {
    svg.append(svgEl("circle",{cx:p.x,cy:p.y,r:7,class:"vertex-hit"}));
    const building=state.buildings[id]; if(building) { const shape=building.kind==="SETTLEMENT"?"polygon":"rect"; const attrs=shape==="polygon"?{points:`${p.x-10},${p.y+7} ${p.x-10},${p.y-5} ${p.x},${p.y-14} ${p.x+10},${p.y-5} ${p.x+10},${p.y+7}`}:{x:p.x-13,y:p.y-12,width:26,height:20,rx:2}; svg.append(svgEl(shape,{...attrs,class:`building owner-${building.owner}`})); }
    const knight=state.knights[id]; if(knight) { svg.append(svgEl("circle",{cx:p.x,cy:p.y,r:11,class:`knight owner-${knight.owner} ${knight.active?"":"inactive"}`})); svg.append(svgEl("text",{x:p.x,y:p.y,class:"marker-text"},String({BASIC:1,STRONG:2,MIGHTY:3}[knight.level]))); }
  }
}
function selectVerification(index) { verificationCheck=index; verificationFrame=0; renderVerification(); }
function flattenVerification(value, prefix="", output={}) {
  if(value!==null && typeof value==="object" && !Array.isArray(value)) {
    for(const [key,item] of Object.entries(value)) flattenVerification(item,prefix?`${prefix} · ${key}`:key,output);
  } else output[prefix||"value"]=value;
  return output;
}
function verificationValue(value) {
  if(typeof value==="boolean") return value?"Yes":"No";
  if(value===null) return "—";
  if(Array.isArray(value)) return value.map(verificationValue).join(", ")||"None";
  return String(value);
}
function renderVerificationComparison(result) {
  const root=$("verification-values"), expected=flattenVerification(result.expected), actual=flattenVerification(result.actual);
  root.replaceChildren();
  const status=document.createElement("p");status.className=`verification-status ${result.status}`;status.textContent=`Status: ${result.status.toUpperCase()}`;root.append(status);
  const table=document.createElement("table"),head=document.createElement("thead"),header=document.createElement("tr");
  for(const label of ["Check","Expected","Actual"]) { const th=document.createElement("th");th.textContent=label;header.append(th); } head.append(header);table.append(head);
  const body=document.createElement("tbody");
  for(const key of new Set([...Object.keys(expected),...Object.keys(actual)])) { const row=document.createElement("tr");const values=[key.replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase()),verificationValue(expected[key]),verificationValue(actual[key])];for(const value of values){const cell=document.createElement("td");cell.textContent=value;row.append(cell);}body.append(row); }
  table.append(body);root.append(table);
  if(result.error) { const error=document.createElement("p");error.className="verification-error";error.textContent=`Error: ${result.error}`;root.append(error); }
}
function renderVerification() {
  const results=verificationReport.results, result=results[verificationCheck], frame=result.frames[verificationFrame];
  for(const [index,item] of [...$("verification-results").children].entries()) item.classList.toggle("selected",index===verificationCheck);
  $("verification-frame-title").textContent=frame?.label||"No playback frame";
  $("verification-frame-meta").textContent=frame?`${frame.action?actionLabel(frame.action):"Initial position"} · ${frame.state.phase.replaceAll("_"," ")} · acting Player ${frame.state.acting_player+1}`:"";
  $("verification-frame-count").textContent=frame?`${verificationFrame+1} / ${result.frames.length}`:"";
  $("verification-previous").disabled=verificationFrame===0; $("verification-next").disabled=!frame||verificationFrame===result.frames.length-1;
  renderVerificationComparison(result);
  const players=$("verification-players"); players.replaceChildren();
  if(frame) for(const p of frame.state.players) { const row=document.createElement("div");row.className="verification-player";row.style.borderColor=COLORS[p.id];const holdings={...p.resources,...p.commodities};row.innerHTML=`<strong>Player ${p.id+1}</strong> ${Object.entries(holdings).map(([name,count])=>`${name.toLowerCase().replaceAll("_"," ")} ${count}`).join(" · ")} · Defender VP ${p.defender_points} · Pending cards ${p.pending_progress_draws}`;players.append(row); }
  renderVerificationBoard(frame);
}
async function runVerification() {
  try {
    $("run-verification").disabled=true; verificationReport=await request("/verification",{method:"POST",body:"{}"});
    $("verification-notice").textContent=`${verificationReport.notice} ${verificationReport.summary.passed} passed, ${verificationReport.summary.failed} failed, ${verificationReport.summary.unsupported} unsupported.`;
    const root=$("verification-results"); root.replaceChildren();
    verificationReport.results.forEach((result,index)=>{const li=document.createElement("li");li.className=`${result.status} category-${result.category}`;const button=document.createElement("button");button.type="button";button.innerHTML=`<strong>${result.status.toUpperCase()} · ${result.title}</strong><small>${result.category.toUpperCase()} · ${result.detail}</small>`;button.onclick=()=>selectVerification(index);li.append(button);if(result.source.url){const a=document.createElement("a");a.href=result.source.url;a.target="_blank";a.rel="noreferrer";a.textContent=result.source.label;li.append(a);}else{const small=document.createElement("small");small.textContent=result.source.label;li.append(small);}root.append(li);});
    $("verification").hidden=false; selectVerification(0); root.scrollTop=0; $("verification").scrollIntoView({behavior:"smooth"});
  } catch(error) { toast(error.message); }
  finally { $("run-verification").disabled=false; }
}
function diceChanged(){const total=Number($("red-die").value)+Number($("yellow-die").value); $("roll-total").textContent=`Total ${total}`; $("seven-warning").style.display=total===7?"block":"none"; $("roll").disabled=!view||view.state.phase!=="BEFORE_ROLL"||total===7;}
async function init(){
  for(const id of ["red-die","yellow-die"]) { for(let i=1;i<=6;i++) $(id).add(new Option(i,i)); $(id).onchange=diceChanged; } $("red-die").value=2; $("yellow-die").value=6;
  try { const data=await request("/scenarios"); for(const s of data.scenarios) $("scenario").add(new Option(s.title,s.id)); await loadScenario(); diceChanged(); } catch(error){toast(error.message);}
}
$("new-session").onclick=loadScenario;
$("run-verification").onclick=runVerification;
$("close-verification").onclick=()=>{$("verification").hidden=true;document.querySelector(".toolbar").scrollIntoView({behavior:"smooth"});};
$("verification-previous").onclick=()=>{if(verificationFrame>0){verificationFrame--;renderVerification();}};
$("verification-next").onclick=()=>{const frames=verificationReport?.results[verificationCheck].frames||[];if(verificationFrame<frames.length-1){verificationFrame++;renderVerification();}};
document.addEventListener("keydown", event=>{if(event.key==="Escape"&&selected){selected=null;renderBoard();renderChoices();}});
$("scenario").onchange=()=>{const option=$("scenario").selectedOptions[0]; if(option) $("scenario-help").textContent="Press Load scenario to start this fixed position.";};
$("undo").onclick=async()=>{try{view=await request(`/sessions/${view.session_id}/undo`,{method:"POST",body:JSON.stringify({revision:view.revision})});selected=null;render();}catch(e){toast(e.message);}};
$("reset").onclick=async()=>{try{view=await request(`/sessions/${view.session_id}/reset`,{method:"POST",body:JSON.stringify({revision:view.revision})});selected=null;render();}catch(e){toast(e.message);}};
$("roll").onclick=()=>applyAction({type:"RollDice",red:Number($("red-die").value),yellow:Number($("yellow-die").value),event:$("event-die").value});
$("export").onclick=async()=>{try{const replay=await request(`/sessions/${view.session_id}/replay`); const blob=new Blob([JSON.stringify(replay,null,2)],{type:"application/json"}); const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=`catan-${view.scenario.id}-replay.json`;a.click();URL.revokeObjectURL(a.href);}catch(e){toast(e.message);}};
$("import").onclick=()=>$("replay-file").click(); $("replay-file").onchange=async(e)=>{try{const replay=JSON.parse(await e.target.files[0].text());view=await request("/sessions",{method:"POST",body:JSON.stringify({replay})});$("scenario").value=view.scenario.id;selected=null;render();toast("Replay imported successfully");}catch(error){toast(error.message);}e.target.value="";};
init();
