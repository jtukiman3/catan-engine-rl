// UI lab: open the web client at /#lab to click through choice dialogs with mocked game state.
// Nothing is sent to a server; "submitted" actions are shown in the panel instead.
{
const R=["BRICK","LUMBER","WOOL","GRAIN","ORE"],C=["CLOTH","PAPER","COIN"];
const seats=[{name:"You"},{name:"Ana"},{name:"Ben"},{name:"Cleo"}];
function baseGame(extra={}){
  return {
    phase:"action",current_player:0,winner:null,expansions:["cities_knights"],barbarian:{attacked:true},
    you:{id:0,resources:{BRICK:1,LUMBER:2,WOOL:4,GRAIN:5,ORE:2},commodities:{CLOTH:1,PAPER:0,COIN:2},ports:[{resource:"GRAIN",ratio:2}],
      development_cards:["YEAR_OF_PLENTY","MONOPOLY"],new_development_cards:[],
      progress_cards:["ALCHEMIST","RESOURCE_MONOPOLY","TRADE_MONOPOLY","MERCHANT_FLEET","SPY","MASTER_MERCHANT","DESERTER"]},
    players:[{id:0,public_hand_count:17,progress_count:7,score:5},{id:1,public_hand_count:6,progress_count:2,score:7},{id:2,public_hand_count:3,progress_count:0,score:6},{id:3,public_hand_count:9,progress_count:4,score:4}],
    knights:{a:{owner:1,level:"BASIC"},b:{owner:1,level:"STRONG"},c:{owner:3,level:"BASIC"}},
    bank:{BRICK:19,LUMBER:18,WOOL:15,GRAIN:14,ORE:17},commodity_bank:{CLOTH:12,PAPER:11,COIN:10},
    bank_trade_bulk:true,legal_actions:[],...extra};
}
function load(game){view={room:"LAB",revision:(view?.revision||0)+1,seat:0,seats,game};room="LAB";token="lab";return game}
const zero=()=>Object.fromEntries(R.map(r=>[r,0]));
const cards=o=>({...zero(),...o});
// A pending player trade, shown in the on-board trade panel (not a dialog).
function tradeState({from=1,to="all",give,receive={},responses=[],acting,you=0,legal}){
  const g=load(baseGame({expansions:[],barbarian:null,phase:"trade_response",trade_review:true,current_player:from}));
  g.you.id=you;g.pending_trade={id:7,from,to,give:cards(give),receive:cards(receive),responses};
  g.acting_players=acting;g.legal_actions=legal;$("table").hidden=false;renderTradeOffer(g);
  $("tradeOffer").scrollIntoView?.({block:"center"});return g;
}
const prog=(card,list)=>list.map(x=>({type:"play_progress",card,...x}));
const scenarios=[
  ["Trades",[
    ["Bank trade · 2:1 Grain harbor",()=>{const g=load(baseGame({expansions:[],barbarian:null}));const rate=r=>r==="GRAIN"?2:4;g.legal_actions=R.flatMap(a=>R.filter(b=>b!==a&&g.you.resources[a]>=rate(a)).map(b=>({type:"maritime_trade",give:a,get:b,ratio:rate(a)})));bankTradeDialog(g.legal_actions,g)}],
  ]],
  ["Player trades (two rounds)",[
    ["Make an offer · receive side optional",()=>{const g=load(baseGame({expansions:[],barbarian:null,trade_review:true}));g.legal_actions=[{type:"propose_trade",to:"all"},...[1,2,3].map(to=>({type:"propose_trade",to}))];parameterize("propose_trade",g.legal_actions[0],g)}],
    ["Ana offers 2 Ore for 1 Grain · answer",()=>tradeState({give:{ORE:2},receive:{GRAIN:1},acting:[0,2,3],responses:[{player:3,status:"declined"}],legal:[{type:"accept_trade",id:7},{type:"counter_trade",id:7},{type:"reject_trade",id:7}]})],
    ["Ana asks “what would you give for 2 Ore?”",()=>tradeState({give:{ORE:2},acting:[0,2,3],legal:[{type:"counter_trade",id:7},{type:"reject_trade",id:7}]})],
    ["Counter-offer composer",()=>{const g=tradeState({give:{ORE:2},receive:{GRAIN:1},acting:[0,2,3],legal:[{type:"accept_trade",id:7},{type:"counter_trade",id:7},{type:"reject_trade",id:7}]});playerTradeDialog({type:"counter_trade",id:7},g)}],
    ["You offered · answers coming in",()=>tradeState({from:0,give:{GRAIN:4},receive:{BRICK:1,WOOL:1},acting:[2,3],responses:[{player:1,status:"accepted"}],legal:[{type:"confirm_trade",id:7,player:1},{type:"cancel_trade",id:7}]})],
    ["You offered · round two, pick a partner",()=>tradeState({from:0,give:{GRAIN:4},receive:{BRICK:1,WOOL:1},acting:[0],responses:[{player:1,status:"accepted"},{player:2,status:"countered",give:cards({GRAIN:3}),receive:cards({BRICK:1,WOOL:1})},{player:3,status:"declined"}],legal:[{type:"confirm_trade",id:7,player:1},{type:"confirm_trade",id:7,player:2},{type:"cancel_trade",id:7}]})],
    ["You asked for offers · counters in",()=>tradeState({from:0,give:{GRAIN:3},acting:[0],responses:[{player:1,status:"countered",give:cards({GRAIN:3}),receive:cards({ORE:1})},{player:2,status:"countered",give:cards({GRAIN:2}),receive:cards({BRICK:1})},{player:3,status:"declined"}],legal:[{type:"confirm_trade",id:7,player:1},{type:"confirm_trade",id:7,player:2},{type:"cancel_trade",id:7}]})],
    ["Watching Ana trade with Ben",()=>tradeState({you:3,from:1,give:{ORE:1},receive:{WOOL:2},acting:[1],responses:[{player:0,status:"declined"},{player:2,status:"accepted"},{player:3,status:"declined"}],legal:[]})],
  ]],
  ["Development cards",[
    ["Year of Plenty",()=>{const g=load(baseGame({expansions:[],barbarian:null}));g.legal_actions=R.flatMap(a=>R.map(b=>({type:"play_development",card:"YEAR_OF_PLENTY",resources:[a,b]})));showDevelopmentCard("YEAR_OF_PLENTY")}],
    ["Year of Plenty · 1 Ore left in bank",()=>{const g=load(baseGame({expansions:[],barbarian:null}));g.bank.ORE=1;g.legal_actions=R.flatMap(a=>R.map(b=>({type:"play_development",card:"YEAR_OF_PLENTY",resources:[a,b]}))).filter(a=>a.resources.join()!=="ORE,ORE");showDevelopmentCard("YEAR_OF_PLENTY")}],
    ["Monopoly",()=>{const g=load(baseGame({expansions:[],barbarian:null}));g.legal_actions=R.map(r=>({type:"play_development",card:"MONOPOLY",resource:r}));showDevelopmentCard("MONOPOLY")}],
  ]],
  ["Progress cards (C&K)",[
    ["Alchemist (before rolling)",()=>{const g=load(baseGame({phase:"roll"}));g.legal_actions=prog("ALCHEMIST",[1,2,3,4,5,6].flatMap(a=>[1,2,3,4,5,6].map(b=>({dice:[a,b]}))));showProgressCard("ALCHEMIST")}],
    ["Resource Monopoly",()=>{const g=load(baseGame());g.legal_actions=prog("RESOURCE_MONOPOLY",R.map(resource=>({resource})));showProgressCard("RESOURCE_MONOPOLY")}],
    ["Trade Monopoly",()=>{const g=load(baseGame());g.legal_actions=prog("TRADE_MONOPOLY",C.map(commodity=>({commodity})));showProgressCard("TRADE_MONOPOLY")}],
    ["Merchant Fleet",()=>{const g=load(baseGame());g.legal_actions=prog("MERCHANT_FLEET",[...R,...C].map(material=>({material})));showProgressCard("MERCHANT_FLEET")}],
    ["Spy · pick a player",()=>{const g=load(baseGame());g.legal_actions=prog("SPY",[{player:1},{player:3}]);showProgressCard("SPY")}],
    ["Master Merchant · pick a player",()=>{const g=load(baseGame());g.legal_actions=prog("MASTER_MERCHANT",[{player:1},{player:2}]);showProgressCard("MASTER_MERCHANT")}],
    ["Deserter · pick a player",()=>{const g=load(baseGame());g.legal_actions=prog("DESERTER",[{player:1},{player:3}]);showProgressCard("DESERTER")}],
  ]],
  ["Follow-up choices (C&K)",[
    ["Spy · take one of Ana's cards",()=>{const g=load(baseGame({phase:"progress_choice",progress_choice:{kind:"spy",actor:0,target:1,cards:{},revealed_progress_cards:["INVENTOR","BISHOP","WEDDING","INVENTOR"]}}));g.legal_actions=["BISHOP","INVENTOR","WEDDING"].map(card=>({type:"progress_choice",card}));choose(g.legal_actions)}],
    ["Master Merchant · take 2 from Ana",()=>{const g=load(baseGame({phase:"progress_choice",progress_choice:{kind:"master_merchant",actor:0,target:1,cards:{BRICK:0,LUMBER:1,WOOL:2,GRAIN:0,ORE:3,CLOTH:0,PAPER:1,COIN:0}}}));const a={type:"progress_choice",choice:"take",count:2};g.legal_actions=[a];parameterizeProgressChoice(a,g)}],
    ["Wedding · give 2",()=>{const g=load(baseGame({phase:"progress_choice"}));g.progress_choice={cards:{...g.you.resources,...g.you.commodities}};const a={type:"progress_choice",choice:"give",count:2};g.legal_actions=[a];parameterizeProgressChoice(a,g)}],
    ["Saboteur · discard half (8)",()=>{const g=load(baseGame({phase:"progress_choice"}));g.progress_choice={cards:{...g.you.resources,...g.you.commodities}};const a={type:"progress_choice",choice:"discard",count:8};g.legal_actions=[a];parameterizeProgressChoice(a,g)}],
    ["Commercial Harbor · return a commodity",()=>{const g=load(baseGame({phase:"progress_choice"}));g.legal_actions=["CLOTH","COIN"].map(commodity=>({type:"progress_choice",commodity}));choose(g.legal_actions)}],
    ["Aqueduct · pick a resource",()=>{const g=load(baseGame({phase:"choose_aqueduct"}));g.legal_actions=R.map(resource=>({type:"choose_aqueduct",resource}));choose(g.legal_actions)}],
  ]],
  ["Existing dialogs (for comparison)",[
    ["Discard 7 cards (robber)",()=>{const g=load(baseGame({phase:"discard",expansions:[],barbarian:null}));const a={type:"discard",count:7};g.legal_actions=[a];parameterize("discard",a,g)}],
    ["Gold field · choose 2",()=>{const g=load(baseGame({phase:"choose_gold",expansions:["seafarers"],barbarian:null}));const a={type:"choose_gold",count:2};g.legal_actions=[a];parameterize("choose_gold",a,g)}],
  ]],
];
const store=(k,v)=>{try{localStorage.setItem(k,v)}catch{}},read=k=>{try{return localStorage.getItem(k)}catch{return null}};
submit=async action=>{log(action);return true};
post=async()=>true;
// Real positions run the real client; mocked scenarios only draw what they need.
const realRenderGame=renderGame;let liveOn=false;
renderGame=()=>{if(liveOn)realRenderGame()};
function liveState(state,layouts){
  const v=structuredClone(state.view);v.game.layout=layouts[state.layout];v.room="LAB";view=v;room="LAB";token="lab";liveOn=true;
  render();$("labHint").textContent=state.hint||"";$("labHint").hidden=!state.hint;
  const o=state.open||{},legal=v.game.legal_actions||[];
  if(o.select){selectedType="play_progress";selectedProgressCard=o.select;[selectedInventorHex=null,selectedInventorSecond=null]=o.hexes||[];renderGame()}
  else if(o.target){selectedType=o.target.type;selectedSource=o.target.source;renderGame()}
  else if(o.progress)showProgressCard(o.progress);
  else if(o.development)showDevelopmentCard(o.development);
  else if(o.improve)chooseImprovement(legal.filter(a=>a.type==="improve_city"));
}
// Served by the lab server; the published artifact bakes the same bundle into window.LAB_STATES.
async function realStates(){
  let bundle=window.LAB_STATES;
  if(!bundle)try{const r=await fetch("/api/lab/states");if(r.ok)bundle=await r.json()}catch{}
  if(!bundle?.states?.length)return [];
  const groups=new Map();
  for(const st of bundle.states){if(!groups.has(st.group))groups.set(st.group,[]);groups.get(st.group).push([st.label,()=>liveState(st,bundle.layouts)])}
  return [...groups];
}
function log(action){
  const li=document.createElement("li");li.textContent=JSON.stringify(action);
  $("labLog").prepend(li);$("labLogEmpty").hidden=true;toast("Would send: "+(action.type||"action"));
}
const style=document.createElement("style");style.textContent=`
#lab{position:fixed;inset:0 auto 0 0;width:300px;overflow:auto;z-index:20;padding:16px;background:var(--paper,#fff);color:var(--ink,#122);border-right:1px solid var(--line,#ccd);font:14px/1.4 system-ui,sans-serif}
#lab h1{font-size:1.1rem;margin:0 0 4px}#lab h2{font-size:.78rem;margin:16px 0 6px;color:var(--muted,#567)}
#lab p{margin:0 0 8px;font-size:.8rem;color:var(--muted,#567)}
#lab button.scn{display:block;width:100%;text-align:left;margin:0 0 5px;padding:8px 10px;min-height:38px;border-radius:8px;font-size:.85rem}
#lab button.scn.on{outline:2px solid var(--deep,#2a6);}
#lab .lab-hint{background:#fff3c4;color:#4a3a00;padding:6px 8px;border-radius:6px}
#lab ol{padding-left:18px;margin:6px 0;font:11px/1.35 ui-monospace,monospace;word-break:break-all}#lab ol li{margin-bottom:6px}
#lab .row{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}#lab .row button{min-height:36px;padding:6px 10px;font-size:.8rem;border-radius:8px}
body.lab-on main,body.lab-on #gameHeader{margin-left:300px}
.modal{z-index:6}body.lab-on .modal{left:300px}
@media(max-width:700px){#lab{position:static;width:auto;border:0;border-bottom:1px solid var(--line,#ccd)}body.lab-on main,body.lab-on #gameHeader{margin-left:0}body.lab-on .modal{left:0}}`;
document.head.appendChild(style);
const panel=document.createElement("aside");panel.id="lab";
(async()=>{
scenarios.unshift(...await realStates());
panel.innerHTML=`<h1>UI lab</h1><p>Nothing is sent. “Real board” groups are real game positions running the full client; the rest are mocked dialogs.</p><p id="labHint" class="lab-hint" hidden></p>${scenarios.map(([group,items],gi)=>`<h2>${group}</h2>${items.map(([label],i)=>`<button class="scn" data-g="${gi}" data-i="${i}">${label}</button>`).join("")}`).join("")}<div class="row"><button id="labPhone" type="button">Open phone-size window</button><button id="labTheme" type="button">Toggle dark/light</button></div><h2>Would send</h2><p id="labLogEmpty">Confirm a dialog to see the exact action here.</p><ol id="labLog"></ol>`;
document.body.prepend(panel);document.body.classList.add("lab-on");
const key=b=>scenarios[b.dataset.g][0]+"/"+scenarios[b.dataset.g][1][b.dataset.i][0];
panel.querySelectorAll(".scn").forEach(b=>b.onclick=()=>{panel.querySelectorAll(".scn").forEach(x=>x.classList.toggle("on",x===b));closeDialog();$("tradeOffer").hidden=true;$("table").hidden=true;$("inventorPanel").hidden=true;$("labHint").hidden=true;liveOn=false;selectedType=selectedProgressCard=selectedInventorHex=selectedInventorSecond=selectedSource=selectedActionTrack=null;scenarios[b.dataset.g][1][b.dataset.i][1]();store("lab:last",key(b))});
$("labPhone").onclick=()=>window.open(location.href,"catanlab","width=400,height=860");
$("labTheme").onclick=()=>{const r=document.documentElement,next=r.dataset.theme==="dark"?"light":"dark";r.dataset.theme=next;try{localStorage.setItem("catan:theme",next)}catch{}};
const last=read("lab:last");
[...panel.querySelectorAll(".scn")].find(b=>key(b)===last)?.click();
})();
}
