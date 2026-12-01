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
const prog=(card,list)=>list.map(x=>({type:"play_progress",card,...x}));
const scenarios=[
  ["Trades",[
    ["Bank trade · 2:1 Grain harbor",()=>{const g=load(baseGame({expansions:[],barbarian:null}));const rate=r=>r==="GRAIN"?2:4;g.legal_actions=R.flatMap(a=>R.filter(b=>b!==a&&g.you.resources[a]>=rate(a)).map(b=>({type:"maritime_trade",give:a,get:b,ratio:rate(a)})));bankTradeDialog(g.legal_actions,g)}],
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
    ["Spy · take one of Ana's cards",()=>{const g=load(baseGame({phase:"progress_choice"}));g.legal_actions=["BISHOP","INVENTOR","WEDDING"].map(card=>({type:"progress_choice",card}));choose(g.legal_actions)}],
    ["Master Merchant · take 2 from Ana",()=>{const g=load(baseGame({phase:"progress_choice",progress_choice:{cards:{BRICK:0,LUMBER:1,WOOL:2,GRAIN:0,ORE:3,CLOTH:0,PAPER:1,COIN:0}}}));const a={type:"progress_choice",choice:"take",count:2};g.legal_actions=[a];parameterizeProgressChoice(a,g)}],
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
post=async()=>true;renderGame=()=>{};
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
#lab ol{padding-left:18px;margin:6px 0;font:11px/1.35 ui-monospace,monospace;word-break:break-all}#lab ol li{margin-bottom:6px}
#lab .row{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}#lab .row button{min-height:36px;padding:6px 10px;font-size:.8rem;border-radius:8px}
body.lab-on main,body.lab-on header{margin-left:300px}
.modal{z-index:6}body.lab-on .modal{left:300px}
@media(max-width:700px){#lab{position:static;width:auto;border:0;border-bottom:1px solid var(--line,#ccd)}body.lab-on main,body.lab-on header{margin-left:0}body.lab-on .modal{left:0}}`;
document.head.appendChild(style);
const panel=document.createElement("aside");panel.id="lab";
panel.innerHTML=`<h1>UI lab</h1><p>Mocked game state, nothing is sent. Pick a scenario; the dialog opens over the page.</p>${scenarios.map(([group,items],gi)=>`<h2>${group}</h2>${items.map(([label],i)=>`<button class="scn" data-g="${gi}" data-i="${i}">${label}</button>`).join("")}`).join("")}<div class="row"><button id="labPhone" type="button">Open phone-size window</button><button id="labTheme" type="button">Toggle dark/light</button></div><h2>Would send</h2><p id="labLogEmpty">Confirm a dialog to see the exact action here.</p><ol id="labLog"></ol>`;
document.body.prepend(panel);document.body.classList.add("lab-on");
panel.querySelectorAll(".scn").forEach(b=>b.onclick=()=>{panel.querySelectorAll(".scn").forEach(x=>x.classList.toggle("on",x===b));closeDialog();scenarios[b.dataset.g][1][b.dataset.i][1]();store("lab:last",b.dataset.g+","+b.dataset.i)});
$("labPhone").onclick=()=>window.open(location.href,"catanlab","width=400,height=860");
$("labTheme").onclick=()=>{const r=document.documentElement,next=r.dataset.theme==="dark"?"light":"dark";r.dataset.theme=next;try{localStorage.setItem("catan:theme",next)}catch{}};
const last=(read("lab:last")||"").split(",");
panel.querySelector(`.scn[data-g="${last[0]}"][data-i="${last[1]}"]`)?.click();
}
