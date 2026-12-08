const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const app = fs.readFileSync("src/catan_engine/seafarers_web/app.js", "utf8");
const lifecycleStart = app.indexOf("const $=id=>document.getElementById(id)");
const lifecycleMarker = '\ndocument.querySelectorAll("[data-tab]").forEach';
const lifecycleMarkerAt = app.indexOf(lifecycleMarker, lifecycleStart) + 1;
const lifecycleEnd = app.indexOf("\n", lifecycleMarkerAt) + 1;
const restoreStart = app.indexOf("const retryDelay=");
const restoreEnd = app.indexOf("\n(async()=>", restoreStart);
assert.ok(lifecycleStart >= 0 && lifecycleEnd > lifecycleStart && restoreStart >= 0 && restoreEnd > restoreStart);

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return {promise, resolve, reject};
}

function response(status, body, statusText="") {
  return {ok: status >= 200 && status < 300, status, statusText, json: async () => body};
}

function harness() {
  const elements = new Map();
  const storage = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, {
      id, hidden: false, disabled: false, textContent: "", value: "", dataset: {},
      classList: {add(){}, remove(){}, toggle(){}},
    });
    return elements.get(id);
  };
  let fetchImpl = async () => { throw new Error("fetch not configured"); };
  let intervalId = 0;
  const context = vm.createContext({
    document: {getElementById: element, querySelectorAll: () => []},
    localStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
    location: {hash: "", pathname: "/", search: "", origin: "http://test"},
    history: {replaceState(){}},
    fetch: (...args) => fetchImpl(...args),
    AbortController,
    setInterval: () => ++intervalId,
    clearInterval() {},
    setTimeout,
    clearTimeout,
    console: {warn(){}},
    resetBoardCamera() {},
    resetPresentation() {},
    processGameEvents() {},
    renderCalls: 0,
    render() { this.renderCalls++; },
  });
  const source = app.slice(lifecycleStart, lifecycleEnd) + app.slice(restoreStart, restoreEnd) + `
    globalThis.testSession = {
      api, refresh, restoreSavedSession, restoreSeatLink, terminalSession, abandonReconnect, showReconnect,
      setState(state) {
        if ("room" in state) room=state.room;
        if ("token" in state) token=state.token;
        if ("view" in state) view=state.view;
        if ("poll" in state) poll=state.poll;
        if ("generation" in state) sessionGeneration=state.generation;
        if ("selectedType" in state) selectedType=state.selectedType;
        if ("selectedSource" in state) selectedSource=state.selectedSource;
        if ("drag" in state) drag=state.drag;
        if ("actionDialog" in state) actionDialog=state.actionDialog;
      },
      state() { return {room,token,view,poll,sessionGeneration,connectionFailures,selectedType,selectedSource,drag,actionDialog}; }
    };
  `;
  vm.runInContext(source, context);
  return {context, elements, storage, session: context.testSession, setFetch(fn) { fetchImpl = fn; }};
}

function actionHarness() {
  const start = app.indexOf("function smithChoiceAvailable");
  const end = app.indexOf("function bundle", start);
  assert.ok(start >= 0 && end > start);
  const elements = new Map();
  const inputs = new Map();
  let dialog = null, submitted = null, confirmed = null, toastText = null, closeCount = 0;
  const basicElement = id => {
    if (!elements.has(id)) elements.set(id, {id, hidden:false, value:"0", dataset:{}, className:"", querySelectorAll:()=>[]});
    return elements.get(id);
  };
  const tray = basicElement("actionTray");
  Object.defineProperty(tray, "innerHTML", {
    set(html) { this.html=html; this.buttons=[...html.matchAll(/data-type="([^"]+)"/g)].map(match=>({dataset:{type:match[1]}})); },
    get() { return this.html || ""; },
  });
  tray.querySelectorAll = () => tray.buttons || [];
  const context = vm.createContext({
    $: basicElement,
    document: {getElementById: basicElement, querySelectorAll: selector => inputs.get(selector) || []},
    view: {seats:[{name:"Host"},{name:'<img src=x onerror="bad()"> & Mate'}], game:{you:{ports:[]}}},
    room:"TEST",token:"host-token",actionDialog:null,trayMenu:null,
    selectedType: null,
    selectedSource: null,
    materialSymbols: {},
    colors: ["#e9785c","#55a9d1","#e5b74f","#83b488"], colorNames: ["Red","Blue","Yellow","Green"],
    labels: {progress_choice:"Resolve progress card", steal:"Choose a player"},
    pretty: value => String(value).toLowerCase().replaceAll("_", " ").replace(/\b\w/g, c=>c.toUpperCase()),
    esc: value => String(value).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])),
    bundle: values => Object.entries(values||{}).map(([key,n])=>`${n} ${key}`).join(", ") || "nothing",
    typeLabel: value => value,
    renderGame() {},
    openDialog(title, html) { dialog={title,html}; },
    closeDialog() { closeCount++; },
    submit(action) { submitted=action; },
    confirmAction(action) { confirmed=action; },
    toast(message) { toastText=message; },
  });
  vm.runInContext(app.slice(start, end) + `globalThis.testActions={renderActions,parameterize,parameterizeProgressChoice,choose,actionDetail,readCounts,resourceChoiceKey};`, context);
  return {
    context, elements, inputs, actions:context.testActions,
    result:()=>({dialog,submitted,confirmed,toastText,closeCount}),
    reset:()=>{dialog=submitted=confirmed=toastText=null;closeCount=0;},
  };
}

function developmentCardHarness() {
  const h=actionHarness(),c=h.context;
  c.room="CARDS";c.token="human";c.actionDialog=null;
  c.cardName=c.pretty;c.progressArt=()=>({color:"green",art:"progress artwork"});
  c.view={room:"CARDS",revision:4,seat:0,seats:[{name:"Host"}],game:{
    phase:"roll",current_player:0,winner:null,bank:{BRICK:19,LUMBER:19,WOOL:19,GRAIN:19,ORE:19},
    you:{id:0,development_cards:["KNIGHT","ROAD_BUILDING","YEAR_OF_PLENTY","MONOPOLY","VICTORY_POINT"],new_development_cards:["KNIGHT","VICTORY_POINT"]},
    legal_actions:[{type:"play_development",card:"KNIGHT"},{type:"play_development",card:"ROAD_BUILDING"},
      {type:"play_development",card:"MONOPOLY",resource:"GRAIN"},{type:"play_development",card:"MONOPOLY",resource:"ORE"},
      {type:"play_development",card:"YEAR_OF_PLENTY",resources:["BRICK","LUMBER"]}],
  }};
  vm.runInContext(app.slice(app.indexOf("const developmentArt="),app.indexOf("const progressIcons="))+
    app.slice(app.indexOf("function heldCard("),app.indexOf("function barbarianInfo(")),c);
  return h;
}

function developmentCardsExplainEveryCardAndKeepFreshCopiesUnplayable() {
  const h=developmentCardHarness(),c=h.context;
  for(const card of c.view.game.you.development_cards){
    c.showDevelopmentCard(card);
    assert.match(h.result().dialog.html,/Development card/);
    assert.match(h.result().dialog.html,/<svg/);
    assert.match(h.result().dialog.html,card==="VICTORY_POINT"?/private score immediately/:/before or after rolling/);
    assert.match(c.heldCard(card),/^<button type="button"/);
    assert.match(c.heldCard(card),/data-fresh="false"/);
  }
  c.showDevelopmentCard("VICTORY_POINT",true);
  assert.match(h.result().dialog.html,/disabled>Counted automatically/);
  h.elements.get("playHeldDevelopment").onclick();
  assert.equal(h.result().confirmed,null);
  assert.equal(h.result().submitted,null);
  assert.equal(c.developmentCardState("KNIGHT").actions.length,1);
  assert.equal(c.developmentCardState("KNIGHT",true).actions.length,0,"an older legal copy never unlocks the freshly bought copy");
  c.showDevelopmentCard("KNIGHT",true);
  assert.match(h.result().dialog.html,/Bought this turn/);
  assert.match(h.result().dialog.html,/disabled>Play this card/);
  h.elements.get("playHeldDevelopment").onclick();
  assert.equal(h.result().confirmed,null,"even a retained/programmatic click cannot play a fresh card");
  assert.match(c.heldCard("KNIGHT","",false,true),/data-fresh="true"/);
  assert.match(c.heldCard("KNIGHT","",false,true),/Next turn/);
}

function developmentCardPlayUsesOnlyCurrentLegalActionsAndConfirms() {
  const h=developmentCardHarness(),c=h.context,g=c.view.game;
  // Direct hand inspection never sends an action; Play still requires confirmation.
  c.showDevelopmentCard("KNIGHT");
  assert.equal(h.result().confirmed,null);assert.equal(h.result().submitted,null);
  h.elements.get("playHeldDevelopment").onclick();
  assert.equal(h.result().confirmed,g.legal_actions[0]);
  assert.equal(h.result().submitted,null);
  h.reset();c.showDevelopmentCard("MONOPOLY");
  h.elements.get("playHeldDevelopment").onclick();
  assert.match(h.result().dialog.html,/Grain/);assert.match(h.result().dialog.html,/Ore/);
  assert.ok(!h.result().dialog.html.includes("Year Of Plenty"));
  assert.equal(h.result().confirmed,null);assert.equal(h.result().submitted,null);
  // A single available bank combination is preserved exactly.
  c.showDevelopmentCard("YEAR_OF_PLENTY");h.elements.get("playHeldDevelopment").onclick();
  assert.equal(h.result().confirmed,g.legal_actions[4]);
  assert.equal(JSON.stringify(h.result().confirmed.resources),'["BRICK","LUMBER"]');
  h.reset();g.legal_actions=[{type:"play_development",card:"KNIGHT"}];
  c.renderActions(g);assert.ok(!h.elements.get("actionTray").buttons.some(b=>b.dataset.type==="play_development"),"cards are played from the hand, not the tray");
  c.showDevelopmentCard("KNIGHT");
  assert.equal(h.result().dialog.title,"Knight","the hand opens help even when there is just one card");
  assert.equal(h.result().submitted,null,"a single Knight must not be consumed by the generic action shortcut");
  c.chooseDevelopmentCards([{type:"play_development",card:"MONOPOLY",resource:"ORE"},{type:"play_development",card:"MONOPOLY",resource:"WOOL"},...g.legal_actions]);
  assert.equal((h.result().dialog.html.match(/data-inspect-development=/g)||[]).length,2,"the card picker groups resource variants under one card");
  assert.ok(!c.actionChoiceArt({type:"play_development",card:"ROAD_BUILDING"}).includes("progress artwork"),"base Road Building keeps its own artwork");
}

function yearOfPlentyUsesAResourcePickerInsteadOfEveryCombination() {
  const h=developmentCardHarness(),c=h.context,g=c.view.game,R=["BRICK","LUMBER","WOOL","GRAIN","ORE"];
  g.legal_actions=R.flatMap(a=>R.map(b=>({type:"play_development",card:"YEAR_OF_PLENTY",resources:[a,b]}))).filter(a=>a.resources.join()!=="ORE,ORE");
  const buttons=(attr)=>R.map(r=>{const b={dataset:{[attr]:r},disabled:false};return b});
  const adds=buttons("add"),removes=buttons("remove");
  h.inputs.set("[data-add]",adds);h.inputs.set("[data-remove]",removes);h.inputs.set("[data-add],[data-remove]",[...adds,...removes]);
  c.document.querySelector=()=>null;
  c.showDevelopmentCard("YEAR_OF_PLENTY");h.elements.get("playHeldDevelopment").onclick();
  assert.equal(h.result().dialog.title,"Year of Plenty");
  assert.equal((h.result().dialog.html.match(/class="picker-card"/g)||[]).length,5,"one tile per resource, not one button per combination");
  assert.ok(!h.result().dialog.html.includes("Card: "));
  assert.equal(h.result().confirmed,null);
  const add=r=>adds.find(b=>b.dataset.add===r),rm=r=>removes.find(b=>b.dataset.remove===r);
  add("ORE").onclick();
  assert.equal(add("ORE").disabled,true,"only one Ore is available, so a second cannot be added");
  assert.equal(h.elements.get("resourceConfirm").disabled,true);
  rm("ORE").onclick();add("GRAIN").onclick();add("GRAIN").onclick();
  assert.equal(add("BRICK").disabled,true,"two cards already chosen");
  assert.equal(h.elements.get("resourceConfirm").disabled,false);
  assert.equal(h.elements.get("resourceConfirm").textContent,"Take Grain + Grain");
  h.elements.get("resourceConfirm").onclick();
  assert.equal(JSON.stringify(h.result().submitted.resources),'["GRAIN","GRAIN"]');
}

function developmentCardUnavailableReasonsAndStaleClicksAreSafe() {
  const h=developmentCardHarness(),c=h.context,g=c.view.game;
  for(const [key,value] of [["revision",5],["seat",1]]){
    const previous=c.view[key];
    h.reset();c.showDevelopmentCard("KNIGHT");const stale=h.elements.get("playHeldDevelopment").onclick;
    c.view[key]=value;stale();
    assert.equal(h.result().confirmed,null);assert.equal(h.result().submitted,null);
    assert.match(h.result().toastText,/Game changed/);c.view[key]=previous;
  }
  h.reset();c.showDevelopmentCard("KNIGHT");const stale=h.elements.get("playHeldDevelopment").onclick;
  c.token="different human";stale();assert.equal(h.result().confirmed,null);c.token="human";
  c.showDevelopmentCard("KNIGHT");const recheck=h.elements.get("playHeldDevelopment").onclick;
  g.legal_actions=[];recheck();assert.equal(h.result().confirmed,null);assert.match(h.result().dialog.html,/disabled>Play this card/);
  assert.match(c.developmentCardState("KNIGHT").message,/Only one development card/);
  g.current_player=1;assert.match(c.developmentCardState("KNIGHT").message,/Wait for your turn/);
  g.current_player=0;g.special_build={is_special:true};assert.match(c.developmentCardState("KNIGHT").message,/classic special building/);
  g.special_build=null;g.phase="discard";assert.match(c.developmentCardState("KNIGHT").message,/Finish the current choice/);
  g.phase="action";g.bank={BRICK:0,ORE:0};assert.match(c.developmentCardState("YEAR_OF_PLENTY").message,/bank has no resource/);
  g.winner=1;assert.match(c.developmentCardState("KNIGHT").message,/game is over/);
  g.winner=null;g.you.development_cards=[];assert.match(c.developmentCardState("KNIGHT").message,/no longer in your hand/);
}

async function delayedPollCannotRollBackView() {
  const h = harness();
  const slow = deferred();
  let notifications=0;h.context.processGameEvents=()=>notifications++;
  let calls = 0;
  h.setFetch(() => { calls++; return slow.promise; });
  h.session.setState({room:"ABC123", token:"seat", view:{room:"ABC123", revision:10}, generation:4});
  const first = h.session.refresh();
  const overlapping = h.session.refresh();
  assert.equal(calls, 1, "overlapping polls should share one request");
  h.session.setState({view:{room:"ABC123", revision:14}});
  slow.resolve(response(200, {room:"ABC123", revision:10}));
  await Promise.all([first, overlapping]);
  assert.equal(h.session.state().view.revision, 14, "a delayed older response must be ignored");

  h.setFetch(async () => response(200, {room:"ABC123", revision:15}));
  await h.session.refresh();
  assert.equal(h.session.state().view.revision, 15, "a newer room revision should be accepted");
  assert.equal(notifications,1,"only accepted new views trigger presentation events");
}

async function activeSessionDistinguishesTransientAndTerminalFailures() {
  const h = harness();
  h.storage.set("seafarers:ABC123", "seat");
  h.session.setState({room:"ABC123", token:"seat", view:{room:"ABC123", revision:1}, poll:99, generation:2});
  h.setFetch(async () => { throw new TypeError("network down"); });
  await h.session.refresh();
  await h.session.refresh();
  assert.equal(h.session.state().token, "seat");
  assert.equal(h.storage.get("seafarers:ABC123"), "seat");
  assert.match(h.elements.get("connectionStatus").textContent, /reconnecting/i);

  h.setFetch(async () => response(404, {error:"room not found"}, "Not Found"));
  await h.session.refresh();
  assert.equal(h.session.state().room, null);
  assert.equal(h.storage.has("seafarers:ABC123"), false);
  assert.equal(h.elements.get("landing").hidden, false);
  assert.equal(h.elements.get("joinCode").value, "ABC123");
  assert.match(h.elements.get("landingError").textContent, /no longer available/i);
}

async function restoreKeepsTokenAcrossTransientFailure() {
  const h = harness();
  h.storage.set("seafarers:ABC123", "saved-seat");
  h.setFetch(async () => { throw new TypeError("offline"); });
  await h.session.restoreSavedSession("ABC123", 2, 0);
  assert.equal(h.session.state().token, "saved-seat");
  assert.equal(h.storage.get("seafarers:ABC123"), "saved-seat");
  assert.equal(h.elements.get("reconnectPanel").hidden, false);
  assert.match(h.elements.get("landingError").textContent, /saved seat has been kept/i);

  h.setFetch(async () => response(403, {error:"invalid seat token"}, "Forbidden"));
  await h.session.restoreSavedSession("ABC123", 1, 0);
  assert.equal(h.session.state().token, null);
  assert.equal(h.storage.has("seafarers:ABC123"), false);
  assert.match(h.elements.get("landingError").textContent, /no longer valid/i);
}

async function hungRequestTimesOutAndSessionTeardownClearsInteraction() {
  const h = harness();
  h.setFetch((_url, options) => new Promise((_resolve, reject) => {
    options.signal.addEventListener("abort", () => {
      const error = new Error("aborted");
      error.name = "AbortError";
      reject(error);
    });
  }));
  await assert.rejects(h.session.api("/rooms/ABC123", {}, "seat", 5), error => error.code === "TIMEOUT");

  h.storage.set("seafarers:ABC123", "seat");
  h.context.document.getElementById("dialog").hidden=false;
  h.session.setState({
    room:"ABC123",token:"seat",view:{room:"ABC123",revision:2},generation:7,
    selectedType:"move_ship",selectedSource:"e5",drag:{pointerId:4},actionDialog:{revision:2},
  });
  assert.equal(h.session.terminalSession({status:404},"ABC123","seat",7),true);
  assert.equal(h.elements.get("dialog").hidden,true);
  assert.equal(h.session.state().selectedType,null);
  assert.equal(h.session.state().selectedSource,null);
  assert.equal(h.session.state().drag,null);
  assert.equal(h.session.state().actionDialog,null);
}

function capabilityParsingRestrictsLegacyServers() {
  const start=app.indexOf("function parseScenarioCapabilities");
  const end=app.indexOf("function updatePlayerChoices",start);
  const context=vm.createContext({scenarioCatalog:[]});
  vm.runInContext(app.slice(start,end)+"globalThis.capabilities={parseScenarioCapabilities,scenariosForMode};",context);
  const legacy=context.capabilities.parseScenarioCapabilities({scenarios:[
    {id:"new-shores",title:"New Shores",players:[3,4]},
    {id:"four-islands",title:"Four Islands",players:[4]},
  ]});
  assert.equal(legacy.citiesKnights,false);
  assert.deepEqual(
    Array.from(context.capabilities.scenariosForMode("seafarers",legacy.items),item=>item.id),
    ["new-shores","four-islands"],
  );
  const current=context.capabilities.parseScenarioCapabilities({scenarios:[
    ...legacy.items,{id:"base",title:"CATAN",players:[3,4]},
  ]});
  assert.equal(current.citiesKnights,true);
  assert.deepEqual(Array.from(context.capabilities.scenariosForMode("cities_knights",current.items),item=>item.id),["base"]);
  const extended=context.capabilities.parseScenarioCapabilities({scenarios:[
    {id:"base",title:"CATAN",players:[3,4,5,6,7,"6"]},
    {id:"new-shores",title:"New Shores",players:[3,4]},
  ],game_options:["turn_rule"]});
  assert.deepEqual(Array.from(extended.items[0].players),[3,4,5,6]);
  assert.deepEqual(Array.from(extended.items[1].players),[3,4]);
  assert.equal(extended.turnRules,true);
  assert.equal(legacy.turnRules,false);
}

function regularTurnTrayKeepsFixedSlots() {
  const h = actionHarness(), c = h.context, tray = h.elements.get("actionTray");
  c.view = {seats:[{name:"Host"}], game:{}};
  const order = () => tray.buttons.map(b => b.dataset.type).join(",");
  const base = {phase:"action", current_player:0, you:{id:0, resources:{BRICK:1, LUMBER:1, WOOL:0, GRAIN:0, ORE:0}}, expansions:[],
    legal_actions:[{type:"build_route", edge:"e1"}, {type:"propose_trade"}, {type:"end_turn"}]};
  h.actions.renderActions(base);
  assert.equal(order(), "end_turn,buy_development,trade", "closed menus show only the turn slot, single buttons and Trade");
  assert.match(tray.html, /data-menu="build"[^>]*aria-expanded="false"/);
  c.trayMenu = "build";
  h.actions.renderActions(base);
  const expected = "end_turn,build_route,build_settlement,build_city,buy_development,trade";
  assert.equal(order(), expected, "an open menu lists its actions in fixed order");
  assert.match(tray.html, /data-type="buy_development" title="[^"]*Needs 1 Wool, 1 Grain, 1 Ore more\."/, "unavailable actions explain why");
  assert.match(tray.html, /data-type="build_city"[^>]*>.*?<small>Needs 2 Grain, 3 Ore more\.<\/small>/, "menu items explain why inline");
  // Legality changes must not move or swap the buttons.
  h.actions.renderActions({...base, legal_actions:[{type:"buy_development"}, {type:"end_turn"}]});
  assert.equal(order(), expected, "the tray order does not depend on which actions are legal");
  tray.buttons.find(b => b.dataset.type === "trade").onclick();
  assert.match(h.result().toastText, /No player trade is possible right now\./, "clicking an unavailable action explains it instead of acting");
  h.actions.renderActions({...base, you:{id:0, resources:{}}, legal_actions:[{type:"end_turn"}]});
  tray.buttons.find(b => b.dataset.type === "trade").onclick();
  assert.match(h.result().toastText, /You have no cards to offer\./);
  h.actions.renderActions({...base, options:{domestic_trade:false}, legal_actions:[{type:"buy_development"}, {type:"end_turn"}]});
  tray.buttons.find(b => b.dataset.type === "trade").onclick();
  assert.match(h.result().toastText, /Player trades are off in this game\./);
  assert.equal(h.result().submitted, null);
  h.reset();
  tray.buttons.find(b => b.dataset.type === "buy_development").onclick();
  assert.equal(h.result().submitted.type, "buy_development", "available slots still act");
  assert.equal(c.trayMenu, null, "acting closes the menu");
  // Cities & Knights with Seafarers swaps development cards for knights and walls; progress cards play from the hand; extras go last.
  h.actions.renderActions({...base, expansions:["seafarers","cities_knights"], barbarian:{}, legal_actions:[{type:"move_knight", vertex:"v1"}, {type:"end_turn"}]});
  assert.equal(order(), "end_turn,improve_city,trade,move_knight");
  c.trayMenu = "build";
  h.actions.renderActions({...base, expansions:["seafarers","cities_knights"], barbarian:{}, legal_actions:[{type:"move_knight", vertex:"v1"}, {type:"end_turn"}]});
  assert.equal(order(), "end_turn,build_route,move_ship,build_settlement,build_city,build_wall,improve_city,trade,move_knight");
  c.trayMenu = null;
  h.actions.renderActions({...base, phase:"roll", legal_actions:[{type:"roll"}]});
  assert.equal(order().split(",")[0], "roll", "before the roll the turn slot rolls the dice");
  // Phase-specific choices keep the compact list of legal actions.
  h.actions.renderActions({...base, phase:"move_token", legal_actions:[{type:"move_token", hex:"h1"}]});
  assert.equal(order(), "move_token");
  h.actions.renderActions({...base, current_player:1, acting_players:[1]});
  assert.equal(order(), "build_route,propose_trade,end_turn", "other players' turns are not padded with unavailable actions");
}

function mixedActionsAndNamesStayUsableAndSafe() {
  const h = actionHarness();
  const game = {legal_actions:[
    {type:"progress_choice", vertex:"v1", level:"BASIC"},
    {type:"progress_choice", vertex:null},
  ]};
  h.actions.renderActions(game);
  h.elements.get("actionTray").buttons[0].onclick();
  assert.deepEqual(h.result().confirmed, {type:"progress_choice", vertex:null});
  assert.equal(h.actions.actionDetail(h.result().confirmed), "Place nowhere");

  h.reset();
  h.actions.choose([{type:"steal",victim:1},{type:"steal",victim:0}]);
  assert.doesNotMatch(h.result().dialog.html, /<img/);
  assert.match(h.result().dialog.html, /&lt;img/);
  assert.match(h.result().dialog.html, /--seat-color:#55a9d1/);
  assert.equal(h.actions.actionDetail({type:"steal",victim:0}), "Host · Red");
  assert.equal(
    h.actions.actionDetail({type:"commercial_harbor_offer",resource:"ORE",player:1}),
    'Offer 1 Ore to <img src=x onerror="bad()"> & Mate',
  );
}

function resourceDialogsRejectInvalidCountsWithoutClosing() {
  const h = actionHarness();
  const game = {you:{resources:{GRAIN:1,ORE:1},commodities:{}},bank:{GRAIN:1,ORE:1},players:[{id:0},{id:1}]};
  const input = (dataset,value) => ({dataset,value,focus(){}});

  h.inputs.set(".resource-count", [input({resource:"GRAIN"},"2"),input({resource:"ORE"},"0")]);
  assert.equal(h.actions.readCounts('.resource-count',i=>game.you.resources[i.dataset.resource]),null);
  assert.match(h.result().toastText, /Grain: choose at most 1/);
  assert.equal(h.result().closeCount, 0);
  assert.equal(h.result().submitted, null);

  h.reset();
  h.inputs.set(".resource-count", [input({resource:"GRAIN"},"0.5"),input({resource:"ORE"},"0.5")]);
  assert.equal(h.actions.readCounts('.resource-count',i=>game.bank[i.dataset.resource]),null);
  assert.match(h.result().toastText, /whole number/);
  assert.equal(h.result().closeCount, 0);

  const state={seat:0,revision:1,game:{phase:'discard',you:{id:0,resources:{GRAIN:4},commodities:{}},bank:{GRAIN:10},legal_actions:[{type:'discard',count:2}]}};
  const key=h.actions.resourceChoiceKey(state,'discard');
  const next=JSON.parse(JSON.stringify(state));next.revision++;next.game.bank.GRAIN++;
  assert.equal(h.actions.resourceChoiceKey(next,'discard'),key,'another player discarding must retain an unchanged private choice');
  next.game.you.resources.GRAIN--;
  assert.notEqual(h.actions.resourceChoiceKey(next,'discard'),key,'changed private hand invalidates the choice');
  const goldKey=h.actions.resourceChoiceKey(state,'choose_gold');next.game.you.resources.GRAIN++;
  assert.notEqual(h.actions.resourceChoiceKey(next,'choose_gold'),goldKey,'gold choices must recheck changed bank availability');

  h.reset();
  const progressGame = {you:{resources:{GRAIN:1},commodities:{}},progress_choice:{cards:{GRAIN:1}}};
  const add={dataset:{add:"GRAIN"}},remove={dataset:{remove:"GRAIN"}};
  h.inputs.set("[data-add]",[add]);h.inputs.set("[data-remove]",[remove]);h.inputs.set("[data-add],[data-remove]",[add,remove]);
  h.actions.parameterizeProgressChoice({type:"progress_choice",choice:"give",count:2}, progressGame);
  assert.equal(h.result().dialog.title,"Give 2 cards");
  add.onclick();
  assert.equal(add.disabled,true,"cannot add more Grain than the hand holds");
  assert.equal(h.elements.get("resourceConfirm").disabled,true,"one short of the required count");
  h.elements.get("resourceConfirm").onclick();
  assert.equal(h.result().submitted,null);
  assert.equal(h.result().closeCount, 0);
}

function boardGeometryUsesScreenScaleAndCenteredZoom() {
  const helperStart = app.indexOf("function boardViewport");
  const helperEnd = app.indexOf("function terrainArt", helperStart);
  const dragStart = app.indexOf("function beginBoardDrag");
  const dragEnd = app.indexOf('$("boardViewport").addEventListener("pointerdown"', dragStart);
  assert.ok(helperStart >= 0 && helperEnd > helperStart && dragStart >= 0 && dragEnd > dragStart);
  const board = {
    captured:null,viewportUpdates:0,style:{},classList:{add(){},remove(){}},
    getAttribute(){return this.viewport;},
    setAttribute(name,value){assert.equal(name,"viewBox");this.viewportUpdates++;this.viewport=value;},
    getScreenCTM:()=>({a:2,b:0,c:0,d:2}),
    getBoundingClientRect:()=>({left:40,top:60,width:1800,height:1300}),
    setPointerCapture(id){this.captured=id;},
  };
  const frames=new Map();let frameId=0;
  const flushFrame=()=>{const callbacks=[...frames.values()];frames.clear();callbacks.forEach(fn=>fn());};
  const context = vm.createContext({Number,Math,board,renderCount:0,
    setTimeout:()=>1,clearTimeout(){},
    requestAnimationFrame(fn){frames.set(++frameId,fn);return frameId;},
    cancelAnimationFrame(id){frames.delete(id);},
  });
  vm.runInContext(`
    let zoom=1,pan={x:0,y:0},drag=null,boardMode="2d",board3D=null;function updateBotFocus(){}
    let view={game:{layout:{view_box:{x:0,y:0,width:900,height:650}}}};
    const $=()=>board;
    function layoutData(g){return {l:g.layout||{}}}
    function renderBoard(){renderCount++}
    ${app.slice(helperStart, helperEnd)}
    ${app.slice(dragStart, dragEnd)}
    globalThis.geometry={
      boardViewport,dragConversion,beginBoardDrag,moveBoardDrag,endBoardDrag,zoomBoardWheel,
      setZoom(value){zoom=value},setView(value){view=value},
      state(){return {zoom,pan,drag}}
    };
  `, context);
  const vb={x:0,y:0,width:900,height:650};
  const atOne=context.geometry.boardViewport(vb,1,{x:30,y:-10});
  const atTwo=context.geometry.boardViewport(vb,2,{x:30,y:-10});
  assert.equal(atOne.x+atOne.width/2, atTwo.x+atTwo.width/2);
  assert.equal(atOne.y+atOne.height/2, atTwo.y+atTwo.height/2);

  let nativePrevented=false;
  context.geometry.beginBoardDrag({pointerId:7,clientX:100,clientY:80,target:{closest:()=>null},preventDefault(){nativePrevented=true;}});
  assert.equal(nativePrevented,true,"map grips must not start native browser selection/dragging");
  context.geometry.moveBoardDrag({pointerId:8,clientX:160,clientY:80});
  assert.equal(context.geometry.state().pan.x, 0, "another pointer must not move the board");
  context.geometry.moveBoardDrag({pointerId:7,clientX:160,clientY:80});
  assert.equal(context.geometry.state().pan.x, 30, "a 60px right drag at 2px/user-unit should move the map right by 30 user units");
  assert.equal(context.renderCount, 0, "dragging must retain the board DOM and artwork");
  assert.equal(board.viewportUpdates, 0, "pointer events wait for the next display frame");
  context.geometry.moveBoardDrag({pointerId:7,clientX:160,clientY:80});
  assert.equal(frames.size,1,"coalesce multiple input events into one camera frame");
  flushFrame();
  assert.equal(board.viewportUpdates,1,"initialize a fixed SVG viewport once");
  assert.match(board.style.transform,/translate3d\(60px,0px,0\) scale\(1\)/);
  context.geometry.moveBoardDrag({pointerId:7,clientX:180,clientY:80});
  flushFrame();
  assert.equal(board.viewportUpdates,1,"panning must not invalidate SVG layout or painting");
  assert.match(board.style.transform,/translate3d\(80px,0px,0\) scale\(1\)/);
  context.geometry.endBoardDrag({pointerId:8});
  assert.ok(context.geometry.state().drag);
  context.geometry.endBoardDrag({pointerId:7});
  assert.equal(context.geometry.state().drag, null);

  board.getScreenCTM=()=>null;
  board.getBoundingClientRect=()=>({left:40,top:60,width:390,height:600});
  const fallback=context.geometry.dragConversion(board,vb);
  assert.ok(Math.abs(fallback.xx-900/390)<1e-9, "fallback must account for CSS-to-viewBox scale");
  let prevented=0;
  const wheel={clientX:310,clientY:220,deltaY:-100,deltaMode:0,preventDefault(){prevented++;}};
  const underCursor=()=>{
    const camera=context.geometry.boardViewport(vb),scale=Math.max(camera.width/390,camera.height/600);
    return {x:camera.x+camera.width/2+(wheel.clientX-235)*scale,
            y:camera.y+camera.height/2+(wheel.clientY-360)*scale};
  };
  const anchor=underCursor();
  // A burst arrives before RAF paints; getScreenCTM would still describe the old camera.
  board.getScreenCTM=()=>({a:390/900,b:0,c:0,d:390/900});
  context.geometry.zoomBoardWheel(wheel);
  assert.ok(context.geometry.state().zoom>1,"scroll up zooms in");
  assert.ok(Math.abs(underCursor().x-anchor.x)<1e-9);
  assert.ok(Math.abs(underCursor().y-anchor.y)<1e-9,"zoom preserves the cursor anchor with SVG letterboxing");
  context.geometry.zoomBoardWheel(wheel);
  assert.ok(Math.abs(underCursor().x-anchor.x)<1e-9,"coalesced wheel input retains its cursor anchor");
  assert.ok(Math.abs(underCursor().y-anchor.y)<1e-9);
  context.geometry.zoomBoardWheel({...wheel,deltaY:100});
  context.geometry.zoomBoardWheel({...wheel,deltaY:100});
  assert.ok(Math.abs(context.geometry.state().zoom-1)<1e-9,"scroll down zooms out");
  for(let i=0;i<20;i++)context.geometry.zoomBoardWheel({...wheel,deltaMode:1});
  assert.equal(context.geometry.state().zoom,2.5);
  for(let i=0;i<20;i++)context.geometry.zoomBoardWheel({...wheel,deltaY:1,deltaMode:2});
  assert.equal(context.geometry.state().zoom,.65);
  assert.equal(context.renderCount,0,"wheel zoom must retain board nodes and click handlers");
  const beforeIgnored=prevented;
  context.geometry.zoomBoardWheel({...wheel,ctrlKey:true});
  assert.equal(prevented,beforeIgnored,"preserve browser Ctrl-wheel zoom");
  context.geometry.setView(null);
  context.geometry.zoomBoardWheel(wheel);
  assert.equal(prevented,beforeIgnored,"do not capture wheel outside an active game");
  context.geometry.beginBoardDrag({pointerId:9,clientX:0,clientY:0,target:{closest:()=>null}});
  assert.equal(context.geometry.state().drag, null);
}

function twoRoundTradePanelShowsAnswersAndLetsTheProposerPick() {
  const h = actionHarness(), c = h.context;
  const start = app.indexOf("function renderTradeOffer"), end = app.indexOf("function statusText", start);
  vm.runInContext(app.slice(start,end), c);
  const zero={BRICK:0,LUMBER:0,WOOL:0,GRAIN:0,ORE:0};
  c.view.game = {phase:"trade_response",trade_review:true,you:{id:0},players:[0,1,2,3].map(id=>({id})),acting_players:[0],
    pending_trade:{id:7,from:0,to:"all",give:{...zero,GRAIN:3},receive:zero,responses:[
      {player:1,status:"accepted"},{player:2,status:"countered",give:{...zero,GRAIN:2},receive:{...zero,BRICK:1}},{player:3,status:"declined"}]},
    legal_actions:[{type:"confirm_trade",id:7,player:2},{type:"cancel_trade",id:7}]};
  c.renderTradeOffer(c.view.game);
  const panel=h.elements.get("tradeOffer");
  assert.match(panel.innerHTML,/Open: waiting for offers/);
  assert.match(panel.innerHTML,/status-accepted[\s\S]*status-countered[\s\S]*status-declined/);
  assert.match(panel.innerHTML,/data-confirm-trade="2"/);
  assert.ok(!panel.innerHTML.includes('data-confirm-trade="1"'),"no Trade button without a legal confirm");
  assert.match(panel.innerHTML,/Accept none/);
}

function inventorPreviewsTheSwapOnTheBoardWithoutAPopup() {
  const h = actionHarness(), c = h.context;
  const start = app.indexOf("// Inventor: the two chosen tiles"), end = app.indexOf("function selectNumberTokenTile", start);
  vm.runInContext('var boardMode="2d"', c);
  vm.runInContext(app.slice(start,end), c);
  c.view.game = {you:{id:0},layout:{hexes:{a:{terrain:"fields",number:11,vertices:["v1","v2"]},b:{terrain:"pasture",number:4,vertices:["v3"]}}},
    buildings:{v1:{owner:0,kind:"SETTLEMENT"},v2:{owner:1,kind:"CITY"},v3:{owner:0,kind:"SETTLEMENT"}},
    legal_actions:[{type:"play_progress",card:"INVENTOR",hex_a:"a",hex_b:"b"}]};
  vm.runInContext('selectedProgressCard="INVENTOR";selectedInventorHex="a";selectedInventorSecond=null', c);
  c.view.seats=[{name:"Ana"},{name:"Ben"}];
  c.renderInventorPanel(c.view.game);
  const panel=h.elements.get("inventorPanel");
  assert.equal(panel.hidden,false);
  assert.match(panel.innerHTML,/now tap the tile to swap with/);
  vm.runInContext('selectedInventorSecond="b"', c);
  c.renderInventorPanel(c.view.game);
  // 11 (2 pips) -> 4 (3 pips) on a, 4 -> 11 on b: You +1 -1 = net 0 (hidden), seat 1's city +2.
  assert.ok(!/>You /.test(panel.innerHTML));
  assert.match(panel.innerHTML,/Ben \+2 pips/);
  assert.deepEqual(JSON.parse(JSON.stringify(c.inventorAction(c.view.game))),c.view.game.legal_actions[0]);
  assert.equal(h.result().confirmed,null,"no confirmation popup");
  // The board swap is labelled a preview, with a toggle back to the original numbers (2D only).
  assert.match(panel.innerHTML,/<strong>preview<\/strong>/);
  assert.match(panel.innerHTML,/id="inventorToggle">Show original</);
  assert.equal(c.inventorShowsPreview(c.inventorSwap(c.view.game)),true);
  vm.runInContext('inventorOriginalKey="a|b"', c);
  assert.equal(c.inventorShowsPreview(c.inventorSwap(c.view.game)),false);
  c.renderInventorPanel(c.view.game);
  assert.match(panel.innerHTML,/<strong>original<\/strong>/);
  assert.match(panel.innerHTML,/id="inventorToggle">Show swap</);
  vm.runInContext('boardMode="hd2d";inventorOriginalKey=null', c);
  c.renderInventorPanel(c.view.game);
  assert.ok(!panel.innerHTML.includes("inventorToggle"),"HD-2D does not swap the board, so no toggle");
}

function tradesStatsAndLogStayClearAndAccurate() {
  const h = actionHarness(), c = h.context;
  const start = app.indexOf("function renderTradeOffer"), end = app.indexOf("function statusText", start);
  vm.runInContext(app.slice(start,end), c);
  c.view.game = {phase:"trade_response",you:{id:0},pending_trade:{id:7,from:1,to:0,give:{WOOL:2},receive:{GRAIN:1}},legal_actions:[{type:"accept_trade",id:7},{type:"reject_trade",id:7}]};
  c.renderTradeOffer(c.view.game);
  let panel=h.elements.get("tradeOffer");
  assert.equal(panel.hidden,false);
  assert.match(panel.innerHTML,/You give<\/span><span class="trade-chips"><span class="trade-chip material-grain" title="1 /);
  assert.match(panel.innerHTML,/You receive<\/span><span class="trade-chips"><span class="trade-chip material-wool" title="2 /);
  assert.ok(!panel.innerHTML.includes('<img src=x'));
  assert.match(panel.innerHTML,/id="tradeAccept"/);assert.match(panel.innerHTML,/id="tradeDecline"/);
  h.actions.renderActions(c.view.game);
  assert.equal(h.elements.get("actionTray").innerHTML,"","the trade card is the only place to answer");
  assert.match(h.actions.actionDetail({type:"accept_trade"}),/You give 1 GRAIN; you receive 2 WOOL/);
  c.view.game.you.id=1;
  c.renderTradeOffer(c.view.game);
  assert.match(panel.innerHTML,/You give<\/span><span class="trade-chips"><span class="trade-chip material-wool" title="2 /);
  c.view.game.you.id=0;c.view.game.legal_actions=[{type:"reject_trade",id:7}];
  c.renderTradeOffer(c.view.game);
  assert.match(panel.innerHTML,/don’t have the requested cards/);
  c.view.game.pending_trade.to="all";c.view.game.acting_players=[0,2];
  c.renderTradeOffer(c.view.game);assert.match(panel.innerHTML,/everyone/);assert.match(panel.innerHTML,/You give<\/span><span class="trade-chips"><span class="trade-chip material-grain" title="1 /);
  c.view.game.legal_actions=[];c.view.game.acting_players=[2];
  c.renderTradeOffer(c.view.game);assert.match(panel.innerHTML,/You declined/);assert.match(panel.innerHTML,/Waiting for Player 3/);
  c.view.game.pending_trade={...c.view.game.pending_trade,from:2,to:3};c.renderTradeOffer(c.view.game);
  assert.equal(panel.hidden,true,"a trade between two other players shows no card");
  c.view.game.pending_trade=null;c.renderTradeOffer(c.view.game);
  assert.equal(panel.hidden,true);assert.equal(panel.innerHTML,"");

  const legacy={log:["Player 1 rolled 7.","Player 2 rolled 12 / Science.","Navigator 3 moved", "Player 1 rolled 7.", "Player 1 rolled 99."]};
  const stats=c.rollDistribution(legacy);
  assert.equal(stats.total,3);assert.equal(stats.counts[5],2);assert.equal(stats.counts[10],1);assert.equal(stats.complete,false);
  assert.equal(c.rollDistribution(legacy).total,3,"polls do not inflate counts");
  assert.equal(c.rollDistribution({log:[]}).total,0,"a checkpoint or new room can reset counts");
  const full={...legacy,roll_stats:{counts:{7:200,12:50}}};
  assert.equal(c.rollDistribution(full).total,250,"server totals take precedence over log window");
  c.renderRollStats(full);h.elements.get("rollDetails").onclick();
  c.showRollDetails(full);
  assert.match(h.result().dialog.html,/80.0%/);assert.match(h.result().dialog.html,/16.7%/);
  c.showRollDetails({log:[]});assert.ok(!h.result().dialog.html.includes('NaN'));

  h.elements.set("logFilter",{value:"all"});
  h.elements.set("logPlayer",{value:"all"});
  c.view.event_log_version=1;
  c.view.events=[{turn:1,player:0,summary:"Ended the turn.",category:"turn"},{revision:3,message:"Host test control: enable"},{turn:2,player:1,bot:true,category:"roll",summary:"Rolled 3 + 4 = 7.",details:["Player 1 collected 1 card."]}];
  c.renderGameLog(c.view.game);
  const log=h.elements.get("log").innerHTML;
  assert.ok(log.indexOf('Turn 2')<log.indexOf('Turn 1'));
  assert.ok(log.includes('bot-badge'));
  assert.ok(!log.includes('<img src=x'));
  assert.ok(!log.includes('Host test control'));
  assert.match(h.elements.get('roomActivity').innerHTML,/Host test control/);
  h.elements.get("logFilter").value="bots";c.renderGameLog(c.view.game);
  assert.ok(!h.elements.get("log").innerHTML.includes('Ended the turn'));
  c.view.events.push({turn:3,player:0,summary:"Built a road.",category:"build",vp_changes:[{player:1,delta:-2,before:5,after:3,sources:[{source:"Longest Road",delta:-2}]},{player:0,delta:2,before:4,after:6,sources:[{source:"Longest Road",delta:2}]}]});
  h.elements.get("logFilter").value="vp";c.renderGameLog(c.view.game);
  const vpLog=h.elements.get("log").innerHTML;
  assert.match(vpLog,/Host: \+2 VP/);assert.match(vpLog,/Longest Road \(\+2\)/);
  assert.match(vpLog,/-2 VP/);assert.match(vpLog,/5 → 3 VP/);
  assert.ok(!vpLog.includes('<img src=x'));assert.ok(!vpLog.includes('Ended the turn'));
  const oldEvent={revision:4,summary:"Built a road.",map_changes:[{entity:"route",kind:"edge",id:"e1",before:null,after:{owner:0,kind:"ROAD"}}]};
  assert.equal(c.mapPreviewChanges(oldEvent).length,1);
  assert.equal(c.mapPreviewChanges({cue:{targets:[{kind:"vertex",id:"v1"}]}})[0].locationOnly,true);
  c.view.events.push({revision:5,phase:"checkpoint",summary:"Imported a position."});
  assert.equal(c.mapPreviewChanges(oldEvent).length,0,"do not project old locations onto an imported map");
  assert.equal(c.mapPreviewChanges({...oldEvent,revision:6}).length,1);
  delete c.view.event_log_version;c.view.seats[1].bot=true;
  assert.equal(c.gameplayEntries(legacy).length,5,"legacy room events never reorder game history");
  assert.equal(c.gameplayEntries(legacy)[1].bot,true);
}

function tradeStepperAndEveryoneDefault() {
  const h=actionHarness(),c=h.context;
  const inputs=[],buttons=[];
  for(const side of ["give","receive"])for(const r of ["BRICK","WOOL"]){
    const id=`trade-${side}-${r}`;
    const input={id,value:"0",max:side==="give"?(r==="BRICK"?"2":"0"):"19",dataset:{side,resource:r},setAttribute(){}};
    inputs.push(input);h.elements.set(id,input);
    for(const step of [-1,1])buttons.push({dataset:{input:id,tradeStep:String(step)}});
  }
  h.inputs.set(".trade-count",inputs);h.inputs.set("[data-trade-step]",buttons);
  const g={you:{id:0,resources:{BRICK:2,WOOL:0}},players:[{id:0},{id:1}],legal_actions:[{type:"propose_trade",to:"all"},{type:"propose_trade",to:1}]};
  h.actions.parameterize("propose_trade",g.legal_actions[0],g);
  assert.match(h.result().dialog.html,/<select id="tradeTo"><option value="all">Everyone<\/option>/);
  assert.ok(!h.result().dialog.html.includes('<img src=x'));
  assert.equal(h.elements.get("tradeConfirm").disabled,true);
  h.elements.set("tradeTo",{value:"all"});
  const press=(side,r,n)=>buttons.find(b=>b.dataset.input===`trade-${side}-${r}`&&b.dataset.tradeStep===String(n)).onclick();
  press("give","BRICK",1);press("receive","WOOL",1);
  assert.equal(h.elements.get("tradeConfirm").disabled,false);
  assert.match(h.elements.get("tradeSummary").textContent,/Give 1 BRICK → receive 1 WOOL/);
  press("give","BRICK",1);
  assert.equal(buttons.find(b=>b.dataset.input==="trade-give-BRICK"&&b.dataset.tradeStep==="1").disabled,true);
  press("receive","BRICK",1);
  assert.equal(h.elements.get("tradeConfirm").disabled,true,"same material on both sides is invalid");
  press("receive","BRICK",-1);
  const wool=h.elements.get("trade-receive-WOOL");
  for(const value of ["", "-1", "1.5", "20"]){wool.value=value;wool.oninput();h.elements.get("tradeConfirm").onclick();assert.equal(h.result().submitted,null)}
  wool.value="1";wool.oninput();h.elements.get("tradeConfirm").onclick();
  assert.equal(JSON.stringify(h.result().submitted),JSON.stringify({type:"propose_trade",to:"all",give:{BRICK:2},receive:{WOOL:1}}));
  h.elements.get("tradeTo").value="1";h.elements.get("tradeConfirm").onclick();
  assert.equal(h.result().submitted.to,1);
  h.elements.get("tradeClear").onclick();
  assert.ok(inputs.every(i=>i.value==="0"));assert.equal(h.elements.get("tradeConfirm").disabled,true);
  press("give","BRICK",1);press("receive","WOOL",1);
  const retainedConfirm=h.elements.get("tradeConfirm").onclick;
  h.reset();c.view.revision=1;retainedConfirm();
  assert.equal(h.result().submitted,null,"a player offer cannot reuse a stale revision");
  assert.match(h.result().toastText,/Game changed/);
}

function escapeDismissesOneLayerWithoutSubmitting() {
  const dialog={hidden:false},table={classList:{contains:()=>true}};
  let closed=0,sidebarClosed=0,rendered=0,focused=0,prevented=0;
  const context=vm.createContext({
    $:id=>id==="dialog"?dialog:["eventNotice","mapPreviewCaption","infoPopover"].includes(id)?{hidden:true}:table,
    routeHighlight:{room:null,pinned:null,hover:null},
    document:{querySelector:()=>({focus(){focused++}})},
    closeDialog(){closed++;dialog.hidden=true},
    setTableSidebar(){sidebarClosed++;table.classList.contains=()=>false},
    selectedType:"move_ship",selectedSource:"e1",view:{game:{}},renderGame(){rendered++},
  });
  const start=app.indexOf("function dismissTopLayer"),end=app.indexOf('document.addEventListener("keydown",dismissTopLayer)',start);
  vm.runInContext(app.slice(start,end),context);
  const event={key:"Escape",preventDefault(){prevented++}};
  context.dismissTopLayer({...event,key:"Enter"});assert.equal(closed,0);
  context.dismissTopLayer(event);assert.equal(closed,1);assert.equal(sidebarClosed,0);assert.equal(context.selectedSource,"e1");
  context.dismissTopLayer(event);assert.equal(sidebarClosed,1);assert.equal(rendered,0);
  context.dismissTopLayer(event);assert.equal(context.selectedType,null);assert.equal(context.selectedSource,null);assert.equal(rendered,1);assert.equal(focused,1);
  context.dismissTopLayer(event);assert.equal(prevented,3);
}

function escapeClosesSeatDetailsThenPinnedRoute() {
  const popover={hidden:false},table={classList:{contains:()=>false}};
  let closedPopover=0,cleared=0,prevented=0;
  const context=vm.createContext({
    $:id=>id==="infoPopover"?popover:["dialog","eventNotice","mapPreviewCaption"].includes(id)?{hidden:true}:table,
    document:{querySelector:()=>null},view:{room:"ROOM",game:{}},selectedType:null,selectedSource:null,
    routeHighlight:{room:"ROOM",pinned:2,hover:null},
    closeInfoPopover(){closedPopover++;popover.hidden=true},
    clearRouteHighlight(){cleared++;context.routeHighlight={room:"ROOM",pinned:null,hover:null}},
  });
  const start=app.indexOf("function dismissTopLayer"),end=app.indexOf('document.addEventListener("keydown",dismissTopLayer)',start);
  vm.runInContext(app.slice(start,end),context);
  const event={key:"Escape",preventDefault(){prevented++}};
  context.dismissTopLayer(event);assert.equal(closedPopover,1);assert.equal(cleared,0,"details close before the board highlight");
  context.dismissTopLayer(event);assert.equal(cleared,1);
  context.dismissTopLayer(event);assert.equal(prevented,2,"nothing left to dismiss");
  context.routeHighlight={room:"OTHER",pinned:1,hover:null};
  context.dismissTopLayer(event);assert.equal(cleared,1,"a pin from another room is ignored");
}

function finalResultsRankTiesAndReopenWithoutPollingPopups() {
  const h=actionHarness(),c=h.context;
  c.view.game={winner:null,players:[]};c.view.test={};c.view.seat=0;c.room="RESULT";c.shownResultKey=null;
  const start=app.indexOf("function finalStandings"),end=app.indexOf("function renderTradeOffer",start);
  vm.runInContext(app.slice(start,end),c);
  const dialog=c.$("dialog");dialog.hidden=true;let opened=0,html="";
  c.openDialog=(title,body)=>{opened++;html=body;dialog.hidden=false};c.closeDialog=()=>{dialog.hidden=true};
  c.renderGameSummary(c.view.game);assert.equal(opened,0);assert.equal(c.$("gameResults").hidden,true,"no results button before a winner");
  const g={winner:0,turn:43,scenario:{title:"Four Islands",target_score:13},players:[{id:0,score:13},{id:1,score:9},{id:2,score:9},{id:3,score:7}]};
  c.view.game=g;
  assert.equal(JSON.stringify(c.finalStandings(g).map(p=>[p.id,p.place])),JSON.stringify([[0,1],[1,2],[2,2],[3,4]]));
  c.renderGameSummary(g);assert.equal(opened,1);assert.match(html,/Host wins!/);assert.match(html,/4th/);assert.match(html,/Tied on points/);assert.ok(!html.includes('<img src=x'));
  c.$("summaryBack").onclick();assert.equal(dialog.hidden,true);
  c.renderGameSummary(g);assert.equal(opened,1,"polls should not reopen a dismissed summary");assert.equal(c.$("gameResults").hidden,false,"a persistent button reopens the results");
  h.actions.renderActions(g);c.$("showGameSummary").onclick();assert.equal(opened,2);
  c.renderGameSummary({...g,winner:null});assert.equal(dialog.hidden,true,"restoring a live position dismisses obsolete results");
  c.renderGameSummary(g);assert.equal(opened,3,"winning after a restore can open results again");
  const odd={...g,players:[{id:0,score:13},{id:1,score:14},{id:2,score:13}]};
  assert.equal(JSON.stringify(c.finalStandings(odd).map(p=>p.id)),JSON.stringify([0,1,2]),"the declared winner stays first regardless of off-turn scores");
  const three={...g,players:[{id:0,score:13},{id:1,score:10},{id:2,score:8}]};
  assert.equal(JSON.stringify(c.finalStandings(three).map(p=>p.place)),JSON.stringify([1,2,3]));
}

async function boxScoreShowsFullOwnStatsRedactedOthersAndReasons() {
  const h=actionHarness(),c=h.context;
  c.view.seats.push({name:"Bot 3",bot:true});c.view.test={};c.view.seat=0;c.room="BOX";c.token="host-token";c.shownResultKey=null;
  const start=app.indexOf("function finalStandings"),end=app.indexOf("function renderTradeOffer",start);
  vm.runInContext(app.slice(start,end),c);
  const dialog=c.$("dialog");dialog.hidden=true;let html="";
  c.openDialog=(title,body)=>{html=body;dialog.hidden=false};c.closeDialog=()=>{dialog.hidden=true};
  const calls=[];let reply=null;c.api=async(path,options,authToken,timeoutMs)=>{calls.push({path,authToken,timeoutMs});if(reply instanceof Error)throw reply;return reply};
  const tick=async()=>{for(let i=0;i<4;i++)await new Promise(resolve=>setTimeout(resolve,0))};
  const g={winner:2,turn:80,scenario:{title:"Four Islands",target_score:14},players:[{id:0,score:9},{id:1,score:11},{id:2,score:14}]};
  const seat=(id,redacted)=>({seat:id,label:`P${id}`,redacted,
    outcome:{vp:[9,11,14][id],own_turns:27,idle_turns:4},vp_sources:{settlements:3,cities:[6,8,10][id],largest_army:id===2?2:0,vp_cards:id===1?1:0},
    dice:{chosen_rolls:id===0?1:0,luck:1.04,waterfall:{expected:30.04,nominal:31,blocked:2,shortage:1,produced:28},produced_by_material:{ORE:20,GRAIN:8}},
    blocking:{blocked_rolls:2,cards_blocked:{ORE:2},robber_placed_on_you:3,pirate_placed_on_you:1},
    transfers:{forced_discards:{discard:4},coercive:{monopoly:{gained:id===1?5:0,lost:id===1?0:2}}},
    flow_totals:{throughput:60,spent:44},
    trading:{bank_by_rate:{"4:1":{trades:2,given:8,received:2},...(id===2?{"2:1 port":{trades:1,given:2,received:1}}:{})},discount_saved:id===2?1:0,player_cards_given:1,player_cards_received:2},
    building:{counts:{settlement:2,setup_settlement:2,city:[3,4,5][id],development:3},roads_on_board:9,ships_on_board:2,new_islands:id,first_island_turn:id?41:null,longest_route:6},
    cards:{development_played:{KNIGHT:2}},efficiency:{vp_per_turn:0.333,bank_dependence:0.18},
    private:redacted?{stolen_cards:2,lost_cards:1,discarded_cards:4,final_hand:3,development_bought:3,development_unplayed:1}
      :{stolen_cards:{WOOL:2},lost_cards:{BRICK:1},discarded_cards:{GRAIN:3,ORE:1},final_hand:{LUMBER:2,WOOL:1},development_bought:{KNIGHT:2,MONOPOLY:1},development_unplayed:{MONOPOLY:1}}});
  reply={status:"ok",box_score:{viewer:0,game:{scenario:"new-shores",cities_knights:false},seats:[seat(0,false),seat(1,true),seat(2,true)]}};
  c.renderGameSummary(g);await tick();
  assert.match(html,/id="boxScore"/);assert.equal(calls.length,1);
  assert.equal(calls[0].path,"/rooms/BOX/stats");assert.equal(calls[0].authToken,"host-token");assert.ok(calls[0].timeoutMs>=30000,"analysis may take longer than a poll");
  const box=c.$("boxScore").innerHTML;
  for(const group of ["Production","Blocked &amp; stolen","Resources &amp; trades","Building &amp; cards","VP sources","Efficiency"])assert.ok(box.includes(group),group);
  const header=box.slice(box.indexOf("<thead>"),box.indexOf("</thead>"));
  assert.ok(header.indexOf("Bot 3")<header.indexOf("&lt;img")&&header.indexOf("&lt;img")<header.indexOf("Host"),"columns follow the standings, winner first");
  assert.ok(!box.includes("<img"),"names are escaped");assert.match(header,/Host <small>\(you\)<\/small>/);
  const row=label=>{const at=box.indexOf(`>${label}</th>`);assert.ok(at>=0,label);return box.slice(at,box.indexOf("</tr>",at))};
  assert.match(row("Expected"),/30\.0/);assert.match(row("Robber blocked"),/−2/);assert.match(row("Luck"),/104%/);
  assert.match(row("Discarded on 7"),/title="Discarded: 3 Grain, 1 Ore"/,"the viewer sees their own discards");
  assert.match(row("Unspent at end"),/class="box-private"[^>]*title="In hand: card types are private">3</,"other seats show only a count");
  assert.ok(!row("Unspent at end").includes("Lumber</td>"));assert.match(row("Unspent at end"),/In hand: 2 Lumber, 1 Wool/);
  assert.match(row("Bank 2:1 port"),/2 → 1/);assert.match(row("Bank 4:1"),/8 → 2/);
  assert.match(row("New islands"),/1 \(turn 41\)/);assert.match(row("Card effects"),/\+5 \/ −0/);
  assert.match(row("Total VP"),/14/);assert.ok(box.includes(">Largest Army</th>")&&!box.includes(">Merchant</th>"),"only VP sources someone used");
  assert.match(box,/card types stay private/);assert.match(box,/1 roll was chosen in test mode/);
  assert.match(box,/<div class="box-score-scroll" role="region"/);
  assert.ok(!box.includes("Progress drawn")&&box.includes("Dev cards bought"),"base cards without Cities & Knights");
  assert.match(row("Settlements built"),/>2</,"setup placements (a city in C&K) are not counted as settlements");assert.match(row("Cities built"),/>5</);
  c.$("summaryBack").onclick();c.renderActions=h.actions.renderActions;h.actions.renderActions(g);c.$("showGameSummary").onclick();await tick();
  assert.equal(calls.length,1,"reopening uses the cached box score");
  c.view.revision=(c.view.revision||0)+1;c.showGameSummary(g);await tick();
  assert.equal(calls.length,2,"a new room revision (e.g. a restored checkpoint) fetches again");
  // Unavailable and failed requests explain themselves; a failure can be retried.
  c.boxScoreCache=null;vm.runInContext("boxScoreCache=null",c);
  reply={status:"unavailable",reason:"The position was edited in test mode."};
  c.showGameSummary({...g,turn:81});await tick();
  assert.match(c.$("boxScore").innerHTML,/No box score for this game\. The position was edited in test mode\./);
  assert.ok(!c.$("boxScore").innerHTML.includes("<table"));
  reply=new Error("Request timed out");
  c.showGameSummary({...g,turn:82});await tick();
  assert.match(c.$("boxScore").innerHTML,/could not be loaded\. Request timed out/);assert.match(c.$("boxScore").innerHTML,/boxScoreRetry/);
  reply={status:"ok",box_score:{viewer:null,game:{scenario:"base",cities_knights:true},seats:[seat(0,true),seat(1,true),seat(2,true)]}};
  c.$("boxScoreRetry").onclick();await tick();
  const ck=c.$("boxScore").innerHTML;
  assert.match(ck,/Progress drawn/);assert.ok(!ck.includes(">Ships</th>")&&!ck.includes("Dev cards bought"));assert.ok(!ck.includes("(you)"));
  for(const label of ["Knight moves","Progress value","Improvement gains"])assert.ok(ck.includes(`>${label}</th>`)&&!box.includes(`>${label}</th>`),label);
  c.view.revision=9;c.shownResultKey=null;c.boxScoreCache=null;vm.runInContext("boxScoreCache=null",c);
  const valued={...seat(0,true),cards:{progress_drawn:{SCIENCE:2},knights:{built:2,moved:3,chases:1,displaced_made:1,displaced_suffered:2,deserter_lost:1},
    progress_value:{MERCHANT_FLEET:{played:1,cards_gained:0,cards_taken:0,cards_saved:4,cards_lost:0,vp:0,benefit:4,trades:2,discount_saved:4},CONSTITUTION:{played:1,benefit:0,vp:1},DESERTER:{played:0,benefit:0,strength_lost:2}},
    improvement_value:{SCIENCE:{level:3,aqueduct_cards:2},TRADE:{level:1,trading_house_saved:0},POLITICS:{level:3,mighty_promotions:1}}}};
  reply={status:"ok",box_score:{viewer:null,game:{scenario:"base",cities_knights:true},seats:[valued,seat(1,true),seat(2,true)]}};
  c.renderGameSummary(g);await tick();
  const ckRow=label=>{const h=c.$("boxScore").innerHTML,at=h.indexOf(`>${label}</th>`);assert.ok(at>=0,label);return h.slice(at,h.indexOf("</tr>",at))};
  assert.match(ckRow("Knight moves"),/>5</);assert.match(ckRow("Knight moves"),/Moved 3, chased 1, displaced 1; displaced by others 2, lost to Deserter 1/);
  assert.match(ckRow("Progress value"),/>4</);assert.match(ckRow("Progress value"),/Merchant Fleet ×1: \+4, Constitution ×1: \+0 \(1 VP\)/);assert.ok(!ckRow("Progress value").includes("Deserter"),"cards only suffered are not listed as played");
  assert.match(ckRow("Improvement gains"),/>3</);assert.match(ckRow("Improvement gains"),/Aqueduct 2 cards, Trading House saved 0, Mighty promotions 1/);
}

async function boxScoreFollowsTheRoomRevisionAndIgnoresStaleReplies() {
  const h=actionHarness(),c=h.context;
  c.view.test={};c.view.seat=0;c.view.revision=5;c.room="REV";c.token="host-token";c.shownResultKey=null;
  const start=app.indexOf("function finalStandings"),end=app.indexOf("function renderTradeOffer",start);
  vm.runInContext(app.slice(start,end),c);
  const dialog=c.$("dialog");dialog.hidden=true;
  c.openDialog=()=>{dialog.hidden=false};c.closeDialog=()=>{dialog.hidden=true};
  const pending=[];c.api=()=>{const d=deferred();pending.push(d);return d.promise};
  const tick=async()=>{for(let i=0;i<4;i++)await new Promise(resolve=>setTimeout(resolve,0))};
  const g={winner:0,turn:50,scenario:{title:"CATAN",target_score:10},players:[{id:0,score:10},{id:1,score:7}]};
  const box=label=>({status:"ok",box_score:{viewer:0,game:{scenario:"base"},seats:[0,1].map(seat=>({seat,label,private:{},outcome:{vp:seat?7:10}}))}});
  c.renderGameSummary(g);await tick();
  c.$("dialogBody").className="game-summary";
  assert.equal(pending.length,1);assert.match(c.$("boxScore").innerHTML,/Loading the box score/);
  // A restored checkpoint that ends alike only changes the revision; an open summary reloads.
  c.view.revision=6;c.renderGameSummary(g);await tick();
  assert.equal(pending.length,2,"an open summary refetches for a new revision");
  pending[1].resolve(box("new history"));await tick();
  assert.match(c.$("boxScore").innerHTML,/<table/);
  pending[0].resolve({status:"unavailable",reason:"old history"});await tick();
  assert.ok(!c.$("boxScore").innerHTML.includes("old history"),"a reply for an older revision is ignored");
  c.renderGameSummary(g);await tick();
  assert.equal(pending.length,2,"polling the same revision does not refetch");
}

function mapDefaultsAndExpansionTargetsStayAccurate() {
  const elements=new Map(),element=id=>{if(!elements.has(id))elements.set(id,{value:"",hidden:false,disabled:false});return elements.get(id)};
  const c=vm.createContext({$:element,updateGameOptions(){},scenarioCapabilitiesReady:true,scenarioCatalog:[{id:"new-shores",players:[3,4],target_score:14},{id:"base",players:[3,4],target_score:10}]});
  const start=app.indexOf("function updatePlayerChoices"),end=app.indexOf("function updateScenarioChoices",start);
  vm.runInContext(app.slice(start,end),c);
  element("scenario").value="new-shores";element("expansionMode").value="seafarers";c.updatePlayerChoices();assert.equal(element("createTargetScore").value,"14");
  element("expansionMode").value="combined";c.updatePlayerChoices();assert.equal(element("createTargetScore").value,"16");
  element("scenario").value="base";c.updatePlayerChoices();assert.equal(element("createTargetScore").value,"13");
  element("expansionMode").value="base";c.updatePlayerChoices();assert.equal(element("createTargetScore").value,"10");
  c.scenarioCatalog[1].target_score=null;c.updatePlayerChoices();assert.equal(element("createTargetSetting").hidden,true);assert.equal(element("createTargetScore").disabled,true);
}

function awardCardPopupsAndBotCuesRespectPrivacyAndCheckpoints() {
  const elements=new Map(),element=id=>{if(!elements.has(id))elements.set(id,{hidden:true,checked:false,disabled:false,style:{},classList:{remove(){},add(){}}});return elements.get(id)};
  let timerId=0;const timers=new Map();
  const c=vm.createContext({
    $:element,clearMapPreview(){},updateMapPreview(){},animateDrawnProgress(){},progressArt(){return null},localStorage:{getItem:()=>null,setItem(){}},setTimeout:fn=>{timers.set(++timerId,fn);return timerId},clearTimeout:id=>timers.delete(id),
    pretty:s=>String(s).toLowerCase().replaceAll("_"," ").replace(/\b\w/g,x=>x.toUpperCase()),
    esc:s=>String(s).replaceAll("<","&lt;").replaceAll(">","&gt;"),developmentArt:{},view:{game:{},is_host:true},
  });
  const start=app.indexOf("let popupQueue="),end=app.indexOf("function finalStandings",start);
  vm.runInContext(app.slice(start,end),c);
  const seats=[{name:"Host"},{name:"<Guest>"}],events=[{revision:2,player:1,cue:{type:"play_progress",card:"ALCHEMIST"},details:["Chose 3 + 4 = 7."]},{revision:3,player:1,vp_changes:[{player:0,sources:[{source:"Longest Road",delta:-2}]},{player:1,sources:[{source:"Longest Road",delta:2}]}]}];
  const notices=c.eventNotifications(events,seats);
  assert.equal(notices.length,2);assert.match(notices[0].title,/Alchemist/);assert.match(notices[0].body,/3 \+ 4/);
  assert.match(notices[1].title,/gains Longest Road/);assert.match(notices[1].body,/taken from Host/);
  assert.equal(c.eventNotifications([{cue:{type:"buy_development"}},{cue:{type:"choose_progress"}}],seats).length,0,"private draws have no card reveal popup");
  const mine=c.eventNotifications(events,seats,1);
  assert.equal(mine.length,1,"your own card play is not announced back to you");assert.equal(mine[0].title,"You gain Longest Road");
  const previous={room:"ROOM",revision:1},next={room:"ROOM",revision:3,seats,events,game:{},bot_animation:false};
  c.processGameEvents(null,next);assert.equal(element("eventNotice").hidden,true,"joining does not replay old events");
  c.processGameEvents(previous,next);assert.equal(element("eventNotice").hidden,false);
  assert.match(element("eventNoticeContent").innerHTML,/&lt;Guest&gt;/);assert.ok(!element("eventNoticeContent").innerHTML.includes('<Guest>'));
  c.dismissEventNotice();assert.match(element("eventNoticeContent").innerHTML,/Longest Road/);
  c.processGameEvents(next,{...next,revision:4,events:[...events,{revision:4,phase:"checkpoint"}]});
  assert.equal(element("eventNotice").hidden,true);assert.equal(timers.size,0);
  c.processGameEvents(previous,next);element("eventPopups").checked=false;element("eventPopups").onchange();assert.equal(element("eventNotice").hidden,true);assert.equal(timers.size,0);
  const layout={vertices:{a:{x:0,y:0},b:{x:20,y:10}},edges:{e:{a:"a",b:"b"}},hexes:{h:{x:8,y:9}}};
  const focus=c.botFocusPoint({targets:[{kind:"edge",id:"missing"},{kind:"edge",id:"e"}]},layout);
  assert.equal(JSON.stringify(focus),JSON.stringify({x:10,y:5,z:20}));
  assert.equal(c.botFocusPoint({targets:[]},layout),null);
  let shown=null;c.showBotAction=event=>shown=event;
  const bot={revision:5,player:1,bot:true,summary:"Built a ship.",cue:{type:"build_route",targets:[{kind:"edge",id:"e"}]}};
  c.processGameEvents(next,{...next,revision:5,bot_animation:true,events:[bot]});assert.equal(shown,bot);
  c.processGameEvents(next,{...next,revision:5,bot_animation:false,events:[bot]});assert.equal(element("botActionHighlight").hidden,true);
}

function topPlayerCardsShowOwnPrivateTotalAndPublicOpponentTotals() {
  const c=vm.createContext({view:{seat:0,seats:[{name:"Me"},{name:"Friend"}]},hasCitiesKnights:()=>false,colors:["red","blue"],esc:x=>String(x)});
  const start=app.indexOf("function playerCard"),end=app.indexOf("// Small vector symbols",start);
  vm.runInContext(app.slice(start,end),c);
  const p={id:0,score:6,visible_score:3,public_hand_count:4,development_count:2,played_knights:3,has_largest_army:true};
  const own=c.playerCard(p,{current_player:1},true),other=c.playerCard({...p,id:1},{current_player:1},false);
  assert.match(own,/id="yourPlayer"/);assert.match(own,/>You<\/small>/);assert.match(own,/player-score">6/);
  assert.match(own,/4 cards/);assert.match(own,/3 played knights/);assert.match(own,/Largest Army/);
  assert.match(other,/player-score">3/);assert.ok(!other.includes('id="yourPlayer"'));
  // Icon chips replace the text lines; labels and tooltips keep the full wording.
  assert.ok(!own.includes("player-cards")&&!own.includes("player-awards"),"old text rows are gone");
  assert.match(own,/data-chip="hand"[^>]*aria-label="4 cards in hand"/);
  assert.match(own,/data-chip="development"[^>]*aria-label="2 development cards"/);
  assert.match(own,/class="pchip pchip-knights award" data-chip="knights"[^>]*aria-label="3 played knights · Largest Army \+2 VP"/);
  assert.ok(!own.includes('data-road-player'),"no road chip without the engine's route length");
  const road=c.playerCard({...p,id:1,longest_route:7,has_longest_route:true},{current_player:1},false,1);
  assert.match(road,/<button type="button" class="pchip pchip-road award" data-chip="road" data-road-player="1" aria-pressed="true" aria-label="Longest road 7 · holds Longest Road \+2 VP · show on the board"/);
  assert.match(road,/class="award-mark"[^>]*>\+2</);
  assert.match(c.playerCard({...p,id:1,longest_route:0},{current_player:1},false,null),/data-road-player="1" aria-pressed="false"/);
  assert.match(other,/role="group" tabindex="0" aria-label="Friend · 3 VP · taking a turn · press Enter for details"/);
  c.hasCitiesKnights=()=>true;
  const g={current_player:0,knights:{a:{owner:1,level:"STRONG",active:true},b:{owner:1,level:"BASIC",active:false},c:{owner:0,level:"MIGHTY",active:true}}};
  const ck=c.playerCard({id:1,visible_score:5,public_hand_count:6,progress_count:2,played_knights:0,longest_route:3,improvements:{SCIENCE:2,TRADE:3,POLITICS:0},defender_points:1,walls:2},g,false);
  assert.match(ck,/data-chip="progress"[^>]*aria-label="2 progress cards"/);
  assert.ok(!ck.includes('data-chip="knights"')&&!ck.includes('data-chip="development"'),"C&K has no development cards or Largest Army");
  assert.ok(!ck.includes('data-chip="improvements"')&&!ck.includes('data-chip="walls"'),"improvements and walls live in the seat details");
  assert.match(ck,/data-chip="defense"[^>]*aria-label="Defense 2 · 1 of 2 knights active"[^>]*>.*<b>2<\/b>/);
  assert.match(ck,/data-chip="defender"[^>]*aria-label="Defender of Catan · 1 VP"/);
}

async function privateSeatLinkRestoresAndRemovesCredential() {
  const h=harness();
  h.context.location.hash="#ABC234/private_test-token";
  let replacement;
  h.context.history.replaceState=(state,title,url)=>{replacement=url;};
  h.setFetch(async(path,options)=>{
    assert.equal(path,"/api/rooms/ABC234");
    assert.equal(options.headers.Authorization,"Bearer private_test-token");
    return response(200,{room:"ABC234",revision:1,seat:0});
  });
  await h.session.restoreSeatLink();
  assert.equal(replacement,"/#ABC234");
  assert.equal(h.storage.get("seafarers:ABC234"),"private_test-token");
  assert.equal(h.session.state().view.seat,0);
}

(async () => {
  await privateSeatLinkRestoresAndRemovesCredential();
  await delayedPollCannotRollBackView();
  await activeSessionDistinguishesTransientAndTerminalFailures();
  await restoreKeepsTokenAcrossTransientFailure();
  await hungRequestTimesOutAndSessionTeardownClearsInteraction();
  mixedActionsAndNamesStayUsableAndSafe();
  resourceDialogsRejectInvalidCountsWithoutClosing();
  boardGeometryUsesScreenScaleAndCenteredZoom();
  capabilityParsingRestrictsLegacyServers();
  tradesStatsAndLogStayClearAndAccurate();
  twoRoundTradePanelShowsAnswersAndLetsTheProposerPick();
  inventorPreviewsTheSwapOnTheBoardWithoutAPopup();
  tradeStepperAndEveryoneDefault();
  escapeDismissesOneLayerWithoutSubmitting();
  escapeClosesSeatDetailsThenPinnedRoute();
  finalResultsRankTiesAndReopenWithoutPollingPopups();
  await boxScoreShowsFullOwnStatsRedactedOthersAndReasons();
  await boxScoreFollowsTheRoomRevisionAndIgnoresStaleReplies();
  mapDefaultsAndExpansionTargetsStayAccurate();
  awardCardPopupsAndBotCuesRespectPrivacyAndCheckpoints();
  topPlayerCardsShowOwnPrivateTotalAndPublicOpponentTotals();
  developmentCardsExplainEveryCardAndKeepFreshCopiesUnplayable();
  developmentCardPlayUsesOnlyCurrentLegalActionsAndConfirms();
  yearOfPlentyUsesAResourcePickerInsteadOfEveryCombination();
  regularTurnTrayKeepsFixedSlots();
  developmentCardUnavailableReasonsAndStaleClicksAreSafe();
  process.stdout.write("seafarers web session regression checks passed\n");
})().catch(error => { console.error(error); process.exitCode = 1; });
