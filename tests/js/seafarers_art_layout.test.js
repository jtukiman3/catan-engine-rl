const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const context=vm.createContext({});
vm.runInContext(fs.readFileSync('src/catan_engine/seafarers_web/art.js','utf8'),context);
const A=context.CatanArt,colors=['#e9785c','#55a9d1','#e5b74f','#83b488'];
function fixture(kind,walled){
 const layout={hexes:{},vertices:{center:{x:0,y:0}},edges:{}};
 for(let i=0;i<6;i++){
  layout.vertices['v'+i]={x:52*Math.cos(i*Math.PI/3),y:52*Math.sin(i*Math.PI/3)};
  layout.edges['e'+i]={a:'center',b:'v'+i};
 }
 return {layout,buildings:{center:{kind,owner:2}},walls:walled?['center']:[],metropolis_tracks:{center:'SCIENCE'},routes:Object.fromEntries(Object.keys(layout.edges).map(id=>[id,{kind:'ROAD',owner:2}]))};
}
function distanceToSegment(p,a,b){const dx=b[0]-a[0],dy=b[1]-a[1],t=Math.max(0,Math.min(1,((p.x-a[0])*dx+(p.y-a[1])*dy)/(dx*dx+dy*dy)));return Math.hypot(p.x-a[0]-dx*t,p.y-a[1]-dy*t);}
// Roads keep one fixed, centered span of their edge whatever stands at either
// end; the building or knight drawn on top covers the road's end.
for(const kind of ['SETTLEMENT','CITY','METROPOLIS'])for(const walled of [false,true]){
 const game=fixture(kind,walled),layout=A.boardLayout(game,colors);
 game.knights={v1:{owner:1,active:false,level:3}};
 const crowded=A.boardLayout(game,colors);
 for(const [id,route] of layout.routes){
  const e=game.layout.edges[id],a=game.layout.vertices[e.a],b=game.layout.vertices[e.b];
  assert.ok(route.svg&&!route.hidden,`${kind}/${walled}/${id} is drawn`);
  assert.equal(route.offset,0,`${kind}/${walled}/${id} sits on its edge`);
  for(const [p,t] of [[route.start,.12],[route.end,.88]]){
   assert.ok(Math.hypot(p.x-(a.x+(b.x-a.x)*t),p.y-(a.y+(b.y-a.y)*t))<1e-9,`${kind}/${walled}/${id} spans the centered stretch`);
  }
  assert.deepEqual(crowded.routes.get(id).start,route.start,`${kind}/${walled}/${id} ignores neighbouring knights`);
 }
 game.knights=undefined;delete game.knights;
 assert.deepEqual(JSON.parse(JSON.stringify(game)),JSON.parse(JSON.stringify(fixture(kind,walled))),'visual layout must not mutate game state');
}
const g=fixture('CITY',false);g.layout.hexes.forest={x:0,y:0,terrain:'forest',number:8};
const crowded=A.boardTerrain(g.layout.hexes.forest,A.boardLayout(g,colors));
assert.ok(crowded.cleared.length>0,'scenery must yield at an occupied junction and token');
const empty=A.boardTerrain({x:0,y:0,terrain:'forest'},A.boardLayout({layout:{hexes:{},vertices:{},edges:{}}},colors));
assert.equal(empty.kept.length,5,'unoccupied terrain keeps its original trees');
console.log('Normal artwork: full centered roads in six directions, scenery clearance, and state preservation passed');


// Model geometry: the tower's gable roof sits on its square eave, and painted
// doors/windows stay attached to their wall in the painter's order from any camera angle.
{
 const city=A.model('city','#e9785c'),apex=Math.max(...city.flatMap(f=>f.v.map(p=>p[2])));
 const roof=city.filter(f=>f.v.some(p=>p[2]===apex));
 assert.equal(roof.length,4,'the tower has a gable roof: two ends and two slopes');
 const ridge=[...new Set(roof.flatMap(f=>f.v.filter(p=>p[2]===apex).map(p=>`${p[0].toFixed(3)},${p[1].toFixed(3)}`)))].sort();
 assert.deepEqual(ridge,['-10.000,-12.000','-10.000,6.000'],'the ridge runs front to back over the tower center');
 const corners=[...new Set(roof.flatMap(f=>f.v.filter(p=>p[2]<apex).map(p=>`${p[0].toFixed(3)},${p[1].toFixed(3)}`)))].sort();
 assert.deepEqual(corners,['-1.000,-12.000','-1.000,6.000','-19.000,-12.000','-19.000,6.000'],'roof eaves sit on the square eave corners');
 for(const [kind,panels] of [['settlement',1],['city',3]]){
  const faces=A.model(kind,'#55a9d1');assert.equal(faces.filter(f=>f.over).length,panels,`${kind} doors and windows are wall panels`);
  for(let yaw=-3;yaw<=3;yaw+=.25){
   const drawn=A.projected(faces,yaw,.65);
   for(const [i,d] of drawn.entries())if(d.layer===1){
    const before=drawn[i-1];
    assert.ok(before&&Math.abs(before.depth-d.depth)<1e-9,`${kind} panel is painted directly after its wall (or a sibling panel) at yaw ${yaw}`);
   }
  }
 }
 const hills=A.model('hills',undefined,false),parts=new Map();for(const f of hills){if(!parts.has(f.part))parts.set(f.part,[]);parts.get(f.part).push(...f.v)}
 const cones=[[-18,-5,23],[16,9,24],[2,-22,17]];
 for(const points of parts.values()){
  if(points.some(p=>p[2]>7))continue; // the hills themselves
  for(const [x,y,r] of cones)assert.ok(points.every(p=>Math.hypot(p[0]-x,p[1]-y)>r-2),'bricks stand clear of the hills');
 }
 console.log('Model geometry: gable tower roof, attached door and window panels, clear brick row passed');
}
