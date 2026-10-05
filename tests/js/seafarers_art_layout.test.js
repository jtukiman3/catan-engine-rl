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
// Check the actual painted silhouettes, independently of the layout's clipping
// algorithm. All six approach directions must keep a visible owner-colored road.
for(const kind of ['SETTLEMENT','CITY','METROPOLIS'])for(const walled of [false,true]){
 const game=fixture(kind,walled),layout=A.boardLayout(game,colors),outline=layout.obstacles[0].outline;
 for(const [id,route] of layout.routes){
  assert.ok(route.svg&&route.length>9,`${kind}/${walled}/${id} must remain recognizable`);
  for(let i=0;i<=40;i++){
   const t=i/40,p={x:route.start.x+(route.end.x-route.start.x)*t,y:route.start.y+(route.end.y-route.start.y)*t};
   const distance=Math.min(...outline.map((a,j)=>distanceToSegment(p,a,outline[(j+1)%outline.length])));
   assert.ok(distance>=7.99,`${kind}/${walled}/${id}: road stroke must clear the building`);
  }
 }
 assert.deepEqual(JSON.parse(JSON.stringify(game)),JSON.parse(JSON.stringify(fixture(kind,walled))),'visual layout must not mutate game state');
}
const g=fixture('CITY',false);g.layout.hexes.forest={x:0,y:0,terrain:'forest',number:8};
const crowded=A.boardTerrain(g.layout.hexes.forest,A.boardLayout(g,colors));
assert.ok(crowded.cleared.length>0,'scenery must yield at an occupied junction and token');
const empty=A.boardTerrain({x:0,y:0,terrain:'forest'},A.boardLayout({layout:{hexes:{},vertices:{},edges:{}}},colors));
assert.equal(empty.kept.length,5,'unoccupied terrain keeps its original trees');
console.log('Normal artwork: road clearance in six directions, visible ownership, scenery clearance, and state preservation passed');

// C&K permits a knight next to a building or another knight. A fixed straight
// segment can disappear between their silhouettes; the layout must retain it.
for(const kind of ['SETTLEMENT','CITY','METROPOLIS','KNIGHT'])for(let direction=0;direction<6;direction++){
 const game=fixture(kind,kind==='CITY'||kind==='METROPOLIS');
 game.routes={e0:{kind:'ROAD',owner:2}};
 game.layout.vertices.v0={x:52*Math.cos(direction*Math.PI/3),y:52*Math.sin(direction*Math.PI/3)};
 game.knights={v0:{owner:1,active:false,level:3}};
 if(kind==='KNIGHT'){game.buildings={};game.knights.center={owner:2,active:true,level:1};}
 const layout=A.boardLayout(game,colors),route=layout.routes.get('e0');
 assert.ok(route.svg&&route.length>=12,`${kind}/knight/${direction} must retain a readable owned road`);
 assert.ok(Math.abs(route.offset)<=18,'crowded road stays close to its game edge');
 for(const obstacle of layout.obstacles)for(let i=0;i<=40;i++){
  const t=i/40,p={x:route.start.x+(route.end.x-route.start.x)*t,y:route.start.y+(route.end.y-route.start.y)*t};
  const distance=Math.min(...obstacle.outline.map((a,j)=>distanceToSegment(p,a,obstacle.outline[(j+1)%obstacle.outline.length])));
  assert.ok(distance>=7.99,`${kind}/knight/${direction} road clears both pieces`);
 }
}
console.log('Crowded C&K junctions: roads remain visible beside adjacent knights in every direction');
