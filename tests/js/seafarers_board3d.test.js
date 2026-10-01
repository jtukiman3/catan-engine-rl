const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const c=vm.createContext({});
vm.runInContext(fs.readFileSync('src/catan_engine/seafarers_web/board3d.js','utf8'),c);
const {project,unproject,coastEdges,Board3D}=c.CatanBoard3D;
for(const width of [374,1440])for(const yaw of [-2,-.3,0,1.7])for(const tilt of [.65,.95,1.48])for(const zoom of [.65,1,2.5]){
 const camera={vb:{x:4,y:-34,width:620,height:678},pan:{x:17,y:-32},yaw,tilt,zoom},rect={width,height:700};
 for(const p of [{x:14,y:90,z:0},{x:230,y:405,z:25}]){
  const screen=project(p,camera,rect),world=unproject(screen,camera,rect,p.z);
  assert.ok(Math.abs(world.x-p.x)<1e-8&&Math.abs(world.y-p.y)<1e-8,'camera and picking must agree at every angle/zoom');
 }
 const p={x:width*.6,y:350},anchor=unproject(p,camera,rect),next={...camera,zoom:zoom*1.1};
 const drift=unproject(p,next,rect);next.pan={x:camera.pan.x+drift.x-anchor.x,y:camera.pan.y+drift.y-anchor.y};
 const result=project({...anchor,z:0},next,rect);assert.ok(Math.abs(result.x-p.x)<1e-8&&Math.abs(result.y-p.y)<1e-8);
}
const layout={view_box:{x:0,y:0,width:200,height:200},vertices:{a:{x:20,y:20},b:{x:80,y:20},c:{x:50,y:80},d:{x:50,y:-40}},edges:{ab:{a:'a',b:'b'}},hexes:{land:{x:50,y:40,terrain:'fields',vertices:['a','b','c']},sea:{x:50,y:0,terrain:'sea',vertices:['b','a','d']}}};
assert.equal(coastEdges(layout).length,1);
layout.hexes.land.terrain='hidden';assert.equal(coastEdges(layout).length,0,'unexplored fog must not reveal a shoreline');layout.hexes.land.terrain='fields';
const camera={vb:layout.view_box,pan:{x:0,y:0},zoom:1,yaw:.5,tilt:.85},rect={width:800,height:700};
const board=Object.create(Board3D.prototype);Object.assign(board,{game:{buildings:{a:{kind:'CITY'}}},layout,rect,targets:{legalV:new Set(['a']),legalE:new Set(['ab']),legalH:new Set(['land'])}});
let hit=board.pick(project({...layout.vertices.a,z:22},camera,rect),camera);assert.equal(hit.kind,'vertex');assert.equal(hit.id,'a');
hit=board.pick(project({x:50,y:20,z:10},camera,rect),camera);assert.equal(hit.kind,'edge');
hit=board.pick(project({x:50,y:52,z:8},camera,rect),camera);assert.equal(hit.kind,'hex');
assert.equal(board.pick({x:0,y:0},camera),null);
console.log('3D projection, anchored zoom, fog coastlines and picking passed');
