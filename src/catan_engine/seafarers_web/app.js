if(!globalThis.CatanArt){
/* Shared polygon models: game illustrations, studio previews and OBJ export. */
(function(global){
'use strict';
const terrains={forest:['Pinewood','#367b62'],pasture:['Meadow','#8cbf74'],fields:['Harvest','#d9ad53'],hills:['Clay quarry','#be745b'],mountains:['High peaks','#758b98'],desert:['Dunes','#d8ba83'],gold:['Gold reef','#dab84f'],sea:['Open water','#318f9e']};
const pieces=['settlement','city','road','ship','robber','pirate'];
function model(kind,color='#e9785c',tile=true){
 const faces=[];
 const face=(v,c)=>faces.push({v,c});
 function prism(x,y,z,r,h,n,c,phase=0){const a=Array.from({length:n},(_,i)=>[x+r*Math.cos(i*2*Math.PI/n+phase),y+r*Math.sin(i*2*Math.PI/n+phase),z]);const b=a.map(p=>[p[0],p[1],z+h]);face([...a].reverse(),c);face(b,c);a.forEach((p,i)=>face([p,a[(i+1)%n],b[(i+1)%n],b[i]],c));}
 function box(x,y,z,w,d,h,c){const a=[[x-w/2,y-d/2,z],[x+w/2,y-d/2,z],[x+w/2,y+d/2,z],[x-w/2,y+d/2,z]];const b=a.map(p=>[p[0],p[1],z+h]);face([...a].reverse(),c);face(b,c);a.forEach((p,i)=>face([p,a[(i+1)%4],b[(i+1)%4],b[i]],c));}
 function cone(x,y,z,r,h,n,c){const a=Array.from({length:n},(_,i)=>[x+r*Math.cos(i*2*Math.PI/n),y+r*Math.sin(i*2*Math.PI/n),z]);a.forEach((p,i)=>face([p,a[(i+1)%n],[x,y,z+h]],c));face([...a].reverse(),c);}
 function house(x,y,s){box(x,y,0,19*s,16*s,16*s,color);face([[x-12*s,y-10*s,16*s],[x+12*s,y-10*s,16*s],[x,y-10*s,29*s]],'#f2b079');face([[x-12*s,y+10*s,16*s],[x,y+10*s,29*s],[x+12*s,y+10*s,16*s]],color);face([[x-12*s,y-10*s,16*s],[x,y-10*s,29*s],[x,y+10*s,29*s],[x-12*s,y+10*s,16*s]],'#573d43');face([[x,y-10*s,29*s],[x+12*s,y-10*s,16*s],[x+12*s,y+10*s,16*s],[x,y+10*s,29*s]],'#8c5150');box(x,y-8.2*s,0,5*s,.5,10*s,'#ffe4a6');}
 if(terrains[kind]){
  if(tile){prism(0,0,-7,50,7,6,'#284c50');prism(0,0,0,50,1,6,terrains[kind][1]);}
  if(kind==='forest')for(const [x,y,s] of [[-22,-12,1],[3,-22,.8],[24,0,.85],[-13,18,.8],[12,20,.65]]){prism(x,y,1,2,10,5,'#66503b');cone(x,y,7,12*s,25*s,5,'#205847');cone(x,y,18,9*s,20*s,5,'#4a9870');}
  if(kind==='mountains'){cone(-15,0,1,25,40,5,'#687d89');cone(16,9,1,23,31,5,'#92a4ac');cone(-15,0,29,7.5,12,5,'#f4f3db');cone(16,9,25,5,7,5,'#f4f3db');}
  if(kind==='hills'){for(const [x,y,r,h] of [[-18,-5,23,19],[16,9,24,24],[2,-22,17,13]])cone(x,y,1,r,h,6,'#c68161');for(let i=0;i<5;i++)box(-22+i*9,17,1,8,7,5,'#e6a07a');}
  if(kind==='fields'){for(let row=-2;row<=2;row++)for(let j=-2;j<=2;j++){let x=j*12,y=row*10;if(Math.abs(x)<14&&Math.abs(y)<14)continue;box(x,y,1,8,7,2,'#b8873b');prism(x,y,3,1,9,4,'#fae39b');cone(x,y,9,3,7,4,'#f5d476');}}
  if(kind==='pasture'){for(const [x,y] of [[-20,-12],[17,-3],[-3,22]]){prism(x,y,1,9,7,7,'#f5efd9');box(x+8,y,3,6,5,5,'#555655');for(let i of [-4,4])box(x+i,y-3,1,2,2,3,'#555655');}for(let i=0;i<8;i++)cone(Math.cos(i*2)*32,Math.sin(i*2)*30,1,3,6,4,'#537e4d');}
  if(kind==='desert'){cone(-14,4,1,28,12,6,'#edce96');cone(19,-8,1,23,10,6,'#cba36f');prism(12,19,1,3,15,5,'#548775');box(17,19,8,10,4,3,'#548775');}
  if(kind==='gold'){cone(0,0,1,30,16,6,'#7d8274');for(const [x,y,h] of [[-13,0,21],[4,8,28],[17,-8,18]]){prism(x,y,7,5,h,5,'#f2c64e');cone(x,y,7+h,5,6,5,'#ffe9a0');}}
  if(kind==='sea')for(let row=-1;row<=1;row++)for(let j=-1;j<=1;j++)box(j*22+row*3,row*19,1,12,1.5,.5,'#79c7c7');
 }else if(kind==='settlement')house(0,0,1);
 else if(kind==='city'){box(0,1,0,34,24,19,color);box(-10,-3,19,14,15,17,color);cone(-10,-3,36,12,12,4,color);house(12,7,.65);box(-10,-10.7,23,5,.5,8,'#fff2c5');box(-8,13.3,0,7,.5,12,'#fff2c5');box(10,13.3,7,5,.5,6,'#fff2c5');}
 else if(kind==='wall'){for(const y of [-19,19]){box(0,y,0,46,5,13,color);for(let x=-20;x<=20;x+=10)box(x,y,13,6,5,5,color);}for(const x of [-21,21])box(x,0,0,5,38,13,color);}
 else if(kind==='knight'){prism(0,0,0,13,4,12,color);cone(0,0,4,10,21,6,color);prism(0,0,24,6,8,8,'#e7dbc1');cone(0,0,31,8,9,6,color);}
 else if(kind==='road'){box(0,0,0,43,9,6,color);box(0,0,6,39,5,1,'#f5b78a');}
 else if(kind==='ship'||kind==='pirate'){const hull=kind==='pirate'?'#394b59':color;const base=[[-22,-7,2],[12,-8,2],[25,0,2],[12,8,2],[-22,7,2],[-27,0,2]],top=base.map(p=>[p[0],p[1],11]);face(top,hull);base.forEach((p,i)=>face([p,base[(i+1)%6],top[(i+1)%6],top[i]],hull));box(-3,0,11,29,10,2,'#c3a175');prism(0,0,12,1,34,6,'#76553b');face([[2,0,16],[2,0,42],[21,0,17]],kind==='pirate'?'#273745':'#fff1cb');face([[2,-.1,16],[2,-.1,28],[13,-.1,17]],hull);face([[-2,0,17],[-2,0,36],[-17,0,17]],'#fff1cb');face([[0,0,47],[15,0,43],[0,0,38]],hull);}
 else if(kind==='robber'){prism(0,0,0,12,4,8,'#253a46');cone(0,0,4,11,27,8,'#394c59');prism(0,0,23,6,8,8,'#d4ab80');cone(0,0,29,10,10,8,'#253a46');}
 return faces;
}
function projected(faces,yaw=-.45,tilt=.65){const cy=Math.cos(yaw),sy=Math.sin(yaw),ct=Math.cos(tilt),st=Math.sin(tilt);const rotate=p=>{let x=p[0]*cy-p[1]*sy,y=p[0]*sy+p[1]*cy;return [x,y*st-p[2]*ct,y*ct+p[2]*st]};return faces.map(f=>{const v=f.v.map(rotate),a=v[0],b=v[1],c=v[2],u=b.map((n,i)=>n-a[i]),w=c.map((n,i)=>n-a[i]),normal=[u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]],len=Math.hypot(...normal)||1;let light=.72+.28*Math.abs((normal[0]*-.4+normal[1]*-.7+normal[2]*.6)/len);const rgb=f.c.match(/\w\w/g).map(h=>Math.min(255,Math.round(parseInt(h,16)*light)));return {v,c:`rgb(${rgb.join(',')})`,depth:v.reduce((s,p)=>s+p[2],0)/v.length};}).sort((a,b)=>a.depth-b.depth);}
function paths(faces,yaw=-.45,tilt=.65){return projected(faces,yaw,tilt).map(f=>`<polygon points="${f.v.map(p=>`${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ')}" fill="${f.c}" stroke="${f.c}" stroke-width=".35" stroke-linejoin="round"/>`).join('');}
function svg(kind,color){return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-65 -65 130 115" role="img" aria-label="${kind}">${paths(model(kind,color))}</svg>`;}
const ports={port_any:['Free harbor',null],port_brick:['Clay wharf','BRICK'],port_lumber:['Timber dock','LUMBER'],port_wool:['Wool quay','WOOL'],port_grain:['Harvest pier','GRAIN'],port_ore:['Stone harbor','ORE']};
function harbor(resource,ratio=resource?2:3){
 const colors={BRICK:'#be745b',LUMBER:'#397f63',WOOL:'#83a86b',GRAIN:'#cea445',ORE:'#808080'},color=colors[resource]||'#387f91';
 const icons={BRICK:'<path d="M-9 0L3-5 10-1-2 4Z" fill="#e8a17a"/><path d="M-9 0v6l7 4V4Z" fill="#ad5d48"/><path d="M-2 4L10-1v6l-12 5Z" fill="#cc7b59"/>',LUMBER:'<path d="M-8 2L4-6 10-2-2 7Z" fill="#ba915b"/><path d="M-8 2v5l6 4V7l12-9v5L-2 11" fill="#84623f"/><ellipse cx="-5" cy="6" rx="3" ry="4" fill="#e3bb7f"/><path d="M1-6l-6 8H7Z" fill="#255c47"/>',WOOL:'<path d="M-5 5v5m9-5v5" stroke="#43565a" stroke-width="2"/><path d="M-9 1q-3-6 3-6q3-5 7-1q7-2 8 4q4 6-3 7H-4q-7 0-5-5" fill="#fff4d5"/><ellipse cx="8" cy="3" rx="3" ry="4" fill="#43565a"/>',GRAIN:'<path d="M0 11V-7m0 11l-5-5m5 1l5-5m-5 2l-4-5m4 2l4-5" stroke="#fff0b2" stroke-width="2.5" stroke-linecap="round"/>',ORE:'<path d="M-10 6l5-11 9-3 7 12-8 6Z" fill="#c4c4c0"/><path d="M-5-5L0 4-10 6m10-2l4-12 7 12-8 6Z" fill="#707070"/>',ANY:'<path d="M0-7V8m-8-6q0 9 8 9t8-9M-4-3H4" fill="none" stroke="#fff0cf" stroke-width="2" stroke-linecap="round"/><circle cy="-9" r="2" fill="none" stroke="#fff0cf" stroke-width="2"/>'};
 return `<g class="harbor-art"><ellipse cy="22" rx="23" ry="5" fill="#102f4333"/><path d="M-27 20q5 3 10 0m32-1q5 3 10 0M-19 27q5 2 10 0m13 0q5 2 10 0" stroke="#a6e0d8" stroke-width="1" opacity=".65" fill="none"/><path d="M-14 3v19m28-19v19" stroke="#634933" stroke-width="3"/><path d="M-14 3v17m28-17v17" stroke="#c4a370" stroke-width="1"/><rect x="-20" y="-3" width="40" height="24" rx="4" fill="#573e32"/><rect x="-20" y="-5" width="40" height="24" rx="4" fill="#f4e5bc" stroke="#987950" stroke-width="1"/><path d="M-16-1H16M-16 15H16" stroke="#d6be91" stroke-width=".6"/><path d="M-23-7L0-16 23-7v5H-23Z" fill="${color}"/><path d="M-23-7L0-16 23-7" stroke="#ffffff66" fill="none" stroke-width="1"/><g transform="translate(0 -23) scale(.75)">${icons[resource]||icons.ANY}</g><text x="0" y="6" style="font:700 15px Georgia,serif;fill:#334d50;text-anchor:middle;dominant-baseline:middle">${ratio}:1</text><circle cx="-16" cy="7" r="1" fill="#a78a59"/><circle cx="16" cy="7" r="1" fill="#a78a59"/></g>`;
}
function harborSvg(kind){return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-40 -42 80 80" role="img" aria-label="${ports[kind][0]}">${harbor(ports[kind][1])}</svg>`;}
function obj(kind,color){let lines=['# Catan Graphics Studio — Z-up, units arbitrary'],offset=1;for(const f of model(kind,color)){lines.push(...f.v.map(v=>'v '+v.join(' ')),'f '+f.v.map((_,i)=>offset+i).join(' '));offset+=f.v.length;}return lines.join('\n')+'\n';}
global.CatanArt={terrains,pieces,ports,harbor,harborSvg,model,projected,paths,svg,obj};
})(globalThis);
}
/* Orthographic WebGL board. Uploaded meshes and labels are reused during camera movement. */
(function(global){
'use strict';
const TAU=Math.PI*2;
const qualityProfiles={balanced:{moving:450000,still:4000000,dpr:1.5},sharp:{moving:6000000,still:6000000,dpr:1.5},economy:{moving:250000,still:1500000,dpr:1}};
function point(p){return {x:+p.x,y:+p.y};}
function boardScale(camera,rect){return Math.min(rect.width/camera.vb.width,rect.height/camera.vb.height)*camera.zoom;}
function project(p,camera,rect){
 const s=boardScale(camera,rect),cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw),st=Math.sin(camera.tilt),ct=Math.cos(camera.tilt);
 const x=p.x-(camera.vb.x+camera.vb.width/2-camera.pan.x),y=p.y-(camera.vb.y+camera.vb.height/2-camera.pan.y),z=p.z||0;
 return {x:rect.width/2+(x*cy-y*sy)*s,y:rect.height/2+((x*sy+y*cy)*st-z*ct)*s};
}
function unproject(p,camera,rect,z=0){
 const s=boardScale(camera,rect),cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw);
 const x=(p.x-rect.width/2)/s,y=((p.y-rect.height/2)/s+z*Math.cos(camera.tilt))/Math.sin(camera.tilt);
 return {x:camera.vb.x+camera.vb.width/2-camera.pan.x+x*cy+y*sy,y:camera.vb.y+camera.vb.height/2-camera.pan.y-x*sy+y*cy};
}
function coastEdges(layout){
 const edges=new Map(),hexes=layout.hexes||{},verts=layout.vertices||{};
 for(const h of Object.values(hexes))for(let i=0;i<(h.vertices||[]).length;i++){
  const a=h.vertices[i],b=h.vertices[(i+1)%h.vertices.length],key=[a,b].sort().join(':');
  if(!edges.has(key))edges.set(key,{a:verts[a],b:verts[b],tiles:[]});edges.get(key).tiles.push(h);
 }
 return [...edges.values()].filter(e=>e.tiles.some(h=>h.terrain==='sea')&&e.tiles.some(h=>!['sea','hidden'].includes(h.terrain))).map(e=>({...e,land:e.tiles.find(h=>!['sea','hidden'].includes(h.terrain))}));
}
function portPosition(port,layout){
 const a=layout.vertices[port.vertices[0]],b=layout.vertices[port.vertices[1]],mx=(a.x+b.x)/2,my=(a.y+b.y)/2;
 const h=Object.values(layout.hexes).find(h=>!['sea','hidden'].includes(h.terrain)&&port.vertices.every(v=>h.vertices?.includes(v)));
 const vb=layout.view_box,dx=mx-(h?.x??vb.x+vb.width/2),dy=my-(h?.y??vb.y+vb.height/2),length=Math.hypot(dx,dy)||1;
 return {x:mx+dx/length*33,y:my+dy/length*33,a,b};
}
function polygonPoints(h,layout){return (h.points?.length?h.points:h.vertices.map(v=>layout.vertices[v])).map(point);}
// Draw every shared tile boundary once; keep its decoration separate from hits.
// Classification only uses public terrain, so fog cannot expose a hidden coast.
const surfaceCache=new WeakMap();
function boardSurface(layout){
 if(surfaceCache.has(layout))return surfaceCache.get(layout);
 const edges=new Map(),landVertices=new Set(),vertices=layout.vertices||{};
 for(const h of Object.values(layout.hexes||{})){
  const terrain=h.terrain||'sea',land=!['sea','hidden'].includes(terrain),vs=h.vertices||[];
  if(land)for(const id of vs)landVertices.add(id);
  for(let i=0;i<vs.length;i++){
   const a=vs[i],b=vs[(i+1)%vs.length],key=[a,b].sort().join(':');
   if(!edges.has(key))edges.set(key,{a:vertices[a],b:vertices[b],terrains:[]});
   edges.get(key).terrains.push(terrain);
  }
 }
 const groups={land:[],sea:[],fog:[],coast:[]};
 for(const e of edges.values()){
  const fog=e.terrains.includes('hidden'),sea=e.terrains.includes('sea'),land=e.terrains.some(t=>!['sea','hidden'].includes(t));
  e.kind=fog?'fog':land&&(sea||e.terrains.length===1)?'coast':land?'land':'sea';groups[e.kind].push(e);
 }
 const path=es=>es.map(e=>`M${e.a.x} ${e.a.y}L${e.b.x} ${e.b.y}`).join('');
 const svg=`<g class="board-seams" aria-hidden="true" pointer-events="none"><path class="sea-seam" d="${path(groups.sea)}"/><path class="fog-seam" d="${path(groups.fog)}"/><path class="land-seam" d="${path(groups.land)}"/><path class="land-seam-light" d="${path(groups.land)}"/><path class="shore-water" d="${path(groups.coast)}"/><path class="shore-bank" d="${path(groups.coast)}"/><path class="shore-sand" d="${path(groups.coast)}"/></g>`;
 const surface={groups,landVertices,svg};surfaceCache.set(layout,surface);return surface;
}
// A physical sea frame surrounds the whole map, including unrevealed tiles.
// Both renderers share this geometry. Cache it outside the camera/drag path.
const frameCache=new WeakMap();
function boardFrame(layout){
 if(frameCache.has(layout))return frameCache.get(layout);
 const points=Object.values(layout.vertices||{}).map(point).filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y)).sort((a,b)=>a.x-b.x||a.y-b.y);
 const cross=(a,b,c)=>(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
 const half=ps=>{const out=[];for(const p of ps){while(out.length>1&&cross(out.at(-2),out.at(-1),p)<=.1)out.pop();out.push(p);}return out;};
 const lower=half(points),upper=half(points.slice().reverse()),hull=[...lower.slice(0,-1),...upper.slice(0,-1)];
 if(hull.length<3)return null;
 const normals=hull.map((a,i)=>{const b=hull[(i+1)%hull.length],length=Math.hypot(b.x-a.x,b.y-a.y);return{x:(b.y-a.y)/length,y:(a.x-b.x)/length};});
 const offset=distance=>hull.map((p,i)=>{const a=normals[(i+hull.length-1)%hull.length],b=normals[i],scale=distance/(1+a.x*b.x+a.y*b.y);return{x:p.x+(a.x+b.x)*scale,y:p.y+(a.y+b.y)*scale};});
 const layers=[
  {distance:6,z:-3.3,color:'#318f9e'},
  {distance:8,z:-.5,color:'#245b66'},
  {distance:10,z:1.5,color:'#b79b65'},
  {distance:11,z:2,color:'#ead3a2'},
  {distance:13,z:2,color:'#416669'},
  {distance:34,z:2,color:'#20566b'},
  {distance:35,z:2,color:'#bfa16c'},
  {distance:37,z:2,color:'#ddc18b'},
  {distance:41,z:.5,color:'#355366'},
  {distance:43,z:-3.3,color:'#122e40'},
 ].map(layer=>({...layer,points:offset(layer.distance)}));
 const mix=(a,b,t)=>({x:a.x+(b.x-a.x)*t,y:a.y+(b.y-a.y)*t});
 const seams=[],marks=[],inner=layers[4].points,outer=layers[5].points;
 for(let i=0;i<hull.length;i++){
  const j=(i+1)%hull.length,length=Math.hypot(hull[j].x-hull[i].x,hull[j].y-hull[i].y);
  if(length<45)continue;
  const tangent={x:-normals[i].y,y:normals[i].x};
  if(length>90){
   const a=mix(inner[i],inner[j],.5),b=mix(outer[i],outer[j],.5);
   // A small tab suggests the joins between cardboard frame sections.
   seams.push([[0,0],[.35,0],[.35,3],[.65,3],[.65,0],[1,0]].map(([s,d])=>{const p=mix(a,b,s);return{x:p.x+tangent.x*d,y:p.y+tangent.y*d};}));
  }
  for(const t of length>90?[.25,.75]:[.5]){
   const a=mix(inner[i],inner[j],t),b=mix(outer[i],outer[j],t),center=mix(a,b,.52);
   for(const d of [-2,2])marks.push([-9,-3,3,9].map((s,j)=>({x:center.x+tangent.x*s+normals[i].x*(d+(j===1?1:j===2?-1:0)),y:center.y+tangent.y*s+normals[i].y*(d+(j===1?1:j===2?-1:0))})));
  }
 }
 const base=layers.at(-1).points,xs=base.map(p=>p.x),ys=base.map(p=>p.y),bounds={x:Math.min(...xs)-12,y:Math.min(...ys)-12,width:Math.max(...xs)-Math.min(...xs)+24,height:Math.max(...ys)-Math.min(...ys)+24};
 const coordinates=ps=>ps.map(p=>`${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(' ');
 const svg=`<g class="board-frame" aria-hidden="true" pointer-events="none"><polygon points="${coordinates(base)}" transform="translate(0 8)" fill="#0b293a" opacity=".2"/><polygon points="${coordinates(base)}" transform="translate(0 4)" fill="#132c39"/>${layers.slice().reverse().map(l=>`<polygon points="${coordinates(l.points)}" fill="${l.color}"/>`).join('')}<g fill="none" stroke-linejoin="round" stroke-linecap="round">${seams.map(s=>`<polyline points="${coordinates(s)}" stroke="#123e50" stroke-width="1"/>`).join('')}${marks.map(s=>`<polyline points="${coordinates(s)}" stroke="#4a7e8b" stroke-width=".7"/>`).join('')}</g></g>`;
 const frame={layers,base,seams,marks,bounds,svg};frameCache.set(layout,frame);return frame;
}
function inPolygon(p,points){let inside=false;for(let i=0,j=points.length-1;i<points.length;j=i++){
 const a=points[i],b=points[j];if((a.y>p.y)!==(b.y>p.y)&&p.x<(b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x)inside=!inside;
}return inside;}
function segmentDistance(p,a,b){const dx=b.x-a.x,dy=b.y-a.y,t=Math.max(0,Math.min(1,((p.x-a.x)*dx+(p.y-a.y)*dy)/(dx*dx+dy*dy||1)));return Math.hypot(p.x-a.x-t*dx,p.y-a.y-t*dy);}
class Mesh{
 constructor(){this.data=[];}
 face(vertices,color,shade=true){
  if(vertices.length<3)return;
  const a=vertices[0],b=vertices[1],c=vertices[2],u=b.map((n,i)=>n-a[i]),v=c.map((n,i)=>n-a[i]);
  const normal=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]],length=Math.hypot(...normal)||1;
  const light=shade ? .72+.28*Math.abs((normal[0]*-.4+normal[1]*-.7+normal[2]*.8)/length):1;
  const rgb=color.match(/[\da-f]{2}/gi).slice(0,3).map(h=>Math.min(1,parseInt(h,16)/255*light));
  for(let i=1;i<vertices.length-1;i++)for(const p of [a,vertices[i],vertices[i+1]])this.data.push(...p,...rgb);
 }
 prism(points,bottom,top,color,side=color){
  this.face(points.map(p=>[p.x,p.y,top]),color);
  for(let i=0;i<points.length;i++){const a=points[i],b=points[(i+1)%points.length];this.face([[a.x,a.y,bottom],[b.x,b.y,bottom],[b.x,b.y,top],[a.x,a.y,top]],side);}
 }
 line(a,b,width,z,color){const d=Math.hypot(b.x-a.x,b.y-a.y)||1,x=-(b.y-a.y)/d*width/2,y=(b.x-a.x)/d*width/2;this.face([[a.x+x,a.y+y,z],[b.x+x,b.y+y,z],[b.x-x,b.y-y,z],[a.x-x,a.y-y,z]],color,false);}
 disc(x,y,z,r,color,n=12){this.face(Array.from({length:n},(_,i)=>[x+Math.cos(i*TAU/n)*r,y+Math.sin(i*TAU/n)*r,z]),color,false);}
 model(faces,x,y,z,scale=1,angle=0){const c=Math.cos(angle),s=Math.sin(angle);for(const f of faces)this.face(f.v.map(p=>[x+(p[0]*c-p[1]*s)*scale,y+(p[0]*s+p[1]*c)*scale,z+p[2]*scale]),f.c);}
 box(x,y,z,w,d,h,color){this.prism([{x:x-w/2,y:y-d/2},{x:x+w/2,y:y-d/2},{x:x+w/2,y:y+d/2},{x:x-w/2,y:y+d/2}],z,z+h,color);}
}
const cameraShader=`uniform vec4 u_view; uniform vec4 u_camera; uniform vec2 u_size;
vec4 camera(vec3 p){vec2 d=p.xy-u_view.xy;float c=cos(u_camera.x),s=sin(u_camera.x),t=sin(u_camera.y),v=cos(u_camera.y);float y=d.x*s+d.y*c;return vec4((d.x*c-d.y*s)*u_view.z*2.0/u_size.x,-(y*t-p.z*v)*u_view.z*2.0/u_size.y,-(y*v+p.z*t)/4096.0,1.0);}`;
function program(gl,vertex,fragment){
 function shader(type,source){const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)){const message=gl.getShaderInfoLog(shader);gl.deleteShader(shader);throw Error(message);}return shader;}
 const vs=shader(gl.VERTEX_SHADER,vertex),fs=shader(gl.FRAGMENT_SHADER,fragment),p=gl.createProgram();gl.attachShader(p,vs);gl.attachShader(p,fs);gl.linkProgram(p);gl.deleteShader(vs);gl.deleteShader(fs);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
 return {program:p,view:gl.getUniformLocation(p,'u_view'),camera:gl.getUniformLocation(p,'u_camera'),size:gl.getUniformLocation(p,'u_size')};
}
class Board3D{
 constructor(canvas,onUnavailable){
  this.canvas=canvas;this.gl=canvas.getContext('webgl',{alpha:true,antialias:true,powerPreference:'low-power'});
  if(!this.gl)throw Error('3D is unavailable in this browser');
  this.onUnavailable=onUnavailable;this.lost=false;this.metrics={draws:0,terrainUploads:0,pieceUploads:0};this.models=new Map();this.terrainKey=null;this.drawKey=null;this.dirty=true;
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();this.lost=true;this.onUnavailable();});
  canvas.addEventListener('webglcontextrestored',()=>{this.lost=false;this.terrainKey=null;this.drawKey=null;this.dirty=true;this.init();});
  this.init();
 }
 init(){
  const gl=this.gl;
  this.solid=program(gl,`attribute vec3 a_position;attribute vec3 a_color;varying vec3 v_color;${cameraShader}void main(){gl_Position=camera(a_position);v_color=a_color;}`,`precision mediump float;varying vec3 v_color;void main(){gl_FragColor=vec4(v_color,1.0);}`);
  this.sprite=program(gl,`attribute vec3 a_position;attribute vec2 a_offset;attribute vec2 a_uv;varying vec2 v_uv;${cameraShader}void main(){gl_Position=camera(a_position);gl_Position.xy+=a_offset*u_view.z*2.0/u_size;v_uv=a_uv;}`,`precision mediump float;uniform sampler2D u_atlas;varying vec2 v_uv;void main(){vec4 c=texture2D(u_atlas,v_uv);if(c.a<.01)discard;gl_FragColor=c;}`);
  for(const p of [this.solid,this.sprite]){p.position=gl.getAttribLocation(p.program,'a_position');p.color=gl.getAttribLocation(p.program,'a_color');p.offset=gl.getAttribLocation(p.program,'a_offset');p.uv=gl.getAttribLocation(p.program,'a_uv');}
  this.buffers={terrain:gl.createBuffer(),pieces:gl.createBuffer(),labels:gl.createBuffer()};this.counts={terrain:0,pieces:0,labels:0};this.makeAtlas();
 }
 makeAtlas(){
  const canvas=document.createElement('canvas');canvas.width=1024;canvas.height=512;const ctx=canvas.getContext('2d');this.atlasItems=new Map();let index=0;
  const item=(key,draw,w=36,h=36)=>{const column=index%8,row=Math.floor(index/8),x=column*128,y=row*128;ctx.save();ctx.translate(x,y);draw(ctx);ctx.restore();this.atlasItems.set(key,{u:x/1024,v:y/512,du:128/1024,dv:128/512,w,h});index++;};
  for(let n=2;n<=12;n++)item('n'+n,c=>{const hot=n===6||n===8;c.fillStyle='#193c4440';c.beginPath();c.arc(64,68,57,0,TAU);c.fill();c.fillStyle='#fff5d8';c.strokeStyle=hot?'#b5322d':'#927348';c.lineWidth=4;c.beginPath();c.arc(64,62,54,0,TAU);c.fill();c.stroke();c.fillStyle=hot?'#b5322d':'#293d40';c.font='bold 57px Georgia';c.textAlign='center';c.fillText(n,64,76);c.font='bold 20px sans-serif';c.fillText('•'.repeat(6-Math.abs(7-n)),64,102);});
  const names={BRICK:'Brick',LUMBER:'Lumber',WOOL:'Wool',GRAIN:'Grain',ORE:'Ore',ANY:'Any'};
  for(const [resource,name] of Object.entries(names))item('port'+resource,c=>{c.fillStyle='#fff1cd';c.strokeStyle='#856749';c.lineWidth=4;c.beginPath();c.roundRect(3,20,122,87,12);c.fill();c.stroke();c.fillStyle='#29494b';c.textAlign='center';c.font='bold 30px sans-serif';c.fillText(resource==='ANY'?'3:1':'2:1',64,58);c.font='bold 22px sans-serif';c.fillText(name,64,88);},47,47);
  for(const text of ['?','1','2','3','S','T','P'])item('badge'+text,c=>{c.fillStyle='#fff5d9';c.strokeStyle='#4a6768';c.lineWidth=5;c.beginPath();c.arc(64,64,46,0,TAU);c.fill();c.stroke();c.fillStyle='#234349';c.font='bold 62px sans-serif';c.textAlign='center';c.fillText(text,64,86);},22,22);
  for(const kind of ['robber','pirate'])item('token'+kind,c=>{c.fillStyle='#fff4d5';c.strokeStyle='#a54735';c.lineWidth=6;c.beginPath();c.roundRect(3,39,122,50,14);c.fill();c.stroke();c.fillStyle='#713524';c.font='bold 25px sans-serif';c.textAlign='center';c.fillText(kind.toUpperCase(),64,74);},46,46);
  const gl=this.gl;this.texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,this.texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,canvas);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
 }
 model(kind,color){const key=kind+color;if(!this.models.has(key))this.models.set(key,CatanArt.model(kind,color,false));return this.models.get(key);}
 upload(name,data){const gl=this.gl;gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers[name]);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),name==='terrain'?gl.STATIC_DRAW:gl.DYNAMIC_DRAW);this.counts[name]=data.length/(name==='labels'?7:6);}
 setGame(g,targets,colors,selected){
  if(this.lost)throw Error('3D context unavailable');
  this.dirty=true;this.game=g;this.targets=targets;this.colors=colors;this.layout=g.layout;const l=g.layout,hexes=l.hexes,vertices=l.vertices,surface=boardSurface(l);
  const terrainKey=JSON.stringify(l);
  if(terrainKey!==this.terrainKey){
   this.terrainKey=terrainKey;const mesh=new Mesh();this.staticLabels=[];
   const frame=boardFrame(l);
   if(frame){
    mesh.prism(frame.base,-12,-3.3,'#318f9e','#132c39');
    for(let i=1;i<frame.layers.length;i++){
     const inner=frame.layers[i-1],outer=frame.layers[i];
     for(let j=0;j<inner.points.length;j++){const k=(j+1)%inner.points.length,a=inner.points[j],b=inner.points[k],c=outer.points[k],d=outer.points[j];mesh.face([[a.x,a.y,inner.z],[b.x,b.y,inner.z],[c.x,c.y,outer.z],[d.x,d.y,outer.z]],outer.color,false);}
    }
    for(const [paths,color,width] of [[frame.seams,'#123e50',1],[frame.marks,'#4a7e8b',.7]])for(const ps of paths)for(let i=1;i<ps.length;i++)mesh.line(ps[i-1],ps[i],width,2.1,color);
   }
   for(const [id,h] of Object.entries(hexes)){
    const kind=h.terrain,points=polygonPoints(h,l),land=!['sea','hidden'].includes(kind),color=CatanArt.terrains[kind]?.[1]||'#79999b';
    if(land)mesh.prism(points,0,8,color,'#9b815c');
    else mesh.prism(points,-3,0,color,'#276977');
    if(kind!=='hidden')mesh.model(this.model(kind),h.x,h.y,land?8:0,.79);
    else this.staticLabels.push({key:'badge?',x:h.x,y:h.y,z:6});
    if(h.number)this.staticLabels.push({key:'n'+h.number,x:h.x,y:h.y,z:10});
   }
   for(const e of surface.groups.sea)mesh.line(e.a,e.b,.85,.1,'#4998a3');
   for(const e of surface.groups.fog){const length=Math.hypot(e.b.x-e.a.x,e.b.y-e.a.y),z=e.terrains.some(t=>!['sea','hidden'].includes(t))?8.1:.1;for(let d=0;d<length;d+=7){const a={x:e.a.x+(e.b.x-e.a.x)*d/length,y:e.a.y+(e.b.y-e.a.y)*d/length},end=Math.min(d+3.5,length),b={x:e.a.x+(e.b.x-e.a.x)*end/length,y:e.a.y+(e.b.y-e.a.y)*end/length};mesh.line(a,b,.8,z,'#9ab6b7');}}
   for(const e of surface.groups.land){mesh.line(e.a,e.b,2.1,8.05,'#6f7158');mesh.line(e.a,e.b,.8,8.1,'#c4c09a');}
   for(const e of surface.groups.coast){mesh.line(e.a,e.b,7,.4,'#60a9ab');mesh.line(e.a,e.b,3.8,8.05,'#647861');mesh.line(e.a,e.b,2.2,8.1,'#e1cfa0');}
   for(const port of l.ports||[]){const p=portPosition(port,l);for(const a of [p.a,p.b]){mesh.line(a,p,6,4,'#806246');mesh.line(a,p,2,4.2,'#d4b783');}mesh.box(p.x,p.y,2,25,16,4,'#c49d69');mesh.box(p.x-10,p.y,0,3,3,22,'#795e40');mesh.box(p.x+10,p.y,0,3,3,22,'#795e40');this.staticLabels.push({key:'port'+String(port.resource||'ANY').toUpperCase(),x:p.x,y:p.y,z:31});}
   this.upload('terrain',mesh.data);this.metrics.terrainUploads++;
  }
  const mesh=new Mesh(),labels=this.staticLabels.slice();
  for(const [id,e] of Object.entries(l.edges)){
   const a=vertices[e.a],b=vertices[e.b],piece=g.routes?.[id],legal=targets.legalE.has(id);
   if(legal)mesh.line(a,b,id===selected?12:9,9.5,id===selected?'#fff8c4':'#ffe36c');
   if(piece){const angle=Math.atan2(b.y-a.y,b.x-a.x),ship=piece.kind==='SHIP';mesh.model(this.model(ship?'ship':'road',colors[piece.owner]),(a.x+b.x)/2,(a.y+b.y)/2,ship?5:9,ship?.67:.94,angle);}
  }
  const walls=new Set(Array.isArray(g.walls)?g.walls:Object.keys(g.walls||{}));
  for(const [id,v] of Object.entries(vertices)){
   const piece=g.buildings?.[id],knight=g.knights?.[id],legal=targets.legalV.has(id);
   if(legal||surface.landVertices.has(id))mesh.disc(v.x,v.y,9,legal?9:1.7,legal?'#ffe36c':'#65795f');
   if(piece){const color=colors[piece.owner];mesh.disc(v.x,v.y,9.2,15,'#fff1cc');mesh.disc(v.x,v.y,9.3,12,color);if(walls.has(id))mesh.model(this.model('wall',color),v.x,v.y,10,.85);mesh.model(this.model(piece.kind==='SETTLEMENT'?'settlement':'city',color),v.x,v.y,10,.8);
    if(piece.kind==='METROPOLIS'){const track=g.metropolis_tracks?.[id]||'';labels.push({key:'badge'+(track[0]||'S'),x:v.x,y:v.y,z:52});}
   }else if(knight){const color=colors[knight.owner];mesh.model(this.model('knight',color),v.x,v.y,10,.8);if(knight.active)mesh.disc(v.x,v.y,10,14,'#ffe36c');const level={BASIC:1,STRONG:2,MIGHTY:3}[knight.level]||knight.level||1;labels.push({key:'badge'+level,x:v.x,y:v.y,z:34});}
  }
  for(const id of targets.legalH){const h=hexes[id];if(!h)continue;const ps=polygonPoints(h,l);for(let i=0;i<ps.length;i++)mesh.line(ps[i],ps[(i+1)%ps.length],4,10,'#ffe36c');}
  for(const [id,kind] of [[g.robber_hex,'robber'],[g.pirate_hex,'pirate']])if(hexes[id]){
   const h=hexes[id],x=h.x+(kind==='robber'?18:0),y=h.y+5,z=kind==='robber'?10:2;
   mesh.disc(x,y,z,14,'#a54735');mesh.disc(x,y,z+.2,11,'#fff4d5');
   mesh.model(this.model(kind,kind==='robber'?'#364853':undefined),x,y,z+.3,.8);
   // Billboard captions stay readable above the depth-tested ships/terrain,
   // including when camera rotation puts another piece in front of a blocker.
   labels.push({key:'token'+kind,x:h.x,y:h.y,z:10,offsetY:-26});
  }
  if(g.merchant){const h=hexes[g.merchant.hex];if(h){mesh.disc(h.x-24,h.y+20,10,9,colors[g.merchant.owner]);mesh.box(h.x-24,h.y+20,10,10,10,16,colors[g.merchant.owner]);}}
  this.upload('pieces',mesh.data);this.metrics.pieceUploads++;
  const data=[];for(const label of labels){const a=this.atlasItems.get(label.key);if(!a)continue;for(const [x,y,u,v] of [[-1,-1,0,1],[1,-1,1,1],[1,1,1,0],[-1,-1,0,1],[1,1,1,0],[-1,1,0,0]])data.push(label.x,label.y,label.z,x*a.w/2+(label.offsetX||0),y*a.h/2+(label.offsetY||0),a.u+u*a.du,a.v+v*a.dv);}
  this.upload('labels',data);
 }
 // Paint the entire projected board, including areas currently outside the
 // viewport. Orthographic panning then needs only a compositor translation;
 // exposing an edge at high zoom never reveals an unpainted strip.
 suspend(){if(!this.lost&&this.canvas.width>1){this.canvas.width=1;this.canvas.height=1;this.drawKey=null;this.dirty=true;}}
 resize(camera,rect){
  const scale=boardScale(camera,rect),c=Math.abs(Math.cos(camera.yaw)),s=Math.abs(Math.sin(camera.yaw)),vb=camera.vb;
  // Rotation only needs the visible frame. Spending its pixel budget on a huge
  // offscreen diagonal made even the number tokens blurry at ordinary zoom.
  const width=Math.ceil(camera.interactive?rect.width:Math.max(rect.width,scale*(c*vb.width+s*vb.height+100))),height=Math.ceil(camera.interactive?rect.height:Math.max(rect.height,scale*((s*vb.width+c*vb.height)*Math.sin(camera.tilt)+100)));
  const quality=qualityProfiles[camera.quality]||qualityProfiles.balanced,budget=camera.interactive?quality.moving:quality.still,maxSize=this.gl.getParameter(this.gl.MAX_RENDERBUFFER_SIZE);
  const dpr=Math.min(global.devicePixelRatio||1,quality.dpr,Math.sqrt(budget/(width*height)),maxSize/width,maxSize/height);
  const w=Math.max(1,Math.round(width*dpr)),h=Math.max(1,Math.round(height*dpr));
  if(this.canvas.width!==w||this.canvas.height!==h){this.canvas.width=w;this.canvas.height=h;}
  Object.assign(this.canvas.style,{width:width+'px',height:height+'px',left:(rect.width-width)/2+'px',top:(rect.height-height)/2+'px'});
  this.paintSize={width,height};this.renderDpr=dpr;
 }
 draw(camera){
  if(this.lost||this.canvas.hidden||!this.game)return;
  this.camera=camera;const bounds=this.canvas.parentElement.getBoundingClientRect(),r=this.rect={width:bounds.width,height:bounds.height};if(!r.width||!r.height)return;
  const scale=boardScale(camera,r),cosYaw=Math.cos(camera.yaw),sinYaw=Math.sin(camera.yaw),x=(camera.pan.x*cosYaw-camera.pan.y*sinYaw)*scale,y=(camera.pan.x*sinYaw+camera.pan.y*cosYaw)*Math.sin(camera.tilt)*scale;
  this.canvas.style.transform=camera.interactive?'translate3d(0,0,0)':`translate3d(${x}px,${y}px,0)`;
  const key=JSON.stringify([camera.yaw,camera.tilt,camera.zoom,!!camera.interactive,camera.quality,r.width,r.height,global.devicePixelRatio||1]);
  if(!this.dirty&&key===this.drawKey)return;
  this.drawKey=key;this.dirty=false;this.resize(camera,r);
  const gl=this.gl;gl.viewport(0,0,this.canvas.width,this.canvas.height);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);gl.disable(gl.BLEND);
  const uniforms=p=>{gl.useProgram(p.program);gl.uniform4f(p.view,camera.vb.x+camera.vb.width/2-(camera.interactive?camera.pan.x:0),camera.vb.y+camera.vb.height/2-(camera.interactive?camera.pan.y:0),scale,0);gl.uniform4f(p.camera,camera.yaw,camera.tilt,0,0);gl.uniform2f(p.size,this.paintSize.width,this.paintSize.height);};
  const p=this.solid;uniforms(p);for(const name of ['terrain','pieces']){gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers[name]);gl.enableVertexAttribArray(p.position);gl.vertexAttribPointer(p.position,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(p.color);gl.vertexAttribPointer(p.color,3,gl.FLOAT,false,24,12);gl.drawArrays(gl.TRIANGLES,0,this.counts[name]);}gl.disableVertexAttribArray(p.position);gl.disableVertexAttribArray(p.color);
  const s=this.sprite;uniforms(s);gl.disable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.bindTexture(gl.TEXTURE_2D,this.texture);gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers.labels);for(const [attribute,n,offset] of [[s.position,3,0],[s.offset,2,12],[s.uv,2,20]]){gl.enableVertexAttribArray(attribute);gl.vertexAttribPointer(attribute,n,gl.FLOAT,false,28,offset);}gl.drawArrays(gl.TRIANGLES,0,this.counts.labels);for(const attribute of [s.position,s.offset,s.uv])gl.disableVertexAttribArray(attribute);this.metrics.draws++;
 }
 pick(p,camera=this.camera){
  if(!this.game)return null;const l=this.layout,scale=boardScale(camera,this.rect),projected=p=>project(p,camera,this.rect);
  let best=null,distance=Infinity;
  for(const id of this.targets.legalV){const v=l.vertices[id],piece=this.game.buildings?.[id]||this.game.knights?.[id];if(!v)continue;const q=projected({...v,z:piece?22:9}),d=Math.hypot(p.x-q.x,p.y-q.y);if(d<Math.max(12,scale*(piece?23:12))&&d<distance){best={kind:'vertex',id};distance=d;}}
  if(best)return best;
  for(const id of this.targets.legalE){const e=l.edges[id];if(!e)continue;const a=projected({...l.vertices[e.a],z:10}),b=projected({...l.vertices[e.b],z:10}),d=segmentDistance(p,a,b);const q=projected({x:(l.vertices[e.a].x+l.vertices[e.b].x)/2,y:(l.vertices[e.a].y+l.vertices[e.b].y)/2,z:this.game.routes?.[id]?.kind==='SHIP'?22:10}),pieceDistance=Math.hypot(p.x-q.x,p.y-q.y);const close=Math.min(d,pieceDistance);if(close<Math.max(10,scale*12)&&close<distance){best={kind:'edge',id};distance=close;}}
  if(best)return best;
  for(const id of this.targets.legalH){const h=l.hexes[id];if(h&&inPolygon(p,polygonPoints(h,l).map(v=>projected({...v,z:h.terrain==='sea'?0:8}))))return {kind:'hex',id};}
  return null;
 }
}
global.CatanBoard3D={Board3D,project,unproject,boardScale,coastEdges,portPosition,polygonPoints,boardFrame,boardSurface};
})(globalThis);
const $=id=>document.getElementById(id), colors=["#e9785c","#55a9d1","#e5b74f","#83b488"];
let boardMode="2d",board3D=null,orbitMode=false,boardYaw=0,boardTilt=.95,boardQuality="balanced",testFeedback=null;
let shownResultKey=null;
let room=null,token=null,view=null,poll=null,refreshInFlight=null,sessionGeneration=0,connectionFailures=0,actionDialog=null,zoom=1,pan={x:0,y:0},drag=null,selectedType=null,selectedSource=null;
const labels={setup_settlement:"Place settlement",setup_route:"Place route",roll:"Roll dice",discard:"Discard cards",move_token:"Move robber or pirate",steal:"Choose a player",choose_gold:"Choose gold resources",choose_aqueduct:"Choose aqueduct resource",build_route:"Build road or ship",move_ship:"Move a ship",build_settlement:"Build settlement",build_city:"Upgrade to city",buy_development:"Buy development card",play_development:"Play development card",maritime_trade:"Trade with the bank",propose_trade:"Offer a trade",accept_trade:"Accept trade",reject_trade:"Decline trade",cancel_trade:"Cancel offer",build_knight:"Recruit knight",activate_knight:"Activate knight",promote_knight:"Promote knight",move_knight:"Move knight",displace_knight:"Displace knight",retreat_knight:"Retreat knight",chase_token:"Chase robber or pirate",build_wall:"Build city wall",improve_city:"Improve city",play_progress:"Play progress card",commercial_harbor_offer:"Commercial Harbor offer",discard_progress:"Discard progress card",choose_progress:"Choose progress card",progress_choice:"Resolve progress card",choose_city_loss:"Choose city to lose",end_turn:"End turn"};
const fallbackScenarios=[{id:"new-shores",title:"Heading for New Shores",players:[3,4]},{id:"four-islands",title:"The Four Islands",players:[3,4]}];
let scenarioCatalog=fallbackScenarios,supportsCitiesKnights=false,scenarioCapabilitiesReady=false;
function toast(s){$("toast").textContent=s;$("toast").classList.add("show");setTimeout(()=>$("toast").classList.remove("show"),2400)}
async function api(path,opt={},authToken=token,timeoutMs=8000){let controller=typeof AbortController==="function"?new AbortController():null,timer=controller?setTimeout(()=>controller.abort(),timeoutMs):null;opt={...opt,headers:{"Content-Type":"application/json",...(opt.headers||{}),...(authToken?{Authorization:`Bearer ${authToken}`}:{})},...(controller?{signal:controller.signal}:{})};try{let r=await fetch(`/api${path}`,opt),j=null;try{j=await r.json()}catch{}if(!r.ok||j===null){let e=Error(j?.error||r.statusText||`Request failed (${r.status})`);e.status=r.status;e.payload=j;throw e}return j}catch(error){if(controller?.signal.aborted){let timeout=Error("Request timed out; checking the connection before another action.");timeout.code="TIMEOUT";throw timeout}throw error}finally{if(timer!==null)clearTimeout(timer)}}
function save(){if(room&&token)localStorage.setItem(`seafarers:${room}`,token);location.hash=room||""}
function setConnection(message=""){$("connectionStatus").textContent=message;$("connectionStatus").hidden=!message}
function resetConnection(){connectionFailures=0;setConnection()}
function resetInteraction(){resetPresentation();shownResultKey=null;$("tableMode").hidden=true;$("gameHeader").classList.remove("has-table-mode");resetBoardCamera();testFeedback=null;$("dialog").hidden=true;actionDialog=null;selectedType=null;selectedSource=null;drag=null}
function selectLandingTab(tab){document.querySelectorAll("[data-tab]").forEach(x=>x.classList.toggle("active",x.dataset.tab===tab));$("createForm").hidden=tab!=="create";$("joinForm").hidden=tab!=="join";$("reconnectPanel").hidden=true}
function abandonReconnect(){sessionGeneration++;clearInterval(poll);poll=null;refreshInFlight=null;room=null;token=null;view=null;resetInteraction();resetConnection();if(history.replaceState)history.replaceState(null,"",location.pathname+location.search)}
function terminalSession(error,expectedRoom=room,expectedToken=token,generation=sessionGeneration){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return false;localStorage.removeItem(`seafarers:${expectedRoom}`);sessionGeneration++;clearInterval(poll);poll=null;refreshInFlight=null;room=null;token=null;view=null;resetInteraction();resetConnection();$("landing").hidden=false;$("lobby").hidden=true;$("table").hidden=true;$("roomBadge").textContent="";$("brandExpansion").textContent="EXPANSIONS";$("joinCode").value=expectedRoom;selectLandingTab("join");$("landingError").textContent=error.status===404?`Room ${expectedRoom} is no longer available on this server. Create or join another room.`:`Your saved seat for room ${expectedRoom} is no longer valid. Join again if the room is still open.`;if(history.replaceState)history.replaceState(null,"",location.pathname+location.search);return true}
function showReconnect(code,message="The server could not be reached."){resetInteraction();$("landing").hidden=false;$("lobby").hidden=true;$("table").hidden=true;$("createForm").hidden=true;$("joinForm").hidden=true;$("reconnectRoom").textContent=code;$("reconnectPanel").hidden=false;$("landingError").textContent=`${message} Try reconnecting; your saved seat has been kept.`;resetConnection()}
function acceptView(next,expectedRoom,expectedToken,generation){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken||next?.room!==expectedRoom)return false;if(view&&(!Number.isFinite(next.revision)||next.revision<=view.revision))return false;if(actionDialog&&(actionDialog.kind==="resource"?actionDialog.fingerprint!==resourceChoiceKey(next,actionDialog.type):(actionDialog.revision!==next.revision||actionDialog.seat!==next.seat))){closeDialog();selectedType=null;selectedSource=null;toast("Game changed — choose the action again")}const previous=view;view=next;render();processGameEvents(previous,next);return true}
function enter(result){sessionGeneration++;clearInterval(poll);refreshInFlight=null;resetInteraction();token=result.token||token;view=result.view||result;room=view.room;$("reconnectPanel").hidden=true;$("landingError").textContent="";resetConnection();save();render();poll=setInterval(()=>void refresh(),1200)}
async function refresh(){if(!room||!token)return;if(refreshInFlight)return refreshInFlight;let expectedRoom=room,expectedToken=token,generation=sessionGeneration,task=(async()=>{try{let next=await api(`/rooms/${expectedRoom}`,{},expectedToken);if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return;resetConnection();acceptView(next,expectedRoom,expectedToken,generation)}catch(error){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return;if(error.status===403||error.status===404)return terminalSession(error,expectedRoom,expectedToken,generation);connectionFailures++;if(connectionFailures>=2)setConnection("Connection lost — reconnecting…");console.warn(error)}})();refreshInFlight=task;try{return await task}finally{if(refreshInFlight===task)refreshInFlight=null}}
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>{if(!$("reconnectPanel").hidden)abandonReconnect();selectLandingTab(b.dataset.tab)});
function setScenarioStatus(message,retry=false){let status=$("scenarioStatus"),button=$("retryScenarios");status.textContent=message;if(button){button.hidden=!retry;status.append(button)}}
function parseScenarioCapabilities(result){let items=(result.scenarios||[]).filter(item=>typeof item?.id==="string"&&typeof item?.title==="string"&&Array.isArray(item.players)).map(item=>({id:item.id,title:item.title,players:item.players.filter(n=>n===3||n===4),target_score:Number.isInteger(item.target_score)?item.target_score:null})).filter(item=>item.players.length);if(!items.length)throw Error("No playable maps were advertised");let citiesKnights=Array.isArray(result.expansions)?result.expansions.includes("cities_knights"):items.some(item=>item.id==="base");return{items,citiesKnights}}
function scenariosForMode(mode,catalog=scenarioCatalog){return catalog.filter(item=>mode==="cities_knights"?item.id==="base":item.id!=="base")}
function updatePlayerChoices(){let scenario=scenarioCatalog.find(item=>item.id===$("scenario").value),players=scenario?.players||[],current=+$("playerCount").value;$("playerCount").innerHTML=players.map(n=>`<option value="${n}">${n}</option>`).join("");if(players.includes(current))$("playerCount").value=String(current);$("playerCount").disabled=!scenarioCapabilitiesReady||!players.length;$("createRoomBtn").disabled=!scenarioCapabilitiesReady||!players.length;$("createRoomBtn").textContent="Open the room";const supported=Number.isInteger(scenario?.target_score),ck=$("expansionMode").value!=="seafarers";$("createTargetSetting").hidden=!supported;$("createTargetScore").disabled=!supported;if(supported)$("createTargetScore").value=String(scenario.target_score+(ck?(scenario.id==="base"?3:2):0))}
function updateScenarioChoices(){let mode=$("expansionMode").value,current=$("scenario").value,options=scenariosForMode(mode);$("scenario").innerHTML=options.map(item=>`<option value="${esc(item.id)}">${esc(item.title)}</option>`).join("");if(options.some(item=>item.id===current))$("scenario").value=current;$("scenario").disabled=!scenarioCapabilitiesReady||!options.length;updatePlayerChoices()}
function updateExpansionChoices(){let current=$("expansionMode").value,modes=[["seafarers","Seafarers"],...(supportsCitiesKnights?[["cities_knights","Cities & Knights"],["combined","Seafarers + Cities & Knights"]]:[])];$("expansionMode").innerHTML=modes.map(([id,title])=>`<option value="${id}">${title}</option>`).join("");$("expansionMode").value=modes.some(([id])=>id===current)?current:"seafarers";$("expansionMode").disabled=!scenarioCapabilitiesReady;updateScenarioChoices()}
async function loadScenarioCapabilities(){scenarioCapabilitiesReady=false;$("createRoomBtn").disabled=true;$("createRoomBtn").textContent="Checking available maps…";$("expansionMode").disabled=$("scenario").disabled=$("playerCount").disabled=true;setScenarioStatus("Checking this server’s available maps…");try{let parsed=parseScenarioCapabilities(await api("/scenarios",{},null));scenarioCatalog=parsed.items;supportsCitiesKnights=parsed.citiesKnights;scenarioCapabilitiesReady=true;setScenarioStatus(supportsCitiesKnights?"":"This server currently offers Seafarers games.");updateExpansionChoices()}catch(error){scenarioCatalog=fallbackScenarios;supportsCitiesKnights=false;scenarioCapabilitiesReady=true;setScenarioStatus("Could not confirm the server’s maps. Showing the standard Seafarers maps.",true);updateExpansionChoices()}}
$("expansionMode").onchange=updateScenarioChoices;$("scenario").onchange=updatePlayerChoices;$("retryScenarios").onclick=loadScenarioCapabilities;void loadScenarioCapabilities();
$("createForm").onsubmit=async e=>{e.preventDefault();let mode=$("expansionMode").value;try{enter(await api("/rooms",{method:"POST",body:JSON.stringify({name:$("createName").value,scenario_id:$("scenario").value,player_count:+$("playerCount").value,...(!$("createTargetScore").disabled?{target_score:Number($("createTargetScore").value)}:{}),expansions:mode==="seafarers"?[]:["cities_knights"]})},null))}catch(x){$("landingError").textContent=x.message}};
$("lobbyTargetForm").onsubmit=async e=>{e.preventDefault();if(await post("configure",{target_score:Number($("lobbyTargetScore").value)}))toast("Victory target updated")};
$("joinForm").onsubmit=async e=>{e.preventDefault();let joiningRoom=$("joinCode").value.trim().toUpperCase();try{enter(await api(`/rooms/${joiningRoom}/join`,{method:"POST",body:JSON.stringify({name:$("joinName").value})},null))}catch(x){$("landingError").textContent=x.message}};
$("copyLink").onclick=async()=>{if(await copyText($("shareUrl").value))toast("Join link copied");else{$("shareUrl").focus();$("shareUrl").select();toast("Link selected — press Ctrl+C")}};
async function post(command,data={},onError=null){if(!room||!token||!view)return false;let expectedRoom=room,expectedToken=token,generation=sessionGeneration,revision=view.revision;try{let next=await api(`/rooms/${expectedRoom}/${command}`,{method:"POST",body:JSON.stringify({revision,...data})},expectedToken);if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return false;resetConnection();acceptView(next,expectedRoom,expectedToken,generation);return true}catch(e){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return false;if(e.status===404||(e.status===403&&/token|seat/i.test(e.message))){terminalSession(e,expectedRoom,expectedToken,generation);return false}onError?.(e);toast(e.message);await refresh();return false}}
$("readyBtn").onclick=()=>post("configure",{ready:!view.seats[view.seat].ready});$("fillBots").onclick=()=>post(view.seats.some(s=>s.bot)?"remove-bots":"fill-bots");$("startBtn").onclick=()=>post("start");
$("botToggle").onclick=()=>post("bots",{command:view.bots_paused?"resume":"pause"});$("botStep").onclick=async()=>{if(!view?.bots_paused&&!await post("bots",{command:"pause"}))return;await post("bots",{command:"step"})};
$("report").onclick=async()=>{try{let report=await api(`/rooms/${room}/report`),text=JSON.stringify(report,null,2);if(await copyText(text))toast("Sanitized report copied");else{let a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type:"application/json"}));a.download=`seafarers-${room}-report.json`;a.click();URL.revokeObjectURL(a.href);toast("Sanitized report downloaded")}}catch(e){toast(e.message)}};
async function copyText(text){try{if(navigator.clipboard&&isSecureContext){await navigator.clipboard.writeText(text);return true}}catch{}let area=document.createElement("textarea");area.value=text;area.style.position="fixed";area.style.opacity="0";document.body.append(area);area.select();let ok=false;try{ok=document.execCommand("copy")}catch{}area.remove();return ok}
function expansionNames(){let values=view?.expansions||["seafarers"];return values.map(x=>x==="cities_knights"?"Cities & Knights":"Seafarers")}
function render(){if(!view)return;$("landing").hidden=true;$("lobby").hidden=view.started;$("table").hidden=!view.started;$("roomBadge").textContent=`Room ${view.room}`;$("brandExpansion").textContent=expansionNames().join(" + ").toUpperCase()||"CATAN";if(!view.started)renderLobby();else renderGame()}
function renderLobby(){const target=view.target_score;$("lobbyTargetInfo").textContent=target?`First to ${target} VP on their turn wins.`:"";$("lobbyTargetForm").hidden=!view.is_host||!Number.isInteger(target);if(document.activeElement!==$("lobbyTargetScore"))$("lobbyTargetScore").value=String(target||"");$("lobbyTitle").textContent=view.scenario.title;$("lobbyExpansions").textContent=expansionNames().join(" + ")||"Base game";$("shareUrl").value=`${location.origin}/#${view.room}`;$("seats").innerHTML=view.seats.map(s=>`<div class="seat" style="--seat-color:${colors[s.seat]}"><i class="pawn"></i><div><strong>${esc(s.name||"Open seat")}</strong><small>${s.bot?"Bot player":s.name?(s.ready?"Ready to play":"Getting ready"):"Waiting for a player"}</small></div></div>`).join("");let me=view.seats[view.seat];$("readyBtn").textContent=me.ready?"Ready ✓":"I’m ready";$("fillBots").hidden=!view.is_host;$("fillBots").textContent=view.seats.some(s=>s.bot)?"Open bot seats":"Fill open seats with bots";$("startBtn").hidden=!view.is_host;$("startBtn").disabled=view.seats.some(s=>!s.name||(!s.bot&&!s.ready))}
function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function improvementSummary(values){return Object.entries(values||{}).map(([track,level])=>`${pretty(track)} ${level}`).join(" · ")}
function cardName(card){return pretty(typeof card==="string"?card:card?.name||card?.card||"Progress card")}
function playerCard(p,g,own=false){
  const ck=hasCitiesKnights(),name=view.seats[p.id]?.name||p.name||`Player ${p.id+1}`,current=g.current_player===p.id;
  return `<div ${own?'id="yourPlayer"':""} class="player ${own?"your-player":""} ${current?"current":""}" data-player="${p.id}" style="--seat-color:${colors[p.id]}"><div class="player-line"><span class="seat-avatar" aria-hidden="true">${esc(name[0]?.toUpperCase()||"?")}</span><span class="player-name" title="${esc(name)}">${esc(name)}${own?`<small>${p.id===view.seat?"You":"Playing as"}</small>`:""}</span><span class="player-score">${own?(p.score??0):(p.visible_score??0)} <small>VP${own?" · private":""}</small></span></div><div class="player-cards"><span class="card-back" aria-hidden="true"></span><small>${p.public_hand_count??0} cards${ck?` · ${p.progress_count??0} progress`:p.development_count!=null?` · ${p.development_count} development`:""}${!ck?` · ${p.played_knights??0} played knights`:""}${ck&&p.defender_points?` · ${p.defender_points} defender VP`:""}${ck&&p.walls?` · ${p.walls} wall${p.walls===1?"":"s"}`:""}</small></div>${p.has_longest_route||p.has_largest_army?`<div class="player-awards">${p.has_longest_route?"<span>Longest Road · +2 VP</span>":""}${p.has_largest_army?"<span>Largest Army · +2 VP</span>":""}</div>`:""}${ck&&p.improvements?`<div class="improvement-summary">${improvementSummary(p.improvements)}</div>`:""}</div>`;
}
// Small vector symbols keep the hand readable without raster assets or animation.
const materialSymbols={
 BRICK:'<path d="M7 21 29 14 43 23 21 31Z" fill="#ce795a"/><path d="M7 21v12l14 9V31Z" fill="#9b4b39"/><path d="m21 31 22-8v12l-22 7Z" fill="#b85d43"/><path d="m18 18 14 9M13 25v11m20-9v11" fill="none" stroke="#f0af80" stroke-width="2"/>',
 LUMBER:'<path d="M9 32 29 12l12 11-20 20Z" fill="#725336"/><ellipse cx="15" cy="37" rx="9" ry="7" transform="rotate(40 15 37)" fill="#d7ae6d"/><ellipse cx="15" cy="37" rx="5" ry="3.5" transform="rotate(40 15 37)" fill="none" stroke="#91683e" stroke-width="2"/><path d="m22 28 12-12m-8 17 12-12" stroke="#aa8150" stroke-width="2"/>',
 WOOL:'<path d="M17 36h4v8h-4zm15-1h4v9h-4z" fill="#56605a"/><path d="M12 31c-10-6-2-16 4-14-1-10 13-11 17-4 12-3 19 9 11 16 1 11-13 14-19 10-7 5-17-1-13-8Z" fill="#fff8e5" stroke="#d6d6ba" stroke-width="2"/><path d="M36 21c12-7 17 5 7 13l-7-2Z" fill="#53665c"/><circle cx="43" cy="24" r="1.5" fill="#fff"/>',
 GRAIN:'<path d="M25 45V8m0 27L12 24m13 5L38 18m-13 5L15 13" fill="none" stroke="#967331" stroke-width="2.5"/><g fill="#eac366" stroke="#b58c37"><ellipse cx="18" cy="29" rx="4" ry="8" transform="rotate(-43 18 29)"/><ellipse cx="32" cy="23" rx="4" ry="8" transform="rotate(43 32 23)"/><ellipse cx="18" cy="17" rx="4" ry="7" transform="rotate(-43 18 17)"/><ellipse cx="29" cy="12" rx="4" ry="7" transform="rotate(25 29 12)"/></g>',
 ORE:'<path d="m6 36 10-21 16-5 14 24-14 10Z" fill="#728b99"/><path d="m16 15 7 15L6 36Zm7 15 9-20 14 24Z" fill="#a9bdc3"/><path d="m23 30 9 14 14-10Z" fill="#506976"/>',
 CLOTH:'<path d="M10 12h27l6 29H16Z" fill="#819cbd"/><path d="M10 12v28l6 1-3-22h28l-4-7Z" fill="#bdcde0"/><path d="m20 21 4 18m7-18 4 18M17 28h24m-23 7h24" stroke="#567497" stroke-width="2"/>',
 PAPER:'<path d="M12 9h25v33H12Z" fill="#e8ead2" stroke="#7c9d72" stroke-width="2"/><path d="M17 15h16m-16 6h16m-16 6h16m-16 6h11" stroke="#8ca57b" stroke-width="2"/><path d="m31 9 6 6h-6Z" fill="#b4c6a1"/>',
 COIN:'<ellipse cx="25" cy="32" rx="16" ry="10" fill="#b58a38"/><ellipse cx="25" cy="27" rx="16" ry="10" fill="#f1cb6b" stroke="#bc933b" stroke-width="2"/><ellipse cx="25" cy="22" rx="16" ry="10" fill="#f1cb6b" stroke="#bc933b" stroke-width="2"/><path d="m25 16 5 6-5 6-5-6Z" fill="#b58a38"/>'
};
function materialCard(kind,count,commodity=false){return `<div class="resource material-${kind.toLowerCase()}${commodity?` commodity commodity-${kind.toLowerCase()}`:""}${count?"":" empty"}" data-resource="${kind}" aria-label="${pretty(kind)}: ${count}"><b class="resource-count-badge">${count}</b><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[kind]||""}</svg><span>${pretty(kind)}</span></div>`}
const developmentArt={
  KNIGHT:{color:"#647e91",art:'<circle cx="40" cy="30" r="27" fill="#d6e2e5"/><path d="M20 19 40 10 60 19v17c-2 11-12 18-20 22-8-4-18-11-20-22Z" fill="#47736d" stroke="#e6c783" stroke-width="3"/><path d="M29 31V22c0-14 23-14 23 0v9l-7 7H30Z" fill="#e3e8df"/><path d="m34 15 11 2 7 7H35Z" fill="#8cabb3"/><path d="M33 25h19v6H33Z" fill="#254953"/><path d="M38 25v6m7-6v6" stroke="#cedbd7" stroke-width="2"/><path d="m31 39-6 11h29l-8-12" fill="#bac9c9"/>'},
  ROAD_BUILDING:{color:"#b98050",art:'<circle cx="40" cy="30" r="27" fill="#e2e9cc"/><path d="M8 40 31 22l17 5L72 10" fill="none" stroke="#c08a51" stroke-width="14"/><path d="M8 40 31 22l17 5L72 10" fill="none" stroke="#f7d996" stroke-width="8"/><path d="m19 33 5 5m9-14-1 7m15-5 3 7m9-15 4 6" stroke="#a77a47" stroke-width="2"/><path d="m13 19 9-8 9 8v12H13Z" fill="#ab5942"/><path d="m10 20 12-11 12 11" fill="none" stroke="#794738" stroke-width="3"/><path d="M20 23h5v8" fill="#efcb8a"/><path d="m52 47 8-15 8 15Z" fill="#577f56"/><path d="M60 44v10" stroke="#805a3f" stroke-width="3"/>'},
  YEAR_OF_PLENTY:{color:"#9b9b48",art:'<circle cx="40" cy="30" r="27" fill="#f2e6b7"/><path d="m22 34 4 21h29l5-21Z" fill="#b87e45"/><path d="M24 41h34m-32 7h29m-21-13 2 19m11-19-1 19" stroke="#e8ba6a" stroke-width="2"/><path d="M31 35V11m-5 9 5 5 6-7m-12-5 6 5 6-8m-11 17 5 5 7-6" fill="none" stroke="#cba349" stroke-width="3" stroke-linecap="round"/><path d="M42 35c-7-9-1-16 6-11 7-5 15 3 7 11Z" fill="#b75d43"/><path d="m48 24 2-8 6 2" fill="none" stroke="#628252" stroke-width="3"/>'},
  MONOPOLY:{color:"#877393",art:'<circle cx="40" cy="30" r="27" fill="#e7ddeb"/><path d="m17 25 23-15 23 15Z" fill="#887b94"/><path d="M20 27h40v5H20Zm0 22h40v5H20Z" fill="#b6a9bc"/><path d="M25 32v17m15-17v17m15-17v17" stroke="#8c8196" stroke-width="6"/><ellipse cx="20" cy="49" rx="10" ry="5" fill="#b88e39"/><ellipse cx="20" cy="44" rx="10" ry="5" fill="#ecc46a" stroke="#b88e39"/><ellipse cx="60" cy="51" rx="10" ry="5" fill="#b88e39"/><ellipse cx="60" cy="46" rx="10" ry="5" fill="#ecc46a" stroke="#b88e39"/>'},
  VICTORY_POINT:{color:"#bd9343",art:'<circle cx="40" cy="30" r="27" fill="#f4e7bd"/><path d="m21 44-6-9 1-11m43 20 6-9-1-11" fill="none" stroke="#719067" stroke-width="3"/><path d="m15 35-6-3 2 8 8 1m-3-17-5-4-1 8 6 2m49 5 6-3-2 8-8 1m3-17 5-4 1 8-6 2" fill="#8da477"/><path d="m22 22 9 7 9-15 9 15 9-7-5 23H27Z" fill="#d9ad4d" stroke="#ad8136" stroke-width="2"/><path d="M28 40h24v8H28Z" fill="#f1d587"/><path d="m40 28 4 5-4 5-4-5Z" fill="#b26749"/>'}
};
function heldCard(card,note=""){
  const art=developmentArt[card],name=cardName(card);
  return `<span class="held-card${art?" illustrated-card":""}"${art?` style="--development-accent:${art.color}"`:""} title="${esc(name+(note?` · ${note}`:""))}">${art?`<svg viewBox="0 0 80 64" aria-hidden="true">${art.art}</svg>`:""}<span class="held-card-name">${esc(name)}</span>${note?`<small>${note}</small>`:""}</span>`;
}
function renderCKStatus(g){let box=$("ckStatus"),barbarian=g.barbarian;if(!barbarian){box.innerHTML="";return}let start=barbarian.start_distance||7,distance=barbarian.distance??start,decks=g.progress_decks||{},merchant=g.merchant;box.innerHTML=`<div class="event-line"><b>${g.event_die?`Event: ${pretty(g.event_die)}`:"Event die"}</b><span>Barbarians ${distance}/${start}</span></div><div class="barbarian-track" aria-label="Barbarian fleet ${distance} spaces away">${Array.from({length:start},(_,i)=>`<i class="${i>=distance?"advanced":""}"></i>`).join("")}</div>${Object.keys(decks).length?`<div class="progress-decks">${Object.entries(decks).map(([track,n])=>`<span class="track-${track.toLowerCase()}">${pretty(track)} ${n}</span>`).join("")}</div>`:""}${merchant?`<small>Merchant: ${esc(view.seats[merchant.owner]?.name||`Player ${merchant.owner+1}`)} · ${pretty(merchant.resource)}</small>`:""}`}
function renderTableMode(){let t=view.test||{},shown=!!(t.enabled||view.bots_paused),state=t.editing?"Host editing · play paused":view.bots_paused?"Bots paused":"Bots running";$("tableMode").hidden=!shown;$("tableMode").textContent=t.enabled?`Test mode · ${state}`:state;$("gameHeader").classList.toggle("has-table-mode",shown)}
function renderTradePreferences(){
  const seat=view?.seats?.[view.seat],available=seat&&!seat.bot&&typeof seat.auto_decline_trades==="boolean";
  $("tradePreferences").hidden=!available;
  if(available)$("autoDeclineTrades").checked=seat.auto_decline_trades;
}
$("autoDeclineTrades").onchange=async()=>{const input=$("autoDeclineTrades"),enabled=input.checked;input.disabled=true;try{await post("preferences",{auto_decline_trades:enabled})}finally{input.disabled=false;renderTradePreferences()}};
function renderGame(){$("tableMap").textContent=view.game?.scenario?.title||view.scenario?.title||"CATAN";renderPresentationSettings();$("winTarget").textContent=`Victory target: ${view.game?.scenario?.target_score||view.target_score} VP`;renderTradePreferences();renderTableMode();renderTestPanel();let g=view.game||{},players=g.players||[],ck=hasCitiesKnights();
  let youId=g.you?.id??view.seat;
  $("players").innerHTML=players.slice().sort((a,b)=>(a.id-youId+players.length)%players.length-(b.id-youId+players.length)%players.length).map(p=>playerCard(p,g,p.id===youId)).join("");
  $("turnText").textContent=g.winner!=null?`${view.seats[g.winner]?.name} wins!`:g.phase?.replaceAll("_"," ")||"In progress";$("dice").textContent=g.last_roll?`🎲 ${Array.isArray(g.last_roll)?g.last_roll.join(" + "):g.last_roll}`:"";
  let resources=g.you?.resources||{},commodities=g.you?.commodities||{},ready=g.you?.development_cards||[],fresh=g.you?.new_development_cards||[],progress=g.you?.progress_cards||[];
  let freshVP=fresh.filter(c=>c==="VICTORY_POINT"),freshLater=fresh.filter(c=>c!=="VICTORY_POINT");
  const total=Object.values(resources).reduce((sum,n)=>sum+n,0)+(ck?Object.values(commodities).reduce((sum,n)=>sum+n,0)+progress.length:ready.length+fresh.length);
  $("hand").innerHTML=`<div class="hand-resources"><div class="hand-heading"><strong>Your hand</strong><small>${total} card${total===1?"":"s"}</small></div><div class="resources" tabindex="0" aria-label="Resource cards">${Object.entries(resources).map(([k,n])=>materialCard(k,n)).join("")}${ck?Object.entries(commodities).map(([k,n])=>materialCard(k,n,true)).join(""):""}</div></div><div class="hand-extras">${ck&&g.you?.improvements?`<div class="city-improvements"><b>City improvements</b>${Object.entries(g.you.improvements).map(([track,level])=>`<span class="track-${track.toLowerCase()}">${pretty(track)} <b>${level}</b></span>`).join("")}</div>`:""}${ck&&progress.length?`<div class="progress-hand"><b>Progress cards</b>${progress.map(c=>heldCard(c)).join("")}</div>`:!ck&&(ready.length||fresh.length)?`<div class="development-hand"><b>Development cards</b>${ready.map(c=>heldCard(c,c==="VICTORY_POINT"?"Counted in your score":"Ready")).join("")}${freshVP.map(c=>heldCard(c,"Already counted")).join("")}${freshLater.map(c=>heldCard(c,"Next turn")).join("")}</div>`:""}</div>`;
  if(ck)renderCKStatus(g);else $("ckStatus").innerHTML="";$("status").textContent=view.test?.editing?(view.is_host?"Editing position · choose a tool and click the board":"Host is editing · play paused"):selectedSource?"Now choose the glowing destination":statusText(g);renderGameLog(g);$("botToggle").hidden=$("botStep").hidden=!view.is_host;$("botToggle").textContent=view.bots_paused?"Resume bots":"Pause bots";renderBoard(g);renderActions(g);renderTradeOffer(g);renderRollStats(g);renderTestFeedback();renderGameSummary(g)}
let popupQueue=[],popupTimer=null,botCueTimer=null,activeBotFocus=null,popupsEnabled=true;
try{popupsEnabled=localStorage.getItem("catan:event-popups")!=="off"}catch{}
function resetPresentation(){
  clearMapPreview();
  clearTimeout(popupTimer);clearTimeout(botCueTimer);popupTimer=botCueTimer=null;popupQueue=[];activeBotFocus=null;
  $("eventNotice").hidden=$("botActionCaption").hidden=$("botActionHighlight").hidden=true;
}
function renderPresentationSettings(){
  $("eventPopups").checked=popupsEnabled;
  $("botAnimationSetting").hidden=typeof view.bot_animation!=="boolean";
  $("botAnimation").checked=!!view.bot_animation;$("botAnimation").disabled=!view.is_host;
  $("botAnimationHelp").textContent=view.bot_animation?"Bots act every 1.8 seconds, with a caption and board highlight. The host controls the pace.":"Enable paced actions and board highlights for everyone. The host controls the pace.";
}
$("eventPopups").onchange=()=>{popupsEnabled=$("eventPopups").checked;try{localStorage.setItem("catan:event-popups",popupsEnabled?"on":"off")}catch{}if(!popupsEnabled){popupQueue=[];dismissEventNotice()}};
$("botAnimation").onchange=async()=>{const input=$("botAnimation");input.disabled=true;try{await post("bots",{command:"animation",enabled:input.checked})}finally{renderPresentationSettings()}};
function eventNotifications(events,seats){
  const name=id=>seats[id]?.name||`Player ${id+1}`,items=[];
  for(const event of events){
    for(const award of ["Longest Road","Largest Army"]){
      const changes=(event.vp_changes||[]).flatMap(c=>c.sources.filter(s=>s.source===award).map(s=>({player:c.player,delta:s.delta})));
      const gain=changes.find(c=>c.delta>0),loss=changes.find(c=>c.delta<0);
      if(gain)items.push({title:`${name(gain.player)} gains ${award}`,body:`+2 VP${loss?` · taken from ${name(loss.player)}`:""}`,icon:"🏆"});
      else if(loss)items.push({title:`${name(loss.player)} loses ${award}`,body:"−2 VP · the award is unclaimed",icon:"🏆"});
    }
    if(["play_development","play_progress"].includes(event.cue?.type))items.push({title:`${name(event.player)} plays ${pretty(event.cue.card)}`,body:event.details?.length?event.details.slice(0,2).join(" "):event.cue.type==="play_progress"?"Cities & Knights progress card":"Development card",icon:"📜",card:event.cue.card});
  }
  return items;
}
function showNextEventNotice(){
  clearTimeout(popupTimer);popupTimer=null;
  const item=popupQueue.shift();if(!item||!popupsEnabled){$("eventNotice").hidden=true;return}
  const art=developmentArt[item.card];
  $("eventNoticeContent").innerHTML=`<span class="notice-icon" aria-hidden="true">${art?`<svg viewBox="0 0 80 64">${art.art}</svg>`:item.icon}</span><div><strong>${esc(item.title)}</strong><small>${esc(item.body)}</small></div>`;
  $("eventNotice").hidden=false;
  popupTimer=setTimeout(showNextEventNotice,3200);
}
function dismissEventNotice(){clearTimeout(popupTimer);popupTimer=null;$("eventNotice").hidden=true;if(popupQueue.length)showNextEventNotice()}
$("closeEventNotice").onclick=dismissEventNotice;
function processGameEvents(previous,next){
  if(!previous||previous.room!==next.room)return;
  const events=(next.events||[]).filter(e=>e.revision>previous.revision);
  if(events.some(e=>e.phase==="checkpoint")||next.test?.editing){resetPresentation();return}
  if(popupsEnabled){popupQueue.push(...eventNotifications(events,next.seats||[]));popupQueue=popupQueue.slice(-8);if($("eventNotice").hidden)showNextEventNotice()}
  if(!next.bot_animation){clearTimeout(botCueTimer);activeBotFocus=null;$("botActionCaption").hidden=$("botActionHighlight").hidden=true;return}
  const bot=events.filter(e=>e.bot&&e.summary).at(-1);if(bot)showBotAction(bot,next);
}
function botFocusPoint(cue,layout){
  const target=cue?.targets?.at(-1);if(!target||!layout)return null;
  if(target.kind==="hex"){const p=layout.hexes?.[target.id];return p?{x:p.x,y:p.y,z:12}:null}
  if(target.kind==="vertex"){const p=layout.vertices?.[target.id];return p?{x:p.x,y:p.y,z:22}:null}
  const edge=layout.edges?.[target.id],a=layout.vertices?.[edge?.a],b=layout.vertices?.[edge?.b];
  return a&&b?{x:(a.x+b.x)/2,y:(a.y+b.y)/2,z:20}:null;
}
function showBotAction(event,state){
  clearTimeout(botCueTimer);
  $("botActionCaption").textContent=`${state.seats[event.player]?.name||`Player ${event.player+1}`} · ${event.summary}`;
  $("botActionCaption").hidden=false;activeBotFocus=botFocusPoint(event.cue,state.game?.layout);updateBotFocus();
  const ring=$("botActionHighlight");ring.classList.remove("pulse");void ring.offsetWidth;ring.classList.add("pulse");
  botCueTimer=setTimeout(()=>{activeBotFocus=null;$("botActionCaption").hidden=ring.hidden=true},2600);
}
function updateBotFocus(){
  updateMapPreview();
  const ring=$("botActionHighlight");if(!activeBotFocus||!view?.game){ring.hidden=true;return}
  const rect=$("boardViewport").getBoundingClientRect();let p;
  if(boardMode==="3d")p=CatanBoard3D.project(activeBotFocus,boardCamera(),rect);
  else{const matrix=$("board").getScreenCTM();if(!matrix){ring.hidden=true;return}p={x:matrix.a*activeBotFocus.x+matrix.c*activeBotFocus.y+matrix.e-rect.left,y:matrix.b*activeBotFocus.x+matrix.d*activeBotFocus.y+matrix.f-rect.top}}
  ring.hidden=false;ring.style.left=`${p.x}px`;ring.style.top=`${p.y}px`;
}
function finalStandings(g){
  if(g.winner==null)return [];
  const winner=g.players?.find(p=>p.id===g.winner);if(!winner)return [];
  const others=g.players.filter(p=>p.id!==g.winner).slice().sort((a,b)=>b.score-a.score||a.id-b.id);
  let previousScore=null,place=1;
  return [{...winner,place:1,winner:true},...others.map((p,i)=>{if(i===0||p.score!==previousScore)place=i+2;previousScore=p.score;return {...p,place,winner:false}})];
}
function showGameSummary(g){
  const standings=finalStandings(g);if(!standings.length)return;
  const name=p=>view.seats[p.id]?.name||p.name||`Player ${p.id+1}`,ordinal=n=>["","1st","2nd","3rd","4th"][n]||String(n);
  const winner=standings[0];
  openDialog("Game results",`<div class="summary-winner"><span aria-hidden="true">🏆</span><p><strong>${esc(name(winner))} wins!</strong><small>${esc(g.scenario?.title||view.scenario?.title||"CATAN")} · ${winner.score} VP · target ${g.scenario?.target_score||view.target_score||"—"} VP</small></p></div><ol class="game-standings" aria-label="Final standings">${standings.map(p=>`<li class="${p.winner?"summary-first":""}"><strong class="summary-place">${ordinal(p.place)}</strong><div class="summary-player"><strong>${esc(name(p))}${p.id===view.seat?' <small>(you)</small>':""}</strong><small>${p.winner?"Winner":standings.filter(other=>!other.winner&&other.place===p.place).length>1?"Tied on points":view.seats[p.id]?.bot?"Bot":"Player"}</small>${p.has_longest_route||p.has_largest_army?`<span class="summary-awards">${[p.has_longest_route?"Longest Road":"",p.has_largest_army?"Largest Army":""].filter(Boolean).join(" · ")}</span>`:""}</div><strong class="summary-score">${p.score}<small>VP</small></strong></li>`).join("")}</ol><p class="summary-note">Final scores include victory-point cards. The winner takes first place; remaining places are ranked by VP, with equal scores sharing a place.</p><button id="summaryBack" class="primary">Back to board</button>`);
  $("dialogBody").className="game-summary";
  $("summaryBack").onclick=closeDialog;
}
function renderGameSummary(g){
  if(g.winner==null||view.test?.editing){shownResultKey=null;if(!$("dialog").hidden&&$("dialogBody").className==="game-summary")closeDialog();return}
  const key=JSON.stringify([room,g.winner,g.turn,(g.players||[]).map(p=>[p.id,p.score])]);
  if(key!==shownResultKey){shownResultKey=key;showGameSummary(g)}
}
function renderTradeOffer(g){
  let panel=$("tradeOffer"),trade=g.pending_trade;
  panel.hidden=!trade||g.phase!=="trade_response"||!!view.test?.editing;
  if(panel.hidden){panel.innerHTML="";return}
  let name=id=>view.seats[id]?.name||`Player ${id+1}`,you=g.you?.id,sender=you===trade.from,all=trade.to==="all";
  let recipient=all?!sender:you===trade.to,pending=recipient&&(g.legal_actions||[]).some(a=>a.type==="reject_trade"&&a.id===trade.id);
  let terms=recipient?[["You give",trade.receive],["You receive",trade.give]]:sender?[["You give",trade.give],["You receive",trade.receive]]:[[`${name(trade.from)} gives`,trade.give],[`${name(trade.to)} gives`,trade.receive]];
  let canAccept=(g.legal_actions||[]).some(a=>a.type==="accept_trade"&&a.id===trade.id);
  let waiting=all?(g.acting_players||[]).map(name).join(", "):name(trade.to);
  let note=pending?(canAccept?"Accept or decline below.":"You don’t have the requested cards. You can decline below."):`${recipient?"You declined. ":""}Waiting for ${waiting} to respond.${sender?" You can cancel your offer below.":""}`;
  panel.innerHTML=`<strong>Trade offer</strong><p class="trade-partners">${esc(name(trade.from))} → ${all?"Everyone":esc(name(trade.to))}</p><div class="trade-terms">${terms.map(([label,cards])=>`<div><span>${esc(label)}</span><b>${esc(bundle(cards))}</b></div>`).join("")}</div><p class="trade-response-note">${esc(note)}${all?" First acceptance completes the trade.":""}</p>`;
}
function rollDistribution(g){
  let counts=Array(11).fill(0),complete=!!g.roll_stats?.counts;
  if(complete)counts=counts.map((_,i)=>Number(g.roll_stats.counts[i+2])||0);
  // Older running servers expose only their latest 100 log entries. Recompute
  // this window, rather than double-counting polls or checkpoint restores.
  else for(let entry of g.log||[]){let match=typeof entry==="string"&&entry.match(/^Player \d+ rolled (\d+)(?: \/ [A-Za-z]+)?\.$/);if(match&&+match[1]>=2&&+match[1]<=12)counts[+match[1]-2]++}
  return{counts,total:counts.reduce((a,b)=>a+b,0),complete};
}
function renderRollStats(g){
  let {counts,total,complete}=rollDistribution(g),max=Math.max(1,...counts),panel=$("rollStats");
  panel.innerHTML=`<strong>Roll distribution</strong><p class="roll-summary">${total} ${complete?"total":"recent"} roll${total===1?"":"s"}</p><div class="roll-chart" role="img" aria-label="${esc(counts.map((n,i)=>`${i+2}: ${n} rolls`).join(', '))}">${counts.map((n,i)=>`<div class="roll-column" title="${i+2}: ${n} rolls (${total?(100*n/total).toFixed(1):'0'}%)"><span class="roll-count">${n}</span><div class="roll-bar-space"><i style="height:${100*n/max}%"></i></div><span class="roll-number">${i+2}</span></div>`).join("")}</div><p class="roll-help">${total?"":"No rolls yet. "}${complete?"Includes chosen dice.":"From the available game log."}</p><button id="rollDetails">Counts & percentages</button>`;
  $("rollDetails").onclick=()=>showRollDetails(view.game);
  if(!$("dialog").hidden&&$("dialogTitle").textContent==="Roll distribution")showRollDetails(g);
}
function showRollDetails(g){
  let {counts,total,complete}=rollDistribution(g);
  openDialog("Roll distribution",`<p>${total} ${complete?"total":"recent"} roll${total===1?"":"s"}. ${complete?"Includes chosen dice.":"Only rolls in the available game log are included; older rolls may be missing."}</p><table class="roll-table"><thead><tr><th scope="col">Total</th><th scope="col">Count</th><th scope="col">Actual</th><th scope="col">Expected</th></tr></thead><tbody>${counts.map((n,i)=>`<tr><th scope="row">${i+2}</th><td>${n}</td><td>${total?(100*n/total).toFixed(1)+'%':'—'}</td><td>${(100*(6-Math.abs(7-(i+2)))/36).toFixed(1)}%</td></tr>`).join("")}</tbody></table><p class="roll-help">Expected percentages assume two fair six-sided dice. Small samples can vary widely.</p>`);
}
function publicLogText(text){return String(text).replace(/\bPlayer (\d+)\b/g,(_,n)=>view.seats[+n-1]?.name||`Player ${n}`).replace(/\bPlayers (\d+) and (\d+)\b/g,(_,a,b)=>`${view.seats[+a-1]?.name||`Player ${a}`} and ${view.seats[+b-1]?.name||`Player ${b}`}`)}
function gameplayEntries(g){
  if(view.event_log_version)return (view.events||[]).filter(e=>e.summary);
  // These legacy streams have no shared timestamp. Keep game history in its
  // original order and show room controls separately instead of splicing them.
  return (g.log||[]).map(text=>{let match=String(text).match(/^Player (\d+)\b/),player=match?+match[1]-1:null;
    let category=/rolled/.test(text)?"roll":/trad/.test(text)?"trade":/placed|built|settled/.test(text)?"build":/card|played|revealed/.test(text)?"card":"choice";
    return{summary:text,player,bot:player!=null&&!!view.seats[player]?.bot,category,details:[]};
  });
}
function vpChangesHTML(changes){
  const signed=n=>n>0?`+${n}`:String(n);
  return changes?.length?`<div class="vp-changes">${changes.map(change=>`<p class="vp-change ${change.delta<0?"vp-loss":"vp-gain"}"><strong>${esc(view.seats[change.player]?.name||`Player ${change.player+1}`)}: ${signed(change.delta)} VP</strong><span>${esc(change.sources.map(s=>`${s.source} (${signed(s.delta)})`).join(" · "))}</span><small>${change.before} → ${change.after} VP · excluding cards</small></p>`).join("")}</div>`:"";
}
// Preview compact public deltas; the live game and saved state stay untouched.
let visibleLogEntries=[],activeMapPreview=null,mapPreviewPinned=false;
function mapPreviewChanges(event){
  if(event.map_changes?.length)return event.map_changes;
  return (event.cue?.targets||[]).map(t=>({...t,entity:"location",locationOnly:true}));
}
function mapChangeLabel(change,value){
  if(value==null)return "Empty";
  if(change.entity==="tile")return `${pretty(value.terrain||"unknown")}${value.number?` ${value.number}`:""}`;
  const owner=value.owner==null?"":`${view.seats[value.owner]?.name||`Player ${value.owner+1}`} · `;
  return owner+[pretty(value.kind||change.entity),value.level?pretty(value.level):"",value.active===true?"active":value.active===false?"inactive":"",value.track?pretty(value.track):""].filter(Boolean).join(" ");
}
function clearMapPreview(){
  activeMapPreview=null;mapPreviewPinned=false;
  $("mapPreviewOverlay").hidden=$("mapPreviewCaption").hidden=true;
  $("mapPreviewOverlay").innerHTML="";
}
function showMapPreview(event,pin=false){
  const changes=mapPreviewChanges(event);if(!changes.length){if(!mapPreviewPinned)clearMapPreview();return;}
  activeMapPreview=event;mapPreviewPinned=pin;
  const actor=event.player==null?"Table":view.seats[event.player]?.name||`Player ${event.player+1}`;
  $("mapPreviewContent").innerHTML=`<strong>${esc(actor)} · ${esc(publicLogText(event.summary))}</strong><small>Event preview on the current board · ${pin?"Pinned · Esc to close":"Click to pin"}</small><ol>${changes.map(c=>`<li>${c.locationOnly?"Recorded action location":`${esc(mapChangeLabel(c,c.before))} <span aria-label="to">→</span> ${esc(mapChangeLabel(c,c.after))}`}</li>`).join("")}</ol>`;
  $("mapPreviewCaption").hidden=false;updateMapPreview();
}
function updateMapPreview(){
  const overlay=$("mapPreviewOverlay");if(!activeMapPreview||!view?.game){overlay.hidden=true;return}
  const layout=view.game.layout,rect=$("boardViewport").getBoundingClientRect(),matrix=boardMode==="2d"?$("board").getScreenCTM():null;
  const project=p=>boardMode==="3d"?CatanBoard3D.project({...p,z:24},boardCamera(),rect):matrix?{x:matrix.a*p.x+matrix.c*p.y+matrix.e-rect.left,y:matrix.b*p.x+matrix.d*p.y+matrix.f-rect.top}:null;
  const shapes=mapPreviewChanges(activeMapPreview).map((change,index)=>{
    const point=botFocusPoint({targets:[change]},layout);if(!point)return "";
    const center=project(point);if(!center)return "";
    const state=change.locationOnly?"location":change.before==null?"added":change.after==null?"removed":"changed";
    let shape=`<circle cx="${center.x}" cy="${center.y}" r="20"/>`;
    if(change.kind==="edge"){
      const edge=layout.edges[change.id],a=project(layout.vertices[edge.a]),b=project(layout.vertices[edge.b]);
      shape=`<path d="M${a.x},${a.y} L${b.x},${b.y}"/>`;
    }else if(change.kind==="hex"){
      const tile=layout.hexes[change.id],points=(tile.vertices||[]).map(v=>project(layout.vertices[v])).filter(Boolean);
      if(points.length)shape=`<polygon points="${points.map(p=>`${p.x},${p.y}`).join(" ")}"/>`;
    }
    return `<g class="map-delta ${state}">${shape}<circle class="delta-index" cx="${center.x}" cy="${center.y-21}" r="10"/><text x="${center.x}" y="${center.y-17}">${index+1}</text></g>`;
  }).join("");
  overlay.setAttribute("viewBox",`0 0 ${rect.width} ${rect.height}`);overlay.innerHTML=shapes;overlay.hidden=!shapes;
}
function renderGameLog(g){
  const playerFilter=$("logPlayer"),selectedPlayer=playerFilter.value||"all";
  const playerOptions='<option value="all">Everyone</option>'+view.seats.map((p,i)=>`<option value="${i}">${esc(p.name||`Player ${i+1}`)}</option>`).join("");
  if(playerFilter.innerHTML!==playerOptions){playerFilter.innerHTML=playerOptions;playerFilter.value=selectedPlayer}
  let filter=$("logFilter").value||"all",entries=gameplayEntries(g).filter(e=>selectedPlayer==="all"||String(e.player)===selectedPlayer).filter(e=>filter==="all"||(filter==="bots"?e.bot:filter==="vp"?e.vp_changes?.length:e.category===filter)).slice(-100).reverse(),lastGroup=null;
  visibleLogEntries=entries;
  const logHTML=entries.map((e,index)=>{let group=e.turn==null?"Recent play":String(e.phase).startsWith("setup")?"Setup":e.phase==="checkpoint"?"Checkpoint":`Turn ${e.turn}`;
    let heading=group!==lastGroup?`<h4 class="log-turn">${esc(group)}</h4>`:"";lastGroup=group;
    let actor=e.player!=null?view.seats[e.player]?.name||`Player ${e.player+1}`:"Table";
    return `${heading}<article class="log-item" data-log-index="${index}"><div class="log-meta"><b>${esc(actor)}</b>${e.bot?'<span class="bot-badge">Bot</span>':""}</div><p>${esc(publicLogText(e.summary))}</p>${mapPreviewChanges(e).length?'<button class="preview-map">Show map change</button>':""}${vpChangesHTML(e.vp_changes)}${e.details?.length?`<ul>${e.details.map(detail=>`<li>${esc(publicLogText(detail))}</li>`).join("")}</ul>`:""}</article>`;
  }).join("")||'<p class="log-help">No matching actions yet.</p>';
  const log=$("log");if(log.innerHTML!==logHTML)log.innerHTML=logHTML;
  if(activeMapPreview&&!gameplayEntries(g).some(e=>e.revision===activeMapPreview.revision&&e.summary===activeMapPreview.summary))clearMapPreview();
  const entryFor=element=>{const article=element.closest?.("[data-log-index]");return article?visibleLogEntries[Number(article.dataset.logIndex)]:null};
  log.onpointerover=e=>{if(e.pointerType==="touch"||mapPreviewPinned)return;const entry=entryFor(e.target);if(entry)showMapPreview(entry)};
  log.onpointerleave=()=>{if(!mapPreviewPinned)clearMapPreview()};
  log.onfocusin=e=>{const entry=entryFor(e.target);if(entry&&!mapPreviewPinned)showMapPreview(entry)};
  log.onfocusout=e=>{if(!mapPreviewPinned&&!log.contains(e.relatedTarget))clearMapPreview()};
  log.onclick=e=>{const entry=entryFor(e.target);if(!entry||!mapPreviewChanges(entry).length)return;showMapPreview(entry,true);if(innerWidth<=1100)setTableSidebar(false)};
  $("logFilter").onchange=playerFilter.onchange=()=>{clearMapPreview();renderGameLog(view.game)};
  $("roomActivity").innerHTML=(view.events||[]).filter(e=>!e.summary).slice(-50).reverse().map(e=>`<div class="log-item">${esc(e.message)}</div>`).join("")||'<p class="log-help">No room activity yet.</p>';
}
function statusText(g){if(g.winner!=null)return `${view.seats[g.winner]?.name} reached ${g.scenario?.target_score||"the target score"}`;let actors=g.acting_players||[g.current_player];if(actors.includes(g.you.id))return phaseHint(g.phase);if(view.bots_paused&&actors.some(x=>view.seats[x]?.bot))return view.is_host?"Bots paused · Resume bots or Step bot to continue":"Bots paused · Waiting for the host to resume";return `Waiting for ${actors.map(x=>view.seats[x]?.name||`Player ${x+1}`).join(", ")}`}
function phaseHint(p){return({setup_settlement:"Choose a glowing corner for your settlement",setup_route:"Choose an adjoining road or ship",roll:"Roll, or play a card before rolling",discard:"Choose cards to discard",move_token:"Move the robber or pirate",steal:"Choose whom to steal from",choose_gold:"Choose resources from the gold field",choose_progress:"Choose a progress-card deck",discard_progress:"Choose a progress card to discard",barbarian_loss:"Choose a city to lose",trade_response:"Review the trade offer",action:"Build, trade, play a card, or end your turn",road_building:"Place your free roads or ships"})[String(p).toLowerCase()]||pretty(p||"Your move")}
function pretty(s){return String(s).toLowerCase().replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase())}
function layoutData(g){let l=g.layout||{},hexes=l.hexes||g.board?.hexes||{},verts=l.vertices||g.board?.vertices||{},edges=l.edges||g.board?.edges||{};
  // Fit the physical rim and harbor signs; cached frame geometry is reused on pan.
  if(l.view_box){const v=l.view_box,f=CatanBoard3D.boardFrame(l)?.bounds,pad=l.ports?.length?40:0,x=Math.min(v.x-pad,f?.x??Infinity),y=Math.min(v.y-pad,f?.y??Infinity),right=Math.max(v.x+v.width+pad,f?f.x+f.width:-Infinity),bottom=Math.max(v.y+v.height+pad,f?f.y+f.height:-Infinity);l={...l,view_box:{x,y,width:right-x,height:bottom-y}}}
  return{l,hexes,verts,edges}}
function point(v){return{x:+(v.x??v[0]??0),y:+(v.y??v[1]??0)}}
function boardCamera(g=view?.game){let {l}=layoutData(g||{}),vb=l.view_box||{x:0,y:0,width:900,height:650};return {vb,zoom,pan,yaw:boardYaw,tilt:boardTilt,quality:boardQuality,interactive:!!(drag?.scene3d&&drag.orbit&&drag.moved)}}
function syncBoardMode(){
  $("boardStage").hidden=boardMode==="3d";$("board3d").hidden=boardMode!=="3d";
  if(boardMode==="2d")board3D?.suspend();
  $("view2d").setAttribute("aria-pressed",boardMode==="2d");$("view3d").setAttribute("aria-pressed",boardMode==="3d");
  $("orbitBoard").hidden=boardMode!=="3d";$("orbitBoard").setAttribute("aria-pressed",orbitMode);
  $("boardHint").hidden=boardMode!=="3d";$("boardHint").textContent=(orbitMode?"Drag to rotate · Select Rotate again to pan":"Drag to pan · Shift / right-drag to rotate")+" · Double right-click to fit map";
}
function ensureBoard3D(){
  syncBoardMode();
  if(!board3D)board3D=new CatanBoard3D.Board3D($("board3d"),()=>{setBoardMode("2d");toast("3D was interrupted; your game continues in 2D.")});
}
function setBoardMode(mode){
  finishBoardCamera();drag=null;boardRightPress=lastBoardRightClick=null;boardMode=mode;orbitMode=false;syncBoardMode();if(view?.game)renderBoard(view.game);
  try{localStorage.setItem("catan:board-view",boardMode)}catch{}
}
function startSceneDrag(e){
  if(!view?.game||!board3D||drag||(e.button!=null&&![0,2].includes(e.button)))return;
  e.preventDefault?.();finishBoardCamera();const rect=$("boardViewport").getBoundingClientRect(),p={x:e.clientX-rect.left,y:e.clientY-rect.top},camera=boardCamera(),origin=CatanBoard3D.unproject(p,camera,rect),right=CatanBoard3D.unproject({x:p.x+1,y:p.y},camera,rect),down=CatanBoard3D.unproject({x:p.x,y:p.y+1},camera,rect);
  const orbit=orbitMode||e.shiftKey||e.button===2;
  drag={scene3d:true,pointerId:e.pointerId,x:e.clientX,y:e.clientY,pan:{...pan},yaw:boardYaw,tilt:boardTilt,orbit,moved:false,revision:view.revision,hit:orbit?null:board3D.pick(p,camera),conversion:{xx:right.x-origin.x,xy:down.x-origin.x,yx:right.y-origin.y,yy:down.y-origin.y}};
  $("boardViewport").classList.add("dragging");$("boardViewport").setPointerCapture(e.pointerId);
}
function moveBoardDrag3D(e){
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.moved=drag.moved||Math.hypot(dx,dy)>5;
  if(!drag.moved)return;
  if(drag.orbit){boardYaw=drag.yaw-dx*.007;boardTilt=Math.max(.65,Math.min(1.48,drag.tilt+dy*.005));}
  else{const c=drag.conversion;pan={x:drag.pan.x+c.xx*dx+c.xy*dy,y:drag.pan.y+c.yx*dx+c.yy*dy};}
  scheduleBoardViewport();
}
function endBoardDrag3D(e){
  const saved=drag;drag=null;finishBoardCamera();
  if(e.type==="pointerup"&&!saved.moved&&saved.hit&&view?.revision===saved.revision)target(saved.hit.kind,saved.hit.id,view.game);
}
function zoomBoardWheel3D(e){
  const rect=$("boardViewport").getBoundingClientRect();if(!rect.width||!rect.height)return;
  e.preventDefault();const p={x:e.clientX-rect.left,y:e.clientY-rect.top},before=CatanBoard3D.unproject(p,boardCamera(),rect);
  const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?rect.height:1);zoom=Math.max(.65,Math.min(2.5,zoom*Math.exp(-Math.max(-240,Math.min(240,delta))*.002)));
  const after=CatanBoard3D.unproject(p,boardCamera(),rect);pan={x:pan.x+after.x-before.x,y:pan.y+after.y-before.y};scheduleBoardViewport();
}
function boardViewport(vb,level=zoom,offset=pan){let width=vb.width/level,height=vb.height/level;return{x:vb.x+(vb.width-width)/2-offset.x,y:vb.y+(vb.height-height)/2-offset.y,width,height}}
function dragConversion(svg,vb){let matrix=svg.getScreenCTM?.(),det=matrix&&matrix.a*matrix.d-matrix.b*matrix.c;if(matrix&&Number.isFinite(det)&&Math.abs(det)>1e-9)return{xx:matrix.d/det,xy:-matrix.c/det,yx:-matrix.b/det,yy:matrix.a/det};let rect=$("boardViewport").getBoundingClientRect(),visible=boardViewport(vb),units=Math.max(visible.width/rect.width,visible.height/rect.height);return Number.isFinite(units)&&units>0?{xx:units,xy:0,yx:0,yy:units}:null}
// Keep SVG coordinates fixed; move an HTML compositor layer instead of repainting SVG.
let cameraFrame=null,cameraIdleTimer=null,boardRightPress=null,lastBoardRightClick=null;
function updateBoardViewport(g){
  if(!g)return;
  let {l}=layoutData(g),vb=l.view_box||l.viewBox||{x:0,y:0,width:l.width||900,height:l.height||650};
  if(boardMode==="3d"&&board3D){board3D.draw(boardCamera(g));updateBotFocus();return vb}
  let svg=$("board"),stage=$("boardStage"),frame=$("boardViewport"),base=`${vb.x} ${vb.y} ${vb.width} ${vb.height}`;
  if(svg.getAttribute("viewBox")!==base)svg.setAttribute("viewBox",base);
  let rect=frame.getBoundingClientRect(),scale=Math.min(rect.width/vb.width,rect.height/vb.height);
  if(Number.isFinite(scale)&&scale>0)stage.style.transform=`translate3d(${pan.x*scale*zoom}px,${pan.y*scale*zoom}px,0) scale(${zoom})`;
  updateBotFocus();return vb;
}
function cameraIdle(){clearTimeout(cameraIdleTimer);cameraIdleTimer=setTimeout(()=>{if(!drag)$("boardStage").classList.remove("camera-moving")},160)}
function scheduleBoardViewport(){
  $("boardStage").classList.add("camera-moving");cameraIdle();
  if(cameraFrame!==null)return;
  cameraFrame=requestAnimationFrame(()=>{cameraFrame=null;updateBoardViewport(view?.game)});
}
function finishBoardCamera(){
  if(cameraFrame!==null){cancelAnimationFrame(cameraFrame);cameraFrame=null;updateBoardViewport(view?.game)}
  if(boardMode==="3d"&&board3D)updateBoardViewport(view?.game);
  $("boardViewport").classList.remove("dragging");cameraIdle();
}
function resetBoardCamera(){
  if(cameraFrame!==null)cancelAnimationFrame(cameraFrame);
  clearTimeout(cameraIdleTimer);cameraFrame=null;cameraIdleTimer=null;
  boardRightPress=lastBoardRightClick=null;
  $("boardStage").classList.remove("camera-moving");$("boardViewport").classList.remove("dragging");
}
function fitBoard(){resetBoardCamera();drag=null;zoom=1;pan={x:0,y:0};boardYaw=0;boardTilt=.95;updateBoardViewport(view?.game)}
// Each terrain model is identical across its tiles. Share the SVG geometry.
const terrainArtwork=new Map();
function terrainDefinitions(hexes){return [...new Set(Object.values(hexes).map(h=>(h.terrain||"sea").toLowerCase()))].filter(kind=>kind!=="hidden").map(kind=>{if(!terrainArtwork.has(kind))terrainArtwork.set(kind,CatanArt.paths(CatanArt.model(kind,undefined,false),0,1.05));return `<g id="board-terrain-${esc(kind)}">${terrainArtwork.get(kind)}</g>`}).join("")}
function terrainArt(kind,c){if(kind==="hidden")return `<g class="fog-art" transform="translate(${c.x} ${c.y})"><path d="M-28 6Q-21-13-5-7Q3-24 18-11Q34-7 27 10Q15 20-2 14Q-20 22-28 6Z"/><text y="5">?</text></g>`;return `<g class="island-art" transform="translate(${c.x} ${c.y}) scale(.88)"><use href="#board-terrain-${esc(kind)}"/></g>`}
function probabilityPips(number){let n=6-Math.abs(7-number);return n>0?"•".repeat(n):""}
function routeVisual(id,e,piece,verts,legal){if(!piece)return "";let a=point(verts[e.a]),b=point(verts[e.b]),x=(a.x+b.x)/2,y=(a.y+b.y)/2,angle=Math.atan2(b.y-a.y,b.x-a.x)*180/Math.PI;if(angle>90)angle-=180;if(angle<-90)angle+=180;return `<g class="ship-piece" transform="translate(${x} ${y}) rotate(${angle})"><g class="island-art">${CatanArt.paths(CatanArt.model(piece.kind.toLowerCase(),colors[piece.owner]),0,.65)}</g>${legal?`<rect data-kind="edge" data-id="${id}" class="ship-hit legal" x="-24" y="-38" width="48" height="52"/>`:""}</g>`}
function buildingVisual(id,piece,p,track){let kind=String(piece.kind||"settlement").toLowerCase(),model=kind==="metropolis"?"city":kind;return `<g data-kind="vertex" data-id="${id}" class="building ${kind}" transform="translate(${p.x} ${p.y})"><ellipse class="piece-plinth" cy="4" rx="17" ry="9" fill="${colors[piece.owner]}"/><g class="island-art" transform="scale(.85)">${CatanArt.paths(CatanArt.model(model,colors[piece.owner]))}</g>${kind==="metropolis"?`<path class="metropolis-crown track-${String(track||"").toLowerCase()}" d="M-17-30L-10-40L0-31L10-40L17-30V-23H-17Z"/><text class="metropolis-label" y="-27">${esc(String(track||"").slice(0,1))}</text>`:""}<rect class="piece-hit" x="-24" y="-45" width="48" height="59"/></g>`}
function knightVisual(id,piece,p){let strength={BASIC:1,STRONG:2,MIGHTY:3}[String(piece.level).toUpperCase()]||piece.level||1;return `<g data-kind="vertex" data-id="${id}" class="knight-piece ${piece.active?"active":"inactive"}" style="--piece:${colors[piece.owner]}" transform="translate(${p.x} ${p.y})"><circle r="12"/><path d="M-8 7L-5-2L0-8L5-2L8 7Z"/><text y="3">${esc(strength)}</text><rect class="piece-hit" x="-18" y="-18" width="36" height="36"/></g>`}
function boardTargets(g){
  let {hexes,verts,edges}=layoutData(g);
  let actions=(g.legal_actions||[]).filter(a=>!selectedType||a.type===selectedType),legalV=new Set(),legalE=new Set(),legalH=new Set();
  actions.forEach(a=>{if(a.type==="move_ship"){if(selectedSource){if(a.from_edge===selectedSource)legalE.add(a.to_edge);legalE.add(selectedSource)}else legalE.add(a.from_edge);return}if(["move_knight","displace_knight"].includes(a.type)){if(selectedSource){if(a.from_vertex===selectedSource)legalV.add(a.to_vertex);legalV.add(selectedSource)}else legalV.add(a.from_vertex);return}if(a.type==="chase_token"){if(selectedSource){if(a.knight_vertex===selectedSource)legalH.add(a.hex);legalV.add(selectedSource)}else legalV.add(a.knight_vertex);return}if(a.vertex)legalV.add(a.vertex);if(a.to_vertex)legalV.add(a.to_vertex);for(let vertex of a.vertices||[])legalV.add(vertex);if(a.hex)legalH.add(a.hex);if(a.hex_a)legalH.add(a.hex_a);if(a.hex_b)legalH.add(a.hex_b);if(a.destination_hex)legalH.add(a.destination_hex);if(a.edge)legalE.add(a.edge);if(a.to_edge)legalE.add(a.to_edge)});
  if(view.test?.editing && view.is_host){
    if(["ROAD","SHIP","remove_route"].includes(editTool))Object.keys(edges).forEach(id=>legalE.add(id));
    if(["SETTLEMENT","CITY","remove_building","BASIC","STRONG","MIGHTY","remove_knight","WALL","remove_wall"].includes(editTool))Object.keys(verts).forEach(id=>legalV.add(id));
    if(["robber","pirate"].includes(editTool))Object.keys(hexes).forEach(id=>legalH.add(id));
  }
  return {legalV,legalE,legalH};
}
function renderBoard(g){
  let {l,hexes,verts,edges}=layoutData(g),svg=$("board"),vb=updateBoardViewport(g),surface=CatanBoard3D.boardSurface(g.layout||l);
  let {legalV,legalE,legalH}=boardTargets(g);
  if(boardMode==="3d"){try{ensureBoard3D();board3D.setGame(g,{legalV,legalE,legalH},colors,selectedSource);updateBoardViewport(g);return}catch(error){boardMode="2d";syncBoardMode();toast("3D is unavailable; showing the 2D board.");console.warn(error)}}
  let parts=[`<defs>${terrainDefinitions(hexes)}<filter id="pieceShadow"><feDropShadow dx="0" dy="2" stdDeviation="1.5" flood-opacity=".38"/></filter><filter id="hexInset"><feDropShadow dx="0" dy="2" stdDeviation="1" flood-color="#174752" flood-opacity=".28"/></filter></defs>`];
  parts.push(CatanBoard3D.boardFrame(g.layout||l)?.svg||'');
  for(let [id,h] of Object.entries(hexes)){let c=point(h),terrain=(h.terrain||"sea").toLowerCase(),pts=(h.points||(h.vertices||[]).map(x=>point(verts[x])));if(!pts.length)pts=Array.from({length:6},(_,i)=>({x:c.x+52*Math.cos(Math.PI/3*i),y:c.y+52*Math.sin(Math.PI/3*i)}));parts.push(`<g class="hex-tile"><polygon data-kind="hex" data-id="${id}" class="hex ${terrain} ${legalH.has(id)?"legal":""}" points="${pts.map(p=>`${p.x},${p.y}`).join(" ")}"/>${terrainArt(terrain,c)}</g>`);if(h.number){let hot=h.number===6||h.number===8;parts.push(`<g class="number-token ${hot?"hot":""}" transform="translate(${g.robber_hex===id?-12:0} 0)"><circle class="number" cx="${c.x}" cy="${c.y}" r="17"/><text class="number-text" x="${c.x}" y="${c.y-2}">${h.number}</text><text class="number-pips" x="${c.x}" y="${c.y+10}">${probabilityPips(h.number)}</text></g>`)}}
  parts.push(surface.svg);
  let short={BRICK:"Brick",LUMBER:"Lumber",WOOL:"Wool",GRAIN:"Grain",ORE:"Ore"},cx=vb.x+vb.width/2,cy=vb.y+vb.height/2;
  for(let port of l.ports||[]){
    let a=point(verts[port.vertices[0]]),b=point(verts[port.vertices[1]]),mx=(a.x+b.x)/2,my=(a.y+b.y)/2;
    let land=Object.values(hexes).find(h=>(h.terrain||"sea").toLowerCase()!=="sea"&&h.vertices?.includes(port.vertices[0])&&h.vertices?.includes(port.vertices[1])),lx=land?.x??cx,ly=land?.y??cy,len=Math.hypot(mx-lx,my-ly)||1,dx=(mx-lx)/len,dy=(my-ly)/len,x=mx+dx*35,y=my+dy*35;
    let resource=String(port.resource).toUpperCase(),name=short[resource]||"Any resource";
    // Separate piers point to the two eligible vertices, leaving their hit targets clear.
    let access=port.vertices.map((vertex,i)=>{let v=i?b:a,distance=Math.hypot(x-v.x,y-v.y)||1,sx=v.x+(x-v.x)/distance*10,sy=v.y+(y-v.y)/distance*10,path=`M${sx} ${sy}L${x} ${y}`;return `<g class="harbor-branch" data-port-vertex="${esc(vertex)}"><path d="${path}" fill="none" stroke="#594936" stroke-width="9" stroke-linecap="round"/><path d="${path}" fill="none" stroke="#bb9463" stroke-width="6"/><path d="${path}" fill="none" stroke="#f1d19b" stroke-width="6" stroke-dasharray="1 5"/><path d="M${sx-dy*4} ${sy+dx*4}L${sx+dy*4} ${sy-dx*4}" fill="none" stroke="#f9dfae" stroke-width="2"/></g>`}).join('');
    parts.push(`<g class="port harbor"><title>${name} harbor · trade ${port.ratio} for 1. Either of the two connected coastal corners grants access.</title>${access}<g transform="translate(${x} ${y}) scale(.85)">${CatanArt.harbor(resource,port.ratio)}</g></g>`);
  }
  for(let [id,e] of Object.entries(edges)){let a=point(verts[e.a]||e.a),b=point(verts[e.b]||e.b),piece=g.routes?.[id];parts.push(`<line data-kind="edge" data-id="${id}" class="edge ${legalE.has(id)?"legal":""} ${piece?"occupied":""} ${id===selectedSource?"source-edge":""}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>${routeVisual(id,e,piece,verts,legalE.has(id))}`)}
  let walls=new Set(Array.isArray(g.walls)?g.walls:Object.keys(g.walls||{})),knights=g.knights||{},metropolis=g.metropolis_tracks||{};
  for(let [id,v] of Object.entries(verts)){let p=point(v),b=g.buildings?.[id],knight=knights[id],legal=legalV.has(id),source=id===selectedSource;if(walls.has(id))parts.push(`<g class="city-wall" transform="translate(${p.x} ${p.y})"><path d="M-23 10V-9H-15V-16H-7V-9H7V-16H15V-9H23V10Z" style="--piece:${colors[b?.owner??0]}"/></g>`);if(b)parts.push(buildingVisual(id,b,p,metropolis[id]).replace('class="building','class="building '+(legal?'legal ':' ')+(source?'source-vertex ':' ')));else if(knight)parts.push(knightVisual(id,knight,p).replace('class="knight-piece','class="knight-piece '+(legal?'legal ':' ')+(source?'source-vertex ':' ')));else parts.push(`<circle data-kind="vertex" data-id="${id}" class="vertex ${legal?"legal":""} ${source?"source-vertex":""} ${surface.landVertices.has(id)?"":"sea-vertex"}" cx="${p.x}" cy="${p.y}" r="${legal?8:1.7}"/>`)}
  // Draw blockers after routes/buildings so a sail cannot hide them. These
  // decorations never intercept placement clicks on the underlying board.
  for(const [id,kind] of [[g.robber_hex,"robber"],[g.pirate_hex,"pirate"]]){
    const h=hexes[id];if(!h)continue;const c=point(h),x=c.x+(kind==="robber"?20:0),y=c.y+8;
    parts.push(`<g class="blocker-marker"><title>${kind==="robber"?"Robber — production blocked":"Pirate — adjacent ships blocked"}</title><ellipse cx="${x}" cy="${y}" rx="14" ry="9" fill="#fff4d5" stroke="#a54735" stroke-width="2.5"/><g transform="translate(${x} ${y}) scale(.72)">${CatanArt.paths(CatanArt.model(kind))}</g><g transform="translate(${c.x} ${c.y+27})"><rect x="-23" y="-7" width="46" height="14" rx="5"/><text text-anchor="middle" dominant-baseline="central">${kind.toUpperCase()}</text></g></g>`);
  }
  svg.innerHTML=parts.join("");svg.querySelectorAll(".legal").forEach(el=>el.onclick=e=>{e.stopPropagation();target(el.dataset.kind,el.dataset.id,g)});if(!document.querySelector(".map-legend")){let legend=document.createElement("div"),seafarers=(view.expansions||[]).includes("seafarers");legend.className="map-legend";legend.title=seafarers?"One open-end ship may move per turn; settlements close routes.":"Road network";legend.innerHTML=`<span class="legend-road"></span>Road${seafarers?' <span class="legend-ship"></span>Ship':""}`;document.querySelector(".board-panel").append(legend)}
}
function target(kind,id,g){if(view.test?.editing && view.is_host)return testCommand("patch",{kind:editTool,target:id,player:view.test.player});let legal=g.legal_actions||[],moves=legal.filter(a=>a.type==="move_ship");if(kind==="edge"&&!selectedType&&moves.some(a=>a.from_edge===id)){selectedType="move_ship";selectedSource=id;renderGame();return toast("Ship selected — choose a glowing coastal or sea edge")}if(selectedType==="move_ship"&&kind==="edge"){if(!selectedSource){if(moves.some(a=>a.from_edge===id)){selectedSource=id;renderGame();return toast("Ship selected — choose a glowing coastal or sea edge")}return}let action=moves.find(a=>a.from_edge===selectedSource&&a.to_edge===id);if(action)return confirmAction(action);return toast("Choose a glowing destination")}if(["move_knight","displace_knight"].includes(selectedType)&&kind==="vertex"){let choices=legal.filter(a=>a.type===selectedType);if(!selectedSource&&choices.some(a=>a.from_vertex===id)){selectedSource=id;renderGame();return toast("Knight selected — choose a glowing destination")}let action=choices.find(a=>a.from_vertex===selectedSource&&a.to_vertex===id);if(action)return confirmAction(action)}if(selectedType==="chase_token"){let choices=legal.filter(a=>a.type==="chase_token");if(kind==="vertex"&&!selectedSource&&choices.some(a=>a.knight_vertex===id)){selectedSource=id;renderGame();return toast("Knight selected — choose the robber or pirate destination")}if(kind==="hex"){let action=choices.find(a=>a.knight_vertex===selectedSource&&a.hex===id);if(action)return confirmAction(action)}}let keys=kind==="hex"?["hex","hex_a","hex_b","destination_hex"]:kind==="vertex"?["vertex","vertices","from_vertex","to_vertex","knight_vertex"]:["edge","to_edge","from_edge"],actions=legal.filter(a=>(!selectedType||a.type===selectedType)&&(!selectedSource||a.from_vertex===selectedSource||a.knight_vertex===selectedSource)&&keys.some(k=>Array.isArray(a[k])?a[k].includes(id):a[k]===id));choose(actions)}
function renderActions(g){if(g.winner!=null&&!view.test?.editing){$("actionTray").innerHTML='<button id="showGameSummary" class="primary">View game results</button>';$("showGameSummary").onclick=()=>showGameSummary(view.game);return}let actions=g.legal_actions||[],types=[...new Set(actions.map(a=>a.type))],tray=$("actionTray");tray.innerHTML=types.map(t=>`<button class="${selectedType===t?"selected":""}" data-type="${t}">${typeLabel(t)}</button>`).join("");tray.querySelectorAll("button").forEach(b=>b.onclick=()=>{let t=b.dataset.type,group=actions.filter(a=>a.type===t),targeted=group.filter(hasTarget),untargeted=group.filter(a=>!hasTarget(a));selectedSource=null;selectedType=t;renderGame();if(["discard","choose_gold","propose_trade"].includes(t))return parameterize(t,group[0],g);if(t==="progress_choice"&&group.length===1&&group[0].count!=null)return parameterizeProgressChoice(group[0],g);if(t==="accept_trade")return confirmAction(group[0]);if(group.length===1&&!targeted.length)return submit(group[0]);if(targeted.length&&untargeted.length)return choose(untargeted);if(!targeted.length)return choose(group);toast(({move_ship:"Choose a glowing ship to move",move_knight:"Choose a glowing knight to move",displace_knight:"Choose your glowing knight",chase_token:"Choose a glowing knight"})[t]||"Choose a glowing place on the map")})}
function typeLabel(t){if(["discard","choose_gold"].includes(t)){const count=view?.game?.legal_actions?.find(a=>a.type===t)?.count;if(count!=null)return t==="discard"?`Discard ${count} cards`:`Choose ${count} gold resources`}let cost={build_settlement:" · 🧱 🪵 🐑 🌾",build_city:" · 🌾×2 ⛏×3",buy_development:" · 🐑 🌾 ⛏",build_route:" · 🧱+🪵 / 🪵+🐑",build_knight:" · 🐑 + ⛏",activate_knight:" · 🌾",promote_knight:" · 🐑 + ⛏",build_wall:" · 🧱×2"}[t]||"";return(labels[t]||pretty(t))+cost}
function parameterize(type,a,g){let resources=g.you?.resources||{},materials={...resources,...(g.expansions?.includes("cities_knights")||g.barbarian?g.you?.commodities||{}:{})},names=Object.keys(type==="choose_gold"?resources:materials),hand=type==="choose_gold"?resources:materials;
  if(type==="propose_trade"){
    let others=(g.players||[]).filter(p=>p.id!==g.you.id),all=(g.legal_actions||[]).some(a=>a.type==="propose_trade"&&a.to==="all");
    const rows=side=>names.map(r=>{
      const id=`trade-${side}-${r}`,max=side==="give"?(hand[r]??0):19;
      return `<div class="trade-resource"><label for="${id}"><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg><span>${pretty(r)}${side==="give"?`<small>${max} in hand</small>`:""}</span></label><div class="trade-stepper"><button type="button" data-trade-step="-1" data-input="${id}" aria-label="Remove one ${pretty(r)} from ${side==="give"?"offer":"request"}" disabled>−</button><input id="${id}" class="trade-count" data-side="${side}" data-resource="${r}" type="number" inputmode="numeric" min="0" max="${max}" step="1" value="0"><button type="button" data-trade-step="1" data-input="${id}" aria-label="Add one ${pretty(r)} to ${side==="give"?"offer":"request"}" ${max?"":"disabled"}>+</button></div></div>`;
    }).join("");
    openDialog("Offer a trade",`<label class="trade-recipient" for="tradeTo">Offer to<select id="tradeTo">${all?'<option value="all">Everyone</option>':""}${others.map(p=>`<option value="${p.id}">${esc(view.seats[p.id]?.name||p.name)}</option>`)}</select></label><p class="trade-help">Choose what you give and what you want back. An offer to everyone completes when the first player accepts.</p><div class="trade-columns"><fieldset><legend>You give</legend>${rows("give")}</fieldset><fieldset><legend>You receive</legend>${rows("receive")}</fieldset></div><div class="trade-footer"><p id="tradeSummary" aria-live="polite"></p><div class="trade-buttons"><button id="tradeClear" type="button">Clear</button><button id="tradeConfirm" class="primary" disabled>Send offer</button></div></div>`);
    $("dialogBody").className="trade-dialog";
    const inputs=()=>[...document.querySelectorAll(".trade-count")];
    const values=()=>{const result={give:{},receive:{}};for(const input of inputs()){const n=Number(input.value);if(n>0)result[input.dataset.side][input.dataset.resource]=n}return result};
    const valid=()=>inputs().every(input=>input.value!==""&&Number.isInteger(Number(input.value))&&Number(input.value)>=0&&Number(input.value)<=Number(input.max));
    const update=()=>{
      const v=values(),overlap=names.some(r=>v.give[r]&&v.receive[r]),ready=valid()&&Object.keys(v.give).length&&Object.keys(v.receive).length&&!overlap;
      $("tradeConfirm").disabled=!ready;
      $("tradeClear").disabled=inputs().every(input=>input.value==="0");
      $("tradeSummary").textContent=!valid()?"Enter whole numbers within the available counts.":overlap?"Give and receive different resources.":ready?`Give ${bundle(v.give)} → receive ${bundle(v.receive)}`:"Choose at least one card on each side.";
      for(const input of inputs())input.setAttribute("aria-invalid",String(input.value===""||!Number.isInteger(Number(input.value))||Number(input.value)<0||Number(input.value)>Number(input.max)));
      for(const button of document.querySelectorAll("[data-trade-step]")){const input=$(button.dataset.input),n=Number(input.value);button.disabled=Number(button.dataset.tradeStep)<0?n<=0:n>=Number(input.max)}
    };
    for(const input of inputs())input.oninput=update;
    for(const button of document.querySelectorAll("[data-trade-step]"))button.onclick=()=>{const input=$(button.dataset.input),n=Number(input.value);input.value=String(Math.max(0,Math.min(Number(input.max),(Number.isFinite(n)?Math.trunc(n):0)+Number(button.dataset.tradeStep))));update()};
    $("tradeClear").onclick=()=>{for(const input of inputs())input.value="0";update()};
    $("tradeConfirm").onclick=()=>{update();if($("tradeConfirm").disabled)return;const v=values(),to=$("tradeTo").value;closeDialog();submit({...a,to:to==="all"?"all":Number(to),...v})};
    update();return
  }
  const discard=type==="discard",limits=discard?hand:g.bank||{},count=a.count??1;
  openDialog(discard?`Discard ${count} cards`:`Choose ${count} gold resources`,
    `<section class="resource-picker"><p class="picker-intro">${discard?(g.expansions?.includes("cities_knights")||g.barbarian?"Choose resources and commodities to return to the bank. Your progress cards stay in your hand.":"Choose resource cards to return to the bank. Your development cards stay in your hand."):"Gold lets you choose resources from the bank, including several of the same kind."}</p><div class="picker-progress"><strong id="countHelp" aria-live="polite">0 of ${count} selected</strong><progress id="resourceProgress" aria-label="Cards selected" max="${count}" value="0"></progress></div><div class="resource-picker-grid">${names.map(r=>{const available=limits[r]??0;return `<div class="picker-card${available?"":" unavailable"}" data-choice="${r}"><button class="picker-art" data-add="${r}" aria-label="Add one ${pretty(r)}" ${available?"":"disabled"}><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg><strong>${pretty(r)}</strong></button><small id="choice-held-${r}">${available} ${discard?"in hand":"in bank"}</small><div class="picker-stepper"><button data-remove="${r}" aria-label="Remove one ${pretty(r)}" disabled>−</button><input id="choice-${r}" class="resource-count" data-resource="${r}" aria-label="${pretty(r)} to ${discard?"discard":"take"}" inputmode="numeric" type="number" min="0" max="${Math.min(count,available)}" step="1" value="0" ${available?"":"disabled"}><button data-add="${r}" aria-label="Add one ${pretty(r)}" ${available?"":"disabled"}>+</button></div></div>`}).join("")}</div><div class="picker-footer"><p id="resourceSummary">Choose ${count} more.</p><div class="picker-buttons"><button id="resourceReset" disabled>Clear selection</button><button id="resourceConfirm" class="primary" disabled>${discard?`Discard ${count} cards`:`Take ${count} resources`}</button></div></div></section>`);
  $("dialogBody").className="resource-choice-dialog";
  actionDialog={kind:"resource",type,fingerprint:resourceChoiceKey(view,type)};
  const inputs=()=>[...document.querySelectorAll(".resource-count")];
  const update=()=>{
    let total=0,valid=true;const selected=[];
    for(const input of inputs()){const r=input.dataset.resource,n=Number(input.value),ok=input.value!==""&&Number.isInteger(n)&&n>=0&&n<=Math.min(count,limits[r]??0);valid=valid&&ok;if(ok){total+=n;if(n)selected.push(`${n} ${pretty(r)}`)}input.setAttribute("aria-invalid",String(!ok));const card=document.querySelector(`[data-choice="${r}"]`);card.classList.toggle("picked",ok&&n>0);$("choice-held-"+r).textContent=discard&&ok?`${limits[r]??0} in hand · keep ${(limits[r]??0)-n}`:`${limits[r]??0} ${discard?"in hand":"in bank"}`;}
    $("countHelp").textContent=valid?`${total} of ${count} selected${total>count?` · remove ${total-count}`:total===count?" · ready":""}`:"Enter whole numbers within the available counts.";
    $("resourceProgress").value=Math.min(total,count);
    $("resourceConfirm").disabled=!valid||total!==count;
    $("resourceReset").disabled=valid&&total===0;
    $("resourceSummary").textContent=selected.length?`${discard?"Return":"Take"}: ${selected.join(" · ")}${valid&&total<count?`. Choose ${count-total} more.`:""}`:`Choose ${count} more.`;
    for(const button of document.querySelectorAll("[data-add]")){const r=button.dataset.add,n=Number($("choice-"+r).value);button.disabled=!valid||total>=count||n>=Math.min(count,limits[r]??0)}
    for(const button of document.querySelectorAll("[data-remove]")){const n=Number($("choice-"+button.dataset.remove).value);button.disabled=!Number.isFinite(n)||n<=0}
  };
  for(const input of inputs())input.oninput=update;
  for(const button of document.querySelectorAll("[data-add],[data-remove]"))button.onclick=()=>{const r=button.dataset.add||button.dataset.remove,input=$("choice-"+r);input.value=String(Math.max(0,Number(input.value)+(button.dataset.add?1:-1)));update()};
  $("resourceReset").onclick=()=>{for(const input of inputs())input.value="0";update()};
  $("resourceConfirm").onclick=()=>{let entries=readCounts(".resource-count",input=>Math.min(count,limits[input.dataset.resource]??0));if(!entries)return;let counts=entries.map(([input,n])=>[input.dataset.resource,n]),total=counts.reduce((n,x)=>n+x[1],0);if(total!==count)return toast(`Choose exactly ${count}`);closeDialog();if(discard)submit({...a,resources:Object.fromEntries(counts.filter(x=>x[1]))});else submit({...a,resources:counts.flatMap(([r,n])=>Array(n).fill(r))})};
  update();
  $("dialog").onkeydown=e=>{
    if(e.key==="Escape"){e.preventDefault();e.stopPropagation();closeDialog();return}
    if(e.key!=="Tab")return;
    const focusable=[...$("dialog").querySelectorAll("button:not(:disabled),input:not(:disabled)")],first=focusable[0],last=focusable.at(-1);
    if(e.shiftKey&&document.activeElement===first){e.preventDefault();last?.focus()}
    else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first?.focus()}
  };
  document.querySelector(".picker-art:not(:disabled)")?.focus({preventScroll:true});
}
function resourceChoiceKey(state,type){const g=state?.game||{},a=g.legal_actions?.find(a=>a.type===type);return JSON.stringify([state?.seat,g.you?.id,g.phase,a?.count,g.you?.resources,g.you?.commodities,type==="choose_gold"?g.bank:null])}
function readCounts(selector,limitFor){let entries=[];for(let input of document.querySelectorAll(selector)){let n=Number(input.value),name=input.dataset.resource||input.dataset.material;if(!Number.isInteger(n)||n<0){toast(`${pretty(name)} must be a non-negative whole number`);input.focus?.();return null}let limit=limitFor(input);if(n>limit){toast(`${pretty(name)}: choose at most ${limit}`);input.focus?.();return null}entries.push([input,n])}return entries}
function parameterizeProgressChoice(a,g){let available=g.progress_choice?.cards||{...(g.you?.resources||{}),...(g.you?.commodities||{})},names=Object.keys(available),count=a.count||0,verb={discard:"Discard",give:"Give",take:"Take"}[a.choice]||"Choose";openDialog(`${verb} ${count} card${count===1?"":"s"}`,`<p>Select exactly ${count} total. Resources and commodities are counted together.</p>${names.map(name=>`<label>${pretty(name)} <input class="progress-count" data-material="${name}" type="number" min="0" max="${available[name]??0}" step="1" value="0"></label>`).join("")}<button id="progressConfirm" class="primary">Confirm</button>`);$("progressConfirm").onclick=()=>{let entries=readCounts(".progress-count",input=>available[input.dataset.material]??0);if(!entries)return;let counts=entries.map(([input,n])=>[input.dataset.material,n]),total=counts.reduce((sum,item)=>sum+item[1],0);if(total!==count)return toast(`Choose exactly ${count}`);closeDialog();submit({...a,cards:Object.fromEntries(counts.filter(item=>item[1]))})}}
function hasTarget(a){return["vertex","vertices","edge","hex","hex_a","hex_b","to_edge","from_edge","destination_hex","from_vertex","to_vertex","knight_vertex"].some(k=>a[k]!=null)}
function choose(actions){if(!actions.length)return toast("That location is not available");if(actions.length===1)return confirmAction(actions[0]);openDialog(labels[actions[0].type]||pretty(actions[0].type),actions.map(a=>`<button data-i="${encodeURIComponent(JSON.stringify(a))}">${esc(actionDetail(a))}</button>`).join(""));$("dialogBody").className="choice-grid";$("dialogBody").querySelectorAll("button").forEach(b=>b.onclick=()=>{closeDialog();confirmAction(JSON.parse(decodeURIComponent(b.dataset.i)))})}
function detailValue(key,value){if(key==="player"||key==="victim")return view.seats[value]?.name||`Player ${Number(value)+1}`;if(Array.isArray(value))return value.map(pretty).join(" + ");if(value&&typeof value==="object")return bundle(value);return pretty(value)}
function actionDetail(a){if(a.type==="maritime_trade"){let ports=view.game.you?.ports||[],specific=ports.find(p=>p.resource===a.give),generic=ports.find(p=>p.resource==null),rate=a.ratio??specific?.ratio??generic?.ratio??4;return `Give ${rate} ${pretty(a.give)} · receive 1 ${pretty(a.get)}`}if(a.type==="commercial_harbor_offer")return `Offer 1 ${pretty(a.resource)} to ${view.seats[a.player]?.name||`Player ${a.player+1}`}`;if(a.type==="progress_choice"&&a.vertex===null)return "Place nowhere";if(a.type==="accept_trade"||a.type==="reject_trade"){let t=view.game.pending_trade||{};return `${a.type==="accept_trade"?"Accept":"Decline"} trade with ${view.seats[t.from]?.name||`Player ${t.from+1}`}? You give ${bundle(t.receive)}; you receive ${bundle(t.give)}.`}if(a.token)return `${pretty(a.token)}${a.hex?` → ${pretty(a.hex)}`:""}`;if(a.kind)return pretty(a.kind);if(a.resources&&!Array.isArray(a.resources))return bundle(a.resources);let entries=Object.entries(a).filter(([k,v])=>k!=="type"&&v!=null),details=entries.map(([k,v])=>`${pretty(k)}: ${detailValue(k,v)}`).join(" · ");return details||labels[a.type]||pretty(a.type)}
function bundle(values){return Object.entries(values||{}).filter(([,n])=>n).map(([k,n])=>`${n} ${pretty(k)}`).join(", ")||"nothing"}
function confirmAction(a){openDialog("Confirm action",`<p>${esc(actionDetail(a))}</p><button id="confirm" class="primary">Confirm</button>`);let expected=actionDialog={room,token,revision:view?.revision,seat:view?.seat};$("confirm").onclick=()=>{if(actionDialog!==expected||room!==expected.room||token!==expected.token||view?.revision!==expected.revision||view?.seat!==expected.seat){closeDialog();return toast("Game changed — choose the action again")}closeDialog();submit(a)}}
async function submit(a){selectedType=null;selectedSource=null;await post("actions",{action:a})}
let dialogReturnFocus=null;
function openDialog(title,html){if($("dialog").hidden)dialogReturnFocus=document.activeElement;actionDialog=null;$("dialog").onkeydown=null;$("dialogTitle").textContent=title;$("dialogBody").className="";$("dialogBody").innerHTML=html;$("dialog").hidden=false;$("closeDialog").focus()}function closeDialog(){const choice=actionDialog;actionDialog=null;$("dialog").hidden=true;if(choice?.kind==="resource")document.querySelector(`#actionTray [data-type="${choice.type}"]`)?.focus();else if(dialogReturnFocus?.isConnected)dialogReturnFocus.focus()}$("closeDialog").onclick=closeDialog;
$("zoomIn").onclick=()=>{zoom=Math.min(2.5,zoom*1.25);updateBoardViewport(view?.game)};$("zoomOut").onclick=()=>{zoom=Math.max(.65,zoom/1.25);updateBoardViewport(view?.game)};$("resetView").onclick=fitBoard;
$("view2d").onclick=()=>setBoardMode("2d");$("view3d").onclick=()=>setBoardMode("3d");$("orbitBoard").onclick=()=>{orbitMode=!orbitMode;syncBoardMode()};
function syncThemeButton(){
  const dark=document.documentElement.dataset.theme==="dark",button=$("themeToggle");
  button.setAttribute("aria-pressed",String(dark));
  button.title=dark?"Switch to light theme":"Switch to dark theme";
  button.innerHTML=`<span aria-hidden="true">${dark?"☀":"☾"}</span><span class="theme-label">${dark?"Light":"Dark"}</span>`;
}
$("closeMapPreview").onclick=clearMapPreview;
$("themeToggle").onclick=()=>{
  const theme=document.documentElement.dataset.theme==="dark"?"light":"dark";
  document.documentElement.dataset.theme=theme;
  try{localStorage.setItem("catan:theme",theme)}catch{}
  syncThemeButton();
};
syncThemeButton();

try{if(localStorage.getItem("catan:board-view")==="3d")boardMode="3d"}catch{}
syncBoardMode();
function beginBoardDrag(e){if(boardMode==="3d")return startSceneDrag(e);if(!view?.game||(e.button!=null&&e.button!==0)||e.target.closest?.("[data-kind].legal"))return;e.preventDefault?.();finishBoardCamera();let {l}=layoutData(view.game),vb=l.view_box||l.viewBox||{x:0,y:0,width:l.width||900,height:l.height||650},conversion=dragConversion($("board"),vb);if(!conversion)return;drag={pointerId:e.pointerId,x:e.clientX,y:e.clientY,pan:{...pan},conversion};$("boardViewport").classList.add("dragging");$("boardStage").classList.add("camera-moving");$("boardViewport").setPointerCapture(e.pointerId)}
function moveBoardDrag(e){if(!drag||e.pointerId!==drag.pointerId)return;if(!view?.game){drag=null;return}if(drag.scene3d)return moveBoardDrag3D(e);let dx=e.clientX-drag.x,dy=e.clientY-drag.y,c=drag.conversion;pan={x:drag.pan.x+c.xx*dx+c.xy*dy,y:drag.pan.y+c.yx*dx+c.yy*dy};scheduleBoardViewport()}
function endBoardDrag(e){if(drag&&e.pointerId===drag.pointerId){if(drag.scene3d)return endBoardDrag3D(e);drag=null;finishBoardCamera()}}
function zoomBoardWheel(e){
  if(!view?.game||drag||e.ctrlKey||e.metaKey||!Number.isFinite(e.deltaY)||!e.deltaY)return;
  if(boardMode==="3d")return zoomBoardWheel3D(e);
  let board=$("board"),{l}=layoutData(view.game),vb=l.view_box||l.viewBox||{x:0,y:0,width:l.width||900,height:l.height||650};
  let rect=$("boardViewport").getBoundingClientRect(),units=Math.max(vb.width/rect.width,vb.height/rect.height)/zoom;
  // Use the latest camera model: multiple wheel events may arrive before its paint.
  if(!Number.isFinite(units)||units<=0)return;
  let conversion={xx:units,xy:0,yx:0,yy:units};
  e.preventDefault();
  let delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?rect.height:1);
  let next=Math.max(.65,Math.min(2.5,zoom*Math.exp(-Math.max(-240,Math.min(240,delta))*.002)));
  let dx=e.clientX-(rect.left+rect.width/2),dy=e.clientY-(rect.top+rect.height/2),factor=zoom/next-1;
  pan={x:pan.x+(conversion.xx*dx+conversion.xy*dy)*factor,y:pan.y+(conversion.yx*dx+conversion.yy*dy)*factor};
  zoom=next;scheduleBoardViewport();
}
$("boardViewport").addEventListener("pointerdown",beginBoardDrag);$("boardViewport").addEventListener("pointermove",moveBoardDrag);for(let event of ["pointerup","pointercancel","lostpointercapture"])$("boardViewport").addEventListener(event,endBoardDrag);
$("boardViewport").addEventListener("wheel",zoomBoardWheel,{passive:false});
$("boardViewport").addEventListener("dragstart",e=>e.preventDefault());
// Secondary-button clicks do not emit a reliable native dblclick across browsers.
$("boardViewport").addEventListener("pointerdown",e=>{
  boardRightPress=null;
  if(!view?.game||e.button!==2||(drag&&drag.pointerId!==e.pointerId)){lastBoardRightClick=null;return}
  e.preventDefault();boardRightPress={id:e.pointerId,x:e.clientX,y:e.clientY,time:e.timeStamp};
  $("boardViewport").setPointerCapture(e.pointerId);
});
$("boardViewport").addEventListener("pointermove",e=>{
  if(boardRightPress?.id===e.pointerId&&Math.hypot(e.clientX-boardRightPress.x,e.clientY-boardRightPress.y)>5)boardRightPress=lastBoardRightClick=null;
});
$("boardViewport").addEventListener("pointerup",e=>{
  if(boardRightPress?.id!==e.pointerId)return;
  const press=boardRightPress,previous=lastBoardRightClick;boardRightPress=null;
  if(e.button!==2||e.timeStamp-press.time>500||Math.hypot(e.clientX-press.x,e.clientY-press.y)>5){lastBoardRightClick=null;return}
  if(previous&&e.timeStamp-previous.time<450&&Math.hypot(e.clientX-previous.x,e.clientY-previous.y)<=6){fitBoard();return}
  lastBoardRightClick={x:e.clientX,y:e.clientY,time:e.timeStamp};
});
for(const event of ["pointercancel","lostpointercapture"])$("boardViewport").addEventListener(event,e=>{
  if(boardRightPress?.id===e.pointerId)boardRightPress=lastBoardRightClick=null;
});
$("boardViewport").addEventListener("contextmenu",e=>{if(view?.game)e.preventDefault()});
$("board3d").addEventListener("keydown",e=>{
 if(boardMode!=="3d"||!view?.game||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key))return;e.preventDefault();
 if(e.shiftKey){if(e.key==='ArrowLeft')boardYaw-=.12;if(e.key==='ArrowRight')boardYaw+=.12;if(e.key==='ArrowUp')boardTilt=Math.min(1.48,boardTilt+.08);if(e.key==='ArrowDown')boardTilt=Math.max(.65,boardTilt-.08);}
 else if(['+','=','-'].includes(e.key))zoom=Math.max(.65,Math.min(2.5,zoom*(e.key==='-'?.8:1.25)));
 else{const r=$("boardViewport").getBoundingClientRect(),p={x:r.width/2,y:r.height/2},a=CatanBoard3D.unproject(p,boardCamera(),r);if(e.key==='ArrowLeft')p.x+=30;if(e.key==='ArrowRight')p.x-=30;if(e.key==='ArrowUp')p.y+=30;if(e.key==='ArrowDown')p.y-=30;const b=CatanBoard3D.unproject(p,boardCamera(),r);pan={x:pan.x+b.x-a.x,y:pan.y+b.y-a.y};}scheduleBoardViewport();
});
// The frame can resize without a game revision (window size, mobile rotation, panels).
function syncBoardQuality(){
  $("boardQuality").value=boardQuality;
  $("boardQualityHelp").textContent={balanced:"Balances detail and smooth rotation. Detail returns when you release.",sharp:"Keeps detail while rotating. Uses more graphics power.",economy:"Lower resolution to reduce graphics work and memory use."}[boardQuality];
}
try{const savedQuality=localStorage.getItem("catan:board-quality");if(["balanced","sharp","economy"].includes(savedQuality))boardQuality=savedQuality}catch{}
syncBoardQuality();
$("boardQuality").onchange=e=>{boardQuality=e.target.value;syncBoardQuality();try{localStorage.setItem("catan:board-quality",boardQuality)}catch{}updateBoardViewport(view?.game)};
window.addEventListener("blur",()=>{boardRightPress=lastBoardRightClick=null;if(drag){drag=null;finishBoardCamera()}});
document.addEventListener("visibilitychange",()=>{if(document.hidden){boardRightPress=lastBoardRightClick=null;if(drag){drag=null;finishBoardCamera()}}});
function setTableSidebar(open){$("table").classList.toggle("sidebar-open",open);$("toggleSidebar").setAttribute("aria-expanded",String(open));if(open)$("closeSidebar").focus();else if(matchMedia("(max-width:1100px)").matches)$("toggleSidebar").focus()}
$("toggleSidebar").onclick=()=>setTableSidebar(!$("table").classList.contains("sidebar-open"));
$("closeSidebar").onclick=()=>setTableSidebar(false);
function dismissTopLayer(e){
  if(e.key!=="Escape"||e.defaultPrevented||e.isComposing)return;
  if(!$("dialog").hidden){e.preventDefault();closeDialog()}
  else if(!$("eventNotice").hidden){e.preventDefault();dismissEventNotice()}
  else if(!$("mapPreviewCaption").hidden){e.preventDefault();clearMapPreview()}
  else if($("table").classList.contains("sidebar-open")){e.preventDefault();setTableSidebar(false)}
  else if(selectedType||selectedSource){e.preventDefault();const type=selectedType;selectedType=null;selectedSource=null;if(view?.game)renderGame();document.querySelector(`#actionTray [data-type="${type}"]`)?.focus()}
}
document.addEventListener("keydown",dismissTopLayer);
document.addEventListener("keydown",e=>{
  if(e.key!=="Tab"||e.defaultPrevented||$("dialog").hidden)return;
  const focusable=[...$("dialog").querySelectorAll("button:not(:disabled),input:not(:disabled),select:not(:disabled),[tabindex='0']")],first=focusable[0],last=focusable.at(-1);
  if(e.shiftKey&&document.activeElement===first){e.preventDefault();last?.focus()}
  else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first?.focus()}
});
const boardResizeObserver=new ResizeObserver(()=>updateBoardViewport(view?.game));
boardResizeObserver.observe($("boardViewport"));
let editTool="SETTLEMENT";
function hasCitiesKnights(){return [...(view?.expansions||[]),...(view?.game?.expansions||[])].includes("cities_knights")||view?.game?.barbarian!=null}
function boardEditTools(){let tools=["SETTLEMENT","CITY","ROAD"];if((view?.expansions||[]).includes("seafarers"))tools.push("SHIP");tools.push("remove_building","remove_route","robber");if((view?.expansions||[]).includes("seafarers"))tools.push("pirate");if(hasCitiesKnights())tools.push("BASIC","STRONG","MIGHTY","remove_knight","WALL","remove_wall");return tools}
async function testCommand(command,data={}){
  selectedType=null;selectedSource=null;const generation=sessionGeneration;let failure=null;
  const ok=await post("test",{command,...data},error=>{failure=error});
  if(generation!==sessionGeneration)return false;
  if(ok&&["edit","patch","apply","cancel","disable","restore"].includes(command))testFeedback=null;
  else if(failure&&view?.test?.editing&&["patch","apply"].includes(command))testFeedback={
    title:failure.status===400?(command==="apply"?"Position needs a fix":"Edit not applied"):"Could not confirm this edit",
    message:failure.message
  };
  renderTestFeedback();
  if(command==="disable"&&!view?.test?.enabled&&view?.bots_paused)await post("bots",{command:"resume"});
  return ok;
}
function renderTestFeedback(){
  const feedback=view?.test?.editing?testFeedback:null,panel=$("testFeedback"),status=$("status");
  if(panel){panel.hidden=!feedback;panel.textContent=feedback?`${feedback.title}. ${feedback.message}. Your draft is still open; fix the issue and try again.`:""}
  status.classList.toggle("test-invalid",!!feedback);
  if(view?.test?.editing){status.textContent=feedback?`${feedback.title}: ${feedback.message}`:view.is_host?"Editing position · choose a tool and click the board":"Host is editing · play paused";status.title=feedback?.message||""}
  else status.removeAttribute("title");
}
async function submitPositionDialog(button,command,data){
  if(button.disabled)return;
  const body=$("dialogBody"),generation=sessionGeneration;
  let error=body.querySelector(".position-error");
  if(!error){error=document.createElement("p");error.className="position-error";error.setAttribute("role","alert");button.before(error)}
  error.hidden=true;button.disabled=true;
  try{
    const ok=await testCommand(command,data);
    if(generation!==sessionGeneration||!body.contains(button))return;
    if(ok)closeDialog();
    else{error.textContent=testFeedback?`${testFeedback.title}. ${testFeedback.message}. Your entries are still here; correct them or close this dialog to edit the board.`:"Could not apply the edit. Check the connection and try again.";error.hidden=false;error.scrollIntoView({block:"nearest"})}
  }finally{button.disabled=false}
}
function testCaseDialog(mode){
  const importing=mode==="import",expectedRoom=room,generation=sessionGeneration;
  openDialog(importing?"Load test case":"Download test case",`<p class="test-file-warning"><strong>Private game data:</strong> this file contains every player's private hand, hidden cards and unexplored tiles. Share it only with people reviewing this test.</p>${importing?'<p>Loading replaces this game position and pauses bots. Use a file for the same map and player count; room seats stay connected.</p><label>Test-case JSON file<input id="testCaseFile" type="file" accept=".json,application/json"></label>':'<p>Save the exact position, pending choices and random state so you can reproduce this test later.</p>'}<p id="testCaseError" class="position-error" role="alert" hidden></p><button id="confirmTestCase" class="primary" ${importing?"disabled":""}>${importing?"Replace position from file":"Download private test case"}</button>`);
  const button=$("confirmTestCase"),error=$("testCaseError"),input=$("testCaseFile");
  if(input)input.onchange=()=>{button.disabled=!input.files.length;error.hidden=true};
  button.onclick=async()=>{
    if(button.disabled)return;button.disabled=true;error.hidden=true;
    const current=()=>generation===sessionGeneration&&room===expectedRoom&&$("dialogBody").contains(button);
    try{
      if(importing){
        const file=input.files[0];if(!file)throw Error("Choose a test-case JSON file.");
        if(file.size>900000)throw Error("Choose a test-case file smaller than 900 KB.");
        let snapshot;try{snapshot=JSON.parse(await file.text())}catch{throw Error("This file is not valid JSON. Choose an exported test-case file.")}
        if(!current())return;
        let failure=null;const ok=await post("test",{command:"import",snapshot},e=>{failure=e});
        if(!current())return;
        if(!ok)throw Error(failure?.message||"Could not load the test case. Check the connection and try again.");
        testFeedback=null;selectedType=null;selectedSource=null;closeDialog();toast("Test case loaded · bots paused");
      }else{
        const snapshot=await api(`/rooms/${expectedRoom}/test-case`);
        if(!current())return;
        const link=document.createElement("a"),fileURL=URL.createObjectURL(new Blob([JSON.stringify(snapshot)],{type:"application/json"}));
        link.href=fileURL;link.download=`seafarers-${expectedRoom}-test-case.json`;link.click();setTimeout(()=>URL.revokeObjectURL(fileURL),1000);closeDialog();toast("Private test case downloaded");
      }
    }catch(e){if(current()){error.textContent=e.message;error.hidden=false;error.scrollIntoView({block:"nearest"})}}
    finally{if(current())button.disabled=importing&&!input.files.length}
  };
}
function renderTestPanel(){
  let t=view.test||{},panel=$("testPanel");
  if(!view.is_host){panel.innerHTML=t.enabled?`<p class="test-banner">Test mode ${t.editing?"· host editing":"active"}</p>`:"";return}
  if(!t.enabled){panel.innerHTML='<button id="enableTest">Enable test mode</button>';$("enableTest").onclick=()=>testCommand("enable");return}
  let names=view.seats.map(s=>`<option value="${s.seat}" ${t.player===s.seat?"selected":""}>${esc(s.name)}</option>`).join("");
  panel.innerHTML=`<div class="test-banner"><strong>Test mode ${t.editing?"· editing":"· normal rules"}</strong></div><p id="testFeedback" class="position-error" role="alert" hidden></p>
    <label>View / play as<select id="testSeat">${names}</select></label>
    ${t.editing?`<label>Board tool<select id="editTool">${boardEditTools().map(k=>`<option ${editTool===k?"selected":""} value="${k}">${pretty(k)}</option>`).join("")}</select></label><p class="test-help">Choose a tool, then click the board. Costs and connection order are bypassed. New-island bonus VP is added through Set history; placing a piece here does not earn that bonus.</p><button id="editHand">Set ${hasCitiesKnights()?"hand":"resources"}</button><button id="editCards">Give / return ${hasCitiesKnights()?"progress":"development"} card</button><button id="editHistory">Set history</button><button id="applyTest" class="primary">Validate & play</button><button id="cancelTest">Cancel edits</button>`:
    `<button id="editTest">Edit position</button><button id="testRoll">Choose dice</button><button id="saveTest">Save checkpoint</button><button id="restoreTest" ${t.checkpoint?"":"disabled"}>Restore checkpoint</button><button id="disableTest">Disable test mode</button><p class="test-help">Checkpoints stay in this room until the server restarts. Disabling resumes normal play and bots.</p>`}`;
  if(!hasCitiesKnights()){
    panel.insertAdjacentHTML("beforeend",`<div class="test-case-files"><strong>Test case files</strong><p class="test-help">Includes every player's private hand. ${t.editing?"Apply or cancel edits before saving or loading.":"Save an exact position for another test session."}</p><button id="exportTestCase" ${t.editing?"disabled":""}>Download test case</button><button id="importTestCase" ${t.editing?"disabled":""}>Load test case</button></div>`);
    $("exportTestCase").onclick=()=>testCaseDialog("export");$("importTestCase").onclick=()=>testCaseDialog("import");
  }
  $("testSeat").onchange=e=>testCommand("seat",{player:+e.target.value});
  if(t.editing){
    $("editTool").onchange=e=>{editTool=e.target.value;renderGame()};
    $("editHand").onclick=editHand;$("editCards").onclick=editCards;$("editHistory").onclick=editHistory;
    $("cancelTest").onclick=()=>testCommand("cancel");
    $("applyTest").onclick=()=>{openDialog("Validate & play",`<p>Start a fresh turn for ${esc(view.seats[t.player].name)}. Pending choices and turn restrictions reset. Existing island bonuses are preserved; new pieces do not earn bonuses. When skipping setup, placed buildings define home islands.</p><label>Start at<select id="testPhase"><option value="action">Action phase</option><option value="roll">Before roll</option></select></label><p>A checkpoint is saved after validation. Bots stay paused.</p><button id="applyPosition" class="primary">Apply position</button>`);$("applyPosition").onclick=e=>submitPositionDialog(e.currentTarget,"apply",{player:t.player,phase:$("testPhase").value})};
  }else{
    for(let [id,command] of [["editTest","edit"],["saveTest","save"],["restoreTest","restore"],["disableTest","disable"]])$(id).onclick=()=>testCommand(command);
    $("testRoll").disabled=view.game.phase!=="roll"||view.game.current_player!==t.player;
    $("testRoll").onclick=()=>{openDialog("Choose dice",`<p>The normal production, discard and theft rules will resolve this roll.</p><label>Die 1<input id="testDie1" type="number" min="1" max="6" value="3"></label><label>Die 2<input id="testDie2" type="number" min="1" max="6" value="4"></label>${hasCitiesKnights()?'<label>Event die<select id="testEvent"><option>BARBARIAN</option><option>SCIENCE</option><option>TRADE</option><option>POLITICS</option></select></label>':""}<button id="rollChosen" class="primary">Roll</button>`);$("rollChosen").onclick=()=>{let data={die1:+$("testDie1").value,die2:+$("testDie2").value};if(hasCitiesKnights())data.event=$("testEvent").value;closeDialog();testCommand("roll",data)}};
  }
  $("botToggle").disabled=$("botStep").disabled=t.editing;
  renderTestFeedback();
}
function editHand(){
  let commodities=view.game.you.commodities||{};openDialog("Set hand",`<p>Resources transfer to/from the bank; total supply stays at 19 of each.${hasCitiesKnights()?" Commodity supply stays at 12 each.":""}</p>${Object.entries(view.game.you.resources).map(([r,n])=>`<label>${pretty(r)}<input class="test-resource" data-resource="${r}" type="number" min="0" max="19" value="${n}"></label>`).join("")}${Object.entries(commodities).map(([c,n])=>`<label>${pretty(c)}<input class="test-commodity" data-commodity="${c}" type="number" min="0" max="12" value="${n}"></label>`).join("")}<button id="setHand" class="primary">Set hand</button>`);
  $("setHand").onclick=e=>{let resources=Object.fromEntries([...document.querySelectorAll(".test-resource")].map(e=>[e.dataset.resource,+e.value])),data={kind:"hand",player:view.test.player,resources};if(hasCitiesKnights())data.commodities=Object.fromEntries([...document.querySelectorAll(".test-commodity")].map(e=>[e.dataset.commodity,+e.value]));return submitPositionDialog(e.currentTarget,"patch",data)};
}
function editCards(){
  let progress=["ALCHEMIST","CRANE","ENGINEER","INVENTOR","IRRIGATION","MEDICINE","MINING","PRINTER","ROAD_BUILDING","SMITH","COMMERCIAL_HARBOR","MASTER_MERCHANT","MERCHANT","MERCHANT_FLEET","RESOURCE_MONOPOLY","TRADE_MONOPOLY","BISHOP","CONSTITUTION","DESERTER","DIPLOMAT","INTRIGUE","SABOTEUR","SPY","WARLORD","WEDDING"],cards=hasCitiesKnights()?progress:["KNIGHT","VICTORY_POINT","ROAD_BUILDING","YEAR_OF_PLENTY","MONOPOLY"];openDialog(hasCitiesKnights()?"Progress cards":"Development cards",`<label>Card<select id="testCard">${cards.map(c=>`<option value="${c}">${pretty(c)}</option>`).join("")}</select></label><label>Move card<select id="cardDestination"><option value="ready">Deck → playable hand</option>${hasCitiesKnights()?"":'<option value="new">Deck → bought this turn</option>'}<option value="return">Hand → deck</option></select></label><button id="setCard" class="primary">Move one card</button>`);
  $("setCard").onclick=e=>{let card=$("testCard").value,destination=$("cardDestination").value,kind=hasCitiesKnights()?"progress_card":"card";return submitPositionDialog(e.currentTarget,"patch",{kind,player:view.test.player,card,destination})};
}
function editHistory(){
  let h=view.test.history,improvements=h.improvements||{};
  openDialog("Player history",`<p>These facts cannot be inferred from the board. Available island IDs: ${(view.test.islands||[]).map(esc).join(", ")}.</p><label>Played development knights<input id="playedKnights" type="number" min="0" max="14" value="${h.played_knights??0}"></label><p>New-island bonus VP is not awarded by placing pieces in the editor. Enter the total bonus already earned below, and keep home/previously settled islands consistent with that history.</p><label>Earned island bonus points<input id="islandPoints" type="number" min="0" max="100" value="${h.island_points??0}"></label><label>Home islands (comma separated)<input id="homeIslands" value="${esc((h.home_islands||[]).join(","))}"></label><label>Previously settled islands (comma separated)<input id="settledIslands" value="${esc((h.settled_islands||[]).join(","))}"></label>${hasCitiesKnights()?`<fieldset><legend>Cities & Knights</legend>${["SCIENCE","TRADE","POLITICS"].map(track=>`<label>${pretty(track)} improvement<input class="test-improvement" data-track="${track}" type="number" min="0" max="5" value="${improvements[track]??0}"></label>`).join("")}<label>Defender victory points<input id="defenderPoints" type="number" min="0" max="100" value="${h.defender_points??0}"></label><label>Progress victory points<input id="progressVP" type="number" min="0" max="5" value="${h.progress_vp??0}"></label></fieldset>`:""}<button id="setHistory" class="primary">Set history</button>`);
  $("setHistory").onclick=e=>{let data={played_knights:+$("playedKnights").value,island_points:+$("islandPoints").value,home_islands:$("homeIslands").value.split(",").map(x=>x.trim()).filter(Boolean),settled_islands:$("settledIslands").value.split(",").map(x=>x.trim()).filter(Boolean)};if(hasCitiesKnights()){data.improvements=Object.fromEntries([...document.querySelectorAll(".test-improvement")].map(e=>[e.dataset.track,+e.value]));data.defender_points=+$("defenderPoints").value;data.progress_vp=+$("progressVP").value}return submitPositionDialog(e.currentTarget,"patch",{kind:"history",player:view.test.player,...data})};
}
const retryDelay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function restoreSavedSession(code,attempts=3,delayMs=350){let savedToken=localStorage.getItem(`seafarers:${code}`);if(!savedToken){$("joinCode").value=code;selectLandingTab("join");return}sessionGeneration++;let generation=sessionGeneration;room=code;token=savedToken;view=null;for(let attempt=0;attempt<attempts;attempt++){try{return enter(await api(`/rooms/${code}`,{},savedToken))}catch(error){if(generation!==sessionGeneration)return;if(error.status===403||error.status===404)return terminalSession(error,code,savedToken,generation);if(attempt+1<attempts)await retryDelay(delayMs*(attempt+1))}}if(generation===sessionGeneration&&room===code&&token===savedToken)showReconnect(code)}
$("reconnectBtn").onclick=async()=>{$("reconnectBtn").disabled=true;$("reconnectBtn").textContent="Reconnecting…";try{await restoreSavedSession(room,3,350)}finally{$("reconnectBtn").disabled=false;$("reconnectBtn").textContent="Reconnect"}};
$("leaveReconnect").onclick=()=>{let code=room;abandonReconnect();$("joinCode").value=code;selectLandingTab("join")};
(async()=>{let code=location.hash.slice(1).toUpperCase();if(code)await restoreSavedSession(code)})();

$("heroIsland").innerHTML=CatanArt.svg("forest")+CatanArt.svg("mountains")+CatanArt.svg("fields");
