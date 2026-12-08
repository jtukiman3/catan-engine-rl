/* Shared polygon models: game illustrations, studio previews and OBJ export. */
(function(global){
'use strict';
const terrains={forest:['Pinewood','#367b62'],pasture:['Meadow','#8cbf74'],fields:['Harvest','#d9ad53'],hills:['Clay quarry','#be745b'],mountains:['High peaks','#758b98'],desert:['Dunes','#d8ba83'],gold:['Gold reef','#dab84f'],sea:['Open water','#318f9e']};
const pieces=['settlement','city','road','ship','robber','pirate'];
const ownershipColors={'#e9785c':'#d25d43','#55a9d1':'#287bb8','#e5b74f':'#d88e20','#83b488':'#307b57','#b08cdb':'#8853b3','#d0b8a0':'#88634e'};
function pieceColor(color){return ownershipColors[String(color).toLowerCase()]||color;}
function harborColor(resource){return {BRICK:'#a94d3b',LUMBER:'#245e47',WOOL:'#557b37',GRAIN:'#b47716',ORE:'#4c6572'}[resource]||'#315c91';}
function shade(color,amount){const parts=color.match(/\w\w/g).map(h=>Math.round(parseInt(h,16)*amount));return '#'+parts.map(n=>Math.min(255,n).toString(16).padStart(2,'0')).join('');}
// City-improvement track colors (match the .track-* rules in fixes.css).
const trackColors={SCIENCE:'#56a36f',TRADE:'#e5bb3d',POLITICS:'#4f72a5'};
function trackColor(track){return trackColors[String(track).toUpperCase()]||'#e5bb3d';}
function model(kind,color='#e9785c',tile=true,track=''){
 if(pieces.includes(kind)||['wall','knight','metropolis'].includes(kind))color=pieceColor(color);
 const faces=[];let part=0;
 const face=(v,c,over)=>{const f={v,c,part};if(over)f.over=over;faces.push(f);return f;};
 // A flat door or window drawn just after the wall it sits on, at every camera angle.
 function panel(wall,cx,y,z,w,h,c){const s=Math.sign(y-wall.v[0][1])||1,xs=s>0?[cx+w/2,cx-w/2]:[cx-w/2,cx+w/2];face([[xs[0],y,z],[xs[1],y,z],[xs[1],y,z+h],[xs[0],y,z+h]],c,wall);}
 function prism(x,y,z,r,h,n,c,phase=0){const a=Array.from({length:n},(_,i)=>[x+r*Math.cos(i*2*Math.PI/n+phase),y+r*Math.sin(i*2*Math.PI/n+phase),z]);const b=a.map(p=>[p[0],p[1],z+h]);face([...a].reverse(),c);face(b,c);a.forEach((p,i)=>face([p,a[(i+1)%n],b[(i+1)%n],b[i]],c));}
 function box(x,y,z,w,d,h,c){const a=[[x-w/2,y-d/2,z],[x+w/2,y-d/2,z],[x+w/2,y+d/2,z],[x-w/2,y+d/2,z]];const b=a.map(p=>[p[0],p[1],z+h]);return [face([...a].reverse(),c),face(b,c),...a.map((p,i)=>face([p,a[(i+1)%4],b[(i+1)%4],b[i]],c))];}
 function cone(x,y,z,r,h,n,c,phase=0){const a=Array.from({length:n},(_,i)=>[x+r*Math.cos(i*2*Math.PI/n+phase),y+r*Math.sin(i*2*Math.PI/n+phase),z]);a.forEach((p,i)=>face([p,a[(i+1)%n],[x,y,z+h]],c));face([...a].reverse(),c);}
 // Gable roof with its ridge along y: gable ends face front and back.
 function gable(x,y,z,hw,hd,h){const t=z+h;face([[x-hw,y-hd,z],[x+hw,y-hd,z],[x,y-hd,t]],shade(color,1.12));face([[x-hw,y+hd,z],[x,y+hd,t],[x+hw,y+hd,z]],color);face([[x-hw,y-hd,z],[x,y-hd,t],[x,y+hd,t],[x-hw,y+hd,z]],shade(color,.72));face([[x,y-hd,t],[x+hw,y-hd,z],[x+hw,y+hd,z],[x,y+hd,t]],color);}
 function house(x,y,s){box(x,y,-.8*s,21*s,18*s,2*s,'#2c454b');const walls=box(x,y,0,19*s,16*s,16*s,'#eee1bd');box(x,y,15*s,24*s,20*s,1.6*s,'#fff3ce');gable(x,y,16.6*s,12*s,10*s,12.4*s);panel(walls[4],x,y+8*s+.25,0,5*s,10*s,color);for(const dx of [-9.6,9.6])for(const dy of [-8.1,8.1])box(x+dx*s,y+dy*s,0,.9*s,.9*s,15*s,'#52615a');}
 if(terrains[kind]){
  if(tile){prism(0,0,-7,50,7,6,'#284c50');prism(0,0,0,50,1,6,terrains[kind][1]);}
  if(kind==='forest')for(const [x,y,s] of [[-22,-12,1],[3,-22,.8],[24,0,.85],[-13,18,.8],[12,20,.65]]){part++;prism(x,y,1,2,10,5,'#66503b');cone(x,y,7,12*s,25*s,5,'#205847');cone(x,y,18,9*s,20*s,5,'#4a9870');}
  if(kind==='mountains'){part=1;cone(-15,0,1,25,40,5,'#687d89');part=2;cone(16,9,1,23,31,5,'#92a4ac');part=1;cone(-15,0,29,7.5,12,5,'#f4f3db');part=2;cone(16,9,25,5,7,5,'#f4f3db');}
  if(kind==='hills'){for(const [x,y,r,h] of [[-18,-5,23,19],[16,9,24,24],[2,-22,17,13]]){part++;cone(x,y,1,r,h,6,'#c68161');}for(let i=0;i<5;i++){part++;box(-22+i*9,34.5,1,8,7,5,'#e6a07a');}}
  if(kind==='fields'){for(let row=-2;row<=2;row++)for(let j=-2;j<=2;j++){let x=j*12,y=row*10;if(Math.abs(x)<14&&Math.abs(y)<14)continue;part++;box(x,y,1,8,7,2,'#b8873b');prism(x,y,3,1,9,4,'#fae39b');cone(x,y,9,3,7,4,'#f5d476');}}
  if(kind==='pasture'){for(const [x,y] of [[-20,-12],[17,-3],[-3,22]]){part++;prism(x,y,1,9,7,7,'#f5efd9');box(x+8,y,3,6,5,5,'#555655');for(let i of [-4,4])box(x+i,y-3,1,2,2,3,'#555655');}for(let i=0;i<8;i++){part++;cone(Math.cos(i*2)*32,Math.sin(i*2)*30,1,3,6,4,'#537e4d');}}
  if(kind==='desert'){part=1;cone(-14,4,1,28,12,6,'#edce96');part=2;cone(19,-8,1,23,10,6,'#cba36f');part=3;prism(12,19,1,3,15,5,'#548775');box(17,19,8,10,4,3,'#548775');}
  if(kind==='gold'){part=1;cone(0,0,1,30,16,6,'#7d8274');for(const [x,y,h] of [[-13,0,21],[4,8,28],[17,-8,18]]){part++;prism(x,y,7,5,h,5,'#f2c64e');cone(x,y,7+h,5,6,5,'#ffe9a0');}}
  if(kind==='sea')for(let row=-1;row<=1;row++)for(let j=-1;j<=1;j++){part++;box(j*22+row*3,row*19,1,12,1.5,.5,'#79c7c7');}
 }else if(kind==='settlement')house(0,0,1);
 else if(kind==='city'){box(0,1,-1,36,26,2,'#2c454b');const hall=box(0,1,0,34,24,19,'#d8d4b6');box(0,1,18,36,26,2,'#fff0ce');box(0,1,20,32,22,1.5,color);const tower=box(-10,-3,19,14,15,17,'#eee1bd');box(-10,-3,35,18,18,1.5,'#fff3ce');gable(-10,-3,36.5,9,9,10);panel(tower[2],-10,-10.75,23,5,8,color);panel(hall[4],-8,13.25,0,7,12,color);panel(hall[4],10,13.25,7,5,6,color);}
 else if(kind==='metropolis'){
  // A wider city hall around a tall crenellated keep: player roofs, and a
  // pennant plus a hanging banner in the improvement track's color.
  const flag=trackColor(track);
  box(0,1,-1,44,30,2,'#2c454b');const hall=box(0,2,0,40,24,16,'#d8d4b6');box(0,2,15,42,26,2,'#fff0ce');
  for(const x of [-12.5,12.5])gable(x,2,17,7.5,12,9);
  const keep=box(0,0,17,15,15,22,'#eee1bd');box(0,0,38,19,19,2,'#fff3ce');
  for(const [dx,dy] of [[-7,-7],[7,-7],[7,7],[-7,7]])box(dx,dy,40,5,5,4,'#eee1bd');
  cone(0,0,40,8.5,17,4,color,Math.PI/4);prism(0,0,56,.8,13,4,'#76553b');
  face([[0,0,71],[18,0,66.5],[0,0,61]],flag);
  panel(keep[4],0,7.75,21,7,13,flag);panel(hall[4],0,14.25,0,7,12,shade(color,.8));
  for(const x of [-13,13])panel(hall[4],x,14.25,6,5,6,color);
 }
 else if(kind==='wall'){for(const y of [-19,19]){box(0,y,0,46,5,13,color);for(let x=-20;x<=20;x+=10)box(x,y,13,6,5,5,color);}for(const x of [-21,21])box(x,0,0,5,38,13,color);}
 else if(kind==='knight'){prism(0,0,0,13,4,12,color);cone(0,0,4,10,21,6,color);prism(0,0,24,6,8,8,'#e7dbc1');cone(0,0,31,8,9,6,color);}
 else if(kind==='road'){box(0,0,0,31,11,1.5,'#29444c');box(0,0,1.5,30,10,1,'#fff0ce');box(0,0,2.5,28,8,4.5,color);box(0,0,7,24,3,1,shade(color,1.18));}
 else if(kind==='ship'||kind==='pirate'){const hull=kind==='pirate'?'#394b59':color;const base=[[-22,-7,2],[12,-8,2],[25,0,2],[12,8,2],[-22,7,2],[-27,0,2]],top=base.map(p=>[p[0],p[1],11]);face(top,'#fff1cc');face(top.map(p=>[p[0]*.91,p[1]*.8,p[2]+.4]),hull);base.forEach((p,i)=>face([p,base[(i+1)%6],top[(i+1)%6],top[i]],hull));box(-3,0,11,29,10,2,'#c3a175');prism(0,0,12,1,34,6,'#76553b');face([[2,0,16],[2,0,42],[21,0,17]],kind==='pirate'?'#273745':'#fff1cb');face([[2,-.1,16],[2,-.1,28],[13,-.1,17]],hull);face([[-2,0,17],[-2,0,36],[-17,0,17]],'#fff1cb');face([[0,0,47],[15,0,43],[0,0,38]],hull);}
 else if(kind==='robber'){prism(0,0,0,12,4,8,'#253a46');cone(0,0,4,11,27,8,'#394c59');prism(0,0,23,6,8,8,'#d4ab80');cone(0,0,29,10,10,8,'#253a46');}
 return kind==='ship'?faces.map(f=>({v:f.v.map(p=>p.map(n=>n*.78)),c:f.c})):faces;
}
function projected(faces,yaw=-.45,tilt=.65){const cy=Math.cos(yaw),sy=Math.sin(yaw),ct=Math.cos(tilt),st=Math.sin(tilt);const rotate=p=>{let x=p[0]*cy-p[1]*sy,y=p[0]*sy+p[1]*cy;return [x,y*st-p[2]*ct,y*ct+p[2]*st]};const out=faces.map(f=>{const v=f.v.map(rotate),a=v[0],b=v[1],c=v[2],u=b.map((n,i)=>n-a[i]),w=c.map((n,i)=>n-a[i]),normal=[u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]],len=Math.hypot(...normal)||1;let light=.72+.28*Math.abs((normal[0]*-.4+normal[1]*-.7+normal[2]*.6)/len);const rgb=f.c.match(/\w\w/g).map(h=>Math.min(255,Math.round(parseInt(h,16)*light)));return {v,c:`rgb(${rgb.join(',')})`,part:f.part,depth:v.reduce((s,p)=>s+p[2],0)/v.length};});const index=new Map(faces.map((f,i)=>[f,i]));out.forEach((o,i)=>{const wall=index.get(faces[i].over);if(wall!==undefined){o.depth=out[wall].depth;o.layer=1;}});// Terrain props (part>0) stand on the tile (part 0): order whole props by their mean depth,
 // so a large dune face cannot paint over a cactus that stands in front of it.
 const parts=new Map();for(const o of out)if(o.part){const g=parts.get(o.part)||{sum:0,n:0};g.sum+=o.depth;g.n++;parts.set(o.part,g);}
 const group=o=>o.part?parts.get(o.part).sum/parts.get(o.part).n:-Infinity;
 return out.sort((a,b)=>group(a)-group(b)||a.depth-b.depth||(a.layer||0)-(b.layer||0));}
function paths(faces,yaw=-.45,tilt=.65){return projected(faces,yaw,tilt).map(f=>`<polygon points="${f.v.map(p=>`${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ')}" fill="${f.c}" stroke="${f.c}" stroke-width=".35" stroke-linejoin="round"/>`).join('');}
function svg(kind,color){return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-65 -65 130 115" role="img" aria-label="${kind}">${paths(model(kind,color))}</svg>`;}
// Normal-board illustration layout. Visual clearance is independent of game
// vertices/edges, so smaller artwork never changes placement or hit targets.
const boardSizes={settlement:.72,city:.65,wall:.65,knight:.68,terrain:.78,number:16};
const boardArtCache=new Map(),terrainPartCache=new Map();
function boundsOf(points){return {left:Math.min(...points.map(p=>p[0])),right:Math.max(...points.map(p=>p[0])),top:Math.min(...points.map(p=>p[1])),bottom:Math.max(...points.map(p=>p[1]))};}
function intersects(a,b,pad=0){return a.left<b.right+pad&&a.right>b.left-pad&&a.top<b.bottom+pad&&a.bottom>b.top-pad;}
function translatedBounds(bounds,x,y){return {left:bounds.left+x,right:bounds.right+x,top:bounds.top+y,bottom:bounds.bottom+y};}
function convexHull(points){
 const ps=points.slice().sort((a,b)=>a[0]-b[0]||a[1]-b[1]),cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
 const half=vertices=>{const out=[];for(const p of vertices){while(out.length>1&&cross(out.at(-2),out.at(-1),p)<=1e-7)out.pop();out.push(p);}return out;};
 return [...half(ps).slice(0,-1),...half(ps.slice().reverse()).slice(0,-1)];
}
function boardBuilding(piece,color,walled=false,track=''){
 const kind=String(piece.kind).toLowerCase(),key=JSON.stringify([kind,color,walled,track]);
 if(boardArtCache.has(key))return boardArtCache.get(key);
 const settlement=kind==='settlement',metropolis=kind==='metropolis',scale=settlement?boardSizes.settlement:boardSizes.city;
 const faces=model(settlement?'settlement':metropolis?'metropolis':'city',color,true,track);
 const points=projected(faces).flatMap(f=>f.v.map(p=>[p[0]*scale,p[1]*scale]));
 const rx=settlement?12:metropolis?17:15,ry=settlement?6.5:metropolis?9:8;for(let i=0;i<16;i++)points.push([rx*Math.cos(i*Math.PI/8),3+ry*Math.sin(i*Math.PI/8)]);
 let body=`<ellipse class="piece-plinth" cy="3" rx="${rx}" ry="${ry}" fill="${pieceColor(color)}"/><g class="island-art" transform="scale(${scale})">${paths(faces)}</g>`;
 if(walled){const walls=model('wall',color);points.push(...projected(walls).flatMap(f=>f.v.map(p=>[p[0]*boardSizes.wall,p[1]*boardSizes.wall])));body=`<g class="city-wall"><g transform="scale(${boardSizes.wall})">${paths(walls)}</g></g>`+body;}
 const result={svg:body,bounds:boundsOf(points),outline:convexHull(points)};boardArtCache.set(key,result);return result;
}
function boardKnight(color,active,level){return `<g transform="translate(-15 -19) scale(${boardSizes.knight})">${knightBadge(color,active,level)}</g>`;}
function knightOutline(){
 const points=[[3,7],[22,2],[41,7],[41,25],[37,36],[22,48],[7,36],[3,25]];
 for(let i=0;i<16;i++)points.push([36+10*Math.cos(i*Math.PI/8),42+10*Math.sin(i*Math.PI/8)]);
 return convexHull(points.map(p=>[p[0]*boardSizes.knight-15,p[1]*boardSizes.knight-19]));
}
function segmentBox(a,b,box,pad=0){
 let from=0,to=1;
 for(const [origin,delta,min,max] of [[a.x,b.x-a.x,box.left-pad,box.right+pad],[a.y,b.y-a.y,box.top-pad,box.bottom+pad]]){
  if(Math.abs(delta)<1e-8){if(origin<min||origin>max)return null;continue;}
  const first=(min-origin)/delta,last=(max-origin)/delta;from=Math.max(from,Math.min(first,last));to=Math.min(to,Math.max(first,last));if(from>to)return null;
 }
 return [from,to];
}
function segmentOutline(a,b,outline,pad){
 let from=0,to=1;
 for(let i=0;i<outline.length;i++){
  const v=outline[i],w=outline[(i+1)%outline.length],dx=w[0]-v[0],dy=w[1]-v[1];
  const value=dx*(a.y-v[1])-dy*(a.x-v[0])+pad*Math.hypot(dx,dy),change=dx*(b.y-a.y)-dy*(b.x-a.x);
  if(Math.abs(change)<1e-8){if(value<0)return null;continue;}
  const t=-value/change;if(change>0)from=Math.max(from,t);else to=Math.min(to,t);if(from>to)return null;
 }
 return [from,to];
}
function boardLayout(game,colors){
 const l=game.layout,obstacles=[],buildings=new Map(),walls=new Set(Array.isArray(game.walls)?game.walls:Object.keys(game.walls||{}));
 for(const [id,piece] of Object.entries(game.buildings||{})){
  const p=l.vertices[id];if(!p)continue;
  const art=boardBuilding(piece,colors[piece.owner],walls.has(id),game.metropolis_tracks?.[id]||'');
  buildings.set(id,art);obstacles.push({...translatedBounds(art.bounds,p.x,p.y),outline:art.outline.map(v=>[v[0]+p.x,v[1]+p.y]),kind:'building',id});
 }
 for(const [id,knight] of Object.entries(game.knights||{})){
  const p=l.vertices[id];if(p&&!buildings.has(id)){const outline=knightOutline();obstacles.push({...translatedBounds(boundsOf(outline),p.x,p.y),outline:outline.map(v=>[v[0]+p.x,v[1]+p.y]),kind:'knight',id});}
 }
 for(const [id,kind] of [[game.robber_hex,'robber'],[game.pirate_hex,'pirate']]){
  const h=l.hexes[id];if(!h)continue;
  obstacles.push({left:h.x-24,right:h.x+34,top:h.y-25,bottom:h.y+35,kind,id});
 }
 const routes=new Map();
 for(const [id,piece] of Object.entries(game.routes||{})){
  const edge=l.edges[id];if(!edge)continue;const a=l.vertices[edge.a],b=l.vertices[edge.b];if(!a||!b)continue;
  const dx=b.x-a.x,dy=b.y-a.y,length=Math.hypot(dx,dy);
  // Keep the center of the edge whenever possible. Crowded C&K junctions
  // may need a small sideways inset to preserve a readable owned segment.
  const lane=offset=>{
   const shift={x:-dy/length*offset,y:dx/length*offset},from={x:a.x+shift.x,y:a.y+shift.y},to={x:b.x+shift.x,y:b.y+shift.y};
   let intervals=[[.16,.84]];
   for(const box of obstacles){const blocked=box.outline?segmentOutline(from,to,box.outline,8):segmentBox(from,to,box,8);if(!blocked)continue;
    intervals=intervals.flatMap(([start,end])=>blocked[1]<=start||blocked[0]>=end?[[start,end]]:[[start,Math.min(end,blocked[0])],[Math.max(start,blocked[1]),end]].filter(([x,y])=>y-x>.015));
   }
   intervals.sort((x,y)=>(y[1]-y[0])-(x[1]-x[0]));
   const interval=intervals[0];return {interval,shift,offset,length:interval?(interval[1]-interval[0])*length:0};
  };
  // Roads always span the same centered stretch of their edge; buildings and
  // knights are painted afterwards and cover the ends, as on the real board.
  let chosen=piece.kind==='SHIP'?lane(0):{interval:[.12,.88],shift:{x:0,y:0},offset:0,length:.76*length};
  if(chosen.length<12){
   for(const offset of [6,-6,10,-10,14,-14,18,-18]){const candidate=lane(offset);if(candidate.length>chosen.length)chosen=candidate;if(chosen.length>=12)break;}
  }
  const {interval,shift}=chosen,at=t=>({x:a.x+dx*t+shift.x,y:a.y+dy*t+shift.y});
  if(!interval){routes.set(id,{svg:'',segments:[],hidden:true});continue;}
  const start=at(interval[0]),end=at(interval[1]),center=at((interval[0]+interval[1])/2),color=pieceColor(colors[piece.owner]);
  let body;
  if(piece.kind==='SHIP'){
   let angle=Math.atan2(dy,dx);if(angle>Math.PI/2)angle-=Math.PI;if(angle<-Math.PI/2)angle+=Math.PI;
   const scale=Math.min(.64,(interval[1]-interval[0])*length/41);
   body=`<g class="island-art" transform="translate(${center.x} ${center.y}) rotate(${angle*180/Math.PI}) scale(${scale})">${paths(model('ship',colors[piece.owner]),0,.65)}</g>`;
  }else{
   // A pale rim separates every owner color from both terrain and tile seams.
   // The shadow is painted here: an SVG filter's default region is the bare
   // line's box, which slices the stroke off near-vertical roads.
   const d=`M${start.x} ${start.y}L${end.x} ${end.y}`;
   body=`<g class="road-art" fill="none" stroke-linecap="round"><path d="${d}" stroke="#10262b" stroke-opacity=".32" stroke-width="15" transform="translate(0 2)"/><path d="${d}" stroke="#29444c" stroke-width="14"/><path d="${d}" stroke="#fff0ce" stroke-width="11.5"/><path d="${d}" stroke="${color}" stroke-width="8.5"/><path d="${d}" stroke="${shade(color,1.18)}" stroke-width="1.3" transform="translate(0 -1)"/></g>`;
  }
  routes.set(id,{svg:body,start,end,center,offset:chosen.offset,length:chosen.length,segments:[[start,end]],bounds:{left:Math.min(start.x,end.x)-7,right:Math.max(start.x,end.x)+7,top:Math.min(start.y,end.y)-7,bottom:Math.max(start.y,end.y)+7}});
 }
 return {obstacles,buildings,routes};
}
function terrainParts(kind){
 if(terrainPartCache.has(kind))return terrainPartCache.get(kind);
 const groups=new Map();
 for(const f of model(kind,undefined,false)){if(!groups.has(f.part))groups.set(f.part,[]);groups.get(f.part).push(f);}
 // Paint far props first; index stays the prop's identity for clearing and markup.
 const result=[...groups.values()].map((faces,index)=>{const shown=projected(faces,0,1.05),points=shown.flatMap(f=>f.v.map(p=>[p[0]*boardSizes.terrain,p[1]*boardSizes.terrain]));return {index,svg:paths(faces,0,1.05),bounds:boundsOf(points),depth:shown.reduce((n,f)=>n+f.depth,0)/shown.length};}).sort((a,b)=>a.depth-b.depth);
 terrainPartCache.set(kind,result);return result;
}
function boardTerrain(h,layout){
 const kept=[],cleared=[];
 for(const part of terrainParts(h.terrain)){const index=part.index;
  const bounds=translatedBounds(part.bounds,h.x,h.y);
  const number=h.number&&Math.hypot(Math.max(bounds.left-h.x,h.x-bounds.right,0),Math.max(bounds.top-h.y,h.y-bounds.bottom,0))<boardSizes.number+2;
  const piece=layout.obstacles.some(b=>intersects(bounds,b,2));
  const route=[...layout.routes.values()].some(r=>r.bounds&&intersects(bounds,r.bounds,2)&&r.segments.some(([a,b])=>segmentBox(a,b,bounds,6)));
  if(number||piece||route)cleared.push(index);else kept.push({index,part});
 }
 return {svg:`<g class="island-art" transform="translate(${h.x} ${h.y}) scale(${boardSizes.terrain})">${kept.map(({index,part})=>`<g data-terrain-prop="${index}">${part.svg}</g>`).join('')}</g>`,kept:kept.map(p=>p.index),cleared};
}
const ports={port_any:['Free harbor',null],port_brick:['Clay wharf','BRICK'],port_lumber:['Timber dock','LUMBER'],port_wool:['Wool quay','WOOL'],port_grain:['Harvest pier','GRAIN'],port_ore:['Stone harbor','ORE']};
function harbor(resource,ratio=resource?2:3){
 const color=harborColor(resource);
 const icons={BRICK:'<path d="M-9 0L3-5 10-1-2 4Z" fill="#e8a17a"/><path d="M-9 0v6l7 4V4Z" fill="#ad5d48"/><path d="M-2 4L10-1v6l-12 5Z" fill="#cc7b59"/>',LUMBER:'<path d="M-8 2L4-6 10-2-2 7Z" fill="#ba915b"/><path d="M-8 2v5l6 4V7l12-9v5L-2 11" fill="#84623f"/><ellipse cx="-5" cy="6" rx="3" ry="4" fill="#e3bb7f"/><path d="M1-6l-6 8H7Z" fill="#255c47"/>',WOOL:'<path d="M-5 5v5m9-5v5" stroke="#43565a" stroke-width="2"/><path d="M-9 1q-3-6 3-6q3-5 7-1q7-2 8 4q4 6-3 7H-4q-7 0-5-5" fill="#fff4d5" stroke="#61764c" stroke-width=".9"/><ellipse cx="8" cy="3" rx="3" ry="4" fill="#43565a"/>',GRAIN:'<path d="M0 11V-7m0 11l-5-5m5 1l5-5m-5 2l-4-5m4 2l4-5" stroke="#8d601c" stroke-width="2.5" stroke-linecap="round"/>',ORE:'<path d="M-10 6l5-11 9-3 7 12-8 6Z" fill="#c4c4c0"/><path d="M-5-5L0 4-10 6m10-2l4-12 7 12-8 6Z" fill="#707070"/>',ANY:'<path d="M-6-5q0-7 6-7t6 6q0 4-6 6v4" fill="none" stroke="#31546a" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/><circle cy="10" r="2" fill="#31546a"/>'};
 return `<g class="harbor-art"><ellipse cy="22" rx="23" ry="5" fill="#102f4333"/><path d="M-27 20q5 3 10 0m32-1q5 3 10 0M-19 27q5 2 10 0m13 0q5 2 10 0" stroke="#a6e0d8" stroke-width="1" opacity=".65" fill="none"/><path d="M-14 3v19m28-19v19" stroke="#634933" stroke-width="3"/><path d="M-14 3v17m28-17v17" stroke="#c4a370" stroke-width="1"/><rect x="-20" y="-3" width="40" height="24" rx="4" fill="#573e32"/><rect x="-20" y="-5" width="40" height="24" rx="4" fill="#f4e5bc" stroke="#987950" stroke-width="1"/><path d="M-16-1H16M-16 15H16" stroke="#d6be91" stroke-width=".6"/><path d="M-23-7L0-16 23-7v5H-23Z" fill="${color}" stroke="#273e47" stroke-width="1.8"/><path d="M-23-7L0-16 23-7" stroke="#ffffff66" fill="none" stroke-width="1"/><rect x="-10" y="-34" width="20" height="23" rx="5" fill="#fff4d6" stroke="#293f47" stroke-width="1.5"/><g transform="translate(0 -23) scale(.75)">${icons[resource]||icons.ANY}</g><text x="0" y="6" style="font:700 15px Georgia,serif;fill:#334d50;text-anchor:middle;dominant-baseline:middle">${ratio}:1</text><circle cx="-16" cy="7" r="1" fill="#a78a59"/><circle cx="16" cy="7" r="1" fill="#a78a59"/></g>`;
}
function harborSvg(kind){return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-40 -42 80 80" role="img" aria-label="${ports[kind][0]}">${harbor(ports[kind][1])}</svg>`;}
function obj(kind,color){let lines=['# Catan Graphics Studio — Z-up, units arbitrary'],offset=1;for(const f of model(kind,color)){lines.push(...f.v.map(v=>'v '+v.join(' ')),'f '+f.v.map((_,i)=>offset+i).join(' '));offset+=f.v.length;}return lines.join('\n')+'\n';}
function knightStrength(level){return {BASIC:1,STRONG:2,MIGHTY:3}[String(level).toUpperCase()]||Math.max(1,Math.min(3,Number(level)||1));}
// One drawing supplies SVG pieces and the camera-facing WebGL atlas. Owner,
// strength and activity remain separate cues, even without color perception.
function knightShapes(color,active){color=pieceColor(color);return [
 {d:'M3 7 22 2 41 7V25Q41 39 22 48Q3 39 3 25Z',fill:color,stroke:'#172e38',width:2},
 {d:'M7 10 22 6 37 10V25Q37 36 22 43Q7 36 7 25Z',fill:active?'#fff4d8':'#293f4c',stroke:active?'#fffdf0':'#91a2aa',width:1},
 {d:'M16 18v-3a6 6 0 0 1 12 0v3l-3 3h-6Z',fill:active?'#506b76':'#b8c9d0'},
 {d:'M17 16h10',fill:'none',stroke:active?'#fff4d8':'#293f4c',width:2},
 {d:'M45 42a9 9 0 1 1-18 0a9 9 0 1 1 18 0',fill:active?'#236c5a':'#293f4c',stroke:'#fff4d8',width:2},
 {d:active?'m32 42 3 3 5-6':'M32 42h8',fill:'none',stroke:'#fff9e9',width:2.6}
];}
function knightBadge(color,active,level){return `${knightShapes(color,active).map(s=>`<path d="${s.d}" style="fill:${s.fill};stroke:${s.stroke||'none'};stroke-width:${s.width||0};stroke-linejoin:round;stroke-linecap:round"/>`).join('')}<text x="22" y="36" style="font:800 18px system-ui,sans-serif;fill:${active?'#203741':'#fff4d8'};stroke:none;text-anchor:middle">${knightStrength(level)}</text>`;}
function paintKnightBadge(ctx,color,active,level){
 for(const s of knightShapes(color,active)){const path=new Path2D(s.d);ctx.lineJoin='round';ctx.lineCap='round';if(s.fill!=='none'){ctx.fillStyle=s.fill;ctx.fill(path)}if(s.stroke){ctx.strokeStyle=s.stroke;ctx.lineWidth=s.width;ctx.stroke(path)}}
 ctx.fillStyle=active?'#203741':'#fff4d8';ctx.font='800 18px system-ui,sans-serif';ctx.textAlign='center';ctx.fillText(knightStrength(level),22,36);
}
global.CatanArt={terrains,pieces,ports,harbor,harborSvg,model,trackColor,projected,paths,svg,obj,knightStrength,knightBadge,paintKnightBadge,pieceColor,harborColor,boardSizes,boardBuilding,boardKnight,boardLayout,boardTerrain,terrainParts,segmentBox};
})(globalThis);

/* Pixel illustrations promoted from the HD-2D study into the live game.
   Self-contained canvas artwork: no demo, CDN, Three.js or room dependency. */
(function(global){
'use strict';
let seed=628;function random(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
const pick=a=>a[Math.floor(random()*a.length)],spriteCache=new Map();
function canvas(size,paint){const c=document.createElement('canvas');c.width=c.height=size;paint(c.getContext('2d'),size);return c;}
function rect(ctx,c,x,y,w,h){ctx.fillStyle=c;ctx.fillRect(Math.round(x),Math.round(y),Math.round(w),Math.round(h));}
function polygon(ctx,color,points){ctx.fillStyle=color;ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.closePath();ctx.fill();}
function lighten(color){return '#'+color.slice(1).match(/../g).map(h=>Math.round(parseInt(h,16)*.75+255*.25).toString(16).padStart(2,'0')).join('');}
function spriteArt(kind,color='#b96546'){
 const key=kind+color;if(spriteCache.has(key))return spriteCache.get(key);
 const c=canvas(64,(ctx)=>{
  if(kind==='tree'){
   rect(ctx,'#463f30',28,43,7,19);rect(ctx,'#83704b',29,43,2,17);rect(ctx,'#68634a',23,60,18,2);
   polygon(ctx,'#233e32',[[29,2],[36,5],[36,10],[41,10],[41,15],[46,15],[46,24],[51,24],[51,34],[48,34],[48,44],[40,44],[40,49],[23,49],[23,46],[14,46],[14,38],[10,38],[10,26],[15,26],[15,18],[22,18],[22,10],[27,10]]);
   polygon(ctx,'#416a42',[[29,5],[34,8],[34,14],[38,14],[38,20],[42,20],[42,29],[47,29],[47,34],[40,34],[40,40],[33,40],[33,44],[20,44],[20,38],[14,38],[14,28],[20,28],[20,20],[26,20],[26,12]]);
   polygon(ctx,'#709255',[[29,7],[32,7],[32,16],[36,16],[36,23],[27,23],[27,29],[19,29],[19,24],[24,24],[24,16],[29,16]]);
   for(let i=0;i<47;i++){let x=17+random()*24,y=18+random()*24;rect(ctx,pick(['#8ca665','#567c4b','#294c37']),x,y,2,1);}
  } else if(kind==='wheat'){
   for(let i=0;i<13;i++){const x=10+i*3.5,tip=20+(i*7)%14,lean=(i%4)-2,foot=60-i%3;
    polygon(ctx,'#827039',[[x,foot],[x+lean,tip+9],[x+lean+2,tip+9],[x+2,foot]]);
    polygon(ctx,'#d1ad55',[[x+1,foot],[x+lean+1,tip+8],[x+lean+2,tip+8],[x+2,foot]]);
    rect(ctx,'#f3d98a',x+lean,tip,2,12);
    for(let j=0;j<3;j++){rect(ctx,'#c69a45',x+lean-3,tip+2+j*3,3,2);rect(ctx,'#f4d88b',x+lean+2,tip+3+j*3,3,2);}
    rect(ctx,'#f9e5a2',x+lean,tip,2,2);
    polygon(ctx,'#b59a4d',[[x+1,51],[x-5,43+i%3],[x-3,49],[x+1,55]]);
   }
  } else if(kind==='harvest'){
   // Two bound square bales support a third; dark twine and pale cut ends
   // distinguish the stack from standing wheat without using player colors.
   function bale(x,y,w,h){
    rect(ctx,'#856337',x,y,w,h);
    rect(ctx,'#d1a34f',x+1,y+1,w-5,h-2);
    rect(ctx,'#b5893e',x+w-5,y+1,4,h-2);
    polygon(ctx,'#f0cf79',[[x,y],[x+4,y-5],[x+w,y-5],[x+w-4,y]]);
    rect(ctx,'#f8dfa0',x+4,y-5,w-5,1);
    for(let row=0;row<3;row++)for(let j=0;j<4;j++)rect(ctx,row%2?'#e7bf68':'#ba8b3c',x+2+j*5+(row%2),y+3+row*3,3,1);
    for(const dx of [6,w-8]){rect(ctx,'#715338',x+dx,y,2,h);polygon(ctx,'#9b7745',[[x+dx,y],[x+dx+4,y-5],[x+dx+6,y-5],[x+dx+2,y]]);rect(ctx,'#a08454',x+dx,y+1,1,h-2);}
   }
   bale(7,47,26,14);bale(31,48,23,13);bale(18,32,27,14);
   for(const [x,y,w] of [[9,62,7],[26,61,5],[45,62,9],[3,59,4]])rect(ctx,'#e7c875',x,y,w,1);
   // The wooden shaft leans against the stack; three steel tines read as a
   // tool, separate from the nearby knight's sword silhouette.
   polygon(ctx,'#574934',[[50,61],[47,25],[50,24],[53,61]]);
   polygon(ctx,'#c4a573',[[51,60],[48,26],[49,26],[52,60]]);
   polygon(ctx,'#424d43',[[47,28],[46,23],[42,22],[40,18],[40,10],[43,10],[43,18],[46,19],[46,8],[49,8],[49,19],[52,18],[52,10],[55,10],[55,19],[53,22],[50,23],[50,28]]);
   rect(ctx,'#d1d8ba',41,11,1,8);rect(ctx,'#d1d8ba',47,9,1,12);rect(ctx,'#d1d8ba',53,11,1,8);rect(ctx,'#a6b4a0',44,21,8,1);
  } else if(kind==='sheep'){
   rect(ctx,'#4e5143',15,47,3,13);rect(ctx,'#777b60',21,49,3,10);rect(ctx,'#4e5143',37,47,3,13);rect(ctx,'#777b60',43,48,3,11);
   polygon(ctx,'#aeb79b',[[9,40],[12,33],[18,30],[24,29],[29,31],[36,28],[43,30],[47,35],[48,44],[43,51],[37,53],[31,52],[25,54],[18,52],[12,48]]);
   for(const [x,y,w,h] of [[12,33,10,12],[19,30,12,15],[29,32,12,15],[37,32,8,12],[16,41,12,10],[27,43,12,8]])rect(ctx,'#e4e5cb',x,y,w,h);
   rect(ctx,'#fbf2d7',18,31,9,4);rect(ctx,'#fbf2d7',29,33,8,3);rect(ctx,'#c1c9ae',15,46,8,4);rect(ctx,'#c1c9ae',31,47,7,3);
   polygon(ctx,'#384638',[[44,32],[50,34],[54,40],[54,46],[47,48],[43,44]]);rect(ctx,'#697354',43,31,5,3);rect(ctx,'#697354',51,32,5,3);rect(ctx,'#efe3b7',49,36,2,2);rect(ctx,'#26392e',51,43,4,2);rect(ctx,'#c3cdb0',8,38,4,7);
  } else if(kind==='rock'){
   polygon(ctx,'#515e5b',[[6,61],[15,41],[24,15],[34,7],[46,25],[58,57],[58,62]]);
   polygon(ctx,'#859185',[[7,59],[24,17],[33,9],[31,40],[25,59]]);
   polygon(ctx,'#a8b0a0',[[25,17],[32,10],[33,30],[29,30],[29,44],[24,44]]);
   polygon(ctx,'#66746b',[[35,14],[48,35],[41,37],[42,51],[31,61],[32,40]]);
   polygon(ctx,'#d9d9bf',[[25,17],[32,9],[40,22],[35,20],[31,24],[28,20]]);
   for(let i=0;i<22;i++)rect(ctx,'#647567',18+random()*24,34+random()*21,2,2);
  } else if(kind==='brick'){
   // Small staggered stacks, with visible top faces and loose bricks.
   for(const [x,y] of [[14,52],[27,52],[40,52],[20,44],[33,44],[26,36]]){rect(ctx,'#643f32',x,y,13,8);rect(ctx,'#c37e54',x+1,y+2,10,5);polygon(ctx,'#dfab79',[[x,y],[x+3,y-3],[x+15,y-3],[x+12,y]]);rect(ctx,'#a05d40',x+11,y+1,2,6);rect(ctx,'#edbd8a',x+2,y+2,8,1);}
   rect(ctx,'#ac7250',10,59,9,3);rect(ctx,'#e5b080',11,58,8,2);rect(ctx,'#ac7250',47,60,9,3);rect(ctx,'#e5b080',48,59,8,2);
  } else if(kind==='kiln'){
   rect(ctx,'#5d4437',14,57,39,5);rect(ctx,'#7f4936',18,28,30,30);rect(ctx,'#b36d49',19,29,21,27);polygon(ctx,'#d9a16d',[[16,29],[22,24],[44,24],[50,29]]);
   rect(ctx,'#714333',23,8,10,18);rect(ctx,'#c18459',24,9,6,15);rect(ctx,'#5b4133',22,7,12,3);rect(ctx,'#dfaa74',23,6,10,2);
   for(let y=32;y<56;y+=6){rect(ctx,'#e0a575',19,y,20,1);for(let x=22+(y%12?5:0);x<44;x+=10)rect(ctx,'#784733',x,y+1,1,5);}
   polygon(ctx,'#56372b',[[25,55],[25,43],[29,38],[35,38],[39,43],[39,55]]);polygon(ctx,'#281f1c',[[27,55],[27,44],[30,41],[34,41],[37,44],[37,55]]);rect(ctx,'#b34e28',28,51,8,4);rect(ctx,'#ed9a40',29,52,6,2);rect(ctx,'#f6ce78',31,51,2,2);
   rect(ctx,'#d69a69',43,51,12,5);rect(ctx,'#854b36',44,53,11,4);rect(ctx,'#dfa776',47,59,10,2);
  } else if(kind==='wall'){
   polygon(ctx,'#54533e',[[3,49],[17,40],[50,40],[62,49],[58,62],[6,62]]);
   rect(ctx,'#c6ba92',7,49,51,10);rect(ctx,'#8b8d70',8,54,49,6);
   for(let x=7;x<58;x+=8){rect(ctx,'#e6d3a6',x,46,5,7);rect(ctx,'#626d58',x+5,50,2,9);}
  } else if(kind.startsWith('metropolis')){
   // A wide hall with two player-roofed wings around a tall crenellated keep;
   // the pennant and hanging banner carry the improvement track's color.
   const hi=lighten(color),flag=global.CatanArt?.trackColor?.(kind.split('-')[1])||'#e5bb3d';
   rect(ctx,'#514939',5,59,54,4);
   for(const x of [7,41]){
    rect(ctx,'#d9d0af',x,40,16,19);rect(ctx,'#ada990',x+12,40,4,19);
    polygon(ctx,'#433e35',[[x-3,41],[x+8,29],[x+19,41],[x+19,44],[x-3,44]]);polygon(ctx,color,[[x,40],[x+8,32],[x+16,40],[x+16,41],[x,41]]);rect(ctx,hi,x+5,36,6,1);
    rect(ctx,'#575747',x+5,47,5,6);rect(ctx,'#ffe0a0',x+6,48,3,4);
   }
   rect(ctx,'#44463b',21,21,22,38);rect(ctx,'#a4a68f',22,22,20,37);rect(ctx,'#dcd6b5',22,22,12,37);rect(ctx,'#7b7d65',22,36,20,2);
   for(const x of [21,28,35])rect(ctx,'#44463b',x,15,8,7);
   for(const x of [22,29,36])rect(ctx,'#dcd6b5',x,16,6,6);
   rect(ctx,'#7b7d65',21,21,22,2);
   polygon(ctx,'#44463b',[[23,19],[32,4],[41,19]]);polygon(ctx,color,[[25,18],[32,7],[39,18]]);rect(ctx,hi,30,11,3,1);rect(ctx,hi,28,14,5,1);
   rect(ctx,'#6b5a3f',31,0,2,8);polygon(ctx,'#34453c',[[33,0],[46,4],[33,8]]);polygon(ctx,flag,[[33,1],[43,4],[33,7]]);
   rect(ctx,'#34453c',27,25,10,13);rect(ctx,flag,28,25,8,11);polygon(ctx,'#a4a68f',[[29,37],[32,34],[35,37]]);rect(ctx,'#fff0c0',28,26,8,1);
   rect(ctx,'#453b30',27,46,10,13);rect(ctx,'#655743',28,47,8,12);rect(ctx,'#453b30',31,48,2,11);
  } else if(kind==='city'){
   const hi=lighten(color);
   // One hall and an attached tower: a city silhouette without three wings.
   rect(ctx,'#514939',13,59,39,4);rect(ctx,'#d9d0af',16,37,25,22);rect(ctx,'#ada990',33,37,8,22);
   polygon(ctx,'#433e35',[[12,38],[27,22],[43,37],[43,41],[12,41]]);polygon(ctx,color,[[15,37],[27,25],[40,37],[40,38],[15,38]]);rect(ctx,hi,23,30,10,1);rect(ctx,hi,19,34,18,1);
   rect(ctx,'#857356',18,41,2,18);rect(ctx,'#857356',34,41,2,18);rect(ctx,'#655743',26,47,7,12);rect(ctx,'#453b30',28,49,3,10);rect(ctx,'#575747',21,43,5,6);rect(ctx,'#ffe0a0',22,44,3,4);
   rect(ctx,'#a4a68f',38,20,13,39);rect(ctx,'#dcd6b5',38,20,7,39);rect(ctx,'#7b7d65',38,38,13,2);rect(ctx,'#697058',43,47,5,12);
   polygon(ctx,'#44463b',[[35,21],[44,6],[54,21],[54,24],[35,24]]);polygon(ctx,color,[[38,20],[44,10],[51,20],[51,21],[38,21]]);rect(ctx,hi,42,15,5,1);rect(ctx,'#56614f',42,28,5,7);rect(ctx,'#ebdab1',43,29,3,5);
  } else if(kind==='house'){
   rect(ctx,'#514939',11,57,42,6);rect(ctx,'#dad0a8',14,32,35,27);rect(ctx,'#b1ac8d',36,32,13,27);
   polygon(ctx,'#443c35',[[8,34],[30,12],[53,32],[53,37],[8,37]]);polygon(ctx,color,[[11,31],[30,15],[50,31],[50,34],[11,34]]);
   const roofHighlight=lighten(color);for(let y=20;y<33;y+=4)rect(ctx,roofHighlight,23-(y-20),y,Math.min(25,(y-17)*2),1);
   rect(ctx,'#695544',14,37,3,22);rect(ctx,'#806d52',35,37,3,22);rect(ctx,'#998769',17,49,19,2);
   rect(ctx,'#655743',25,45,8,14);rect(ctx,'#453b30',27,47,4,12);rect(ctx,'#555143',18,40,5,6);rect(ctx,'#ffe0a0',19,41,3,4);rect(ctx,'#555143',40,40,5,6);rect(ctx,'#ffe0a0',41,41,3,4);rect(ctx,'#9d9277',39,15,5,13);rect(ctx,'#756e59',39,15,6,3);
  } else if(kind==='ship'){
   polygon(ctx,'#514a3b',[[4,47],[12,50],[51,48],[59,44],[52,54],[43,58],[18,58],[9,54]]);rect(ctx,'#c4a373',12,49,37,2);rect(ctx,'#9f7a50',15,52,29,3);rect(ctx,'#6b5a3f',30,14,2,36);
   polygon(ctx,'#ece5c4',[[27,16],[13,41],[27,41]]);polygon(ctx,color,[[35,19],[49,43],[35,43]]);rect(ctx,'#d1bd91',14,41,13,2);rect(ctx,'#f1e4bb',22,58,25,1);rect(ctx,'#96b4a0',9,60,34,1);
  } else if(kind==='raft'){
   // Matching skiff artwork for cards; board boats use real hull geometry.
   polygon(ctx,'#34453c',[[5,42],[12,46],[51,46],[59,40],[52,55],[44,58],[18,58],[10,52]]);polygon(ctx,'#a47b4e',[[9,44],[15,49],[49,49],[56,43],[49,54],[19,54],[13,51]]);rect(ctx,'#dfbf87',15,46,35,3);rect(ctx,'#f1d9a7',13,44,38,2);rect(ctx,'#72583a',17,50,29,2);
   rect(ctx,'#4b5140',31,16,3,32);rect(ctx,'#ebd4a3',31,17,1,29);polygon(ctx,'#34453c',[[35,16],[53,27],[35,37]]);polygon(ctx,color,[[36,19],[49,27],[36,33]]);rect(ctx,color,28,48,9,6);rect(ctx,'#f1d9a7',28,48,2,6);rect(ctx,'#abd3c6',12,60,36,1);
  } else if(kind==='pirate'){
   polygon(ctx,'#283b36',[[5,48],[16,52],[48,50],[58,43],[54,54],[43,60],[19,59],[10,54]]);rect(ctx,'#b79561',15,52,31,2);rect(ctx,'#614c39',31,9,3,44);
   polygon(ctx,'#273b38',[[13,13],[48,13],[52,42],[10,42]]);rect(ctx,'#496058',15,15,30,2);rect(ctx,'#e3d9b6',26,23,13,10);rect(ctx,'#e3d9b6',29,33,7,4);rect(ctx,'#273b38',29,26,3,3);rect(ctx,'#273b38',34,26,3,3);rect(ctx,'#273b38',31,33,1,3);polygon(ctx,'#d5c49d',[[23,37],[39,45],[41,43],[25,35]]);polygon(ctx,'#d5c49d',[[39,35],[23,43],[25,45],[41,37]]);
   polygon(ctx,'#b45d45',[[34,8],[47,10],[34,14]]);
  } else if(kind.startsWith('harbor')){
   polygon(ctx,'#314e48',[[8,34],[17,32],[27,46],[38,46],[48,32],[57,34],[41,55],[25,55]]);polygon(ctx,'#d4b082',[[10,32],[17,31],[28,46],[24,50]]);polygon(ctx,'#d4b082',[[47,31],[54,32],[40,50],[36,46]]);
   rect(ctx,'#e7d7ae',20,45,25,15);rect(ctx,'#7a684c',20,58,25,3);ctx.fillStyle='#3d5146';ctx.font='bold 12px Georgia';ctx.textAlign='center';ctx.fillText(kind.endsWith('wool')?'2:1':'3:1',32,56);
   rect(ctx,'#ece3c2',31,11,2,25);rect(ctx,'#ece3c2',24,16,16,2);ctx.strokeStyle='#ece3c2';ctx.lineWidth=2;ctx.beginPath();ctx.arc(32,27,8,0,Math.PI);ctx.stroke();
  } else if(kind==='gold'){
   polygon(ctx,'#605c49',[[9,59],[16,36],[28,21],[43,26],[53,57]]);polygon(ctx,'#8e8e6b',[[12,57],[27,23],[31,45],[25,58]]);polygon(ctx,'#777d60',[[31,26],[43,29],[50,56],[33,58]]);
   for(const [x,y] of [[23,36],[30,46],[40,36],[40,52],[18,51]]){polygon(ctx,'#b47d32',[[x,y],[x+6,y-2],[x+9,y+5],[x+2,y+7]]);rect(ctx,'#f4d580',x+1,y,5,3);rect(ctx,'#dfaf4f',x+3,y+3,4,2);}
  } else if(kind==='robber'){
   polygon(ctx,'#263632',[[21,59],[17,55],[20,37],[25,29],[24,16],[30,8],[36,12],[40,23],[38,32],[44,40],[48,58]]);
   polygon(ctx,'#405045',[[26,28],[25,17],[31,11],[35,16],[37,25],[32,25],[32,38],[37,53],[29,56],[24,45]]);
   rect(ctx,'#111f21',27,19,10,8);rect(ctx,'#b7a27b',29,22,5,3);rect(ctx,'#ddc7a2',29,22,1,1);rect(ctx,'#796e51',21,41,20,3);rect(ctx,'#bc9457',33,41,3,3);
   polygon(ctx,'#7d6544',[[43,40],[50,43],[50,54],[45,57],[40,52],[41,44]]);rect(ctx,'#aa9060',44,43,4,3);rect(ctx,'#141f20',23,57,7,5);rect(ctx,'#141f20',36,57,8,5);
  } else if(kind==='merchant'){
   rect(ctx,'#65563f',26,49,5,12);rect(ctx,'#65563f',36,49,5,12);rect(ctx,'#453d32',24,59,9,3);rect(ctx,'#453d32',35,59,9,3);
   polygon(ctx,'#756348',[[25,30],[38,30],[43,48],[40,53],[23,52],[21,39]]);polygon(ctx,'#c1aa7b',[[25,31],[38,31],[40,50],[24,50]]);
   polygon(ctx,color,[[25,31],[30,33],[32,43],[27,47],[24,40]]);polygon(ctx,color,[[36,31],[33,33],[33,43],[38,47],[40,40]]);rect(ctx,'#f0d7a4',31,32,2,9);rect(ctx,'#66513a',24,47,16,2);rect(ctx,'#e4bf72',32,47,3,2);
   rect(ctx,'#c29a6c',28,22,10,10);rect(ctx,'#efcd94',29,22,7,7);rect(ctx,'#614b33',29,29,8,3);
   polygon(ctx,'#69503a',[[24,20],[25,12],[35,10],[40,14],[41,20]]);rect(ctx,'#d8b981',26,13,11,7);rect(ctx,'#705439',25,18,16,3);polygon(ctx,'#ecd09a',[[20,21],[24,19],[41,19],[46,22],[44,24],[21,24]]);
   rect(ctx,'#614d35',13,32,10,20);rect(ctx,'#aa8956',14,32,8,17);rect(ctx,'#dab782',15,33,6,3);rect(ctx,'#725739',17,32,2,19);rect(ctx,'#dab782',14,42,8,2);rect(ctx,'#e2bd86',21,37,4,6);
   rect(ctx,'#846745',46,29,2,32);rect(ctx,'#e5c991',44,28,6,3);rect(ctx,'#d8b380',40,36,6,3);
  } else if(kind.startsWith('knight')){
   const [,rank,status]=kind.split('-'),level=+rank,active=status==='active',heavy=level>=2;
   const armor=heavy?'#ccd4c5':'#a8b6a5',highlight='#fff3d3',shade='#6c7f74',headY=active?10:20,bodyY=active?29:39;
   if(active){
    rect(ctx,heavy?shade:'#705d42',24,47,6,14);rect(ctx,heavy?shade:'#705d42',35,47,6,14);rect(ctx,'#293c36',22,59,10,3);rect(ctx,'#293c36',34,59,10,3);
    polygon(ctx,color,[[22,28],[39,28],[43,52],[20,52],[18,39]]);
    if(heavy){rect(ctx,shade,24,28,17,22);rect(ctx,armor,26,29,13,18);rect(ctx,highlight,27,30,3,13);rect(ctx,'#abaf96',25,46,16,3);rect(ctx,armor,24,50,5,7);rect(ctx,armor,35,50,5,7);}
    else{rect(ctx,'#354c43',25,29,15,15);rect(ctx,armor,26,30,13,13);for(let y=32;y<43;y+=3){rect(ctx,'#d1dbc7',27,y,10,1);rect(ctx,'#708176',28+(y%2),y+1,8,1);}rect(ctx,'#65583e',24,44,17,3);rect(ctx,'#bca778',26,44,13,1);}
    rect(ctx,armor,20,33,6,14);if(!heavy)rect(ctx,color,20,34,2,9);rect(ctx,shade,21,45,6,4);
    polygon(ctx,'#263c38',[[38,34],[45,23],[51,25],[43,40]]);polygon(ctx,armor,[[39,34],[46,26],[49,27],[42,37]]);
    rect(ctx,'#263c38',47,3,7,25);polygon(ctx,highlight,[[49,6],[51,3],[52,6],[52,24],[49,24]]);rect(ctx,'#91a89c',52,8,1,16);rect(ctx,'#263c38',44,24,13,5);rect(ctx,'#e6c681',45,25,11,2);rect(ctx,'#6b583d',49,28,3,11);rect(ctx,armor,47,30,6,5);
   }else{
    // One knee down, one boot planted: the lowered pose reads without furniture.
    rect(ctx,heavy?shade:'#c8aa80',29,37,7,4);
    polygon(ctx,color,[[23,38],[38,38],[41,47],[35,54],[23,59],[17,56],[20,48]]);rect(ctx,shade,25,39,15,13);rect(ctx,armor,26,39,13,12);if(heavy){rect(ctx,highlight,28,40,3,9);rect(ctx,'#b1b69e',25,49,16,3);}else for(let y=41;y<50;y+=3){rect(ctx,'#d1dbc7',27,y,10,1);rect(ctx,'#708176',28,y+1,8,1);}
    polygon(ctx,heavy?shade:'#705d42',[[26,50],[34,51],[33,58],[29,62],[23,60],[25,55]]);polygon(ctx,heavy?shade:'#705d42',[[15,58],[25,57],[29,60],[27,63],[15,62]]);rect(ctx,armor,25,58,8,3);rect(ctx,highlight,26,58,5,1);rect(ctx,'#293c36',11,59,8,3);rect(ctx,'#6b7b6c',12,59,4,1);
    polygon(ctx,heavy?shade:'#705d42',[[33,49],[41,46],[47,47],[50,51],[46,55],[37,54],[33,53]]);rect(ctx,armor,43,48,7,6);rect(ctx,highlight,44,48,4,1);rect(ctx,heavy?shade:'#705d42',44,54,5,7);rect(ctx,'#293c36',42,59,12,3);rect(ctx,'#6b7b6c',43,59,7,1);
    polygon(ctx,shade,[[21,41],[26,42],[28,47],[38,47],[41,50],[38,53],[26,51],[22,47]]);polygon(ctx,armor,[[22,42],[25,43],[27,48],[38,48],[39,50],[36,51],[27,50],[23,46]]);if(!heavy)rect(ctx,color,21,42,2,5);rect(ctx,heavy?armor:'#e5c99b',37,48,4,3);
    polygon(ctx,shade,[[40,41],[44,42],[47,47],[47,51],[42,53],[40,50],[43,47]]);polygon(ctx,armor,[[41,42],[43,43],[45,47],[45,50],[42,51],[42,49],[44,47]]);rect(ctx,heavy?armor:'#e5c99b',42,49,4,3);
    rect(ctx,'#6b583d',18,41,3,5);rect(ctx,'#d6b878',16,45,7,2);polygon(ctx,'#354b43',[[18,47],[22,47],[20,61],[16,61]]);rect(ctx,'#718172',19,48,1,9);rect(ctx,'#d6b878',17,60,3,2);
   }
   if(heavy){
    polygon(ctx,shade,[[22,headY+5],[27,headY],[38,headY],[43,headY+6],[43,headY+18],[23,headY+18]]);rect(ctx,armor,25,headY+3,16,13);rect(ctx,highlight,27,headY+1,4,11);rect(ctx,'#253b37',26,headY+10,15,3);rect(ctx,'#b5bba8',34,headY+5,3,12);
    rect(ctx,color,27,headY-3,12,4);rect(ctx,highlight,28,headY-3,2,3);rect(ctx,shade,17,bodyY-1,10,8);rect(ctx,armor,18,bodyY,8,5);rect(ctx,highlight,19,bodyY,6,1);rect(ctx,shade,39,bodyY-1,8,8);rect(ctx,armor,39,bodyY,7,5);rect(ctx,highlight,40,bodyY,5,1);
   }else{
    // Open cheek guards, a warm face and two quiet eyes survive minification.
    polygon(ctx,'#354c43',[[24,headY+4],[28,headY],[37,headY],[41,headY+4],[41,headY+14],[37,headY+17],[29,headY+17],[25,headY+14]]);rect(ctx,armor,26,headY+2,13,5);rect(ctx,'#d1dbc7',28,headY+2,8,2);
    polygon(ctx,'#d6b888',[[27,headY+8],[39,headY+8],[39,headY+14],[37,headY+17],[29,headY+17],[27,headY+14]]);rect(ctx,'#efd3a3',28,headY+8,10,7);rect(ctx,'#f6dfb4',29,headY+9,7,3);for(const x of [30,35]){rect(ctx,'#515342',x,headY+10,2,1);rect(ctx,'#8e8665',x,headY+11,2,1);}rect(ctx,armor,25,headY+7,2,8);rect(ctx,armor,39,headY+7,2,8);
   }
   if(level===3){
    const sy=active?28:34;ctx.save();if(!active)ctx.translate(-3,0);polygon(ctx,'#263c38',[[5,sy],[29,sy],[31,sy+14],[18,sy+28],[4,sy+14]]);polygon(ctx,'#e3c580',[[7,sy+2],[27,sy+2],[28,sy+13],[18,sy+25],[7,sy+13]]);polygon(ctx,color,[[10,sy+5],[24,sy+5],[25,sy+13],[18,sy+21],[10,sy+13]]);rect(ctx,'#fff0bb',16,sy+8,4,11);rect(ctx,'#fff0bb',12,sy+11,12,3);ctx.restore();
   }
  } else if(kind==='barbarianShip'){
   polygon(ctx,'#353b34',[[4,45],[10,49],[51,49],[58,40],[60,34],[63,33],[62,46],[56,54],[44,60],[17,59],[7,53]]);rect(ctx,'#8d6648',12,50,38,3);rect(ctx,'#b59461',14,50,36,1);rect(ctx,'#9f7f54',59,35,3,9);rect(ctx,'#513f2f',31,8,2,43);
   polygon(ctx,'#50382f',[[14,10],[46,10],[51,41],[10,41]]);rect(ctx,'#9d5743',17,12,9,28);rect(ctx,'#9d5743',36,12,9,28);rect(ctx,'#dbc7a1',27,21,10,8);rect(ctx,'#dbc7a1',29,29,6,4);rect(ctx,'#3a3c31',29,24,2,2);rect(ctx,'#3a3c31',34,24,2,2);
   for(const x of [15,24,33,42,51]){rect(ctx,'#343f35',x-1,49,8,7);rect(ctx,'#bc9c63',x,49,6,5);rect(ctx,'#795a3d',x+2,50,2,4);}
   rect(ctx,'#8b8569',10,40,7,8);rect(ctx,'#c9c7a3',11,38,5,4);rect(ctx,'#e3d4a1',8,36,3,4);rect(ctx,'#e3d4a1',16,36,3,4);rect(ctx,'#2c3b33',12,42,4,2);
  }
 });
 let foot=64;const pixels=c.getContext('2d').getImageData(0,0,64,64)?.data;
 if(pixels)for(let y=63;y>=0;y--){if(Array.from({length:64},(_,x)=>pixels[(y*64+x)*4+3]).some(a=>a>0)){foot=y+1;break;}}
 const result={canvas:c,foot};spriteCache.set(key,result);return result;
}
const palettes={forest:['#285644','#32634d','#3c7054','#4b7b59','#638969'],grain:['#c39736','#d5aa43','#dcba60','#e6c778','#efd28e'],pasture:['#88ab65','#a1c17d','#aecb8b','#b9d398','#c4dba8'],hills:['#9f5144','#b96350','#c5735f','#d0836c','#d9967e'],mountains:['#697d91','#8093a5','#92a2b0','#a3b0bb','#b7c0c6'],desert:['#d0b185','#e4c99e','#eddbb8','#f2e3c7','#faedd6'],gold:['#ab8b37','#c2a447','#cfb655','#ddc36c','#e9d087']};
function groundTexture(kind){return canvas(64,(ctx,n)=>{
 rect(ctx,palettes[kind][1],0,0,n,n);
 ctx.globalAlpha=.3;
 for(let i=0;i<(kind==='desert'?45:150);i++){const x=random()*n,y=random()*n;rect(ctx,pick(palettes[kind]),x,y,pick([1,1,2,3,4]),pick([1,1,2]));}
 ctx.globalAlpha=1;
 if(kind==='grain'){
  // Short cultivated rows and cut straw; local patterns keep other terrain's
  // seeded artwork unchanged. The clear lanes still expose roads and tokens.
  for(const [x,y] of [[7,9],[36,15],[13,36],[41,44]])for(let row=0;row<4;row++){
   const start=x+row%2;rect(ctx,'#9e8444',start,y+row*3,15,1);
   rect(ctx,'#d4b967',start+1,y+row*3-1,13,1);
   for(let j=0;j<5;j++)rect(ctx,'#ead08a',start+j*3,y+row*3-2,1,1);
  }
 }
 if(kind==='hills'){for(let i=0;i<4;i++){const x=random()*n,y=random()*n;rect(ctx,'#976b53',x,y,8,1);rect(ctx,'#dfab7c',x,y+1,7,1);}}
 if(kind==='gold'){
  // A branching stream winds past the exposed gold, leaving room for the token.
  const river=()=>{ctx.beginPath();ctx.moveTo(42,-3);ctx.bezierCurveTo(58,18,24,17,34,31);ctx.bezierCurveTo(43,45,49,46,48,68);};
  ctx.lineJoin='round';ctx.lineCap='round';for(const [color,width] of [['#756646',10],['#cfbf84',8],['#2b6674',6],['#64adac',3]]){ctx.strokeStyle=color;ctx.lineWidth=width;river();ctx.stroke();}
  ctx.strokeStyle='#60a7a8';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(-3,26);ctx.bezierCurveTo(12,25,20,36,34,31);ctx.stroke();
  for(const [x,y] of [[43,11],[35,22],[37,34],[45,47],[48,57],[17,29]])rect(ctx,'#c0dfc8',x,y,3,1);
  for(const [x,y] of [[31,18],[27,28],[38,42],[51,52],[14,26]]){rect(ctx,'#7c744f',x,y,3,2);rect(ctx,'#f0cf75',x,y,2,1);}
 }
 if(kind==='desert'){
  // Broad sand sweeps and fine wind ripples stay flat and centered. Local hashes
  // add grain without moving any other terrain's seeded scenery.
  polygon(ctx,'#edcd98',[[0,0],[64,0],[64,13],[51,10],[31,15],[12,11],[0,15]]);
  polygon(ctx,'#f3d9aa',[[0,33],[13,28],[31,33],[50,27],[64,31],[64,42],[45,39],[26,44],[9,38],[0,42]]);
  polygon(ctx,'#edcd98',[[0,59],[14,54],[35,60],[49,55],[64,58],[64,64],[0,64]]);
  for(let row=0;row<8;row++){const y=7+row*7;for(let x=5;x<60;x++){const wave=Math.round(2*Math.sin((x+row*5)*.13)),gap=(x+row*11)%23;if(gap<3)continue;rect(ctx,row%3===0?'#d2ad7c':'#dab788',x,y+wave,1,1);rect(ctx,'#f8e0b7',x,y+wave-1,1,1);}}
  for(let i=0;i<180;i++){const x=(i*23+i*i*7)%64,y=(i*19+Math.floor(i/5)*11)%64;rect(ctx,i%4===0?'#cba276':i%3===0?'#fae5c2':'#e9c591',x,y,1,1);}
 }
 });}
const groundCache=new Map();
function groundArt(kind){
 kind=kind==='fields'?'grain':kind;
 if(groundCache.has(kind))return groundCache.get(kind);
 const saved=seed;seed=Array.from(kind).reduce((n,c)=>(Math.imul(n,31)+c.charCodeAt(0))>>>0,628);
 const c=palettes[kind]?groundTexture(kind):canvas(64,ctx=>{
  rect(ctx,kind==='sea'?'#326b75':'#a8b4aa',0,0,64,64);
  ctx.globalAlpha=.45;for(let i=0;i<65;i++){const x=random()*64,y=random()*64;rect(ctx,kind==='sea'?pick(['#357781','#427e82','#2d646e']):pick(['#bdc6b7','#a0afa5','#c6ccbb']),x,y,2+random()*5,1);}
  ctx.globalAlpha=1;if(kind==='sea')for(const [x,y] of [[9,16],[37,41],[3,57]]){rect(ctx,'#7aa49c',x,y,10,1);rect(ctx,'#8cb2a7',x+2,y-1,6,1);}
 });
 seed=saved;groundCache.set(kind,c);return c;
}
function harborArt(resource){return canvas(128,ctx=>{
 ctx.scale(2,2);rect(ctx,'#463c30',12,41,41,21);rect(ctx,'#a5895c',13,42,39,18);
 for(let y=44;y<60;y+=4)rect(ctx,'#d0b883',15,y,34,1);
 rect(ctx,'#61543c',16,22,3,25);rect(ctx,'#61543c',47,22,3,25);
 polygon(ctx,'#463e30',[[11,25],[22,10],[44,10],[55,25]]);polygon(ctx,'#a98955',[[14,24],[23,12],[43,12],[52,24]]);
 for(let x=21;x<46;x+=5)rect(ctx,'#d5b575',x,15,3,9);
 const kind={BRICK:'brick',LUMBER:'tree',WOOL:'sheep',GRAIN:'wheat',ORE:'rock',ANY:'ship'}[resource]||'ship';
 ctx.imageSmoothingEnabled=false;ctx.drawImage(spriteArt(kind).canvas,20,23,25,25);
 rect(ctx,'#504c38',18,48,29,12);ctx.fillStyle='#fff1c9';ctx.font='bold 11px Georgia';ctx.textAlign='center';ctx.fillText(resource==='ANY'?'3:1':'2:1',32,58);
});}
global.CatanHDArt={spriteArt,groundArt,harborArt,palettes};
})(globalThis);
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
 ellipse(x,y,z,rx,ry,color){this.face(Array.from({length:16},(_,i)=>[x+Math.cos(i*TAU/16)*rx,y+Math.sin(i*TAU/16)*ry,z]),color,false);}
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
// A soft ellipse centered on the same world anchor as the sprite's opaque feet.
// Build from visible sprites only, so cleared props cannot leave orphan shadows.
function contactShadows(sprites,atlas){
 const data=[];
 for(const sprite of sprites){
  if(!sprite.foot||sprite.key.includes('wall'))continue;
  const art=atlas.get(sprite.key);if(!art)continue;
  const rx=art.w*.30*(sprite.scale||1),ry=Math.max(2,rx*.28),z=sprite.z-.05;
  for(let i=0;i<24;i++)for(const [x,y,a] of [[0,0,.24],[Math.cos(i*TAU/24)*rx,Math.sin(i*TAU/24)*ry,0],[Math.cos((i+1)*TAU/24)*rx,Math.sin((i+1)*TAU/24)*ry,0]])data.push(sprite.x+x,sprite.y+y,z,.12,.16,.13,a);
 }
 return data;
}
class Board3D{
 constructor(canvas,onUnavailable){
  this.hd=!!global.CatanHDArt;this.canvas=canvas;this.gl=canvas.getContext('webgl',{alpha:true,antialias:true,powerPreference:'low-power'});
  if(!this.gl)throw Error('3D is unavailable in this browser');
  this.onUnavailable=onUnavailable;this.lost=false;this.metrics={draws:0,terrainUploads:0,pieceUploads:0};this.models=new Map();this.terrainKey=null;this.drawKey=null;this.dirty=true;
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();this.lost=true;this.onUnavailable();});
  canvas.addEventListener('webglcontextrestored',()=>{this.lost=false;this.terrainKey=null;this.drawKey=null;this.dirty=true;this.init();});
  this.init();
 }
 init(){
  const gl=this.gl;
  this.solid=program(gl,`attribute vec3 a_position;attribute vec3 a_color;varying vec3 v_color;${cameraShader}void main(){gl_Position=camera(a_position);v_color=a_color;}`,`precision mediump float;varying vec3 v_color;void main(){gl_FragColor=vec4(v_color,1.0);}`);
  this.shadow=program(gl,`attribute vec3 a_position;attribute vec4 a_color;varying vec4 v_color;${cameraShader}void main(){gl_Position=camera(a_position);v_color=a_color;}`,`precision mediump float;varying vec4 v_color;void main(){gl_FragColor=v_color;}`);
  this.ground=program(gl,`attribute vec3 a_position;attribute vec2 a_uv;varying vec2 v_uv;${cameraShader}void main(){gl_Position=camera(a_position);v_uv=a_uv;}`,`precision mediump float;uniform sampler2D u_atlas;varying vec2 v_uv;void main(){vec4 c=texture2D(u_atlas,v_uv);gl_FragColor=vec4(c.rgb*vec3(1.06,1.02,.93),1.0);}`);
  this.sprite=program(gl,`attribute vec3 a_position;attribute vec2 a_offset;attribute vec2 a_uv;varying vec2 v_uv;${cameraShader}void main(){gl_Position=camera(a_position);gl_Position.xy+=a_offset*u_view.z*2.0/u_size;v_uv=a_uv;}`,`precision mediump float;uniform sampler2D u_atlas;varying vec2 v_uv;void main(){vec4 c=texture2D(u_atlas,v_uv);if(c.a<.01)discard;gl_FragColor=vec4(c.rgb*vec3(1.04,1.01,.94),c.a);}`);
  for(const p of [this.solid,this.sprite,this.ground,this.shadow]){p.position=gl.getAttribLocation(p.program,'a_position');p.color=gl.getAttribLocation(p.program,'a_color');p.offset=gl.getAttribLocation(p.program,'a_offset');p.uv=gl.getAttribLocation(p.program,'a_uv');}
  this.buffers={terrain:gl.createBuffer(),pieces:gl.createBuffer(),labels:gl.createBuffer(),scenery:gl.createBuffer(),sprites:gl.createBuffer(),ground:gl.createBuffer(),shadows:gl.createBuffer()};this.counts={terrain:0,pieces:0,labels:0};this.makeAtlas();
 }
 makeAtlas(){
  const canvas=document.createElement('canvas');canvas.width=2048;canvas.height=2048;const ctx=canvas.getContext('2d');this.atlasItems=new Map();let index=0;
  const item=(key,draw,w=42,h=42)=>{const column=index%16,row=Math.floor(index/16),x=column*128,y=row*128;ctx.save();ctx.translate(x,y);draw(ctx);ctx.restore();this.atlasItems.set(key,{u:x/canvas.width,v:y/canvas.height,du:128/canvas.width,dv:128/canvas.height,w,h});index++;};
  for(let n=2;n<=12;n++)item('n'+n,c=>{const hot=n===6||n===8;if(this.hd){c.fillStyle='#544a34';c.beginPath();c.arc(64,66,55,0,TAU);c.fill();c.fillStyle='#c9b782';c.beginPath();c.arc(64,61,51,0,TAU);c.fill();c.fillStyle='#f0dfab';c.beginPath();c.arc(62,58,45,0,TAU);c.fill();c.fillStyle=hot?'#9a4931':'#394737';c.font='bold 56px Georgia';c.textAlign='center';c.fillText(n,64,74);c.font='bold 21px Georgia';c.fillText('•'.repeat(6-Math.abs(7-n)),64,101);return;}c.fillStyle='#193c4440';c.beginPath();c.arc(64,68,57,0,TAU);c.fill();c.fillStyle='#fff5d8';c.strokeStyle=hot?'#b5322d':'#927348';c.lineWidth=4;c.beginPath();c.arc(64,62,54,0,TAU);c.fill();c.stroke();c.fillStyle=hot?'#b5322d':'#293d40';c.font='800 57px system-ui,sans-serif';c.textAlign='center';c.fillText(n,64,76);c.font='bold 20px sans-serif';c.fillText('•'.repeat(6-Math.abs(7-n)),64,102);});
  const names={BRICK:'Brick',LUMBER:'Lumber',WOOL:'Wool',GRAIN:'Grain',ORE:'Ore',ANY:'Any'};
  for(const [resource,name] of Object.entries(names))item('port'+resource,c=>{if(this.hd){c.drawImage(CatanHDArt.harborArt(resource),0,0);return;}c.fillStyle='#fff1cd';c.strokeStyle='#29424b';c.lineWidth=5;c.beginPath();c.roundRect(3,20,122,87,12);c.fill();c.stroke();c.fillStyle=CatanArt.harborColor(resource);c.fillRect(12,21,104,7);c.fillStyle='#29494b';c.textAlign='center';c.font='bold 30px sans-serif';c.fillText(resource==='ANY'?'3:1':'2:1',64,58);c.font='bold 22px sans-serif';c.fillText(name,64,88);},this.hd?48:47,this.hd?54:47);
  for(const text of ['?','1','2','3','S','T','P'])item('badge'+text,c=>{c.fillStyle='#fff5d9';c.strokeStyle='#4a6768';c.lineWidth=5;c.beginPath();c.arc(64,64,46,0,TAU);c.fill();c.stroke();c.fillStyle='#234349';c.font='bold 62px sans-serif';c.textAlign='center';c.fillText(text,64,86);},22,22);
  // The Treasure Islands: a face-down treasure chest (its type stays hidden).
  item('chest',c=>{c.fillStyle='#9a6430';c.strokeStyle='#4a2c12';c.lineWidth=7;c.beginPath();c.roundRect(14,52,100,58,8);c.fill();c.stroke();c.fillStyle='#b57a3c';c.beginPath();c.moveTo(14,56);c.quadraticCurveTo(64,4,114,56);c.closePath();c.fill();c.stroke();c.fillStyle='#f2c94c';c.fillRect(56,58,16,24);},24,24);
  for(const kind of ['robber','pirate'])item('token'+kind,c=>{c.fillStyle='#fff4d5';c.strokeStyle='#a54735';c.lineWidth=6;c.beginPath();c.roundRect(3,39,122,50,14);c.fill();c.stroke();c.fillStyle='#713524';c.font='bold 25px sans-serif';c.textAlign='center';c.fillText(kind.toUpperCase(),64,74);},46,46);
  for(let owner=0;owner<(this.knightColors||[]).length;owner++)for(const active of [false,true])for(let level=1;level<=3;level++)item(`knight-${owner}-${active}-${level}`,c=>{c.translate(17,9);c.scale(2,2);CatanArt.paintKnightBadge(c,this.knightColors[owner],active,level)},48,48);
  if(this.hd){
   for(const kind of ['forest','pasture','fields','hills','mountains','desert','gold','sea','hidden'])item('ground-'+kind,c=>{c.imageSmoothingEnabled=false;c.drawImage(CatanHDArt.groundArt(kind),0,0,128,128)});
   const sprite=(key,kind,color,w,h)=>{const art=CatanHDArt.spriteArt(kind,color);item(key,c=>{c.imageSmoothingEnabled=false;c.drawImage(art.canvas,0,0,128,128)},w,h);this.atlasItems.get(key).footInset=(64-art.foot)/64*h;};
   for(const [kind,w,h] of [['tree',35,43],['wheat',29,30],['harvest',32,30],['sheep',25,25],['rock',40,40],['kiln',33,33],['gold',30,30]])sprite('hd-'+kind,kind,undefined,w,h);
   for(let owner=0;owner<(this.knightColors||[]).length;owner++){
    const color=CatanArt.pieceColor(this.knightColors[owner]);
    item(`owner-${owner}`,c=>{c.fillStyle='#253b39';c.fillRect(28,10,8,106);c.fillStyle='#fff2d0';c.fillRect(31,12,3,102);c.fillStyle='#fff2d0';c.fillRect(35,11,76,69);c.fillStyle=this.knightColors[owner];c.fillRect(39,15,68,61);c.fillStyle='#213b3d';c.font='bold 42px sans-serif';c.textAlign='center';c.fillText(owner+1,73,62);},16,18);

    for(const [kind,w,h] of [['house',34,38],['city',43,47],['ship',38,38],['merchant',26,31],['wall',45,30]])sprite(`hd-${kind}-${owner}`,kind,color,w,h);
    for(const track of ['science','trade','politics'])sprite(`hd-metropolis-${owner}-${track}`,`metropolis-${track}`,color,52,52);
    for(const active of [false,true])for(let level=1;level<=3;level++)sprite(`hd-knight-${owner}-${active}-${level}`,`knight-${level}-${active?'active':'inactive'}`,color,32,37);
   }
   for(const kind of ['robber','pirate'])sprite('hd-'+kind,kind,undefined,kind==='robber'?30:42,kind==='robber'?40:42);
  }
  const gl=this.gl;this.texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,this.texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,canvas);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,this.hd?gl.NEAREST:gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
 }
 model(kind,color,track=''){const key=kind+color+track;if(!this.models.has(key))this.models.set(key,CatanArt.model(kind,color,false,track));return this.models.get(key);}
 upload(name,data){const gl=this.gl;gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers[name]);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),name==='terrain'?gl.STATIC_DRAW:gl.DYNAMIC_DRAW);this.counts[name]=data.length/(name==='ground'?5:['labels','scenery','sprites','shadows'].includes(name)?7:6);}
 setGame(g,targets,colors,selected){
  if(this.lost)throw Error('3D context unavailable');
  this.dirty=true;this.game=g;this.targets=targets;this.colors=colors;this.layout=g.layout;const l=g.layout,hexes=l.hexes,vertices=l.vertices,surface=boardSurface(l);
  if(JSON.stringify(this.knightColors)!==JSON.stringify(colors)){this.knightColors=colors.slice();this.gl.deleteTexture(this.texture);this.makeAtlas();}
  const terrainKey=JSON.stringify(l);
  if(terrainKey!==this.terrainKey){
   this.terrainKey=terrainKey;const mesh=new Mesh();this.staticLabels=[];this.scenery=[];const groundData=[];
   const frame=boardFrame(l);
   if(frame&&this.hd){mesh.face(frame.base.map(p=>[p.x,p.y,-3.3]),'#326b75',false);}
   if(frame&&!this.hd){
    mesh.prism(frame.base,-12,-3.3,'#318f9e','#132c39');
    for(let i=1;i<frame.layers.length;i++){
     const inner=frame.layers[i-1],outer=frame.layers[i];
     for(let j=0;j<inner.points.length;j++){const k=(j+1)%inner.points.length,a=inner.points[j],b=inner.points[k],c=outer.points[k],d=outer.points[j];mesh.face([[a.x,a.y,inner.z],[b.x,b.y,inner.z],[c.x,c.y,outer.z],[d.x,d.y,outer.z]],outer.color,false);}
    }
    for(const [paths,color,width] of [[frame.seams,'#123e50',1],[frame.marks,'#4a7e8b',.7]])for(const ps of paths)for(let i=1;i<ps.length;i++)mesh.line(ps[i-1],ps[i],width,2.1,color);
   }
   for(const [id,h] of Object.entries(hexes)){
    const kind=h.terrain,points=polygonPoints(h,l),land=!['sea','hidden'].includes(kind),color=this.hd?(CatanHDArt.palettes[kind==='fields'?'grain':kind]?.[1]||'#326b75'):(CatanArt.terrains[kind]?.[1]||'#79999b');
    if(land)mesh.prism(points,0,8,color,'#9b815c');
    else mesh.prism(points,-3,0,color,'#276977');
    if(this.hd){
     const atlas=this.atlasItems.get('ground-'+kind),xs=points.map(p=>p.x),ys=points.map(p=>p.y),minX=Math.min(...xs),minY=Math.min(...ys),w=Math.max(...xs)-minX,hgt=Math.max(...ys)-minY;
     for(let i=1;i<points.length-1;i++)for(const p of [points[0],points[i],points[i+1]])groundData.push(p.x,p.y,(land?8:0)+.03,atlas.u+(.01+.98*(p.x-minX)/w)*atlas.du,atlas.v+(.01+.98*(p.y-minY)/hgt)*atlas.dv);
    }
    if(kind!=='hidden'){
     if(!this.hd)mesh.model(this.model(kind),h.x,h.y,land?8:0,.79);
     else {
      const prop={forest:'tree',fields:'wheat',pasture:'sheep',mountains:'rock',hills:'kiln',gold:'gold'}[kind];
      if(prop)for(const [dx,dy] of (kind==='forest'?[[-24,-16],[24,-12],[-23,26]]:[[-24,-16],[24,26]])){
       this.scenery.push({key:'hd-'+prop,x:h.x+dx,y:h.y+dy,z:8.3,foot:true});
      }
     }
    }
    else this.staticLabels.push({key:'badge?',x:h.x,y:h.y,z:6});
    if(h.number)this.staticLabels.push({key:'n'+h.number,x:h.x,y:h.y,z:10});
   }
   for(const e of this.hd?[]:surface.groups.sea)mesh.line(e.a,e.b,.85,.1,'#4998a3');
   for(const e of surface.groups.fog){const length=Math.hypot(e.b.x-e.a.x,e.b.y-e.a.y),z=e.terrains.some(t=>!['sea','hidden'].includes(t))?8.1:.1;for(let d=0;d<length;d+=7){const a={x:e.a.x+(e.b.x-e.a.x)*d/length,y:e.a.y+(e.b.y-e.a.y)*d/length},end=Math.min(d+3.5,length),b={x:e.a.x+(e.b.x-e.a.x)*end/length,y:e.a.y+(e.b.y-e.a.y)*end/length};mesh.line(a,b,.8,z,'#9ab6b7');}}
   for(const e of this.hd?[]:surface.groups.land){mesh.line(e.a,e.b,2.1,8.05,'#6f7158');mesh.line(e.a,e.b,.8,8.1,'#c4c09a');}
   for(const e of surface.groups.coast){mesh.line(e.a,e.b,7,.4,this.hd?'#7fa69c':'#60a9ab');mesh.line(e.a,e.b,3.8,8.05,'#647861');mesh.line(e.a,e.b,2.2,8.1,'#e1cfa0');}
   for(const port of l.ports||[]){const p=portPosition(port,l);for(const a of [p.a,p.b]){mesh.line(a,p,8,3.9,this.hd?'#4d4b38':'#fff1cc');mesh.line(a,p,5,4,this.hd?'#ae9061':'#394a4c');mesh.line(a,p,2.5,4.2,'#d4b783');}if(!this.hd)mesh.box(p.x,p.y,2,28,19,2,'#2c454c');mesh.box(p.x,p.y,4,26,17,2,'#e2c48d');mesh.box(p.x-10,p.y,0,3,3,22,'#795e40');mesh.box(p.x+10,p.y,0,3,3,22,'#795e40');this.staticLabels.push({key:'port'+String(port.resource||'ANY').toUpperCase(),x:p.x,y:p.y,z:this.hd?6:31,foot:this.hd});}
   this.upload('ground',groundData);this.upload('terrain',mesh.data);this.metrics.terrainUploads++;
  }
  const mesh=new Mesh(),labels=this.staticLabels.slice();this.pieceSprites=[];
  for(const id of g.treasure_islands?.chests||[]){const v=vertices[id];if(v)labels.push({key:'chest',x:v.x,y:v.y,z:12});}
  const occupied=Object.keys({...g.buildings,...g.knights}).map(id=>vertices[id]).filter(Boolean);
  this.activeScenery=this.scenery.filter(p=>!occupied.some(v=>Math.hypot(v.x-p.x,v.y-p.y)<28));
  for(const [id,e] of Object.entries(l.edges)){
   const a=vertices[e.a],b=vertices[e.b],piece=g.routes?.[id],legal=targets.legalE.has(id);
   if(legal)mesh.line(a,b,piece?18:id===selected?12:9,9.2,id===selected?'#fff8c4':'#ffe36c');
   if(piece){const angle=Math.atan2(b.y-a.y,b.x-a.x),ship=piece.kind==='SHIP',x=(a.x+b.x)/2,y=(a.y+b.y)/2;
    if(this.hd&&ship){this.pieceSprites.push({key:`hd-ship-${piece.owner}`,x,y,z:5,foot:true});labels.push({key:`owner-${piece.owner}`,x,y,z:5,offsetX:15,offsetY:28});}
    else if(this.hd){const color=CatanArt.pieceColor(colors[piece.owner]),dx=Math.cos(angle)*18,dy=Math.sin(angle)*18,a={x:x-dx,y:y-dy},b={x:x+dx,y:y+dy};mesh.line(a,b,10,9.1,'#4b4433');mesh.line(a,b,8,9.2,'#ebd4a0');mesh.line(a,b,6,9.3,color);mesh.line(a,b,1.4,9.4,'#eedbb0');}
    else {if(!ship){const dx=Math.cos(angle)*16,dy=Math.sin(angle)*16;mesh.line({x:x-dx,y:y-dy},{x:x+dx,y:y+dy},12,9.1,'#fff0d1');}mesh.model(this.model(ship?'ship':'road',colors[piece.owner]),x,y,ship?5:9.3,ship?.67:.94,angle);}
   }
  }
  const walls=new Set(Array.isArray(g.walls)?g.walls:Object.keys(g.walls||{}));
  for(const [id,v] of Object.entries(vertices)){
   const piece=g.buildings?.[id],knight=g.knights?.[id],legal=targets.legalV.has(id);
   if(legal||surface.landVertices.has(id))mesh.disc(v.x,v.y,9,legal?9:1.7,legal?'#ffe36c':'#65795f');
   if(piece){const color=CatanArt.pieceColor(colors[piece.owner]);if(this.hd){mesh.ellipse(v.x,v.y,9.3,9,4,color);}else{mesh.disc(v.x,v.y,9.2,15,'#fff1cc');mesh.disc(v.x,v.y,9.3,12,color);}if(walls.has(id)){if(this.hd)this.pieceSprites.push({key:`hd-wall-${piece.owner}`,x:v.x,y:v.y,z:10,foot:true});else mesh.model(this.model('wall',color),v.x,v.y,10,.85);}const kind=piece.kind==='SETTLEMENT'?'settlement':piece.kind==='METROPOLIS'?'metropolis':'city',track=String(g.metropolis_tracks?.[id]||'SCIENCE').toLowerCase();
    if(this.hd)this.pieceSprites.push({key:kind==='metropolis'?`hd-metropolis-${piece.owner}-${track}`:`hd-${kind==='settlement'?'house':'city'}-${piece.owner}`,x:v.x,y:v.y,z:10,foot:true});else mesh.model(this.model(kind,color,kind==='metropolis'?track:''),v.x,v.y,10,.8);
    if(this.hd)labels.push({key:`owner-${piece.owner}`,x:v.x,y:v.y,z:10,offsetX:kind==='metropolis'?23:16,offsetY:kind==='settlement'?32:kind==='metropolis'?30:40});
   }else if(knight){const color=CatanArt.pieceColor(colors[knight.owner]);if(this.hd){mesh.ellipse(v.x,v.y,9.3,7,3,color);}else{mesh.disc(v.x,v.y,9.2,13,'#fff1cc');mesh.disc(v.x,v.y,9.3,11,color);}if(legal)mesh.disc(v.x,v.y,9.4,16,'#ffe36c');if(this.hd){labels.push({key:`owner-${knight.owner}`,x:v.x,y:v.y,z:10,offsetX:-16,offsetY:25});this.pieceSprites.push({key:`hd-knight-${knight.owner}-${!!knight.active}-${CatanArt.knightStrength(knight.level)}`,x:v.x,y:v.y,z:10,foot:true});labels.push({key:'badge'+CatanArt.knightStrength(knight.level),x:v.x,y:v.y,z:10,offsetX:12,offsetY:-4,scale:.65});}else labels.push({key:`knight-${knight.owner}-${!!knight.active}-${CatanArt.knightStrength(knight.level)}`,x:v.x,y:v.y,z:22});}
  }
  for(const id of targets.legalH){const h=hexes[id];if(!h)continue;const ps=polygonPoints(h,l);for(let i=0;i<ps.length;i++)mesh.line(ps[i],ps[(i+1)%ps.length],4,10,'#ffe36c');}
  for(const [id,kind] of [[g.robber_hex,'robber'],[g.pirate_hex,'pirate']])if(hexes[id]){
   const h=hexes[id],x=h.x+(kind==='robber'?18:0),y=h.y+5,z=kind==='robber'?10:2;
   if(this.hd){mesh.ellipse(x,y,z+.2,8,4,'#b49c6a');}else{mesh.disc(x,y,z,14,'#a54735');mesh.disc(x,y,z+.2,11,'#fff4d5');}
   if(this.hd)this.pieceSprites.push({key:'hd-'+kind,x,y,z:z+.3,foot:true});else mesh.model(this.model(kind,kind==='robber'?'#364853':undefined),x,y,z+.3,.8);
   // Billboard captions stay readable above the depth-tested ships/terrain,
   // including when camera rotation puts another piece in front of a blocker.
   labels.push({key:'token'+kind,x:h.x,y:h.y,z:10,offsetY:-26});
  }
  if(g.merchant){const h=hexes[g.merchant.hex];if(h){if(this.hd)mesh.ellipse(h.x-24,h.y+20,10,7,3,colors[g.merchant.owner]);else mesh.disc(h.x-24,h.y+20,10,9,colors[g.merchant.owner]);if(this.hd)this.pieceSprites.push({key:`hd-merchant-${g.merchant.owner}`,x:h.x-24,y:h.y+20,z:10,foot:true});else mesh.box(h.x-24,h.y+20,10,10,10,16,colors[g.merchant.owner]);}}
  if(this.hd)this.upload('shadows',contactShadows([...this.activeScenery,...this.pieceSprites],this.atlasItems));
  this.upload('pieces',mesh.data);this.metrics.pieceUploads++;
  this.uploadSprites('labels',labels);
 }
 uploadSprites(name,labels){
  const data=[];for(const label of labels){const a=this.atlasItems.get(label.key);if(!a)continue;const scale=label.scale||1;for(const [x,y,u,v] of [[-1,-1,0,1],[1,-1,1,1],[1,1,1,0],[-1,-1,0,1],[1,1,1,0],[-1,1,0,0]])data.push(label.x,label.y,label.z,x*a.w*scale/2+(label.offsetX||0),(y+(label.foot?1:0))*a.h*scale/2+(label.offsetY||0)-(label.foot?(a.footInset||0):0),a.u+u*a.du,a.v+v*a.dv);}
  this.upload(name,data);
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
  const solid=name=>{const p=this.solid;uniforms(p);gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers[name]);gl.enableVertexAttribArray(p.position);gl.vertexAttribPointer(p.position,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(p.color);gl.vertexAttribPointer(p.color,3,gl.FLOAT,false,24,12);gl.drawArrays(gl.TRIANGLES,0,this.counts[name]);gl.disableVertexAttribArray(p.position);gl.disableVertexAttribArray(p.color);};
  const sprites=name=>{const s=this.sprite;uniforms(s);gl.disable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.bindTexture(gl.TEXTURE_2D,this.texture);gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers[name]);for(const [attribute,n,offset] of [[s.position,3,0],[s.offset,2,12],[s.uv,2,20]]){gl.enableVertexAttribArray(attribute);gl.vertexAttribPointer(attribute,n,gl.FLOAT,false,28,offset);}gl.drawArrays(gl.TRIANGLES,0,this.counts[name]);for(const attribute of [s.position,s.offset,s.uv])gl.disableVertexAttribArray(attribute);};
  if(this.hd){const order=(a,b)=>project(a,camera,r).y-project(b,camera,r).y;this.uploadSprites('scenery',this.activeScenery.slice().sort(order));this.uploadSprites('sprites',this.pieceSprites.slice().sort(order));}
  solid('terrain');if(this.hd){const p=this.ground;uniforms(p);gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.bindTexture(gl.TEXTURE_2D,this.texture);gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers.ground);gl.enableVertexAttribArray(p.position);gl.vertexAttribPointer(p.position,3,gl.FLOAT,false,20,0);gl.enableVertexAttribArray(p.uv);gl.vertexAttribPointer(p.uv,2,gl.FLOAT,false,20,12);gl.drawArrays(gl.TRIANGLES,0,this.counts.ground);gl.disableVertexAttribArray(p.position);gl.disableVertexAttribArray(p.uv);const shadow=this.shadow;uniforms(shadow);gl.disable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers.shadows);gl.enableVertexAttribArray(shadow.position);gl.vertexAttribPointer(shadow.position,3,gl.FLOAT,false,28,0);gl.enableVertexAttribArray(shadow.color);gl.vertexAttribPointer(shadow.color,4,gl.FLOAT,false,28,12);gl.drawArrays(gl.TRIANGLES,0,this.counts.shadows);gl.disableVertexAttribArray(shadow.position);gl.disableVertexAttribArray(shadow.color);sprites('scenery');}solid('pieces');if(this.hd)sprites('sprites');sprites('labels');this.metrics.draws++;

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
global.CatanBoard3D={Board3D,contactShadows,project,unproject,boardScale,coastEdges,portPosition,polygonPoints,boardFrame,boardSurface};
})(globalThis);
const $=id=>document.getElementById(id), colors=["#e9785c","#55a9d1","#e5b74f","#83b488","#b08cdb","#d0b8a0"],colorNames=["Red","Blue","Yellow","Green","Purple","Tan"];
let boardMode="2d",board3D=null,orbitMode=false,boardYaw=0,boardTilt=.95,boardQuality="balanced",testFeedback=null;
let shownResultKey=null;
let trayMenu=null;
let room=null,token=null,view=null,poll=null,refreshInFlight=null,sessionGeneration=0,connectionFailures=0,actionDialog=null,zoom=1,pan={x:0,y:0},drag=null,selectedType=null,selectedSource=null,selectedProgressCard=null,selectedActionTrack=null,selectedInventorHex=null,selectedInventorSecond=null;
const labels={setup_settlement:"Place settlement",setup_route:"Place route",roll:"Roll dice",discard:"Discard cards",move_token:"Move robber or pirate",steal:"Choose a player",choose_gold:"Choose gold resources",choose_aqueduct:"Choose aqueduct resource",choose_treasure:"Choose treasure resource",build_route:"Build road or ship",move_ship:"Move a ship",build_settlement:"Build settlement",build_city:"Upgrade to city",buy_development:"Buy development card",play_development:"Play development card",maritime_trade:"Trade with the bank",propose_trade:"Offer a trade",accept_trade:"Accept trade",reject_trade:"Decline trade",cancel_trade:"Cancel offer",counter_trade:"Counter-offer",confirm_trade:"Complete trade",build_knight:"Recruit knight",activate_knight:"Activate knight",promote_knight:"Promote knight",move_knight:"Move knight",displace_knight:"Displace knight",retreat_knight:"Retreat knight",chase_token:"Chase robber or pirate",build_wall:"Build city wall",improve_city:"Improve city",play_progress:"Play progress card",commercial_harbor_offer:"Commercial Harbor offer",discard_progress:"Discard progress card",choose_progress:"Choose progress card",progress_choice:"Resolve progress card",choose_city_loss:"Choose city to lose",move_number_token:"Move a home number token",end_turn:"End turn"};
const fallbackScenarios=[{id:"new-shores",title:"Heading for New Shores",players:[3,4]},{id:"four-islands",title:"The Four Islands",players:[3,4]}];
let scenarioCatalog=fallbackScenarios,supportsCitiesKnights=false,scenarioCapabilitiesReady=false,supportsGameOptions=false,supportsTurnRules=false,supportsPlayerTrade=false;
function toast(s){$("toast").textContent=s;$("toast").classList.add("show");setTimeout(()=>$("toast").classList.remove("show"),2400)}
async function api(path,opt={},authToken=token,timeoutMs=8000){let controller=typeof AbortController==="function"?new AbortController():null,timer=controller?setTimeout(()=>controller.abort(),timeoutMs):null;opt={...opt,headers:{"Content-Type":"application/json",...(opt.headers||{}),...(authToken?{Authorization:`Bearer ${authToken}`}:{})},...(controller?{signal:controller.signal}:{})};try{let r=await fetch(`/api${path}`,opt),j=null;try{j=await r.json()}catch{}if(!r.ok||j===null){let e=Error(j?.error||r.statusText||`Request failed (${r.status})`);e.status=r.status;e.payload=j;throw e}return j}catch(error){if(controller?.signal.aborted){let timeout=Error("Request timed out; checking the connection before another action.");timeout.code="TIMEOUT";throw timeout}throw error}finally{if(timer!==null)clearTimeout(timer)}}
function save(){if(room&&token)localStorage.setItem(`seafarers:${room}`,token);location.hash=room||""}
function setConnection(message=""){$("connectionStatus").textContent=message;$("connectionStatus").hidden=!message}
function resetConnection(){connectionFailures=0;setConnection()}
function resetInteraction(){resetPresentation();$("infoPopover").hidden=true;shownResultKey=null;$("tableMode").hidden=true;$("gameHeader").classList.remove("has-table-mode");resetBoardCamera();testFeedback=null;$("dialog").hidden=true;actionDialog=null;selectedType=null;selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;drag=null}
function selectLandingTab(tab){document.querySelectorAll("[data-tab]").forEach(x=>x.classList.toggle("active",x.dataset.tab===tab));$("createForm").hidden=tab!=="create";$("joinForm").hidden=tab!=="join";$("reconnectPanel").hidden=true}
function abandonReconnect(){sessionGeneration++;clearInterval(poll);poll=null;refreshInFlight=null;room=null;token=null;view=null;resetInteraction();resetConnection();if(history.replaceState)history.replaceState(null,"",location.pathname+location.search)}
function terminalSession(error,expectedRoom=room,expectedToken=token,generation=sessionGeneration){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return false;localStorage.removeItem(`seafarers:${expectedRoom}`);sessionGeneration++;clearInterval(poll);poll=null;refreshInFlight=null;room=null;token=null;view=null;resetInteraction();resetConnection();$("landing").hidden=false;$("lobby").hidden=true;$("table").hidden=true;$("roomBadge").textContent="";$("brandExpansion").textContent="";$("joinCode").value=expectedRoom;selectLandingTab("join");$("landingError").textContent=error.status===404?`Room ${expectedRoom} is no longer available on this server. Create or join another room.`:`Your saved seat for room ${expectedRoom} is no longer valid. Join again if the room is still open.`;if(history.replaceState)history.replaceState(null,"",location.pathname+location.search);return true}
function showReconnect(code,message="The server could not be reached."){resetInteraction();$("landing").hidden=false;$("lobby").hidden=true;$("table").hidden=true;$("createForm").hidden=true;$("joinForm").hidden=true;$("reconnectRoom").textContent=code;$("reconnectPanel").hidden=false;$("landingError").textContent=`${message} Try reconnecting; your saved seat has been kept.`;resetConnection()}
function acceptView(next,expectedRoom,expectedToken,generation){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken||next?.room!==expectedRoom)return false;if(view&&(!Number.isFinite(next.revision)||next.revision<=view.revision))return false;if(actionDialog&&(actionDialog.kind==="resource"?actionDialog.fingerprint!==resourceChoiceKey(next,actionDialog.type):(actionDialog.revision!==next.revision||actionDialog.seat!==next.seat))){closeDialog();selectedType=null;selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;toast("Game changed — choose the action again")}const previous=view;view=next;render();processGameEvents(previous,next);return true}
function enter(result){sessionGeneration++;clearInterval(poll);refreshInFlight=null;resetInteraction();token=result.token||token;view=result.view||result;room=view.room;$("reconnectPanel").hidden=true;$("landingError").textContent="";resetConnection();save();render();poll=setInterval(()=>void refresh(),1200)}
async function refresh(){if(!room||!token)return;if(refreshInFlight)return refreshInFlight;let expectedRoom=room,expectedToken=token,generation=sessionGeneration,task=(async()=>{try{let next=await api(`/rooms/${expectedRoom}`,{},expectedToken);if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return;resetConnection();acceptView(next,expectedRoom,expectedToken,generation)}catch(error){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return;if(error.status===403||error.status===404)return terminalSession(error,expectedRoom,expectedToken,generation);connectionFailures++;if(connectionFailures>=2)setConnection("Connection lost — reconnecting…");console.warn(error)}})();refreshInFlight=task;try{return await task}finally{if(refreshInFlight===task)refreshInFlight=null}}
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>{if(!$("reconnectPanel").hidden)abandonReconnect();selectLandingTab(b.dataset.tab)});
function setScenarioStatus(message,retry=false){let status=$("scenarioStatus"),button=$("retryScenarios");status.textContent=message;if(button){button.hidden=!retry;status.append(button)}}
function parseScenarioCapabilities(result){let items=(result.scenarios||[]).filter(item=>typeof item?.id==="string"&&typeof item?.title==="string"&&Array.isArray(item.players)).map(item=>({id:item.id,title:item.title,players:item.players.filter(n=>Number.isInteger(n)&&n>=3&&n<=6),target_score:Number.isInteger(item.target_score)?item.target_score:null,target_scores:item.target_scores&&typeof item.target_scores==="object"?item.target_scores:null,seafarers_only:item.seafarers_only===true,random_desert_players:Array.isArray(item.random_desert_players)?item.random_desert_players:[],random_board_players:Array.isArray(item.random_board_players)?item.random_board_players:[]})).filter(item=>item.players.length);if(!items.length)throw Error("No playable maps were advertised");let citiesKnights=Array.isArray(result.expansions)?result.expansions.includes("cities_knights"):items.some(item=>item.id==="base");return{items,citiesKnights,playerTrade:Array.isArray(result.game_options)&&result.game_options.includes("domestic_trade"),turnRules:Array.isArray(result.game_options)&&result.game_options.includes("turn_rule"),gameOptions:Array.isArray(result.game_options)&&["random_desert","friendly_robber","random_start","seed"].every(key=>result.game_options.includes(key))}}
function scenariosForMode(mode,catalog=scenarioCatalog){return catalog.filter(item=>["base","cities_knights"].includes(mode)?item.id==="base":item.id!=="base"&&!(mode==="combined"&&item.seafarers_only))}
function updatePlayerChoices(){let scenario=scenarioCatalog.find(item=>item.id===$("scenario").value),players=scenario?.players||[],current=+$("playerCount").value;$("playerCount").innerHTML=players.map(n=>`<option value="${n}">${n}</option>`).join("");if(players.includes(current))$("playerCount").value=String(current);$("playerCount").disabled=!scenarioCapabilitiesReady||!players.length;$("createRoomBtn").disabled=!scenarioCapabilitiesReady||!players.length;$("createRoomBtn").textContent="Open the room";const supported=Number.isInteger(scenario?.target_score),ck=["cities_knights","combined"].includes($("expansionMode").value);$("createTargetSetting").hidden=!supported;$("createTargetScore").disabled=!supported;if(supported)$("createTargetScore").value=String(scenarioTarget(scenario,$("playerCount").value)+(ck?(scenario.id==="base"?3:2):0));updateGameOptions()}
// A map's default victory target; some maps (The Treasure Islands) differ by player count.
function scenarioTarget(scenario,players){const target=scenario?.target_scores?.[String(players)];return Number.isInteger(target)?target:scenario?.target_score}
function updateScenarioChoices(){let mode=$("expansionMode").value,current=$("scenario").value,options=scenariosForMode(mode);renderHeroArt(mode);$("scenario").innerHTML=options.map(item=>`<option value="${esc(item.id)}">${esc(item.title)}</option>`).join("");if(options.some(item=>item.id===current))$("scenario").value=current;$("scenario").disabled=!scenarioCapabilitiesReady||!options.length;updatePlayerChoices()}
function updateExpansionChoices(){let current=$("expansionMode").value,modes=[...(scenarioCatalog.some(s=>s.id==="base")?[["base","Base game"]]:[]),["seafarers","Seafarers"],...(supportsCitiesKnights?[["cities_knights","Cities & Knights"],["combined","Seafarers + Cities & Knights"]]:[])];$("expansionMode").innerHTML=modes.map(([id,title])=>`<option value="${id}">${title}</option>`).join("");$("expansionMode").value=modes.some(([id])=>id===current)?current:modes[0][0];$("expansionMode").disabled=!scenarioCapabilitiesReady;updateScenarioChoices()}
async function loadScenarioCapabilities(){scenarioCapabilitiesReady=false;$("createRoomBtn").disabled=true;$("createRoomBtn").textContent="Checking available maps…";$("expansionMode").disabled=$("scenario").disabled=$("playerCount").disabled=true;setScenarioStatus("Checking this server’s available maps…");try{let parsed=parseScenarioCapabilities(await api("/scenarios",{},null));scenarioCatalog=parsed.items;supportsCitiesKnights=parsed.citiesKnights;supportsGameOptions=parsed.gameOptions;supportsTurnRules=parsed.turnRules;supportsPlayerTrade=parsed.playerTrade;scenarioCapabilitiesReady=true;setScenarioStatus(supportsGameOptions?"":"Restart the server to enable the new game options.");updateExpansionChoices()}catch(error){scenarioCatalog=fallbackScenarios;supportsCitiesKnights=false;supportsGameOptions=false,supportsTurnRules=false;supportsPlayerTrade=false;scenarioCapabilitiesReady=true;setScenarioStatus("Could not confirm the server’s maps. Showing the standard Seafarers maps.",true);updateExpansionChoices()}}
function updateGameOptions(){
  $("createGameOptions").hidden=!supportsGameOptions;
  $("playerTradeSetting").hidden=$("playerTradeHelp").hidden=!supportsPlayerTrade;
  $("disablePlayerTrade").disabled=!supportsPlayerTrade;
  const extended=Number($("playerCount").value)>=5;
  $("pairedRulesHelp").hidden=!extended;
  $("turnRuleSetting").hidden=!extended||!supportsTurnRules;
  $("turnRule").disabled=!extended||!supportsTurnRules;
  if(!extended)$("turnRule").value="paired";
  $("pairedRulesHelp").textContent=$("turnRule").value==="classic"?"Classic special building (Beta): each other player may build after every normal turn. Build ships and knights, activate or promote knights, and improve cities. No trades, card play, ship moves or wins.":"Paired-player turns: after each normal turn, the player three seats ahead may build, bank trade and play cards. No extra dice roll or player trades; either player can win.";
  const scenario=scenarioCatalog.find(s=>s.id===$("scenario").value),movable=scenario?.random_desert_players?.includes(Number($("playerCount").value)),shuffled=scenario?.random_board_players?.includes(Number($("playerCount").value));
  $("randomDesert").disabled=!supportsGameOptions||!movable;
  if(!movable)$("randomDesert").checked=false;
  $("randomDesertHelp").textContent=movable?"Swaps the desert with a random tile on the starting island; resource counts and number tokens stay the same.":shuffled?"This map gets freshly shuffled terrain and number tokens every game.":scenario?.id==="through-the-desert"?"This map keeps its desert belt fixed.":"This map/player count has no movable desert.";
}
function gameOptionsText(){const options=view.game?.options||view.options;if(!options)return "";return `${view.player_count>=5?(options.turn_rule==="classic"?"Classic special building (Beta) · ":"Paired-player turns · "):""}${options.friendly_robber?"Friendly robber & pirate":"Standard robber & pirate"} · ${options.random_board||view.options?.random_board?"Random board":options.random_desert?"Random desert":"Fixed map"} · ${options.random_start?"Random first player":"Host starts"}${options.domestic_trade===false?" · Player trades disabled (bank & harbors available)":""}${view.seed!=null?` · Seed ${view.seed}`:""}`}
// The landing illustration follows the selected mode, reusing the board's tile and piece models.
// Pieces: [model, seat, tile index, x offset, y offset, scale]; scenery under a piece is cleared.
const heroScenes={
  base:{tiles:["hills","fields","forest"],pieces:[["settlement",0,1,0,-4,1.4],["road",1,1,2,24,1.05]],note:"Base game · settle the island, trade with your neighbours and race to the victory target."},
  seafarers:{tiles:["sea","pasture","sea"],pieces:[["ship",1,0,2,-8,1.35],["settlement",0,1,4,-8,1.35]],note:"Seafarers · build ships, explore the sea and earn bonus points on new islands."},
  cities_knights:{tiles:["mountains","fields","pasture"],pieces:[["city",2,1,0,-4,1.3],["knight",3,2,10,10,1.3]],note:"Cities & Knights · improve your cities, trade commodities and defend Catan from the barbarians."},
  combined:{tiles:["sea","fields","pasture"],pieces:[["ship",1,0,2,-8,1.35],["city",2,1,0,-4,1.3],["knight",3,2,10,10,1.3]],note:"Seafarers + Cities & Knights · sail to new islands while you improve cities and raise knights."},
};
const heroTileAt=[[0,0],[100,-16],[200,0]],heroFootprint={settlement:[12,10],city:[19,14],road:[16,6],ship:[21,8],knight:[12,12]};
function heroTile(kind,pieces){
  const faces=CatanArt.model(kind),parts=new Map();
  for(const f of faces)if(f.part){const xy=parts.get(f.part)||[];xy.push(...f.v);parts.set(f.part,xy)}
  const blocked=new Set([...parts].filter(([,points])=>{const cx=points.reduce((n,p)=>n+p[0],0)/points.length,cy=points.reduce((n,p)=>n+p[1],0)/points.length,r=Math.max(...points.map(p=>Math.hypot(p[0]-cx,p[1]-cy)));return pieces.some(([piece,,,dx,dy,scale])=>{const [rx,ry]=(heroFootprint[piece]||[14,14]).map(n=>n*scale+r);return ((cx-dx)/rx)**2+((cy-dy)/ry)**2<1})}).map(([part])=>part));
  return faces.filter(f=>!blocked.has(f.part));
}
function renderHeroArt(mode=$("expansionMode").value){
  const key=heroScenes[mode]?mode:"base",scene=heroScenes[key],hero=$("heroIsland");
  if(hero.dataset.mode===key&&hero.innerHTML)return;
  hero.dataset.mode=key;
  const tiles=scene.tiles.map((kind,i)=>`<g class="hero-tile" transform="translate(${heroTileAt[i][0]} ${heroTileAt[i][1]})">${CatanArt.paths(heroTile(kind,scene.pieces.filter(p=>p[2]===i)))}</g>`).join("");
  const pieces=scene.pieces.map(([kind,seat,tile,dx,dy,scale])=>`<g class="hero-piece" transform="translate(${heroTileAt[tile][0]+dx} ${heroTileAt[tile][1]+dy}) scale(${scale})">${CatanArt.paths(CatanArt.model(kind,colors[seat]))}</g>`).join("");
  hero.innerHTML=`<svg viewBox="-50 -88 300 132" focusable="false">${tiles}${pieces}</svg>`;
  $("heroModeNote").textContent=scene.note;
}
renderHeroArt();
$("playerCount").onchange=()=>{const scenario=scenarioCatalog.find(item=>item.id===$("scenario").value);if(scenario?.target_scores&&!$("createTargetScore").disabled)$("createTargetScore").value=String(scenarioTarget(scenario,$("playerCount").value));updateGameOptions()};$("turnRule").onchange=updateGameOptions;
$("expansionMode").onchange=updateScenarioChoices;$("scenario").onchange=updatePlayerChoices;$("retryScenarios").onclick=loadScenarioCapabilities;void loadScenarioCapabilities();
$("createForm").onsubmit=async e=>{e.preventDefault();let mode=$("expansionMode").value;try{enter(await api("/rooms",{method:"POST",body:JSON.stringify({name:$("createName").value,scenario_id:$("scenario").value,player_count:+$("playerCount").value,...(!$("createTargetScore").disabled?{target_score:Number($("createTargetScore").value)}:{}),...(supportsGameOptions?{options:{random_start:$("randomStart").checked,random_desert:!$("randomDesert").disabled&&$("randomDesert").checked,friendly_robber:$("friendlyRobber").checked,...(supportsPlayerTrade?{domestic_trade:!$("disablePlayerTrade").checked}:{}),...(!$("turnRule").disabled?{turn_rule:$("turnRule").value}:{})},...($("gameSeed").value.trim()!==""?{seed:Number($("gameSeed").value)}:{})}:{}),expansions:["cities_knights","combined"].includes(mode)?["cities_knights"]:[]})},null))}catch(x){$("landingError").textContent=x.message}};
$("lobbyTargetForm").onsubmit=async e=>{e.preventDefault();if(await post("configure",{target_score:Number($("lobbyTargetScore").value)}))toast("Victory target updated")};
$("joinForm").onsubmit=async e=>{e.preventDefault();let joiningRoom=$("joinCode").value.trim().toUpperCase();try{enter(await api(`/rooms/${joiningRoom}/join`,{method:"POST",body:JSON.stringify({name:$("joinName").value})},null))}catch(x){$("landingError").textContent=x.message}};
$("copyLink").onclick=async()=>{if(await copyText($("shareUrl").value))toast("Join link copied");else{$("shareUrl").focus();$("shareUrl").select();toast("Link selected — press Ctrl+C")}};
async function post(command,data={},onError=null){if(!room||!token||!view)return false;let expectedRoom=room,expectedToken=token,generation=sessionGeneration,revision=view.revision;try{let next=await api(`/rooms/${expectedRoom}/${command}`,{method:"POST",body:JSON.stringify({revision,...data})},expectedToken);if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return false;resetConnection();acceptView(next,expectedRoom,expectedToken,generation);return true}catch(e){if(generation!==sessionGeneration||room!==expectedRoom||token!==expectedToken)return false;if(e.status===404||(e.status===403&&/token|seat/i.test(e.message))){terminalSession(e,expectedRoom,expectedToken,generation);return false}onError?.(e);toast(e.message);await refresh();return false}}
$("readyBtn").onclick=()=>post("configure",{ready:!view.seats[view.seat].ready});$("fillBots").onclick=()=>post(view.seats.some(s=>s.bot)?"remove-bots":"fill-bots",view.seats.some(s=>s.bot)?{}:{policy:$("botPolicy").value,max_requests:Number($("jevMaxRequests").value),seat_policies:seatLineup()});
let seatPolicyChoices={},seatPolicyRoom=null;
function seatLineup(){const lineup={};const policies=view.bot_policies||["local"];for(const [seat,policy] of Object.entries(seatPolicyChoices))if(policies.includes(policy)&&view.seats[seat]&&!view.seats[seat].name)lineup[seat]=policy;return lineup}
function botPolicyName(policy){return {local:"Local bot",carbon:"Carbon",["carbon-trader"]:"Carbon Trader",builder:"Builder",["builder-v2"]:"Builder v2",["builder-v2-trader"]:"Builder v2 + Trader",["builder-tuned"]:"Tuned Builder",["builder-classic"]:"Classic Builder",lookahead:"Look-ahead Builder",mcts:"MCTS",jev:"JEV"}[policy]||policy}
function seatPolicySelect(seat){const policies=view.bot_policies||["local"],chosen=seatPolicyChoices[seat]??$("botPolicy").value;const options=[["local","Local bot"],["carbon","Carbon"],["carbon-trader","Carbon Trader"],["builder","Builder"],["builder-v2","Builder v2"],["builder-v2-trader","Builder v2 + Trader"],["builder-tuned","Tuned Builder"],["builder-classic","Classic Builder"],["lookahead","Look-ahead Builder"],["mcts","MCTS"],["jev","JEV"]].filter(([value])=>policies.includes(value)).map(([value,label])=>`<option value="${value}"${value===chosen?" selected":""}>${label}</option>`).join("");return `<label class="seat-policy">Bot<select data-seat-policy="${seat}">${options}</select></label>`}
function bindSeatPolicies(){document.querySelectorAll("[data-seat-policy]").forEach(select=>{select.onchange=()=>{seatPolicyChoices[select.dataset.seatPolicy]=select.value}})}
$("botPolicy").onchange=()=>{seatPolicyChoices={};renderBotPolicy();renderLobby()};
$("useLocalBots").onclick=()=>post("bots",{command:"use-local"});
function renderBotPolicy(){
  const policies=view.bot_policies||["local"],jev=policies.includes("jev"),filled=view.seats.some(s=>s.bot);
  $("botPolicySetting").hidden=!view.is_host||!view.bot_policies;
  $("botPolicy").querySelector('option[value="jev"]').disabled=!jev;
  $("botPolicy").querySelector('option[value="builder"]').disabled=!policies.includes("builder");
  $("botPolicy").querySelector('option[value="builder-v2"]').disabled=!policies.includes("builder-v2");
  $("botPolicy").querySelector('option[value="builder-v2-trader"]').disabled=!policies.includes("builder-v2-trader");
  $("botPolicy").querySelector('option[value="mcts"]').disabled=!policies.includes("mcts");
  $("botPolicy").querySelector('option[value="builder-tuned"]').disabled=!policies.includes("builder-tuned");
  $("botPolicy").querySelector('option[value="builder-classic"]').disabled=!policies.includes("builder-classic");
  $("botPolicy").querySelector('option[value="lookahead"]').disabled=!policies.includes("lookahead");
  $("botPolicy").querySelector('option[value="carbon"]').disabled=!policies.includes("carbon");
  $("botPolicy").querySelector('option[value="carbon-trader"]').disabled=!policies.includes("carbon-trader");
  if(!policies.includes($("botPolicy").value))$("botPolicy").value="local";
  if(filled){$("botPolicy").value=view.seats.find(s=>s.bot)?.bot_policy||"local";$("jevMaxRequests").value=String(view.jev?.max_requests??1000)}
  $("botPolicy").disabled=filled;
  $("jevMaxRequests").disabled=filled;
  const selected=$("botPolicy").value==="jev";
  $("jevBudgetSetting").hidden=!selected;
  $("botPolicyHelp").textContent=$("botPolicy").value==="builder-v2"?"Builder v2: mode-tuned Setup v2 weights + 1-ply snake-draft lookahead (+36 to +55 Elo in C&K, +58 Elo in Seafarers, +30 to +37 Elo in Base no-trade). 3–4 players. Each open seat below can pick a different bot.":$("botPolicy").value==="builder-v2-trader"?"Builder v2 + Trader: Builder v2 with domestic player trading (CKNegotiator in Cities & Knights, TurnsToBuildNegotiator in Base/Seafarers). 3–4 players with player trades enabled.":$("botPolicy").value==="builder-tuned"?"Builder with the 2026-10-06 CMA-ES tuned weights but without port-aware planning (about +8 to +11 points over Classic Builder against Classic Builder, MCTS and AlphaBeta in headless tests). Base game, 3–4 players. Each open seat below can pick a different bot.":$("botPolicy").value==="builder-classic"?"The original Base Builder with hand-set weights (the Base default before October 2026). Base game, 3–4 players. Each open seat below can pick a different bot.":$("botPolicy").value==="lookahead"?"Experimental: the Seafarers Builder plus a 2-round look-ahead at the start of each of its turns (up to 2 s per search) and learned setup placement (except on Fog Islands). About +6 to +15 points over the Builder in headless tests. Seafarers only (New Shores, Four Islands, Fog Islands, Oceania, Through the Desert), 3–4 players.":$("botPolicy").value==="mcts"?"MCTS plans trades and construction within its current turn. Base and New Shores, with optional C&K, 3–6 players using paired turns. Free and local; declines player trade offers.":$("botPolicy").value==="builder"?"Builder plans construction and bank/port trades. Base games use tuned weights plus port-aware planning (+5 to +7.5 points over Tuned Builder in headless tests). Expansion games use trained building, sailing and C&K priorities. Free and local; declines player trade offers.":selected?"JEV uses your server’s Typesafe API account. The request limit covers all JEV opponents; a decision may use several requests.":jev?"Wait for friends to join, then choose JEV to fill the remaining seats with AI opponents.":"To enable JEV, start this server with TYPESAFE_API_KEY or --jev-key-file PATH.";
}
function renderJevStatus(){
  const active=view.seats.some(s=>s.bot_policy==="jev");
  $("jevStatus").hidden=!active;
  $("jevStatus").textContent=active?`JEV API requests: ${view.jev?.requests??0} / ${view.jev?.max_requests??1000}${view.bot_thinking!=null?" · Choosing a move…":""}`:"";
  $("botError").hidden=!view.bot_error;$("botError").textContent=view.bot_error||"";
  $("useLocalBots").hidden=!view.is_host||!view.seats.some(s=>["jev","builder","builder-v2","builder-v2-trader","builder-tuned","builder-classic","lookahead","carbon","carbon-trader","mcts"].includes(s.bot_policy));
  $("useLocalBots").disabled=!!view.test?.editing;
  $("botStep").disabled=!!view.test?.editing||view.bot_thinking!=null;
}$("startBtn").onclick=()=>post("start");
$("botToggle").onclick=()=>post("bots",{command:view.bots_paused?"resume":"pause"});$("botStep").onclick=async()=>{if(!view?.bots_paused&&!await post("bots",{command:"pause"}))return;await post("bots",{command:"step"})};
$("report").onclick=async()=>{try{let report=await api(`/rooms/${room}/report`),text=JSON.stringify(report,null,2);if(await copyText(text))toast("Sanitized report copied");else{let a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type:"application/json"}));a.download=`seafarers-${room}-report.json`;a.click();URL.revokeObjectURL(a.href);toast("Sanitized report downloaded")}}catch(e){toast(e.message)}};
async function copyText(text){try{if(navigator.clipboard&&isSecureContext){await navigator.clipboard.writeText(text);return true}}catch{}let area=document.createElement("textarea");area.value=text;area.style.position="fixed";area.style.opacity="0";document.body.append(area);area.select();let ok=false;try{ok=document.execCommand("copy")}catch{}area.remove();return ok}
function expansionNames(){let values=view?.expansions||["seafarers"];return values.map(x=>x==="cities_knights"?"Cities & Knights":"Seafarers")}
function render(){if(!view)return;$("landing").hidden=true;$("lobby").hidden=view.started;$("table").hidden=!view.started;$("roomBadge").textContent=`Room ${view.room}`;$("brandExpansion").textContent=expansionNames().join(" + ").toUpperCase()||"BASE GAME";if(!view.started)renderLobby();else renderGame()}
function renderLobby(){renderBotPolicy();$("lobbyOptions").textContent=gameOptionsText();const target=view.target_score;$("lobbyTargetInfo").textContent=target?`First to ${target} VP on their turn wins.`:"";$("lobbyTargetForm").hidden=!view.is_host||!Number.isInteger(target);if(document.activeElement!==$("lobbyTargetScore"))$("lobbyTargetScore").value=String(target||"");$("lobbyTitle").textContent=view.scenario.title;$("lobbyExpansions").textContent=expansionNames().join(" + ")||"Base game";$("shareUrl").value=`${location.origin}/#${view.room}`;if(seatPolicyRoom!==view.room){seatPolicyRoom=view.room;seatPolicyChoices={}}const chooser=view.is_host&&!view.seats.some(s=>s.bot)&&(view.bot_policies||[]).length>1;const seatsHtml=view.seats.map(s=>`<div class="seat" style="--seat-color:${colors[s.seat]}"><i class="pawn"></i><div><strong>${esc(s.name||"Open seat")}</strong><small>${s.bot?(s.bot_policy==="local"?"Local bot":`${botPolicyName(s.bot_policy)} opponent`):s.name?(s.ready?"Ready to play":"Getting ready"):"Waiting for a player"}</small>${!s.name&&chooser?seatPolicySelect(s.seat):""}</div></div>`).join("");if($("seats").innerHTML!==seatsHtml){$("seats").innerHTML=seatsHtml;bindSeatPolicies()}let me=view.seats[view.seat];$("readyBtn").textContent=me.ready?"Ready ✓":"I’m ready";$("fillBots").hidden=!view.is_host;$("fillBots").textContent=view.seats.some(s=>s.bot)?"Open bot seats":"Fill open seats with bots";$("startBtn").hidden=!view.is_host;$("startBtn").disabled=view.seats.some(s=>!s.name||(!s.bot&&!s.ready))}
function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
const cityAbilities={SCIENCE:{name:"Aqueduct",icon:"💧",effect:"When a roll other than 7 gives you no resources or commodities, choose one resource from the bank."},TRADE:{name:"Trading House",icon:"⚖",effect:"Trade any commodity at a 2:1 rate with the bank."},POLITICS:{name:"Fortress",icon:"🏰",effect:"You can promote strong knights to mighty knights (strength 3)."}};
function improvementBadge(track,level){const a=cityAbilities[track];return `<button class="track-${track.toLowerCase()} improvement-badge ${level>=3?"ability-unlocked":""}" data-improvement="${track}" title="${esc(`${level>=3?`${a.name} unlocked · `:`${a.name} at level 3 · `}${a.effect}`)}">${pretty(track)} <b>${level}</b>${level>=3?` <span class="ability-mark" aria-label="${esc(a.name)} unlocked">${a.icon}</span>`:""}</button>`}
function showImprovement(track){const a=cityAbilities[track],level=view.game.you?.improvements?.[track]||0,choices=improveActions(view.game,track);openDialog(`${pretty(track)} · level ${level}`,`<div class="ability-description"><span aria-hidden="true">${a.icon}</span><h3>${a.name}${level>=3?" unlocked":" · unlocks at level 3"}</h3><p>${esc(a.effect)}</p></div>${choices.length?`<div class="confirmation-buttons"><button id="improveTrack" class="primary">Improve to level ${level+1}${actionCost(choices[0])?` · ${esc(actionCost(choices[0]).replace(/^Cost:\s*/,""))}`:""}</button></div>`:""}`);if(choices.length){const expected={room,token,revision:view.revision,seat:view.seat};$("improveTrack").onclick=()=>{closeDialog();if(room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat)return toast("Game changed — choose the improvement again");const now=improveActions(view.game,track);if(!now.length)return toast("You can no longer improve that track");if(now.some(hasTarget))return startImprovement(track,now);submit(now[0])}}}
function improvementSummary(values){return Object.entries(values||{}).map(([track,level])=>`${pretty(track)} ${level}${level>=3?` · ${cityAbilities[track]?.name||""}`:""}`).join(" · ")}
function cardName(card){return pretty(typeof card==="string"?card:card?.name||card?.card||"Progress card")}
// Compact public seat summary: icon chips with labels; full text lives in the details popover.
function playerCard(p,g,own=false,pinned=null){
  const ck=hasCitiesKnights(),name=view.seats[p.id]?.name||p.name||`Player ${p.id+1}`,current=g.current_player===p.id,score=own?(p.score??0):(p.visible_score??0);
  return `<div ${own?'id="yourPlayer"':""} class="player ${own?"your-player":""} ${current?"current":""}" data-player="${p.id}" style="--seat-color:${colors[p.id]}" role="group" tabindex="0" aria-label="${esc(name)} · ${score} VP${current?" · taking a turn":""} · press Enter for details"><div class="player-line"><span class="seat-avatar" aria-hidden="true">${esc(name[0]?.toUpperCase()||"?")}<small class="seat-number" title="Player ${p.id+1}">${p.id+1}</small></span><span class="player-name" title="${esc(name)}">${esc(name)}${(()=>{const order=g.turn_order&&String(g.phase).startsWith("setup")?`Start ${g.turn_order.indexOf(p.id)+1}/${g.turn_order.length}`:"",who=own?(p.id===view.seat?(name==="You"?"":"You"):"Playing as"):"";return who||order?`<small>${[who,order].filter(Boolean).join(" · ")}</small>`:""})()}</span><span class="player-score">${score} <small${own?' title="Includes your hidden victory points"':""}>VP</small></span></div><div class="player-chips">${playerChips(p,g,ck,pinned)}</div></div>`;
}
const chipIcons={
 hand:'<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="3.5" width="11" height="15" rx="2" fill="#4b7269" stroke="#f8eccf" stroke-width="1.3"/><rect x="9" y="6" width="11" height="15" rx="2" fill="#6d978a" stroke="#f8eccf" stroke-width="1.3"/></svg>',
 development:'<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="3" width="14" height="18" rx="2.2" fill="#7c6a93" stroke="#f3e7c7" stroke-width="1.3"/><path d="m12 7.3 1.4 2.9 3.1.4-2.3 2.1.6 3.1-2.8-1.5-2.8 1.5.6-3.1-2.3-2.1 3.1-.4Z" fill="#f1d27a"/></svg>',
 progress:'<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="3" width="14" height="18" rx="2.2" fill="#f4ecd4" stroke="#7b7a62" stroke-width="1.2"/><path d="M8 8h8" stroke="#75a882" stroke-width="2.4"/><path d="M8 12h8" stroke="#d5b45e" stroke-width="2.4"/><path d="M8 16h8" stroke="#829aca" stroke-width="2.4"/></svg>',
 knight:'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 13.5c0-5.2 2.7-8.8 6-8.8s6 3.6 6 8.8V19H6Z" fill="#9db0b7" stroke="#3d5660" stroke-width="1.3"/><path d="M8.3 11.6h7.4v2.6H8.3Z" fill="#26404a"/><path d="M12 4.7v6.9" stroke="#3d5660" stroke-width="1.2"/><path d="M8.6 4.8c1.4-2.6 5.4-2.6 6.8 0Z" fill="#c45b4a"/></svg>',
 shield:'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.8 19.2 5.4v6.1c0 4.7-3.2 8-7.2 9.7-4-1.7-7.2-5-7.2-9.7V5.4Z" fill="#286d5c" stroke="#e8d9a8" stroke-width="1.2"/><path d="m8.8 12 2.2 2.2 4.2-4.6" fill="none" stroke="#fff7e2" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
 defender:'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7.5 2.5h3.3l1.2 5.5-3.4 1ZM16.5 2.5h-3.3L12 8l3.4 1Z" fill="#c45b4a"/><circle cx="12" cy="14.6" r="6" fill="#e5bb4f" stroke="#8a6524" stroke-width="1.2"/><path d="m12 11.2 1 2.1 2.3.3-1.7 1.6.4 2.3-2-1.1-2 1.1.4-2.3-1.7-1.6 2.3-.3Z" fill="#fff4cf"/></svg>',
 wall:'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 20V9h3V6h3.2v3h4.6V6h3.2v3h3v11Z" fill="#b68f79" stroke="#6f554b" stroke-width="1.2"/><path d="M3.5 13.5h17m-17 3.5h17M8.5 13.5V17m7-3.5V17M12 9v4.5" stroke="#eee0bd" stroke-width="1"/></svg>',
 road:color=>`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4.5 18.5 19.5 5.5" stroke="#2f2a24" stroke-width="6.6" stroke-linecap="round"/><path d="M4.5 18.5 19.5 5.5" stroke="${color}" stroke-width="4.2" stroke-linecap="round"/></svg>`,
};
const trackNames={SCIENCE:"Science",TRADE:"Trade",POLITICS:"Politics"};
function knightStats(p,g){const knights=Object.values(g.knights||{}).filter(k=>k.owner===p.id),active=knights.filter(k=>k.active);return{total:knights.length,active:active.length,defense:active.reduce((n,k)=>n+({BASIC:1,STRONG:2,MIGHTY:3}[k.level]||Number(k.level)||0),0)}}
function improvementPips(levels){return `<span class="improvement-pips" aria-hidden="true">${Object.keys(trackNames).map(track=>`<span class="pip-track pip-${track.toLowerCase()}">${Array.from({length:5},(_,i)=>`<i${i<(levels?.[track]||0)?' class="on"':""}></i>`).join("")}</span>`).join("")}</span>`}
function playerChips(p,g,ck,pinned=null){
  const plural=(n,word)=>`${n} ${word}${n===1?"":"s"}`,award='<i class="award-mark" aria-hidden="true">+2</i>',chips=[];
  const chip=(kind,icon,value,label,extra="",after="")=>`<span class="pchip pchip-${kind}${extra}" data-chip="${kind}" role="img" aria-label="${esc(label)}" title="${esc(label)}">${icon}<b>${value}</b>${after}</span>`;
  const hand=p.public_hand_count??0;chips.push(chip("hand",chipIcons.hand,hand,`${plural(hand,"card")} in hand`));
  if(ck)chips.push(chip("progress",chipIcons.progress,p.progress_count??0,plural(p.progress_count??0,"progress card")));
  else if(p.development_count!=null)chips.push(chip("development",chipIcons.development,p.development_count,plural(p.development_count,"development card")));
  if(!ck){const knights=p.played_knights??0;chips.push(chip("knights",chipIcons.knight,knights,`${plural(knights,"played knight")}${p.has_largest_army?" · Largest Army +2 VP":""}`,p.has_largest_army?" award":"",p.has_largest_army?award:""))}
  if(Number.isInteger(p.longest_route)){
    const held=!!p.has_longest_route,label=`Longest road ${p.longest_route}${held?" · holds Longest Road +2 VP":""}`;
    chips.push(`<button type="button" class="pchip pchip-road${held?" award":""}" data-chip="road" data-road-player="${p.id}" aria-pressed="${pinned===p.id}" aria-label="${esc(label)} · show on the board" title="${esc(label)} · hover or tap to show it on the board">${chipIcons.road(colors[p.id])}<b>${p.longest_route}</b>${held?award:""}</button>`);
  }else if(p.has_longest_route)chips.push(chip("road",chipIcons.road(colors[p.id]),"+2","Longest Road · +2 VP"," award"));
  // Improvements, walls and knight counts live in the seat details (tap the card); the card keeps what you scan for.
  if(ck){const s=knightStats(p,g);chips.push(chip("defense",chipIcons.shield,s.defense,`Defense ${s.defense} · ${s.active} of ${plural(s.total,"knight")} active`))}
  if(p.defender_points)chips.push(chip("defender",chipIcons.defender,p.defender_points,`Defender of Catan · ${p.defender_points} VP`," award"));
  return chips.join("");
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
// Human-facing help only; the engine's legal actions remain authoritative.
const developmentCards={
  KNIGHT:"Move the robber and steal one random resource card from an eligible opponent beside its new tile. In Seafarers, you may move the pirate instead. Played knights count toward Largest Army.",
  ROAD_BUILDING:"Build up to two roads for free, following normal placement rules and using your available pieces. In Seafarers, you may build ships instead of either or both roads.",
  YEAR_OF_PLENTY:"Take two resource cards of your choice from the bank. They may be the same resource. If only one resource card remains in the bank, take that one.",
  MONOPOLY:"Choose one resource. Every opponent gives you all of their cards of that resource.",
  VICTORY_POINT:"Adds 1 victory point to your private score immediately, even when bought this turn. You never need to play this card. Your full score is revealed when the game ends."
};
function developmentCardState(card,fresh=false){
  const g=view.game,owned=(fresh?g.you?.new_development_cards:g.you?.development_cards)?.includes(card);
  const actions=owned&&!fresh&&card!=="VICTORY_POINT"&&g.winner==null?humanActions(g).filter(a=>a.type==="play_development"&&a.card===card):[];
  const message=!owned?"This card is no longer in your hand.":card==="VICTORY_POINT"?"Already counted in your score. No action is needed.":g.winner!=null?"The game is over.":fresh?"Bought this turn — you can inspect it now and play it on a later turn.":actions.length?"Ready to play. You’ll confirm before using the card.":g.current_player!==g.you?.id?"Wait for your turn.":g.special_build?.is_special?"Development cards cannot be played during the classic special building phase.":!["roll","action"].includes(g.phase)?"Finish the current choice first.":card==="YEAR_OF_PLENTY"&&Object.values(g.bank||{}).every(n=>n===0)?"The bank has no resource cards available.":"No legal play right now. Only one development card may be played per turn.";
  return {actions,message};
}
function chooseDevelopmentCards(actions){
  const cards=[...new Set(actions.map(a=>a.card))];
  if(cards.length===1)return showDevelopmentCard(cards[0]);
  openDialog("Choose a development card",cards.map(card=>`<button data-inspect-development="${card}">${actionChoiceArt({type:"play_development",card})}<span>${pretty(card)}</span></button>`).join(""));
  $("dialogBody").className="choice-grid";
  $("dialogBody").querySelectorAll("[data-inspect-development]").forEach(b=>b.onclick=()=>showDevelopmentCard(b.dataset.inspectDevelopment));
}
function showDevelopmentCard(card,fresh=false){
  if(!developmentCards[card])return;
  const {actions,message}=developmentCardState(card,fresh),art=developmentArt[card];
  const timing=card==="VICTORY_POINT"?"":"Play before or after rolling, at most one development card per turn. Cards bought this turn must wait until a later turn.";
  const next=card==="KNIGHT"?"After confirming, choose where to move the token on the board.":card==="ROAD_BUILDING"?"After confirming, choose highlighted edges on the board to build.":"";
  openDialog(pretty(card),`<div class="progress-card-info development-card-info"><svg viewBox="0 0 80 64" aria-hidden="true">${art.art}</svg><strong>Development card</strong><p>${esc(developmentCards[card])}</p>${timing?`<p>${esc(timing)}</p>`:""}<p class="progress-availability">${esc(message)}${actions.length&&next?` ${esc(next)}`:""}</p><button id="playHeldDevelopment" class="primary" ${actions.length?"":"disabled"}>${card==="VICTORY_POINT"?"Counted automatically":"Play this card"}</button></div>`);
  const expected=actionDialog={room,token,revision:view.revision,seat:view.seat};
  $("playHeldDevelopment").onclick=()=>{
    if(actionDialog!==expected||room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat){closeDialog();return toast("Game changed — choose the card again")}
    const current=developmentCardState(card,fresh).actions;
    if(!current.length)return showDevelopmentCard(card,fresh);
    closeDialog();selectedType="play_development";selectedProgressCard=null;selectedSource=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;
    if(card==="YEAR_OF_PLENTY"&&current.length>1&&current.every(a=>Array.isArray(a.resources)))return yearOfPlentyPicker(current);
    choose(current);
  };
}
function yearOfPlentyPicker(actions){
  const key=list=>[...list].sort().join("+"),legal=new Map(actions.map(a=>[key(a.resources),a]));
  const count=Math.max(...actions.map(a=>a.resources.length)),names=["BRICK","LUMBER","WOOL","GRAIN","ORE"].filter(r=>actions.some(a=>a.resources.includes(r)));
  const limit=r=>Math.max(...actions.map(a=>a.resources.filter(x=>x===r).length)),bank=view.game?.bank||{};
  const picked=Object.fromEntries(names.map(r=>[r,0]));
  openDialog("Year of Plenty",`<section class="resource-picker"><p class="picker-intro">Take ${count===1?"the last resource card":"any 2 resource cards"} from the bank${count>1?" — two of the same kind is fine":""}.</p><div class="resource-picker-grid">${names.map(r=>`<div class="picker-card" data-choice="${r}"><button class="picker-art" data-add="${r}" aria-label="Add one ${pretty(r)}"><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg><strong>${pretty(r)}</strong></button><small>${bank[r]??"?"} in bank</small><div class="picker-stepper"><button data-remove="${r}" aria-label="Remove one ${pretty(r)}" disabled>−</button><output id="yop-${r}">0</output><button data-add="${r}" aria-label="Add one ${pretty(r)}">+</button></div></div>`).join("")}</div><div class="picker-footer"><p id="resourceSummary" aria-live="polite"></p><div class="picker-buttons"><button id="resourceReset" disabled>Clear</button><button id="resourceConfirm" class="primary" disabled>Take resources</button></div></div></section>`);
  $("dialogBody").className="resource-choice-dialog";
  const expected=actionDialog={room,token,revision:view.revision,seat:view.seat};
  const chosen=()=>names.flatMap(r=>Array(picked[r]).fill(r)),total=()=>chosen().length;
  const update=()=>{
    const list=chosen(),match=list.length===count?legal.get(key(list)):null;
    for(const r of names){$("yop-"+r).textContent=String(picked[r]);document.querySelector(`[data-choice="${r}"]`)?.classList.toggle("picked",picked[r]>0)}
    for(const b of document.querySelectorAll("[data-add]"))b.disabled=total()>=count||picked[b.dataset.add]>=limit(b.dataset.add);
    for(const b of document.querySelectorAll("[data-remove]"))b.disabled=picked[b.dataset.remove]<=0;
    $("resourceConfirm").disabled=!match;$("resourceReset").disabled=!list.length;
    $("resourceConfirm").textContent=match?`Take ${list.map(pretty).join(" + ")}`:"Take resources";
    $("resourceSummary").textContent=list.length<count?`Choose ${count-list.length} more.`:match?"Ready.":"The bank cannot supply that combination.";
  };
  for(const b of document.querySelectorAll("[data-add],[data-remove]"))b.onclick=()=>{const r=b.dataset.add||b.dataset.remove;picked[r]=Math.max(0,picked[r]+(b.dataset.add?1:-1));update()};
  $("resourceReset").onclick=()=>{for(const r of names)picked[r]=0;update()};
  $("resourceConfirm").onclick=()=>{
    if(actionDialog!==expected||room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat){closeDialog();return toast("Game changed — play the card again")}
    const a=legal.get(key(chosen()));if(!a)return;closeDialog();submit(a);
  };
  update();
}
const progressIcons={
 flask:'<path d="M33 6h14M36 7v13L25 42q-3 9 6 9h18q9 0 6-9L44 20V7" fill="#e3f2e6" stroke="#3f6b5c" stroke-width="2.5" stroke-linejoin="round"/><path d="M29 35h22l4 8q1 6-6 6H31q-7 0-6-6Z" fill="#6fb08a"/><circle cx="37" cy="40" r="2.2" fill="#d9f0c8"/><circle cx="44" cy="44" r="1.6" fill="#d9f0c8"/><circle cx="41" cy="28" r="1.8" fill="none" stroke="#6fb08a" stroke-width="1.2"/><circle cx="38" cy="22" r="1.2" fill="none" stroke="#6fb08a"/><g transform="translate(6 38) rotate(-14 8 8)"><rect width="16" height="16" rx="3" fill="#fffaf0" stroke="#5a4a3a" stroke-width="1.8"/><circle cx="4" cy="4" r="1.6" fill="#3a2f26"/><circle cx="8" cy="8" r="1.6" fill="#3a2f26"/><circle cx="12" cy="12" r="1.6" fill="#3a2f26"/></g><g transform="translate(57 38) rotate(12 8 8)"><rect width="16" height="16" rx="3" fill="#fffaf0" stroke="#5a4a3a" stroke-width="1.8"/><circle cx="4" cy="4" r="1.6" fill="#3a2f26"/><circle cx="12" cy="4" r="1.6" fill="#3a2f26"/><circle cx="8" cy="8" r="1.6" fill="#3a2f26"/><circle cx="4" cy="12" r="1.6" fill="#3a2f26"/><circle cx="12" cy="12" r="1.6" fill="#3a2f26"/></g>',
 crane:'<path d="M18 57h26" stroke="#6d5a44" stroke-width="5" stroke-linecap="round"/><path d="M30.5 4 13 13M30.5 4 69 13" stroke="#7a5428" stroke-width="1.5"/><path d="M27 55V12h7v43Z" fill="#e0a24a" stroke="#7a5428" stroke-width="2"/><path d="m27 13 7 7-7 7 7 7-7 7 7 7-7 7" fill="none" stroke="#7a5428" stroke-width="1.5"/><path d="M12 12h57v6H12Z" fill="#e0a24a" stroke="#7a5428" stroke-width="2"/><path d="m34 18 4-6 4 6 4-6 4 6 4-6 4 6 4-6 4 6" fill="none" stroke="#7a5428" stroke-width="1.3"/><rect x="13" y="18" width="10" height="8" rx="1" fill="#6f7c80" stroke="#46525a" stroke-width="1.5"/><path d="M62 18v15" stroke="#3f3328" stroke-width="1.6"/><path d="M62 33q-4 0-4 3" fill="none" stroke="#3f3328" stroke-width="2"/><path d="M53 37h18v13H53Z" fill="#9db3c9" stroke="#4f6278" stroke-width="2"/><path d="M57 41h10m-10 5h10" stroke="#e8eef4" stroke-width="2"/>',
 wall:'<path d="M8 57V24h8v-7h8v7h8v-7h16v7h8v-7h8v7h8v33Z" fill="#c39a7f" stroke="#6f554b" stroke-width="2" stroke-linejoin="round"/><path d="M8 34h64M8 45h22m20 0h22M18 24v10m22-10v10m22-10v10M16 34v11m48-11v11M24 45v12m32-12v12" stroke="#ead9b8" stroke-width="1.6"/><path d="M31 57V45q9-11 18 0v12Z" fill="#4d3630" stroke="#6f554b" stroke-width="2"/><path d="M40 37v-9" stroke="#6f554b" stroke-width="1.5"/><path d="M40 28h10l-3 3 3 3H40" fill="#c9604b"/>',
 gears:'<path d="M45.3 26.3L49.9 26.8L49.9 31.2L45.3 31.7L43.9 35.8L47.4 38.9L44.8 42.5L40.8 40.1L37.3 42.7L38.2 47.2L34.1 48.6L32.2 44.3L27.8 44.3L25.9 48.6L21.8 47.2L22.7 42.7L19.2 40.1L15.2 42.5L12.6 38.9L16.1 35.8L14.7 31.7L10.1 31.2L10.1 26.8L14.7 26.3L16.1 22.2L12.6 19.1L15.2 15.5L19.2 17.9L22.7 15.3L21.8 10.8L25.9 9.4L27.8 13.7L32.2 13.7L34.1 9.4L38.2 10.8L37.3 15.3L40.8 17.9L44.8 15.5L47.4 19.1L43.9 22.2Z" fill="#d8b660" stroke="#7d6638" stroke-width="2.2" stroke-linejoin="round"/><circle cx="30" cy="29" r="9" fill="#c49f4c" stroke="#7d6638" stroke-width="1.5"/><circle cx="30" cy="29" r="4" fill="#f4ecd0" stroke="#7d6638" stroke-width="1.5"/><path d="M65.3 47.1L68.4 49.0L66.5 53.0L63.1 51.7L59.8 54.4L60.2 58.0L55.9 59.0L54.8 55.5L50.7 54.6L48.1 57.2L44.7 54.4L46.6 51.4L44.8 47.6L41.2 47.2L41.2 42.8L44.8 42.4L46.6 38.6L44.7 35.6L48.1 32.8L50.7 35.4L54.8 34.5L55.9 31.0L60.2 32.0L59.8 35.6L63.1 38.3L66.5 37.0L68.4 41.0L65.3 42.9Z" fill="#b98e46" stroke="#6e5530" stroke-width="2.2" stroke-linejoin="round"/><circle cx="55" cy="45" r="3.5" fill="#f4ecd0" stroke="#6e5530" stroke-width="1.5"/><path d="M60 8q6 0 6 6m-2-9q9 1 10 10" fill="none" stroke="#f0d77a" stroke-width="2" stroke-linecap="round"/>',
 wheat:'<path d="M40 52Q31 34 29 20M40 52V18M40 52Q49 34 51 20" stroke="#a5862f" stroke-width="2.4" fill="none" stroke-linecap="round"/><g fill="#e6c25a" stroke="#a5862f" stroke-width=".9"><ellipse cx="25.4" cy="18.5" rx="3.6" ry="2" transform="rotate(-142 25.4 18.5)"/><ellipse cx="31.1" cy="16.7" rx="3.6" ry="2" transform="rotate(-72 31.1 16.7)"/><ellipse cx="24.5" cy="15.8" rx="3.6" ry="2" transform="rotate(-142 24.5 15.8)"/><ellipse cx="30.3" cy="14.0" rx="3.6" ry="2" transform="rotate(-72 30.3 14.0)"/><ellipse cx="23.7" cy="13.1" rx="3.6" ry="2" transform="rotate(-142 23.7 13.1)"/><ellipse cx="29.4" cy="11.3" rx="3.6" ry="2" transform="rotate(-72 29.4 11.3)"/><ellipse cx="22.8" cy="10.3" rx="3.6" ry="2" transform="rotate(-142 22.8 10.3)"/><ellipse cx="28.6" cy="8.5" rx="3.6" ry="2" transform="rotate(-72 28.6 8.5)"/><ellipse cx="22.0" cy="7.6" rx="3.6" ry="2" transform="rotate(-142 22.0 7.6)"/><ellipse cx="27.7" cy="5.8" rx="3.6" ry="2" transform="rotate(-72 27.7 5.8)"/><ellipse cx="37.0" cy="15.4" rx="3.6" ry="2" transform="rotate(-125 37.0 15.4)"/><ellipse cx="43.0" cy="15.4" rx="3.6" ry="2" transform="rotate(-55 43.0 15.4)"/><ellipse cx="37.0" cy="12.6" rx="3.6" ry="2" transform="rotate(-125 37.0 12.6)"/><ellipse cx="43.0" cy="12.6" rx="3.6" ry="2" transform="rotate(-55 43.0 12.6)"/><ellipse cx="37.0" cy="9.7" rx="3.6" ry="2" transform="rotate(-125 37.0 9.7)"/><ellipse cx="43.0" cy="9.7" rx="3.6" ry="2" transform="rotate(-55 43.0 9.7)"/><ellipse cx="37.0" cy="6.8" rx="3.6" ry="2" transform="rotate(-125 37.0 6.8)"/><ellipse cx="43.0" cy="6.8" rx="3.6" ry="2" transform="rotate(-55 43.0 6.8)"/><ellipse cx="37.0" cy="3.9" rx="3.6" ry="2" transform="rotate(-125 37.0 3.9)"/><ellipse cx="43.0" cy="3.9" rx="3.6" ry="2" transform="rotate(-55 43.0 3.9)"/><ellipse cx="48.9" cy="16.7" rx="3.6" ry="2" transform="rotate(-108 48.9 16.7)"/><ellipse cx="54.6" cy="18.5" rx="3.6" ry="2" transform="rotate(-38 54.6 18.5)"/><ellipse cx="49.7" cy="14.0" rx="3.6" ry="2" transform="rotate(-108 49.7 14.0)"/><ellipse cx="55.5" cy="15.8" rx="3.6" ry="2" transform="rotate(-38 55.5 15.8)"/><ellipse cx="50.6" cy="11.3" rx="3.6" ry="2" transform="rotate(-108 50.6 11.3)"/><ellipse cx="56.3" cy="13.1" rx="3.6" ry="2" transform="rotate(-38 56.3 13.1)"/><ellipse cx="51.4" cy="8.5" rx="3.6" ry="2" transform="rotate(-108 51.4 8.5)"/><ellipse cx="57.2" cy="10.3" rx="3.6" ry="2" transform="rotate(-38 57.2 10.3)"/><ellipse cx="52.3" cy="5.8" rx="3.6" ry="2" transform="rotate(-108 52.3 5.8)"/><ellipse cx="58.0" cy="7.6" rx="3.6" ry="2" transform="rotate(-38 58.0 7.6)"/></g><path d="M33 46h14" stroke="#c9604b" stroke-width="3" stroke-linecap="round"/><path d="M6 58q6-4 12 0t12 0 12 0 12 0 12 0 12 0" fill="none" stroke="#4f9db0" stroke-width="3.2" stroke-linecap="round"/><path d="M66 22q6 8 6 12a6 6 0 0 1-12 0q0-4 6-12Z" fill="#7cc2d4" stroke="#3d7d8d" stroke-width="1.5"/><path d="M14 30q4 6 4 8a4 4 0 0 1-8 0q0-2 4-8Z" fill="#7cc2d4" stroke="#3d7d8d" stroke-width="1.3"/>',
 medicine:'<path d="M44 30 61 7" stroke="#8b6b4a" stroke-width="6" stroke-linecap="round"/><path d="M16 31h48q-2 18-16 22H32Q18 49 16 31Z" fill="#ece5d6" stroke="#6b6250" stroke-width="2.5" stroke-linejoin="round"/><path d="M13 31h54" stroke="#6b6250" stroke-width="3.2" stroke-linecap="round"/><path d="M31 53h18v5H31Z" fill="#b5ab95" stroke="#6b6250" stroke-width="2"/><path d="M38 36h4v4h4v4h-4v4h-4v-4h-4v-4h4Z" fill="#b6544a"/><path d="M14 28q-3-15 12-20 3 15-12 20Z" fill="#7cb07a" stroke="#4d7a4c" stroke-width="1.5"/><path d="M14 28q5-9 12-20" stroke="#4d7a4c" stroke-width="1.2" fill="none"/>',
 pick:'<path d="M6 58l9-13 10 2 7-9 12 4 9-7 11 9 10 14Z" fill="#7d8a93" stroke="#4b5660" stroke-width="2" stroke-linejoin="round"/><path d="m25 47 7-9m12 4 9-7m-38 16 4-6" stroke="#b9c6ce" stroke-width="1.8"/><circle cx="44" cy="52" r="2" fill="#d7e2e8"/><path d="M26 46 52 14" stroke="#8b603f" stroke-width="5" stroke-linecap="round"/><path d="M27 21Q45 1 69 17Q48 9 27 21Z" fill="#a9b8be" stroke="#4d646c" stroke-width="2" stroke-linejoin="round"/>',
 scroll:'<path d="M22 10h39v36q0 9-9 9H16q9-2 9-11V18q-1-8-10-8Z" fill="#f3e2b0" stroke="#a48956" stroke-width="2"/><path d="M33 21h19m-19 8h19m-19 8h13" stroke="#8a8768" stroke-width="3"/><circle cx="53" cy="46" r="7" fill="#b46b52"/>',
 hammer:'<path d="M23 55 48 20" stroke="#986a45" stroke-width="8"/><path d="m33 13 10-7 21 15-9 13Z" fill="#8ca4a6" stroke="#4e666c" stroke-width="3"/><path d="M11 47h35l8 8H10Z" fill="#617f86"/>',
 ship:'<path d="M12 44h57l-11 14H24Z" fill="#a16f49"/><path d="M38 10v34m0-33L17 39h21m5-25 21 25H43Z" fill="#f2e6bd" stroke="#6c8581" stroke-width="2"/><path d="M8 60h62" stroke="#70aab1" stroke-width="3"/>',
 coins:'<g fill="#e6bd62" stroke="#a27d39" stroke-width="2"><ellipse cx="27" cy="47" rx="15" ry="7"/><ellipse cx="27" cy="40" rx="15" ry="7"/><ellipse cx="27" cy="33" rx="15" ry="7"/><ellipse cx="53" cy="49" rx="14" ry="7"/><ellipse cx="53" cy="42" rx="14" ry="7"/></g><path d="m45 12 7-5 7 5v12H45Z" fill="#b58558"/>',
 bag:'<path d="m30 9 8 4 13-4-5 17q22 22 9 30H25q-15-8 9-30Z" fill="#c59b63" stroke="#8e6843" stroke-width="2"/><path d="M29 27h23" stroke="#5f7d65" stroke-width="4"/><circle cx="40" cy="43" r="8" fill="#edce7d"/>',
 bishop:'<path d="M40 7q-20 13-13 27h26Q59 20 40 7Zm-8 31h16l8 18H24Z" fill="#c3c6df" stroke="#606b92" stroke-width="2"/><path d="m39 15 7 7m-9-2 7-7M23 57h34" stroke="#e8d394" stroke-width="3"/>',
 boot:'<path d="M24 10h22v26l18 9v11H16V40l8-10Z" fill="#a58971" stroke="#665751" stroke-width="3"/><path d="M19 53h43M28 20h16m-17 9h16" stroke="#ead6ad" stroke-width="3"/>',
 treaty:'<path d="M66 40q4-14 10-30" fill="none" stroke="#5e7a45" stroke-width="2"/><g fill="#8db36d" stroke="#5e7a45" stroke-width="1"><ellipse cx="72" cy="16" rx="4" ry="2" transform="rotate(-60 72 16)"/><ellipse cx="66" cy="22" rx="4" ry="2" transform="rotate(20 66 22)"/><ellipse cx="74" cy="26" rx="4" ry="2" transform="rotate(-40 74 26)"/><ellipse cx="66" cy="32" rx="4" ry="2" transform="rotate(30 66 32)"/></g><path d="M12 14h46v34H12Z" fill="#f6e8bd" stroke="#a48956" stroke-width="2"/><rect x="8" y="9" width="54" height="7" rx="3.5" fill="#dcc38d" stroke="#a48956" stroke-width="2"/><rect x="8" y="46" width="54" height="7" rx="3.5" fill="#dcc38d" stroke="#a48956" stroke-width="2"/><path d="M18 23h34" stroke="#6b6450" stroke-width="2.6"/><path d="M18 30h34m-34 6h20" stroke="#9c977c" stroke-width="1.8"/><path d="M47 44l-3 15 5-3 4 3-2-15" fill="#5d79b0"/><circle cx="49" cy="42" r="6" fill="#b46b52" stroke="#7d4434" stroke-width="1.5"/><path d="M46 42h6m-3-3v6" stroke="#e7b9a8" stroke-width="1.2"/>',
 mask:'<path d="M30 49h34l8 3-8 3H30Z" fill="#dbe5e7" stroke="#697e8a" stroke-width="1.5" stroke-linejoin="round"/><path d="M30 44v16" stroke="#d4b25d" stroke-width="4" stroke-linecap="round"/><path d="M13 52h16" stroke="#6b4a33" stroke-width="5" stroke-linecap="round"/><path d="M9 20q-5 3-6 10M71 20q5 3 6 10" fill="none" stroke="#3f3a5c" stroke-width="2" stroke-linecap="round"/><path d="M8 20q9-7 19-3 7 3 13 3t13-3q10-4 19 3-1 15-15 15-8 0-12-6-3-4-5-4t-5 4q-4 6-12 6Q9 35 8 20Z" fill="#6f6796" stroke="#3f3a5c" stroke-width="2" stroke-linejoin="round"/><ellipse cx="24" cy="25" rx="6" ry="3.6" fill="#1f1d2c" transform="rotate(8 24 25)"/><ellipse cx="56" cy="25" rx="6" ry="3.6" fill="#1f1d2c" transform="rotate(-8 56 25)"/><path d="M14 18q10-5 20 0" stroke="#a49cc8" stroke-width="1.5" fill="none"/>',
 broken:'<path d="M14 54V21h21l-5 14 10 7-7 12Zm52 0V21H45l-4 13 10 7-5 13Z" fill="#9f8890" stroke="#615969" stroke-width="2"/><path d="M38 7 32 20l11 7-6 12" fill="none" stroke="#edcf80" stroke-width="4"/>',
 eye:'<path d="M9 33q31-37 62 0Q40 69 9 33Z" fill="#ddd8e7" stroke="#747294" stroke-width="3"/><circle cx="40" cy="33" r="13" fill="#8c9cbe"/><circle cx="40" cy="33" r="6" fill="#344c60"/><circle cx="36" cy="28" r="3" fill="#fff7da"/>',
 swords:'<g><path d="M10 6l6 1 34 37-3 3L11 12Z" fill="#dbe5e7" stroke="#697e8a" stroke-width="1.5" stroke-linejoin="round"/><path d="M42 50l12-12" stroke="#d4b25d" stroke-width="4" stroke-linecap="round"/><path d="M50 46l9 9" stroke="#6b4a33" stroke-width="4.5" stroke-linecap="round"/><circle cx="61" cy="57" r="2.6" fill="#d4b25d"/></g><g transform="translate(80 0) scale(-1 1)"><path d="M10 6l6 1 34 37-3 3L11 12Z" fill="#dbe5e7" stroke="#697e8a" stroke-width="1.5" stroke-linejoin="round"/><path d="M42 50l12-12" stroke="#d4b25d" stroke-width="4" stroke-linecap="round"/><path d="M50 46l9 9" stroke="#6b4a33" stroke-width="4.5" stroke-linecap="round"/><circle cx="61" cy="57" r="2.6" fill="#d4b25d"/></g><path d="M29 22h22v13q0 11-11 15-11-4-11-15Z" fill="#829aca" stroke="#4a5a85" stroke-width="2" stroke-linejoin="round"/><path d="M40 22v28M29 32h22" stroke="#d4b25d" stroke-width="2"/>',
 roads:'<path d="M40 12 61 24v24L40 60 19 48V24Z" fill="#b5d692" fill-opacity=".55" stroke="#7aa35a" stroke-width="1.5" stroke-dasharray="3 2"/><path d="M23 22 37 14" stroke="#4e321d" stroke-width="9" stroke-linecap="round"/><path d="M23 22 37 14" stroke="#c4824a" stroke-width="5.5" stroke-linecap="round"/><path d="M43 14 57 22" stroke="#4e321d" stroke-width="9" stroke-linecap="round"/><path d="M43 14 57 22" stroke="#c4824a" stroke-width="5.5" stroke-linecap="round"/><path d="M12 22l7-6 7 6v9H12Z" fill="#f0e2c0" stroke="#6b5338" stroke-width="2" stroke-linejoin="round"/><path d="M17 31v-5h4v5" fill="#6b5338"/><path d="M63 34v10m-5-5h10M53 52v6m-3-3h6" stroke="#e8b93c" stroke-width="2.6" stroke-linecap="round"/>',
 fleet:'<path d="M10 44h56l-10 13H22Z" fill="#a16f49" stroke="#6c4a31" stroke-width="2"/><path d="M36 8v36m0-35L16 40h20m5-27 20 27H41Z" fill="#f2e6bd" stroke="#6c8581" stroke-width="2"/><path d="M36 8h13l-4 4 4 4H36" fill="#c9604b"/><path d="M6 60h66" stroke="#70aab1" stroke-width="3"/><rect x="45" y="22" width="22" height="13" rx="6.5" fill="#fff8e0" stroke="#a27d39" stroke-width="2"/><text x="56" y="32" text-anchor="middle" font-size="10" font-weight="900" fill="#6b5326">2:1</text>',
 monopoly:'<g stroke="#8a6d36" stroke-width="2"><rect x="16" y="22" width="22" height="32" rx="3" fill="#ecd58d" transform="rotate(-14 27 38)"/><rect x="29" y="20" width="22" height="32" rx="3" fill="#ecd58d"/><rect x="42" y="22" width="22" height="32" rx="3" fill="#ecd58d" transform="rotate(14 53 38)"/></g><path d="M40 28v18m0-12-5-4m5 9-5-4m5-2 5-4m-5 9 5-4" fill="none" stroke="#b48a2e" stroke-width="2.4" stroke-linecap="round"/><path d="m27 6 6 7 7-8 7 8 6-7-2 13H29Z" fill="#e8c14e" stroke="#8a6a1f" stroke-width="2" stroke-linejoin="round"/>',
 commodity_monopoly:'<g stroke="#5c4f78" stroke-width="2"><rect x="16" y="22" width="22" height="32" rx="3" fill="#cbbfe3" transform="rotate(-14 27 38)"/><rect x="29" y="20" width="22" height="32" rx="3" fill="#cbbfe3"/><rect x="42" y="22" width="22" height="32" rx="3" fill="#cbbfe3" transform="rotate(14 53 38)"/></g><path d="M33 31h14v12H33Z" fill="#8f7fbf" stroke="#4d406e" stroke-width="1.5"/><path d="M33 35h14m-14 4h14" stroke="#e6def5" stroke-width="1.3"/><path d="m27 6 6 7 7-8 7 8 6-7-2 13H29Z" fill="#e8c14e" stroke="#8a6a1f" stroke-width="2" stroke-linejoin="round"/>',
 press:'<path d="M14 56h52M18 56V12h44v44" fill="none" stroke="#7b5a3c" stroke-width="5" stroke-linejoin="round"/><path d="M18 14h44" stroke="#7b5a3c" stroke-width="6"/><path d="M40 16v12" stroke="#55606a" stroke-width="5"/><path d="M30 20h20" stroke="#55606a" stroke-width="3" stroke-linecap="round"/><path d="M26 28h28v6H26Z" fill="#8d979f" stroke="#55606a" stroke-width="2"/><path d="M24 44h32v6H24Z" fill="#f6ecd0" stroke="#a48956" stroke-width="2"/><path d="M29 47h22" stroke="#6b6450" stroke-width="1.5"/>',
 constitution:'<path d="M18 12h40v40q0 6-6 6H14q6-1 6-8V18q-1-6-6-6Z" fill="#f3e2b0" stroke="#a48956" stroke-width="2"/><path d="M26 20h24" stroke="#6b6450" stroke-width="3"/><path d="M26 28h24m-24 6h24m-24 6h16" stroke="#9c977c" stroke-width="2"/><path d="m70 6-22 30-3 7 7-4 22-30Z" fill="#fbf7ea" stroke="#7a7155" stroke-width="1.5"/><path d="M47 49q3 6 8 0l-2 8-2-3-2 3Z" fill="#b46b52"/><circle cx="51" cy="48" r="5" fill="#b46b52"/>',
 anvil:'<path d="M10 29h42q12 0 16-7v8q-4 8-16 8h-6v5l7 7v5H25v-5l7-7v-5h-8q-14 0-14-9Z" fill="#5f6e78" stroke="#39444c" stroke-width="2" stroke-linejoin="round"/><path d="M14 33h36" stroke="#8796a0" stroke-width="1.6"/><path d="M46 24 60 6" stroke="#8b603f" stroke-width="5" stroke-linecap="round"/><path d="M51 0l15 10-5 7-15-10Z" fill="#8c9ca4" stroke="#4e5c64" stroke-width="2" stroke-linejoin="round"/><path d="M36 22l-4-9m9 7 2-10m-14 11-9-5" stroke="#f2c14e" stroke-width="2.2" stroke-linecap="round"/>',
 harbor:'<path d="M4 58q6-4 12 0t12 0 12 0 12 0 12 0 12 0" fill="none" stroke="#4f9db0" stroke-width="3" stroke-linecap="round"/><path d="M4 41h52v5H4Z" fill="#a5774f" stroke="#6c4a31" stroke-width="2"/><path d="M10 46v10M26 46v10M42 46v10" stroke="#6c4a31" stroke-width="3"/><rect x="8" y="26" width="15" height="15" fill="#d1a566" stroke="#7e5a2e" stroke-width="2"/><path d="m8 26 15 15m0-15L8 41" stroke="#7e5a2e" stroke-width="1.4"/><rect x="26" y="31" width="10" height="10" fill="#cbbfe3" stroke="#5c4f78" stroke-width="2"/><ellipse cx="45" cy="37" rx="6" ry="4" fill="#e6c25a" stroke="#8a6a1f" stroke-width="1.5"/><g fill="none" stroke="#3f5b6b" stroke-width="3" stroke-linecap="round"><circle cx="64" cy="10" r="3.2"/><path d="M64 13v28M57 19h14M55 32q1 9 9 9t9-9"/></g>',
 scale:'<path d="M40 9v41M28 57h24M33 51h14" stroke="#7b5a3c" stroke-width="3" stroke-linecap="round"/><path d="M12 15h56" stroke="#7b5a3c" stroke-width="3" stroke-linecap="round"/><circle cx="40" cy="8" r="3.5" fill="#d4b25d" stroke="#7b5a3c" stroke-width="1.5"/><path d="M12 15 6 33m6-18 6 18M68 15l-6 18m6-18 6 18" stroke="#9a8462" stroke-width="1.3"/><path d="M3 33h18q-2 7-9 7t-9-7Zm56 0h18q-2 7-9 7t-9-7Z" fill="#e2bd5d" stroke="#8a6a1f" stroke-width="1.5"/><g fill="#e6bd62" stroke="#a27d39" stroke-width="1.3"><ellipse cx="12" cy="31" rx="6" ry="2.4"/><ellipse cx="12" cy="28" rx="6" ry="2.4"/><ellipse cx="12" cy="25" rx="6" ry="2.4"/></g><rect x="61" y="19" width="8" height="13" rx="1.5" fill="#9cc07c" stroke="#4d7a4c" stroke-width="1.3" transform="rotate(-10 65 25)"/><rect x="67" y="20" width="8" height="13" rx="1.5" fill="#cbbfe3" stroke="#5c4f78" stroke-width="1.3" transform="rotate(10 71 26)"/>',
 stall:'<path d="M16 10h48l4 12H12Z" fill="#f4ead2" stroke="#7b5a3c" stroke-width="2" stroke-linejoin="round"/><path d="M16.0 10h3.4l-1.1 12h-4.0Z" transform="translate(1.7 0)" fill="#c9604b"/><path d="M22.9 10h3.4l-1.1 12h-4.0Z" transform="translate(1.1 0)" fill="#c9604b"/><path d="M29.7 10h3.4l-1.1 12h-4.0Z" transform="translate(0.6 0)" fill="#c9604b"/><path d="M36.6 10h3.4l-1.1 12h-4.0Z" transform="translate(0.0 0)" fill="#c9604b"/><path d="M43.4 10h3.4l-1.1 12h-4.0Z" transform="translate(-0.6 0)" fill="#c9604b"/><path d="M50.3 10h3.4l-1.1 12h-4.0Z" transform="translate(-1.1 0)" fill="#c9604b"/><path d="M57.1 10h3.4l-1.1 12h-4.0Z" transform="translate(-1.7 0)" fill="#c9604b"/><path d="M12 22q4 6 8 0 4 6 8 0 4 6 8 0 4 6 8 0 4 6 8 0 4 6 8 0 4 6 8 0" fill="#c9604b" stroke="#7b3a2c" stroke-width="1.5"/><path d="M16 26v31M64 26v31" stroke="#7b5a3c" stroke-width="3"/><path d="M12 42h56v8H12Z" fill="#b98a5a" stroke="#6c4a31" stroke-width="2"/><circle cx="25" cy="37" r="4.5" fill="#e6c25a" stroke="#8a6a1f" stroke-width="1.2"/><circle cx="34" cy="38" r="3.5" fill="#9cc07c" stroke="#4d7a4c" stroke-width="1.2"/><path d="M44 31h11v11H44Z" fill="#cbbfe3" stroke="#5c4f78" stroke-width="1.2"/><path d="M58 42l-3-10h6Z" fill="#f2f0e6" stroke="#6b6250" stroke-width="1.2"/>',
 mitre:'<path d="M60 58V20q0-11-9-11t-9 8q0 6 6 6" fill="none" stroke="#b08a3e" stroke-width="3.6" stroke-linecap="round"/><path d="M22 54V28q0-14 13-23 13 9 13 23v26Z" fill="#f4f0e4" stroke="#606b92" stroke-width="2.5" stroke-linejoin="round"/><path d="M22 47h26M35 6v41" stroke="#d4b25d" stroke-width="3"/><path d="M29 22h12" stroke="#d4b25d" stroke-width="3"/><path d="M27 54l-3 6m19-6 3 6" stroke="#829aca" stroke-width="3" stroke-linecap="round"/>',
 flag:'<path d="M8 58q14-3 30 0" stroke="#8a7a5a" stroke-width="2" fill="none" stroke-linecap="round"/><g transform="rotate(-14 28 42)"><path d="M13 54V36q0-17 15-17t15 17v18Z" fill="#a7b4bc" stroke="#4b5a66" stroke-width="2.5" stroke-linejoin="round"/><path d="M17 37h22v5H17Z" fill="#2f3a42"/><path d="M28 19v35" stroke="#4b5a66" stroke-width="1.4"/><path d="M28 19q-1-9 8-13" fill="none" stroke="#c9604b" stroke-width="4.5" stroke-linecap="round"/></g><path d="M56 58V7" stroke="#7b5a3c" stroke-width="3" stroke-linecap="round"/><path d="M56 9q5-3 10 0t10 0v15q-5 3-10 0t-10 0Z" fill="#fbf8ee" stroke="#8a8676" stroke-width="1.5"/>',
 keg:'<path d="M21 26q-5 15 0 30h32q5-15 0-30Z" fill="#9a6b45" stroke="#5d3f28" stroke-width="2.5" stroke-linejoin="round"/><path d="M19 34q18 4 36 0M19 48q18 4 36 0" fill="none" stroke="#3f3f3f" stroke-width="3"/><path d="M30 28v26m14-26v26" stroke="#7b5233" stroke-width="1.3"/><ellipse cx="37" cy="26" rx="16" ry="4" fill="#b98a5a" stroke="#5d3f28" stroke-width="2"/><path d="M37 25q1-10 11-12t13-7" fill="none" stroke="#4a3a2a" stroke-width="2" stroke-dasharray="3 1.5"/><path d="M62 0l2 5 5 1-5 2-2 5-2-5-5-2 5-1Z" fill="#f2c14e" stroke="#d07a2c" stroke-width="1.2"/><path d="M68 10l3 2m-1-8 4-1" stroke="#f2c14e" stroke-width="1.8" stroke-linecap="round"/>',
 spyglass:'<path d="M8 52 26 41" stroke="#6b4a33" stroke-width="8" stroke-linecap="round"/><path d="M25 42 45 30" stroke="#c7a056" stroke-width="11"/><path d="M44 31 64 19" stroke="#6b4a33" stroke-width="14"/><path d="M25 42l0 0M27 47l-5-9m22-2-5-9" stroke="#e8d394" stroke-width="2.5"/><ellipse cx="66" cy="18" rx="4.5" ry="8" transform="rotate(-31 66 18)" fill="#a9d6e6" stroke="#3d5a6c" stroke-width="2"/><path d="M64 14q2-2 4 1" stroke="#fff" stroke-width="1.5" fill="none"/><path d="M8 18q8-9 16 0-8 9-16 0Z" fill="#e6e1ef" stroke="#747294" stroke-width="1.5"/><circle cx="16" cy="18" r="3" fill="#344c60"/>',
 rings:'<g fill="none"><circle cx="31" cy="39" r="14" stroke="#9a7b2e" stroke-width="8"/><circle cx="31" cy="39" r="14" stroke="#e0bd5c" stroke-width="5"/><circle cx="49" cy="39" r="14" stroke="#9a7b2e" stroke-width="8"/><circle cx="49" cy="39" r="14" stroke="#ecd07a" stroke-width="5"/><path d="M42 27a14 14 0 0 1 -3 9" stroke="#e0bd5c" stroke-width="5"/></g><path d="M43 18l4-6h8l4 6-8 9Z" fill="#e8e3f4" stroke="#7c7aa0" stroke-width="1.5" stroke-linejoin="round"/><path d="M43 18h16m-8 9-3-9 3-6 3 6Z" fill="none" stroke="#a8a4c8" stroke-width="1"/><path d="M18 12l1.5 3.5L23 17l-3.5 1.5L18 22l-1.5-3.5L13 17l3.5-1.5Z" fill="#fff1b8"/>'
};
const progressCards={
 ALCHEMIST:["Science","flask","Choose the two production dice before rolling. The event die is still rolled."],
 CRANE:["Science","crane","Make one city improvement at a discount of one commodity."],
 ENGINEER:["Science","wall","Build a city wall for free."],
 INVENTOR:["Science","gears","Swap two number tokens. Tokens 2, 6, 8 and 12 cannot be selected."],
 IRRIGATION:["Science","wheat","Collect two grain per grain hex beside your settlements or cities, while the bank has supplies."],
 MEDICINE:["Science","medicine","Upgrade a settlement to a city for 2 ore and 1 grain."],
 MINING:["Science","pick","Collect two ore per mountain hex beside your settlements or cities, while the bank has supplies."],
 PRINTER:["Science","press","One permanent victory point. This card is counted automatically when drawn."],
 ROAD_BUILDING:["Science","roads","Build up to two roads or ships for free, following normal placement rules."],
 SMITH:["Science","anvil","Promote up to two eligible knights for free."],
 COMMERCIAL_HARBOR:["Trade","harbor","Offer a resource to opponents in exchange for a commodity."],
 MASTER_MERCHANT:["Trade","scale","Choose two cards from a player who has more victory points than you."],
 MERCHANT:["Trade","stall","Place the merchant beside your settlement or city for 2:1 trade in that tile’s resource and 1 VP while you control it."],
 MERCHANT_FLEET:["Trade","fleet","Trade one chosen resource or commodity at 2:1 for this turn."],
 RESOURCE_MONOPOLY:["Trade","monopoly","Take up to two of a chosen resource from each opponent."],
 TRADE_MONOPOLY:["Trade","commodity_monopoly","Take up to one of a chosen commodity from each opponent."],
 BISHOP:["Politics","mitre","Move the robber and steal one card from each eligible neighboring opponent. Available after the first barbarian attack."],
 CONSTITUTION:["Politics","constitution","One permanent victory point. This card is counted automatically when drawn."],
 DESERTER:["Politics","flag","An opponent removes a knight; you may place an available knight of the same or lower strength."],
 DIPLOMAT:["Politics","treaty","Remove an open road or ship. If it is yours, you may relocate it."],
 INTRIGUE:["Politics","mask","Displace an opponent’s knight touching your trade route."],
 SABOTEUR:["Politics","keg","Players with at least as many victory points as you discard half their resource and commodity cards."],
 SPY:["Politics","spyglass","Inspect an opponent’s progress cards and choose one to take."],
 WARLORD:["Politics","swords","Activate all your inactive knights for free."],
 WEDDING:["Politics","rings","Players with more victory points than you give you two resource or commodity cards, if they have them."]
};
function progressArt(card){const info=progressCards[card];if(!info)return null;const color={Science:"#75a882",Trade:"#d5b45e",Politics:"#829aca"}[info[0]];return {color,art:`<circle cx="40" cy="32" r="29" fill="${color}" opacity=".22"/>${progressIcons[info[1]]}`}}
function chooseProgressCards(actions){const cards=[...new Set(actions.map(a=>a.card))];openDialog("Choose a progress card",cards.map(card=>`<button data-inspect-progress="${card}">${actionChoiceArt({card})}<span>${pretty(card)}</span></button>`).join(""));$("dialogBody").className="choice-grid";$("dialogBody").querySelectorAll("[data-inspect-progress]").forEach(b=>b.onclick=()=>showProgressCard(b.dataset.inspectProgress))}
function showProgressCard(card){
  const info=progressCards[card];if(!info)return;
  const g=view.game,legal=humanActions(g).filter(a=>a.type==="play_progress"&&a.card===card),art=progressArt(card);
  const unavailable=["PRINTER","CONSTITUTION"].includes(card)?"Already counted in your score.":g.winner!=null?"The game is over.":g.current_player!==g.you?.id?"Wait for your turn.":!["roll","action"].includes(g.phase)?"Finish the current choice first.":card==="ALCHEMIST"&&g.phase!=="roll"?"Play Alchemist before rolling the dice.":card==="BISHOP"&&!g.barbarian?.attacked?"Wait until after the first barbarian attack.":card==="SMITH"?smithUnavailableReason(g):"No legal play right now. Check the required resources and eligible targets.";
  openDialog(pretty(card),`<div class="progress-card-info"><svg viewBox="0 0 80 64" aria-hidden="true">${art.art}</svg><strong>${info[0]} progress card</strong><p>${esc(info[2])}</p><p class="progress-availability">${legal.length?"Ready to play. You’ll confirm any choices before the card is used.":unavailable}</p><button id="playHeldProgress" class="primary" ${legal.length?"":"disabled"}>Play this card</button></div>`);
  const expected=actionDialog={room,token,revision:view.revision,seat:view.seat};
  $("playHeldProgress").onclick=()=>{
    if(actionDialog!==expected||room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat){closeDialog();return toast("Game changed — choose the card again")}
    const actions=humanActions(view.game).filter(a=>a.type==="play_progress"&&a.card===card);if(!actions.length)return showProgressCard(card);
    closeDialog();selectedProgressCard=card;selectedType="play_progress";selectedSource=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;
    if(card==="CRANE")return chooseImprovement(actions);
    // Nothing left to choose: the card dialog was the confirmation.
    if(actions.length===1&&Object.keys(actions[0]).every(k=>k==="type"||k==="card"))return submit(actions[0]);
    if(actions.every(hasTarget))renderGame();else choose(actions);
  };
}
function animateDrawnProgress(previous,next){
  const old=previous?.game?.you,now=next?.game?.you;
  if(!old||!now||old.id!==now.id||previous.room!==next.room)return;
  const counts={};for(const card of old.progress_cards||[])counts[card]=(counts[card]||0)+1;
  $("hand").querySelectorAll("[data-progress-card]").forEach(el=>{const card=el.dataset.progressCard;if(counts[card])counts[card]--;else el.classList.add("card-arrived")});
}
function heldCard(card,note="",progress=false,fresh=false){
  const art=progress?progressArt(card):developmentArt[card],name=cardName(card),ready=progress&&humanActions(view.game).some(a=>a.type==="play_progress"&&a.card===card);
  if(progress)note=`${progressCards[card]?.[0]||"Progress"} · ${ready?"Play":"Inspect"}`;
  else note=card==="VICTORY_POINT"?"+1 VP · counted":fresh?"Next turn · inspect":developmentCardState(card).actions.length?"Ready · inspect":"Inspect";
  const shown=progress||/^(Ready · inspect|Inspect)$/.test(note)?"":note;
  return `<button type="button" class="held-card${art?" illustrated-card":""}${progress&&!ready?" not-ready":""}" ${progress?`data-progress-card="${esc(card)}"`:`data-development-card="${esc(card)}" data-fresh="${fresh}"`} aria-label="Inspect ${esc(name)} · ${esc(note)}"${art?` style="--development-accent:${art.color}"`:""} title="${esc(name+(note?` · ${note}`:""))}">${art?`<svg viewBox="0 0 80 64" aria-hidden="true">${art.art}</svg>`:""}<span class="held-card-name">${esc(name)}</span>${shown?`<small>${esc(shown)}</small>`:""}</button>`;
}
// C&K barbarians: the ship sails along the sea frame toward the island; one small badge carries the numbers.
function barbarianInfo(g){
  const barbarian=g?.barbarian;if(!barbarian)return null;
  const start=Math.max(1,barbarian.start_distance||7),distance=Math.max(0,Math.min(start,barbarian.distance??start)),resolving=!!barbarian.resolving,progress=resolving?start:start-distance;
  const strength=barbarian.strength??Object.values(g.buildings||{}).filter(b=>["CITY","METROPOLIS"].includes(b.kind)).length;
  const knightLevel=k=>({BASIC:1,STRONG:2,MIGHTY:3}[k.level]||Number(k.level)||0);
  const defense=barbarian.defense??Object.values(g.knights||{}).reduce((n,k)=>n+(k.active?knightLevel(k):0),0);
  const summary=resolving?"Barbarians are attacking: cities are being assessed and losses chosen.":`Barbarians attack in ${distance} advance${distance===1?"":"s"}. Active knights ${defense} vs barbarians ${strength} (one per city): ${defense>=strength?"currently defended":"more active knights needed"}.`;
  return {start,distance,progress,resolving,strength,defense,knightLevel,summary,near:resolving||distance<=2,undefended:!resolving&&defense<strength};
}
// Stops sit mid-way across the frame's water band, centred on the west side; the fleet sails from the south end north.
const barbarianPathCache=new WeakMap();
function barbarianPath(layout,stops){
  const cached=barbarianPathCache.get(layout);if(cached?.stops===stops)return cached.points;
  const frame=CatanBoard3D.boardFrame(layout),inner=frame?.layers.find(l=>l.distance===13)?.points,outer=frame?.layers.find(l=>l.distance===34)?.points;
  if(!inner||!outer)return null;
  const ring=inner.map((p,i)=>({x:(p.x+outer[i].x)/2,y:(p.y+outer[i].y)/2})),n=ring.length,c={x:ring.reduce((s,p)=>s+p.x,0)/n,y:ring.reduce((s,p)=>s+p.y,0)/n};
  const lengths=ring.map((p,i)=>Math.hypot(ring[(i+1)%n].x-p.x,ring[(i+1)%n].y-p.y)),perimeter=lengths.reduce((a,b)=>a+b,0);
  let center=null;
  for(let i=0,s=0;i<n;s+=lengths[i],i++){const a=ring[i],b=ring[(i+1)%n];if(a.y===b.y||(a.y-c.y)*(b.y-c.y)>0)continue;const t=(c.y-a.y)/(b.y-a.y),x=a.x+t*(b.x-a.x);if(x<c.x&&(!center||x<center.x))center={x,s:s+t*lengths[i]}}
  if(!center||!(perimeter>0))return null;
  const at=s=>{s=((s%perimeter)+perimeter)%perimeter;for(let i=0;i<n;i++){if(s<=lengths[i]||i===n-1){const a=ring[i],b=ring[(i+1)%n],t=lengths[i]?Math.min(1,s/lengths[i]):0;return{x:a.x+t*(b.x-a.x),y:a.y+t*(b.y-a.y)}}s-=lengths[i]}};
  const span=Math.min(perimeter*.3,stops*44),ends=[at(center.s-span/2),at(center.s+span/2)],sign=ends[1].y>ends[0].y?-1:1;
  const points=Array.from({length:stops+1},(_,i)=>at(center.s+sign*(i*span/stops-span/2)));
  barbarianPathCache.set(layout,{stops,points});return points;
}
let barbarianShipArt=null;
function updateBarbarianTrack(){
  let layer=$("barbarianTrack");
  if(!layer){
    layer=document.createElement("div");layer.id="barbarianTrack";layer.className="barbarian-track-layer";
    layer.innerHTML=`<div class="barbarian-marks" aria-hidden="true"></div><button type="button" id="barbarianShip" class="barbarian-ship" aria-haspopup="dialog"><span class="barbarian-hull" aria-hidden="true"></span><span class="barbarian-badge" aria-hidden="true"></span></button>`;
    $("boardViewport").append(layer);const ship=$("barbarianShip");ship.onpointerdown=e=>e.stopPropagation();ship.onclick=()=>toggleInfoPopover("barbarian",null);
  }
  const g=view?.game,info=barbarianInfo(g),layout=g?.layout,path=info&&layout?barbarianPath(layout,info.start):null;
  layer.hidden=!path;if(!path)return;
  const ship=$("barbarianShip"),key=JSON.stringify([info.start,info.progress,info.resolving,info.defense,info.strength,info.summary]);
  if(layer.dataset.key!==key){
    layer.dataset.key=key;ship.title=info.summary;ship.setAttribute("aria-label",`${info.summary} Select for details.`);
    ship.classList.toggle("near-attack",info.near);ship.classList.toggle("undefended",info.undefended);ship.classList.toggle("resolving",info.resolving);
    if(!barbarianShipArt)try{barbarianShipArt=CatanHDArt.spriteArt("barbarianShip").canvas.toDataURL()}catch{barbarianShipArt=""}
    ship.querySelector(".barbarian-hull").innerHTML=barbarianShipArt?`<img src="${barbarianShipArt}" alt="">`:"⛵";
    ship.querySelector(".barbarian-badge").innerHTML=`${info.resolving?"<em>Attack!</em> ":""}<span>🛡${info.defense}</span><i>/</i><span>⚔${info.strength}</span>`;
    // Only the stops still ahead are marked; the last one is the landing.
    layer.querySelector(".barbarian-marks").innerHTML=path.map((_,i)=>i>info.progress?`<i class="barbarian-mark${i===info.start?" barbarian-landing":""}" data-stop="${i}"></i>`:"").join("");
  }
  const rect=$("boardViewport").getBoundingClientRect();let project,scale;
  if(boardMode==="hd2d"){const camera=boardCamera();project=p=>CatanBoard3D.project({...p,z:2},camera,rect);scale=CatanBoard3D.boardScale(camera,rect)}
  else{const m=$("board").getScreenCTM();if(!m){layer.hidden=true;return}project=p=>({x:m.a*p.x+m.c*p.y+m.e-rect.left,y:m.b*p.x+m.d*p.y+m.f-rect.top});scale=Math.hypot(m.a,m.b)}
  layer.style.setProperty("--ship-size",`${Math.round(Math.max(34,Math.min(60,52*(scale||1))))}px`);
  for(const mark of layer.querySelectorAll(".barbarian-mark")){const p=project(path[mark.dataset.stop]);mark.style.left=`${p.x}px`;mark.style.top=`${p.y}px`}
  const here=project(path[info.progress]),next=project(path[Math.min(info.start,info.progress+1)]),back=project(path[Math.max(0,info.progress-1)]);
  // The sprite faces right; mirror it when the next stop is to the left on screen.
  ship.classList.toggle("mirrored",(next.x-back.x)< -1);
  ship.style.left=`${here.x}px`;ship.style.top=`${here.y}px`;
  // Keep the badge readable when the frame runs along the screen edge (phones); the ship stays on its stop.
  const badge=ship.querySelector(".barbarian-badge");badge.style.removeProperty("--badge-shift");
  const box=badge.getBoundingClientRect(),minX=Math.max(rect.left,0)+4,maxX=Math.min(rect.right,innerWidth)-4;
  const shift=box.left<minX?minX-box.left:box.right>maxX?maxX-box.right:0;if(shift)badge.style.setProperty("--badge-shift",`${Math.round(shift)}px`);
}
function barbarianDetailsHTML(g){
  const info=barbarianInfo(g);if(!info)return "";
  const name=id=>view.seats?.[id]?.name||`Player ${id+1}`,rows=(g.players||[]).map(p=>({id:p.id,knights:Object.values(g.knights||{}).filter(k=>k.owner===p.id&&k.active).reduce((n,k)=>n+info.knightLevel(k),0),cities:Object.values(g.buildings||{}).filter(b=>b.owner===p.id&&["CITY","METROPOLIS"].includes(b.kind)).length}));
  return `<p class="road-summary">${esc(info.summary)}</p><ul class="detail-list barbarian-standings">${rows.map(r=>`<li class="${r.id===g.you?.id?"focused":""}"><span class="detail-icon" style="color:${colors[r.id]}">●</span><span>${esc(name(r.id))}${r.id===g.you?.id?" (you)":""}</span><strong>🛡 ${r.knights} <small>· ${r.cities} cit${r.cities===1?"y":"ies"}</small></strong></li>`).join("")}</ul><p class="detail-note">The ship advances on each barbarian roll of the event die. When it lands, active knights (🛡) face one barbarian per city and metropolis (⚔). If Catan loses, the city owners with the fewest active knights each lose a city (metropolises are safe).</p>`;
}
function renderCKStatus(g){let box=$("ckStatus"),barbarian=g.barbarian;if(!barbarian){box.innerHTML="";return}let start=barbarian.start_distance||7,distance=barbarian.distance??start,decks=g.progress_decks||{},merchant=g.merchant;box.innerHTML=`<div class="event-line"><b>${g.event_die?`Event: ${pretty(g.event_die)}`:"Event die"}</b><span>Barbarians ${distance}/${start}</span></div><div class="barbarian-track" aria-label="Barbarian fleet ${distance} spaces away">${Array.from({length:start},(_,i)=>`<i class="${i>=distance?"advanced":""}"></i>`).join("")}</div>${Object.keys(decks).length?`<div class="progress-decks">${Object.entries(decks).map(([track,n])=>`<span class="track-${track.toLowerCase()}">${pretty(track)} ${n}</span>`).join("")}</div>`:""}${merchant?`<small>Merchant: ${esc(view.seats[merchant.owner]?.name||`Player ${merchant.owner+1}`)} · ${pretty(merchant.resource)} 2:1 · +1 VP</small>`:""}`}
// Public bank and deck counts. Totals come from the engine's supply when available.
const trackColors={SCIENCE:"#75a882",TRADE:"#d5b45e",POLITICS:"#829aca"};
const trackGlyphs={SCIENCE:'<path d="M10.2 6.5h3.6m-2.8 0v3.8L8 16.3c-.4.9.1 1.5 1 1.5h6c.9 0 1.4-.6 1-1.5l-3-6V6.5" fill="none" stroke="#fff" stroke-width="1.4" stroke-linejoin="round"/>',TRADE:'<path d="M12 6.5v10m-3.5 0h7M7.5 9h9M7.5 9l-1.6 3.4h3.2Zm9 0-1.6 3.4h3.2Z" fill="none" stroke="#fff" stroke-width="1.3" stroke-linejoin="round"/>',POLITICS:'<path d="M8.3 17.5v-6.6h1.6V9.1h1.3v1.8h1.6V9.1h1.3v1.8h1.6v6.6Z" fill="#fff"/>'};
function progressDeckIcon(track){return `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="3" width="14" height="18" rx="2.2" fill="${trackColors[track]||"#8a8a72"}" stroke="#f3e7c7" stroke-width="1.3"/>${trackGlyphs[track]||""}</svg>`}
function bankItems(g){
  const supply=g.supply||{},ck=hasCitiesKnights(),items=[],ordered=(values,order)=>[...order.filter(k=>k in (values||{})),...Object.keys(values||{}).filter(k=>!order.includes(k))].map(k=>[k,values[k]]);
  for(const [resource,count] of ordered(g.bank,["BRICK","LUMBER","WOOL","GRAIN","ORE"]))items.push({key:resource,group:"resources",name:pretty(resource),count,total:supply.resources,icon:`<svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[resource]||""}</svg>`});
  if(!ck&&Number.isInteger(g.development_deck_count))items.push({key:"DEVELOPMENT",group:"decks",name:"Development cards",count:g.development_deck_count,total:supply.development||null,icon:chipIcons.development});
  if(ck){
    for(const [commodity,count] of ordered(g.commodity_bank,["CLOTH","PAPER","COIN"]))items.push({key:commodity,group:"commodities",name:pretty(commodity),count,total:supply.commodities,icon:`<svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[commodity]||""}</svg>`});
    for(const [track,count] of ordered(g.progress_decks,["SCIENCE","TRADE","POLITICS"]))items.push({key:track,group:"progress",name:`${pretty(track)} progress cards`,count,total:supply.progress?.[track]||null,icon:progressDeckIcon(track)});
  }
  return items.map(item=>({...item,low:item.count<=3,text:`${item.name}: ${item.count}${Number.isInteger(item.total)?` of ${item.total}`:""} ${item.group==="progress"?"in the deck":"left"}`}));
}
function renderBankStrip(g){
  // Resources always show; commodities and decks only when they run low, the rest sits behind "More".
  const strip=$("bankStrip"),all=bankItems(g),items=all.filter(item=>item.group==="resources"||item.group==="decks"&&!hasCitiesKnights()||item.low),hidden=all.length-items.length;let previous=null;
  const html=all.length?`<span class="bank-title" aria-hidden="true">Bank</span>${items.map(item=>{const gap=previous&&previous!==item.group?'<i class="bank-sep" aria-hidden="true"></i>':"";previous=item.group;return `${gap}<button type="button" class="bank-chip bank-${item.group}${item.low?" low":""}${item.count?"":" empty"}" data-bank="${esc(item.key)}" aria-label="${esc(item.text)}${item.low?" · running low":""}" title="${esc(item.text)}">${item.icon}<b>${item.count}</b></button>`}).join("")}${hidden?`<button type="button" class="bank-chip bank-more" data-bank="" aria-label="Show all ${all.length} bank and deck counts" title="Commodities and progress decks">+${hidden}</button>`:""}`:"";
  strip.hidden=!html;if(strip.renderedHTML!==html){strip.innerHTML=html;strip.renderedHTML=html}
}
function bankDetailsHTML(g,focus){
  const groups=[["resources","Resources"],["decks","Development deck"],["commodities","Commodities"],["progress","Progress decks"]],items=bankItems(g);
  return `${groups.map(([group,title])=>{const rows=items.filter(item=>item.group===group);return rows.length?`<h4>${title}</h4><ul class="detail-list">${rows.map(item=>`<li class="${item.low?"low":""}${item.key===focus?" focused":""}"><span class="detail-icon">${item.icon}</span><span>${esc(item.name)}</span><strong>${item.count}${Number.isInteger(item.total)?`<small> of ${item.total}</small>`:""}</strong>${item.low?`<small>${item.count?"Running low":"None left"}</small>`:""}</li>`).join("")}</ul>`:""}).join("")}<p class="detail-note">${hasCitiesKnights()?"Played progress cards return to the bottom of their deck.":"Counts are public. Cards in hands are not shown."}</p>`;
}
function playerDetailsHTML(p,g){
  const ck=hasCitiesKnights(),own=p.id===g.you?.id,plural=(n,word)=>`${n} ${word}${n===1?"":"s"}`,rows=[];
  const row=(icon,label,value,note="",extra="")=>`<li><span class="detail-icon">${icon}</span><span>${label}</span><strong>${value}</strong>${note?`<small>${note}</small>`:""}${extra}</li>`;
  rows.push(row(chipIcons.hand,"Cards in hand",p.public_hand_count??0,ck?"Resources and commodities":"Resource cards"));
  if(ck)rows.push(row(chipIcons.progress,"Progress cards",p.progress_count??0,"Held, not yet played"));
  else rows.push(row(chipIcons.development,"Development cards",p.development_count??0,"Held, including any victory point cards"));
  if(!ck)rows.push(row(chipIcons.knight,"Knights played",p.played_knights??0,p.has_largest_army?"Holds Largest Army · +2 VP":"Largest Army needs at least 3 and the most"));
  if(Number.isInteger(p.longest_route)||p.has_longest_route){const n=p.longest_route;rows.push(row(chipIcons.road(colors[p.id]),"Longest road",Number.isInteger(n)?n:"—",p.has_longest_route?"Holds Longest Road · +2 VP":"Longest Road needs at least 5 and the longest",Number.isInteger(n)&&n>0?`<button type="button" class="detail-action" data-road-player="${p.id}" aria-pressed="${routeHighlight.pinned===p.id}">${routeHighlight.pinned===p.id?"Hide on board":"Show on board"}</button>`:""))}
  if(ck&&p.improvements)rows.push(row(improvementPips(p.improvements),"City improvements",Object.values(p.improvements).reduce((a,b)=>a+b,0),esc(improvementSummary(p.improvements))));
  if(ck){const s=knightStats(p,g);rows.push(row(chipIcons.shield,"Defense",s.defense,`${s.active} of ${plural(s.total,"knight")} active`))}
  if(ck)rows.push(row(chipIcons.defender,"Defender of Catan",`${p.defender_points||0} VP`));
  if(ck)rows.push(row(chipIcons.wall,"City walls",p.walls||0));
  if(p.has_merchant)rows.push(row(`<svg viewBox="0 0 80 64" aria-hidden="true">${progressIcons.bag}</svg>`,"Merchant","+1 VP","Controls the merchant"));
  const breakdown=Object.entries(p.public_score_breakdown||{}).filter(([,n])=>n),visible=breakdown.reduce((n,[,v])=>n+v,0),revealed=own||g.winner!=null,hidden=revealed&&Number.isInteger(p.score)?p.score-visible:0;
  const vpRows=[...breakdown.map(([source,n])=>`<tr><th scope="row">${esc(source)}</th><td>${n}</td></tr>`),...(hidden>0?[`<tr><th scope="row">Victory point cards${own&&g.winner==null?" (private)":""}</th><td>${hidden}</td></tr>`]:[])];
  const total=revealed?(p.score??visible):(p.visible_score??visible);
  return `<ul class="detail-list">${rows.join("")}</ul><h4>Victory points</h4><table class="vp-table"><tbody>${vpRows.join("")||'<tr><th scope="row">No points yet</th><td>0</td></tr>'}</tbody><tfoot><tr><th scope="row">${revealed?(own&&g.winner==null?"Your total":"Total"):"Visible total"}</th><td>${total}</td></tr></tfoot></table>${!revealed&&!ck?'<p class="detail-note">Victory point cards stay hidden until the game ends.</p>':""}`;
}
// Longest Road race for the viewer's seat, following SeafarersGame._update_awards:
// at least 5 segments, a strict lead to take it, and the holder keeps it on a tie.
function longestRoadStatus(players,me){
  const mine=players.find(p=>p.id===me),length=p=>Number.isInteger(p?.longest_route)?p.longest_route:null;
  if(length(mine)==null)return null;
  const others=players.filter(p=>p.id!==me&&length(p)!=null),bestOther=Math.max(0,...others.map(length));
  const holder=players.find(p=>p.has_longest_route)||null,base={mine:length(mine),bestOther,holder:holder?.id??null,holderLength:length(holder)};
  if(holder?.id===me)return {...base,state:"hold",lead:base.mine-bestOther,tied:base.mine===bestOther};
  const target=Math.max(5,(holder?Math.max(base.holderLength??0,bestOther):bestOther)+1);
  return {...base,state:holder?"chase":"open",target,need:Math.max(0,target-base.mine),contested:!holder&&bestOther>=5};
}
function roadStatusText(status,g){
  const name=id=>view.seats?.[id]?.name||`Player ${id+1}`,more=n=>`${n} more segment${n===1?"":"s"}`;
  if(status.state==="hold")return status.lead>0?`You hold Longest Road (+2 VP) with ${status.mine}. Next best is ${status.bestOther}: you lead by ${status.lead}.`:`You hold Longest Road (+2 VP) with ${status.mine}. ${status.bestOther} is tied with you; you keep it on a tie.`;
  if(status.state==="chase")return `Your longest road is ${status.mine}. ${name(status.holder)} holds Longest Road with ${status.holderLength}; reach ${status.target} (${more(status.need)}) to take it.`;
  return `Your longest road is ${status.mine}. Nobody holds Longest Road${status.contested?` (${status.bestOther} is tied, so nobody leads)`:""}; reach ${status.target} (${more(status.need)}) to claim it.`;
}
function renderRoadStatus(g){
  const chip=$("roadStatus"),me=g.you?.id,status=me==null?null:longestRoadStatus(g.players||[],me);
  // Only surface the race when it is about to change hands: one road from taking it, or your lead is one or less.
  const urgent=status&&(status.state==="hold"?status.lead<=1&&status.bestOther>=4:status.need<=1||status.contested);
  chip.hidden=!urgent;if(!urgent){chip.innerHTML="";chip.renderedHTML="";return}
  const text=roadStatusText(status,g),icon=chipIcons.road(colors[me]);
  const body=status.state==="hold"?`<b>${status.mine}</b><span class="road-held">Yours</span><span class="road-gap">${status.lead>0?`+${status.lead} lead`:"tied"}</span>`:`<b>${status.mine}</b><span class="road-arrow" aria-hidden="true">→</span><b>${status.target}</b><span class="road-gap">+${status.need}</span>`;
  const html=`<span class="road-caption">Longest road</span>${icon}${body}`;
  chip.dataset.state=status.state;chip.title=text;chip.setAttribute("aria-label",`${text} Select for every player's length.`);
  if(chip.renderedHTML!==html){chip.innerHTML=html;chip.renderedHTML=html}
}
function roadStandingsHTML(g){
  const me=g.you?.id,status=longestRoadStatus(g.players||[],me),name=id=>view.seats?.[id]?.name||`Player ${id+1}`;
  const rows=(g.players||[]).filter(p=>Number.isInteger(p.longest_route)).slice().sort((a,b)=>b.longest_route-a.longest_route||a.id-b.id);
  return `${status?`<p class="road-summary">${esc(roadStatusText(status,g))}</p>`:""}<ul class="detail-list road-standings">${rows.map(p=>`<li class="${p.id===me?"focused":""}"><span class="detail-icon">${chipIcons.road(colors[p.id])}</span><span>${esc(name(p.id))}${p.id===me?" (you)":""}</span><strong>${p.longest_route}</strong>${p.has_longest_route?"<small>Holds Longest Road · +2 VP</small>":""}</li>`).join("")}</ul><p class="detail-note">Longest Road needs at least 5 connected segments and a strict lead to take it. The holder keeps it on a tie; if others pass the holder but tie each other, nobody holds it.</p>${status&&status.mine>0?`<button type="button" class="detail-action" data-road-player="${me}" aria-pressed="${routeHighlight.pinned===me}">${routeHighlight.pinned===me?"Hide on board":"Show on board"}</button>`:""}`;
}
// One small non-modal popover for bank and seat details; it follows live updates.
let infoPopover=null,lastPointerDown=null;
function infoPopoverAnchor(){return infoPopover?.kind==="player"?document.querySelector(`#players [data-player="${infoPopover.id}"]`):$(infoPopover?.kind==="road"?"roadStatus":infoPopover?.kind==="barbarian"?"barbarianShip":"bankStrip")}
function positionInfoPopover(){
  const pop=$("infoPopover"),anchor=infoPopoverAnchor();if(pop.hidden)return;
  const sheet=innerWidth<=600||!anchor;pop.classList.toggle("sheet",sheet);
  if(sheet){pop.style.left=pop.style.top="";return}
  const r=anchor.getBoundingClientRect(),w=pop.offsetWidth,h=pop.offsetHeight;
  let top=r.bottom+8;if(top+h>innerHeight-8&&r.top-h-8>=8)top=r.top-h-8;
  pop.style.left=`${Math.round(Math.max(8,Math.min(r.left,innerWidth-w-8)))}px`;pop.style.top=`${Math.round(Math.max(8,top))}px`;
}
function renderInfoPopover(){
  if(!infoPopover)return;
  const g=view?.game,pop=$("infoPopover");
  if(!g||!view.started||infoPopover.room!==view.room||infoPopover.generation!==sessionGeneration)return closeInfoPopover(false);
  let title,html;
  if(infoPopover.kind==="player"){const p=(g.players||[]).find(x=>x.id===infoPopover.id);if(!p)return closeInfoPopover(false);const name=view.seats[p.id]?.name||p.name||`Player ${p.id+1}`;title=`${name}${p.id===g.you?.id?" (you)":""}`;html=playerDetailsHTML(p,g);pop.style.setProperty("--seat-color",colors[p.id])}
  else if(infoPopover.kind==="road"){title="Longest Road";html=roadStandingsHTML(g);pop.style.setProperty("--seat-color",colors[g.you?.id]??colors[0])}
  else if(infoPopover.kind==="barbarian"){if(!g.barbarian)return closeInfoPopover(false);title="Barbarians";html=barbarianDetailsHTML(g);pop.style.setProperty("--seat-color","#c4573f")}
  else{title="Bank & decks";html=bankDetailsHTML(g,infoPopover.id);pop.style.removeProperty("--seat-color")}
  $("infoPopoverTitle").textContent=title;
  const body=$("infoPopoverBody");if(body.renderedHTML!==html){body.innerHTML=html;body.renderedHTML=html}
  pop.dataset.kind=infoPopover.kind;pop.hidden=false;positionInfoPopover();
}
function openInfoPopover(kind,id){
  const returnFocus=document.activeElement;infoPopover={kind,id,room:view?.room,generation:sessionGeneration,returnFocus};renderInfoPopover();
  if(!$("infoPopover").hidden)$("closeInfoPopover").focus({preventScroll:true});
}
function toggleInfoPopover(kind,id){if(infoPopover&&infoPopover.kind===kind&&infoPopover.id===id)closeInfoPopover(true);else openInfoPopover(kind,id)}
function closeInfoPopover(restoreFocus=false){
  const previous=infoPopover;infoPopover=null;$("infoPopover").hidden=true;$("infoPopoverBody").renderedHTML=null;
  if(!restoreFocus||!previous)return;
  // Seat cards re-render on updates; fall back to the current card for that seat.
  const target=previous.returnFocus?.isConnected?previous.returnFocus:previous.kind==="player"?document.querySelector(`#players [data-player="${previous.id}"]`):null;
  target?.focus({preventScroll:true});
}
function syncRoadChips(){
  const pinned=routeHighlight.room===view?.room?routeHighlight.pinned:null,active=activeRoutePlayer();
  document.querySelectorAll("[data-road-player]").forEach(el=>{const id=Number(el.dataset.roadPlayer);el.setAttribute("aria-pressed",String(pinned===id));el.classList.toggle("highlighting",active===id&&routeHighlightDrawn===id);if(el.classList.contains("detail-action"))el.textContent=pinned===id?"Hide on board":"Show on board"});
}
function setRouteHover(pid){
  if(routeHighlight.room!==view?.room)routeHighlight={room:view?.room,pinned:null,hover:null};
  routeHighlight.hover=pid;updateRouteHighlight();syncRoadChips();
}
function toggleRoutePin(pid){
  if(routeHighlight.room!==view?.room)routeHighlight={room:view?.room,pinned:null,hover:null};
  routeHighlight.pinned=routeHighlight.pinned===pid?null:pid;updateRouteHighlight();
  if(routeHighlight.pinned===pid&&routeHighlightDrawn!==pid){
    // Only the engine's length is authoritative; never pin a path that disagrees with it.
    routeHighlight.pinned=null;updateRouteHighlight();
    const p=view?.game?.players?.find(x=>x.id===pid),name=view.seats[pid]?.name||`Player ${pid+1}`;
    toast(p?.longest_route?`${name}: longest road ${p.longest_route} · board highlight unavailable`:`${name} has no roads or ships yet`);
  }
  syncRoadChips();
}
function clearRouteHighlight(){routeHighlight={room:view?.room,pinned:null,hover:null};updateRouteHighlight();syncRoadChips()}
function renderTableMode(){let t=view.test||{},shown=!!(t.enabled||view.bots_paused),state=t.editing?"Host editing · play paused":view.bots_paused?"Bots paused":"Bots running";$("tableMode").hidden=!shown;$("tableMode").textContent=t.enabled?`Test mode · ${state}`:state;$("gameHeader").classList.toggle("has-table-mode",shown)}
function renderTradePreferences(){
  const seat=view?.seats?.[view.seat],available=seat&&!seat.bot&&typeof seat.auto_decline_trades==="boolean";
  $("tradePreferences").hidden=!available||view.game?.options?.domestic_trade===false;
  if(available)$("autoDeclineTrades").checked=seat.auto_decline_trades;
}
$("autoDeclineTrades").onchange=async()=>{const input=$("autoDeclineTrades"),enabled=input.checked;input.disabled=true;try{await post("preferences",{auto_decline_trades:enabled})}finally{input.disabled=false;renderTradePreferences()}};
// Desktop: the bank/road line sits in the header row instead of taking its own row above the seats.
function placeTopline(){const line=document.querySelector(".table-topline"),header=$("gameHeader");if(!line||!header?.insertBefore)return;const wide=innerWidth>900,inHeader=line.parentElement===header;if(wide&&!inHeader)header.insertBefore(line,$("themeToggle"));else if(!wide&&inHeader)document.querySelector(".players-panel")?.prepend(line)}
addEventListener("resize",()=>placeTopline());
function renderGame(){placeTopline();$("gameOptionsSummary").textContent=gameOptionsText();{const title=view.game?.scenario?.title||view.scenario?.title||"";$("tableMap").textContent=title;$("tableMap").hidden=!title||/^catan$/i.test(title.trim())}renderPresentationSettings();$("winTarget").textContent=`Victory target: ${view.game?.scenario?.target_score||view.target_score} VP`;renderTradePreferences();renderTableMode();renderTestPanel();let g=view.game||{},players=g.players||[],ck=hasCitiesKnights();
  let youId=g.you?.id??view.seat;
  $("players").classList.toggle("extended-table",players.length>=5);
  const pair=g.paired_turn,classic=g.special_build,pairShown=!!(pair||classic)&&!String(g.phase).startsWith("setup_")&&g.winner==null;
  $("pairedTurnStatus").hidden=!pairShown;
  if(pairShown){const name=id=>view.seats[id]?.name||`Player ${id+1}`;$("pairedTurnStatus").textContent=classic?(classic.is_special?`${name(classic.builder)} · Classic special building (Beta): build or pass. No trades, card play, ship moves or wins. Next roll: ${name((classic.normal_player+1)%players.length)}.`:`${name(classic.normal_player)} · Normal turn. Classic special building (Beta) follows for every other player.`):pair.is_special?`${name(pair.special_player)} · Special turn: build, bank trade, play cards. No dice roll or player trades. Next roll: ${name((pair.normal_player+1)%players.length)}.`:`${name(pair.normal_player)} · Normal turn. Next: ${name(pair.special_player)} takes a special action turn.`;}

  const pinnedRoute=routeHighlight.room===view.room?routeHighlight.pinned:null,playerHTML=players.slice().sort((a,b)=>(a.id-youId+players.length)%players.length-(b.id-youId+players.length)%players.length).map(p=>playerCard(p,g,p.id===youId,pinnedRoute)).join("");
  // Polls repeat unchanged seats; keep the DOM (hover, focus) unless something changed.
  if($("players").renderedHTML!==playerHTML){$("players").innerHTML=playerHTML;$("players").renderedHTML=playerHTML}
  renderBankStrip(g);renderRoadStatus(g);
  $("table").dataset.phase=g.phase||"";$("turnText").textContent=g.winner!=null?`${view.seats[g.winner]?.name} wins!`:(g.special_build?.is_special?"Special build · ":g.paired_turn?.is_special?"Special · ":"")+(g.phase?.replaceAll("_"," ")||"In progress");$("dice").textContent=g.last_roll?`🎲 ${Array.isArray(g.last_roll)?g.last_roll.join(" + "):g.last_roll}`:"";renderRollDice(g);
  let resources=g.you?.resources||{},commodities=g.you?.commodities||{},ready=g.you?.development_cards||[],fresh=g.you?.new_development_cards||[],progress=g.you?.progress_cards||[];
  let freshVP=fresh.filter(c=>c==="VICTORY_POINT"),freshLater=fresh.filter(c=>c!=="VICTORY_POINT");
  // The hand count is materials only (what a 7 discards); cards are counted in their own section.
  const total=Object.values(resources).reduce((sum,n)=>sum+n,0)+(ck?Object.values(commodities).reduce((sum,n)=>sum+n,0):0);
  {const playable=new Set(humanActions(g).filter(a=>a.type==="play_progress").map(a=>a.card));progress=[...progress.filter(c=>playable.has(c)),...progress.filter(c=>!playable.has(c))]}
  $("hand").innerHTML=`<div class="hand-resources"><div class="hand-heading"><strong>Your hand</strong><small>${total} card${total===1?"":"s"}</small></div><div class="resources" tabindex="0" aria-label="Resource cards">${Object.entries(resources).map(([k,n])=>materialCard(k,n)).join("")}${ck?Object.entries(commodities).map(([k,n])=>materialCard(k,n,true)).join(""):""}</div></div><div class="hand-extras">${ck&&g.you?.improvements?`<div class="city-improvements"><b>Improvements</b>${Object.entries(g.you.improvements).map(([track,level])=>improvementBadge(track,level)).join("")}</div>`:""}${ck&&progress.length?`<div class="progress-hand${progress.length>4?" compact":""}"><b>Progress cards <small>${progress.length}</small></b>${progress.map(c=>heldCard(c,"",true)).join("")}</div>`:!ck&&(ready.length||fresh.length)?`<div class="development-hand"><b>Development cards</b>${ready.map(c=>heldCard(c)).join("")}${freshVP.map(c=>heldCard(c,"",false,true)).join("")}${freshLater.map(c=>heldCard(c,"",false,true)).join("")}</div>`:""}</div>`;
  $("hand").querySelectorAll("[data-progress-card]").forEach(button=>button.onclick=()=>showProgressCard(button.dataset.progressCard));
  $("hand").querySelectorAll("[data-development-card]").forEach(button=>button.onclick=()=>showDevelopmentCard(button.dataset.developmentCard,button.dataset.fresh==="true"));
  $("hand").querySelectorAll("[data-improvement]").forEach(button=>{const can=improveActions(g,button.dataset.improvement).length>0;button.classList.toggle("can-improve",can);if(can)button.title=`Tap to improve ${pretty(button.dataset.improvement)} · ${button.title}`;button.onclick=()=>showImprovement(button.dataset.improvement)});
  if(ck)renderCKStatus(g);else $("ckStatus").innerHTML="";$("status").textContent=view.test?.editing?(view.is_host?"Editing position · choose a tool and click the board":"Host is editing · play paused"):selectedProgressCard==="INVENTOR"?(selectedInventorSecond?"Inventor: check the swap below":selectedInventorHex?"Inventor: choose the second tile · tap the first again to reset":"Inventor: choose the first tile"):targetingHint(g)||statusText(g);$("status").classList.toggle("idle",$("status").textContent===phaseHint("action"));renderTargetCancel(g);renderGameLog(g);$("botToggle").hidden=$("botStep").hidden=!view.is_host;$("botToggle").textContent=view.bots_paused?"Resume bots":"Pause bots";renderBoard(g);renderActions(g);dedupeStatus(g);renderTradeOffer(g);renderInventorPanel(g);renderRollStats(g);renderTestFeedback();renderJevStatus();renderGameSummary(g);syncRoadChips();renderInfoPopover();maybeHarborPrompt(g)}
// Commercial Harbor: once played, open one dialog listing each opponent you may still trade with (give 1 resource,
// they return 1 commodity). Shown once per set of remaining targets (so after each trade), until "Done for now";
// the tray button reopens it.
let harborDismissed=null;
function harborOffers(g){return humanActions(g).filter(a=>a.type==="commercial_harbor_offer")}
function harborKey(g,offers){return `${view.room}:${g.turn}:${[...new Set(offers.map(a=>a.player))].sort().join(",")}`}
function maybeHarborPrompt(g){const offers=harborOffers(g);if(!offers.length||g.phase!=="action"||!$("dialog").hidden||selectedType||selectedProgressCard)return;const key=harborKey(g,offers);if(harborDismissed===key||harborDismissed===`${view.room}:${g.turn}:done`)return;harborDialog(offers,g)}
function harborDialog(offers,g){const players=[...new Set(offers.map(a=>a.player))].sort((a,b)=>a-b),name=id=>view.seats[id]?.name||`Player ${id+1}`;harborDismissed=harborKey(g,offers);
  const rows=players.map(p=>{const mine=offers.filter(a=>a.player===p);return `<div class="harbor-row"><p><strong>${esc(name(p))}</strong></p><div class="harbor-resources">${mine.map(a=>`<button data-harbor="${encodeURIComponent(JSON.stringify(a))}">Give 1 ${esc(pretty(a.resource))}</button>`).join("")}</div></div>`}).join("");
  openDialog("Commercial Harbor",`<p>Give each opponent 1 resource; they must give you 1 commodity of their choice (nothing if they have none). Optional, until your turn ends.</p>${rows}<div class="confirmation-buttons"><button id="harborDone">Done for now</button></div>`);
  $("dialogBody").querySelectorAll("[data-harbor]").forEach(b=>b.onclick=()=>{const a=JSON.parse(decodeURIComponent(b.dataset.harbor));closeDialog();submit(a)});
  $("harborDone").onclick=()=>{harborDismissed=`${view.room}:${g.turn}:done`;closeDialog()}}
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
function eventNotifications(events,seats,me=view?.game?.you?.id){
  // Pop-ups are for news: what you did yourself is already on screen, so only awards say "You".
  const name=id=>id===me?"You":seats[id]?.name||`Player ${id+1}`,verb=(id,v)=>id===me?v:`${v}s`,items=[];
  for(const event of events){
    for(const award of ["Longest Road","Largest Army"]){
      const changes=(event.vp_changes||[]).flatMap(c=>c.sources.filter(s=>s.source===award).map(s=>({player:c.player,delta:s.delta})));
      const gain=changes.find(c=>c.delta>0),loss=changes.find(c=>c.delta<0);
      if(gain)items.push({title:`${name(gain.player)} ${verb(gain.player,"gain")} ${award}`,body:`+2 VP${loss?` · taken from ${name(loss.player)}`:""}`,icon:"🏆"});
      else if(loss)items.push({title:`${name(loss.player)} ${verb(loss.player,"lose")} ${award}`,body:"−2 VP · the award is unclaimed",icon:"🏆"});
    }
    for(const change of event.improvement_changes||[]){const ability=cityAbilities[change.track];if(change.ability&&ability&&change.player!==me)items.push({title:`${name(change.player)} unlocks ${ability.name}`,body:`${pretty(change.track)} level ${change.after} · ${ability.effect}`,icon:ability.icon})}
    if(["play_development","play_progress"].includes(event.cue?.type)&&event.player!==me)items.push({title:`${name(event.player)} plays ${pretty(event.cue.card)}`,body:event.details?.length?event.details.slice(0,2).join(" "):event.cue.type==="play_progress"?"Cities & Knights progress card":"Development card",icon:"📜",card:event.cue.card,progress:event.cue.type==="play_progress"});
  }
  return items;
}
function showNextEventNotice(){
  clearTimeout(popupTimer);popupTimer=null;
  const item=popupQueue.shift();if(!item||!popupsEnabled){$("eventNotice").hidden=true;return}
  const art=item.progress?progressArt(item.card):developmentArt[item.card]||progressArt(item.card);
  $("eventNoticeContent").innerHTML=`<span class="notice-icon" aria-hidden="true">${art?`<svg viewBox="0 0 80 64">${art.art}</svg>`:item.icon}</span><div><strong>${esc(item.title)}</strong><small>${esc(item.body)}</small></div>`;
  $("eventNotice").hidden=false;placeEventNotice();
  popupTimer=setTimeout(showNextEventNotice,3200);
}
function placeEventNotice(){
  // Sit on the board (over the sea under the board tools), never over the player cards.
  const panel=typeof document!=="undefined"&&document.querySelector?.("#table:not([hidden]) .board-panel"),notice=$("eventNotice");
  if(!panel){notice.style.top="";notice.style.left="";return}
  const r=panel.getBoundingClientRect();notice.style.top=`${Math.round(r.top+50)}px`;notice.style.left=`${Math.round(r.left+r.width/2)}px`;
}
function dismissEventNotice(){clearTimeout(popupTimer);popupTimer=null;$("eventNotice").hidden=true;if(popupQueue.length)showNextEventNotice()}
$("closeEventNotice").onclick=dismissEventNotice;
function processGameEvents(previous,next){
  if(!previous||previous.room!==next.room)return;
  const events=(next.events||[]).filter(e=>e.revision>previous.revision);
  if(events.some(e=>e.phase==="checkpoint")||next.test?.editing){resetPresentation();return}
  animateDrawnProgress(previous,next);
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
function updateMerchantMarker(){
  let marker=$("merchantMarker");if(!marker){marker=document.createElement("button");marker.id="merchantMarker";marker.type="button";marker.onpointerdown=e=>e.stopPropagation();$("boardViewport").append(marker);marker.onclick=()=>{const m=view?.game?.merchant;if(!m)return;const name=view.seats[m.owner]?.name||`Player ${m.owner+1}`;openDialog("Merchant",`<div class="merchant-info">${actionChoiceArt({resource:m.resource})}<p><strong>${esc(name)}</strong> controls the merchant.</p><p>Trade <strong>2 ${pretty(m.resource)} for 1</strong> with the bank. Worth <strong>1 VP</strong> while you control it.</p></div>`)}}
  const g=view?.game,m=g?.merchant,h=g?.layout?.hexes?.[m?.hex];marker.hidden=!h;if(!h)return;
  const title=`Merchant · ${view.seats[m.owner]?.name||`Player ${m.owner+1}`} · ${pretty(m.resource)} 2:1 · +1 VP`,key=JSON.stringify([m,title]);
  if(marker.dataset.key!==key){marker.dataset.key=key;marker.title=title;marker.setAttribute("aria-label",title);marker.style.setProperty("--merchant-owner",colors[m.owner]);marker.innerHTML=`<svg viewBox="0 0 80 64" aria-hidden="true">${progressIcons.bag}</svg><span>Merchant</span>`}
  const rect=$("boardViewport").getBoundingClientRect(),point={x:h.x,y:h.y,z:10};let p;
  if(boardMode==="hd2d")p=CatanBoard3D.project(point,boardCamera(),rect);else{const matrix=$("board").getScreenCTM();if(!matrix)return;p={x:matrix.a*point.x+matrix.c*point.y+matrix.e-rect.left,y:matrix.b*point.x+matrix.d*point.y+matrix.f-rect.top}}
  marker.style.left=`${p.x-23}px`;marker.style.top=`${p.y+25}px`;
}
function updateInventorSelection(){
  let layer=$("inventorSelection");if(!layer){layer=document.createElement("div");layer.id="inventorSelection";$("boardViewport").append(layer)}
  const ids=selectedProgressCard==="INVENTOR"?[selectedInventorHex,selectedInventorSecond].filter(Boolean):[],swap=view?.game?inventorSwap(view.game):null,preview=inventorShowsPreview(swap);
  const caption=index=>{if(!swap)return "";const was=index?swap.nb:swap.na,next=index?swap.na:swap.nb;return preview?`<i class="inventor-tag preview">Preview · was ${was}</i>`:`<i class="inventor-tag">Now ${was} · becomes ${next}</i>`};
  layer.innerHTML=ids.map((id,index)=>{const h=view?.game?.layout?.hexes?.[id];if(!h)return "";const rect=$("boardViewport").getBoundingClientRect();let p;if(boardMode==="hd2d")p=CatanBoard3D.project({x:h.x,y:h.y,z:12},boardCamera(),rect);else{const m=$("board").getScreenCTM();if(!m)return "";p={x:m.a*h.x+m.c*h.y+m.e-rect.left,y:m.b*h.x+m.d*h.y+m.f-rect.top}}return `<span class="inventor-pin" style="left:${p.x}px;top:${p.y}px" aria-label="Selected tile ${index+1}: ${esc(actionLocation('hex',id))}"><b>${index+1}</b>${caption(index)}</span>`}).join("");
}
function updateBotFocus(){
  updateMapPreview();
  updateInventorSelection();
  updateHexTargets();
  updateMerchantMarker();
  updateBarbarianTrack();
  updateRouteHighlight();
  const ring=$("botActionHighlight");if(!activeBotFocus||!view?.game){ring.hidden=true;return}
  const rect=$("boardViewport").getBoundingClientRect();let p;
  if(boardMode==="hd2d")p=CatanBoard3D.project(activeBotFocus,boardCamera(),rect);
  else{const matrix=$("board").getScreenCTM();if(!matrix){ring.hidden=true;return}p={x:matrix.a*activeBotFocus.x+matrix.c*activeBotFocus.y+matrix.e-rect.left,y:matrix.b*activeBotFocus.x+matrix.d*activeBotFocus.y+matrix.f-rect.top}}
  ring.hidden=false;ring.style.left=`${p.x}px`;ring.style.top=`${p.y}px`;
}
// Mirrors SeafarersGame._longest_route: a trail over the player's own routes,
// each edge used once. It may end at, but not continue through, a vertex with
// an opponent's building or knight, and may switch between road and ship only
// at a vertex holding the player's own building. Returns one longest trail.
function longestRoutePath(pieces,pid){
  const {routes={},edges={},buildings={},knights={}}=pieces||{};
  const owned=Object.entries(routes).filter(([id,r])=>r?.owner===pid&&edges[id]).map(([id,r])=>({id,kind:r.kind,a:edges[id].a,b:edges[id].b}));
  const incident=new Map();
  owned.forEach((e,i)=>{for(const v of [e.a,e.b]){if(!incident.has(v))incident.set(v,[]);incident.get(v).push(i)}});
  const blocked=v=>(buildings[v]!=null&&buildings[v].owner!==pid)||(knights[v]!=null&&knights[v].owner!==pid);
  const memo=new Map(),key=(v,used,prev)=>`${v}|${used}|${prev??""}`;
  const walk=(v,used,prev)=>{
    if(used!==0n&&blocked(v))return 0;
    const k=key(v,used,prev);if(memo.has(k))return memo.get(k).length;
    let best={length:0,edge:-1};
    for(const i of incident.get(v)||[]){
      const bit=1n<<BigInt(i),e=owned[i];if(used&bit)continue;
      if(prev!=null&&e.kind!==prev&&buildings[v]?.owner!==pid)continue;
      const length=1+walk(e.a===v?e.b:e.a,used|bit,e.kind);
      if(length>best.length)best={length,edge:i};
    }
    memo.set(k,best);return best.length;
  };
  let start=null,length=0;
  for(const v of incident.keys()){const n=walk(v,0n,null);if(n>length){length=n;start=v}}
  const path={length,edges:[],vertices:start==null?[]:[start]};
  for(let v=start,used=0n,prev=null;v!=null;){
    const step=memo.get(key(v,used,prev));if(!step||step.edge<0)break;
    const e=owned[step.edge];path.edges.push(e.id);used|=1n<<BigInt(step.edge);prev=e.kind;v=e.a===v?e.b:e.a;path.vertices.push(v);
  }
  return path;
}
let routeHighlight={room:null,pinned:null,hover:null},routePathCache=null,routeHighlightDrawn=null;
function activeRoutePlayer(){return routeHighlight.room===view?.room?routeHighlight.hover??routeHighlight.pinned:null}
function routeHighlightPath(g,pid){
  const expected=(g.players||[]).find(p=>p.id===pid)?.longest_route;
  if(!Number.isInteger(expected)||expected<1)return null;
  if(routePathCache?.game!==g||routePathCache.pid!==pid){
    const edges=g.layout?.edges||g.board?.edges||{};
    routePathCache={game:g,pid,path:longestRoutePath({routes:g.routes,edges,buildings:g.buildings,knights:g.knights},pid)};
  }
  // The client mirror is display-only: draw it only when it agrees with the engine.
  return routePathCache.path.length===expected?routePathCache.path:null;
}
function updateRouteHighlight(){
  const overlay=$("routeHighlight"),pid=activeRoutePlayer(),g=view?.game;
  const path=pid==null||!g?null:routeHighlightPath(g,pid),vertices=g?.layout?.vertices||{};
  routeHighlightDrawn=null;
  if(!path){overlay.hidden=true;overlay.innerHTML="";return}
  const rect=$("boardViewport").getBoundingClientRect(),matrix=boardMode==="2d"?$("board").getScreenCTM():null;
  const points=path.vertices.map(id=>{const v=vertices[id];if(!v)return null;const p={x:+(v.x??v[0]),y:+(v.y??v[1])};return boardMode==="hd2d"?CatanBoard3D.project({...p,z:14},boardCamera(),rect):matrix?{x:matrix.a*p.x+matrix.c*p.y+matrix.e-rect.left,y:matrix.b*p.x+matrix.d*p.y+matrix.f-rect.top}:null});
  if(!points.length||points.some(p=>!p||!Number.isFinite(p.x)||!Number.isFinite(p.y))){overlay.hidden=true;overlay.innerHTML="";return}
  const d=points.map((p,i)=>`${i?"L":"M"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(""),first=points[0],last=points.at(-1),mid=points[Math.floor(points.length/2)];
  const name=view.seats?.[pid]?.name||`Player ${pid+1}`,label=`${path.length}`;
  overlay.innerHTML=`<svg viewBox="0 0 ${rect.width} ${rect.height}" aria-hidden="true"><path class="route-glow" d="${d}"/><path class="route-line" d="${d}" style="stroke:${colors[pid]}"/><circle class="route-end" cx="${first.x}" cy="${first.y}" r="6"/><circle class="route-end" cx="${last.x}" cy="${last.y}" r="6"/><g class="route-label" transform="translate(${mid.x} ${mid.y-22})"><rect x="-15" y="-11" width="30" height="20" rx="6" style="stroke:${colors[pid]}"/><text y="4">${label}</text></g></svg>`;
  overlay.dataset.player=String(pid);overlay.setAttribute("aria-label",`${name} · longest road ${path.length}`);
  overlay.hidden=false;routeHighlightDrawn=pid;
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
  openDialog("Game results",`<div class="summary-winner"><span aria-hidden="true">🏆</span><p><strong>${esc(name(winner))} wins!</strong><small>${esc(g.scenario?.title||view.scenario?.title||"CATAN")} · ${winner.score} VP · target ${g.scenario?.target_score||view.target_score||"—"} VP</small></p></div><ol class="game-standings" aria-label="Final standings">${standings.map(p=>`<li class="${p.winner?"summary-first":""}"><strong class="summary-place">${ordinal(p.place)}</strong><div class="summary-player"><strong>${esc(name(p))}${p.id===view.seat?' <small>(you)</small>':""}</strong><small>${p.winner?"Winner":standings.filter(other=>!other.winner&&other.place===p.place).length>1?"Tied on points":view.seats[p.id]?.bot?"Bot":"Player"}</small>${p.has_longest_route||p.has_largest_army?`<span class="summary-awards">${[p.has_longest_route?"Longest Road":"",p.has_largest_army?"Largest Army":""].filter(Boolean).join(" · ")}</span>`:""}</div><strong class="summary-score">${p.score}<small>VP</small></strong></li>`).join("")}</ol><p class="summary-note">Final scores include victory-point cards. The winner takes first place; remaining places are ranked by VP, with equal scores sharing a place.</p><section id="boxScore" class="box-score" aria-labelledby="boxScoreTitle" aria-busy="true"><h3 id="boxScoreTitle">Box score</h3><p class="box-score-status">Loading the box score…</p></section><button id="summaryBack" class="primary">Back to board</button>`);
  $("dialogBody").className="game-summary";
  $("summaryBack").onclick=closeDialog;
  void loadBoxScore(g,standings);
}
let boxScoreCache=null;
function resultKey(g){return JSON.stringify([room,g.winner,g.turn,(g.players||[]).map(p=>[p.id,p.score])])}
// The revision separates histories that end alike, e.g. after a checkpoint restore.
function boxScoreKey(g){return JSON.stringify([resultKey(g),view?.revision])}
async function loadBoxScore(g,standings){
  const key=boxScoreKey(g),section=$("boxScore");if(!section)return;section.dataset.key=key;
  let data=boxScoreCache?.key===key?boxScoreCache.data:null;
  if(!data){
    section.innerHTML='<h3 id="boxScoreTitle">Box score</h3><p class="box-score-status">Loading the box score…</p>';section.setAttribute?.("aria-busy","true");
    try{data=await api(`/rooms/${room}/stats`,{},token,60000)}catch(error){data={status:"error",reason:error?.message||"The server did not answer."}}
    if(data?.status==="ok"||data?.status==="unavailable")boxScoreCache={key,data};
  }
  // A response for an older revision never replaces a newer one.
  const target=$("boxScore");if(!target||target.dataset.key!==key)return;
  target.innerHTML=`<h3 id="boxScoreTitle">Box score</h3>${boxScoreHtml(data,standings)}`;target.setAttribute?.("aria-busy","false");
  $("boxScoreRetry")&&($("boxScoreRetry").onclick=()=>void loadBoxScore(g,standings));
}
function boxScoreHtml(data,standings){
  if(data?.status!=="ok"){
    const message=data?.status==="not_over"?"The box score appears when the game ends.":data?.status==="unavailable"?`No box score for this game. ${data.reason||""}`:`The box score could not be loaded. ${data?.reason||""}`;
    return `<p class="box-score-status">${esc(message.trim())}</p>${data?.status==="error"?'<button id="boxScoreRetry" type="button">Try again</button>':""}`;
  }
  const box=data.box_score||{},game=box.game||{},bySeat=new Map((box.seats||[]).map(s=>[s.seat,s]));
  const cols=standings.map(p=>bySeat.get(p.id)).filter(Boolean);if(!cols.length)return '<p class="box-score-status">No box score for this game.</p>';
  const ck=!!game.cities_knights,sea=game.scenario&&game.scenario!=="base",get=(o,path)=>path.split(".").reduce((v,k)=>v==null?v:v[k],o);
  const sum=o=>Object.values(o||{}).reduce((a,b)=>a+(+b||0),0),cards=o=>Object.entries(o||{}).filter(([,n])=>n).map(([k,n])=>`${n} ${pretty(k)}`).join(", ")||"none";
  const num=(v,d=0)=>v==null||Number.isNaN(+v)?"—":(+v).toFixed(d),pct=v=>v==null?"—":`${Math.round(100*v)}%`,minus=v=>v?`−${v}`:"0";
  const priv=(s,name,label)=>{const v=s.private?.[name];if(v==null)return {text:"—"};if(typeof v==="number")return {text:String(v),title:`${label}: card types are private`,hidden:true};return {text:String(sum(v)),title:`${label}: ${cards(v)}`}};
  const any=f=>cols.some(s=>!!f(s));
  const vpNames={settlements:"Settlements",cities:"Cities",metropolises:"Metropolises",longest_road:"Longest Road",largest_army:"Largest Army",vp_cards:"VP cards",new_islands:"Island bonus",defender:"Defender",progress:"Progress cards",merchant:"Merchant"};
  const rates=[...new Set(cols.flatMap(s=>Object.keys(s.trading?.bank_by_rate||{})))].sort((a,b)=>parseInt(b)-parseInt(a)||a.localeCompare(b));
  const groups=[
    ["Production",[
      ["Expected","Cards your buildings would collect on average from the rolls made: pips ÷ 36 × yield, robber ignored.",s=>num(get(s,"dice.waterfall.expected"),1)],
      ["Dice paid","Cards your numbers actually paid, before the robber and bank limits.",s=>num(get(s,"dice.waterfall.nominal"))],
      ["Robber blocked","Cards the robber kept from you.",s=>({text:minus(get(s,"dice.waterfall.blocked")),title:`Blocked: ${cards(get(s,"blocking.cards_blocked"))}`})],
      ["Bank short","Cards the bank could not pay you.",s=>minus(get(s,"dice.waterfall.shortage"))],
      ["Received","Cards produced by the dice, gold included.",s=>({text:num(get(s,"dice.waterfall.produced")),title:`Received: ${cards(get(s,"dice.produced_by_material"))}`}),"total"],
      ["Luck","Dice paid ÷ expected. Above 100% means the dice were kind.",s=>pct(get(s,"dice.luck"))],
    ]],
    ["Blocked & stolen",[
      ["Blocked rolls","Rolls where your number came up on the robber’s hex.",s=>num(get(s,"blocking.blocked_rolls"))],
      ["Robber on you","Times another player moved the robber onto a hex you touch.",s=>num(get(s,"blocking.robber_placed_on_you"))],
      ...(sea&&any(s=>get(s,"blocking.pirate_placed_on_you"))?[["Pirate on you","Times another player moved the pirate next to your ships.",s=>num(get(s,"blocking.pirate_placed_on_you"))]]:[]),
      ["Cards stolen","Cards you took with the robber, pirate or Bishop.",s=>priv(s,"stolen_cards","Stolen")],
      ["Cards lost","Cards taken from you by the robber, pirate or Bishop.",s=>priv(s,"lost_cards","Lost")],
      ["Discarded on 7","Cards you discarded because you held too many on a 7.",s=>{const n=get(s,"transfers.forced_discards.discard")||0,p=priv(s,"discarded_cards","Discarded");return {...p,text:String(n)}}],
      ...(ck?[["Saboteur","Cards lost to the Saboteur.",s=>num(get(s,"transfers.forced_discards.saboteur")||0)]]:[]),
      ...(any(s=>sum(Object.values(get(s,"transfers.coercive")||{}).map(c=>c.gained+c.lost)))?[["Card effects","Cards gained / lost to Monopoly, Wedding, Master Merchant and similar cards.",s=>{const c=Object.values(get(s,"transfers.coercive")||{});return `+${c.reduce((a,x)=>a+x.gained,0)} / −${c.reduce((a,x)=>a+x.lost,0)}`}]]:[]),
    ]],
    ["Resources & trades",[
      ["All cards in","Every card you received: production, gold, setup, trades, thefts and card effects.",s=>num(get(s,"flow_totals.throughput"))],
      ...rates.map(rate=>[`Bank ${rate}`,`Cards given to the bank → cards received at ${rate}.`,s=>{const r=get(s,"trading.bank_by_rate")?.[rate];return r?`${r.given} → ${r.received}`:"—"}]),
      ["Discount saved","Cards saved by ports and better rates versus trading everything at 4:1.",s=>num(get(s,"trading.discount_saved"))],
      ["Player trades","Cards given → received in trades with other players.",s=>`${get(s,"trading.player_cards_given")||0} → ${get(s,"trading.player_cards_received")||0}`],
      ["Spent","Cards spent on routes, settlements, cities, cards and other purchases.",s=>num(get(s,"flow_totals.spent"))],
      ["Unspent at end","Cards still in hand when the game ended.",s=>priv(s,"final_hand","In hand")],
    ]],
    ["Building & cards",[
      ["Settlements built","Settlements built after setup.",s=>num(get(s,"building.counts.settlement")||0)],
      ["Cities built","Cities built after setup (Medicine included).",s=>num(get(s,"building.counts.city")||0)],
      ["Roads","Roads on the board at the end.",s=>num(get(s,"building.roads_on_board"))],
      ...(sea?[["Ships","Ships on the board at the end.",s=>num(get(s,"building.ships_on_board"))],
        ["New islands","Islands you settled beyond your start, with the turn of the first one.",s=>{const n=get(s,"building.new_islands")||0,t=get(s,"building.first_island_turn");return n?`${n} (turn ${t})`:"0"}]]:[]),
      ...(ck?[
        ["Progress drawn","Progress cards drawn.",s=>({text:num(sum(get(s,"cards.progress_drawn"))),title:`By colour: ${cards(get(s,"cards.progress_drawn"))}`})],
        ["Progress played","Progress cards played.",s=>({text:num(sum(get(s,"cards.progress_played"))),title:`Played: ${cards(get(s,"cards.progress_played"))}`})],
        ["Knights built","Knights built.",s=>num(get(s,"cards.knights.built"))],
        ["Knight strength","Total strength of your knights on the board at the end.",s=>num(get(s,"cards.knights.strength_on_board"))],
        ["Improvements","City improvement levels at the end.",s=>({text:num(sum(get(s,"cards.improvements"))),title:cards(get(s,"cards.improvements"))})],
        ["Cities lost","Cities lost to the barbarians.",s=>num(get(s,"cards.cities_lost"))],
        ["Knight moves","Knight moves, robber or pirate chases and opponent knights displaced.",s=>{const k=get(s,"cards.knights")||{};return {text:num((k.moved||0)+(k.chases||0)+(k.displaced_made||0)),title:`Moved ${k.moved||0}, chased ${k.chases||0}, displaced ${k.displaced_made||0}; displaced by others ${k.displaced_suffered||0}, lost to Deserter ${k.deserter_lost||0}`}}],
        ["Progress value","Cards gained, taken or saved by the progress cards you played (Merchant and Merchant Fleet count the discount their 2:1 trades saved).",s=>{const v=get(s,"cards.progress_value")||{},rows=Object.entries(v).filter(([,c])=>c.played);return {text:num(rows.reduce((a,[,c])=>a+(c.benefit||0),0)),title:rows.length?rows.map(([k,c])=>`${pretty(k)} ×${c.played}: +${c.benefit||0}${c.vp?` (${c.vp} VP)`:""}`).join(", "):"No progress cards played"}}],
        ["Improvement gains","Level-3 benefits of your city improvements: Aqueduct cards, Trading House discount saved and promotions to Mighty knights.",s=>{const v=get(s,"cards.improvement_value")||{},a=v.SCIENCE?.aqueduct_cards||0,t=v.TRADE?.trading_house_saved||0,m=v.POLITICS?.mighty_promotions||0;return {text:num(a+t+m),title:`Aqueduct ${a} cards, Trading House saved ${t}, Mighty promotions ${m}`}}],
      ]:[
        ["Dev cards bought","Development cards bought.",s=>{const p=priv(s,"development_bought","Bought");return {...p,text:num(get(s,"building.counts.development")||0)}}],
        ["Dev cards played","Development cards played.",s=>({text:num(sum(get(s,"cards.development_played"))),title:`Played: ${cards(get(s,"cards.development_played"))}`})],
      ]),
      ["Longest route","Length of your longest road or shipping route at the end.",s=>num(get(s,"building.longest_route"))],
    ]],
    ["VP sources",[
      ...Object.entries(vpNames).filter(([k])=>any(s=>get(s,`vp_sources.${k}`))).map(([k,label])=>[label,`VP from ${label.toLowerCase()} at the end. Sources do not overlap.`,s=>num(get(s,`vp_sources.${k}`)||0)]),
      ["Total VP","Final score, victory-point cards included.",s=>num(get(s,"outcome.vp")),"total"],
    ]],
    ["Efficiency",[
      ["VP per turn","Final VP ÷ your own turns.",s=>num(get(s,"efficiency.vp_per_turn"),2)],
      ["Own turns","Turns you rolled for.",s=>num(get(s,"outcome.own_turns"))],
      ["Idle turns","Own turns without a build, purchase, trade or card play.",s=>num(get(s,"outcome.idle_turns"))],
      ["Bank dependence","Cards given to the bank ÷ cards spent on purchases.",s=>pct(get(s,"efficiency.bank_dependence"))],
    ]],
  ];
  const name=s=>view.seats?.[s.seat]?.name||s.label||`Player ${s.seat+1}`,place=new Map(standings.map(p=>[p.id,p.place])),ordinal=n=>["","1st","2nd","3rd","4th","5th","6th"][n]||String(n);
  const head=`<tr><th scope="col" class="box-stat">Stat</th>${cols.map(s=>`<th scope="col"${s.seat===box.viewer?' class="box-you"':""}>${esc(name(s))}${s.seat===box.viewer?" <small>(you)</small>":""}<small>${ordinal(place.get(s.seat))}</small></th>`).join("")}</tr>`;
  const cell=(value,s)=>{const v=typeof value==="object"&&value?value:{text:value},cls=[v.hidden?"box-private":"",s.seat===box.viewer?"box-you":""].filter(Boolean).join(" ");return `<td${cls?` class="${cls}"`:""}${v.title?` title="${esc(v.title)}"`:""}>${esc(v.text)}</td>`};
  const body=groups.filter(([,rows])=>rows.length).map(([title,rows])=>`<tbody><tr class="box-group"><th scope="colgroup" colspan="${cols.length+1}"><span>${esc(title)}</span></th></tr>${rows.map(([label,help,value,kind])=>`<tr${kind?` class="box-${kind}"`:""}><th scope="row" title="${esc(help)}">${esc(label)}</th>${cols.map(s=>cell(value(s),s)).join("")}</tr>`).join("")}</tbody>`).join("");
  const chosen=cols.reduce((a,s)=>a+(get(s,"dice.chosen_rolls")||0),0),hidden=cols.some(s=>s.redacted);
  const notes=[hidden?"Other players’ stolen, discarded, unplayed and final-hand cards are shown as totals; their card types stay private.":"",chosen?`${chosen} roll${chosen===1?" was":"s were"} chosen in test mode.`:"","Hover or long-press a row name for its definition."].filter(Boolean);
  return `<div class="box-score-scroll" role="region" aria-label="Box score table" tabindex="0"><table class="box-score-table"><thead>${head}</thead>${body}</table></div><p class="box-score-note">${notes.map(esc).join(" ")}</p>`;
}
function renderGameSummary(g){
  $("gameResults").hidden=g.winner==null||!!view.test?.editing;
  if(g.winner==null||view.test?.editing){shownResultKey=null;if(!$("dialog").hidden&&$("dialogBody").className==="game-summary")closeDialog();return}
  const key=resultKey(g);
  if(key!==shownResultKey){shownResultKey=key;showGameSummary(g)}
  else if(!$("dialog").hidden&&$("dialogBody").className==="game-summary"&&$("boxScore")&&$("boxScore").dataset.key!==boxScoreKey(g))void loadBoxScore(g,finalStandings(g));
}
function renderTradeOffer(g){
  let panel=$("tradeOffer"),trade=g.pending_trade;
  panel.hidden=!trade||g.phase!=="trade_response"||!!view.test?.editing;
  if(panel.hidden){panel.innerHTML="";return}
  let name=id=>view.seats[id]?.name||`Player ${id+1}`,you=g.you?.id,sender=you===trade.from,all=trade.to==="all",legal=g.legal_actions||[];
  let recipient=all?!sender:you===trade.to,pending=recipient&&legal.some(a=>a.type==="reject_trade"&&a.id===trade.id);
  // A trade between two other players is news, not a decision: the caption and log carry it.
  if(!sender&&!recipient){panel.hidden=true;panel.innerHTML="";return}
  let review=Array.isArray(trade.responses),open=!Object.values(trade.receive||{}).some(n=>n>0);
  let ask=open?`<b class="trade-open">Open: ${sender?"waiting for offers":"name your price"}</b>`:null;
  let terms=recipient?[["You give",ask||tradeChips(trade.receive)],["You receive",tradeChips(trade.give)]]:sender?[["You give",tradeChips(trade.give)],["You receive",ask||tradeChips(trade.receive)]]:[[`${name(trade.from)} gives`,tradeChips(trade.give)],[all?"In return":`${name(trade.to)} gives`,ask||tradeChips(trade.receive)]];
  let canAccept=legal.some(a=>a.type==="accept_trade"&&a.id===trade.id),canCounter=legal.some(a=>a.type==="counter_trade"&&a.id===trade.id);
  let waiting=all?(g.acting_players||[]).filter(p=>p!==trade.from).map(name).join(", "):name(trade.to);
  let rows="",buttons="",note;
  if(review){
    // Second round, Catan-Universe style: every recipient's answer is public; the proposer picks one.
    const recipients=all?(g.players||[]).map(p=>p.id).filter(id=>id!==trade.from):[trade.to],byPlayer=Object.fromEntries(trade.responses.map(r=>[r.player,r]));
    const confirmable=new Set(legal.filter(a=>a.type==="confirm_trade").map(a=>a.player));
    const shown=recipients.filter(id=>!(pending&&id===you));
    rows=shown.length?`<ul class="trade-responses">${shown.map(id=>{const r=byPlayer[id],st=r?.status||"waiting",me=id===you;
      const label={waiting:"Thinking…",accepted:"✓ Accepts",declined:"✗ Declines",countered:"↺ Counter-offer"}[st];
      const [a1,a2]=sender?["You give","you get"]:me?["You get","you give"]:[`${esc(name(trade.from))} gives`,"gets"];
      const counterTerms=st==="countered"?`<span class="trade-counter-terms">${a1} ${tradeChips(r.give)} <span aria-hidden="true">·</span> ${a2} ${tradeChips(r.receive)}</span>`:"";
      const pick=sender&&confirmable.has(id)?`<button type="button" class="primary" data-confirm-trade="${id}">Trade</button>`:sender&&(st==="accepted"||st==="countered")?`<small class="trade-unavailable">Cards no longer available</small>`:"";
      return `<li class="trade-response status-${st}"><span class="choice-art victim-swatch" style="--seat-color:${colors[id]}" aria-hidden="true">${id+1}</span><span class="trade-response-who"><strong>${esc(me?"You":name(id))}</strong><span class="trade-status">${label}</span>${counterTerms}</span>${pick}</li>`}).join("")}</ul>`:"";
    if(sender){
      const answered=trade.responses.length,offers=trade.responses.filter(r=>r.status!=="declined").length;
      buttons=`<button type="button" id="tradeCancel">${answered&&!(g.acting_players||[]).some(p=>p!==you)?"Accept none":"Cancel offer"}</button>`;
      note=offers?"Pick who to trade with, or accept none.":answered<recipients.length?`Waiting for ${waiting}.`:"";
    }else if(pending){
      buttons=`${canAccept?`<button type="button" class="primary" id="tradeAccept">Accept</button>`:""}${canCounter?`<button type="button" id="tradeCounter">Counter-offer</button>`:""}<button type="button" id="tradeDecline">Decline</button>`;
      note=open?`${name(trade.from)} asks what you would give: make a counter-offer, or decline.`:canAccept?"":"You don’t have the requested cards. Counter-offer or decline.";
    }else note=recipient?`Waiting for ${name(trade.from)} to choose.`:`${name(trade.from)} picks a partner after the answers are in.`;
  }else{
    note=pending?(canAccept?"":"You don’t have the requested cards."):`${recipient?"You declined. ":""}Waiting for ${waiting} to respond.`;
    if(pending)buttons=`${canAccept?`<button type="button" class="primary" id="tradeAccept">Accept</button>`:""}<button type="button" id="tradeDecline">Decline</button>`;
    else if(sender&&legal.some(a=>a.type==="cancel_trade"))buttons=`<button type="button" id="tradeCancel">Cancel offer</button>`;
    if(all)note+=" First acceptance completes the trade.";
  }
  panel.innerHTML=`<p class="trade-partners"><strong>Trade</strong> ${esc(sender?"You":name(trade.from))} → ${all?"everyone":esc(you===trade.to?"you":name(trade.to))}</p><div class="trade-terms">${terms.map(([label,cards])=>`<div><span>${esc(label)}</span>${cards||"<b>—</b>"}</div>`).join("")}</div>${rows}${note?`<p class="trade-response-note">${esc(note)}</p>`:""}${buttons?`<div class="trade-response-actions">${buttons}</div>`:""}`;
  const act=found=>found?submit(found):toast("That choice is no longer available");
  panel.querySelectorAll("[data-confirm-trade]").forEach(b=>b.onclick=()=>act(legal.find(a=>a.type==="confirm_trade"&&a.player===Number(b.dataset.confirmTrade))));
  if($("tradeCancel"))$("tradeCancel").onclick=()=>act(legal.find(a=>a.type==="cancel_trade"));
  if($("tradeAccept"))$("tradeAccept").onclick=()=>act(legal.find(a=>a.type==="accept_trade"));
  if($("tradeDecline"))$("tradeDecline").onclick=()=>act(legal.find(a=>a.type==="reject_trade"));
  if($("tradeCounter"))$("tradeCounter").onclick=()=>{const a=legal.find(x=>x.type==="counter_trade");if(a)playerTradeDialog(a,g)};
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
// Large dice beside the board: who rolled, both faces and the total (C&K: red die and event).
const diePips={1:[4],2:[0,8],3:[0,4,8],4:[0,2,6,8],5:[0,2,4,6,8],6:[0,2,3,5,6,8]};
function dieFace(n,cls=""){return `<span class="die ${cls}">${Array.from({length:9},(_,i)=>diePips[n]?.includes(i)?'<i class="pip"></i>':'<i></i>').join("")}</span>`}
// The status pill hides when it only repeats the single action button in the tray.
function dedupeStatus(g=view?.game){
  // The status line hides when something else already says it: the same words on the only button,
  // a forced choice whose buttons name the step, or the trade card.
  const status=$("status"),buttons=[...$("actionTray").querySelectorAll?.("button")||[]],text=status.textContent.trim().toLowerCase(),phase=String(g?.phase||"").toLowerCase();
  const mine=(g?.acting_players||[g?.current_player]).includes(g?.you?.id),forced=mine&&!["action","roll"].includes(phase)&&buttons.length>0&&buttons.length<=2&&text===phaseHint(phase).toLowerCase();
  const t=g?.pending_trade,trade=phase==="trade_response"&&!!t&&!view?.test?.editing&&(t.from===g?.you?.id||t.to===g?.you?.id||t.to==="all");
  status.classList?.toggle("duplicate",trade||forced||buttons.length===1&&buttons[0].textContent.trim().toLowerCase()===text)}
function renderRollDice(g){
  const box=$("rollDice"),roll=Array.isArray(g.last_roll)&&g.last_roll.length?g.last_roll:null;
  box.hidden=!roll;if(!roll)return;
  const total=roll.reduce((a,b)=>a+b,0),entry=gameplayEntries(g).findLast(e=>e.category==="roll"),who=entry?.player!=null?view.seats[entry.player]?.name:null;
  const html=`<span class="roll-dice-label">${who?`${esc(who)} rolled`:"Last roll"}</span><span class="roll-dice-faces">${roll.map((n,i)=>dieFace(n,g.event_die&&i===0?"red":"")).join("")}</span><strong class="roll-dice-total${total===7?" seven":""}">${total}</strong>${g.event_die?`<span class="roll-dice-event">${esc(pretty(g.event_die))}</span>`:""}`;
  if(box.renderedHTML===html)return;
  const isNew=box.renderedHTML!=null;box.innerHTML=html;box.renderedHTML=html;box.title=`${who?`${who} rolled`:"Last roll"} ${total}`;
  if(isNew&&box.classList){box.classList.remove("fresh");void box.offsetWidth;box.classList.add("fresh")}
  box.setAttribute("aria-label",`${who?`${who} rolled`:"Last roll"} ${roll.join(" and ")}, total ${total}${g.event_die?`, event ${pretty(g.event_die)}`:""}`);
}
function vpChangesHTML(changes){
  const signed=n=>n>0?`+${n}`:String(n);
  return changes?.length?`<div class="vp-changes">${changes.map(change=>`<p class="vp-change ${change.delta<0?"vp-loss":"vp-gain"}"><strong>${esc(view.seats[change.player]?.name||`Player ${change.player+1}`)}: ${signed(change.delta)} VP</strong><span>${esc(change.sources.map(s=>`${s.source} (${signed(s.delta)})`).join(" · "))}</span><small>${change.before} → ${change.after} VP · excluding cards</small></p>`).join("")}</div>`:"";
}
// Preview compact public deltas; the live game and saved state stay untouched.
let visibleLogEntries=[],activeMapPreview=null,mapPreviewPinned=false;
function mapPreviewChanges(event){
  // Imported/restored positions can reuse IDs for different locations or pieces.
  const checkpoint=(view.events||[]).findLast(e=>e.phase==="checkpoint");
  if(checkpoint&&!(event.revision>checkpoint.revision))return [];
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
  const project=p=>boardMode==="hd2d"?CatanBoard3D.project({...p,z:24},boardCamera(),rect):matrix?{x:matrix.a*p.x+matrix.c*p.y+matrix.e-rect.left,y:matrix.b*p.x+matrix.d*p.y+matrix.f-rect.top}:null;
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
  overlay.innerHTML=`<svg viewBox="0 0 ${rect.width} ${rect.height}">${shapes}</svg>`;overlay.hidden=!shapes;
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
  const log=$("log");if(log.renderedLogHTML!==logHTML){log.innerHTML=logHTML;log.renderedLogHTML=logHTML}
  if(activeMapPreview&&!gameplayEntries(g).some(e=>e.revision===activeMapPreview.revision&&e.summary===activeMapPreview.summary)||activeMapPreview&&!mapPreviewChanges(activeMapPreview).length)clearMapPreview();
  const entryFor=element=>{const article=element.closest?.("[data-log-index]");return article?visibleLogEntries[Number(article.dataset.logIndex)]:null};
  log.onpointerover=e=>{if(e.pointerType==="touch"||mapPreviewPinned)return;const entry=entryFor(e.target);if(entry)showMapPreview(entry)};
  log.onpointerleave=()=>{if(!mapPreviewPinned&&!log.contains(document.activeElement))clearMapPreview()};
  log.previewFocusIn=e=>{const entry=entryFor(e.target);if(entry&&!mapPreviewPinned)showMapPreview(entry)};
  log.previewFocusOut=e=>{if(!mapPreviewPinned&&!log.contains(e.relatedTarget))clearMapPreview()};
  log.onclick=e=>{const entry=entryFor(e.target);if(!entry||!mapPreviewChanges(entry).length)return;showMapPreview(entry,true);if(innerWidth<=1100)setTableSidebar(false)};
  $("logFilter").onchange=playerFilter.onchange=()=>{clearMapPreview();renderGameLog(view.game)};
  $("logScrollHint").hidden=log.scrollHeight<=log.clientHeight+1;
  $("roomActivity").innerHTML=(view.events||[]).filter(e=>!e.summary).slice(-50).reverse().map(e=>`<div class="log-item">${esc(e.message)}</div>`).join("")||'<p class="log-help">No room activity yet.</p>';
}
function statusText(g){
  if(g.winner!=null)return `${view.seats[g.winner]?.name} reached ${g.scenario?.target_score||"the target score"}`;
  if(view.bot_error)return view.bot_error;
  const actors=g.acting_players||[g.current_player];
  if(actors.includes(g.you.id))return g.special_build?.is_special?"Classic special building (Beta) · Build or end the building phase":g.paired_turn?.is_special&&g.phase==="action"?"Special turn · Build, trade with the bank, play cards, or end your turn":(treasureHint(g)||phaseHint(g.phase));
  if(view.bots_paused&&actors.some(x=>view.seats[x]?.bot))return view.is_host?"Bots paused · Resume bots or Step bot to continue":"Bots paused · Waiting for the host to resume";
  if(view.bot_thinking!=null)return `${view.seats[view.bot_thinking]?.name||"JEV"} is choosing a move…`;
  return `Waiting for ${actors.map(x=>view.seats[x]?.name||`Player ${x+1}`).join(", ")}`;
}
function phaseHint(p){if(p==="move_token"&&!(view?.game?.legal_actions||[]).some(a=>a.token==="pirate"))return "Move the robber";return({setup_settlement:"Choose a glowing corner for your settlement",setup_route:"Choose an adjoining road or ship",roll:"Roll, or play a card before rolling",discard:"Choose cards to discard",move_token:"Move the robber or pirate",steal:"Choose whom to steal from",choose_gold:"Choose resources from the gold field",choose_treasure:"Choose your treasure: grain, wool or brick",choose_progress:"Choose a progress-card deck",discard_progress:"Choose a progress card to discard",barbarian_loss:"Choose a city to lose",trade_response:"Review the trade offer",action:"Build, trade, play a card, or end your turn",road_building:"Place your free roads or ships",choose_number_token:"The token supply is empty: move a glowing home-island number to the new island"})[String(p).toLowerCase()]||pretty(p||"Your move")}
function pretty(s){return String(s).toLowerCase().replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase())}
function layoutData(g){let l=g.layout||{},hexes=l.hexes||g.board?.hexes||{},verts=l.vertices||g.board?.vertices||{},edges=l.edges||g.board?.edges||{};
  // Fit the physical rim and harbor signs; cached frame geometry is reused on pan.
  if(l.view_box){const v=l.view_box,f=CatanBoard3D.boardFrame(l)?.bounds,pad=l.ports?.length?40:0,x=Math.min(v.x-pad,f?.x??Infinity),y=Math.min(v.y-pad,f?.y??Infinity),right=Math.max(v.x+v.width+pad,f?f.x+f.width:-Infinity),bottom=Math.max(v.y+v.height+pad,f?f.y+f.height:-Infinity);l={...l,view_box:{x,y,width:right-x,height:bottom-y}}}
  return{l,hexes,verts,edges}}
function point(v){return{x:+(v.x??v[0]??0),y:+(v.y??v[1]??0)}}
function boardCamera(g=view?.game){let {l}=layoutData(g||{}),vb=l.view_box||{x:0,y:0,width:900,height:650};return {vb,zoom,pan,yaw:boardYaw,tilt:boardTilt,quality:boardQuality,interactive:!!(drag?.scene3d&&drag.orbit&&drag.moved)}}
function syncBoardMode(){
  $("boardViewport").dataset.view=boardMode;
  $("boardStage").hidden=boardMode==="hd2d";$("board3d").hidden=boardMode!=="hd2d";
  if(boardMode==="2d")board3D?.suspend();
  $("view2d").setAttribute("aria-pressed",boardMode==="2d");$("viewHD2d").setAttribute("aria-pressed",boardMode==="hd2d");
  $("orbitBoard").hidden=boardMode!=="hd2d";$("orbitBoard").setAttribute("aria-pressed",orbitMode);
  $("boardHint").hidden=boardMode!=="hd2d";$("boardHint").textContent=(orbitMode?"Drag to rotate · Select Rotate again to pan":"Drag to pan · Shift / right-drag to rotate")+" · Double right-click to fit map";
}
function ensureBoard3D(){
  syncBoardMode();
  if(!board3D)board3D=new CatanBoard3D.Board3D($("board3d"),()=>{setBoardMode("2d");toast("HD-2D was interrupted; your game continues in 2D.")});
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
  if(boardMode==="hd2d"&&board3D){board3D.draw(boardCamera(g));updateBotFocus();return vb}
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
  if(boardMode==="hd2d"&&board3D)updateBoardViewport(view?.game);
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
function routeVisual(id,e,piece,verts,legal,layout){
  if(!piece)return "";const a=point(verts[e.a]),b=point(verts[e.b]);
  return `<g class="ship-piece${piece.kind==="SHIP"?"":" road-route"}" data-kind="edge" data-id="${id}" data-route="${id}"><title>${esc(view.seats[piece.owner]?.name||`Player ${piece.owner+1}`)} · ${pretty(piece.kind)}</title>${layout.routes.get(id)?.svg||''}${legal?`<path data-kind="edge" data-id="${id}" class="ship-hit legal" d="M${a.x} ${a.y}L${b.x} ${b.y}" fill="none" stroke="transparent" stroke-width="22"/>`:''}</g>`;
}
function buildingVisual(id,piece,p,track,art){
  const kind=String(piece.kind||"settlement").toLowerCase();
  return `<g data-kind="vertex" data-id="${id}" class="building ${kind}" transform="translate(${p.x} ${p.y})"><title>${esc(view.seats[piece.owner]?.name||`Player ${piece.owner+1}`)} · ${pretty(kind)}${track?` · ${pretty(track)}`:""}</title>${art.svg}<rect class="piece-hit" x="-24" y="-45" width="48" height="59"/></g>`;
}
function knightVisual(id,piece,p){
  const strength=CatanArt.knightStrength(piece.level),state=piece.active?"Active":"Inactive",owner=view.seats[piece.owner]?.name||`Player ${piece.owner+1}`;
  return `<g data-kind="vertex" data-id="${id}" class="knight-piece ${piece.active?"active":"inactive"}" aria-label="${esc(owner)} · ${state} knight · strength ${strength}" transform="translate(${p.x} ${p.y})"><title>${esc(owner)} · ${state} knight · strength ${strength}${piece.active?" · counts toward defense":" · does not defend until activated"}</title><circle class="knight-selection" r="22"/>${CatanArt.boardKnight(colors[piece.owner],piece.active,piece.level)}<rect class="piece-hit" x="-22" y="-25" width="45" height="47"/></g>`;
}
function renderBoardLegend(g){
  let legend=document.querySelector('.map-legend');if(!legend){legend=document.createElement('div');legend.className='map-legend';($("viewLegend")||document.querySelector('.board-panel')).append(legend)}
  const ck=!!g.barbarian;
  const knightIcon=active=>{
    if(boardMode!=="hd2d")return `<svg viewBox="0 0 48 53" aria-hidden="true">${CatanArt.knightBadge('#8298a1',active,2)}</svg>`;
    const art=CatanHDArt.spriteArt(`knight-2-${active?'active':'inactive'}`,'#8298a1');
    if(!art.url)art.url=art.canvas.toDataURL();
    return `<img src="${art.url}" alt="" width="24" height="28">`;
  };
  legend.hidden=!ck;
  legend.innerHTML=`${ck?`<span class="knight-legend"><span>${knightIcon(true)}Active</span><span>${knightIcon(false)}Inactive</span><span class="knight-legend-strength">Number = strength</span></span>`:''}`;
}
// Board-targeting modes (a chosen knight, ship or card waiting for its board target) name the target and offer Cancel.
const progressTargetHints={MERCHANT:"Place the merchant on a glowing tile",BISHOP:"Bishop: choose where to send the robber",MEDICINE:"Medicine: choose a glowing settlement to upgrade",ENGINEER:"Engineer: choose a glowing city for the wall"};
function chaseTokens(g,vertex){return [...new Set(humanActions(g).filter(a=>a.type==="chase_token"&&(vertex==null||a.knight_vertex===vertex)).map(a=>a.token||"robber"))]}
function targetingHint(g){
  if(view.test?.editing||selectedProgressCard==="INVENTOR")return null;
  if(selectedSource){if(selectedType==="chase_token")return `Choose where to send the ${chaseTokens(g,selectedSource).join(" or ")||"robber"}`;return ({move_knight:"Choose where to move this knight",displace_knight:"Choose the knight to displace",move_ship:"Choose where to move this ship"})[selectedType]||"Now choose the glowing destination"}
  if(selectedActionTrack)return `${pretty(selectedActionTrack)}: choose a highlighted city`;
  if(selectedProgressCard)return progressTargetHints[selectedProgressCard]||`${pretty(selectedProgressCard)}: choose a highlighted place`;
  return null;
}
function cancelTargeting(){selectedType=null;selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;if(view?.game)renderGame()}
function renderTargetCancel(g){
  const status=$("status"),on=!!targetingHint(g);status.classList.toggle("targeting",on);
  if(!on||typeof status.append!=="function"||typeof document.createElement!=="function")return;
  const button=document.createElement("button");button.type="button";button.className="status-cancel";button.textContent="Cancel";button.onclick=e=>{e.stopPropagation();cancelTargeting()};status.append(button);
}
function updateHexTargets(){
  // HD-2D draws hex choices as thin lines in the scene; this overlay dims the other land tiles and outlines
  // each choice, like the 2D board does.
  const viewport=$("boardViewport");if(!viewport||typeof document.createElement!=="function")return;
  let layer=$("hexTargets");if(!layer){layer=document.createElement("div");layer.id="hexTargets";layer.className="hex-targets";layer.setAttribute("aria-hidden","true");viewport.append(layer)}
  const g=view?.game,l=g?.layout,{legalH}=g&&l&&boardMode==="hd2d"&&board3D&&!view.test?.editing?boardTargets(g):{legalH:new Set()};
  if(!legalH.size){layer.hidden=true;layer.innerHTML="";return}
  const rect=viewport.getBoundingClientRect(),camera=boardCamera(g),sea=h=>(h.terrain||"sea").toLowerCase()==="sea";
  const points=h=>CatanBoard3D.polygonPoints(h,l).map(v=>CatanBoard3D.project({...v,z:sea(h)?0:8},camera,rect)).map(p=>`${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  let dim="",glow="";
  for(const [id,h] of Object.entries(l.hexes||{})){if(legalH.has(id))glow+=`<polygon class="hex-target${id===selectedInventorHex||id===selectedSource?" picked":""}" points="${points(h)}"/>`;else if(!sea(h))dim+=`<polygon class="hex-dim" points="${points(h)}"/>`}
  layer.innerHTML=`<svg viewBox="0 0 ${rect.width} ${rect.height}">${dim}${glow}</svg>`;layer.hidden=false;
}
function boardTargets(g){
  let {hexes,verts,edges}=layoutData(g);
  let actions=humanActions(g).filter(a=>(!selectedType||a.type===selectedType)&&(!selectedProgressCard||a.card===selectedProgressCard)&&(!selectedActionTrack||a.track===selectedActionTrack)),legalV=new Set(),legalE=new Set(),legalH=new Set();
  actions.forEach(a=>{if(a.type==="move_number_token"){if(selectedSource){if(a.hex===selectedSource)legalH.add(a.destination_hex);legalH.add(selectedSource)}else legalH.add(a.hex);return}if(a.card==="INVENTOR"&&selectedInventorHex){if(a.hex_a===selectedInventorHex)legalH.add(a.hex_b);if(a.hex_b===selectedInventorHex)legalH.add(a.hex_a);legalH.add(selectedInventorHex);return}if(a.type==="move_ship"){if(selectedSource){if(a.from_edge===selectedSource)legalE.add(a.to_edge);legalE.add(selectedSource)}else legalE.add(a.from_edge);return}if(["move_knight","displace_knight"].includes(a.type)){if(selectedSource){if(a.from_vertex===selectedSource)legalV.add(a.to_vertex);legalV.add(selectedSource)}else legalV.add(a.from_vertex);return}if(a.type==="chase_token"){if(selectedSource){if(a.knight_vertex===selectedSource)legalH.add(a.hex);legalV.add(selectedSource)}else legalV.add(a.knight_vertex);return}if(a.vertex)legalV.add(a.vertex);if(a.to_vertex)legalV.add(a.to_vertex);for(let vertex of a.vertices||[])legalV.add(vertex);if(a.hex)legalH.add(a.hex);if(a.hex_a)legalH.add(a.hex_a);if(a.hex_b)legalH.add(a.hex_b);if(a.destination_hex)legalH.add(a.destination_hex);if(a.edge)legalE.add(a.edge);if(a.to_edge)legalE.add(a.to_edge)});
  if(view.test?.editing && view.is_host){
    if(["ROAD","SHIP","remove_route"].includes(editTool))Object.keys(edges).forEach(id=>legalE.add(id));
    if(["SETTLEMENT","CITY","remove_building","BASIC","STRONG","MIGHTY","remove_knight","WALL","remove_wall"].includes(editTool))Object.keys(verts).forEach(id=>legalV.add(id));
    if(["robber","pirate"].includes(editTool))Object.keys(hexes).forEach(id=>legalH.add(id));
  }
  return {legalV,legalE,legalH};
}
function renderBoard(g){
  renderBoardLegend(g);
  let {l,hexes,verts,edges}=layoutData(g),svg=$("board"),vb=updateBoardViewport(g),surface=CatanBoard3D.boardSurface(g.layout||l);
  let {legalV,legalE,legalH}=boardTargets(g);
  if(boardMode==="hd2d"){try{ensureBoard3D();board3D.setGame(g,{legalV,legalE,legalH},colors,selectedSource);updateBoardViewport(g);return}catch(error){boardMode="2d";syncBoardMode();toast("HD-2D is unavailable; showing the 2D board.");console.warn(error)}}
  const swap=inventorSwap(g),inventorMode=selectedProgressCard==="INVENTOR"&&!view.test?.editing,dimHexes=!view.test?.editing&&legalH.size>0&&Object.entries(hexes).some(([id,h])=>(h.terrain||"sea").toLowerCase()!=="sea"&&!legalH.has(id));
  if(inventorShowsPreview(swap))hexes={...hexes,[swap.a]:{...hexes[swap.a],number:swap.nb},[swap.b]:{...hexes[swap.b],number:swap.na}};
  const normalLayout=CatanArt.boardLayout(g,colors);
  let parts=[`<defs><filter id="pieceShadow"><feDropShadow dx="0" dy="2" stdDeviation="1.5" flood-opacity=".38"/></filter><filter id="hexInset"><feDropShadow dx="0" dy="2" stdDeviation="1" flood-color="#174752" flood-opacity=".28"/></filter></defs>`];
  parts.push(CatanBoard3D.boardFrame(g.layout||l)?.svg||'');
  for(let [id,h] of Object.entries(hexes)){let c=point(h),terrain=(h.terrain||"sea").toLowerCase(),pts=(h.points||(h.vertices||[]).map(x=>point(verts[x])));if(!pts.length)pts=Array.from({length:6},(_,i)=>({x:c.x+52*Math.cos(Math.PI/3*i),y:c.y+52*Math.sin(Math.PI/3*i)}));parts.push(`<g class="hex-tile"><polygon data-kind="hex" data-id="${id}" class="hex ${terrain} ${legalH.has(id)?"legal":""}" points="${pts.map(p=>`${p.x},${p.y}`).join(" ")}"/>${terrain==="hidden"?terrainArt(terrain,c):CatanArt.boardTerrain(h,normalLayout).svg}${dimHexes&&terrain!=="sea"&&!legalH.has(id)?`<polygon class="inventor-dim" points="${pts.map(p=>`${p.x},${p.y}`).join(" ")}"/>`:""}</g>`);if(h.number){let hot=h.number===6||h.number===8,pick=inventorMode&&terrain!=="sea"?(legalH.has(id)?" choice":" locked"):"";parts.push(`<g class="number-token ${hot?"hot":""}${pick}" transform="translate(${g.robber_hex===id?-12:0} 0)"><circle class="number" cx="${c.x}" cy="${c.y}" r="16"/><text class="number-text" x="${c.x}" y="${c.y-2}">${h.number}</text><text class="number-pips" x="${c.x}" y="${c.y+10}">${probabilityPips(h.number)}</text></g>`)}else{const marker=numberMarker(id,g);if(marker)parts.push(`<g class="number-token ${marker.kind}"><title>${marker.title}</title><circle class="number" cx="${c.x}" cy="${c.y}" r="16"/><text class="number-text" x="${c.x}" y="${c.y+4}">${marker.text}</text></g>`)}}
  // Hex choices: outline every eligible tile above the terrain art (the .hex stroke sits underneath it).
  if(legalH.size&&!view.test?.editing)parts.push(`<g class="hex-choices" pointer-events="none">${[...legalH].map(id=>{const h=hexes[id];if(!h)return "";const pts=h.points||(h.vertices||[]).map(x=>point(verts[x]));return pts.length?`<polygon class="hex-choice${id===selectedInventorHex||id===selectedSource?" picked":""}" points="${pts.map(p=>`${p.x},${p.y}`).join(" ")}"/>`:""}).join("")}</g>`);
  parts.push(surface.svg);
  let short={BRICK:"Brick",LUMBER:"Lumber",WOOL:"Wool",GRAIN:"Grain",ORE:"Ore"},cx=vb.x+vb.width/2,cy=vb.y+vb.height/2;
  for(let port of l.ports||[]){
    let a=point(verts[port.vertices[0]]),b=point(verts[port.vertices[1]]),mx=(a.x+b.x)/2,my=(a.y+b.y)/2;
    let land=Object.values(hexes).find(h=>(h.terrain||"sea").toLowerCase()!=="sea"&&h.vertices?.includes(port.vertices[0])&&h.vertices?.includes(port.vertices[1])),lx=land?.x??cx,ly=land?.y??cy,len=Math.hypot(mx-lx,my-ly)||1,dx=(mx-lx)/len,dy=(my-ly)/len,x=mx+dx*35,y=my+dy*35;
    let resource=String(port.resource).toUpperCase(),name=short[resource]||"Any resource";
    // Separate piers point to the two eligible vertices, leaving their hit targets clear.
    let access=port.vertices.map((vertex,i)=>{let v=i?b:a,distance=Math.hypot(x-v.x,y-v.y)||1,sx=v.x+(x-v.x)/distance*10,sy=v.y+(y-v.y)/distance*10,path=`M${sx} ${sy}L${x} ${y}`;return `<g class="harbor-branch" data-port-vertex="${esc(vertex)}"><path d="${path}" fill="none" stroke="#fff1cc" stroke-width="12" stroke-linecap="round"/><path d="${path}" fill="none" stroke="#35434a" stroke-width="9" stroke-linecap="round"/><path d="${path}" fill="none" stroke="#bb9463" stroke-width="6"/><path d="${path}" fill="none" stroke="#f1d19b" stroke-width="6" stroke-dasharray="1 5"/><path d="M${sx-dy*4} ${sy+dx*4}L${sx+dy*4} ${sy-dx*4}" fill="none" stroke="#f9dfae" stroke-width="2"/></g>`}).join('');
    parts.push(`<g class="port harbor"><title>${name} harbor · trade ${port.ratio} for 1. Either of the two connected coastal corners grants access.</title>${access}<g transform="translate(${x} ${y}) scale(.85)">${CatanArt.harbor(resource,port.ratio)}</g></g>`);
  }
  parts.push(treasureChestMarkers(g,verts));
  for(let [id,e] of Object.entries(edges)){let a=point(verts[e.a]||e.a),b=point(verts[e.b]||e.b),piece=g.routes?.[id];parts.push(`<line data-kind="edge" data-id="${id}" class="edge ${legalE.has(id)?"legal":""} ${piece?"occupied":""} ${id===selectedSource?"source-edge":""}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>${routeVisual(id,e,piece,verts,legalE.has(id),normalLayout)}`)}
  let walls=new Set(Array.isArray(g.walls)?g.walls:Object.keys(g.walls||{})),knights=g.knights||{},metropolis=g.metropolis_tracks||{};
  for(let [id,v] of Object.entries(verts)){let p=point(v),b=g.buildings?.[id],knight=knights[id],legal=legalV.has(id),source=id===selectedSource;if(b)parts.push(buildingVisual(id,b,p,metropolis[id],normalLayout.buildings.get(id)).replace('class="building','class="building '+(legal?'legal ':' ')+(source?'source-vertex ':' ')));else if(knight)parts.push(knightVisual(id,knight,p).replace('class="knight-piece','class="knight-piece '+(legal?'legal ':' ')+(source?'source-vertex ':' ')));else parts.push(`<circle data-kind="vertex" data-id="${id}" class="vertex ${legal?"legal":""} ${source?"source-vertex":""} ${surface.landVertices.has(id)?"":"sea-vertex"}" cx="${p.x}" cy="${p.y}" r="${legal?8:1.7}"/>`)}
  // Draw blockers after routes/buildings so a sail cannot hide them. These
  // decorations never intercept placement clicks on the underlying board.
  for(const [id,kind] of [[g.robber_hex,"robber"],[g.pirate_hex,"pirate"]]){
    const h=hexes[id];if(!h)continue;const c=point(h),x=c.x+(kind==="robber"?20:0),y=c.y+8;
    parts.push(`<g class="blocker-marker"><title>${kind==="robber"?"Robber — production blocked":"Pirate — adjacent ships blocked"}</title><ellipse cx="${x}" cy="${y}" rx="14" ry="9" fill="#fff4d5" stroke="#a54735" stroke-width="2.5"/><g transform="translate(${x} ${y}) scale(.72)">${CatanArt.paths(CatanArt.model(kind))}</g><g transform="translate(${c.x} ${c.y+27})"><rect x="-23" y="-7" width="46" height="14" rx="5"/><text text-anchor="middle" dominant-baseline="central">${kind.toUpperCase()}</text></g></g>`);
  }
  svg.innerHTML=parts.join("");svg.querySelectorAll(".legal").forEach(el=>el.onclick=e=>{e.stopPropagation();target(el.dataset.kind,el.dataset.id,g)});
}
// The Treasure Islands: a face-down chest on each intersection whose treasure is still there (type hidden).
function treasureChestMarkers(g,verts){const chests=g?.treasure_islands?.chests||[];return chests.filter(id=>verts[id]).map(id=>{const v=verts[id],x=Number(v.x),y=Number(v.y);return `<g class="treasure-chest" data-chest="${id}" pointer-events="none" transform="translate(${x} ${y})"><title>Treasure chest · build a road or ship to this corner to take it</title><rect x="-9" y="-5" width="18" height="11" rx="2" fill="#9a6430" stroke="#4a2c12" stroke-width="1.6"/><path d="M-9 -4Q0 -13 9 -4" fill="#b57a3c" stroke="#4a2c12" stroke-width="1.6"/><rect x="-2" y="-3" width="4" height="5" fill="#f2c94c"/></g>`}).join("")}
// The Treasure Islands: what the acting player's current treasure grants (null when none is resolving).
function treasureHint(g){const t=g?.treasure_islands?.resolving;if(!t)return null;return `Treasure · ${t.label}${t.kind==="free_routes"?" · place them for free":t.kind==="grain_wool_brick"?" · choose one":""}`}
// Greater Catan: land still awaiting a number token, and home tiles whose token moved away.
function numberMarker(id,g){const state=g?.greater_catan;if(!state)return null;if((state.unnumbered_new_hexes||[]).includes(id))return {kind:"awaiting-number",text:"?",title:"New island: a number token is placed when a road or ship first reaches this tile"};if((state.depleted_home_hexes||[]).includes(id))return {kind:"depleted-number",text:"",title:"Depleted: this tile's number token moved to a new island"};return null}
function selectInventorTile(id,g){
  const actions=(g.legal_actions||[]).filter(a=>a.type==="play_progress"&&a.card==="INVENTOR");
  if(!selectedInventorHex){if(!actions.some(a=>a.hex_a===id||a.hex_b===id))return;selectedInventorHex=id;selectedInventorSecond=null;renderGame();return}
  if(id===selectedInventorHex){selectedInventorHex=null;selectedInventorSecond=null;renderGame();return}
  if(id===selectedInventorSecond){selectedInventorSecond=null;renderGame();return}
  const action=actions.find(a=>(a.hex_a===selectedInventorHex&&a.hex_b===id)||(a.hex_b===selectedInventorHex&&a.hex_a===id));
  if(!action)return toast("Choose a highlighted second tile");
  selectedInventorSecond=id;renderGame();
}
// Inventor: the two chosen tiles with their numbers swapped, for the on-board preview.
// The 2D board shows the swap as a labelled PREVIEW; "Show original" flips back for this pair only.
let inventorOriginalKey=null;
function inventorShowsPreview(s){return !!s&&boardMode!=="hd2d"&&inventorOriginalKey!==`${s.a}|${s.b}`}
function inventorSwap(g){
  if(selectedProgressCard!=="INVENTOR"||!selectedInventorHex||!selectedInventorSecond)return null;
  const hexes=g?.layout?.hexes||{},a=selectedInventorHex,b=selectedInventorSecond;
  if(!hexes[a]?.number||!hexes[b]?.number)return null;
  return {a,b,na:hexes[a].number,nb:hexes[b].number};
}
function inventorAction(g){const s=inventorSwap(g);return s&&(g.legal_actions||[]).find(x=>x.type==="play_progress"&&x.card==="INVENTOR"&&((x.hex_a===s.a&&x.hex_b===s.b)||(x.hex_a===s.b&&x.hex_b===s.a)))}
// Pips each seat gains or loses from the swap (settlement 1×, city or metropolis 2×).
function inventorPipChanges(g,s){
  const pips=n=>Math.max(0,6-Math.abs(7-n)),change={},hexes=g.layout.hexes;
  for(const [id,delta] of [[s.a,pips(s.nb)-pips(s.na)],[s.b,pips(s.na)-pips(s.nb)]])
    for(const v of hexes[id].vertices||[]){const b=g.buildings?.[v];if(!b)continue;change[b.owner]=(change[b.owner]||0)+delta*(b.kind==="SETTLEMENT"?1:2)}
  return Object.entries(change).filter(([,n])=>n).map(([p,n])=>({player:+p,n}));
}
function renderInventorPanel(g){
  const panel=$("inventorPanel");if(!panel)return;
  const on=selectedProgressCard==="INVENTOR"&&!view.test?.editing&&(g.legal_actions||[]).some(a=>a.card==="INVENTOR");
  panel.hidden=!on;if(!on){panel.innerHTML="";return}
  const hexes=g.layout.hexes,s=inventorSwap(g),name=id=>pretty(hexes[id].terrain),token=n=>`<span class="swap-token${n===6||n===8?" hot":""}">${n}</span>`;
  let body;
  if(s){
    const who=p=>p===g.you?.id?"You":view.seats[p]?.name||`Player ${p+1}`;
    const changes=inventorPipChanges(g,s).sort((x,y)=>(y.player===g.you?.id)-(x.player===g.you?.id));
    body=`<div class="inventor-swap"><span><b>1</b>${esc(name(s.a))} ${token(s.na)}→${token(s.nb)}</span><span><b>2</b>${esc(name(s.b))} ${token(s.nb)}→${token(s.na)}</span></div>
      <p class="inventor-effect">${changes.length?changes.map(c=>`<span class="${c.n>0?"gain":"loss"}" style="--seat-color:${colors[c.player]}">${esc(who(c.player))} ${c.n>0?"+":"−"}${Math.abs(c.n)} pip${Math.abs(c.n)===1?"":"s"}</span>`).join(""):"No settlement or city touches these tiles."}</p>
      <p class="inventor-mode">${inventorShowsPreview(s)?"Board shows the swap as a <strong>preview</strong>: nothing changes until you tap Swap tokens.":"Board shows the <strong>original</strong> numbers."}</p>
      <div class="inventor-actions">${boardMode!=="hd2d"?`<button id="inventorToggle">${inventorShowsPreview(s)?"Show original":"Show swap"}</button>`:""}<button id="inventorReset">Pick again</button><button id="inventorConfirm" class="primary">Swap tokens</button></div>`;
  }else body=`<div class="inventor-row"><p class="inventor-step">${selectedInventorHex?`<b>1</b> ${token(hexes[selectedInventorHex].number)} ${esc(name(selectedInventorHex))} · now tap the tile to swap with`:"Tap two glowing numbers to swap them (2, 6, 8, 12 are locked)"}</p><button id="inventorCancel">Keep the card</button></div>`;
  panel.classList?.add("compact");
  panel.innerHTML=`<strong class="inventor-title">Inventor</strong>${s?`<div class="inventor-row inventor-review">${body}</div>`:body}`;
  const cancel=()=>{selectedType=null;selectedProgressCard=null;selectedInventorHex=null;selectedInventorSecond=null;renderGame()};
  $("inventorCancel")&&($("inventorCancel").onclick=cancel);
  $("inventorToggle")&&($("inventorToggle").onclick=()=>{const k=`${s.a}|${s.b}`;inventorOriginalKey=inventorOriginalKey===k?null:k;renderGame()});
  $("inventorReset")&&($("inventorReset").onclick=()=>{selectedInventorHex=null;selectedInventorSecond=null;renderGame()});
  if($("inventorConfirm")){const expected={room,token,revision:view.revision,seat:view.seat};$("inventorConfirm").onclick=()=>{const a=inventorAction(view.game);if(!a||room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat){cancel();return toast("Game changed — choose the action again")}submit(a)}}
}
function selectNumberTokenTile(id,g){
  const actions=humanActions(g).filter(a=>a.type==="move_number_token");
  const move=actions.find(a=>a.hex===selectedSource&&a.destination_hex===id);
  if(move)return confirmAction(move);
  const sources=actions.filter(a=>a.hex===id);
  if(!sources.length)return toast(selectedSource?"Choose a glowing destination tile":"Choose a glowing home-island number");
  if(sources.length===1)return confirmAction(sources[0]);
  selectedType="move_number_token";selectedSource=id;renderGame();
  toast(`Number ${sources[0].number} selected — choose its glowing destination tile`);
}
function target(kind,id,g){if(selectedProgressCard==="INVENTOR"&&kind==="hex"&&!view.test?.editing)return selectInventorTile(id,g);if(view.test?.editing && view.is_host)return testCommand("patch",{kind:editTool,target:id,player:view.test.player});if(g.phase==="choose_number_token"&&kind==="hex")return selectNumberTokenTile(id,g);let legal=humanActions(g).filter(a=>(!selectedProgressCard||a.card===selectedProgressCard)&&(!selectedActionTrack||a.track===selectedActionTrack)),moves=legal.filter(a=>a.type==="move_ship");if(kind==="edge"&&!selectedType&&moves.some(a=>a.from_edge===id)){selectedType="move_ship";selectedSource=id;renderGame();return toast("Ship selected — choose a glowing coastal or sea edge")}if(selectedType==="move_ship"&&kind==="edge"){if(!selectedSource){if(moves.some(a=>a.from_edge===id)){selectedSource=id;renderGame();return toast("Ship selected — choose a glowing coastal or sea edge")}return}let action=moves.find(a=>a.from_edge===selectedSource&&a.to_edge===id);if(action)return confirmAction(action);return toast("Choose a glowing destination")}if(["move_knight","displace_knight"].includes(selectedType)&&kind==="vertex"){let choices=legal.filter(a=>a.type===selectedType);if(!selectedSource&&choices.some(a=>a.from_vertex===id)){selectedSource=id;renderGame();return}let action=choices.find(a=>a.from_vertex===selectedSource&&a.to_vertex===id);if(action)return confirmAction(action)}if(selectedType==="chase_token"){let choices=legal.filter(a=>a.type==="chase_token");if(kind==="vertex"&&!selectedSource&&choices.some(a=>a.knight_vertex===id)){selectedSource=id;renderGame();return}if(kind==="hex"){let action=choices.find(a=>a.knight_vertex===selectedSource&&a.hex===id);if(action)return confirmAction(action);if(selectedSource)return toast("Choose a glowing tile")}}if(kind==="vertex"&&KNIGHT_TARGET_TYPES.includes(selectedType)&&selectedSource){if(id===selectedSource)return cancelTargeting();const here=knightActionsAt(g,id);if(here.length){cancelTargeting();return knightMenu(id,here)}}if(kind==="vertex"&&!selectedType&&!selectedProgressCard&&!selectedActionTrack){const here=knightActionsAt(g,id);if(here.length)return knightMenu(id,here)}let keys=kind==="hex"?["hex","hex_a","hex_b","destination_hex"]:kind==="vertex"?["vertex","vertices","from_vertex","to_vertex","knight_vertex"]:["edge","to_edge","from_edge"],actions=legal.filter(a=>(!selectedType||a.type===selectedType)&&(!selectedSource||a.from_vertex===selectedSource||a.knight_vertex===selectedSource)&&keys.some(k=>Array.isArray(a[k])?a[k].includes(id):a[k]===id));choose(actions)}
function smithChoiceAvailable(a,g){
  const own=Object.values(g.knights||{}).filter(k=>k.owner===g.you?.id),counts={BASIC:0,STRONG:0,MIGHTY:0},next={BASIC:"STRONG",STRONG:"MIGHTY"};
  for(const k of own)counts[k.level]++;
  if(!Array.isArray(a.vertices)||!a.vertices.length||a.vertices.length>2||new Set(a.vertices).size!==a.vertices.length)return false;
  for(const v of a.vertices){const k=g.knights?.[v];if(!k||k.owner!==g.you?.id||!next[k.level]||(k.level==="STRONG"&&(g.you?.improvements?.POLITICS||0)<3))return false;counts[k.level]--;counts[next[k.level]]++}
  return Object.values(counts).every(n=>n<=2);
}
// Clicking your knight offers one short choice per kind of knight action; moves and chases then target the board.
const KNIGHT_KINDS=["activate_knight","promote_knight","move_knight","displace_knight","chase_token"],KNIGHT_TARGET_TYPES=["move_knight","displace_knight","chase_token"];
function knightActionsAt(g,vertex){return humanActions(g).filter(a=>KNIGHT_KINDS.includes(a.type)&&(a.type==="chase_token"?a.knight_vertex:a.type.endsWith("_knight")&&a.from_vertex?a.from_vertex:a.vertex)===vertex)}
function knightKindLabel(type,g,vertex){return type==="chase_token"?`Chase away the ${chaseTokens(g,vertex).join(" or ")}`:({activate_knight:"Activate",promote_knight:"Promote",move_knight:"Move knight",displace_knight:"Displace a knight"})[type]}
function knightMenu(vertex,actions){
  const g=view.game,kinds=KNIGHT_KINDS.filter(t=>actions.some(a=>a.type===t));
  const pick=type=>{const group=actions.filter(a=>a.type===type);if(group.length===1&&!KNIGHT_TARGET_TYPES.includes(type))return submit(group[0]);selectedType=type;selectedSource=vertex;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;renderGame()};
  if(kinds.length===1&&KNIGHT_TARGET_TYPES.includes(kinds[0]))return pick(kinds[0]);
  if(kinds.length===1)return confirmAction(actions[0]);
  openDialog("Knight",kinds.map(type=>{const a=actions.find(a=>a.type===type),cost=actionCost(a);return `<button type="button" data-knight-kind="${type}">${actionChoiceArt(a)}<strong>${esc(knightKindLabel(type,g,vertex))}</strong>${cost?`<small>${esc(cost.replace(/^Cost: /,""))}</small>`:""}</button>`}).join(""));
  $("dialogBody").className="choice-grid knight-kinds";
  const fresh=pickerGuard();
  $("dialogBody").querySelectorAll("[data-knight-kind]").forEach(b=>b.onclick=()=>{if(!fresh()){closeDialog();return toast("Game changed — choose again")}closeDialog();pick(b.dataset.knightKind)});
}
function humanActions(g){return(g.legal_actions||[]).filter(a=>a.card!=="SMITH"||smithChoiceAvailable(a,g))}
function smithUnavailableReason(g){
  const knights=Object.values(g.knights||{}).filter(k=>k.owner===g.you?.id),count=level=>knights.filter(k=>k.level===level).length,notes=[];
  if(!knights.length)return "Recruit a knight before playing Smith.";
  if(knights.every(k=>k.level==="MIGHTY"))return "Your knights are already at maximum strength.";
  if(count("BASIC")&&count("STRONG")>=2)notes.push("Both strength-2 knight pieces are already on the board.");
  if(count("STRONG")&&(g.you?.improvements?.POLITICS||0)<3)notes.push("Politics level 3 (Fortress) is required to promote strength-2 knights.");
  if(count("STRONG")&&count("MIGHTY")>=2)notes.push("Both strength-3 knight pieces are already on the board.");
  return (notes.length?notes.join(" "):"No eligible knights right now. A knight can only be promoted once per turn.")+" Smith stays in your hand.";
}
const actionCosts={build_settlement:{BRICK:1,LUMBER:1,WOOL:1,GRAIN:1},build_city:{GRAIN:2,ORE:3},buy_development:{WOOL:1,GRAIN:1,ORE:1},build_knight:{WOOL:1,ORE:1},activate_knight:{GRAIN:1},promote_knight:{WOOL:1,ORE:1},build_wall:{BRICK:2}};
function actionButtonContent(type,label=typeLabel(type)){
  const cost=actionCosts[type];
  return `<span class="action-name">${esc(label)}</span>${cost?`<span class="action-cost" aria-label="Cost: ${Object.entries(cost).map(([r,n])=>`${n} ${pretty(r)}`).join(', ')}">${Object.entries(cost).map(([r,n])=>`<span title="${n} ${pretty(r)}"><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]}</svg>${n>1?`<b>${n}</b>`:''}</span>`).join('')}</span>`:''}`;
}
// During your own roll/action phase the regular actions keep fixed slots, so
// a button never turns into a different action under the pointer. Actions
// that are not legal right now stay in place, dimmed, and explain why.
function stableTrayActive(g){const me=g.you?.id;return me!=null&&["roll","action"].includes(g.phase)&&(g.acting_players||[g.current_player]).includes(me)}
function trayGroups(g){
  const ex=g.expansions||view?.expansions||[],ck=ex.includes("cities_knights")||g.barbarian!=null,sea=ex.includes("seafarers");
  // One turn slot (Roll dice, then End turn) and one Trade slot keep the tray short; positions never move.
  return [["turn","Turn",[g.phase==="roll"?"roll":"end_turn"]],["build","Build",["build_route",...(sea?["move_ship"]:[]),"build_settlement","build_city",...(ck?["build_wall"]:[])]],
    ...(ck?[["knights","Knights",["build_knight","activate_knight","promote_knight"]],["cards","Improve",["improve_city"]]]:[["cards","Cards",["buy_development"]]]),["trade","Trade",["trade"]]];
}
function traySlotLabel(t,g){
  if(t==="roll"||t==="end_turn")return typeLabel(t);
  const sea=(g.expansions||view?.expansions||[]).includes("seafarers");
  return ({trade:"Trade",commercial_harbor_offer:"Harbor offer",build_route:sea?"Road / ship":"Road",move_ship:"Move ship",build_settlement:"Settlement",build_city:"City",buy_development:"Buy card",play_development:"Play card",build_knight:"Knight",activate_knight:"Activate",promote_knight:"Promote",build_wall:"Wall",improve_city:"Improve",play_progress:"Progress",maritime_trade:"Bank trade",propose_trade:"Offer trade"})[t]||typeLabel(t);
}
function trayUnavailableReason(t,g){
  const special=!!(g.special_build?.is_special||g.paired_turn?.is_special),you=g.you||{},have={...(you.resources||{}),...(you.commodities||{})};
  if(t==="roll")return special?"There is no dice roll on a special turn.":"You already rolled this turn.";
  if(g.phase==="roll"&&!["play_development","play_progress"].includes(t))return "Roll the dice first.";
  if(t==="end_turn")return "Finish the current choice first.";
  if(t==="trade")return `${trayUnavailableReason("maritime_trade",g)} ${trayUnavailableReason("propose_trade",g)}`;
  if(t==="propose_trade"){if((g.options||view?.options)?.domestic_trade===false)return "Player trades are off in this game.";if(special)return "Only bank and harbor trades are allowed on a special turn.";if(!Object.values(you.resources||{}).some(n=>n>0))return "You have no cards to offer.";}
  const missing=Object.entries(actionCosts[t]||{}).filter(([r,n])=>(have[r]||0)<n).map(([r,n])=>`${n-(have[r]||0)} ${pretty(r)}`);
  if(missing.length)return `Needs ${missing.join(", ")} more.`;
  return ({build_route:"No open place for a road or ship, or no pieces left.",move_ship:"No ship can move right now. Ships at the open end of a line can move once per turn.",build_settlement:"No open corner on your roads or ships, or no settlements left.",build_city:"No settlement to upgrade, or no cities left.",buy_development:"The development deck is empty.",play_development:"No card you can play now. Cards bought this turn wait, and only one card per turn.",build_knight:"No open place next to your roads, or no knights left.",activate_knight:"No inactive knight to activate.",promote_knight:"No knight you can promote now.",build_wall:"No city without a wall, or no walls left.",improve_city:"You need a city and enough commodities for the next level.",play_progress:"No progress card you can play now.",maritime_trade:"Not enough matching cards for a bank or harbor trade.",propose_trade:"No player trade is possible right now."})[t]||"Not available right now.";
}
function renderActions(g){if(g.winner!=null&&!view.test?.editing){$("actionTray").innerHTML='<button id="showGameSummary" class="primary">View game results</button>';$("showGameSummary").onclick=()=>showGameSummary(view.game);return}if(g.phase==="trade_response"&&g.pending_trade&&!view.test?.editing){const tray=$("actionTray");tray.dataset.layout="";tray.innerHTML="";return}let actions=humanActions(g),types=[...new Set(actions.map(a=>a.type))],tray=$("actionTray"),reasons={};
  if(stableTrayActive(g)){
    // The Trade slot covers bank/harbor and player trades (the dialog has tabs for both).
    if(types.some(t=>t==="maritime_trade"||t==="propose_trade"))types.push("trade");
    const groups=trayGroups(g),slotted=new Set([...groups.flatMap(group=>group[2]),"maritime_trade","propose_trade","roll","end_turn","play_progress","play_development"]),extra=types.filter(t=>!slotted.has(t));
    tray.dataset.layout="stable";
    const slotButton=t=>{const ok=types.includes(t),full=typeLabel(t);if(!ok)reasons[t]=trayUnavailableReason(t,g);return `<button class="${[selectedType===t?"selected":"",ok?"":"unavailable"].filter(Boolean).join(" ")}" data-type="${t}" title="${esc(ok?full:`${full} · ${reasons[t]}`)}"${ok?"":' aria-disabled="true"'}>${actionButtonContent(t,traySlotLabel(t,g))}</button>`};
    // Groups with several actions collapse into one menu button; the menu lists every action with its cost.
    const menuItem=t=>{const ok=types.includes(t);if(!ok)reasons[t]=trayUnavailableReason(t,g);return `<button class="tray-menu-item ${selectedType===t?"selected":""} ${ok?"":"unavailable"}" data-type="${t}"${ok?"":' aria-disabled="true"'}><span class="tray-menu-label">${actionButtonContent(t,traySlotLabel(t,g))}</span>${ok?"":`<small>${esc(reasons[t])}</small>`}</button>`};
    if(trayMenu&&!groups.some(([key,,slots])=>key===trayMenu&&slots.length>1))trayMenu=null;
    tray.innerHTML=[...groups,...(extra.length?[["more","More",extra]]:[])].map(([key,label,slots])=>{
      if(slots.length<2)return `<div class="action-group action-group-${key}" role="group" aria-label="${label}">${slots.map(slotButton).join("")}</div>`;
      const live=slots.filter(t=>types.includes(t)),picked=slots.find(t=>t===selectedType),open=trayMenu===key;
      return `<div class="action-group action-group-${key} tray-menu-group" role="group" aria-label="${label}"><button class="tray-menu-toggle ${live.length?"":"unavailable"} ${picked?"selected":""}" data-menu="${key}" aria-haspopup="true" aria-expanded="${open}" title="${esc(live.length?`${label}: ${live.map(t=>traySlotLabel(t,g)).join(", ")}`:`${label}: nothing available right now`)}"><span>${esc(label)}</span>${live.length?`<i class="tray-count">${live.length}</i>`:""}<span class="tray-caret" aria-hidden="true">▾</span></button>${open?`<div class="tray-menu" role="menu" aria-label="${label}">${slots.map(menuItem).join("")}</div>`:""}</div>`}).join("");
  }else{tray.dataset.layout="";tray.innerHTML=types.map(t=>`<button class="${selectedType===t?"selected":""}" data-type="${t}">${actionButtonContent(t)}</button>`).join("")}
  fitTrayMenu();
  tray.querySelectorAll("[data-menu]").forEach(b=>b.onclick=e=>{e.stopPropagation();trayMenu=trayMenu===b.dataset.menu?null:b.dataset.menu;renderActions(view.game);tray.querySelector(".tray-menu-item:not(.unavailable)")?.focus()});
  tray.querySelectorAll("button[data-type]").forEach(b=>b.onclick=()=>{let t=b.dataset.type;if(reasons[t])return toast(reasons[t]);trayMenu=null;if(t==="trade"){const bank=actions.filter(a=>a.type==="maritime_trade"),offer=actions.find(a=>a.type==="propose_trade");selectedType=selectedSource=selectedProgressCard=selectedActionTrack=selectedInventorHex=selectedInventorSecond=null;renderGame();return bank.length?bankTradeDialog(bank,g):parameterize("propose_trade",offer,g)}let group=actions.filter(a=>a.type===t),targeted=group.filter(hasTarget),untargeted=group.filter(a=>!hasTarget(a));selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;selectedType=t;renderGame();if(t==="improve_city")return chooseImprovement(group);if(t==="play_progress")return chooseProgressCards(group);if(t==="play_development")return chooseDevelopmentCards(group);if(t==="maritime_trade")return bankTradeDialog(group,g);if(t==="commercial_harbor_offer")return harborDialog(group,g);if(["discard","choose_gold","propose_trade"].includes(t))return parameterize(t,group[0],g);if(t==="progress_choice"&&group.length===1&&group[0].count!=null)return parameterizeProgressChoice(group[0],g);if(t==="progress_choice"&&group.length&&group.every(a=>a.card))return spyPicker(group,g);if(t==="accept_trade")return confirmAction(group[0]);if(t==="counter_trade")return playerTradeDialog(group[0],g);if(group.length===1&&!targeted.length)return submit(group[0]);if(targeted.length&&untargeted.length)return choose(untargeted);if(!targeted.length)return choose(group);toast(({move_ship:"Choose a glowing ship to move",move_knight:"Choose a glowing knight to move",displace_knight:"Choose your glowing knight",chase_token:"Choose the glowing knight that chases",move_number_token:"Choose a glowing home-island number to move"})[t]||"Choose a glowing place on the map")})}
// Keep an open tray menu inside the viewport (re-run after every render and resize).
function fitTrayMenu(){const menu=document.querySelector?.("#actionTray .tray-menu");if(!menu)return;menu.style.transform="";const r=menu.getBoundingClientRect(),shift=Math.min(0,innerWidth-8-r.right)||Math.max(0,8-r.left);if(shift)menu.style.transform=`translateX(${Math.round(shift)}px)`}
function typeLabel(t){if(t==="chase_token"){const tokens=chaseTokens(view?.game||{});if(tokens.length)return `Chase the ${tokens.join(" or ")}`}if(t==="move_token"&&!(view?.game?.legal_actions||[]).some(a=>a.token==="pirate"))return "Move the robber";if(["discard","choose_gold"].includes(t)){const count=view?.game?.legal_actions?.find(a=>a.type===t)?.count;if(count!=null)return t==="discard"?`Discard ${count} cards`:view?.game?.treasure_islands?.resolving?`Choose ${count} treasure resource${count===1?"":"s"}`:`Choose ${count} gold resources`}return(t==="end_turn"&&view?.game?.special_build?.is_special?"End building phase":labels[t]||pretty(t))}
function tradeTabs(mode,g){
  const actions=g.legal_actions||[];
  return `<div class="trade-tabs" role="group" aria-label="Trade partner"><button type="button" data-trade-mode="bank" aria-pressed="${mode==='bank'}" ${actions.some(a=>a.type==='maritime_trade')?'':'disabled'}>Bank & harbors</button><button type="button" data-trade-mode="players" aria-pressed="${mode==='players'}" ${actions.some(a=>a.type==='propose_trade')?'':'disabled'}>Players</button></div>`;
}
function bindTradeTabs(g){
  document.querySelectorAll('[data-trade-mode]').forEach(b=>b.onclick=()=>{
    if(b.getAttribute('aria-pressed')==='true')return;
    if(b.dataset.tradeMode==='bank')bankTradeDialog(g.legal_actions.filter(a=>a.type==='maritime_trade'),g);
    else parameterize('propose_trade',g.legal_actions.find(a=>a.type==='propose_trade'),g);
  });
}
function bankTradeDialog(actions,g){
  const hand={...g.you.resources,...(g.barbarian?g.you.commodities:{})},bank={...g.bank,...g.commodity_bank},names=Object.keys(hand),bulk=g.bank_trade_bulk===true;
  if(!actions.length)return toast("No bank trades are available");
  const rate=r=>Math.min(...actions.filter(a=>a.give===r).map(a=>a.ratio)),canGive=r=>actions.some(a=>a.give===r),canGet=r=>actions.some(a=>a.get===r);
  const lots=Object.fromEntries(names.map(r=>[r,0])),gets=Object.fromEntries(names.map(r=>[r,0]));
  const card=(side,r)=>`<button type="button" class="bank-material material-${r.toLowerCase()}" data-bank-side="${side}" data-bank-material="${r}" aria-pressed="false"><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg><strong>${pretty(r)}</strong><small></small></button>`;
  openDialog("Trade",`${tradeTabs("bank",g)}<p class="bank-trade-help">Tap your cards to give a set at your rate, then tap what you want from the bank. Mix freely, e.g. 4 Grain at 2:1 → Brick + Wool.</p><div class="bank-trade-columns"><section><h3>↑ You give · tap adds one set</h3><div class="bank-material-grid">${names.map(r=>card("give",r)).join("")}</div></section><section><h3>↓ You receive · tap adds one card</h3><div class="bank-material-grid">${names.map(r=>card("get",r)).join("")}</div></section></div><div id="bankTradePreview" class="bank-trade-preview bank-trade-basket" aria-live="polite"></div><p id="bankTradeLimit" class="bank-trade-help"></p><div class="bank-trade-footer"><button id="bankTradeCancel" type="button">Clear</button><button id="bankTradeConfirm" type="button" class="primary"></button></div>`);
  $("dialogBody").className="bank-trade-dialog compact-trade";bindTradeTabs(g);
  const expected=actionDialog={kind:"bank_trade",room,token,revision:view.revision,seat:view.seat};
  const sets=()=>names.reduce((n,r)=>n+lots[r],0),wanted=()=>names.reduce((n,r)=>n+gets[r],0);
  const pairs=()=>{const give=names.flatMap(r=>Array(lots[r]).fill(r)),get=names.flatMap(r=>Array(gets[r]).fill(r)),grouped=new Map();give.forEach((r,i)=>{const k=r+">"+get[i];grouped.set(k,(grouped.get(k)||0)+1)});return [...grouped].map(([k,count])=>{const [give,get]=k.split(">");return {...actions.find(a=>a.give===give&&a.get===get),count}})};
  const ready=()=>sets()>0&&sets()===wanted()&&pairs().every(a=>a.type);
  const chip=(side,r,n)=>`<button type="button" class="bank-chip" data-bank-remove="${side}" data-bank-material="${r}" aria-label="Remove one ${side==="give"?"set of ":""}${pretty(r)}"><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg>${n}</button>`;
  const update=()=>{
    $("dialogBody").querySelectorAll("[data-bank-side]").forEach(button=>{
      const r=button.dataset.bankMaterial,give=button.dataset.bankSide==="give",n=give?lots[r]:gets[r],ok=give?canGive(r)&&!gets[r]&&(lots[r]+1)*rate(r)<=(hand[r]||0):canGet(r)&&!lots[r]&&gets[r]<(bank[r]||0)&&(sets()>wanted()||sets()===0||wanted()<sets());
      button.disabled=!ok&&!n;button.classList.toggle("picked",n>0);button.setAttribute("aria-pressed",String(n>0));if(!ok)button.dataset.full="1";else delete button.dataset.full;
      button.querySelector("small").innerHTML=give?`<span>${esc(hand[r]||0)}</span>${canGive(r)?`<span>${rate(r)}:1</span>`:""}${n?`<span>−${n*rate(r)}</span>`:""}`:`${n?`<span>+${n}</span>`:""}${esc(bank[r]||0)} in bank`;
    });
    const giving=names.filter(r=>lots[r]).map(r=>chip("give",r,lots[r]*rate(r))).join(""),getting=names.filter(r=>gets[r]).map(r=>chip("get",r,gets[r])).join("");
    $("bankTradePreview").innerHTML=sets()||wanted()?`<div>${giving||"<small>Give…</small>"}</div><span aria-hidden="true">→</span><div>${getting||"<small>Receive…</small>"}</div>`:"";
    $("dialogBody").querySelectorAll("[data-bank-remove]").forEach(b=>b.onclick=()=>{const r=b.dataset.bankMaterial;if(b.dataset.bankRemove==="give")lots[r]--;else gets[r]--;update()});
    const s=sets(),w=wanted();
    $("bankTradeLimit").textContent=!s&&!w?"Ports and rates are shown on your cards.":s>w?`Choose ${s-w} more card${s-w===1?"":"s"} from the bank.`:w>s?`Add ${w-s} more set${w-s===1?"":"s"} to give.`:"Ready to trade.";
    $("bankTradeConfirm").disabled=!ready();$("bankTradeConfirm").textContent=ready()?`Trade ${names.filter(r=>lots[r]).map(r=>`${lots[r]*rate(r)} ${pretty(r)}`).join(" + ")} → ${names.filter(r=>gets[r]).map(r=>`${gets[r]} ${pretty(r)}`).join(" + ")}`:"Choose cards to trade";
    $("bankTradeCancel").disabled=!s&&!w;
  };
  $("dialogBody").querySelectorAll("[data-bank-side]").forEach(button=>button.onclick=()=>{
    const r=button.dataset.bankMaterial;if(button.dataset.full)return toast(button.dataset.bankSide==="give"?`Not enough ${pretty(r)} for another set`:sets()&&wanted()>=sets()?"Add another set to give first":`Can't take more ${pretty(r)}`);
    if(button.dataset.bankSide==="give")lots[r]++;else gets[r]++;update();
  });
  $("bankTradeCancel").onclick=()=>{for(const r of names){lots[r]=0;gets[r]=0}update()};
  $("bankTradeConfirm").onclick=async()=>{
    if(actionDialog!==expected||room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat){closeDialog();return toast("Game changed — choose the trade again")}
    if(!ready())return;const steps=pairs().flatMap(({count,...a})=>bulk?[{...a,count}]:Array(count).fill(a));
    $("bankTradeConfirm").disabled=true;closeDialog();
    for(const a of steps)if(!await submit(a))return;
  };
  update();
}
// Player trade composer. Offer mode: pick a partner and both sides; in two-round rooms
// (g.trade_review) "You receive" may stay empty to ask others what they would give.
// Counter mode (a.type==="counter_trade"): reply to the pending offer with your own terms.
function playerTradeDialog(a,g){
  const counter=a.type==="counter_trade",trade=g.pending_trade||{},resources=g.you?.resources||{};
  const hand={...resources,...(g.expansions?.includes("cities_knights")||g.barbarian?g.you?.commodities||{}:{})},names=Object.keys(hand);
  const openOk=!counter&&!!g.trade_review,initial=counter?{give:trade.receive||{},receive:trade.give||{}}:{give:{},receive:{}};
  const others=(g.players||[]).filter(p=>p.id!==g.you.id),all=(g.legal_actions||[]).some(x=>x.type==="propose_trade"&&x.to==="all");
  const from=view.seats[trade.from]?.name||`Player ${trade.from+1}`;
  const rows=side=>names.map(r=>{
    const id=`trade-${side}-${r}`,max=side==="give"?(hand[r]??0):(Object.hasOwn(g.you?.commodities||{},r)?g.supply?.commodities??12:g.supply?.resources??19),start=Math.min(max,initial[side][r]||0);
    return `<div class="trade-resource material-${r.toLowerCase()}"><button class="trade-card-add" type="button" data-trade-step="1" data-input="${id}" aria-label="Add one ${pretty(r)} to ${side==='give'?'offer':'request'}" ${max?'':'disabled'}><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||''}</svg><span>${pretty(r)}</span><small>${side==='give'?`${max} held`:'+'}</small></button><div class="trade-card-count"><button type="button" data-trade-step="-1" data-input="${id}" aria-label="Remove one ${pretty(r)} from ${side==='give'?'offer':'request'}" disabled>−</button><input id="${id}" class="trade-count" data-side="${side}" data-resource="${r}" aria-label="${pretty(r)} to ${side==='give'?'give':'receive'}" type="number" inputmode="numeric" min="0" max="${max}" step="1" value="${start}"></div></div>`;
  }).join("");
  const head=counter
    ?`<p class="trade-help">${esc(from)} offers ${esc(bundle(trade.give))}${Object.values(trade.receive||{}).some(n=>n)?` for ${esc(bundle(trade.receive))}`:" and asks what you would give"}. Change the cards to make your counter-offer; ${esc(from)} then accepts it or not.</p>`
    :`${tradeTabs("players",g)}<label class="trade-recipient" for="tradeTo">Offer to<select id="tradeTo">${all?'<option value="all">Everyone</option>':""}${others.map(p=>`<option value="${p.id}">${esc(view.seats[p.id]?.name||p.name)}</option>`)}</select></label><p class="trade-help">Tap a card to add it; use − to remove it.${openOk?" Leave “You receive” empty to let the others name their price.":""}</p>`;
  openDialog(counter?"Counter-offer":"Trade",`${head}<div class="trade-columns"><fieldset><legend>↑ You give</legend><div class="trade-card-row">${rows("give")}</div></fieldset><fieldset><legend>↓ You receive</legend><div class="trade-card-row">${rows("receive")}</div></fieldset></div><div class="trade-footer"><p id="tradeSummary" aria-live="polite"></p><div class="trade-buttons"><button id="tradeClear" type="button">Clear</button><button id="tradeConfirm" class="primary" disabled>Send offer</button></div></div>`);
  $("dialogBody").className="trade-dialog compact-trade";if(!counter)bindTradeTabs(g);
  const expected=actionDialog={kind:"player_trade",room,token,revision:view.revision,seat:view.seat};
  const inputs=()=>[...document.querySelectorAll(".trade-count")];
  const values=()=>{const result={give:{},receive:{}};for(const input of inputs()){const n=Number(input.value);if(n>0)result[input.dataset.side][input.dataset.resource]=n}return result};
  const valid=()=>inputs().every(input=>input.value!==""&&Number.isInteger(Number(input.value))&&Number(input.value)>=0&&Number(input.value)<=Number(input.max));
  const update=()=>{
    const v=values(),give=Object.keys(v.give).length,get=Object.keys(v.receive).length,overlap=names.some(r=>v.give[r]&&v.receive[r]),open=openOk&&give&&!get,ready=valid()&&give&&(get||open)&&!overlap;
    $("tradeConfirm").disabled=!ready;
    $("tradeConfirm").textContent=counter?"Send counter-offer":open?"Ask for offers":"Send offer";
    $("tradeClear").disabled=inputs().every(input=>input.value==="0");
    $("tradeSummary").textContent=!valid()?"Enter whole numbers within the available counts.":overlap?"Give and receive different resources.":open?`Give ${bundle(v.give)} → the others say what they would give`:ready?`Give ${bundle(v.give)} → receive ${bundle(v.receive)}`:openOk?"Choose what you give; what you receive is optional.":"Choose at least one card on each side.";
    for(const input of inputs())input.setAttribute("aria-invalid",String(input.value===""||!Number.isInteger(Number(input.value))||Number(input.value)<0||Number(input.value)>Number(input.max)));
    for(const button of document.querySelectorAll("[data-trade-step]")){const input=$(button.dataset.input),n=Number(input.value);button.disabled=Number(button.dataset.tradeStep)<0?n<=0:n>=Number(input.max)}
  };
  for(const input of inputs())input.oninput=update;
  for(const button of document.querySelectorAll("[data-trade-step]"))button.onclick=()=>{const input=$(button.dataset.input),n=Number(input.value);input.value=String(Math.max(0,Math.min(Number(input.max),(Number.isFinite(n)?Math.trunc(n):0)+Number(button.dataset.tradeStep))));update()};
  $("tradeClear").onclick=()=>{for(const input of inputs())input.value="0";update()};
  $("tradeConfirm").onclick=()=>{if(actionDialog!==expected||room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat){closeDialog();return toast("Game changed — choose the trade again")}update();if($("tradeConfirm").disabled)return;const v=values();closeDialog();if(counter)return submit({...a,...v});const to=$("tradeTo").value;submit({...a,to:to==="all"?"all":Number(to),...v})};
  update();
}
// Small card chips for trade terms: icon + count per material.
function tradeChips(cards){const entries=Object.entries(cards||{}).filter(([,n])=>n>0);return entries.length?`<span class="trade-chips">${entries.map(([r,n])=>`<span class="trade-chip material-${r.toLowerCase()}" title="${n} ${esc(pretty(r))}"><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg><b>${n}</b><span class="sr-only">${n} ${esc(pretty(r))}</span></span>`).join("")}</span>`:""}
function parameterize(type,a,g){let resources=g.you?.resources||{},materials={...resources,...(g.expansions?.includes("cities_knights")||g.barbarian?g.you?.commodities||{}:{})},names=Object.keys(type==="choose_gold"?resources:materials),hand=type==="choose_gold"?resources:materials;
  if(type==="propose_trade")return playerTradeDialog(a,g);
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
// Spy and Master Merchant reveal another player's hand: show it as that player's
// face-up cards, and let you take from it directly.
function revealHead(target,line){const n=view?.seats?.[target]?.name||(target!=null?`Player ${target+1}`:"This player");return `<div class="reveal-head">${target!=null?`<span class="choice-art victim-swatch" style="--seat-color:${colors[target]}" aria-hidden="true">${target+1}</span>`:""}<div><strong>${esc(n)}’s hand</strong><small>${esc(line)}</small></div></div>`}
function spyPicker(actions,g){
  const pc=g.progress_choice||{},target=pc.target??null,legal=new Set(actions.map(a=>a.card));
  // Full hand when the server reveals it (duplicates included); otherwise the distinct takeable cards.
  const hand=Array.isArray(pc.revealed_progress_cards)&&pc.revealed_progress_cards.length?pc.revealed_progress_cards:actions.map(a=>a.card);
  const n=view?.seats?.[target]?.name||"this player";
  openDialog("Spy",`<section class="option-picker reveal-picker">${revealHead(target,`${hand.length} progress card${hand.length===1?"":"s"}, shown only to you. Take one.`)}<div class="reveal-cards">${hand.map((card,i)=>{const art=progressArt(card),info=typeof progressCards!=="undefined"?progressCards[card]:null,ok=legal.has(card);return `<button type="button" class="reveal-card progress-face" data-i="${i}" data-card="${esc(card)}" aria-pressed="false" ${ok?"":"disabled"} style="--track:${art?.color||"#999"}">${art?`<svg viewBox="0 0 80 64" aria-hidden="true">${art.art}</svg>`:""}<strong>${esc(pretty(card))}</strong><small class="reveal-track">${esc(info?.[0]||"")}</small><span class="reveal-blurb">${esc(info?.[2]||"")}</span></button>`}).join("")}</div><div class="picker-footer"><p class="picker-hint">Tap a card · double-tap to take it</p><div class="picker-buttons"><button id="optionCancel" type="button">Cancel</button><button id="optionConfirm" class="primary" type="button" disabled>Take a card</button></div></div></section>`);
  $("dialogBody").className="option-choice-dialog reveal-dialog";
  const fresh=pickerGuard(),tiles=[...$("dialogBody").querySelectorAll(".reveal-card")];let picked=null;
  const pick=t=>{picked=t.dataset.card;for(const x of tiles){const on=x===t;x.classList.toggle("picked",on);x.setAttribute("aria-pressed",String(on))}$("optionConfirm").disabled=false;$("optionConfirm").textContent=`Take ${pretty(picked)} from ${n}`};
  const go=()=>{const a=actions.find(a=>a.card===picked);if(!a)return;if(!fresh()){closeDialog();return toast("Game changed — choose again")}closeDialog();submit(a)};
  for(const t of tiles){t.onclick=()=>pick(t);t.ondblclick=()=>{pick(t);go()}}
  $("optionCancel").onclick=closeDialog;$("optionConfirm").onclick=go;
}
function masterMerchantPicker(a,g){
  const pc=g.progress_choice||{},target=pc.target??null,cards=pc.cards||{},count=a.count||0,n=view?.seats?.[target]?.name||"this player";
  const order=["BRICK","LUMBER","WOOL","GRAIN","ORE","CLOTH","PAPER","COIN"],deck=order.filter(r=>cards[r]>0).flatMap(r=>Array(cards[r]).fill(r));
  const total=deck.length;
  openDialog("Master Merchant",`<section class="option-picker reveal-picker">${revealHead(target,`${total} resource and commodity card${total===1?"":"s"}, shown only to you. Take ${count}.`)}<div class="reveal-cards reveal-materials">${deck.map((r,i)=>`<button type="button" class="reveal-card material-face material-${r.toLowerCase()}" data-i="${i}" data-r="${r}" aria-pressed="false" aria-label="${pretty(r)}"><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg><strong>${esc(pretty(r))}</strong></button>`).join("")||`<p>${esc(n)} has no cards to take.</p>`}</div><div class="picker-footer"><p id="mmSummary" class="picker-hint" aria-live="polite"></p><div class="picker-buttons"><button id="optionCancel" type="button">Cancel</button><button id="optionConfirm" class="primary" type="button" disabled>Take ${count} cards</button></div></div></section>`);
  $("dialogBody").className="option-choice-dialog reveal-dialog";
  const fresh=pickerGuard(),tiles=[...$("dialogBody").querySelectorAll(".reveal-card")],picked=new Set();
  const need=Math.min(count,total),chosen=()=>{const c={};for(const i of picked){const r=tiles[i].dataset.r;c[r]=(c[r]||0)+1}return c};
  const update=()=>{const c=chosen();for(const t of tiles){const on=picked.has(Number(t.dataset.i));t.classList.toggle("picked",on);t.setAttribute("aria-pressed",String(on));t.disabled=!on&&picked.size>=need}
    $("mmSummary").textContent=picked.size?`Taking ${bundle(c)}${picked.size<need?` · pick ${need-picked.size} more`:""}`:`Tap ${need} card${need===1?"":"s"} to take.`;
    $("optionConfirm").disabled=picked.size!==need;$("optionConfirm").textContent=picked.size===need?`Take ${bundle(c)}`:`Take ${need} card${need===1?"":"s"}`};
  for(const t of tiles)t.onclick=()=>{const i=Number(t.dataset.i);picked.has(i)?picked.delete(i):picked.add(i);update()};
  $("optionCancel").onclick=closeDialog;
  $("optionConfirm").onclick=()=>{if(picked.size!==need)return;if(!fresh()){closeDialog();return toast("Game changed — choose again")}const c=chosen();closeDialog();submit({...a,cards:c})};
  update();
}
function parameterizeProgressChoice(a,g){if(a.choice==="take")return masterMerchantPicker(a,g);const available=g.progress_choice?.cards||{...(g.you?.resources||{}),...(g.you?.commodities||{})},count=a.count||0,verb={discard:"Discard",give:"Give",take:"Take"}[a.choice]||"Choose";
  const intro={discard:"Saboteur: discard half of your resource and commodity cards.",give:"Wedding: give cards from your hand to the player who played it.",take:"Master Merchant: take cards from this player's hand."}[a.choice]||"Choose cards.";
  countPicker({title:`${verb} ${count} card${count===1?"":"s"}`,intro,count,available,confirmLabel:`${verb} ${count} card${count===1?"":"s"}`,onConfirm:cards=>submit({...a,cards})})}
function hasTarget(a){return["vertex","vertices","edge","hex","hex_a","hex_b","to_edge","from_edge","destination_hex","from_vertex","to_vertex","knight_vertex"].some(k=>a[k]!=null)}
function actionChoiceArt(a){
  if(a.type==="steal")return `<span class="choice-art victim-swatch" style="--seat-color:${colors[a.victim]}" aria-hidden="true">${a.victim+1}</span>`;
  if(["setup_route","build_route","move_ship"].includes(a.type)){
    const kind=a.type==="move_ship"?"ship":String(a.kind||"").toLowerCase();
    if(["road","ship"].includes(kind))return `<span class="choice-art route-art route-art-${kind}" aria-hidden="true"><svg viewBox="${kind==="road"?"-38 -24 76 54":"-40 -49 80 67"}">${CatanArt.paths(CatanArt.model(kind,colors[view?.game?.you?.id??view?.seat]||colors[0]))}</svg></span>`;
  }
  const materials=[a.resource,a.give,a.get].filter(r=>materialSymbols[r]);
  if(materials.length)return `<span class="choice-art" aria-hidden="true">${materials.map(r=>`<svg viewBox="0 0 52 52">${materialSymbols[r]}</svg>`).join('<span>→</span>')}</span>`;
  if(a.card){const art=a.type==="play_development"?developmentArt[a.card]:progressArt(a.card)||developmentArt[a.card];if(art)return `<span class="choice-art" aria-hidden="true"><svg viewBox="0 0 80 64">${art.art}</svg></span>`}
  if(a.type==="chase_token"){const kind=a.token==="pirate"?"pirate":"robber";try{return `<span class="choice-art token-art" aria-hidden="true"><svg viewBox="-17 -36 34 42">${CatanArt.paths(CatanArt.model(kind,kind==="robber"?"#364853":undefined))}</svg></span>`}catch{}}
  if(a.type.includes("knight")||a.type==="chase_token")return `<span class="choice-art" aria-hidden="true"><svg viewBox="0 0 80 64">${developmentArt.KNIGHT.art}</svg></span>`;
  return "";
}
function routeChoices(actions){
  const first=actions[0];
  if(!["setup_route","build_route"].includes(first.type)||typeof first.edge!=="string"||!actions.every(a=>a.type===first.type&&a.edge===first.edge&&["ROAD","SHIP"].includes(a.kind)))return "";
  const free=first.type==="setup_route"||view.game.phase==="road_building";
  return `<div class="route-choice-dialog"><p class="route-choice-location">${esc(actionLocationLines(first).join(" / "))}</p>${free?'<p class="route-choice-note">Free placement · choose your piece</p>':""}<div class="choice-grid route-choice-grid">${actions.map(a=>{
    const materials=a.kind==="SHIP"?["LUMBER","WOOL"]:["LUMBER","BRICK"];
    return `<button class="route-choice" data-i="${encodeURIComponent(JSON.stringify(a))}">${actionChoiceArt(a)}<strong>${pretty(a.kind)}</strong><span class="route-choice-terrain">${a.kind==="SHIP"?"Sea & coast":"Land & coast"}</span>${free?"":`<span class="route-choice-cost" aria-label="${esc(actionCost(a))}">${materials.map(r=>`<span><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]}</svg>1 ${pretty(r)}</span>`).join("")}</span>`}</button>`;
  }).join("")}</div></div>`;
}
const PICK_KEYS=["resource","material","commodity","player","card","dice"];
function pickKey(actions){
  if(actions.length<2)return null;const t=actions[0].type;
  if(!actions.every(a=>a.type===t&&!hasTarget(a)))return null;
  const keys=[...new Set(actions.flatMap(Object.keys))],same=k=>new Set(actions.map(a=>JSON.stringify(a[k]))).size===1;
  const varying=keys.filter(k=>!same(k));
  return varying.length===1&&PICK_KEYS.includes(varying[0])?varying[0]:null;
}
function pickChoice(actions){const key=pickKey(actions);if(!key)return false;if(key==="dice")alchemistPicker(actions);else optionPicker(actions,key);return true}
function pickerGuard(){const expected=actionDialog={room,token,revision:view?.revision,seat:view?.seat};return()=>actionDialog===expected&&room===expected.room&&token===expected.token&&view?.revision===expected.revision&&view?.seat===expected.seat}
function cardBlurb(a){const info=typeof progressCards!=="undefined"?progressCards[a.card]:null,dev=typeof developmentCards!=="undefined"&&a.type==="play_development"?developmentCards[a.card]:null;return dev||info?.[2]||""}
function optionTile(a,key,i){
  const g=view?.game||{},v=a[key],you=g.you||{};
  if(key==="player"){
    const p=(g.players||[]).find(p=>p.id===v)||{},knights=Object.values(g.knights||{}).filter(k=>k.owner===v).length;
    const sub=a.card==="SPY"?`${p.progress_count??"?"} progress cards`:a.card==="DESERTER"?`${knights} knight${knights===1?"":"s"}`:a.card==="MASTER_MERCHANT"?`${p.public_hand_count??"?"} cards · ${p.score??"?"} VP`:`${p.public_hand_count??"?"} cards`;
    return `<button type="button" class="option-tile" data-option="${i}" aria-pressed="false"><span class="choice-art victim-swatch" style="--seat-color:${colors[v]}" aria-hidden="true">${Number(v)+1}</span><strong>${esc(view?.seats?.[v]?.name||`Player ${Number(v)+1}`)}</strong><small>${esc(sub)}</small></button>`;
  }
  if(key==="card"){const art=progressArt(v);return `<button type="button" class="option-tile" data-option="${i}" aria-pressed="false">${art?`<svg viewBox="0 0 80 64" aria-hidden="true">${art.art}</svg>`:""}<strong>${esc(pretty(v))}</strong><small>${esc(typeof progressCards!=="undefined"?progressCards[v]?.[0]||"":"")}</small></button>`}
  const held=v==null?null:(you.resources?.[v]??you.commodities?.[v]);
  return `<button type="button" class="option-tile material-${String(v).toLowerCase()}" data-option="${i}" aria-pressed="false">${v==null?'<span class="option-none" aria-hidden="true">∅</span>':`<svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[v]||""}</svg>`}<strong>${v==null?"None":esc(pretty(v))}</strong><small>${held==null?"":`you hold ${held}`}</small></button>`;
}
function optionPicker(actions,key){
  const a0=actions[0],card=key!=="card"&&a0.card?a0.card:null;
  const title=card?pretty(card):a0.type==="choose_aqueduct"?"Aqueduct":a0.type==="progress_choice"&&key==="card"?"Spy: take a card":a0.type==="progress_choice"&&key==="commodity"?"Return a commodity":labels[a0.type]||pretty(a0.type);
  const intro=card?cardBlurb(a0):a0.type==="choose_aqueduct"?"Your Aqueduct pays out: nothing was produced for you this roll, so take one resource of your choice.":key==="card"?"Take one progress card from this player's hand.":key==="commodity"?"Give back one commodity of your choice.":"Choose one.";
  const name=a=>key==="player"?(view?.seats?.[a.player]?.name||`Player ${a.player+1}`):a[key]==null?"None":pretty(a[key]);
  openDialog(title,`<section class="option-picker"><p class="picker-intro">${esc(intro)}</p><div class="option-grid${key==="player"?" option-grid-players":""}">${actions.map((a,i)=>optionTile(a,key,i)).join("")}</div><div class="picker-footer"><p class="picker-hint">Tap to select · double-tap to confirm</p><div class="picker-buttons"><button id="optionCancel" type="button">Cancel</button><button id="optionConfirm" class="primary" type="button" disabled>Choose one</button></div></div></section>`);
  $("dialogBody").className="option-choice-dialog";
  const fresh=pickerGuard();let picked=null;
  const go=()=>{if(picked==null)return;if(!fresh()){closeDialog();return toast("Game changed — choose again")}const a=actions[picked];closeDialog();submit(a)};
  const tiles=[...$("dialogBody").querySelectorAll("[data-option]")];
  const pick=i=>{picked=i;for(const t of tiles){const on=Number(t.dataset.option)===i;t.classList.toggle("picked",on);t.setAttribute("aria-pressed",String(on))}$("optionConfirm").disabled=false;$("optionConfirm").textContent=card?`Play ${pretty(card)}: ${name(actions[i])}`:`Choose ${name(actions[i])}`};
  for(const t of tiles){t.onclick=()=>pick(Number(t.dataset.option));t.ondblclick=()=>{pick(Number(t.dataset.option));go()}}
  $("optionCancel").onclick=closeDialog;$("optionConfirm").onclick=go;
}
function alchemistPicker(actions){
  const legal=new Set(actions.map(a=>a.dice.join(","))),row=(die,cls,label)=>`<div class="dice-row" role="group" aria-label="${label} die"><span class="dice-label">${label}</span>${[1,2,3,4,5,6].map(n=>`<button type="button" class="die-button" data-die="${die}" data-face="${n}" aria-label="${label} ${n}" aria-pressed="false">${dieFace(n,cls)}</button>`).join("")}</div>`;
  openDialog("Alchemist",`<section class="option-picker"><p class="picker-intro">${esc(cardBlurb(actions[0])||"Choose both production dice.")}</p>${row(0,"red","Red")}${row(1,"yellow","Yellow")}<p id="diceTotal" class="dice-total" aria-live="polite">Pick a face on each die.</p><div class="picker-footer"><p class="picker-hint">The event die is still rolled.</p><div class="picker-buttons"><button id="optionCancel" type="button">Cancel</button><button id="optionConfirm" class="primary" type="button" disabled>Set the dice</button></div></div></section>`);
  $("dialogBody").className="option-choice-dialog";
  const fresh=pickerGuard(),dice=[null,null];
  const update=()=>{
    for(const b of $("dialogBody").querySelectorAll("[data-die]")){const on=dice[b.dataset.die]===Number(b.dataset.face);b.classList.toggle("picked",on);b.setAttribute("aria-pressed",String(on))}
    const ok=dice.every(Boolean)&&legal.has(dice.join(",")),total=ok?dice[0]+dice[1]:null;
    $("diceTotal").textContent=!dice.every(Boolean)?"Pick a face on each die.":total===7?"Total 7: no production; seven-roll rules apply.":`Total ${total}: every hex numbered ${total} produces.`;
    $("diceTotal").classList.toggle("warn",total===7);
    $("optionConfirm").disabled=!ok;$("optionConfirm").textContent=ok?`Roll ${dice[0]} + ${dice[1]} = ${total}`:"Set the dice";
  };
  for(const b of $("dialogBody").querySelectorAll("[data-die]"))b.onclick=()=>{dice[b.dataset.die]=Number(b.dataset.face);update()};
  $("optionCancel").onclick=closeDialog;
  $("optionConfirm").onclick=()=>{if(!dice.every(Boolean))return;if(!fresh()){closeDialog();return toast("Game changed — choose again")}const a=actions.find(a=>a.dice.join(",")===dice.join(","));if(!a)return;closeDialog();submit(a)};
  update();
}
function countPicker({title,intro,count,available,confirmLabel,onConfirm}){
  const names=Object.keys(available),picked=Object.fromEntries(names.map(r=>[r,0])),total=()=>names.reduce((n,r)=>n+picked[r],0);
  openDialog(title,`<section class="resource-picker"><p class="picker-intro">${esc(intro)}</p><div class="resource-picker-grid">${names.map(r=>`<div class="picker-card${available[r]?"":" unavailable"}" data-choice="${r}"><button class="picker-art" data-add="${r}" aria-label="Add one ${pretty(r)}" ${available[r]?"":"disabled"}><svg viewBox="0 0 52 52" aria-hidden="true">${materialSymbols[r]||""}</svg><strong>${pretty(r)}</strong></button><small>${available[r]} available</small><div class="picker-stepper"><button data-remove="${r}" aria-label="Remove one ${pretty(r)}" disabled>−</button><output id="count-${r}">0</output><button data-add="${r}" aria-label="Add one ${pretty(r)}" ${available[r]?"":"disabled"}>+</button></div></div>`).join("")}</div><div class="picker-footer"><p id="resourceSummary" aria-live="polite"></p><div class="picker-buttons"><button id="resourceReset" disabled>Clear</button><button id="resourceConfirm" class="primary" disabled>${esc(confirmLabel)}</button></div></div></section>`);
  $("dialogBody").className="resource-choice-dialog";
  const fresh=pickerGuard();
  const update=()=>{
    const t=total();
    for(const r of names){$("count-"+r).textContent=String(picked[r]);document.querySelector?.(`[data-choice="${r}"]`)?.classList.toggle("picked",picked[r]>0)}
    for(const b of document.querySelectorAll("[data-add]"))b.disabled=t>=count||picked[b.dataset.add]>=available[b.dataset.add];
    for(const b of document.querySelectorAll("[data-remove]"))b.disabled=picked[b.dataset.remove]<=0;
    $("resourceConfirm").disabled=t!==count;$("resourceReset").disabled=!t;
    $("resourceSummary").textContent=t<count?`${t} of ${count} chosen · choose ${count-t} more.`:`${t} of ${count} chosen · ready.`;
  };
  for(const b of document.querySelectorAll("[data-add],[data-remove]"))b.onclick=()=>{const r=b.dataset.add||b.dataset.remove;picked[r]=Math.max(0,picked[r]+(b.dataset.add?1:-1));update()};
  $("resourceReset").onclick=()=>{for(const r of names)picked[r]=0;update()};
  $("resourceConfirm").onclick=()=>{if(total()!==count)return;if(!fresh()){closeDialog();return toast("Game changed — choose again")}closeDialog();onConfirm(Object.fromEntries(names.filter(r=>picked[r]).map(r=>[r,picked[r]])))};
  update();
}
function choose(actions){if(actions.length&&actions.every(a=>a.card==="INVENTOR")){selectedType="play_progress";selectedProgressCard="INVENTOR";selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;renderGame();return}if(!actions.length)return toast("That location is not available");if(actions.length===1&&!(actions[0].type==="progress_choice"&&actions[0].card))return confirmAction(actions[0]);if(actions.every(a=>a.type==="progress_choice"&&a.card))return spyPicker(actions,view?.game||{});if(pickChoice(actions))return;const types=new Set(actions.map(a=>a.type)),routes=routeChoices(actions);openDialog(types.size>1?"Choose an action":labels[actions[0].type]||pretty(actions[0].type),routes||actions.map(a=>`<button data-i="${encodeURIComponent(JSON.stringify(a))}">${actionChoiceArt(a)}<span>${esc(actionDetail(a))}</span></button>`).join(""));$("dialogBody").className=routes?"":"choice-grid";$("dialogBody").querySelectorAll("[data-i]").forEach(b=>b.onclick=()=>{const a=JSON.parse(decodeURIComponent(b.dataset.i));closeDialog();if(a.card==="INVENTOR")return showProgressCard(a.card);confirmAction(a)})}

function detailValue(key,value){if(key==="player"||key==="victim")return view.seats[value]?.name||`Player ${Number(value)+1}`;if(Array.isArray(value))return value.map(pretty).join(" + ");if(value&&typeof value==="object")return bundle(value);return pretty(value)}
function gainsMetropolis(a,g=view.game){
  if(!a.track||!(a.type==="improve_city"||a.card==="CRANE"))return false;
  const next=(g.you?.improvements?.[a.track]||0)+1;if(next<4)return false;
  const held=Object.entries(g.metropolis_tracks||{}).find(([,t])=>t===a.track);
  if(!held)return true;
  const owner=g.buildings?.[held[0]]?.owner;
  return owner!==g.you?.id&&next>(g.players?.find(p=>p.id===owner)?.improvements?.[a.track]||0);
}
function chooseImprovement(actions){
  const tracks=[...new Set(actions.map(a=>a.track))];
  openDialog(actions[0]?.card==="CRANE"?"Crane · choose an improvement":"Choose a city improvement",tracks.map(track=>{const a=actions.find(a=>a.track===track),level=(view.game.you?.improvements?.[track]||0)+1,ability=cityAbilities[track];return `<button data-upgrade-track="${track}"><span aria-hidden="true">${ability.icon}</span><strong>${pretty(track)} · level ${level}</strong><small>${esc(actionCost(a))}</small><small>${gainsMetropolis(a)?"Next: choose the city for your metropolis":level===3?`Unlocks ${ability.name}`:"Advance this improvement track"}</small></button>`}).join(""));
  $("dialogBody").className="improvement-choices";
  const expected=actionDialog={kind:"improvement",room,token,revision:view.revision,seat:view.seat};
  $("dialogBody").querySelectorAll("[data-upgrade-track]").forEach(button=>button.onclick=()=>{
    if(actionDialog!==expected||room!==expected.room||token!==expected.token||view.revision!==expected.revision||view.seat!==expected.seat){closeDialog();return toast("Game changed — choose the improvement again")}
    const track=button.dataset.upgradeTrack;closeDialog();startImprovement(track,actions.filter(a=>a.track===track));
  });
}
function startImprovement(track,choices){
  selectedType=choices[0].type;selectedProgressCard=choices[0].card||null;selectedActionTrack=track;selectedSource=null;
  if(choices.some(hasTarget)){renderGame();toast(`Choose a highlighted city${gainsMetropolis(choices[0])?" for your metropolis":" to improve"}`)}else confirmAction(choices[0]);
}
// Improvement badges in the hand are also the shortcut to improve that track when it is legal now.
function improveActions(g,track){return humanActions(g).filter(a=>a.type==="improve_city"&&a.track===track)}
function actionTitle(a,g=view.game){
  if(a.card==="INVENTOR")return "Inventor · swap number tokens";
  if(a.type==="improve_city"||a.card==="CRANE")return `${a.card==="CRANE"?"Crane · ":""}${pretty(a.track)} level ${(g.you?.improvements?.[a.track]||0)+1}${gainsMetropolis(a,g)?" — place your metropolis":" — improve city"}`;
  if(a.type==="setup_settlement")return (g.expansions||[]).includes("cities_knights")&&Object.values(g.buildings||{}).some(b=>b.owner===g.you?.id)?"Place your starting city":"Place your starting settlement";
  if(["build_route","setup_route"].includes(a.type))return `${a.type==="setup_route"?"Place your starting":"Build a"} ${String(a.kind||"route").toLowerCase()}`;
  if(a.type==="move_token")return `Move the ${a.token||"robber"}`;
  if(a.type==="chase_token")return `Chase away the ${a.token||"robber"}`;
  if(a.type==="move_number_token")return `Move the ${a.number} to the new island`;
  if(a.type==="play_progress"||a.type==="play_development")return `Play ${pretty(a.card)}${a.card==="MEDICINE"?" — upgrade to a city":a.card==="ENGINEER"?" — build a city wall":""}`;
  return ({build_settlement:"Build a settlement",build_city:"Upgrade to a city",build_wall:"Build a city wall",build_knight:"Recruit a knight",promote_knight:"Promote this knight",activate_knight:"Activate this knight",move_knight:"Move this knight",displace_knight:"Displace an opponent’s knight",retreat_knight:"Retreat this knight",move_ship:"Move this ship"})[a.type]||labels[a.type]||pretty(a.type);
}
function actionLocation(kind,id,g=view.game){
  const l=g?.layout||{},tileName=h=>h.terrain==="hidden"?"Unexplored tile":`${pretty(h.terrain||"terrain")}${h.number?` ${h.number}`:""}`;
  if(kind==="hex")return l.hexes?.[id]?tileName(l.hexes[id]):"Selected tile";
  const edge=l.edges?.[id],vertices=kind==="edge"?(edge?[edge.a,edge.b]:[]):[id];
  const tiles=Object.values(l.hexes||{}).filter(h=>vertices.length&&vertices.every(v=>(h.vertices||[]).includes(v)));
  return tiles.length?tiles.map(tileName).join(" · "):`Selected ${kind==="edge"?"edge":"corner"}`;
}
function actionLocationLines(a){
  if(a.card==="INVENTOR"&&selectedInventorHex===a.hex_b)return [`First tile: ${actionLocation("hex",a.hex_b)}`,`Second tile: ${actionLocation("hex",a.hex_a)}`];
  if(a.type==="move_number_token")return [`From the home island: ${actionLocation("hex",a.hex)}`,`To the new island: ${actionLocation("hex",a.destination_hex)}`];
  const lines=[];
  for(const [key,kind,label] of [["from_edge","edge","From"],["from_vertex","vertex","From"],["edge","edge","Beside"],["vertex","vertex","Beside"],["to_edge","edge","To"],["to_vertex","vertex","To"],["hex","hex","Tile"],["hex_a","hex","First tile"],["hex_b","hex","Second tile"]])
    if(typeof a[key]==="string")lines.push(`${label}: ${actionLocation(kind,a[key])}`);
  for(const vertex of a.vertices||[])lines.push(`Knight: ${actionLocation("vertex",vertex)}`);
  if(a.knight_vertex&&a.type!=="chase_token")lines.push(`Knight: ${actionLocation("vertex",a.knight_vertex)}`);
  return lines;
}
function actionCost(a,g=view.game){
  if(a.type.startsWith("setup_")||(a.type==="build_route"&&g.phase==="road_building"))return "Free placement";
  let cost=({build_settlement:{BRICK:1,LUMBER:1,WOOL:1,GRAIN:1},build_city:{GRAIN:2,ORE:3},build_wall:{BRICK:2},build_knight:{WOOL:1,ORE:1},promote_knight:{WOOL:1,ORE:1},activate_knight:{GRAIN:1}})[a.type];
  if(a.type==="build_route")cost=a.kind==="SHIP"?{LUMBER:1,WOOL:1}:{BRICK:1,LUMBER:1};
  if((a.type==="improve_city"||a.card==="CRANE")&&a.track){const commodity={SCIENCE:"PAPER",TRADE:"CLOTH",POLITICS:"COIN"}[a.track];if(commodity)cost={[commodity]:Math.max(0,(g.you?.improvements?.[a.track]||0)+1-(a.card==="CRANE"?1:0))}}
  if(a.card==="MEDICINE")cost={GRAIN:1,ORE:2};
  const resources=cost?`Cost: ${Object.entries(cost).map(([resource,n])=>`${n} ${pretty(resource)}`).join(" · ")}`:"";
  if(["play_progress","play_development"].includes(a.type))return `${resources?resources+". ":""}Uses your ${pretty(a.card)} card.`;
  return resources;
}
function actionDetail(a){if(a.type==="steal")return `${view.seats[a.victim]?.name||`Player ${a.victim+1}`} · ${colorNames[a.victim]||"Seat "+(a.victim+1)}`;if(a.type==="maritime_trade"){let ports=view.game.you?.ports||[],specific=ports.find(p=>p.resource===a.give),generic=ports.find(p=>p.resource==null),rate=a.ratio??specific?.ratio??generic?.ratio??4;return `Give ${rate*(a.count??1)} ${pretty(a.give)} · receive ${a.count??1} ${pretty(a.get)}`}if(a.type==="commercial_harbor_offer")return `Offer 1 ${pretty(a.resource)} to ${view.seats[a.player]?.name||`Player ${a.player+1}`}`;if(a.type==="progress_choice"&&a.vertex===null)return "Place nowhere";if(a.type==="accept_trade"||a.type==="reject_trade"){let t=view.game.pending_trade||{};return `${a.type==="accept_trade"?"Accept":"Decline"} trade with ${view.seats[t.from]?.name||`Player ${t.from+1}`}? You give ${bundle(t.receive)}; you receive ${bundle(t.give)}.`}if(actionLocationLines(a).length)return `${actionTitle(a)} · ${actionLocationLines(a).join(" / ")}`;if(a.kind)return pretty(a.kind);if(a.resources&&!Array.isArray(a.resources))return bundle(a.resources);let entries=Object.entries(a).filter(([k,v])=>k!=="type"&&v!=null),details=entries.map(([k,v])=>`${pretty(k)}: ${detailValue(k,v)}`).join(" · ");return details||labels[a.type]||pretty(a.type)}
function bundle(values){return Object.entries(values||{}).filter(([,n])=>n).map(([k,n])=>`${n} ${pretty(k)}`).join(", ")||"nothing"}
function inventorPreview(a){
  if(a.card!=="INVENTOR")return "";
  const ids=selectedInventorHex===a.hex_b?[a.hex_b,a.hex_a]:[a.hex_a,a.hex_b],first=view.game.layout.hexes[ids[0]],second=view.game.layout.hexes[ids[1]];
  const tile=(h,to)=>`<div class="swap-tile"><strong>${esc(pretty(h.terrain))}</strong><span class="swap-token">${h.number}</span><span>becomes</span><span class="swap-token next">${to}</span></div>`;
  return `<div class="inventor-preview">${tile(first,second.number)}<b aria-hidden="true">⇄</b>${tile(second,first.number)}</div><p>Swap only the number tokens. Terrain and buildings stay in place.</p>`;
}
function numberTokenEffect(g=view.game){const relaxed=g?.greater_catan?.rules_relaxed;return `The home tile loses this token for the rest of the game.${relaxed?` No move keeps every rule, so ${relaxed===1?"rule 1 (no adjacent 6/8 on the new islands) is":`rules 1–${relaxed} are`} relaxed.`:""}`}
function confirmAction(a){const title=actionTitle(a),locations=actionLocationLines(a),cost=actionCost(a),effect=({build_settlement:"Adds a settlement worth 1 VP.",build_city:"Replaces your settlement with a city, gaining 1 VP.",move_ship:"Moves your existing ship; it does not build another one.",activate_knight:"This knight will contribute to Catan’s defense.",move_number_token:numberTokenEffect()})[a.type];openDialog(title,`<div class="action-confirmation">${actionChoiceArt(a)}${inventorPreview(a)}${locations.length?`<p>${locations.map(esc).join("<br>")}</p>`:`<p>${esc(actionDetail(a))}</p>`}${effect?`<p>${esc(effect)}</p>`:""}${cost?`<p class="confirmation-cost">${esc(cost)}</p>`:""}<div class="confirmation-buttons"><button id="cancelConfirm">Cancel</button><button id="confirm" class="primary">${esc(title)}</button></div></div>`);$("cancelConfirm").onclick=closeDialog;let expected=actionDialog={room,token,revision:view?.revision,seat:view?.seat};$("confirm").onclick=()=>{if(actionDialog!==expected||room!==expected.room||token!==expected.token||view?.revision!==expected.revision||view?.seat!==expected.seat){closeDialog();return toast("Game changed — choose the action again")}closeDialog();submit(a)}}
async function submit(a){selectedType=null;selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;return await post("actions",{action:a})}
let dialogReturnFocus=null;
function openDialog(title,html){$("toast").classList.remove("show");if($("dialog").hidden)dialogReturnFocus=document.activeElement;actionDialog=null;$("dialog").onkeydown=null;$("dialogTitle").textContent=title;$("dialogBody").className="";$("dialogBody").innerHTML=html;$("dialog").hidden=false;$("closeDialog").focus()}function closeDialog(){selectedInventorSecond=null;updateInventorSelection();const choice=actionDialog;actionDialog=null;$("dialog").hidden=true;if(choice?.kind==="improvement"){selectedType=null;selectedProgressCard=null;selectedActionTrack=null;selectedSource=null;if(view?.game)renderGame()}if(choice?.kind==="resource")document.querySelector(`#actionTray [data-type="${choice.type}"]`)?.focus();else if(dialogReturnFocus?.isConnected)dialogReturnFocus.focus()}$("closeDialog").onclick=closeDialog;
$("zoomIn").onclick=()=>{zoom=Math.min(2.5,zoom*1.25);updateBoardViewport(view?.game)};$("zoomOut").onclick=()=>{zoom=Math.max(.65,zoom/1.25);updateBoardViewport(view?.game)};$("resetView").onclick=fitBoard;
$("view2d").onclick=()=>setBoardMode("2d");$("viewHD2d").onclick=()=>setBoardMode("hd2d");$("orbitBoard").onclick=()=>{orbitMode=!orbitMode;syncBoardMode()};
function syncThemeButton(){
  const dark=document.documentElement.dataset.theme==="dark",button=$("themeToggle");
  button.setAttribute("aria-pressed",String(dark));
  button.title=dark?"Switch to light theme":"Switch to dark theme";
  button.innerHTML=`<span aria-hidden="true">${dark?"☀":"☾"}</span><span class="theme-label">${dark?"Light":"Dark"}</span>`;
}
$("closeMapPreview").onclick=clearMapPreview;
$("log").addEventListener("focusin",e=>$("log").previewFocusIn?.(e));
$("log").addEventListener("focusout",e=>$("log").previewFocusOut?.(e));
$("themeToggle").onclick=()=>{
  const theme=document.documentElement.dataset.theme==="dark"?"light":"dark";
  document.documentElement.dataset.theme=theme;
  try{localStorage.setItem("catan:theme",theme)}catch{}
  syncThemeButton();
};
syncThemeButton();

try{if(["3d","hd2d"].includes(localStorage.getItem("catan:board-view")))boardMode="hd2d"}catch{}
syncBoardMode();
function beginBoardDrag(e){if(boardMode==="hd2d")return startSceneDrag(e);if(!view?.game||(e.button!=null&&e.button!==0)||e.target.closest?.("[data-kind].legal"))return;e.preventDefault?.();finishBoardCamera();let {l}=layoutData(view.game),vb=l.view_box||l.viewBox||{x:0,y:0,width:l.width||900,height:l.height||650},conversion=dragConversion($("board"),vb);if(!conversion)return;drag={pointerId:e.pointerId,x:e.clientX,y:e.clientY,pan:{...pan},conversion};$("boardViewport").classList.add("dragging");$("boardStage").classList.add("camera-moving");$("boardViewport").setPointerCapture(e.pointerId)}
function moveBoardDrag(e){if(!drag||e.pointerId!==drag.pointerId)return;if(!view?.game){drag=null;return}if(drag.scene3d)return moveBoardDrag3D(e);let dx=e.clientX-drag.x,dy=e.clientY-drag.y,c=drag.conversion;pan={x:drag.pan.x+c.xx*dx+c.xy*dy,y:drag.pan.y+c.yx*dx+c.yy*dy};scheduleBoardViewport()}
function endBoardDrag(e){if(drag&&e.pointerId===drag.pointerId){if(drag.scene3d)return endBoardDrag3D(e);drag=null;finishBoardCamera()}}
function zoomBoardWheel(e){
  if(!view?.game||drag||e.ctrlKey||e.metaKey||!Number.isFinite(e.deltaY)||!e.deltaY)return;
  if(boardMode==="hd2d")return zoomBoardWheel3D(e);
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
 if(boardMode!=="hd2d"||!view?.game||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key))return;e.preventDefault();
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
// The log, statistics and settings drawer starts closed so the board gets the
// full width; each viewer's choice is remembered on this device.
function setTableSidebar(open,{focus=true}={}){$("table").classList.toggle("sidebar-open",open);$("toggleSidebar").setAttribute("aria-expanded",String(open));try{localStorage.setItem("catan:sidebar",open?"open":"closed")}catch{}if(!focus)return;if(open)$("closeSidebar").focus();else $("toggleSidebar").focus()}
try{if(localStorage.getItem("catan:sidebar")==="open")setTableSidebar(true,{focus:false})}catch{}
$("toggleSidebar").onclick=()=>setTableSidebar(!$("table").classList.contains("sidebar-open"));
// The View menu (board style, zoom, legend) closes on an outside click or Escape.
document.addEventListener("click",e=>{const menu=$("viewMenu");if(menu?.open&&!menu.contains(e.target))menu.open=false});
document.addEventListener("keydown",e=>{const menu=$("viewMenu");if(e.key==="Escape"&&menu?.open){menu.open=false;menu.querySelector("summary")?.focus()}});
$("gameResults").onclick=()=>{if(view?.game?.winner!=null)showGameSummary(view.game)};
$("closeSidebar").onclick=()=>setTableSidebar(false);
function dismissTopLayer(e){
  if(e.key!=="Escape"||e.defaultPrevented||e.isComposing)return;
  if(!$("dialog").hidden){e.preventDefault();closeDialog()}
  else if(!$("eventNotice").hidden){e.preventDefault();dismissEventNotice()}
  else if(!$("infoPopover").hidden){e.preventDefault();closeInfoPopover(true)}
  else if(!$("mapPreviewCaption").hidden){e.preventDefault();clearMapPreview()}
  else if(routeHighlight.pinned!=null&&routeHighlight.room===view?.room){e.preventDefault();clearRouteHighlight()}
  else if($("table").classList.contains("sidebar-open")){e.preventDefault();setTableSidebar(false)}
  else if(selectedType||selectedSource){e.preventDefault();const type=selectedType;selectedType=null;selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;if(view?.game)renderGame();document.querySelector(`#actionTray [data-type="${type}"]`)?.focus()}
}
document.addEventListener("keydown",dismissTopLayer);
// Seat chips: hover/focus previews a longest road, a tap or click pins it; the card opens details.
const roadChip=e=>e.target.closest?.("[data-road-player]");
$("players").addEventListener("click",e=>{const road=roadChip(e);if(road)return toggleRoutePin(Number(road.dataset.roadPlayer));const card=e.target.closest?.("[data-player]");if(card)toggleInfoPopover("player",Number(card.dataset.player))});
$("players").addEventListener("keydown",e=>{if((e.key==="Enter"||e.key===" ")&&e.target.matches?.("[data-player]")){e.preventDefault();toggleInfoPopover("player",Number(e.target.dataset.player))}});
$("players").addEventListener("pointerover",e=>{const road=roadChip(e);if(road&&e.pointerType!=="touch")setRouteHover(Number(road.dataset.roadPlayer))});
$("players").addEventListener("pointerout",e=>{const road=roadChip(e);if(road&&!road.contains(e.relatedTarget)&&routeHighlight.hover!=null)setRouteHover(null)});
$("players").addEventListener("focusin",e=>{const road=roadChip(e);if(road&&road.matches(":focus-visible"))setRouteHover(Number(road.dataset.roadPlayer))});
$("players").addEventListener("focusout",e=>{if(roadChip(e)&&routeHighlight.hover!=null)setRouteHover(null)});
$("roadStatus").addEventListener("click",()=>toggleInfoPopover("road",null));
$("bankStrip").addEventListener("click",e=>{const chip=e.target.closest?.("[data-bank]");toggleInfoPopover("bank",chip?.dataset.bank||null)});
// On phones the details sheet covers the board, so showing a road also closes the sheet.
$("infoPopover").addEventListener("click",e=>{const road=roadChip(e);if(!road)return;toggleRoutePin(Number(road.dataset.roadPlayer));if($("infoPopover").classList.contains("sheet")&&routeHighlight.pinned!=null)closeInfoPopover(false)});
$("closeInfoPopover").onclick=()=>closeInfoPopover(true);
document.addEventListener("pointerdown",e=>{lastPointerDown={x:e.clientX,y:e.clientY}},true);
document.addEventListener("pointerover",e=>{if(routeHighlight.hover!=null&&e.pointerType!=="touch"&&!roadChip(e)&&!document.activeElement?.matches?.("[data-road-player]:focus-visible"))setRouteHover(null)});
document.addEventListener("click",e=>{
  const target=e.target,dragged=lastPointerDown&&Math.hypot(e.clientX-lastPointerDown.x,e.clientY-lastPointerDown.y)>6;
  if(infoPopover&&!target.closest?.("#infoPopover,#players [data-player],#bankStrip,#roadStatus,#barbarianShip,#dialog"))closeInfoPopover(false);
  if(routeHighlight.pinned!=null&&!dragged&&!target.closest?.("[data-road-player],#infoPopover,#dialog"))clearRouteHighlight();
});
window.addEventListener("resize",()=>positionInfoPopover());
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
  selectedType=null;selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;const generation=sessionGeneration;let failure=null;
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
        testFeedback=null;selectedType=null;selectedSource=null;selectedProgressCard=null;selectedActionTrack=null;selectedInventorHex=null;selectedInventorSecond=null;closeDialog();toast("Test case loaded · bots paused");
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
  if(hasCitiesKnights()&&!t.editing){
    panel.insertAdjacentHTML("beforeend",`<div class="test-case-files"><strong>Progress card test</strong><p class="test-help">Gives ${esc(view.seats[t.player]?.name||"this seat")} one of every progress card, with the knights, resources and rival points each card needs. A checkpoint is saved, so use Restore checkpoint between cards.</p><button id="cardLab">Load all progress cards</button><button id="cardLabRoll">Load before the roll (Alchemist)</button></div>`);
    $("cardLab").onclick=()=>testCommand("card_lab");$("cardLabRoll").onclick=()=>testCommand("card_lab",{before_roll:true});
  }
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
  let commodities=view.game.you.commodities||{};openDialog("Set hand",`<p>Resources transfer to/from the bank; total supply stays at ${view.game.supply?.resources??19} of each.${hasCitiesKnights()?` Commodity supply stays at ${view.game.supply?.commodities??12} each.`:""}</p>${Object.entries(view.game.you.resources).map(([r,n])=>`<label>${pretty(r)}<input class="test-resource" data-resource="${r}" type="number" min="0" max="${view.game.supply?.resources??19}" value="${n}"></label>`).join("")}${Object.entries(commodities).map(([c,n])=>`<label>${pretty(c)}<input class="test-commodity" data-commodity="${c}" type="number" min="0" max="${view.game.supply?.commodities??12}" value="${n}"></label>`).join("")}<button id="setHand" class="primary">Set hand</button>`);
  $("setHand").onclick=e=>{let resources=Object.fromEntries([...document.querySelectorAll(".test-resource")].map(e=>[e.dataset.resource,+e.value])),data={kind:"hand",player:view.test.player,resources};if(hasCitiesKnights())data.commodities=Object.fromEntries([...document.querySelectorAll(".test-commodity")].map(e=>[e.dataset.commodity,+e.value]));return submitPositionDialog(e.currentTarget,"patch",data)};
}
function editCards(){
  let progress=["ALCHEMIST","CRANE","ENGINEER","INVENTOR","IRRIGATION","MEDICINE","MINING","PRINTER","ROAD_BUILDING","SMITH","COMMERCIAL_HARBOR","MASTER_MERCHANT","MERCHANT","MERCHANT_FLEET","RESOURCE_MONOPOLY","TRADE_MONOPOLY","BISHOP","CONSTITUTION","DESERTER","DIPLOMAT","INTRIGUE","SABOTEUR","SPY","WARLORD","WEDDING"],cards=hasCitiesKnights()?progress:["KNIGHT","VICTORY_POINT","ROAD_BUILDING","YEAR_OF_PLENTY","MONOPOLY"];openDialog(hasCitiesKnights()?"Progress cards":"Development cards",`<label>Card<select id="testCard">${cards.map(c=>`<option value="${c}">${pretty(c)}</option>`).join("")}</select></label><label>Move card<select id="cardDestination"><option value="ready">Deck → playable hand</option>${hasCitiesKnights()?"":'<option value="new">Deck → bought this turn</option>'}<option value="return">Hand → deck</option></select></label><button id="setCard" class="primary">Move one card</button>`);
  $("setCard").onclick=e=>{let card=$("testCard").value,destination=$("cardDestination").value,kind=hasCitiesKnights()?"progress_card":"card";return submitPositionDialog(e.currentTarget,"patch",{kind,player:view.test.player,card,destination})};
}
function editHistory(){
  let h=view.test.history,improvements=h.improvements||{};
  openDialog("Player history",`<p>These facts cannot be inferred from the board. Available island IDs: ${(view.test.islands||[]).map(esc).join(", ")}.</p><label>Played development knights<input id="playedKnights" type="number" min="0" max="${view.game.supply?.knights??14}" value="${h.played_knights??0}"></label><p>New-island bonus VP is not awarded by placing pieces in the editor. Enter the total bonus already earned below, and keep home/previously settled islands consistent with that history.</p><label>Earned island bonus points<input id="islandPoints" type="number" min="0" max="100" value="${h.island_points??0}"></label><label>Home islands (comma separated)<input id="homeIslands" value="${esc((h.home_islands||[]).join(","))}"></label><label>Previously settled islands (comma separated)<input id="settledIslands" value="${esc((h.settled_islands||[]).join(","))}"></label>${hasCitiesKnights()?`<fieldset><legend>Cities & Knights</legend>${["SCIENCE","TRADE","POLITICS"].map(track=>`<label>${pretty(track)} improvement<input class="test-improvement" data-track="${track}" type="number" min="0" max="5" value="${improvements[track]??0}"></label>`).join("")}<label>Defender victory points<input id="defenderPoints" type="number" min="0" max="100" value="${h.defender_points??0}"></label><label>Progress victory points<input id="progressVP" type="number" min="0" max="5" value="${h.progress_vp??0}"></label></fieldset>`:""}<button id="setHistory" class="primary">Set history</button>`);
  $("setHistory").onclick=e=>{let data={played_knights:+$("playedKnights").value,island_points:+$("islandPoints").value,home_islands:$("homeIslands").value.split(",").map(x=>x.trim()).filter(Boolean),settled_islands:$("settledIslands").value.split(",").map(x=>x.trim()).filter(Boolean)};if(hasCitiesKnights()){data.improvements=Object.fromEntries([...document.querySelectorAll(".test-improvement")].map(e=>[e.dataset.track,+e.value]));data.defender_points=+$("defenderPoints").value;data.progress_vp=+$("progressVP").value}return submitPositionDialog(e.currentTarget,"patch",{kind:"history",player:view.test.player,...data})};
}
const retryDelay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function restoreSavedSession(code,attempts=3,delayMs=350){let savedToken=localStorage.getItem(`seafarers:${code}`);if(!savedToken){$("joinCode").value=code;selectLandingTab("join");return}sessionGeneration++;let generation=sessionGeneration;room=code;token=savedToken;view=null;for(let attempt=0;attempt<attempts;attempt++){try{return enter(await api(`/rooms/${code}`,{},savedToken))}catch(error){if(generation!==sessionGeneration)return;if(error.status===403||error.status===404)return terminalSession(error,code,savedToken,generation);if(attempt+1<attempts)await retryDelay(delayMs*(attempt+1))}}if(generation===sessionGeneration&&room===code&&token===savedToken)showReconnect(code)}
$("reconnectBtn").onclick=async()=>{$("reconnectBtn").disabled=true;$("reconnectBtn").textContent="Reconnecting…";try{await restoreSavedSession(room,3,350)}finally{$("reconnectBtn").disabled=false;$("reconnectBtn").textContent="Reconnect"}};
$("leaveReconnect").onclick=()=>{let code=room;abandonReconnect();$("joinCode").value=code;selectLandingTab("join")};
async function restoreSeatLink(){
  // A local launcher may provide the seat credential in the fragment. It is
  // never sent in an HTTP URL and is removed from browser history immediately.
  const [rawCode,seatToken]=location.hash.slice(1).split("/");
  const code=rawCode.toUpperCase();
  if(seatToken&&/^[A-Z2-9]{6}$/.test(code)&&/^[A-Za-z0-9_-]+$/.test(seatToken)){
    localStorage.setItem(`seafarers:${code}`,seatToken);
    history.replaceState(null,"",`${location.pathname}${location.search}#${code}`);
  }
  if(code)await restoreSavedSession(code);
}
(async()=>{if(location.hash==="#lab"){const s=document.createElement("script");s.src=(document.querySelector('script[src$="app.js"]')?.getAttribute("src")||"/assets/app.js").replace(/app\.js$/,"lab.js")+"?v="+Date.now();document.body.appendChild(s);return}await restoreSeatLink()})();
// Close an open tray menu on an outside click or Escape.
document.addEventListener("click",e=>{if(trayMenu&&!e.target.closest?.(".tray-menu-group")){trayMenu=null;if(view?.game)renderActions(view.game)}});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&trayMenu){trayMenu=null;if(view?.game)renderActions(view.game)}});
addEventListener("resize",()=>fitTrayMenu());
