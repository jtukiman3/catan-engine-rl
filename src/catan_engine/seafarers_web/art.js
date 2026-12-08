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
