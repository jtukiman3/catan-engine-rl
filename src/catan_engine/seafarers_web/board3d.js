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
  const canvas=document.createElement('canvas');canvas.width=1024;canvas.height=1024;const ctx=canvas.getContext('2d');this.atlasItems=new Map();let index=0;
  const item=(key,draw,w=42,h=42)=>{const column=index%8,row=Math.floor(index/8),x=column*128,y=row*128;ctx.save();ctx.translate(x,y);draw(ctx);ctx.restore();this.atlasItems.set(key,{u:x/canvas.width,v:y/canvas.height,du:128/canvas.width,dv:128/canvas.height,w,h});index++;};
  for(let n=2;n<=12;n++)item('n'+n,c=>{const hot=n===6||n===8;c.fillStyle='#193c4440';c.beginPath();c.arc(64,68,57,0,TAU);c.fill();c.fillStyle='#fff5d8';c.strokeStyle=hot?'#b5322d':'#927348';c.lineWidth=4;c.beginPath();c.arc(64,62,54,0,TAU);c.fill();c.stroke();c.fillStyle=hot?'#b5322d':'#293d40';c.font='800 57px system-ui,sans-serif';c.textAlign='center';c.fillText(n,64,76);c.font='bold 20px sans-serif';c.fillText('•'.repeat(6-Math.abs(7-n)),64,102);});
  const names={BRICK:'Brick',LUMBER:'Lumber',WOOL:'Wool',GRAIN:'Grain',ORE:'Ore',ANY:'Any'};
  for(const [resource,name] of Object.entries(names))item('port'+resource,c=>{c.fillStyle='#fff1cd';c.strokeStyle='#856749';c.lineWidth=4;c.beginPath();c.roundRect(3,20,122,87,12);c.fill();c.stroke();c.fillStyle='#29494b';c.textAlign='center';c.font='bold 30px sans-serif';c.fillText(resource==='ANY'?'3:1':'2:1',64,58);c.font='bold 22px sans-serif';c.fillText(name,64,88);},47,47);
  for(const text of ['?','1','2','3','S','T','P'])item('badge'+text,c=>{c.fillStyle='#fff5d9';c.strokeStyle='#4a6768';c.lineWidth=5;c.beginPath();c.arc(64,64,46,0,TAU);c.fill();c.stroke();c.fillStyle='#234349';c.font='bold 62px sans-serif';c.textAlign='center';c.fillText(text,64,86);},22,22);
  for(const kind of ['robber','pirate'])item('token'+kind,c=>{c.fillStyle='#fff4d5';c.strokeStyle='#a54735';c.lineWidth=6;c.beginPath();c.roundRect(3,39,122,50,14);c.fill();c.stroke();c.fillStyle='#713524';c.font='bold 25px sans-serif';c.textAlign='center';c.fillText(kind.toUpperCase(),64,74);},46,46);
  for(let owner=0;owner<(this.knightColors||[]).length;owner++)for(const active of [false,true])for(let level=1;level<=3;level++)item(`knight-${owner}-${active}-${level}`,c=>{c.translate(17,9);c.scale(2,2);CatanArt.paintKnightBadge(c,this.knightColors[owner],active,level)},48,48);
  const gl=this.gl;this.texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,this.texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,canvas);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
 }
 model(kind,color){const key=kind+color;if(!this.models.has(key))this.models.set(key,CatanArt.model(kind,color,false));return this.models.get(key);}
 upload(name,data){const gl=this.gl;gl.bindBuffer(gl.ARRAY_BUFFER,this.buffers[name]);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),name==='terrain'?gl.STATIC_DRAW:gl.DYNAMIC_DRAW);this.counts[name]=data.length/(name==='labels'?7:6);}
 setGame(g,targets,colors,selected){
  if(this.lost)throw Error('3D context unavailable');
  this.dirty=true;this.game=g;this.targets=targets;this.colors=colors;this.layout=g.layout;const l=g.layout,hexes=l.hexes,vertices=l.vertices,surface=boardSurface(l);
  if(JSON.stringify(this.knightColors)!==JSON.stringify(colors)){this.knightColors=colors.slice();this.gl.deleteTexture(this.texture);this.makeAtlas();}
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
   if(legal)mesh.line(a,b,piece?18:id===selected?12:9,9.2,id===selected?'#fff8c4':'#ffe36c');
   if(piece){const angle=Math.atan2(b.y-a.y,b.x-a.x),ship=piece.kind==='SHIP';if(!ship){const x=(a.x+b.x)/2,y=(a.y+b.y)/2,dx=Math.cos(angle)*21,dy=Math.sin(angle)*21;mesh.line({x:x-dx,y:y-dy},{x:x+dx,y:y+dy},12,9.1,'#fff0d1');}mesh.model(this.model(ship?'ship':'road',colors[piece.owner]),(a.x+b.x)/2,(a.y+b.y)/2,ship?5:9.3,ship?.67:.94,angle);}
  }
  const walls=new Set(Array.isArray(g.walls)?g.walls:Object.keys(g.walls||{}));
  for(const [id,v] of Object.entries(vertices)){
   const piece=g.buildings?.[id],knight=g.knights?.[id],legal=targets.legalV.has(id);
   if(legal||surface.landVertices.has(id))mesh.disc(v.x,v.y,9,legal?9:1.7,legal?'#ffe36c':'#65795f');
   if(piece){const color=colors[piece.owner];mesh.disc(v.x,v.y,9.2,15,'#fff1cc');mesh.disc(v.x,v.y,9.3,12,color);if(walls.has(id))mesh.model(this.model('wall',color),v.x,v.y,10,.85);mesh.model(this.model(piece.kind==='SETTLEMENT'?'settlement':'city',color),v.x,v.y,10,.8);
    if(piece.kind==='METROPOLIS'){const track=g.metropolis_tracks?.[id]||'';labels.push({key:'badge'+(track[0]||'S'),x:v.x,y:v.y,z:52});}
   }else if(knight){const color=colors[knight.owner];mesh.disc(v.x,v.y,9.2,13,'#fff1cc');mesh.disc(v.x,v.y,9.3,11,color);if(legal)mesh.disc(v.x,v.y,9.4,16,'#ffe36c');labels.push({key:`knight-${knight.owner}-${!!knight.active}-${CatanArt.knightStrength(knight.level)}`,x:v.x,y:v.y,z:22});}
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
