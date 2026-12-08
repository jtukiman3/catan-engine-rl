const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
let painted=0;
const ctx=new Proxy({}, {get:(o,key)=>key in o?o[key]:(...args)=>{painted++;},set:(o,key,value)=>(o[key]=value,true)});
const context=vm.createContext({document:{createElement:()=>({getContext:()=>ctx})},Path2D:class{}});
for(const file of ['art.js','hd-art.js','board3d.js'])vm.runInContext(fs.readFileSync('src/catan_engine/seafarers_web/'+file,'utf8'),context);
const colors=['#e9785c','#55a9d1','#e5b74f','#83b488','#b08cdb','#d0b8a0'];
// Every playable illustration must paint without the standalone demo or Three.js.
for(const color of colors)for(const kind of ['tree','wheat','harvest','sheep','rock','kiln','gold','house','city','wall','metropolis-science','metropolis-trade','metropolis-politics','ship','merchant','robber','pirate',...Array.from({length:3},(_,i)=>[`knight-${i+1}-active`,`knight-${i+1}-inactive`]).flat()]){
 const art=context.CatanHDArt.spriteArt(kind,color);
 assert.equal(art.canvas.width,64);assert.equal(art.canvas.height,64);
 assert.equal(art,context.CatanHDArt.spriteArt(kind,color),'reuse cached pixel artwork');
}
for(const kind of ['forest','pasture','fields','hills','mountains','desert','gold','sea','hidden']){
 const canvas=context.CatanHDArt.groundArt(kind);
 assert.equal(canvas.width,64);assert.equal(canvas,context.CatanHDArt.groundArt(kind),'reuse deterministic terrain textures');
}
for(const kind of ['BRICK','LUMBER','WOOL','GRAIN','ORE','ANY'])assert.equal(context.CatanHDArt.harborArt(kind).width,128);
assert.ok(painted>1000);
const board=Object.create(context.CatanBoard3D.Board3D.prototype);
Object.assign(board,{hd:true,knightColors:colors,gl:new Proxy({}, {get:(_o,key)=>key==='createTexture'?()=>({}):()=>{}})});
board.makeAtlas();
assert.ok(board.atlasItems.size>128,'all six owners and knight states fit, not just four players');
for(const [key,item] of board.atlasItems){assert.ok(item.u>=0&&item.v>=0&&item.u+item.du<=1&&item.v+item.dv<=1,`${key} exceeds the sprite atlas`);}
for(let owner=0;owner<6;owner++)for(const key of [`hd-knight-${owner}-true-3`,`hd-wall-${owner}`,`hd-metropolis-${owner}-science`,`hd-metropolis-${owner}-politics`,`owner-${owner}`])assert.ok(board.atlasItems.has(key));
for(const kind of ['forest','pasture','fields','hills','mountains','desert','gold','sea','hidden'])assert.ok(board.atlasItems.has('ground-'+kind));
console.log('HD-2D: self-contained artwork, cache reuse and six-player atlas bounds passed');
// Contact shadows must meet the sprite anchor, fade out, and vanish with it.
const sprite={key:'hd-rock',x:120,y:75,z:8.3,foot:true};
const shadow=context.CatanBoard3D.contactShadows([sprite],board.atlasItems);
assert.equal(shadow.length,24*3*7);
for(let i=0;i<shadow.length;i+=21){
 assert.equal(shadow[i],sprite.x);assert.equal(shadow[i+1],sprite.y);
 assert.equal(shadow[i+6],.24);assert.equal(shadow[i+13],0);assert.equal(shadow[i+20],0);
}
assert.equal(context.CatanBoard3D.contactShadows([],board.atlasItems).length,0,'a hidden prop leaves no shadow');
console.log('Contact shadows: centered feet, transparent edges and no orphan shadow passed');
