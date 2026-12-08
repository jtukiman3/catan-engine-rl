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
