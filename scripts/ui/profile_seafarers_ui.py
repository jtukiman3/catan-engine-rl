"""Profile a separate test room; requires Playwright and Chromium.

Run: python scripts/profile_seafarers_ui.py --url http://127.0.0.1:8766
Timings are browser JavaScript costs, not GPU frame-rate measurements.
"""
import argparse
import json
from playwright.sync_api import sync_playwright
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--url',default='http://127.0.0.1:8766')
args=parser.parse_args()
with sync_playwright() as p:
    b=p.chromium.launch(headless=True, executable_path='/usr/bin/chromium',args=['--no-sandbox'])
    page=b.new_page(viewport={'width':1920,'height':1080})
    page.route('**/api/rooms',lambda route:route.continue_(post_data=json.dumps({**route.request.post_data_json,'seed':42})))
    page.goto(args.url)
    page.wait_for_function("!document.querySelector('#createRoomBtn').disabled")
    page.locator('#createName').fill('Performance check')
    page.locator('#createRoomBtn').click()
    page.locator('#fillBots').click()
    page.locator('#readyBtn').click()
    page.locator('#startBtn').click()
    page.wait_for_selector('#board .hex')
    result=page.evaluate('''async()=>{
      clearInterval(poll);
      const svg=document.querySelector('#board');
      const art=CatanArt.model;let artCalls=0;CatanArt.model=(...args)=>{artCalls++;return art(...args)};
      const percentile=(xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.floor((xs.length-1)*p)];
      const bench=fn=>{const samples=[];for(let i=0;i<30;i++){let t=performance.now();fn(i);samples.push(performance.now()-t)}return {median_ms:percentile(samples,.5),p95_ms:percentile(samples,.95)}};
      const redraw=bench(i=>{selectedType=i%2?'setup_settlement':null;renderBoard(view.game)});
      const observer=new MutationObserver(()=>{});observer.observe(svg,{childList:true,subtree:true});
      const vb=view.game.layout.view_box;drag={pointerId:7,x:0,y:0,pan:{...pan},conversion:dragConversion(svg,vb)};artCalls=0;
      const panTime=bench(i=>moveBoardDrag({pointerId:7,clientX:i*2,clientY:i}));
      const panArtCalls=artCalls,panMutations=observer.takeRecords().filter(x=>x.type==='childList').length;observer.disconnect();drag=null;
      const network=[];for(let i=0;i<10;i++){let t=performance.now();await api('/rooms/'+room);network.push(performance.now()-t)}
      return {nodes:svg.querySelectorAll('*').length,redraw,pan:panTime,pan_art_calls:panArtCalls,pan_child_mutations:panMutations,get_room_median_ms:percentile(network,.5),get_room_p95_ms:percentile(network,.95)};
    }''')
    print(json.dumps(result,indent=2));b.close()
