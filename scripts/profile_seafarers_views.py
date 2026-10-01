"""Measure camera frames on the same position in baseline 2D, current 2D and 3D."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--url',default='http://127.0.0.1:8879')
parser.add_argument('--baseline')
parser.add_argument('--quality', choices=['balanced','sharp','economy'], default='balanced')
args=parser.parse_args()
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,executable_path='/usr/bin/chromium',args=['--no-sandbox'])
    seed=browser.new_page()
    seed.route('**/api/rooms', lambda route:route.continue_(post_data=json.dumps({**route.request.post_data_json,'seed':42})))
    seed.goto(args.url)
    seed.locator('#createName').fill('View frame profiling')
    seed.locator('#createRoomBtn').click();seed.locator('#fillBots').click();seed.locator('#readyBtn').click();seed.locator('#startBtn').click()
    for _ in range(4):
        seed.wait_for_function('view.game.legal_actions.length>0')
        seed.evaluate('submit(view.game.legal_actions[0])')
    seed.wait_for_function("view.game.phase==='roll'")
    seed.locator('#enableTest').click()
    seed.wait_for_function('view.bots_paused')
    snapshot=seed.evaluate('({token,view})')
    seed.close()
    modes=(['baseline_2d'] if args.baseline else [])+['2d','3d','3d_orbit']
    for mode in modes:
        page=browser.new_page(viewport={'width':2560,'height':1440})
        if mode=='baseline_2d':
            directory=Path(args.baseline)
            page.route(args.url+'/',lambda route:route.fulfill(path=str(directory/'index.html'),content_type='text/html'))
            for name in ['app.js','art.js','fixes.css','refresh.css']:
                page.route('**/assets/'+name,lambda route,request,name=name:route.fulfill(path=str(directory/name),content_type='text/javascript' if name.endswith('.js') else 'text/css'))
        page.goto(args.url)
        page.evaluate('r=>{enter(r);clearInterval(poll)}',snapshot)
        if mode!='baseline_2d':
            page.evaluate('q=>{boardQuality=q;syncBoardQuality()}',args.quality)
        if mode.startswith('3d'):
            page.locator('#view3d').click()
            assert page.evaluate('boardMode')=='3d'
            if mode=='3d_orbit':page.locator('#orbitBoard').click()
        page.evaluate('zoom=1.6;updateBoardViewport(view.game)')
        box=page.locator('#boardViewport').bounding_box()
        page.mouse.move(box['x']+5,box['y']+box['height']/2)
        page.mouse.down()
        result=page.evaluate('''async()=>{
            const samples=[],cpu=[],start={x:drag.x,y:drag.y,id:drag.pointerId};let last;
            const renderer=typeof board3D!=='undefined'?board3D:null,uploads=renderer?{...renderer.metrics}:null;
            let update=updateBoardViewport;updateBoardViewport=g=>{const t=performance.now();const result=update(g);cpu.push(performance.now()-t);return result};
            await new Promise(done=>{let i=0;function tick(t){
                if(i>=15&&last!==undefined)samples.push(t-last);last=t;
                moveBoardDrag({pointerId:start.id,clientX:start.x+80*Math.sin(i/12),clientY:start.y+30*Math.cos(i/12)});
                if(++i<115)requestAnimationFrame(tick);else done();
            }requestAnimationFrame(tick)});
            updateBoardViewport=update;
            const percentile=(xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.floor((xs.length-1)*p)];
            const extension=renderer?.gl.getExtension('WEBGL_debug_renderer_info');
            return {median_ms:percentile(samples,.5),p95_ms:percentile(samples,.95),over_25ms:samples.filter(t=>t>25).length,frames:samples.length,update_p95_ms:percentile(cpu,.95),uploads_before:uploads,uploads_after:renderer?.metrics,renderer:extension?renderer.gl.getParameter(extension.UNMASKED_RENDERER_WEBGL):null};
        }''')
        page.mouse.up()
        print(mode,json.dumps(result),flush=True)
        page.close()
    browser.close()
