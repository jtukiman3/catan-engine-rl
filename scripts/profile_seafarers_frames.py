"""Trace grab-and-drag frames in a separate test room using headless Chromium.

Compares the previous SVG camera with the composited camera on the same board.
Results reflect this browser/machine, not guaranteed physical display frame rates.
"""
import argparse
import json
from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--url', default='http://127.0.0.1:8766')
args = parser.parse_args()
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path='/usr/bin/chromium', args=['--no-sandbox'])
    page = browser.new_page(viewport={'width':2560, 'height':1440})
    page.route('**/api/rooms', lambda route: route.continue_(post_data=json.dumps({**route.request.post_data_json, 'seed':42})))
    page.goto(args.url)
    page.locator('#createName').fill('Drag frame profiling')
    page.locator('#createRoomBtn').click()
    page.locator('#fillBots').click()
    page.locator('#readyBtn').click()
    page.locator('#startBtn').click()
    page.wait_for_selector('#board .hex')
    page.evaluate('clearInterval(poll); globalThis.compositedCamera=updateBoardViewport')
    session = page.context.new_cdp_session(page)
    events, completed = [], []
    session.on('Tracing.dataCollected', lambda event: events.extend(event['value']))
    session.on('Tracing.tracingComplete', lambda event: completed.append(True))
    for mode in ['svg_camera', 'composited_camera']:
        page.evaluate('''mode=>{
            resetBoardCamera();zoom=1;pan={x:0,y:0};
            updateBoardViewport=compositedCamera;
            if(mode==='svg_camera')updateBoardViewport=g=>{
                let {l}=layoutData(g),vb=l.view_box,visible=boardViewport(vb);
                $('boardStage').style.transform='none';
                $('board').setAttribute('viewBox',`${visible.x} ${visible.y} ${visible.width} ${visible.height}`);
                return vb;
            };
            updateBoardViewport(view.game);
        }''', mode)
        bounds=page.locator('#boardViewport').bounding_box()
        page.mouse.move(bounds['x']+8, bounds['y']+bounds['height']/2)
        page.mouse.down()
        events.clear(); completed.clear()
        session.send('Tracing.start', {'categories':'devtools.timeline','transferMode':'ReportEvents'})
        result=page.evaluate('''async()=>{
            let last,frames=[],start={x:drag.x,y:drag.y,id:drag.pointerId};
            await new Promise(done=>{let i=0;function tick(t){
                if(last!==undefined)frames.push(t-last);last=t;
                moveBoardDrag({pointerId:start.id,clientX:start.x+80*Math.sin(i/12),clientY:start.y+30*Math.cos(i/12)});
                if(++i<100)requestAnimationFrame(tick);else done();
            }requestAnimationFrame(tick)});
            let sorted=frames.slice().sort((a,b)=>a-b);
            return {median_frame_ms:sorted[49],p95_frame_ms:sorted[94],frames_over_25ms:frames.filter(t=>t>25).length};
        }''')
        page.mouse.up()
        session.send('Tracing.end')
        while not completed:
            page.wait_for_timeout(50)
        paints=[e for e in events if e.get('name')=='Paint' and e.get('ph')=='X']
        result.update(paint_ms=sum(e.get('dur',0)/1000 for e in paints),paint_events=len(paints))
        print(mode, json.dumps(result), flush=True)
    browser.close()
