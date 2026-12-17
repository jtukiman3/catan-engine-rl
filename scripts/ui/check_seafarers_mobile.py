"""Cross-engine mobile audit with traces, delayed requests and offline recovery.

Runs an isolated server and rooms. WebKit on Linux is Safari-engine coverage,
not real iOS. Chromium device emulation is not real Android. Requires Playwright.
"""
import argparse
import json
import time
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from catan_engine.seafarers_server import RoomApplication, make_handler

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--engine', choices=['chromium','webkit'], required=True)
parser.add_argument('--webkit-executable')
parser.add_argument('--out', type=Path, default=Path('work/mobile-realism-20261002'))
args = parser.parse_args()
out = args.out / args.engine
out.mkdir(parents=True, exist_ok=True)
server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(RoomApplication()))
Thread(target=server.serve_forever, daemon=True).start()
url = f'http://127.0.0.1:{server.server_port}'
errors, measurements = [], []
try:
    with sync_playwright() as p:
        desktop_browser = p.chromium.launch(executable_path='/usr/bin/chromium', args=['--no-sandbox'])
        browser = desktop_browser if args.engine=='chromium' else p.webkit.launch(**({'executable_path':args.webkit_executable} if args.webkit_executable else {}))
        host = desktop_browser.new_page(viewport={'width':1440, 'height':900})
        device = 'iPhone 13' if args.engine=='webkit' else 'Pixel 7'
        profile = {k:v for k,v in p.devices[device].items() if k!='default_browser_type'}
        phone_context = browser.new_context(**profile, record_video_dir=str(out/'video'))
        phone_context.tracing.start(screenshots=True, snapshots=True, sources=True)
        # Request delay is an explicit deterministic stressor, not a claim about
        # a cellular network's bandwidth or the iPhone's CPU.
        def delay_request(route):
            time.sleep(.15)
            route.continue_()
        phone_context.route('**/api/**', delay_request)
        phone = phone_context.new_page()
        for page in [host, phone]:
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.goto(url)
        created = host.request.post(url+'/api/rooms', data={'name':'Desktop host', 'player_count':3, 'scenario_id':'new-shores', 'seed':42, 'random_first_player':False}).json()
        host.evaluate('r=>enter(r)', created)
        phone.goto(url+'/#'+created['view']['room'])
        phone.reload()
        phone.locator('#joinName').fill('Phone friend')
        phone.locator('#joinForm button').tap()
        phone.wait_for_function('view?.seat === 1')
        phone.screenshot(path=str(out/'phone-lobby.png'))
        host.evaluate('refresh()')
        host.locator('#fillBots').click()
        host.locator('#readyBtn').click()
        phone.evaluate('refresh()')
        phone.locator('#readyBtn').tap()
        host.wait_for_function('!$("startBtn").disabled')
        host.locator('#startBtn').click()
        phone.wait_for_selector('#board .hex')
        for width, height in [(320,568),(360,640),(390,740),(430,820),(844,390)]:
            phone.set_viewport_size({'width':width, 'height':height})
            phone.wait_for_timeout(100)
            sizes = phone.evaluate('''() => ({viewport:[innerWidth,innerHeight], overflow:document.documentElement.scrollWidth>innerWidth,
                board:$("boardViewport").getBoundingClientRect().toJSON(),
                controls:[...document.querySelectorAll('button,input,select')].filter(e=>e.checkVisibility()).map(e=>{const r=e.getBoundingClientRect();return {id:e.id,text:e.textContent.trim().slice(0,35),width:r.width,height:r.height,font:getComputedStyle(e).fontSize}}),
                numberFont: (()=>{const e=document.querySelector('.number-text'); return e?parseFloat(getComputedStyle(e).fontSize)*e.getScreenCTM().a:0})()})''')
            measurements.append(sizes)
            assert not sizes['overflow'], sizes
            assert 250 <= sizes['board']['height'] <= 640, sizes
            for c in sizes['controls']:
                if c['id'] in ['view2d','view3d','zoomIn','zoomOut','resetView','toggleSidebar']:
                    assert c['width'] >= 44 and c['height'] >= 44, c
            assert phone.evaluate('''() => {const p=document.querySelector('.players-panel').getBoundingClientRect(), b=document.querySelector('.board-panel').getBoundingClientRect();return p.bottom<=b.top+1 && $("players").getBoundingClientRect().bottom<=p.bottom}''')
            phone.evaluate('scrollTo(0,0)')
            phone.screenshot(path=str(out/f'phone-{width}x{height}.png'))
        phone.set_viewport_size({'width':390,'height':740})
        # Measure the actual action and dialog controls, beyond the toolbar.
        for selector in ['#actionTray button','.close']:
            for c in phone.locator(selector).all():
                if c.is_visible():
                    box=c.bounding_box()
                    assert box['width']>=44 and box['height']>=44, (selector,box)
        # Advance only the desktop player's setup, then use real touch taps.
        for _ in range(2):
            host.evaluate('submit(view.game.legal_actions[0])')
        phone.wait_for_function('view.game.legal_actions.some(a=>a.type==="setup_settlement")')
        phone.locator('#zoomIn').tap()
        phone.locator('#zoomIn').tap()
        assert phone.evaluate('zoom>1.5')
        # Choose a highlighted intersection closest to the viewport centre.
        vertex = phone.locator('#board .vertex.legal').evaluate_all('''es=>{const r=$("boardViewport").getBoundingClientRect();return es.map(e=>{const b=e.getBoundingClientRect();return {id:e.dataset.id,d:Math.hypot(b.x+b.width/2-r.x-r.width/2,b.y+b.height/2-r.y-r.height/2)}}).sort((a,b)=>a.d-b.d)[0].id}''')
        phone.locator(f'#board .vertex.legal[data-id="{vertex}"]').tap()
        phone.locator('#confirm').tap()
        phone.wait_for_function('view.game.phase==="setup_route"')
        phone.locator('#resetView').tap()
        phone.locator('#board .edge.legal').first.tap()
        phone.locator('#confirm').tap()
        phone.wait_for_function('view.game.phase!=="setup_route" || !view.game.legal_actions.length')
        phone.evaluate('pan={x:50,y:30};updateBoardViewport(view.game)')
        phone.locator('#resetView').tap()
        phone.wait_for_function('zoom===1 && pan.x===0 && pan.y===0')
        phone.locator('#toggleSidebar').tap()
        phone.locator('#closeSidebar').tap()
        assert not phone.locator('#tableSidebar').is_visible()
        # Supply hands through the host editor, then exchange cards between humans.
        host.evaluate('refresh()')
        control = 'async d=>{if(!await post("test",d))throw Error($("toast").textContent)}'
        for payload in [
            {'command':'enable'}, {'command':'edit'},
            {'command':'patch','kind':'hand','player':0,'resources':{'BRICK':0,'LUMBER':0,'WOOL':0,'GRAIN':2,'ORE':0}},
            {'command':'patch','kind':'hand','player':1,'resources':{'BRICK':3,'LUMBER':3,'WOOL':3,'GRAIN':3,'ORE':3}},
            {'command':'apply','player':1,'phase':'action'},
            {'command':'seat','player':0},
        ]:
            host.evaluate(control, payload)
        phone.wait_for_function('view.game.phase==="action" && view.game.you.resources.WOOL===3')
        for c in phone.locator('#actionTray button').all():
            box=c.bounding_box()
            assert box['width']>=44 and box['height']>=44, box
        phone.locator('#actionTray [data-type="propose_trade"]').tap()
        for c in phone.locator('#closeDialog,.trade-stepper button').all():
            box=c.bounding_box()
            assert box['width']>=44 and box['height']>=44, box
        phone.locator('#tradeTo').select_option('0')
        phone.locator('.trade-count[data-side="give"][data-resource="WOOL"]').fill('1')
        phone.locator('.trade-count[data-side="receive"][data-resource="GRAIN"]').fill('1')
        phone.screenshot(path=str(out/'phone-trade.png'))
        phone.locator('#tradeConfirm').tap()
        host.wait_for_selector('#tradeOffer',state='visible')
        host.locator('#actionTray [data-type="accept_trade"]').click()
        host.locator('#confirm').click()
        phone.wait_for_function('view.game.pending_trade===null && view.game.you.resources.WOOL===2 && view.game.you.resources.GRAIN===4')
        phone.reload()
        phone.wait_for_function('view?.seat===1 && view.game.you.resources.GRAIN===4')
        phone.locator('#hand').scroll_into_view_if_needed()
        phone.screenshot(path=str(out/'phone-actions.png'))
        # Loss/recovery while retaining the same private hand and seat.
        before = phone.evaluate('({seat:view.seat,hand:JSON.stringify(view.game.you.resources),token})')
        phone_context.set_offline(True)
        phone.evaluate('refresh()')
        phone.evaluate('refresh()')
        phone.wait_for_selector('#connectionStatus:not([hidden])')
        phone.screenshot(path=str(out/'offline.png'))
        phone_context.set_offline(False)
        phone.evaluate('refresh()')
        phone.wait_for_selector('#connectionStatus',state='hidden')
        assert phone.evaluate('({seat:view.seat,hand:JSON.stringify(view.game.you.resources),token})') == before
        # Both modal close and bank quantity input remain usable when the usable
        # screen shrinks, approximating layout pressure from an on-screen keyboard.
        phone.locator('#actionTray [data-type="maritime_trade"]').tap()
        phone.set_viewport_size({'width':390,'height':440})
        phone.locator('#bankTradeCount').fill('1')
        assert phone.locator('#bankTradeCount').evaluate('e=>parseFloat(getComputedStyle(e).fontSize)')>=16
        phone.locator('#closeDialog').tap()
        assert not phone.locator('#dialog').is_visible()
        phone.set_viewport_size({'width':390,'height':740})
        # A real dice-seven discard uses the illustrated resource chooser.
        host.evaluate('refresh()')
        for payload in [{'command':'edit'},{'command':'apply','player':1,'phase':'roll'},
                        {'command':'roll','die1':3,'die2':4},{'command':'seat','player':0}]:
            host.evaluate(control,payload)
        phone.wait_for_function('view.game.legal_actions.some(a=>a.type==="discard")')
        phone.locator('#actionTray [data-type="discard"]').tap()
        for width,height in [(320,568),(390,440)]:
            phone.set_viewport_size({'width':width,'height':height})
            assert phone.evaluate('document.documentElement.scrollWidth<=innerWidth')
            for c in phone.locator('#closeDialog,.picker-stepper button,.picker-art,.picker-buttons button').all():
                box=c.bounding_box()
                assert box['width']>=44 and box['height']>=44,(width,box)
            assert phone.evaluate('''() => {const r=document.querySelector('.modal-card').getBoundingClientRect();return r.top>=0 && r.bottom<=innerHeight+1}''')
        # Complete the discard using touch steppers rather than direct action API.
        count=phone.evaluate('view.game.legal_actions.find(a=>a.type==="discard").count')
        selected=0
        for resource,available in phone.evaluate('Object.entries(view.game.you.resources)'):
            for _ in range(min(available,count-selected)):
                phone.locator(f'.picker-stepper button[data-add="{resource}"]').tap()
                selected+=1
            if selected==count: break
        phone.locator('#resourceConfirm').tap()
        phone.wait_for_function('!view.game.legal_actions.some(a=>a.type==="discard")')
        phone.set_viewport_size({'width':390,'height':740})
        # Return to a supplied buildable position for the post-pan selection test.
        host.evaluate('refresh()')
        for payload in [{'command':'edit'},
                        {'command':'patch','kind':'hand','player':1,'resources':{'BRICK':3,'LUMBER':3,'WOOL':3,'GRAIN':3,'ORE':3}},
                        {'command':'apply','player':1,'phase':'action'},{'command':'seat','player':0}]:
            host.evaluate(control,payload)
        phone.wait_for_function('view.game.phase==="action" && view.game.you.resources.BRICK===3')
        # Test the drag followed by a touch tap. A failed tap is a failure; do
        # not relocate the gesture to conceal a potentially real interaction bug.
        if args.engine=='chromium':
            phone.locator('#actionTray [data-type="build_route"]').tap()
            phone.locator('#boardViewport').scroll_into_view_if_needed()
            r = phone.locator('#boardViewport').bounding_box()
            cdp = phone_context.new_cdp_session(phone)
            touch = {'x':r['x']+12,'y':r['y']+12, 'id':1}
            cdp.send('Input.dispatchTouchEvent', {'type':'touchStart','touchPoints':[touch]})
            for i in range(1,6):
                cdp.send('Input.dispatchTouchEvent', {'type':'touchMove','touchPoints':[{**touch,'x':touch['x']+6*i,'y':touch['y']+4*i}]})
                phone.wait_for_timeout(30)
            cdp.send('Input.dispatchTouchEvent', {'type':'touchEnd','touchPoints':[]})
            phone.wait_for_function('Math.abs(pan.x)+Math.abs(pan.y)>0 && drag===null')
            edge = phone.locator('#board .edge.legal').evaluate_all('''es=>{const r=$("boardViewport").getBoundingClientRect();return es.map(e=>{const b=e.getBoundingClientRect();return {id:e.dataset.id,d:Math.hypot(b.x+b.width/2-r.x-r.width/2,b.y+b.height/2-r.y-r.height/2)}}).sort((a,b)=>a.d-b.d)[0].id}''')
            before_routes=phone.evaluate('Object.keys(view.game.routes).length')
            phone.locator(f'#board .edge.legal[data-id="{edge}"]').tap()
            if phone.locator('#dialog .choice-grid button').count():
                phone.locator('#dialog .choice-grid button').first.tap()
            phone.locator('#confirm').tap()
            phone.wait_for_function('n=>Object.keys(view.game.routes).length===n+1',arg=before_routes)
            phone.locator('#resetView').tap()
            phone.wait_for_function('zoom===1 && pan.x===0 && pan.y===0', timeout=5000)
        (out/'measurements.json').write_text(json.dumps(measurements, indent=2))
        assert not errors, errors
        summary={'engine':args.engine,'browser_version':browser.version,'device_profile':device,'errors':errors,'screens':len(measurements),'request_delay_ms':150,'checks':['join/readiness','touch setup settlement/route','zoom/fit','sidebar','two-human trade','reload private seat','offline recovery','short modal/input','touch discard with short-screen footer','action/dialog target measurements'],'output':str(out)}
        if args.engine=='chromium': summary['checks'].append('native touch drag then tap build edge and fit')
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary))
        phone_context.tracing.stop(path=str(out/'trace.zip'))
        phone_context.close()
        if browser is not desktop_browser: browser.close()
        desktop_browser.close()
except Exception:
    try:
        phone.screenshot(path=str(out/'failure.png'))
        phone_context.tracing.stop(path=str(out/'failure-trace.zip'))
    except Exception:
        pass
    raise
finally:
    server.shutdown()
    server.server_close()
