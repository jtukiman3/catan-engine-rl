"""Check the seated layout, private hands and responsive details panel in fresh rooms."""
import argparse
import json
from playwright.sync_api import sync_playwright


def check(url):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path='/usr/bin/chromium', args=['--no-sandbox'])
        errors = []
        for combined in [False, True]:
            page = browser.new_page(viewport={'width':1600,'height':1000})
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.route('**/api/rooms', lambda route: route.continue_(post_data=json.dumps({**route.request.post_data_json,'seed':42})))
            page.goto(url)
            page.wait_for_function('!$("createRoomBtn").disabled')
            page.locator('#createName').fill('Your seat')
            if combined:
                page.locator('#expansionMode').select_option('combined')
            page.locator('#createRoomBtn').click()
            page.locator('#fillBots').click()
            page.locator('#readyBtn').click()
            page.locator('#startBtn').click()
            for _ in range(4):
                page.wait_for_function('view.game?.legal_actions.length>0')
                page.evaluate('submit(view.game.legal_actions[0])')
            page.wait_for_function('view.game.phase==="roll"')

            def control(command, **data):
                assert page.evaluate('data=>post("test",data)', {'command':command,**data}), (combined,command,data,page.locator('#toast').inner_text())

            control('enable')
            control('edit')
            hand = {'BRICK':3,'LUMBER':4,'WOOL':2,'GRAIN':3,'ORE':1}
            extra = {'commodities':{'CLOTH':2,'PAPER':3,'COIN':1}} if combined else {}
            control('patch',kind='hand',player=0,resources=hand,**extra)
            other_extra={'commodities':{'CLOTH':0,'PAPER':0,'COIN':0}} if combined else {}
            control('patch',kind='hand',player=1,resources={**hand,'BRICK':1},**other_extra)
            if combined:
                for card in ['MERCHANT','CRANE','WARLORD']:
                    control('patch',kind='progress_card',player=0,card=card,destination='ready')
            else:
                control('patch',kind='card',player=0,card='KNIGHT',destination='ready')
                control('patch',kind='card',player=0,card='ROAD_BUILDING',destination='new')
                control('patch',kind='card',player=0,card='VICTORY_POINT',destination='new')
            control('apply',player=0,phase='action')
            page.evaluate('clearInterval(poll)')
            assert page.locator('#players .player').count() == 3
            assert page.locator('#players [data-player="0"]').count() == 0
            assert page.locator('#yourPlayer [data-player="0"]').count() == 1
            assert page.locator('#hand .resource').count() == (8 if combined else 5)
            assert page.locator('#hand .held-card').count() == 3
            assert page.locator('#hand .hand-heading small').inner_text() == ('22 cards' if combined else '16 cards')
            if not combined:
                assert 'Next turn' in page.locator('#hand').inner_text()
                assert 'Already counted' in page.locator('#hand').inner_text()
            # The dock must follow the viewed seat, and returning restores its private cards.
            control('seat',player=1)
            assert page.locator('#yourPlayer [data-player="1"]').count() == 1
            assert page.locator('#players [data-player="1"]').count() == 0
            assert page.locator('#players [data-player="0"]').count() == 1
            assert 'private' not in page.locator('#players').inner_text()
            assert page.locator('#hand [data-resource="BRICK"] .resource-count-badge').inner_text() == '1'
            assert page.locator('#hand .held-card').count() == 0
            control('seat',player=0)
            for width,height in [(1600,1000),(1280,720),(1100,800),(800,900),(390,844),(320,740)]:
                page.set_viewport_size({'width':width,'height':height})
                for mode in ['2d','3d']:
                    page.locator('#view'+mode).click()
                    page.locator('#resetView').click()
                    page.wait_for_function('cameraFrame===null')
                    page.evaluate('$("tableSidebar").scrollTop=0;$("hand").scrollLeft=0')
                    boxes=page.evaluate('''()=>Object.fromEntries(['players','boardViewport','hand','actionTray','yourPlayer'].map(id=>[id,$(id).getBoundingClientRect().toJSON()]))''')
                    assert boxes['players']['bottom'] <= boxes['boardViewport']['top'], (width,boxes)
                    assert boxes['boardViewport']['bottom'] <= boxes['actionTray']['top'], (width,boxes)
                    assert boxes['actionTray']['bottom'] <= boxes['hand']['top'], (width,boxes)
                    assert boxes['hand']['bottom'] <= height, (width,boxes)
                    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'), width
                    assert page.evaluate('document.querySelector("header .brand").getBoundingClientRect().top>=0'), 'brand clipped above header'
                    assert page.evaluate('document.querySelector("header .brand").getBoundingClientRect().bottom<=66'), 'brand overlaps opponent seats'
                    assert page.evaluate('''()=>{const s=$('status').getBoundingClientRect();return [...document.querySelectorAll('.board-tools button')].filter(b=>b.checkVisibility()).every(b=>{const r=b.getBoundingClientRect();return r.right<=s.left||r.left>=s.right||r.bottom<=s.top||r.top>=s.bottom})}'''), 'status covers camera controls'
                    assert page.locator('#hand .held-card').count() == 3
                    # No camera reflow when a player waits with no available actions.
                    waiting=page.evaluate('''()=>{const actions=view.game.legal_actions;view.game.legal_actions=[];renderActions(view.game);const r=$('boardViewport').getBoundingClientRect().toJSON();view.game.legal_actions=actions;renderActions(view.game);return r}''')
                    assert abs(waiting['height']-boxes['boardViewport']['height'])<1
                    if mode=='3d':
                        assert page.evaluate('boardMode') == '3d'
                        assert page.evaluate('board3D.gl.getError()') == 0
                        # Fit includes the full port labels, even when the narrow width sets the scale.
                        assert page.evaluate('''()=>{
                            const r=$('boardViewport').getBoundingClientRect(),c=boardCamera(),s=CatanBoard3D.boardScale(c,r);
                            return board3D.staticLabels.filter(l=>l.key.startsWith('port')).every(l=>{const q=CatanBoard3D.project(l,c,r);return q.x-24*s>=0&&q.x+24*s<=r.width});
                        }'''), 'port label clipped at fit'
                    page.screenshot(path=f'/tmp/catan-table-{"combined" if combined else "base"}-{width}-{mode}.png')
                if width<=1100:
                    assert not page.locator('#tableSidebar').is_visible()
                    page.locator('#toggleSidebar').click()
                    assert page.locator('#tableSidebar').is_visible()
                    assert page.locator('#toggleSidebar').get_attribute('aria-expanded') == 'true'
                    page.locator('#rollDetails').click()
                    assert page.locator('.roll-table').is_visible()
                    page.locator('#closeDialog').click()
                    page.locator('#closeSidebar').click()
                    assert page.locator('#toggleSidebar').get_attribute('aria-expanded') == 'false'
                    page.locator('#toggleSidebar').click()
                    page.keyboard.press('Escape')
                    assert not page.locator('#tableSidebar').is_visible()
                    assert page.evaluate('document.activeElement.id') == 'toggleSidebar'
            # Horizontal scrolling reveals every card without moving the map.
            pan=page.evaluate('({...pan})')
            page.locator('#hand .held-card').last.scroll_into_view_if_needed()
            assert page.evaluate('({...pan})') == pan
            page.set_viewport_size({'width':1600,'height':1000})
            page.reload()
            page.wait_for_function('view?.game?.you.id===0')
            assert page.locator('#hand .held-card').count() == 3
            assert page.locator('#yourPlayer [data-player="0"]').count() == 1
            page.close()
        assert not errors, errors
        print('PASS: opponents above the board, private seat/cards/actions below, seat switching, card timing/counts, reload, six viewport sizes, both renderers, stable waiting layout, port fit and mobile log/stat controls')
        browser.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8879')
    check(parser.parse_args().url)
