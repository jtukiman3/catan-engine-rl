"""Check camera shortcuts and rejected edits in a fresh, isolated browser room."""
import argparse

from playwright.sync_api import sync_playwright


def check(url):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path='/usr/bin/chromium', args=['--no-sandbox'])
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        created = page.request.post(url.rstrip('/') + '/api/rooms', data={
            'name': 'Editor acceptance', 'scenario_id': 'new-shores', 'player_count': 3, 'seed': 42,
        }).json()
        page.goto(url)
        page.evaluate('r=>enter(r)', created)
        page.locator('#fillBots').click()
        page.locator('#readyBtn').click()
        page.locator('#startBtn').click()
        page.wait_for_function('view.game?.layout!=null')

        def control(command, **data):
            assert page.evaluate('d=>testCommand(d.command,d)', {'command': command, **data})

        control('enable')
        page.evaluate('clearInterval(poll)')
        for mode in ['2d', '3d']:
            page.locator('#view' + mode).click()
            page.evaluate('zoom=1.5;pan={x:90,y:40};boardYaw=.3;boardTilt=.8;selectedSource="keep-selection";updateBoardViewport(view.game)')
            before = page.evaluate('({zoom,pan:{...pan},boardYaw,boardTilt})')
            revision = page.evaluate('view.revision')
            r = page.locator('#boardViewport').bounding_box()
            x, y = r['x'] + r['width'] / 2, r['y'] + r['height'] / 2
            page.mouse.click(x, y, button='right')
            assert page.evaluate('({zoom,pan:{...pan},boardYaw,boardTilt})') == before
            page.mouse.click(x, y, button='right')
            assert page.evaluate('({zoom,pan:{...pan},boardYaw,boardTilt})') == {
                'zoom': 1, 'pan': {'x': 0, 'y': 0}, 'boardYaw': 0, 'boardTilt': .95,
            }
            assert page.evaluate('view.revision') == revision
            assert page.evaluate('selectedSource') == 'keep-selection'
            # A drag followed immediately by a click must never fit the map.
            page.evaluate('zoom=1.5;pan={x:90,y:40};updateBoardViewport(view.game)')
            page.mouse.move(x, y)
            page.mouse.down(button='right')
            page.mouse.move(x + 60, y + 20, steps=5)
            page.mouse.up(button='right')
            if mode == '3d':
                assert abs(page.evaluate('boardYaw')) > .1
            page.mouse.click(x + 60, y + 20, button='right')
            assert page.evaluate('zoom') == 1.5
            # Cancellation clears the first click instead of completing a pair.
            page.mouse.down(button='right')
            page.evaluate("$('boardViewport').dispatchEvent(new PointerEvent('pointercancel',{pointerId:1,bubbles:true}))")
            page.mouse.up(button='right')
            page.mouse.click(x + 60, y + 20, button='right')
            assert page.evaluate('zoom') == 1.5
            page.locator('#resetView').click()
        assert page.evaluate("(()=>{const e=new MouseEvent('contextmenu',{bubbles:true,cancelable:true});document.body.dispatchEvent(e);return !e.defaultPrevented})()")

        page.locator('#view2d').click()
        control('edit')
        # Save a valid initial checkpoint, then create a draft with too many roads.
        control('apply', player=0, phase='action')
        control('edit')
        routes, inland = page.evaluate('''()=>{
            const l=view.game.layout,edges=Object.entries(l.edges).map(([id,e])=>({id,hexes:Object.values(l.hexes).filter(h=>h.vertices.includes(e.a)&&h.vertices.includes(e.b))}));
            return [edges.filter(e=>e.hexes.some(h=>h.terrain!=='sea')).map(e=>e.id),edges.find(e=>e.hexes.length===2&&e.hexes.every(h=>h.terrain!=='sea')).id];
        }''')
        page.locator('#editTool').select_option('SHIP')
        revision = page.evaluate('view.revision')
        page.evaluate('id=>target("edge",id,view.game)', inland)
        page.wait_for_function('testFeedback!=null')
        assert 'terrain' in page.locator('#testFeedback').inner_text()
        assert page.locator('#status').get_attribute('class').endswith('test-invalid')
        assert page.evaluate('view.revision') == revision
        page.wait_for_timeout(2600)
        assert page.locator('#testFeedback').is_visible(), 'explanation must outlive the toast'
        page.locator('#editTool').select_option('ROAD')
        assert 'terrain' in page.locator('#status').inner_text(), 'feedback survives a render'
        for edge in routes[:16]:
            control('patch', kind='ROAD', target=edge, player=0)
        assert page.locator('#testFeedback').is_hidden()
        revision = page.evaluate('view.revision')
        page.locator('#applyTest').click()
        page.locator('#testPhase').select_option('roll')
        page.locator('#applyPosition').click()
        page.wait_for_function('testFeedback?.message.includes("piece limit")')
        assert page.locator('#dialog').is_visible()
        assert page.locator('#dialogBody .position-error').is_visible()
        assert page.locator('#testPhase').input_value() == 'roll'
        assert page.evaluate('view.revision') == revision
        assert page.evaluate('view.test.editing&&view.test.checkpoint')
        page.screenshot(path='/tmp/catan-editor-invalid-apply.png')
        page.locator('#closeDialog').click()
        control('patch', kind='remove_route', target=routes[15])
        page.locator('#applyTest').click()
        page.locator('#applyPosition').click()
        page.wait_for_function('!view.test.editing')
        assert page.locator('#dialog').is_hidden()
        assert page.evaluate('Object.keys(view.game.routes).length') == 15
        control('edit')
        page.locator('#editHand').click()
        brick = page.locator('.test-resource[data-resource="BRICK"]')
        brick.fill('-1')
        page.locator('#setHand').click()
        page.wait_for_function('testFeedback?.message.includes("integer")')
        assert brick.input_value() == '-1'
        assert page.locator('#dialogBody .position-error').is_visible()
        brick.fill('2')
        page.locator('#setHand').click()
        page.wait_for_function('view.game.you.resources.BRICK===2')
        assert page.locator('#dialog').is_hidden()
        assert page.locator('#testFeedback').is_hidden()
        page.locator('#editCards').click()
        page.locator('#cardDestination').select_option('return')
        page.locator('#setCard').click()
        page.wait_for_function('testFeedback?.message.includes("does not hold")')
        assert page.locator('#cardDestination').input_value() == 'return'
        assert page.locator('#dialogBody .position-error').is_visible()
        page.locator('#closeDialog').click()
        page.locator('#editHistory').click()
        page.locator('#homeIslands').fill('invalid-island')
        page.locator('#setHistory').click()
        page.wait_for_function('testFeedback?.message.includes("island IDs")')
        assert page.locator('#homeIslands').input_value() == 'invalid-island'
        assert page.locator('#dialogBody .position-error').is_visible()
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path='/tmp/catan-editor-invalid-mobile.png')
        page.locator('#closeDialog').click()
        control('cancel')
        assert page.evaluate('testFeedback') is None
        assert not errors, errors
        browser.close()
        print('PASS: 2D/3D double right-click, right-drag/cancel, persistent editor errors, draft/checkpoint preservation, correction and mobile dialogs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8879')
    check(parser.parse_args().url)
