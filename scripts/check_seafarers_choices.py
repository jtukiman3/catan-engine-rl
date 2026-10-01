"""Verify discard/gold choices and 3D quality in isolated browser-created rooms."""
import argparse
import json
from playwright.sync_api import sync_playwright


def check(url):
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True, executable_path='/usr/bin/chromium', args=['--no-sandbox'])
        errors=[]
        for combined in [False, True]:
            page=browser.new_page(viewport={'width':1440,'height':1000})
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.route('**/api/rooms',lambda route:route.continue_(post_data=json.dumps({**route.request.post_data_json,'seed':42})))
            page.goto(url)
            page.wait_for_function('!$("createRoomBtn").disabled')
            page.locator('#createName').fill('Card choices')
            if combined:page.locator('#expansionMode').select_option('combined')
            page.locator('#playerCount').select_option('3')
            page.locator('#createRoomBtn').click();page.locator('#fillBots').click();page.locator('#readyBtn').click();page.locator('#startBtn').click()
            page.wait_for_function('view.game?.layout!=null')
            def control(command,**data):
                assert page.evaluate('d=>post("test",d)',{'command':command,**data}), page.locator('#toast').inner_text()
            control('enable');control('edit')
            extra={'commodities':{'CLOTH':2,'PAPER':1,'COIN':0}} if combined else {}
            control('patch',kind='hand',player=0,resources={'BRICK':0,'LUMBER':0,'WOOL':6,'GRAIN':1,'ORE':1},**extra)
            extra={'commodities':{'CLOTH':0,'PAPER':0,'COIN':0}} if combined else {}
            control('patch',kind='hand',player=1,resources={'BRICK':8,'LUMBER':0,'WOOL':0,'GRAIN':0,'ORE':0},**extra)
            control('apply',player=0,phase='roll')
            control('roll',die1=3,die2=4,event='TRADE')
            page.locator('#actionTray [data-type="discard"]').click()
            page.keyboard.press('Escape')
            assert page.locator('#dialog').is_hidden()
            assert page.evaluate('document.activeElement.dataset.type')=='discard'
            page.locator('#actionTray [data-type="discard"]').click()
            assert page.locator('.picker-card').count()==(8 if combined else 5)
            assert page.locator('#resourceConfirm').is_disabled()
            assert page.locator('[data-add="BRICK"]').first.is_disabled()
            page.locator('.resource-count[data-resource="GRAIN"]').fill('2')
            assert page.locator('#resourceConfirm').is_disabled()
            assert page.locator('.resource-count[data-resource="GRAIN"]').get_attribute('aria-invalid')=='true'
            page.locator('.resource-count[data-resource="GRAIN"]').fill('0')
            page.locator('[data-add="WOOL"]').first.click()
            # A concurrent bot discard changes revision/bank, but not this pending hand.
            assert page.evaluate('post("bots",{command:"step"})')
            assert page.locator('#dialog').is_visible()
            assert page.locator('#choice-WOOL').input_value()=='1'
            page.locator('[data-add="WOOL"]').first.click()
            page.locator('[data-remove="WOOL"]').click()
            page.locator('#resourceReset').click()
            assert page.locator('#choice-WOOL').input_value()=='0'
            for _ in range(3):page.locator('[data-add="WOOL"]').first.click()
            page.locator('[data-add="GRAIN"]').first.click()
            if combined:page.locator('[data-add="CLOTH"]').first.click()
            assert page.locator('#resourceConfirm').is_enabled()
            page.locator('#resourceConfirm').focus();page.keyboard.press('Tab')
            assert page.evaluate('document.activeElement.id')=='closeDialog'
            assert page.locator('[data-add="WOOL"]').first.is_disabled()
            assert 'keep 3' in page.locator('#choice-held-WOOL').inner_text()
            for width,height in [(1440,1000),(390,844),(320,740)]:
                page.set_viewport_size({'width':width,'height':height})
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                page.locator('#resourceConfirm').scroll_into_view_if_needed()
                page.screenshot(path=f'/tmp/catan-discard-{"combined" if combined else "base"}-{width}.png')
            page.locator('#resourceConfirm').click()
            page.wait_for_function('phase=>view.game.phase===phase',arg='action' if combined else 'move_token')
            assert page.evaluate('view.game.you.resources.WOOL')==3
            assert page.evaluate('view.game.you.resources.GRAIN')==0
            if combined:assert page.evaluate('view.game.you.commodities.CLOTH')==1

            # Gold production for a human city and a bot settlement during that bot's roll.
            page.set_viewport_size({'width':1440,'height':1000})
            control('edit')
            gold=page.evaluate('Object.entries(view.game.layout.hexes).find(([id,h])=>h.terrain==="gold").map(x=>x)')
            gold_id,gold_hex=gold
            control('patch',kind='CITY',target=gold_hex['vertices'][0],player=0)
            control('patch',kind='SETTLEMENT',target=gold_hex['vertices'][3],player=1)
            control('apply',player=1,phase='roll')
            number=gold_hex['number'];die1=max(1,number-6);die2=number-die1
            control('roll',die1=die1,die2=die2,event='TRADE')
            assert page.evaluate('view.game.current_player')==1
            assert page.evaluate('view.game.phase')=='choose_gold'
            control('seat',player=0)
            assert page.evaluate('view.game.legal_actions[0].count')==2
            assert page.evaluate('post("bots",{command:"step"})')
            assert page.evaluate('view.game.phase')=='choose_gold'
            assert page.evaluate('view.game.acting_players')==[0]
            page.locator('#actionTray [data-type="choose_gold"]').click()
            assert page.locator('.picker-card').count()==5, 'gold offers resources, never commodities'
            page.locator('[data-add="ORE"]').first.click()
            page.locator('[data-add="ORE"]').first.click()
            before=page.evaluate('view.game.you.resources.ORE')
            assert page.locator('#resourceConfirm').is_enabled()
            page.screenshot(path=f'/tmp/catan-gold-{"combined" if combined else "base"}.png')
            page.locator('#resourceConfirm').click()
            page.wait_for_function('view.game.phase==="action"')
            assert page.evaluate('view.game.current_player')==1
            assert page.evaluate('view.game.you.resources.ORE')==before+2
            assert page.evaluate('view.game.legal_actions.length')==0, 'bot turn resumes after the human gold choice'
            # Restore reproduces the same bot-turn setup; changing the viewed seat invalidates a choice.
            control('restore');control('roll',die1=die1,die2=die2,event='TRADE');control('seat',player=0)
            page.locator('#actionTray [data-type="choose_gold"]').click()
            control('seat',player=1)
            assert page.locator('#dialog').is_hidden()

            page.locator('#view3d').click()
            page.locator('.graphics-settings summary').click()
            page.evaluate('clearInterval(poll)')
            for quality in ['sharp','economy','balanced']:
                page.locator('#boardQuality').select_option(quality)
                page.evaluate('zoom=1.6;pan={x:50,y:-30};updateBoardViewport(view.game)')
                still_dpr=page.evaluate('board3D.renderDpr')
                box=page.locator('#boardViewport').bounding_box();x=box['x']+box['width']/2;y=box['y']+box['height']/2
                before=page.evaluate('({...board3D.metrics})')
                page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+50,y+20,steps=6);page.mouse.up()
                assert page.evaluate('board3D.renderDpr')==still_dpr, 'panning must not lower resolution'
                assert page.evaluate('board3D.metrics.draws')==before['draws']
                page.mouse.move(x,y);page.mouse.down(button='right');page.mouse.move(x+65,y+20,steps=6)
                page.wait_for_function('board3D.camera.interactive')
                assert page.evaluate('Math.abs(board3D.paintSize.width-board3D.rect.width)<1')
                assert page.evaluate('Math.abs(board3D.paintSize.height-board3D.rect.height)<1')
                if quality=='sharp':assert page.evaluate('board3D.renderDpr')>=still_dpr*.99
                if quality=='economy':assert page.evaluate('board3D.canvas.width*board3D.canvas.height')<351500
                page.screenshot(path=f'/tmp/catan-rotation-{quality}.png')
                page.mouse.up(button='right')
                assert page.evaluate('!board3D.camera.interactive')
                assert page.evaluate('board3D.gl.getError()')==0
                # Losing window focus also ends temporary quality reduction.
                page.mouse.move(x,y);page.mouse.down(button='right');page.mouse.move(x+30,y+10,steps=3)
                page.evaluate('window.dispatchEvent(new Event("blur"))')
                assert page.evaluate('drag===null&&!board3D.camera.interactive')
                page.mouse.up(button='right')
            page.locator('#boardQuality').select_option('economy')
            page.reload();page.wait_for_function('boardMode==="3d"&&board3D?.game!=null')
            assert page.evaluate('boardQuality')=='economy'
            assert page.evaluate('board3D.canvas.width*board3D.canvas.height')<1505000
            page.locator('#view2d').click()
            assert page.evaluate('board3D.canvas.width*board3D.canvas.height')==1
            page.close()
        assert not errors,errors
        print('PASS: discard steppers/count limits/concurrent bots/mobile, human gold on a bot turn and checkpoint replay, commodity exclusion, 3D quality/pan stability/release/focus loss/preferences and 2D buffer release')
        browser.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8879')
    check(parser.parse_args().url)
