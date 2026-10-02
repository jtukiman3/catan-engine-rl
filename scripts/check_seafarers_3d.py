"""Exercise both board renderers in fresh rooms; never joins existing games."""
import argparse
import json
from playwright.sync_api import sync_playwright


def check_scenarios(browser, url, errors):
    page = browser.new_page(viewport={'width':1600,'height':1100})
    page.on('pageerror', lambda error: errors.append(str(error)))
    scenarios = page.request.get(url.rstrip('/')+'/api/scenarios').json()['scenarios']
    for scenario in scenarios:
        created = page.request.post(url.rstrip('/')+'/api/rooms', data={
            'name':'3D map acceptance', 'scenario_id':scenario['id'],
            'player_count':4, 'seed':42, 'expansions':['cities_knights'],
        }).json()
        assert 'token' in created, created
        page.goto(url)
        page.evaluate('r=>enter(r)', created)
        page.locator('#fillBots').click()
        page.locator('#readyBtn').click()
        page.locator('#startBtn').click()
        page.wait_for_function('view.game?.layout!=null')
        page.evaluate('clearInterval(poll)')
        page.locator('#view3d').click()
        assert page.evaluate('boardMode') == '3d'
        assert page.evaluate("board3D.staticLabels.filter(x=>x.key==='badge?').length===Object.values(view.game.layout.hexes).filter(h=>h.terrain==='hidden').length")
        # Render public C&K payload shapes without modifying the server position.
        page.evaluate('''()=>{
            const g=view.game,l=g.layout,land=Object.values(l.hexes).filter(h=>!['sea','hidden'].includes(h.terrain));
            const vs=[...new Set(land.flatMap(h=>h.vertices))];g.legal_actions=[];
            g.buildings={[vs[0]]:{owner:0,kind:'CITY'},[vs[2]]:{owner:1,kind:'METROPOLIS'},[vs[4]]:{owner:2,kind:'SETTLEMENT'}};
            g.walls=[vs[0]];g.metropolis_tracks={[vs[2]]:'SCIENCE'};
            g.knights=Object.fromEntries(['BASIC','STRONG','MIGHTY'].map((level,i)=>[vs[7+i*2],{owner:i,level,active:i!==1}]));
            g.merchant={hex:Object.keys(l.hexes).find(id=>l.hexes[id]===land[0]),owner:3};
            boardYaw=.4;boardTilt=.72;renderBoard(g);
        }''')
        assert page.evaluate('board3D.gl.getError()') == 0
        assert page.evaluate("['city','wall'].every(kind=>[...board3D.models.keys()].some(k=>k.startsWith(kind)))")
        assert page.evaluate("Object.values(view.game.knights).every(k=>board3D.atlasItems.has(`knight-${k.owner}-${!!k.active}-${CatanArt.knightStrength(k.level)}`))")
        page.locator('#view2d').click()
        assert page.locator('#board .hex').count() > 0
        page.locator('#view3d').click()
        assert page.evaluate('boardMode') == '3d'
        if scenario['id']=='new-shores':
            page.screenshot(path='/tmp/catan-board-3d-combined.png')
    page.close()
    print(f'PASS: all {len(scenarios)} advertised maps, fog labels, and C&K city/wall/metropolis/knight/merchant rendering')


def check(url):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path='/usr/bin/chromium', args=['--no-sandbox'])
        page = browser.new_page(viewport={'width': 1600, 'height': 1100})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.route('**/api/rooms', lambda route: route.continue_(post_data=json.dumps({**route.request.post_data_json, 'seed': 42})))
        page.goto(url)
        page.locator('#createName').fill('3D acceptance')
        page.locator('#playerCount').select_option('3')
        page.locator('#createRoomBtn').click()
        page.locator('#fillBots').click()
        page.locator('#readyBtn').click()
        page.locator('#startBtn').click()
        page.wait_for_selector('#board .hex')
        page.locator('#view3d').click()
        assert page.evaluate('boardMode') == '3d'
        assert page.evaluate('board3D.gl.getError()') == 0
        assert page.evaluate("board3D.staticLabels.filter(x=>x.key.startsWith('port')).every(x=>board3D.atlasItems.has(x.key))")

        def click_action(action):
            page.evaluate('a=>{selectedType=a.type;renderBoard(view.game)}', action)
            position = page.evaluate('''a=>{
                const l=view.game.layout,r=$('boardViewport').getBoundingClientRect();let p;
                if(a.vertex)p={...l.vertices[a.vertex],z:view.game.buildings[a.vertex]?22:9};
                else if(a.edge){const e=l.edges[a.edge],u=l.vertices[e.a],v=l.vertices[e.b];p={x:(u.x+v.x)/2,y:(u.y+v.y)/2,z:10};}
                else p={...l.hexes[a.hex],z:8};
                const q=CatanBoard3D.project(p,boardCamera(),r);return {x:q.x+r.x,y:q.y+r.y};
            }''', action)
            page.mouse.click(position['x'], position['y'])
            if page.locator('#dialogBody.choice-grid').count():
                if action.get('kind'):
                    encoded=page.evaluate('a=>encodeURIComponent(JSON.stringify(a))',action)
                    page.locator(f'#dialogBody button[data-i="{encoded}"]').click()
                else:
                    page.locator('#dialogBody button').first.click()
            revision = page.evaluate('view.revision')
            page.locator('#confirm').click()
            page.wait_for_function('r=>view.revision>r', arg=revision)

        # Both a vertex and an edge must remain playable after orbiting/zooming.
        page.evaluate('boardYaw=.2;boardTilt=.85;updateBoardViewport(view.game)')
        for _ in range(4):
            page.wait_for_function('view.game.legal_actions.length>0')
            action = page.evaluate('view.game.legal_actions[0]')
            assert action['type'].startswith('setup_'), action
            click_action(action)
        page.wait_for_function("view.game.phase==='roll'")
        page.locator('#enableTest').click()
        page.locator('#saveTest').click()
        page.evaluate('clearInterval(poll)')
        for width, height in [(1600,1100),(800,900),(390,844)]:
            page.set_viewport_size({'width':width,'height':height})
            page.locator('#resetView').click()
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            bounds = page.locator('#boardViewport').bounding_box()
            point = "CatanBoard3D.project({x:200,y:250,z:8},boardCamera(),$('boardViewport').getBoundingClientRect())"
            for _ in range(2):
                before = page.evaluate(point)
                uploads = page.evaluate('({...board3D.metrics})')
                page.mouse.move(bounds['x']+5,bounds['y']+bounds['height']/2)
                page.mouse.down()
                page.mouse.move(bounds['x']+65,bounds['y']+bounds['height']/2+20,steps=8)
                page.mouse.up()
                after = page.evaluate(point)
                assert abs(after['x']-before['x']-60)<1, (width,before,after)
                assert abs(after['y']-before['y']-20)<1
                assert page.evaluate('board3D.metrics.draws') == uploads['draws'], 'panning must reuse the painted 3D board'
                assert page.evaluate('board3D.metrics.terrainUploads') == uploads['terrainUploads']
                assert page.evaluate('board3D.metrics.pieceUploads') == uploads['pieceUploads']
            saved = page.evaluate('({pan:{...pan},zoom})')
            page.locator('#view2d').click()
            assert page.locator('#board .hex').count()>0
            assert page.locator('#board3d').is_hidden()
            page.locator('#view3d').click()
            assert page.evaluate('({pan:{...pan},zoom})') == saved
            page.locator('#orbitBoard').click()
            yaw = page.evaluate('boardYaw')
            page.mouse.move(bounds['x']+bounds['width']/2,bounds['y']+bounds['height']/2)
            page.mouse.down()
            page.mouse.move(bounds['x']+bounds['width']/2+70,bounds['y']+bounds['height']/2+30,steps=6)
            page.mouse.up()
            assert abs(page.evaluate('boardYaw')-yaw)>.1
            assert page.evaluate('({pan:{...pan},zoom})') == saved
            page.locator('#orbitBoard').click()
            page.locator('#resetView').click()
            # A burst of wheel events must retain its world-space cursor anchor.
            anchor = page.evaluate('''()=>{
                const r=$('boardViewport').getBoundingClientRect(),p={x:Math.round(r.x+r.width*.62)-r.x,y:Math.round(r.y+r.height*.43)-r.y};
                return {screen:p,world:CatanBoard3D.unproject(p,boardCamera(),r)};
            }''')
            page.evaluate('''a=>{
                const r=$('boardViewport').getBoundingClientRect();
                for(let i=0;i<3;i++)$('boardViewport').dispatchEvent(new WheelEvent('wheel',{clientX:r.x+a.screen.x,clientY:r.y+a.screen.y,deltaY:-50,bubbles:true,cancelable:true}));
            }''', anchor)
            page.wait_for_function('cameraFrame===null')
            result=page.evaluate("a=>CatanBoard3D.project(a.world,boardCamera(),$('boardViewport').getBoundingClientRect())", anchor)
            assert abs(result['x']-anchor['screen']['x']) < .01, (width,anchor,result)
            assert abs(result['y']-anchor['screen']['y']) < .01, (width,anchor,result)
            page.locator('#resetView').click()
            if width==390:
                page.screenshot(path='/tmp/catan-board-3d-mobile.png')
        page.set_viewport_size({'width':1600,'height':1100})
        page.locator('#resetView').click()
        page.reload()
        page.wait_for_function("boardMode==='3d'&&board3D?.game!=null")
        assert page.locator('#board3d').is_visible()
        assert page.locator('#boardStage').is_hidden()
        page.locator('#restoreTest').click()
        page.wait_for_function("view.events.some(e=>e.message==='Host test control: restore')")

        def control(command, **data):
            assert page.evaluate("data=>post('test',data)", {'command':command,**data})
        control('edit')
        control('patch', kind='hand', player=0, resources={r:5 for r in ['BRICK','LUMBER','WOOL','GRAIN','ORE']})
        control('apply', player=0, phase='action')
        ship = page.evaluate("view.game.legal_actions.find(a=>a.type==='build_route'&&a.kind==='SHIP')")
        assert ship, 'seeded setup should leave a legal coastal ship'
        click_action(ship)
        assert page.evaluate('id=>view.game.routes[id]?.kind',ship['edge']) == 'SHIP'
        # An edited fresh turn permits moving the ship built on the previous turn.
        control('edit')
        control('apply', player=0, phase='action')
        move = page.evaluate("view.game.legal_actions.find(a=>a.type==='move_ship')")
        assert move, 'a coastal open-end ship should be movable on a fresh turn'
        page.locator('#actionTray [data-type="move_ship"]').click()
        def edge_point(edge_id):
            return page.evaluate('''id=>{const l=view.game.layout,e=l.edges[id],a=l.vertices[e.a],b=l.vertices[e.b],r=$('boardViewport').getBoundingClientRect(),q=CatanBoard3D.project({x:(a.x+b.x)/2,y:(a.y+b.y)/2,z:10},boardCamera(),r);return{x:q.x+r.x,y:q.y+r.y}}''', edge_id)
        q=edge_point(move['from_edge']);page.mouse.click(q['x'],q['y'])
        assert page.evaluate('selectedSource') == move['from_edge']
        page.locator('#view2d').click();page.locator('#view3d').click()
        assert page.evaluate('selectedSource') == move['from_edge'], 'switching mode retains the source selection'
        q=edge_point(move['to_edge']);page.mouse.click(q['x'],q['y'])
        page.locator('#confirm').click()
        page.wait_for_function('id=>!!view.game.routes[id]',arg=move['to_edge'])
        page.screenshot(path='/tmp/catan-board-3d-accepted.png')
        page.locator('#view2d').click()
        page.screenshot(path='/tmp/catan-board-2d-accepted.png')
        page.locator('#view3d').click()
        page.evaluate('boardYaw=.4;boardTilt=.7;updateBoardViewport(view.game)')
        page.screenshot(path='/tmp/catan-board-3d-rotated.png')
        # Context loss always exposes a playable 2D fallback, preserving the room.
        code=page.evaluate('room')
        page.evaluate("board3D.gl.getExtension('WEBGL_lose_context').loseContext()")
        page.wait_for_function("boardMode==='2d'")
        assert page.evaluate('room')==code
        assert page.locator('#board .hex').count()>0
        check_scenarios(browser,url,errors)
        assert not errors, errors
        print('PASS: actual 3D setup/build/ship movement, orbit, repeated pan, three widths, view toggle/selection, reload, checkpoint and context-loss fallback')
        browser.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8879')
    check(parser.parse_args().url)
