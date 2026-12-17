"""Browser acceptance checks; run against a separate Seafarers server.

Usage: python scripts/check_seafarers_ui.py --url http://127.0.0.1:8879
Requires Playwright and Chromium. Creates its own rooms; never joins existing rooms.
"""
import argparse
import json

from playwright.sync_api import sync_playwright



def check_trade_stats_log(browser, url, errors):
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.on("pageerror", lambda e: errors.append(str(e)))
    created = page.request.post(url + "/api/rooms", data={"name": "Trade review", "player_count": 3, "seed": 42}).json()
    code, token = created["view"]["room"], created["token"]
    page.goto(url)
    page.evaluate("r => enter(r)", created)
    page.locator("#fillBots").click()
    page.locator("#readyBtn").click()
    page.locator("#startBtn").click()
    page.wait_for_selector("#board .hex")
    async_control = "async data => { if(!await post('test',data))throw Error($('toast').textContent); }"
    def control(command, **data):
        page.evaluate(async_control, {"command": command, **data})
    control("enable")
    control("edit")
    control("patch", kind="hand", player=0, resources={"BRICK": 0, "LUMBER": 0, "WOOL": 0, "GRAIN": 1, "ORE": 0})
    control("patch", kind="hand", player=1, resources={"BRICK": 0, "LUMBER": 0, "WOOL": 2, "GRAIN": 0, "ORE": 0})
    control("apply", player=1, phase="action")
    # Send a real offer from a bot seat, then switch to its human recipient.
    page.locator('#actionTray [data-type="propose_trade"]').click()
    page.locator("#tradeTo").select_option("0")
    page.locator('.trade-count[data-side="give"][data-resource="WOOL"]').fill("2")
    page.locator('.trade-count[data-side="receive"][data-resource="GRAIN"]').fill("1")
    page.locator("#tradeConfirm").click()
    page.wait_for_selector("#tradeOffer", state="visible")
    assert "You give\n2 Wool" in page.locator("#tradeOffer").inner_text()
    page.locator("#testSeat").select_option("0")
    page.wait_for_function("view.game.you.id === 0")
    assert "You give\n1 Grain" in page.locator("#tradeOffer").inner_text()
    assert "You receive\n2 Wool" in page.locator("#tradeOffer").inner_text()
    for width, height in [(1440,1000),(390,844)]:
        page.set_viewport_size({"width":width,"height":height})
        offer = page.locator("#tradeOffer").bounding_box()
        actions = page.locator("#actionTray").bounding_box()
        assert offer["x"] >= 0 and offer["x"] + offer["width"] <= width
        assert offer["y"] + offer["height"] < actions["y"]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.set_viewport_size({"width":1440,"height":1000})
    page.reload()
    page.wait_for_selector("#tradeOffer", state="visible")
    page.screenshot(path="/tmp/catan-trade-offer.png")
    page.locator('#actionTray [data-type="accept_trade"]').click()
    assert "You give 1 Grain; you receive 2 Wool" in page.locator("#dialogBody").inner_text()
    assert page.evaluate("view.game.pending_trade !== null"), "accept waits for confirmation"
    page.locator("#confirm").click()
    page.wait_for_selector("#tradeOffer", state="hidden")
    assert page.evaluate("view.game.you.resources.WOOL === 2 && view.game.you.resources.GRAIN === 0")
    enhanced_log = page.evaluate("!!view.event_log_version")
    if enhanced_log:
        assert "Accepted the trade" in page.locator("#log").inner_text()
        page.locator("#logFilter").select_option("bots")
        assert "Offered a trade" in page.locator("#log").inner_text()
        assert "Accepted the trade" not in page.locator("#log").inner_text()
        page.locator("#logFilter").select_option("all")
    # Restore the offerer's saved hand, and exercise decline independently.
    control("restore")
    page.evaluate("submit({type:'propose_trade',to:0,give:{WOOL:2},receive:{GRAIN:1}})")
    page.wait_for_selector("#tradeOffer", state="visible")
    control("seat", player=0)
    page.locator('#actionTray [data-type="reject_trade"]').click()
    page.wait_for_selector("#tradeOffer", state="hidden")
    assert page.evaluate("view.game.you.resources.GRAIN === 1 && view.game.you.resources.WOOL === 0")
    control("edit")
    control("apply", player=0, phase="roll")
    control("roll", die1=6, die2=6)
    assert page.evaluate("rollDistribution(view.game).total === 1 && rollDistribution(view.game).counts[10] === 1")
    page.reload()
    page.wait_for_selector("#board .hex")
    assert page.evaluate("rollDistribution(view.game).total === 1")
    page.locator("#rollDetails").click()
    assert "100.0%" in page.locator(".roll-table").inner_text()
    page.screenshot(path="/tmp/catan-roll-distribution.png")
    page.locator("#closeDialog").click()
    control("restore")
    assert page.evaluate("rollDistribution(view.game).total === 0")
    control("roll", die1=3, die2=4)
    assert page.evaluate("rollDistribution(view.game).counts[5] === 1 && rollDistribution(view.game).total === 1")
    page.close()
    print("PASS: live trade terms, sender/recipient perspective, accept confirmation, decline, reload, mobile layout, roll distribution and checkpoint rewind; " + ("detailed bot log filter" if enhanced_log else "legacy log compatibility"))


def check_shared_test_indicator(browser, url, errors):
    # Independent storage contexts represent two humans, not host seat switching.
    contexts = [browser.new_context(viewport={"width": 1280, "height": 720}) for _ in range(2)]
    host, guest = [context.new_page() for context in contexts]
    for page in (host, guest):
        page.on("pageerror", lambda error: errors.append(str(error)))
    created = host.request.post(url + "/api/rooms", data={"name": "Host", "player_count": 3, "seed": 42}).json()
    host.goto(url)
    host.evaluate("result => enter(result)", created)
    guest.goto(url + "/#" + created["view"]["room"])
    guest.locator("#joinName").fill("Friend")
    guest.locator("#joinForm button").click()
    guest.wait_for_function("view?.seat === 1")
    host.evaluate("refresh()")
    host.locator("#fillBots").click()
    host.locator("#readyBtn").click()
    guest.evaluate("refresh()")
    guest.locator("#readyBtn").click()
    host.wait_for_function("!$('startBtn').disabled")
    host.locator("#startBtn").click()
    guest.wait_for_selector("#board .hex")
    assert host.locator("#tableMode").is_hidden()
    assert guest.locator("#tableMode").is_hidden()

    def change(command, expected, endpoint="test"):
        assert host.evaluate("data => post(data.endpoint, {command: data.command})", {"endpoint": endpoint, "command": command})
        guest.wait_for_function("text => $('tableMode').textContent === text", arg=expected)
        for page in (host, guest):
            assert page.locator("#tableMode").inner_text() == expected

    change("enable", "Test mode · Bots paused")
    change("resume", "Test mode · Bots running", "bots")
    change("edit", "Test mode · Host editing · play paused")
    assert "Host is editing" in guest.locator("#status").inner_text()
    for width, height in [(1280, 720), (390, 844), (320, 740)]:
        for seat, page in [("host", host), ("guest", guest)]:
            page.set_viewport_size({"width": width, "height": height})
            # The notice stays on screen with the sidebar closed or scrolled away.
            page.evaluate("$('tableSidebar').scrollTop = 99999")
            assert page.evaluate("""() => {
                const notice=$('tableMode'), r=notice.getBoundingClientRect(),
                    brand=document.querySelector('header .brand').getBoundingClientRect();
                return notice.checkVisibility() && r.left>=0 && r.right<=innerWidth &&
                    r.top>=0 && r.bottom<=66 && brand.right<=r.left &&
                    document.documentElement.scrollWidth<=innerWidth;
            }"""), (seat, width)
            if width<=1100:
                assert not page.locator("#tableSidebar").is_visible()
            page.screenshot(path=f"/tmp/seafarers-test-notice-{seat}-{width}.png")
    guest.reload()
    guest.wait_for_function("view?.test?.editing")
    assert guest.locator("#tableMode").inner_text() == "Test mode · Host editing · play paused"
    change("cancel", "Test mode · Bots paused")
    change("disable", "Bots running")
    assert host.locator("#tableMode").is_hidden()
    assert guest.locator("#tableMode").is_hidden()
    change("pause", "Bots paused", "bots")
    # Normal play can recover when the human trade recipient loses connection.
    host.set_viewport_size({"width": 1280, "height": 720})
    guest.set_viewport_size({"width": 390, "height": 844})
    for payload in [
        {"command": "enable"}, {"command": "edit"},
        {"command": "patch", "kind": "hand", "player": 0, "resources": {"BRICK": 2, "LUMBER": 0, "WOOL": 0, "GRAIN": 0, "ORE": 0}},
        {"command": "patch", "kind": "hand", "player": 1, "resources": {"BRICK": 0, "LUMBER": 0, "WOOL": 2, "GRAIN": 0, "ORE": 0}},
        {"command": "apply", "player": 0, "phase": "action"}, {"command": "disable"},
    ]:
        assert host.evaluate("data => post('test', data)", payload)
    host.locator('#actionTray [data-type="propose_trade"]').click()
    host.locator("#tradeTo").select_option("1")
    host.locator('.trade-count[data-side="give"][data-resource="BRICK"]').fill("1")
    host.locator('.trade-count[data-side="receive"][data-resource="WOOL"]').fill("1")
    host.locator("#tradeConfirm").click()
    guest.wait_for_selector("#tradeOffer", state="visible")
    assert host.locator('#actionTray [data-type="cancel_trade"]').inner_text() == "Cancel offer"
    assert "cancel your offer" in host.locator("#tradeOffer").inner_text()
    assert host.evaluate("JSON.stringify(view.game.acting_players)") == "[1]"
    guest.locator('#actionTray [data-type="accept_trade"]').click()
    # Retain the stale confirmation to exercise acceptance racing withdrawal.
    guest.evaluate("clearInterval(poll)")
    contexts[1].set_offline(True)
    host.screenshot(path="/tmp/seafarers-trade-cancel-desktop.png")
    host.set_viewport_size({"width": 320, "height": 740})
    host.screenshot(path="/tmp/seafarers-trade-cancel-mobile.png")
    cancel = host.locator('#actionTray [data-type="cancel_trade"]')
    assert cancel.is_visible()
    cancel.click()
    host.wait_for_function("view.game.phase === 'action' && view.game.pending_trade === null")
    assert host.evaluate("view.game.you.resources.BRICK === 2 && view.game.you.resources.WOOL === 0")
    assert "Cancelled the trade offer" in host.locator("#log").text_content()
    contexts[1].set_offline(False)
    guest.locator("#confirm").click()
    guest.wait_for_function("view.game.pending_trade === null")
    assert guest.evaluate("view.game.you.resources.WOOL === 2 && view.game.you.resources.BRICK === 0")
    assert not guest.locator("#dialog").is_visible()
    print("PASS: sender withdraws while recipient offline, mobile cancel control, stale acceptance rejected without exchanging cards")
    for context in contexts:
        context.close()
    print("PASS: persistent test/edit/bot status for two independent human seats, desktop and mobile, sidebar hidden/scrolled, refresh and disable")


def check_test_case_files(browser, url, errors):
    contexts = [browser.new_context(viewport={"width": 1280, "height": 720}) for _ in range(2)]
    host, guest = [context.new_page() for context in contexts]
    for page in (host, guest):
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
    created = host.request.post(url + "/api/rooms", data={"name": "Export host", "player_count": 3, "seed": 42}).json()
    host.evaluate("result => enter(result)", created)
    joined = guest.request.post(url + "/api/rooms/" + created["view"]["room"] + "/join", data={"name": "Export friend"}).json()
    guest.evaluate("result => enter(result)", joined)
    host.evaluate("refresh()")
    assert host.evaluate("post('fill-bots')")
    assert host.evaluate("post('configure', {ready:true})")
    guest.evaluate("refresh()")
    assert guest.evaluate("post('configure', {ready:true})")
    host.evaluate("refresh()")
    assert host.evaluate("post('start')")
    assert host.evaluate("post('test', {command:'enable'})")
    guest.wait_for_function("view?.test?.enabled")
    assert guest.locator("#exportTestCase").count() == 0
    assert guest.locator("#importTestCase").count() == 0
    host.locator("#exportTestCase").click()
    assert "every player's private hand" in host.locator("#dialogBody").inner_text()
    host.screenshot(path="/tmp/seafarers-test-case-warning.png")
    with host.expect_download() as download_info:
        host.locator("#confirmTestCase").click()
    snapshot = json.loads(open(download_info.value.path()).read())
    assert snapshot["format"] == "catan-seafarers-test-case"
    assert host.evaluate("post('test', {command:'edit'})")
    assert host.locator("#exportTestCase").is_disabled()
    assert host.locator("#importTestCase").is_disabled()
    assert host.evaluate("post('test', {command:'cancel'})")
    host.evaluate("submit(view.game.legal_actions[0])")
    assert host.evaluate("view.game.phase") == "setup_route"
    host.locator("#importTestCase").click()
    assert "Loading replaces this game position" in host.locator("#dialogBody").inner_text()
    host.set_viewport_size({"width": 320, "height": 740})
    assert host.evaluate("document.documentElement.scrollWidth <= innerWidth")
    host.screenshot(path="/tmp/seafarers-test-case-import-mobile.png")
    before = host.evaluate("JSON.stringify(view)")
    file = host.locator("#testCaseFile")
    file.set_input_files({"name":"broken.json", "mimeType":"application/json", "buffer":b'{broken'})
    host.locator("#confirmTestCase").click()
    host.wait_for_function("!$('testCaseError').hidden")
    assert "not valid JSON" in host.locator("#testCaseError").inner_text()
    assert host.evaluate("JSON.stringify(view)") == before
    file.set_input_files({"name":"wrong-case.json", "mimeType":"application/json", "buffer":b'{}'})
    host.locator("#confirmTestCase").click()
    host.wait_for_function("!$('testCaseError').hidden && !$('confirmTestCase').disabled")
    assert host.locator("#testCaseError").inner_text()
    assert host.evaluate("JSON.stringify(view)") == before
    assert host.locator("#dialog").is_visible()
    file.set_input_files({"name":"saved-case.json", "mimeType":"application/json", "buffer":json.dumps(snapshot).encode()})
    host.locator("#confirmTestCase").click()
    host.wait_for_selector("#dialog", state="hidden")
    restored = host.evaluate("api(`/rooms/${room}/test-case`)")
    assert restored == snapshot
    assert host.evaluate("view.bots_paused && view.test.checkpoint")
    guest.wait_for_function("view.game.phase === 'setup_settlement'")
    assert guest.evaluate("view.seat") == 1
    assert guest.locator("#importTestCase").count() == 0
    for context in contexts:
        context.close()
    print("PASS: private-data export warning, guest has no file controls, draft blocks files, invalid loads preserve state, exact file restore keeps friend connected")


def check_large_test_case_download(browser, url, errors):
    page = browser.new_page(viewport={"width":1280,"height":720})
    page.on("pageerror", lambda error: errors.append(str(error)))
    created = page.request.post(url + "/api/rooms", data={"name":"Large file review","player_count":3,"seed":42}).json()
    page.goto(url)
    page.evaluate("result => enter(result)", created)
    for endpoint, data in [("fill-bots",{}),("configure",{"ready":True}),("start",{}),("test",{"command":"enable"})]:
        assert page.evaluate("data => post(data.endpoint,data.payload)", {"endpoint":endpoint,"payload":data})
    snapshot = page.evaluate("api(`/rooms/${room}/test-case`)")
    # A long legitimate public log makes compact JSON valid but pretty JSON
    # exceed the file-input limit. Keep each entry within serializer bounds.
    log = dict(snapshot["state"]["items"])["public_log"]["items"]
    log.clear()
    compact_size = lambda: len(json.dumps(snapshot,separators=(",", ":")).encode())
    while compact_size() < 889990:
        log.append("x" * min(9000, 889990 - compact_size() - 3))
    pretty_size = len(json.dumps(snapshot,indent=2).encode())
    assert compact_size() <= 900000 < pretty_size
    # Validate the enlarged case through the real backend before exporting it.
    assert page.evaluate("snapshot => post('test',{command:'import',snapshot})", snapshot)
    page.locator("#exportTestCase").click()
    with page.expect_download() as download_info:
        page.locator("#confirmTestCase").click()
    download_path = download_info.value.path()
    with open(download_path,"rb") as saved:
        downloaded = saved.read()
    assert len(downloaded) <= 900000, len(downloaded)
    assert json.loads(downloaded) == snapshot
    before_revision = page.evaluate("view.revision")
    page.locator("#importTestCase").click()
    page.locator("#testCaseFile").set_input_files(download_path)
    page.locator("#confirmTestCase").click()
    page.wait_for_selector("#dialog",state="hidden")
    assert page.evaluate("view.revision") == before_revision + 1
    assert page.evaluate("api(`/rooms/${room}/test-case`)") == snapshot
    page.screenshot(path="/tmp/seafarers-large-test-case-loaded.png")
    page.close()
    print(f"PASS: large case validated, downloaded and reimported unchanged ({len(downloaded)} bytes compact; {pretty_size} bytes with former pretty formatting)")


def check(url):
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, executable_path="/usr/bin/chromium", args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        def seed_room(route):
            payload = route.request.post_data_json
            route.continue_(post_data=json.dumps({**payload, "seed": 42}))
        page.route("**/api/rooms", seed_room)
        supported = page.request.get(url.rstrip("/") + "/api/scenarios").json()["scenarios"]
        page.goto(url)
        page.wait_for_function("!document.querySelector('#createRoomBtn').disabled")
        page.locator("#expansionMode").select_option("seafarers")
        offered = page.locator("#scenario option").evaluate_all("nodes => nodes.map(n => n.value)")
        supported_ids = {item["id"] for item in supported}
        assert set(offered) == supported_ids - {"base"}, (offered, supported_ids)
        if "base" not in supported_ids:
            enabled_modes = page.locator("#expansionMode option").evaluate_all("nodes => nodes.filter(n => !n.disabled).map(n => n.value)")
            assert enabled_modes == ["seafarers"], enabled_modes
        page.locator("#createName").fill("UI acceptance")
        page.locator("#playerCount").select_option("3")
        page.locator("#createRoomBtn").click()
        page.locator("#fillBots").click()
        page.locator("#readyBtn").click()
        page.locator("#startBtn").click()
        page.wait_for_selector("#board .hex")
        assert page.locator("#hand .commodity").count() == 0
        assert page.locator("#hand .city-improvements").count() == 0
        assert page.locator('#players [data-chip="development"]').count() == 3
        # Exercise real SVG hit targets and confirmation dialogs during setup.
        for _ in range(4):
            try:
                page.wait_for_function("view.game.legal_actions.length > 0", timeout=10000)
            except Exception:
                print(page.evaluate("({phase:view.game.phase,actor:view.game.acting_players,paused:view.bots_paused,events:view.events.slice(-6),toast:document.querySelector('#toast').textContent})"), flush=True)
                raise
            action = page.evaluate("view.game.legal_actions[0]")
            assert action["type"] in {"place_settlement", "place_route", "setup_settlement", "setup_route"}, action
            # Keep the target in view after a non-default pan/zoom; test transformed hit areas.
            page.evaluate("""a => {
                let l=view.game.layout,vertices=l.vertices,p;
                if(a.vertex)p=vertices[a.vertex];
                else{let e=l.edges[a.edge],u=vertices[e.a],v=vertices[e.b];p={x:(u.x+v.x)/2,y:(u.y+v.y)/2}}
                let vb=l.view_box;zoom=1.6;pan={x:vb.x+vb.width/2-p.x,y:vb.y+vb.height/2-p.y};updateBoardViewport(view.game);
            }""", action)
            kind = "vertex" if "vertex" in action else "edge"
            target = action.get("vertex", action.get("edge"))
            revision = page.evaluate("view.revision")
            node = page.locator(f'#board [data-kind="{kind}"][data-id="{target}"]').first
            # SVG horizontal lines have zero-height DOM bounds; click their painted midpoint.
            position = node.evaluate("e => {let b=e.getBoundingClientRect();return {x:b.x+b.width/2,y:b.y+b.height/2}}")
            hit = page.evaluate("p => {let e=document.elementFromPoint(p.x,p.y);return e?.outerHTML.slice(0,250)}", position)
            page.mouse.click(position["x"], position["y"])
            # A coast can offer a road or a ship before the confirmation.
            if page.locator("#dialog").is_visible() and page.locator("#dialogBody.choice-grid").count():
                page.locator("#dialogBody button").first.click()
            try:
                page.locator("#confirm").click(timeout=5000)
            except Exception:
                print({"action": action, "hit": hit, "errors": errors}, flush=True)
                raise
            page.wait_for_function("r => view.revision > r", arg=revision)
        page.wait_for_function("view.game.phase === 'roll'")
        page.locator("#enableTest").click()
        page.locator("#saveTest").click()
        page.reload()
        page.wait_for_selector("#board .hex")
        page.locator("#restoreTest").click()
        page.wait_for_function("view.events.some(e => e.message === 'Host test control: restore')")
        # Exercise discard limits against an actual eight-card hand and a forced seven.
        page.locator("#editTest").click()
        page.locator("#editHand").click()
        for name, count in {"BRICK": 0, "LUMBER": 0, "WOOL": 6, "GRAIN": 1, "ORE": 1}.items():
            page.locator(f'.test-resource[data-resource="{name}"]').fill(str(count))
        page.locator("#setHand").click()
        page.locator("#applyTest").click()
        page.locator("#testPhase").select_option("roll")
        page.locator("#applyPosition").click()
        page.locator("#testRoll").click()
        page.locator("#testDie1").fill("3")
        page.locator("#testDie2").fill("4")
        page.locator("#rollChosen").click()
        page.locator('#actionTray button[data-type="discard"]').click()
        page.locator('.resource-count[data-resource="GRAIN"]').fill("4")
        assert page.locator("#resourceConfirm").is_disabled()
        assert page.locator("#dialog").is_visible()
        assert "within the available counts" in page.locator("#countHelp").inner_text()
        page.locator('.resource-count[data-resource="GRAIN"]').fill("0")
        page.locator('.resource-count[data-resource="WOOL"]').fill("4")
        page.locator("#resourceConfirm").click()
        page.wait_for_function("view.game.phase === 'move_token'")
        page.locator("#restoreTest").click()
        page.wait_for_function("view.game.phase === 'roll'")
        page.locator("#disableTest").click()
        page.wait_for_function("!view.test.enabled && !view.bots_paused")
        assert page.locator('#actionTray button[data-type="roll"]').is_visible()
        for width, height in [(1440, 1000), (800, 900), (390, 844)]:
            page.set_viewport_size({"width": width, "height": height})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            assert page.locator("#board .hex").count() > 0
            page.locator("#resetView").click()
            bounds = page.locator("#boardViewport").bounding_box()
            point_js = "() => {let s=document.querySelector('#board'),p=new DOMPoint(300,300).matrixTransform(s.getScreenCTM());return {x:p.x,y:p.y}}"
            page.evaluate("globalThis.dragTile=document.querySelector('#board .hex')")
            before = page.evaluate(point_js)
            page.mouse.move(bounds["x"] + 8, bounds["y"] + bounds["height"] / 2)
            page.mouse.down()
            page.mouse.move(bounds["x"] + 68, bounds["y"] + bounds["height"] / 2 + 20, steps=4)
            page.mouse.up()
            after = page.evaluate(point_js)
            if abs(after["x"] - before["x"] - 60) >= 1:
                print(page.evaluate("({events:globalThis.dragEvents,pan,zoom,drag,cameraFrame,transform:$('boardStage').style.transform,scroll:scrollY,frame:$('boardViewport').getBoundingClientRect().toJSON()})"), flush=True)
            assert abs(after["x"] - before["x"] - 60) < 1, (width, before, after)
            assert abs(after["y"] - before["y"] - 20) < 1, (width, before, after)
            center_js = "() => {let s=document.querySelector('#board'),f=document.querySelector('#boardViewport').getBoundingClientRect();let p=new DOMPoint(f.x+f.width/2,f.y+f.height/2).matrixTransform(s.getScreenCTM().inverse());return {x:p.x,y:p.y}}"
            center = page.evaluate(center_js)
            page.locator("#zoomIn").click()
            zoomed = page.evaluate(center_js)
            assert abs(zoomed["x"] - center["x"]) < .01
            assert abs(zoomed["y"] - center["y"]) < .01
            # Re-grab the clipped frame after zooming; even blank margins remain draggable.
            page.evaluate("""() => {globalThis.dragEvents=[];if(!globalThis.dragLogger){globalThis.dragLogger=e=>{dragEvents.push({type:e.type,x:e.clientX,y:e.clientY,target:e.target.id||e.target.nodeName,pan:{...pan},drag:drag?{id:drag.pointerId,x:drag.x,y:drag.y}:null})};for(let type of ['pointerdown','pointermove','pointerup','pointercancel','lostpointercapture'])document.addEventListener(type,dragLogger,true)}}""")
            before = page.evaluate(point_js)
            page.mouse.move(bounds["x"] + 8, bounds["y"] + bounds["height"] / 2)
            page.mouse.down()
            page.mouse.move(bounds["x"] + 68, bounds["y"] + bounds["height"] / 2 + 20, steps=8)
            page.mouse.up()
            after = page.evaluate(point_js)
            if abs(after["x"] - before["x"] - 60) >= 1:
                print(page.evaluate("({events:globalThis.dragEvents,pan,zoom,drag,cameraFrame,transform:$('boardStage').style.transform,scroll:scrollY,frame:$('boardViewport').getBoundingClientRect().toJSON()})"), flush=True)
            assert abs(after["x"] - before["x"] - 60) < 1, (width, before, after)
            assert abs(after["y"] - before["y"] - 20) < 1, (width, before, after)
            assert page.evaluate("dragTile === document.querySelector('#board .hex')")
            page.locator("#resetView").click()
        # A reload during a temporary outage must retain the seat and allow reconnect.
        code = page.evaluate("room")
        saved = page.evaluate("token")
        endpoint = f"**/api/rooms/{code}"
        page.route(endpoint, lambda route: route.abort("failed"))
        page.reload()
        page.wait_for_selector("#reconnectPanel", state="visible")
        assert page.evaluate("localStorage.getItem('seafarers:' + location.hash.slice(1))") == saved
        page.unroute(endpoint)
        page.locator("#reconnectBtn").click()
        page.wait_for_selector("#board .hex")
        assert page.evaluate("token") == saved
        # An expired room must close pending confirmations and clear board selection.
        page.evaluate("confirmAction({type:'roll'});selectedType='move_ship';selectedSource='e005'")
        assert page.locator("#dialog").is_visible()
        page.route(endpoint, lambda route: route.fulfill(
            status=404, content_type="application/json", body='{"error":"room not found"}'
        ))
        page.wait_for_selector("#landing", state="visible")
        assert "no longer available" in page.locator("#landingError").inner_text()
        assert page.locator("#dialog").is_hidden()
        assert page.evaluate("selectedType === null && selectedSource === null")
        page.evaluate("submit({type:'roll'})")
        assert page.evaluate("code => localStorage.getItem('seafarers:' + code)", code) is None
        if "base" in supported_ids:
            # Gating irrelevant C&K fields must preserve them in a combined game.
            page.goto(url)
            page.wait_for_function("!document.querySelector('#createRoomBtn').disabled")
            page.locator("#expansionMode").select_option("combined")
            page.locator("#createName").fill("Combined UI acceptance")
            page.locator("#createRoomBtn").click()
            page.locator("#fillBots").click()
            page.locator("#readyBtn").click()
            page.locator("#startBtn").click()
            page.wait_for_selector("#board .hex")
            assert page.locator("#hand .commodity").count() == 3
            assert page.locator("#hand .city-improvements").count() == 1
            assert page.locator('#players [data-chip="progress"]').count() == page.evaluate("view.game.players.length")
            page.reload()
            page.wait_for_selector("#board .hex")
            assert "CITIES & KNIGHTS" in page.locator("#brandExpansion").inner_text()
        check_trade_stats_log(browser, url.rstrip("/"), errors)
        check_shared_test_indicator(browser, url.rstrip("/"), errors)
        check_test_case_files(browser, url.rstrip("/"), errors)
        check_large_test_case_download(browser, url.rstrip("/"), errors)
        assert not errors, errors
        print("PASS: SVG setup, turn controls, reload, checkpoint restore, bot resume, discard limits, capabilities, three viewport widths with pan/zoom, outage reconnect and expired-room dialog recovery; no JS errors")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8879")
    check(parser.parse_args().url)
