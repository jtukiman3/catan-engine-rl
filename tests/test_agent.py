import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from catan_engine.agent import dispatch
from catan_engine.rl import SeafarersEnv


def test_json_agent_boundary_uses_legal_templates_and_preserves_state_on_rejection():
    env=SeafarersEnv("base",3,max_steps=20)
    observation=dispatch(env,{"op":"reset","seed":7})
    actor=observation["actor"]
    assert observation["action_templates"] and "parameters" in observation
    result=dispatch(env,{"op":"step","player":actor,"action":observation["action_templates"][0]})
    assert result["observation"]["step"]==1
    before=env.fingerprint()
    with pytest.raises(ValueError): dispatch(env,{"op":"step","player":actor,"action":{"type":"missing"}})
    assert env.fingerprint()==before
    for viewer in range(3):
        view=dispatch(env,{"op":"state","player":viewer})["view"]
        assert all("resources" not in other for other in view["players"])
        assert "seed" not in view and "rng" not in view and "fog_truth" not in view


@pytest.mark.parametrize("backend",["python","rust"])
def test_agent_cli_stdout_is_json_and_recovers_from_bad_input(backend):
    if backend=="rust": pytest.importorskip("catan_engine._catan_native")
    environment={**os.environ,"PYTHONPATH":str(Path(__file__).resolve().parents[1]/"src")}
    result=subprocess.run([sys.executable,"-m","catan_engine.agent","--backend",backend,"--cities-knights"],
        input='{"op":"reset","seed":17}\ninvalid\n{"op":"observe","player":1}\n',
        capture_output=True,text=True,env=environment,check=True)
    responses=[json.loads(line) for line in result.stdout.splitlines()]
    assert [r["ok"] for r in responses]==[True,False,True]
    assert responses[0]["result"]["action_templates"]
    assert responses[2]["result"]["action_templates"]==[]
    assert responses[2]["result"]["view"]["you"]["id"]==1
    assert result.stderr==""


def test_rebuilding_native_does_not_break_an_already_running_agent():
    pytest.importorskip("catan_engine._catan_native")
    import shutil
    if not shutil.which("cargo"):pytest.skip("Rust toolchain unavailable")
    import catan_engine._catan_native as extension
    environment={**os.environ,"PYTHONPATH":str(Path(__file__).resolve().parents[1]/"src")}
    process=subprocess.Popen([sys.executable,"-m","catan_engine.agent","--backend","rust"],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=environment)
    def send(request):
        process.stdin.write(json.dumps(request)+"\n");process.stdin.flush()
        return json.loads(process.stdout.readline())
    try:
        observation=send({"op":"observe"})["result"]
        prior_inode=Path(extension.__file__).stat().st_ino
        subprocess.run([sys.executable,"scripts/build_native.py"],check=True,capture_output=True,text=True)
        if os.name=="posix":assert Path(extension.__file__).stat().st_ino!=prior_inode
        response=send({"op":"step","player":observation["actor"],"action":observation["action_templates"][0]})
        assert response["ok"] and response["result"]["observation"]["step"]==1
        assert send({"op":"observe"})["ok"]
    finally:
        process.stdin.close()
        process.wait(timeout=20)
        process.stdout.close();process.stderr.close()
    assert process.returncode==0


@pytest.mark.parametrize('backend',['python','rust'])
def test_discovery_reports_versions_public_config_and_commands_without_mutation(backend):
    if backend=='rust':pytest.importorskip('catan_engine._catan_native')
    from catan_engine.headless import make_env
    from catan_engine.rl import SCHEMA_VERSION
    env=make_env('fog-islands',5,cities_knights=True,turn_rule='classic',max_steps=12,
                 domestic_trade=False,target_score=14,backend=backend,fast=False)
    before=env.fingerprint()
    info=dispatch(env,{'op':'describe'})
    assert info['protocol_version']==1 and info['observation_schema_version']==SCHEMA_VERSION
    assert info['backend']==backend and info['transactional_steps']
    assert info['game']=={'scenario':'fog-islands','players':5,'cities_knights':True,
                         'turn_rule':'classic','domestic_trade':False,'target_score':14,'max_steps':12}
    assert set(info['operations'])=={'describe','observe','state','reset','step'}
    assert 'seed' not in info['game'] and 'rng' not in info['game']
    assert env.fingerprint()==before
    with pytest.raises(ValueError):dispatch(env,{'op':'describe','player':0})
    assert env.fingerprint()==before
