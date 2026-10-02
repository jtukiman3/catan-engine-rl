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
