"""The native engine keeps the existing Python research journal/export workflow."""
import json

import pytest

pytest.importorskip("catan_engine._catan_native")
from catan_engine.benchmark import run_episode
from catan_engine.dataset import transitions
from catan_engine.recording import recover_replay
from catan_engine.rl import RandomPolicy
from catan_engine.rust_backend import ENGINE, RustSeafarersEnv


@pytest.mark.parametrize("scenario,ck",[("base",False),("fog-islands",False),("base",True),("fog-islands",True)])
def test_native_journal_recovery_replay_and_private_dataset_projection(tmp_path,scenario,ck):
    directory=tmp_path/'journal'
    summary,replay=run_episode(scenario,3,12,80,[RandomPolicy]*3,
                              session_dir=directory,cities_knights=ck,backend="rust")
    assert summary["error"] is None and summary["truncated"]
    assert summary["engine"]==ENGINE
    assert recover_replay(directory)==replay
    assert RustSeafarersEnv.replay(replay).fingerprint()==replay["fingerprint"]
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest["engine"]==ENGINE
    assert 'native/src/game.rs' in manifest["source_fingerprints"]
    private=list(transitions(directory,visibility="player"))
    assert len(private)==80
    for row in private:
        assert 'research_state' not in row and 'unfiltered_facts' not in row
        for observation in (row['observation'],row['next_observation']):
            view=observation['view']
            assert 'rng' not in view and 'seed' not in view and 'fog_truth' not in view
            assert all('resources' not in player for player in view['players'])
    full=list(transitions(directory,visibility="omniscient"))
    assert len(full)==80
    assert full[0]['research_state']['engine']==ENGINE
    assert full[-1]['next_research_state']['fingerprint']==replay['fingerprint']
    manifest['engine']='unknown-native-version'
    (directory/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='unsupported journal engine'):recover_replay(directory)
