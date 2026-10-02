"""JSON-lines interface for local agents using either game engine.

Requests: {"op":"describe"}, {"op":"reset","seed":17}, {"op":"observe"},
{"op":"observe","player":1}, or {"op":"step","player":0,"action":{...}}.
Each response is one JSON object. Observe returns the selected seat's knowledge,
canonical action_templates and parameters, never the research state or seed.
This is a trusted local process API; seat authorization belongs to the web server.
"""
from __future__ import annotations
import argparse
import json
import sys

from .headless import make_env
from .rl import SCHEMA_VERSION

PROTOCOL_VERSION = 1


def dispatch(env, request):
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    op = request.get("op", "observe")
    if op == "describe":
        if set(request) - {"op"}:
            raise ValueError("describe accepts only op")
        native = hasattr(env.game, "native")
        return {"protocol_version": PROTOCOL_VERSION, "observation_schema_version": SCHEMA_VERSION,
                "backend": "rust" if native else "python", "visibility": "player",
                "transactional_steps": native or not env.fast,
                "game": {"scenario": env.scenario, "players": env.players, "cities_knights": env.cities_knights,
                         "turn_rule": env.turn_rule, "domestic_trade": env.domestic_trade,
                         "target_score": env.game.view(0)["scenario"]["target_score"], "max_steps": env.max_steps},
                "operations": {"describe": {"required": ["op"]},
                               "observe": {"required": ["op"], "optional": ["player"]},
                               "state": {"alias_of": "observe"},
                               "reset": {"required": ["op", "seed"]},
                               "step": {"required": ["op", "player", "action"]}},
                "action_contract": "Copy a current action_template and fill its parameters. Only actor may step; actor=null ends the episode."}
    if op in ("observe", "state"):
        if set(request) - {"op", "player"}:
            raise ValueError("observe accepts op and player")
        return env.observe(request.get("player"))
    if op == "reset":
        if set(request) - {"op", "seed"}:
            raise ValueError("reset accepts op and seed")
        return env.reset(seed=request["seed"])
    if op == "step":
        if set(request) - {"op", "player", "action"}:
            raise ValueError("step accepts op, player and action")
        return env.step(request["player"], request["action"])
    raise ValueError("op must be describe, observe, state, reset or step")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend",choices=("python","rust"),default="python")
    parser.add_argument("--scenario",default="base")
    parser.add_argument("--players",type=int,default=3)
    parser.add_argument("--cities-knights",action="store_true")
    parser.add_argument("--turn-rule",choices=("paired","classic"),default="paired")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--max-steps",type=int,default=5000)
    parser.add_argument("--target-vp",type=int)
    parser.add_argument("--no-domestic-trade",action="store_true")
    args=parser.parse_args(argv)
    try:
        env=make_env(args.scenario,args.players,cities_knights=args.cities_knights,
                     max_steps=args.max_steps,turn_rule=args.turn_rule,backend=args.backend,
                     target_score=args.target_vp,domestic_trade=not args.no_domestic_trade,fast=False)
        env.reset(seed=args.seed)
    except (ValueError,ImportError) as error:
        parser.error(str(error))
    # Keep stdout machine-readable; no greeting or progress lines.
    for line in sys.stdin:
        try:
            response={"ok":True,"result":dispatch(env,json.loads(line))}
        except (ValueError,KeyError,TypeError,OverflowError) as error:
            response={"ok":False,"error":{"type":type(error).__name__,"message":str(error)}}
        print(json.dumps(response,separators=(",",":")),flush=True)
    return 0


if __name__=="__main__":
    sys.exit(main())
