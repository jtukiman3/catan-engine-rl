#!/usr/bin/env python3
"""Controlled Python/Rust CPU, throughput and Linux RSS comparisons.

Each sample runs in a fresh process and consumes the same prerecorded Python
matches. No paid policies, network calls or journal file I/O enter the timers.
Rules-only and complete Python-facing RL paths are reported separately. Memory
samples hold fresh game objects, without replay/history growth.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def prepare(path):
    from catan_engine.rl import RandomPolicy, SeafarersEnv
    cases = [(3,"paired",1),(4,"paired",7),(5,"paired",3),(6,"paired",4),(5,"classic",5),(6,"classic",6)]
    episodes = []
    for players, rule, seed in cases:
        env = SeafarersEnv("base",players,5000,fast=True,turn_rule=rule)
        observation = env.reset(seed=seed)
        policies = [RandomPolicy(seed*1009+p,favor_building=True) for p in range(players)]
        while env.actor is not None:
            observation = env.step(env.actor,policies[env.actor].choose_action(observation))["observation"]
        if not env.terminated:
            raise RuntimeError(f"corpus fixture did not finish: {players}/{rule}/{seed}")
        episodes.append({"players":players,"turn_rule":rule,"seed":seed,"decisions":env.trace,
                         "winner":env.game.winner,"view_digest":digest(env.game.view(0))})
        print(f"corpus: {players}p {rule} seed {seed}: {env.steps} actions, winner {env.game.winner}",flush=True)
    path.write_text(json.dumps({"episodes":episodes},separators=(",",":"))+"\n")


def rss_kib():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"): return int(line.split()[1])
    raise RuntimeError("Linux /proc required for current RSS")


def imports():
    # Import both paths in every process to hold the same library/interpreter
    # baseline. Release extension import is explicit even for Python samples.
    from catan_engine._catan_native import NativeGame
    from catan_engine.rust_backend import RustSeafarersEnv, RustGame
    from catan_engine.rl import SeafarersEnv
    from catan_engine.seafarers import SeafarersGame
    return NativeGame, RustSeafarersEnv, RustGame, SeafarersEnv, SeafarersGame


def sample(mode, path, repeat):
    NativeGame, RustEnv, RustGame, PythonEnv, PythonGame = imports()
    episodes = json.loads(path.read_text())["episodes"]
    for ep in episodes:
        for d in ep["decisions"]: d["encoded"] = json.dumps(d["action"])
    gc.collect()
    baseline = rss_kib()
    total, winners = 0, []
    wall0, cpu0 = time.perf_counter(), time.process_time()
    for _ in range(repeat):
        for ep in episodes:
            n, rule, seed = ep["players"], ep["turn_rule"], ep["seed"]
            if mode.startswith("rl-"):
                env = RustEnv("base",n,5000,turn_rule=rule) if mode=="rl-rust" else PythonEnv("base",n,5000,turn_rule=rule,fast=mode=="rl-python-fast")
                env.reset(seed=seed)
                for d in ep["decisions"]: env.step(d["player"],d["action"])
                view, winner = env.game.view(0), env.game.winner
            else:
                game = PythonGame("base",n,seed=seed,turn_rule=rule)
                # The env's research defaults make all seats human.
                for player in game.players: player.is_bot=False
                if mode=="core-rust":
                    game = RustGame(game)
                    for d in ep["decisions"]: game.native.apply(d["player"],d["encoded"])
                    view = game.view(0); winner=game.native.status()[4]
                else:
                    for d in ep["decisions"]: game.act(d["player"],d["action"])
                    view, winner = game.view(0), game.winner
            if digest(view) != ep["view_digest"] or winner != ep["winner"]:
                raise RuntimeError(f"corpus divergence: {mode}/{n}/{rule}/{seed}")
            total += len(ep["decisions"]); winners.append(winner)
            # Prevent old envs from living across a subsequent allocation.
            if mode.startswith("rl-"): del env
            else: del game
    cpu,wall = time.process_time()-cpu0,time.perf_counter()-wall0
    return {"mode":mode,"actions":total,"games":len(winners),"wall_seconds":wall,"cpu_seconds":cpu,
            "actions_per_second":total/wall,"cpu_us_per_action":cpu*1e6/total,
            "cpu_percent_of_one_core":100*cpu/wall,"baseline_rss_kib":baseline,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "final_rss_kib":rss_kib(),"outcomes_verified":True}


def memory(mode, count):
    NativeGame, RustEnv, RustGame, PythonEnv, PythonGame = imports()
    # Warm both constructors before the RSS baseline to exclude one-time module
    # loading and allocator initialization from retained-game growth.
    warm = [PythonGame("base",4,seed=0),RustGame(PythonGame("base",4,seed=0))]
    del warm
    gc.collect()
    baseline = rss_kib()
    factory = (lambda seed: RustGame(PythonGame("base",4,seed=seed))) if mode=="rust" else (lambda seed:PythonGame("base",4,seed=seed))
    games = [factory(i) for i in range(count)]
    gc.collect()
    current = rss_kib()
    return {"mode":mode,"games":count,"baseline_rss_kib":baseline,"retained_rss_kib":current,
            "rss_growth_kib":current-baseline,"growth_kib_per_game":(current-baseline)/count,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def child(script, args):
    result=subprocess.run([sys.executable,str(script),*args],capture_output=True,text=True,check=True)
    return json.loads(result.stdout)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--corpus",type=Path)
    parser.add_argument("--samples",type=int,default=3)
    parser.add_argument("--repeat",type=int,default=1)
    parser.add_argument("--memory-games",type=int,default=500)
    parser.add_argument("--child",choices=("core-python","core-rust","rl-python-safe","rl-python-fast","rl-rust"))
    parser.add_argument("--memory-child",choices=("python","rust"))
    args=parser.parse_args()
    if args.child:
        print(json.dumps(sample(args.child,args.corpus,args.repeat)));return
    if args.memory_child:
        print(json.dumps(memory(args.memory_child,args.memory_games)));return
    if not args.output: parser.error("--output is required")
    if min(args.samples,args.repeat,args.memory_games)<1: parser.error("counts must be positive")
    args.output.mkdir(parents=True,exist_ok=False)
    corpus = args.corpus or args.output/"corpus.json"
    if not args.corpus: prepare(corpus)
    modes=["core-python","core-rust","rl-python-safe","rl-python-fast","rl-rust"]
    results=[]
    # Alternate order to limit systematic thermal/cache effects.
    for i in range(args.samples):
        for mode in modes if i%2==0 else list(reversed(modes)):
            row=child(Path(__file__).resolve(),["--child",mode,"--corpus",str(corpus),"--repeat",str(args.repeat)])
            results.append(row)
            print(f"sample {i+1} {mode}: {row['actions_per_second']:.1f} actions/s, {row['cpu_us_per_action']:.1f} CPU us/action, peak {row['peak_rss_kib']/1024:.1f} MiB",flush=True)
            (args.output/"samples.json").write_text(json.dumps(results,indent=2)+"\n")
    memories=[]
    for i in range(args.samples):
        for mode in ("python","rust") if i%2==0 else ("rust","python"):
            row=child(Path(__file__).resolve(),["--memory-child",mode,"--memory-games",str(args.memory_games)])
            memories.append(row)
            print(f"memory {i+1} {mode}: {row['growth_kib_per_game']:.1f} KiB/game",flush=True)
    metrics={}
    for mode in modes:
        metrics[mode]={key:statistics.median(row[key] for row in results if row["mode"]==mode)
                       for key in ("actions_per_second","cpu_us_per_action","peak_rss_kib","baseline_rss_kib","final_rss_kib")}
    comparison={}
    for label,base,native in [("rules_only","core-python","core-rust"),("rl_vs_fast_python","rl-python-fast","rl-rust"),("rl_vs_safe_python","rl-python-safe","rl-rust")]:
        comparison[label]={"throughput_multiplier":metrics[native]["actions_per_second"]/metrics[base]["actions_per_second"],
                           "cpu_time_reduction_percent":100*(1-metrics[native]["cpu_us_per_action"]/metrics[base]["cpu_us_per_action"]),
                           "peak_rss_reduction_percent":100*(1-metrics[native]["peak_rss_kib"]/metrics[base]["peak_rss_kib"])}
    memory_metrics={mode:statistics.median(row["growth_kib_per_game"] for row in memories if row["mode"]==mode) for mode in ("python","rust")}
    comparison["retained_game_memory"]={"games_per_sample":args.memory_games,**memory_metrics,
                                        "reduction_percent":100*(1-memory_metrics["rust"]/memory_metrics["python"])}
    cpuinfo=Path("/proc/cpuinfo").read_text()
    model=next((line.split(":",1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")),"unknown")
    report={"schema_version":1,"platform":platform.platform(),"python":sys.version,"cpu":model,"logical_cpus":os.cpu_count(),
            "rustc":subprocess.check_output(["rustc","--version"],text=True).strip(),"build":"release, thin LTO, locked dependencies",
            "corpus_sha256":hashlib.sha256(corpus.read_bytes()).hexdigest(),"corpus_cases":[{k:v for k,v in ep.items() if k!="decisions"} for ep in json.loads(corpus.read_text())["episodes"]],
            "samples_per_mode":args.samples,"repeat":args.repeat,"metrics":metrics,"comparisons":comparison,
            "samples":results,"memory_samples":memories,
            "scope":"Base 3–6 seats, paired/classic, fixed completed matches; one process/core; no web server, paid policies, disk journal or training model",
            "notes":["CPU time is process CPU consumption, not a promise of lower instantaneous utilization. A saturated simulation still uses one full core.",
                     "Peak RSS includes Python interpreter, both imported backends, corpus, observations and retained history/traces. Current RSS growth measures fresh game objects separately.",
                     "Rules-only Rust uses apply (no visibility event); RL Rust includes Python policy projection, native transactional clone, visibility/history and trace tracking.",
                     "Python safe copies whole games. Python fast is the optimized existing in-place baseline. Rust is transactional in both comparisons.",
                     "Timers include per-episode initialization, observation generation (RL modes) and final outcome verification, but exclude corpus preparation/imports.",
                     "Memory growth is allocator/RSS based, not exact object size; repeat in fresh processes and use hundreds of retained games."]}
    (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(comparison,indent=2))


if __name__=="__main__": main()
