"""Exercise the launcher's socket ownership and subprocess cleanup boundaries."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "playtest-online"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_until(predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    pytest.fail("Timed out waiting for the launcher")


def game_ready(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/scenarios", timeout=0.2) as response:
            return bool(json.load(response)["scenarios"])
    except OSError:
        return False


def game_request(port, path, *, payload=None, token=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})},
    )
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.load(response)


def stop(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
    try:
        return process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        pytest.fail("Launcher did not stop after SIGINT")


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_local_game_works_from_another_directory_and_releases_port(tmp_path, stop_signal):
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, str(LAUNCHER), "--local", "--port", str(port)],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        wait_until(lambda: game_ready(port))
        process.send_signal(stop_signal)
        output, _ = process.communicate(timeout=10)
        assert process.returncode == 0, output
        assert not game_ready(port)
        # A quick restart must work even after serving HTTP requests.
        restarted = subprocess.run(
            [sys.executable, str(LAUNCHER), "--local", "--check", "--port", str(port)],
            capture_output=True, text=True, timeout=10,
        )
        assert restarted.returncode == 0, restarted.stderr
    finally:
        stop(process)


def fake_tailscale(tmp_path, *, config=None, fail=False):
    executable = tmp_path / "tailscale"
    started = tmp_path / "funnel-started.json"
    stopped = tmp_path / "funnel-stopped"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, signal, sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args == ['status', '--json']:\n"
        "    print(json.dumps({'BackendState': 'Running', 'Self': {'Online': True}}))\n"
        "elif args == ['serve', 'status', '--json']:\n"
        f"    print({json.dumps(config or {})!r})\n"
        "else:\n"
        f"    Path({str(started)!r}).write_text(json.dumps(args))\n"
        f"    if {fail!r}: sys.exit(7)\n"
        "    def finish(signum, frame):\n"
        f"        Path({str(stopped)!r}).write_text('closed')\n"
        "        sys.exit(0)\n"
        "    signal.signal(signal.SIGINT, finish)\n"
        "    while True: time.sleep(0.1)\n"
    )
    executable.chmod(0o755)
    return {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}, started, stopped


def test_busy_port_is_never_exposed_or_stopped(tmp_path):
    environment, started, _ = fake_tailscale(tmp_path)
    with socket.socket() as existing:
        existing.bind(("127.0.0.1", 0))
        existing.listen()
        port = existing.getsockname()[1]
        result = subprocess.run(
            [sys.executable, str(LAUNCHER), "--port", str(port)],
            env=environment, capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 1
        assert "no tunnel was started" in result.stderr
        assert not started.exists()
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass


def test_existing_tailscale_service_is_not_replaced(tmp_path):
    environment, started, _ = fake_tailscale(tmp_path, config={"TCP": {"443": {"HTTPS": True}}})
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), "--port", str(free_port())],
        env=environment, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1
    assert "will not replace another service" in result.stderr
    assert not started.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_funnel_exit_and_interrupt_stop_both_services(tmp_path, fail):
    environment, started, stopped = fake_tailscale(tmp_path, fail=fail)
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, str(LAUNCHER), "--port", str(port)],
        env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        wait_until(started.exists)
        assert json.loads(started.read_text()) == ["funnel", str(port)]
        if not fail:
            assert game_ready(port)
            process.send_signal(signal.SIGINT)
        output, _ = process.communicate(timeout=10)
        assert process.returncode == (7 if fail else 0), output
        if not fail:
            assert stopped.read_text() == "closed"
        assert not game_ready(port)
    finally:
        stop(process)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("source", ["plain-text", "env-file", "environment"])
def test_jev_enabled_for_two_humans_and_remaining_bot(tmp_path, local, source):
    environment, started, _ = fake_tailscale(tmp_path)
    environment.pop("TYPESAFE_API_KEY", None)
    key = "fake-launcher-test-key"
    arguments = ["--local"] if local else []
    if source == "environment":
        environment["TYPESAFE_API_KEY"] = key
    else:
        key_file = tmp_path / "typesafe-key"
        key_file.write_text(key + "\n" if source == "plain-text" else f'TYPESAFE_API_KEY="{key}"\n')
        arguments.extend(["--jev-key-file", str(key_file)])
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, str(LAUNCHER), "--port", str(port), *arguments],
        env=environment, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        wait_until(lambda: game_ready(port))
        if not local:
            wait_until(started.exists)
        host = game_request(port, "/api/rooms", payload={"name": "Host", "scenario_id": "base", "player_count": 3})
        path = f'/api/rooms/{host["view"]["room"]}'
        assert host["view"]["bot_policies"][0:2] == ["local", "builder"]
        assert host["view"]["bot_policies"][-1] == "jev"
        friend = game_request(port, path + "/join", payload={"name": "Friend"})
        filled = game_request(port, path + "/fill-bots", token=host["token"],
                              payload={"revision": friend["view"]["revision"], "policy": "jev", "max_requests": 10})
        assert [(seat["name"], seat["bot"]) for seat in filled["seats"]] == [
            ("Host", False), ("Friend", False), ("JEV 3", True)]
        assert filled["seats"][2]["bot_policy"] == "jev"
        guest_view = game_request(port, path, token=friend["token"])
        assert guest_view["seat"] == 1 and not guest_view["is_host"]
        assert guest_view["seats"] == filled["seats"]
        assert key not in json.dumps([host, friend, filled, guest_view])
        # Filling the lobby constructs the real policy but makes no paid call.
        assert filled["jev"] == {"requests": 0, "max_requests": 10}
    finally:
        output, _ = stop(process)
    assert process.returncode == 0, output
    assert "JEV bots enabled" in output and key not in output
    assert not game_ready(port)
    assert started.exists() is (not local)


def test_check_validates_plain_text_key_without_starting_game_or_funnel(tmp_path):
    environment, started, _ = fake_tailscale(tmp_path)
    key_file = tmp_path / "catan-key"
    key_file.write_text("fake-check-test-key\n")
    port = free_port()
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), "--check", "--port", str(port), "--jev-key-file", str(key_file)],
        env=environment, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "JEV bots enabled" in result.stdout
    assert "fake-check-test-key" not in result.stdout + result.stderr
    assert not started.exists() and not game_ready(port)


@pytest.mark.parametrize("content", [None, "", "UNRELATED=value\n", 'TYPESAFE_API_KEY="unterminated-secret\n'])
def test_bad_key_file_fails_before_starting_game_or_funnel(tmp_path, content):
    environment, started, _ = fake_tailscale(tmp_path)
    environment["TYPESAFE_API_KEY"] = "existing-key-must-not-mask-bad-file"
    key_file = tmp_path / "bad-key"
    if content is not None:
        key_file.write_text(content)
    port = free_port()
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), "--port", str(port), "--jev-key-file", str(key_file)],
        env=environment, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1
    assert "Playtest:" in result.stderr and "Traceback" not in result.stderr
    assert "unterminated-secret" not in result.stdout + result.stderr
    assert not started.exists() and not game_ready(port)
