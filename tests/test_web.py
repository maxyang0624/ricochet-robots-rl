"""Checks the web page's server, on the CPU.  Run: python tests/test_web.py"""
import http.client
import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ricochet.fast_solver import solve_many
from ricochet.game import make_game_boards, slide

SERVER = [sys.executable, str(ROOT / "web/server.py"), "--device", "cpu"]
QUIET = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
BITS = 1 << np.arange(4)
port = None


def send(method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    if body is not None and not isinstance(body, bytes):
        body = json.dumps(body).encode()
    connection.request(method, path, body, headers if headers is not None else {"Content-Type": "application/json"})
    reply = connection.getresponse()
    text = reply.read()
    connection.close()
    return reply.status, json.loads(text) if "json" in reply.getheader("Content-Type", "") else text


def new_board():
    status, board = send("GET", "/api/board")
    assert status == 200
    return board


def unpack(board):
    return (np.array(board["walls"])[:, None] & BITS) > 0, np.array(board["robots"]), board["target"]


def follow(walls, robots, steps):
    """Replay the answer by the game's rules, checking where the page is told to draw each move."""
    robots = robots.copy()
    for s in steps:
        robots[s["robot"]] = slide(walls[None], robots[None], np.array([s["robot"]]), np.array([s["direction"]]), 16)[0]
        assert robots[s["robot"]] == s["to"]
    return robots


def test_page_and_unknown_paths():
    status, page = send("GET", "/")
    assert status == 200 and b"<svg" in page and b"http://www.w3.org" in page
    assert b"https://" not in page and b"src=" not in page  # nothing is loaded from elsewhere
    for path in ("/index.html", "/server.py", "/../README.md", "/%2e%2e/README.md", "//etc/passwd", "/api/solve", "/api"):
        status, reply = send("GET", path)
        assert status == 404 and "error" in reply, path
    assert send("POST", "/", {})[0] == 404 and send("POST", "/api/board", {})[0] == 404


def test_new_boards():
    for _ in range(30):
        board = new_board()
        cells = board["robots"] + [board["target"]]
        assert len(set(cells)) == 5 and not {119, 120, 135, 136} & set(cells)
        assert board["target"] in board["corners"] and len(set(board["corners"])) == 17
        assert send("POST", "/api/landings", board)[0] == 200  # so it passes the server's own checks


def test_landings_match_the_rules():
    rng = np.random.default_rng(0)
    walls, _ = make_game_boards(rng, 200)
    free = np.setdiff1d(np.arange(256), [119, 120, 135, 136])
    for w in walls:
        robots = rng.choice(free, 4, replace=False)
        status, reply = send("POST", "/api/landings", {"walls": (w @ BITS).tolist(), "robots": robots.tolist()})
        assert status == 200
        for robot in range(4):
            for d in range(4):
                assert reply["landings"][robot][d] == slide(w[None], robots[None], np.array([robot]), np.array([d]), 16)[0]


def test_answers_replay_and_are_never_too_short():
    solved = {"look_ahead": 0, "best_guess": 0}
    for i in range(25):
        board = new_board()
        if i % 5 == 0:  # the star can be anywhere, not only in a corner
            board["target"] = next(c for c in range(20, 256) if c not in board["robots"] + board["corners"])
        walls, robots, target = unpack(board)
        length = solve_many(walls[None], [0], robots[None], [target], 16, threads=4)[0][0]
        for mode in solved:
            status, reply = send("POST", "/api/solve", {**board, "mode": mode})
            assert status == 200 and not reply["already_solved"]
            agent, solver = reply["agent"], reply["solver"]
            assert solver["moves"] == (length if length >= 0 else None) and agent["ms"] > 0 and solver["ms"] > 0
            final = follow(walls, robots, agent["route"])
            assert len(agent["route"]) <= 20
            assert (final[0] == target) == (agent["result"] == "solved")
            if agent["result"] == "solved":
                assert len(agent["route"]) >= solver["moves"] > 0
                solved[mode] += 1
            assert len(solver["route"]) == max(length, 0)
            assert length < 0 or follow(walls, robots, solver["route"])[0] == target
    assert solved["look_ahead"] >= 20 and solved["best_guess"] >= 12, solved


def test_already_solved():
    board = new_board()
    board["robots"][0] = board["target"]
    assert send("POST", "/api/solve", {**board, "mode": "look_ahead"}) == (200, {"already_solved": True})


def test_impossible_puzzle():
    """With the star's cell walled in, both must say so, quickly."""
    board = new_board()
    walls, robots, _ = unpack(board)
    target = next(c for c in range(17, 100) if c % 16 not in (0, 15) and c not in board["robots"])
    for d, step in enumerate((-16, 16, -1, 1)):
        walls[target, d] = walls[target + step, d ^ 1] = True
    board.update(walls=(walls @ BITS).tolist(), target=target)
    for mode in ("look_ahead", "best_guess"):
        status, reply = send("POST", "/api/solve", {**board, "mode": mode})
        assert status == 200 and reply["agent"]["result"] != "solved"
        assert reply["solver"]["result"] in ("too_long", "gave_up") and reply["solver"]["moves"] is None
        assert reply["solver"]["ms"] < 10_000


def test_bad_input():
    good = {**new_board(), "mode": "look_ahead"}
    robots, walls = good["robots"], good["walls"]
    without = lambda key: {k: v for k, v in good.items() if k != key}
    one_sided = walls.copy()
    one_sided[next(c for c in range(17, 100) if c % 16 not in (0, 15) and not walls[c] & 8)] |= 8
    open_edge = [walls[0] & ~1] + walls[1:]
    bad = [[], None, 5, "x", {}, without("walls"), without("robots"), without("target"), without("mode"),
           {**good, "mode": "__init__"}, {**good, "mode": ["look_ahead"]},
           {**good, "target": 256}, {**good, "target": -1}, {**good, "target": 1.0}, {**good, "target": True},
           {**good, "target": "3"}, {**good, "target": 119}, {**good, "robots": robots[:3]},
           {**good, "robots": robots + [5]}, {**good, "robots": [robots[1]] + robots[1:]},
           {**good, "robots": [120] + robots[1:]}, {**good, "robots": [300] + robots[1:]},
           {**good, "robots": [None] + robots[1:]}, {**good, "robots": [10 ** 30] + robots[1:]},
           {**good, "robots": {"0": 1}}, {**good, "walls": walls[:-1]}, {**good, "walls": [16] + walls[1:]},
           {**good, "walls": one_sided}, {**good, "walls": open_edge}, {**good, "walls": [0] * 256},
           b"", b"{", b"\xff\xfe", b"[" * 5000, b'{"walls": NaN}']
    for body in bad:
        status, reply = send("POST", "/api/solve", body)
        assert status == 400 and reply["error"], (status, body)
    assert send("POST", "/api/solve", good, {"Content-Type": "text/plain"})[0] == 415
    assert send("POST", "/api/solve", good, {})[0] == 415
    json_type = {"Content-Type": "application/json"}
    assert send("POST", "/api/solve", b"", {**json_type, "Content-Length": "9999999"})[0] == 413
    assert send("POST", "/api/solve", b"", {**json_type, "Content-Length": "-5"})[0] == 411
    assert send("POST", "/api/solve", good)[0] == 200  # and it still works


def test_many_requests_at_once():
    boards = [{**new_board(), "mode": mode} for mode in ("look_ahead", "best_guess") * 4]
    with ThreadPoolExecutor(8) as threads:
        replies = list(threads.map(lambda b: send("POST", "/api/solve", b), boards))
    for board, (status, reply) in zip(boards, replies):
        walls, robots, target = unpack(board)
        assert status == 200
        assert (follow(walls, robots, reply["agent"]["route"])[0] == target) == (reply["agent"]["result"] == "solved")


def test_clear_messages_when_it_cannot_start():
    run = lambda *extra: subprocess.run(SERVER + list(extra), env=QUIET, capture_output=True, text=True, timeout=60)
    taken = run("--port", str(port))
    assert taken.returncode == 1 and f"port {port}" in taken.stderr and "Traceback" not in taken.stderr
    missing = run("--model", "nowhere.zip")
    assert missing.returncode == 1 and "nowhere.zip" in missing.stderr and "Traceback" not in missing.stderr


def test_listens_on_this_machine_only():
    """127.0.0.2 also reaches this machine, but only if the server listens on every address."""
    with socket.socket() as s:
        s.settimeout(5)
        assert s.connect_ex(("127.0.0.2", port)) != 0


if __name__ == "__main__":
    server = subprocess.Popen(SERVER + ["--port", "0"], env=QUIET, stdout=subprocess.PIPE, text=True)
    try:
        for line in server.stdout:
            if line.startswith("Open http"):
                port = int(line.split(":")[2].split()[0])
                break
        assert port, "the server did not start"
        names = sys.argv[1:] or [k for k in dict(globals()) if k.startswith("test_")]
        for name in names:
            globals()[name]()
            print("ok ", name, flush=True)
    finally:
        server.terminate()
        server.wait()
