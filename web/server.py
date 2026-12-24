"""A web page to play Ricochet Robots and ask the trained agent for a solution.

Run from the project root: python web/server.py
It listens on this machine only (127.0.0.1). The page keeps the board and sends it with
every request, so the server remembers nothing between requests.
"""
import argparse
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ricochet.env import MAX_MOVES, make_obs
from ricochet.fast_solver import TOO_LONG, solve_many
from ricochet.game import OPPOSITE, deltas, make_game_boards, slide
from ricochet.search import play_look_ahead

PAGE = Path(__file__).with_name("index.html")
N, CELLS, ROBOTS, LINES = 16, 256, 4, 16
MIDDLE = {119, 120, 135, 136}
MAX_BODY = 8192
BUSY_SECONDS = 15  # how long a request waits for its turn with the model
BITS = 1 << np.arange(4)  # the page sends each cell's walls as one number, bit d for direction d
THREADS = 4


class BadRequest(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# --- Checking what the page sends ---

def whole_numbers(data, key, count, limit):
    values = data.get(key)
    if type(values) is not list or len(values) != count or any(type(v) is not int or not 0 <= v < limit for v in values):
        raise BadRequest(f"'{key}' must be a list of {count} whole numbers from 0 to {limit - 1}")
    return values


def read_walls(data):
    walls = (np.array(whole_numbers(data, "walls", CELLS, 16))[:, None] & BITS) > 0
    row, col = np.divmod(np.arange(CELLS), N)
    edge = np.stack([row == 0, row == N - 1, col == 0, col == N - 1], 1)
    if not walls[edge].all():
        raise BadRequest("'walls' must close every edge of the board")
    cell, direction = np.nonzero(walls & ~edge)
    if not walls[cell + deltas(N)[direction], OPPOSITE[direction]].all():
        raise BadRequest("'walls' must have both sides of every wall")
    for cell in MIDDLE:
        for d in range(4):
            if cell + deltas(N)[d] not in MIDDLE and not walls[cell, d]:
                raise BadRequest("'walls' must close the middle block")
    return walls


def read_robots(data):
    robots = whole_numbers(data, "robots", ROBOTS, CELLS)
    if len(set(robots)) < ROBOTS:
        raise BadRequest("two robots are on the same cell")
    if MIDDLE & set(robots):
        raise BadRequest("robots cannot be in the closed middle")
    return np.array(robots)


def read_target(data):
    target = data.get("target")
    if type(target) is not int or not 0 <= target < CELLS or target in MIDDLE:
        raise BadRequest("'target' must be a cell outside the closed middle")
    return target  # a blocker may stand on it, because that can happen in play


# --- The game ---

def new_board():
    rng = np.random.default_rng()
    walls, corners = make_game_boards(rng, 1)
    target = rng.choice(corners[0])
    free = [c for c in range(CELLS) if c not in MIDDLE and c != target]
    return {"walls": (walls[0] @ BITS).tolist(), "corners": corners[0].tolist(),
            "robots": rng.choice(free, ROBOTS, replace=False).tolist(), "target": int(target)}


def landings(walls, robots):
    """Where each robot would stop: [robot][direction]."""
    robot, direction = np.divmod(np.arange(4 * ROBOTS), 4)
    count = len(robot)
    return slide(np.tile(walls, (count, 1, 1)), np.tile(robots, (count, 1)), robot, direction, N).reshape(ROBOTS, 4)


def replay(walls, robots, actions):
    """Play the actions by the game's own rules. Returns the steps and the final robots."""
    robots, steps = robots.copy(), []
    for action in actions:
        robot, direction = divmod(int(action), 4)
        robots[robot] = slide(walls[None], robots[None], np.array([robot]), np.array([direction]), N)[0]
        steps.append({"robot": robot, "direction": direction, "to": int(robots[robot])})
    return steps, robots


class Agent:
    def __init__(self, path, device):
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(THREADS)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = PPO.load(path, device=device)
        self.device = device
        if self.model.observation_space.shape != (5 + ROBOTS, N, N):
            raise ValueError("this page needs an agent trained on 16x16 boards with four robots")
        self.lock = threading.Lock()

    def look_ahead(self, walls, robots, target):
        pool = SimpleNamespace(n=N, walls=walls[None])
        route = play_look_ahead(self.model, pool, np.array([0]), robots[None], np.array([target]), LINES)[2][0]
        return ([], "not_found") if route is None else (route, "solved")

    def best_guess(self, walls, robots, target):
        robots, route, seen = robots.copy(), [], {tuple(robots)}
        while len(route) < MAX_MOVES:
            obs = make_obs(walls[None], robots[None], np.array([target]), N)
            route.append(int(self.model.predict(obs, deterministic=True)[0][0]))
            robots = replay(walls, robots, route[-1:])[1]
            if robots[0] == target:
                return route, "solved"
            if tuple(robots) in seen:  # it has no memory, so it would now repeat itself
                return route, "loop"
            seen.add(tuple(robots))
        return route, "move_limit"

    def solve(self, walls, robots, target, mode):
        if robots[0] == target:
            return {"already_solved": True}
        if not self.lock.acquire(timeout=BUSY_SECONDS):
            raise BadRequest("The agent is busy with another board. Try again in a moment.", 503)
        try:
            start = time.perf_counter()
            route, result = getattr(self, mode)(walls, robots, target)
            agent_time = time.perf_counter() - start
            start = time.perf_counter()
            length, _, path = solve_many(walls[None], [0], robots[None], [target], N, max_moves=MAX_MOVES, threads=THREADS)
            solver_time = time.perf_counter() - start
        finally:
            self.lock.release()

        steps, final = replay(walls, robots, route)
        length = int(length[0])
        assert (final[0] == target) == (result == "solved"), "the agent's route does not replay"
        shortest, final = replay(walls, robots, path[0, :max(length, 0)])
        assert length < 0 or final[0] == target, "the solver's route does not replay"
        return {"already_solved": False, "max_moves": MAX_MOVES,
                "agent": {"result": result, "route": steps, "ms": agent_time * 1000},
                "solver": {"result": "solved" if length >= 0 else "too_long" if length == TOO_LONG else "gave_up",
                           "moves": length if length >= 0 else None, "route": shortest, "ms": solver_time * 1000}}


# --- The web server ---

class Handler(BaseHTTPRequestHandler):
    agent = None  # set in main
    timeout = 20  # seconds; drops connections that send nothing

    def send(self, status, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise BadRequest("send JSON", 415)
        size = self.headers.get("Content-Length", "")
        if not (size.isascii() and size.isdigit()):
            raise BadRequest("Content-Length is missing", 411)
        if int(size) > MAX_BODY:
            raise BadRequest(f"the request is over {MAX_BODY} bytes", 413)
        try:
            data = json.loads(self.rfile.read(int(size)))
        except (ValueError, RecursionError):
            raise BadRequest("the request is not valid JSON") from None
        if type(data) is not dict:
            raise BadRequest("the request must be a JSON object")
        return data

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/":
            self.send(200, PAGE.read_bytes(), "text/html")
        elif path == "/api/board":
            self.send(200, new_board())
        else:
            self.send(404, {"error": "there is nothing at this address"})

    def do_POST(self):
        try:
            if self.path not in ("/api/landings", "/api/solve"):
                raise BadRequest("there is nothing at this address", 404)
            data = self.read_json()
            walls, robots = read_walls(data), read_robots(data)
            if self.path == "/api/landings":
                return self.send(200, {"landings": landings(walls, robots).tolist()})
            target, mode = read_target(data), data.get("mode")
            if mode not in ("look_ahead", "best_guess"):
                raise BadRequest("'mode' must be look_ahead or best_guess")
            self.send(200, self.agent.solve(walls, robots, target, mode))
        except BadRequest as error:
            self.send(error.status, {"error": str(error)})
        except (ConnectionError, TimeoutError):
            pass  # the page went away
        except Exception as error:
            self.log_error("%r", error)
            self.send(500, {"error": "something went wrong on the server; its terminal shows the details"})

    def log_request(self, code="-", size="-"):
        pass  # only errors are worth printing


def main():
    p = argparse.ArgumentParser(description="Play Ricochet Robots with the trained agent in a browser.")
    p.add_argument("--model", default=str(ROOT / "runs/az_seed0/final.zip"))
    p.add_argument("--port", type=int, default=8000, help="0 picks a free port")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()
    if not Path(args.model).is_file():
        sys.exit(f"No trained agent at {args.model}. Choose one with --model.")
    try:  # before loading the model, so that a taken port is reported at once
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except (OSError, OverflowError) as error:
        sys.exit(f"Cannot use port {args.port} ({error}). Choose another with --port, for example --port {args.port % 60000 + 1}.")
    print("Loading the agent...", flush=True)
    try:
        Handler.agent = Agent(args.model, args.device)
    except Exception as error:
        sys.exit(f"Could not load {args.model}: {error}")
    board = new_board()  # one practice run, so the first real answer is not slow
    walls = (np.array(board["walls"])[:, None] & BITS) > 0
    Handler.agent.solve(walls, np.array(board["robots"]), board["target"], "look_ahead")
    port = server.server_port
    print(f"Open http://127.0.0.1:{port} (agent on {Handler.agent.device}, Ctrl+C stops it)")
    print(f"From another computer, first run: ssh -L {port}:127.0.0.1:{port} {socket.gethostname()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")


if __name__ == "__main__":
    main()
