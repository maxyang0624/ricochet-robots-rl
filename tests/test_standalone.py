"""Checks the page that needs no server: does it play by the same rules, and answer like the
real agent?  Needs Firefox, clang and a trained agent.  Run: python tests/test_standalone.py"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "web"), str(ROOT / "web/standalone")]
from build import build
from ricochet.fast_solver import solve_many
from ricochet.game import make_game_boards
from server import BITS, Agent, landings, read_robots, read_target, read_walls

MODEL = ROOT / "models/four_robots.zip"
JOB = """
<script>
(async () => {
  const post = (url, data) => new Promise(done => {
    const r = new XMLHttpRequest(); r.onload = () => done(JSON.parse(r.response)); r.open("POST", url); r.send(JSON.stringify(data));
  });
  const ask = async (url, data) => (await fetch(url, data && {body: JSON.stringify(data)})).json();
  const {puzzles, boards} = await post("/puzzles"), out = {answers: [], landings: [], boards: []};
  for (const p of puzzles) { out.answers.push(await ask("/api/solve", p)); out.landings.push((await ask("/api/landings", p)).landings); }
  for (let i = 0; i < boards; i++) out.boards.push(await ask("/api/board"));
  await post("/result", out);
})();
</script>"""


def make_puzzles(rng, easy, hard):
    """Random puzzles, then ones that need 11 moves or more. Every other star is in a corner, the rest anywhere."""
    walls, corners = make_game_boards(rng, 5000)
    free = [c for c in range(256) if c not in (119, 120, 135, 136)]
    target = np.where(np.arange(5000) % 2, rng.choice(free, 5000), corners[:, 0])
    robots = np.array([rng.choice([c for c in free if c != t], 4, replace=False) for t in target])
    length = solve_many(walls, np.arange(5000), robots, target, 16, threads=4)[0]
    chosen = [*range(easy), *np.flatnonzero(length[easy:] >= 11)[:hard] + easy]
    return [{"walls": (walls[i] @ BITS).tolist(), "robots": robots[i].tolist(), "target": int(target[i]),
             "mode": "best_guess" if k % 4 == 3 else "look_ahead"} for k, i in enumerate(chosen)]


def run_in_browser(page, job):
    """Open the page in Firefox, let it answer the job, and return what it sends back."""
    result, finished = {}, threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(page.replace("</body>", JOB + "</body>").encode(), "text/html; charset=utf-8")

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"] or 0))
            self.reply(json.dumps(job).encode(), "application/json")
            if self.path == "/result":
                result.update(json.loads(data))
                finished.set()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        browser = subprocess.Popen(["firefox", "--headless", "--no-remote", "--profile", profile, f"http://127.0.0.1:{server.server_port}/"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            assert finished.wait(600), "the browser did not finish"
        finally:
            browser.terminate()
            browser.wait()
            server.shutdown()
    return result


def real_answers(puzzles):
    agent = Agent(str(MODEL), "cpu")
    return [agent.solve(read_walls(p), read_robots(p), p["target"], p["mode"]) for p in puzzles]


def check_answers(puzzles, answers, real):
    same = 0
    for p, got, want in zip(puzzles, answers, real):
        assert "error" not in got, got
        assert got["solver"]["moves"] == want["solver"]["moves"] and got["solver"]["result"] == want["solver"]["result"]
        assert len(got["solver"]["route"]) == (got["solver"]["moves"] or 0)
        for who in ("agent", "solver"):
            at = np.array(p["robots"])
            for s in got[who]["route"]:  # every step must follow the real rules
                assert landings(read_walls(p), at)[s["robot"], s["direction"]] == s["to"]
                at[s["robot"]] = s["to"]
            assert (at[0] == p["target"]) == (got[who]["result"] == "solved")
        same += got["agent"]["route"] == want["agent"]["route"] and got["agent"]["result"] == want["agent"]["result"]
    print(f"     same answer as the real agent on {same} of {len(puzzles)} puzzles")
    assert same >= .97 * len(puzzles)  # the page stores rounded weights, so a near tie can go the other way


def check_boards(boards):
    for b in boards:  # the server's own checks raise an error if something is wrong
        walls, robots = read_walls(b), read_robots(b)
        assert len(set(b["corners"])) == 17 and read_target(b) in b["corners"] and b["target"] not in robots
        inner = [c for c in b["corners"] if walls[c, :2].sum() == 1 and walls[c, 2:].sum() == 1]
        assert len(inner) == 17
    # Two sides for each corner, one for each of the 8 edge walls, 8 around the middle and 64 around the board.
    real = make_game_boards(np.random.default_rng(0), 500)[0].sum((1, 2)).mean()
    page = np.mean([read_walls(b).sum() for b in boards])
    assert abs(real - page) < .5, (real, page)
    assert len({tuple(b["walls"]) for b in boards}) == len(boards)


if __name__ == "__main__":
    puzzles = make_puzzles(np.random.default_rng(), 80, 40)
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "page.html"
        build(MODEL, out)
        page = out.read_text()
    assert "https://" not in page and " src=" not in page  # nothing is loaded from elsewhere
    with ThreadPoolExecutor() as both:  # the real agent works on the same puzzles meanwhile
        real = both.submit(real_answers, puzzles)
        got = run_in_browser(page, {"puzzles": puzzles, "boards": 500})
        real = real.result()
    for p, ends in zip(puzzles, got["landings"]):
        assert ends == landings(read_walls(p), np.array(p["robots"])).tolist()
    print("ok   landings")
    check_boards(got["boards"])
    print("ok   new boards")
    ms = [a["agent"]["ms"] for a, p in zip(got["answers"], puzzles) if "agent" in a and p["mode"] == "look_ahead"]
    print(f"     look-ahead took {np.median(ms):.0f} ms on a typical puzzle, {max(ms):.0f} ms at most")
    check_answers(puzzles, got["answers"], real)
    print("ok   answers")
