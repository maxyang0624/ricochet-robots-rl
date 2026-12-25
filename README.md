# Ricochet Robots RL

**[Play it in your browser](https://claude.ai/artifact/FNXUYh61pyyPcDRaAq4Pgm)**, with nothing to install.

An agent that learns the sliding puzzle from the board game Ricochet Robots.
A robot slides until something stops it. The blue robot must stop exactly on the
target, in as few moves as possible. The agent can also move the other robots, and
use them as blockers.

Agents are trained with PPO (Stable-Baselines3) on random boards. They are scored on
boards they have never seen, next to random play and a perfect solver. A game ends
after 20 moves. There are three versions: one or two robots on a small 8x8 board, and
the full-size game.

## Full size: 16x16 with four robots

![Four-robot agent next to the perfect solver](docs/four_robots.gif)

Boards are random, but laid out like the real game: a closed block in the middle, two
short walls on each edge, and 17 corners where targets can be. The real game's "any
robot" target is left out.

Average of two training seeds, on unseen boards. Each cell is puzzles solved / solved in
the fewest possible moves. "Best guess" and "look ahead" are explained in the two-robot
section below.

| Puzzles | Random play | Best guess | Look ahead | Look ahead, after search training |
|---|---|---|---|---|
| Natural mix | 3.0% / 0.5% | 94.9% / 53.0% | 99.2% / 87.9% | **99.9% / 94.7%** |
| Another robot has to move | 0.1% / 0.0% | 92.0% / 38.0% | 98.2% / 80.5% | **99.9% / 91.4%** |
| 8 moves | 0.0% / 0.0% | 92.6% / 26.6% | 99.3% / 79.1% | **99.9% / 91.8%** |
| 10 moves | 0.0% / 0.0% | 84.3% / 16.7% | 97.2% / 52.1% | **99.9% / 76.3%** |
| 12 moves | 0.0% / 0.0% | 66.5% / 9.8% | 92.3% / 35.2% | **99.5% / 62.6%** |
| 14 moves | 0.0% / 0.0% | 40.8% / 4.8% | 79.2% / 19.5% | **96.3% / 46.1%** |

The mix is 10,000 puzzles per seed, the lengths 1,500 (14 moves: 406). "Natural mix" is
random positions that can be solved in 14 moves or fewer, which is 99.5% of them.

### Search training: learning from its own look-ahead

`train_search.py` uses the main idea behind AlphaZero. The trained agent looks ahead on
practice puzzles, then learns the best moves and the worth of each position from what the
search found. That makes the next search better, and so on. It is not full AlphaZero,
which uses a different kind of search (Monte Carlo tree search). The perfect solver only
picks puzzles of a wanted length; the agent never sees its answers.

To check that this is not just the effect of training longer, the same two agents also
got 30M more steps of plain PPO, which took at least as long:

| Looking ahead | Before | More plain training | Search training |
|---|---|---|---|
| Natural mix | 99.2% / 87.9% | 99.2% / 88.4% | 99.9% / 94.7% |
| 10 moves | 97.2% / 52.1% | 97.5% / 56.2% | 99.9% / 76.3% |
| 12 moves | 92.3% / 35.2% | 94.1% / 38.5% | 99.5% / 62.6% |
| 14 moves | 79.2% / 19.5% | 82.3% / 23.9% | 96.3% / 46.1% |

- Search training also turns and mirrors its boards and picks puzzle lengths a little
  differently, so this compares two recipes, not the search alone.
- It makes best-guess play worse: 87.6% of the natural mix solved, down from 94.9%. Use
  these agents with look-ahead.

### Targets anywhere

In the real game the target is always in one of the 17 corners, and the agents above only
practised that. With the target in a random cell they often failed. So both seeds got 50M more
positions of search training, with half of the targets in any cell. Before / after, keeping 64
lines, average of the two seeds:

| Puzzles | Solved | Solved in the fewest moves |
|---|---|---|
| Anywhere, natural mix | 66.0% / **100.0%** | 49.5% / **94.5%** |
| Anywhere, 8 moves | 71.3% / **100.0%** | 55.2% / **97.4%** |
| Anywhere, 12 moves | 38.3% / **100.0%** | 14.5% / **87.4%** |
| Anywhere, 14 moves | 24.4% / **99.0%** | 6.7% / **76.2%** |
| Anywhere, five robots | 63.1% / **100.0%** | 48.1% / **94.5%** |
| Anywhere, six robots | 62.6% / **99.9%** | 49.6% / **95.4%** |
| Corners, natural mix | 100.0% / 100.0% | 98.3% / 98.5% |
| Corners, 12 moves | 100.0% / 99.9% | 84.0% / 86.2% |
| Corners, 14 moves | 100.0% / 99.5% | 73.0% / 74.3% |

Unseen boards: 5,000 puzzles per seed in the four-robot mixes, 600 for each length and 2,000
with five or six robots, which the agents never practised with. Only puzzles that can be solved
in 14 moves or fewer count. With the target anywhere that is 90% of boards with four robots, 88%
with five and 80% with six; on the rest it is further away or cannot be reached.

`models/four_robots.zip` is the first of these two seeds. The other tables in this section are
for the agents before this step.

### A bigger network, or a wider search?

A network of 2.0M weights instead of 0.3M (`--channels 128 --blocks 8`), with the same two
training stages, plays much better when both keep 16 lines: 87.1% of 12-move puzzles in the
fewest moves, against 62.6%. But each position takes it longer. The small network can use
that time to keep more lines instead:

| Network | Lines kept | 12 moves | Time | 14 moves | Time |
|---|---|---|---|---|---|
| Small | 16 | 64.3% | 11 ms | 46.1% | 15 ms |
| Small | 64 | 84.9% | 32 ms | 71.7% | 41 ms |
| Small | 128 | 91.3% | 58 ms | 83.9% | 72 ms |
| Small | 256 | 95.3% | 89 ms | 89.3% | 117 ms |
| Big | 16 | 86.3% | 41 ms | 70.2% | 57 ms |
| Big | 32 | 92.3% | 64 ms | 78.3% | 93 ms |
| Big | 64 | 96.8% | 114 ms | 85.7% | 151 ms |

Shares are puzzles solved in the fewest moves. For the same time on a graphics card the two
are about equal at 12 moves, and the small one is ahead at 14. On a processor the big network
is 5.6 times slower per position, so there the small one should win clearly. Without
looking ahead the big one is better: its best guess solves 96.8% of the natural mix.

Small: average of two seeds. Big: one seed. 600 test puzzles of 12 moves and 406 of 14; time
per puzzle on an RTX 5090, with many puzzles at once.

Puzzles this long are rare, though. The fewest moves needed on 100,000 random boards:

| Moves | 1-3 | 4-5 | 6-7 | 8-9 | 10-11 | 12-13 | 14 | 15 or more |
|---|---|---|---|---|---|---|---|---|
| Share | 13.6% | 23.5% | 31.0% | 20.7% | 8.0% | 2.4% | 0.4% | 0.5% |

"15 or more" includes 33 boards with no solution within 31 moves. On the natural mix, 64
lines instead of 16 raise the share solved in the fewest moves from 94.8% to about 98%
(small network, both seeds; 5,000 puzzles with 16 lines, 2,000 with 64). The website keeps 64.

### A network that knows where slides end

The plain CNN used on the small board learned slowly here. The full-size agent uses a
network that is told where a slide from each cell would end, and judges each move from
the cell where the robot would land. It is also not tied to a board size. After the
same 6M training steps (one run each, validation boards, natural mix):

| Network | Best guess solves | Look ahead solves | Training time |
|---|---|---|---|
| Plain CNN | 14.8% | 48.4% | 12.1 minutes |
| Slide network | 79.4% | 93.8% | 10.1 minutes |

### Speed

Average milliseconds per puzzle, one puzzle at a time. The solver (`fast_solver.c`)
uses one core of an i9-13900K, the agent an RTX 5090.

| Puzzles | Perfect solver | Best guess | Look ahead |
|---|---|---|---|
| 8x8, two robots, natural mix | 0.05 | 6.8 | 4.4 |
| 8x8, two robots, 12 moves | 0.06 | 13.4 | 9.8 |
| 16x16, four robots, natural mix | 1.2 | 10.9 | 8.3 |
| 16x16, four robots, 12 moves | 17.2 | 22.1 | 19.0 |

The perfect solver is faster, but it slows down much more as the game grows. On
12-move puzzles the full-size game costs it nearly 300 times more, and the agent about
twice as much. Best guess is slower than looking ahead because it takes more moves, and
plays all 20 when it fails.

Playing 2,000 puzzles of 12 moves at once, best guess takes 0.14 ms per puzzle, the
solver 2.1 ms on 16 threads, and looking ahead 11.6 ms.

Training for 50M steps took 49 minutes on 8x8 with two robots and 72 minutes on 16x16
with four, with two runs sharing the GPU. The networks differ, so this is not a pure
comparison of board size.

The timings are for the agents before search training. The network has the same size after it.

### When does the agent beat our exact solver?

When routes are long, and sooner with more robots. The network was trained with four robots,
but it is not tied to that number, so it can play with five or six without more training.
Typical (median) milliseconds per puzzle, 64 lines, on 40 puzzles per cell (20 in the last one):

| Fewest moves | 4 robots: solver | agent | 5 robots: solver | agent | 6 robots: solver | agent |
|---|---|---|---|---|---|---|
| Random boards | 0.3 | 23 | 0.5 | 25 | 1.2 | 32 |
| 8 | 1.0 | 20 | 3.8 | 38 | 8.6 | 33 |
| 10 | 4.4 | 27 | 28 | 49 | 52 | **45** |
| 12 | 15 | 33 | 236 | **52** | 745 | **55** |
| 13 to 16 | 58 | **39** | 558 | **65** | 1,186 | **65** |

- **Faster exact solvers exist.** On the same processor core, on 30 four-robot puzzles of 12
  moves, [fogleman's](https://github.com/fogleman/Ricochet) took 11 ms on average and ours 16.
  On 30 five-robot ones, [Kevin Cox's](https://ricochetrobots.kevincox.ca) took 56 ms and ours
  172. So against the best solver we tried, the agent is only about level at 12 moves with five
  robots. We did not race the solvers with six.
- **The answers are not always the shortest.** With five and six robots, both training
  seeds solved at least 99.9% of 2,000 random boards, about 98% in the fewest moves. On the
  12-move puzzles above it was 75% to 82% (one seed).
- **Such puzzles are rare.** More robots make routes shorter, because there are more helpers:
  6.4 moves on average with four, 6.2 with five and 5.9 with six. On random boards the solver
  stays much faster.
- **It needs a graphics card.** On 4 processor threads the agent took 2.7 seconds on a typical
  board with six robots, so there the solver wins.
- **The network's judgement matters.** Ranking the lines by a simple rule instead (how many
  moves blue would need if it could stop anywhere), 64 lines solve 9% of the 12-move puzzles with
  six robots, and 1,024 lines 47%. The network solves all of them with 64.

Another user had 8 programs running during these timings.

## Play with it in a browser

![The website, after the agent answered](docs/website.png)

```bash
python web/server.py    # then open http://127.0.0.1:8000
```

This uses the trained four-robot agent in `models/four_robots.zip`, which practised with
targets in corners and anywhere. Choose another with `--model`.

Drag the robots and the star, play by hand, or ask the agent for a solution and compare it
with the shortest one. "Next round" works as in the real game: the robots stay where they
stopped, and the star moves to another corner. The page can only be opened on the machine it
runs on (or through `ssh -L`).

There is also a version that needs no server. The rules, the agent and the exact solver are
all inside one 0.9 MB file, which you can open directly or put on any web host:

```bash
python web/standalone/build.py    # writes web/standalone/ricochet.html
```

It gave the same answer as the real agent on 238 of 240 test puzzles, a third of them needing
11 moves or more, and about half with the star placed anywhere. Its weights are rounded to save space, which can explain a rare difference.

Both versions look ahead with 64 lines. In Firefox on an i9-13900K, 60 random boards took 0.6
seconds each typically and 2.1 at most with 8 background workers. With only one, 16 boards took
4.4 seconds typically and 15 at most, so expect a wait on a slow phone.

## Two robots

![Two-robot agent next to the perfect solver](docs/two_robots.gif)

The agent can play in two ways:

- **Best guess:** take the move it likes best, one at a time.
- **Look ahead:** imagine several lines of play, keep the 16 it rates best, and
  play the first one that reaches the target. This uses the game rules, but never
  the perfect solver.

Average of two training seeds, on unseen boards. Each cell is puzzles solved /
solved in the fewest possible moves:

| Puzzles | Random play | Best guess | Look ahead |
|---|---|---|---|
| Natural mix | 7.9% / 1.1% | 93.0% / 61.1% | 99.7% / 96.4% |
| **Grey robot has to move** | 1.4% / 0.0% | 90.0% / 49.4% | 99.6% / 94.8% |
| 8 moves | 0.1% / 0.0% | 90.4% / 39.6% | 99.9% / 93.6% |
| 10 moves | 0.0% / 0.0% | 79.4% / 27.9% | 99.2% / 86.2% |
| 12 moves | 0.0% / 0.0% | 59.1% / 20.7% | 96.1% / 76.3% |

"Natural mix" means random positions that can be solved in 12 moves or fewer.

### Why long puzzles were hard

After the first 50M training steps, the agent solved only 27.5% of 12-move puzzles.
About 95% of its failures were endless loops: it has no memory, so returning to an
earlier position means repeating the same moves. It was also unsure when far from
the target, and had never practised puzzles longer than 9 moves.

| 12-move puzzles solved | First 50M steps | 50M more, favouring long puzzles |
|---|---|---|
| Best guess | 27.5% | 59.1% |
| Never return to an earlier position | 39.9% | 67.5% |
| Look ahead, 4 lines | 71.4% | 84.0% |
| Look ahead, 16 lines | 93.7% | 96.1% |

Looking ahead with lines kept at random, instead of by the agent's judgement,
solves about 31%. A full search of a 12-move puzzle examines about 880 positions,
against about 350 when looking ahead.

## One robot

![One-robot agent next to the perfect solver](docs/one_robot.gif)

Average of three training seeds (20M steps):

| Puzzles | Random play solves | Agent solves | Agent finds a shortest solution |
|---|---|---|---|
| Natural mix | 38.0% | 93.5% | 84.4% |
| 3 moves | 34.8% | 96.0% | 85.5% |
| 5 moves | 12.6% | 83.2% | 60.9% |
| 7 moves | 3.0% | 63.2% | 42.6% |
| 10 moves | 0.1% | 42.8% | 28.7% |

These agents trained on only 100,000 boards and partly memorised the long puzzles:
on 8-move puzzles, one solved 98% on its training boards but 69% on unseen ones
(picking moves by chance). The two-robot agents use 1,000,000 boards.

The two tables are not directly comparable, because the targets are chosen
differently: with two robots, the target can be any cell.

## Setup

Python 3.11, an NVIDIA GPU, and gcc (the exact solver is compiled on first use):

```bash
pip install -r requirements.txt
```

## Use

```bash
python tests/test_game.py                        # check the rules, solvers and environment
python tests/test_web.py                         # check the website
python tests/test_standalone.py                  # check the version without a server (needs Firefox and clang)
python train.py --name one                       # one robot; results go to runs/one
python train.py --name two --robots 2 --boards 1000000 --steps 50e6 \
    --channels 128 --blocks 6 --pass-rate 0.8    # two robots, about 50 minutes
python train.py --name two_long --robots 2 --boards 1000000 --steps 50e6 --lr 3e-4 \
    --resume runs/two/best.zip --start-level 12 --favour-long    # then practise long puzzles
python -m ricochet.evaluate runs/two_long/best   # score on unseen boards
python render.py runs/two_long/best.zip --look-ahead 16    # animate agent vs perfect solver

# Full size, 72 minutes with two runs side by side
python train.py --name four --size 16 --robots 4 --network slide --boards 600000 \
    --steps 50e6 --pass-rate 0.7 --favour-long
python train_search.py --name four_search --resume runs/four/best.zip    # then learn from look-ahead
python train_search.py --name four_anywhere --resume runs/four_search/final.zip --anywhere 0.5    # with targets in any cell too
python -m ricochet.evaluate runs/four_anywhere/final --count 2000    # add --anywhere 1 for targets in any cell
python -m ricochet.timing runs/four/best         # solver against agent, on an idle machine
```

## Files

| File | What it does |
|---|---|
| `ricochet/game.py` | Rules: random walls and sliding |
| `ricochet/solver.py` | Simple solver, used to check the fast ones |
| `ricochet/fast_solver.c`, `.py` | Fast exact solver for up to eight robots |
| `ricochet/solver2.py` | Grades every two-robot position on the GPU |
| `ricochet/puzzles.py` | Makes puzzles and sorts them by difficulty |
| `ricochet/env.py` | The RL environment, with puzzles that get harder as the agent improves |
| `ricochet/model.py` | The two neural networks |
| `ricochet/search.py` | Looking ahead with a trained agent |
| `ricochet/gpu_search.py` | Looking ahead on thousands of puzzles at once, for search training |
| `web/server.py`, `web/index.html` | The website |
| `models/four_robots.zip` | The trained four-robot agent |
| `web/standalone/` | Builds the version of the website that needs no server |
| `ricochet/evaluate.py` | Scores an agent |
| `ricochet/timing.py` | Times the agent against the solver |

## License

MIT, see [LICENSE](LICENSE).
