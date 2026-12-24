# Ricochet Robots RL

An agent that learns the sliding puzzle from the board game Ricochet Robots.
A robot slides until something stops it. The blue robot must stop exactly on the
target, in as few moves as possible. In the two-robot version the agent can also
move a grey robot, and use it as a blocker.

Agents are trained with PPO (Stable-Baselines3) and a small CNN on random 8x8
boards. They are scored on boards they have never seen, next to random play and a
perfect solver. A game ends after 20 moves.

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

Python 3.11 and an NVIDIA GPU:

```bash
pip install -r requirements.txt
```

## Use

```bash
python tests/test_game.py                        # check the rules, solvers and environment
python train.py --name one                       # one robot; results go to runs/one
python train.py --name two --robots 2 --boards 1000000 --steps 50e6 \
    --channels 128 --blocks 6 --pass-rate 0.8    # two robots, about 50 minutes
python train.py --name two_long --robots 2 --boards 1000000 --steps 50e6 --lr 3e-4 \
    --resume runs/two/best.zip --start-level 12 --favour-long    # then practise long puzzles
python -m ricochet.evaluate runs/two_long/best   # score on unseen boards
python render.py runs/two_long/best.zip --look-ahead 16    # animate agent vs perfect solver
```

## Files

| File | What it does |
|---|---|
| `ricochet/game.py` | Rules: random walls and sliding |
| `ricochet/solver.py` | Finds the shortest solution |
| `ricochet/solver2.py` | Grades every two-robot position on the GPU |
| `ricochet/puzzles.py` | Makes puzzles and sorts them by difficulty |
| `ricochet/env.py` | The RL environment, with puzzles that get harder as the agent improves |
| `ricochet/model.py` | The neural network |
| `ricochet/search.py` | Looking ahead with a trained agent |
| `ricochet/evaluate.py` | Scores an agent |
