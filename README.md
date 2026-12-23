# Ricochet Robots RL

An agent that learns the puzzle at the heart of the board game Ricochet Robots.
A robot slides until something stops it, and must stop exactly on the target in
as few moves as possible.

This first version uses an 8x8 board with one robot. The agent is trained with
PPO (Stable-Baselines3) and a small CNN, on random boards. It is scored on boards
it has never seen, next to random play and a perfect solver.

## Setup

Python 3.11 and an NVIDIA GPU:

```bash
pip install -r requirements.txt
```

## Use

```bash
python tests/test_game.py                     # check the game rules and solver
python train.py --name first                  # train; results go to runs/first
python -m ricochet.evaluate runs/first/best   # score on unseen boards
python render.py runs/first/best.zip          # animate agent vs perfect solver
```

## Files

| File | What it does |
|---|---|
| `ricochet/game.py` | Rules: random walls and sliding |
| `ricochet/solver.py` | Finds the shortest solution |
| `ricochet/puzzles.py` | Makes puzzles and grades their difficulty |
| `ricochet/env.py` | The RL environment, with puzzles that get harder as the agent improves |
| `ricochet/model.py` | The neural network |
| `ricochet/evaluate.py` | Scores an agent |
