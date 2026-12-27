<p align="center">
  <img src="docs/images/banner.svg" alt="Chkobba and Monte Carlo: playing cards without seeing the opponent's" width="100%">
</p>

<p align="center">
  <a href="#progress">Progress</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#rules-used">Rules</a> ·
  <a href="#the-agents">Agents</a> ·
  <a href="#the-mcts-search">MCTS</a> ·
  <a href="#reinforcement-learning">Learning</a> ·
  <a href="#how-the-engine-works">Engine</a> ·
  <a href="#tests">Tests</a>
</p>

This project builds an agent that plays **Chkobba**, the Tunisian card game, with Monte Carlo Tree Search (MCTS). It asks one question:

> **What does hidden information cost?** In other words, how much better does an agent that sees all the cards play than an agent that has to guess them?

*University project, December 2026.*

## The idea

In Chkobba, you see neither the opponent's hand nor the order of the deck. So the agent imagines several possible deals, simulates the rest of the round in each one, then plays the move that stands out the most.

<p align="center">
  <img src="docs/images/determinization.svg" alt="The agent sees its hand and the table, imagines several opponent hands, runs simulations in each world, then plays the most explored move" width="100%">
</p>

This is what `ISMCTSAgent` does. By default, it splits 1,000 simulations between 10 worlds.

## Progress

The engine, all the agents and the experiments are finished. The results are analysed in the three [notebooks](notebooks). It is not possible to play against the AI yet.

| Step | Content | Status |
|---|---|---|
| M0 | Installation and tests | ✅ Done |
| M1 | Cards, deal and legal moves | ✅ Done |
| M2 | Full round and scoring | ✅ Done |
| M3 | Hidden information | ✅ Done |
| M4 | Random and greedy agents | ✅ Done |
| M5 | Omniscient MCTS | ✅ Done |
| M6 | MCTS with hidden information (ISMCTS) | ✅ Done |
| M6b | Variant with reinforcement learning | ✅ Done |
| M7 | Experiments and figures | ✅ Done |
| M8 | Streamlit app to play against the AI | To do |
| M9 | Report and defence | To do |

## Installation

Python 3.11 or later is required.

```bash
git clone https://github.com/ranimmhiri/monte-carlos.git
cd monte-carlos
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux and macOS
pip install -r requirements.txt
```

The engine and the agents only use the standard library. The dependencies are for the tests (`pytest`), the notebooks (`jupyter`, `pandas`, `matplotlib`) and the future app (`streamlit`).

## Rules used

The game has 40 cards. Cards 1 to 7 keep their value; the queen is worth 8, the jack 9 and the king 10.

**Course of play.** Each player receives 3 cards and 4 are placed on the table. When both hands are empty, 3 more cards are dealt to each player. A round lasts 36 moves.

**Playing a card.** The first case that applies decides:

1. A card of equal value is on the table: capture one of them.
2. Otherwise, some table cards add up to the value played: capture one of these combinations.
3. Otherwise, place the card on the table.

Here, the king has two possible captures. A 5, on the other hand, could only take the 5.

<p align="center">
  <img src="docs/images/captures.svg" alt="Table: 2, 3, 5 and 7. The king is worth 10: it takes 3 and 7, or 2, 3 and 5" width="85%">
</p>

**End of a round.** The remaining cards go to the last player who captured, then the points are counted:

| Point | Condition |
|---|---|
| Cards | More than 20 cards won |
| Diamonds | More than 5 diamonds |
| Haya | Having the 7 of diamonds |
| Bermila | Most 7s; if tied, most 6s |
| Chkobba | Emptying the table with a capture, except on the last move (1 point each time) |

In case of a full tie, nobody scores the point.

**Match.** Rounds follow one another, alternating the first player, until a player has at least 11 points and is in the lead.

Capturing is mandatory by default; `Rules(forced_capture=False)` also allows placing a card that could capture.

## The agents

| Agent | Strategy | Sees the hidden cards |
|---|---|---|
| `RandomAgent` | Plays a random legal move | No |
| `GreedyAgent` | Takes the best immediate gain: chkobba, then haya, then diamonds, then number of cards | No |
| `ISMCTSAgent` | Simulates what follows in several possible worlds | No |
| `LearnedISMCTS` | Like `ISMCTSAgent`, with short simulations and a learned estimate | No |
| `OmniscientMCTS` | Simulates what follows while seeing all the cards, deck order included | Yes |

First results, over 200 rounds with alternating first player:

| Match | Won | Drawn | Lost |
|---|---|---|---|
| Greedy against random | 136 | 23 | 41 |
| ISMCTS (200 simulations per move) against random | 147 | 25 | 28 |
| ISMCTS with learning (200 simulations per move) against random | 164 | 14 | 22 |
| Omniscient MCTS (500 simulations per move) against greedy | 174 | 10 | 16 |

These matches check that each agent plays better than a simple opponent. They are not enough to rank the agents, because the opponents and the numbers of simulations differ. Notebooks [02_mcts](notebooks/02_mcts.ipynb) and [03_learning](notebooks/03_learning.ipynb) make these comparisons.

To replay the first match:

```python
from agents import GreedyAgent, RandomAgent, play_round

results = [
    play_round(GreedyAgent(), RandomAgent(), seed, first_player=seed % 2).reward(0)
    for seed in range(200)
]
print("Won:  ", results.count(1.0))
print("Drawn:", results.count(0.5))
print("Lost: ", results.count(0.0))
```

The seeds are fixed, so this program always gives the same numbers. The three other matches are replayed by `python -m pytest -m slow -s`, which prints their results.

## The MCTS search

Before each move, the agent repeats four steps, implemented in [`mcts.py`](mcts.py):

1. **Selection.** Go down the tree of moves already explored, following the most promising one.
2. **Expansion.** Add to the tree a move that has never been tried.
3. **Simulation.** Play at random until the end of the round.
4. **Backpropagation.** Add the result (1 won, 0.5 drawn, 0 lost) to each move on the path, from the point of view of the player who made it.

It then plays the most visited move. Selection follows the UCT formula, which balances the moves that succeed and those that have been tried little:

$$\frac{Q}{N} + c \sqrt{\frac{\ln N_{parent}}{N}}$$

`Q` is the sum of the results of the move, `N` its number of visits and `c` the weight of exploration (1.41 by default).

When cards are hidden, the search runs separately in each imagined world. The visits of each move are then added up over all the trees.

## Reinforcement learning

`LearnedISMCTS` does not simulate the round to the end: it plays 4 random moves, then asks a value function `V` who is winning.

- **The model.** `V` is a logistic function of 16 numbers: 8 differences between the players (cards, diamonds, 7s, 6s, haya, chkobbas, last player to capture, player to move), and the same ones multiplied by the progress of the round. It only uses public information.
- **The training.** The agent plays 20,000 rounds against itself. After each move, the TD(0) method moves `V` towards the value of the next position, or towards the real result at the end of the round.
- **The accuracy.** Over 300 random rounds never seen before, the mean squared error is 0.152, against 0.216 when always answering 0.5.

The learned weights are in [`models/value.json`](models/value.json). To redo the training, in less than a minute:

```bash
python train.py
```

## How the engine works

All the rules are in [`game.py`](game.py).

| Element | Role |
|---|---|
| `Card`, `Move`, `Rules` | Basic data, immutable |
| `ChkobbaState` | Full state of a round: legal moves, play, scoring, copy |
| `Obs` | What a player knows, with only the number of hidden cards |
| `determinize()` | Samples a full state compatible with an observation |

In the code, the suits are written `D` (diamonds), `C` (hearts), `P` (spades) and `T` (clubs), after their French names.

Three principles guide the project:

- **No cheating.** The agents receive an observation, never the real state. Only the omniscient agent sees all the cards, because that is its role in the comparison.
- **Reproducible games.** The same seed gives the same round again, even in another Python process.
- **A single source for the rules.** The agents and the experiments rely on `game.py`, and so will the app.

## Tests

```bash
python -m pytest             # fast tests
python -m pytest -m slow     # playing strength: about 3 minutes on 8 cores
```

The 163 fast tests check in particular:

- each capture rule and each scoring point, ties included;
- 2,000 random rounds, with and without mandatory capture: 36 moves each and 40 unique cards after every move;
- the absence of leaks: changing the hidden cards changes neither the observation nor the sampling;
- the fairness of the sampling, per card and per combination of 3 cards;
- the priorities of the greedy agent;
- MCTS and ISMCTS against an exhaustive search: over 16 round endings, they always choose an optimal move;
- the value function: symmetry between the players, reproducible training and accuracy on rounds never seen;
- the experiments: Wilson intervals, separate seeds and consistent CSV rows;
- reproducibility between two processes.

## Repository layout

```
game.py                    rules, state, scoring, hidden information
mcts.py                    Monte Carlo Tree Search (UCT)
value.py                   learned value function
train.py                   self-play training
agents.py                  agents, rounds and matches
experiments.py             experiments, played in parallel and saved as CSV
notebooks/                 analysis of the results (three notebooks)
tests/test_game.py         tests of the engine
tests/test_agents.py       tests of the baseline agents
tests/test_mcts.py         tests of MCTS and of the agents that use it
tests/test_value.py        tests of the value function and its training
tests/test_experiments.py  tests of the experiment runner
tests/test_smoke.py        installation check
models/                    learned weights
results/                   raw results (CSV)
docs/images/               illustrations of this README
pytest.ini                 test configuration
requirements.txt           dependencies
```
