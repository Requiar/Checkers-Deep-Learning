# Checkers Deep Learning

Neural-network checkers bots that play with **minimax search** and judge positions with a **two-headed value network** (one head predicts P(Red wins), the other P(White wins)), trained by self-play. The whole app also runs in the browser: the game engine is ported to JavaScript and the trained networks run through ONNX Runtime Web, so it can be hosted as a static site on GitHub Pages.

**Play it:** https://requiar.github.io/Checkers-Deep-Learning/ (GitHub Pages)

## How the bots work

**Playing.** On its turn a bot runs minimax with alpha-beta pruning 3 moves deep (deepening one move at a time, with a 3-second cap). At the end of each line it asks its network for P(Red wins) and P(White wins) and scores the position as (P(Red) − P(White)) × 20. If a line ends in the middle of a capture sequence, a quiescence search plays the forced captures out first. Each legal move gets a minimax score, and the move is sampled with a softmax over those scores. The *temperature* slider controls how random that choice is (0 = always the best move). The app also offers a plain *Minimax (Piece Count)* bot, the same search with the hand-written evaluation and no network, to play against for comparison.

**Network.** Input: the board as 5 planes of 8×8 (red men, white men, red kings, white kings, side to move). A 3×3 conv, then a stack of residual blocks, then two heads (FC 128 → dropout → FC 1 → sigmoid).

| Bot | Residual blocks | Channels | Dropout | Parameters |
|---|---|---|---|---|
| V1 Baseline | 4 | 64 | 0.0 | ~1.3M |
| V2 Deep | 6 | 96 | 0.1 | ~2.6M |
| V3 Fast | 2 | 32 | 0.0 | ~0.6M |
| V4 Dropout | 4 | 64 | 0.3 | ~1.3M |

**Training** (`backend/train.py`):
1. *Warm start:* 5,000 games of piece-count minimax (depth 3) playing itself, with random opening moves for variety.
2. *Self-play:* 6 rounds. In each round the current network is the minimax evaluator, plays 1,500 new games against itself, and is retrained on a replay buffer of the most recent games.
3. *Final bots:* all four architectures are trained on the final buffer (~1.26M positions, including colour-flipped copies).

Loss: binary cross-entropy on each head, summed. Each position's target blends the game result 50/50 with a material prior (tanh of the piece-count lead). Training on game results alone made the network memorise its training games: on new games it predicted results worse than plain piece count. With the blended targets it predicts new games better than piece count, and validation loss tracks training loss.

The game has a draw rule: 40 moves by each side with no capture and no man moved.

## Results

Each bot searches at depth 3 with its network as the evaluator. 20 games per matchup, colours alternating, first two moves random. Shown as wins-draws-losses (score, counting a draw as half).

| Bot (depth 3) | Random | Minimax d2 | Minimax d3 | Minimax d4 |
|---|---|---|---|---|
| V1 Baseline | 20-0-0 (100%) | 15-4-1 (85%) | 6-10-4 (55%) | 5-5-10 (38%) |
| V2 Deep | 20-0-0 (100%) | 11-9-0 (78%) | 4-10-6 (45%) | 4-5-11 (32%) |
| V3 Fast | 20-0-0 (100%) | 10-9-1 (72%) | 9-8-3 (65%) | 3-11-6 (42%) |
| **V4 Dropout** | 20-0-0 (100%) | 15-4-1 (85%) | **12-6-2 (75%)** | **5-12-3 (55%)** |
| Piece-count minimax d3 (reference) | 20-0-0 (100%) | 9-6-5 (60%) | 9-6-5 (60%) | 2-4-14 (20%) |

"Minimax dN" is the same search using a hand-written piece-count evaluation instead of a network, looking N moves ahead. Every network bot beats random every time. V4 Dropout, the most heavily regularised, is the strongest: it scores 75% against piece-count minimax at the same depth and 55% against one that searches a move deeper. The biggest model, V2 Deep, is the weakest: averaged over the three minimax opponents it scores 52%, against 59-60% for V1 and V3 and 72% for V4.

The main lesson is that **validation loss was a poor predictor of playing strength**:

| Bot | Final val loss | Avg. score vs minimax d2-d4 |
|---|---|---|
| V1 Baseline | 0.8953 | 59% |
| V2 Deep | **0.8900** (lowest) | 52% (lowest) |
| V3 Fast | 0.9035 | 60% |
| V4 Dropout | 0.8993 | **72%** |

V2 predicted held-out positions best yet played worst, so its weakness is not classic overfitting. The loss measures how well a net predicts outcomes and material on positions like the training ones; playing strength depends on ranking moves correctly in the positions the search steers into, including unusual ones the search seeks out because the net overrates them. The heavily regularised V4 seems to make fewer of those errors. With ~14,000 training games, a larger net does not help. With 20 games per matchup, differences under about 15 points in a single column are within noise; the averages over 60 games are steadier.

Before the training fixes (outcome-only targets, no quiescence), V1 scored 85% against random (losing 2 games) and 8% against piece-count minimax d3.

## Running it

**Browser only (no Python):**
```bash
cd frontend && python3 -m http.server 8080
```
Then open http://localhost:8080. To use the Python backend instead, open `http://localhost:8080/?backend=http://localhost:8000`.

**Python backend:**
```bash
python3 -m venv venv && venv/bin/pip install -r backend/requirements.txt
venv/bin/uvicorn backend.app:app --port 8000
```
or `docker-compose up --build`.

**Train, benchmark, export:**
```bash
venv/bin/python -m backend.train            # full run (hours on a laptop); --quick for a smoke test
venv/bin/python -m backend.benchmark --games 20 --bot-depth 3
venv/bin/pip install onnx onnxruntime && venv/bin/python -m backend.export_onnx
```

**Tests:**
```bash
venv/bin/python -m pytest tests
venv/bin/python -m tests.gen_parity_games > /tmp/g.json && node tests/js_parity.mjs /tmp/g.json
venv/bin/python -m tests.search_parity > /tmp/s.json && node tests/js_search_parity.mjs /tmp/s.json
```
The two Node tests check that the JavaScript engine matches the Python rules and search exactly.

## Deploying

`.github/workflows/pages.yml` publishes `frontend/` to GitHub Pages on every push to `main`. In the repository settings, set **Pages → Source** to **GitHub Actions** once.
