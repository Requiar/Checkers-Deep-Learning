"""
Self-Play Training for Checkers Bots (Professor Cho's two-headed value network)
==============================================================================

Pipeline:
  1. Warm start: generate games with heuristic minimax self-play (random
     opening moves + softmax temperature for variety).
  2. Train a two-headed CNN: head 1 predicts P(Red wins), head 2 predicts
     P(White wins), from every position of every game, labelled with the final
     result. Each position is also added colour-flipped (180 degree rotation
     with Red and White swapped), which doubles the data for free.
  3. Self-play iterations (expert iteration): the current network becomes the
     minimax leaf evaluator, plays new games against itself, the new games are
     added to a replay buffer, and the network is retrained. Repeat.
  4. Train each bot configuration in the catalog on the final replay buffer.

Run from the repo root:
    python -m backend.train                 # full run
    python -m backend.train --quick         # tiny smoke test
"""

import argparse
import json
import os
import random
import time
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from backend.model import CheckersNet, encode_board_np, flip_colors
from backend.checkers_logic import CheckersEnvironment, P1, P2
from backend.minimax import get_best_move_minimax
from backend.ranking import EloRanking

DATA_DIR = "data"
MODELS_DIR = "backend/models"
CATALOG_PATH = os.path.join(MODELS_DIR, "catalog.json")

# Bot configurations: each differs in architecture and training hyperparameters.
BOTS_CONFIG = {
    "bot_v1_baseline": {"layers": 4, "channels": 64, "dropout": 0.0,
                        "epochs": 6, "batch_size": 256, "lr": 1e-3},
    "bot_v2_deep":     {"layers": 6, "channels": 96, "dropout": 0.1,
                        "epochs": 6, "batch_size": 256, "lr": 7e-4},
    "bot_v3_fast":     {"layers": 2, "channels": 32, "dropout": 0.0,
                        "epochs": 6, "batch_size": 256, "lr": 1e-3},
    "bot_v4_dropout":  {"layers": 4, "channels": 64, "dropout": 0.3,
                        "epochs": 6, "batch_size": 256, "lr": 1e-3},
}
# Architecture used as the self-play generator during the iterations
GENERATOR_CFG = BOTS_CONFIG["bot_v1_baseline"]


# ─── Self-Play Data Generation ───────────────────────────────────────────

_worker_model = None


def _init_worker(state_dict, cfg):
    """Pool initializer: load the generator network once per worker process."""
    global _worker_model
    torch.set_num_threads(1)
    if state_dict is None:
        _worker_model = None
    else:
        _worker_model = CheckersNet(cfg["layers"], cfg["channels"], 0.0)
        _worker_model.load_state_dict(state_dict)
        _worker_model.eval()


def play_self_play_game(args):
    """
    Play one game and return (encoded_positions uint8 [T,5,8,8], red_win, white_win, plies).
    Uses the worker's network as the minimax leaf evaluator (or the heuristic if none).
    """
    seed, depth, temperature, random_opening, max_plies = args
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))

    env = CheckersEnvironment()
    positions = []
    ply = 0
    while env.winner is None and ply < max_plies:
        moves = env.get_valid_moves()
        if not moves:
            break
        positions.append(encode_board_np(env.board, env.current_player))
        if ply < random_opening:
            move = random.choice(moves)
        else:
            # Play a little more sharply once the opening is over
            temp = temperature if ply < 30 else temperature * 0.5
            move = get_best_move_minimax(env, depth=depth, temperature=temp, model=_worker_model)
        env.make_move(move)
        ply += 1

    red_win = 1.0 if env.winner == P1 else 0.0
    white_win = 1.0 if env.winner == P2 else 0.0  # draws / move cap: both 0
    return np.stack(positions).astype(np.uint8), red_win, white_win, ply


def generate_games(num_games, depth, temperature, state_dict=None, cfg=None,
                   random_opening=4, max_plies=200, workers=None, seed=0):
    """Generate self-play games in parallel. Returns (X uint8, y [N,2] float32, stats)."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(seed + i, depth, temperature, random.randint(0, random_opening), max_plies)
            for i in range(num_games)]
    X, Y = [], []
    stats = {"red": 0, "white": 0, "draw": 0, "plies": 0}
    t0 = time.time()
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(state_dict, cfg)) as pool:
        for i, (pos, rw, ww, plies) in enumerate(pool.imap_unordered(play_self_play_game, jobs, chunksize=2)):
            X.append(pos)
            Y.append(np.tile([rw, ww], (len(pos), 1)))
            stats["red" if rw else "white" if ww else "draw"] += 1
            stats["plies"] += plies
            if (i + 1) % max(1, num_games // 10) == 0:
                print(f"    {i+1}/{num_games} games  ({time.time()-t0:.0f}s)  "
                      f"Red {stats['red']} / White {stats['white']} / Draw {stats['draw']}", flush=True)
    return np.concatenate(X), np.concatenate(Y).astype(np.float32), stats


def augment(X, Y):
    """Add the colour-flipped copy of every position (labels swap)."""
    Xf = flip_colors(X.astype(np.float32)).astype(np.uint8)
    Yf = Y[:, ::-1].copy()
    return np.concatenate([X, Xf]), np.concatenate([Y, Yf])


# ─── Training Loop ───────────────────────────────────────────────────────

def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_model(model, X, Y, epochs, lr, batch_size, device, val_frac=0.05, seed=0):
    """
    Train the two-headed CNN with a BCE loss on each head.
    Red head predicts P(Red wins), White head predicts P(White wins).
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_val = max(1, int(len(X) * val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    Xt = torch.from_numpy(X)  # uint8, converted per batch to save memory
    Yt = torch.from_numpy(Y)
    model.to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(tr_idx) + batch_size - 1) // batch_size)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1))
    bce = nn.BCELoss()

    def run(indices, train):
        model.train(train)
        total, n = 0.0, 0
        order = rng.permutation(indices) if train else indices
        for s in range(0, len(order), batch_size):
            b = torch.from_numpy(order[s:s + batch_size])
            x = Xt[b].float().to(device)
            y = Yt[b].to(device)
            with torch.set_grad_enabled(train):
                pr, pw = model(x)
                loss = bce(pr, y[:, 0]) + bce(pw, y[:, 1])
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            total += loss.item() * len(b)
            n += len(b)
        return total / max(n, 1)

    train_losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        t_loss = run(tr_idx, True)
        v_loss = run(val_idx, False)
        train_losses.append(round(t_loss, 4))
        val_losses.append(round(v_loss, 4))
        print(f"    Epoch {epoch}/{epochs}  train {t_loss:.4f}  val {v_loss:.4f}", flush=True)
    model.to("cpu").eval()
    return train_losses, val_losses


# ─── Main ────────────────────────────────────────────────────────────────

def save_buffer(X, Y):
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(DATA_DIR, "replay_buffer.npz"), X=X, Y=Y)


def run_training(args):
    device = pick_device()
    print(f"Device: {device}")
    os.makedirs(MODELS_DIR, exist_ok=True)
    log = {"iterations": []}

    # ── Step 1: warm start from heuristic minimax self-play ──
    print(f"\n[Warm start] {args.warm_games} heuristic self-play games, depth {args.warm_depth}")
    X, Y, stats = generate_games(args.warm_games, args.warm_depth, 0.6, seed=1)
    X, Y = augment(X, Y)
    print(f"  {len(X)} positions (with colour flips)  {stats}")
    log["warm_start"] = {"games": args.warm_games, **stats}

    gen = CheckersNet(GENERATOR_CFG["layers"], GENERATOR_CFG["channels"], 0.0)
    train_model(gen, X, Y, args.gen_epochs, GENERATOR_CFG["lr"], 256, device)

    # ── Step 2: self-play iterations with the network as leaf evaluator ──
    buf_X, buf_Y = [X], [Y]
    for it in range(1, args.iterations + 1):
        print(f"\n[Iteration {it}/{args.iterations}] {args.games_per_iter} net self-play games, depth {args.sp_depth}")
        state = {k: v.cpu() for k, v in gen.state_dict().items()}
        Xn, Yn, stats = generate_games(args.games_per_iter, args.sp_depth, 0.5,
                                       state_dict=state, cfg=GENERATOR_CFG, seed=1000 * it)
        Xn, Yn = augment(Xn, Yn)
        buf_X.append(Xn)
        buf_Y.append(Yn)
        # Keep only the most recent chunks (the warm-start data ages out)
        buf_X, buf_Y = buf_X[-args.buffer_chunks:], buf_Y[-args.buffer_chunks:]
        X, Y = np.concatenate(buf_X), np.concatenate(buf_Y)
        print(f"  replay buffer: {len(X)} positions  {stats}")
        # Continue training the generator from its current weights
        train_model(gen, X, Y, args.gen_epochs, GENERATOR_CFG["lr"] * 0.5, 256, device, seed=it)
        log["iterations"].append({"iteration": it, "games": args.games_per_iter, **stats,
                                  "buffer_positions": int(len(X))})

    save_buffer(X, Y)

    # ── Step 3: train every catalog bot on the final replay buffer ──
    catalog = {}
    for bot_id, cfg in BOTS_CONFIG.items():
        print(f"\n[Final] Training {bot_id} {cfg}")
        model = CheckersNet(cfg["layers"], cfg["channels"], cfg["dropout"])
        if bot_id == "bot_v1_baseline":
            model.load_state_dict(gen.state_dict())  # keep the generator's progress
        tl, vl = train_model(model, X, Y, cfg["epochs"], cfg["lr"], cfg["batch_size"], device, seed=7)
        path = os.path.join(MODELS_DIR, f"{bot_id}.pt")
        torch.save(model.state_dict(), path)
        catalog[bot_id] = {
            "name": bot_id.replace("bot_", "").replace("_", " ").title(),
            "config": cfg,
            "training_samples": int(len(X)),
            "final_train_loss": tl[-1], "final_val_loss": vl[-1],
            "train_losses": tl, "val_losses": vl,
            "weight_path": path,
        }

    catalog["bot_random"] = {
        "name": "Random Move",
        "config": {"epochs": 0, "layers": 0, "channels": 0, "batch_size": 0, "dropout": 0, "lr": 0},
        "training_samples": 0, "final_train_loss": 0.0, "final_val_loss": 0.0,
        "train_losses": [], "val_losses": [], "weight_path": None,
    }
    with open(CATALOG_PATH, "w") as f:
        json.dump(catalog, f, indent=4)
    with open(os.path.join(MODELS_DIR, "training_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    ranking = EloRanking(alpha=0.01)
    for mid in catalog:
        ranking.set_rating(mid, 800 if mid == "bot_random" else 1000)
    ranking.save("backend/elo_ratings.json")
    print("\nTraining complete. Catalog written to", CATALOG_PATH)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    p.add_argument("--warm-games", type=int, default=3000)
    p.add_argument("--warm-depth", type=int, default=3)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--games-per-iter", type=int, default=1200)
    p.add_argument("--sp-depth", type=int, default=2)
    p.add_argument("--gen-epochs", type=int, default=4)
    p.add_argument("--buffer-chunks", type=int, default=4)
    a = p.parse_args()
    if a.quick:
        a.warm_games, a.iterations, a.games_per_iter, a.gen_epochs = 40, 1, 20, 1
        for cfg in BOTS_CONFIG.values():
            cfg["epochs"] = 1
    return a


if __name__ == "__main__":
    run_training(parse_args())
