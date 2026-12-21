"""
Benchmark the trained bots against fixed opponents.

Each bot searches with minimax at --bot-depth using its network as the leaf
evaluator. Opponents: a random mover, and heuristic minimax at depths 2, 3, 4.
Colours alternate every game and the first two plies are random, so games differ.

    python -m backend.benchmark --games 40 --bot-depth 3
Writes backend/models/benchmark.json and prints a Markdown table.
"""

import argparse
import json
import os
import random
from multiprocessing import get_context

import numpy as np
import torch

from backend.checkers_logic import CheckersEnvironment, P1, P2
from backend.minimax import get_best_move_minimax
from backend.model import CheckersNet

CATALOG = "backend/models/catalog.json"
_models = {}


def _init(catalog):
    torch.set_num_threads(1)
    for bot_id, meta in catalog.items():
        if not meta.get("weight_path"):
            continue
        cfg = meta["config"]
        m = CheckersNet(cfg["layers"], cfg["channels"], 0.0)
        m.load_state_dict(torch.load(meta["weight_path"], weights_only=True))
        _models[bot_id] = m.eval()


def _choose(agent, env):
    kind, arg = agent
    if kind == "random":
        return random.choice(env.get_valid_moves())
    if kind == "heuristic":
        return get_best_move_minimax(env, depth=arg, temperature=0.05)
    bot_id, depth = arg
    return get_best_move_minimax(env, depth=depth, temperature=0.05, model=_models[bot_id])


def play(job):
    """Returns +1 if the bot wins, 0 for a draw, -1 for a loss."""
    seed, bot, opp, bot_is_red = job
    random.seed(seed)
    np.random.seed(seed)
    env = CheckersEnvironment()
    for _ in range(2):  # random opening plies for variety
        env.make_move(random.choice(env.get_valid_moves()))
    while env.winner is None and env.move_count < 300:
        bot_turn = (env.current_player == P1) == bot_is_red
        env.make_move(_choose(bot if bot_turn else opp, env))
    bot_color = P1 if bot_is_red else P2
    if env.winner in (P1, P2):
        return 1 if env.winner == bot_color else -1
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--bot-depth", type=int, default=3)
    ap.add_argument("--bots", nargs="*", default=None)
    a = ap.parse_args()

    catalog = json.load(open(CATALOG))
    bots = a.bots or [b for b, m in catalog.items() if m.get("weight_path")]
    opponents = [("Random", ("random", None))] + [(f"Minimax d{d}", ("heuristic", d)) for d in (2, 3, 4)]
    # Reference row: plain heuristic minimax at the same depth as the bots
    entrants = [(b, ("net", (b, a.bot_depth))) for b in bots] + \
               [(f"heuristic_d{a.bot_depth}", ("heuristic", a.bot_depth))]

    jobs, keys = [], []
    for name, agent in entrants:
        for opp_name, opp in opponents:
            for g in range(a.games):
                jobs.append((hash((name, opp_name, g)) % 10**6, agent, opp, g % 2 == 0))
                keys.append((name, opp_name))

    ctx = get_context("spawn")
    with ctx.Pool(max(1, os.cpu_count() - 1), initializer=_init, initargs=(catalog,)) as pool:
        outcomes = pool.map(play, jobs, chunksize=2)

    results = {}
    for (name, opp_name), r in zip(keys, outcomes):
        d = results.setdefault(name, {}).setdefault(opp_name, {"W": 0, "D": 0, "L": 0})
        d["W" if r == 1 else "D" if r == 0 else "L"] += 1

    out = {"games_per_pairing": a.games, "bot_depth": a.bot_depth, "results": results}
    json.dump(out, open("backend/models/benchmark.json", "w"), indent=2)

    header = "| Bot (depth %d) | " % a.bot_depth + " | ".join(o for o, _ in opponents) + " |"
    print(header)
    print("|" + "---|" * (len(opponents) + 1))
    for name, _ in entrants:
        cells = []
        for o, _ in opponents:
            d = results[name][o]
            score = (d["W"] + 0.5 * d["D"]) / a.games
            cells.append(f"{d['W']}-{d['D']}-{d['L']} ({score:.0%})")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
