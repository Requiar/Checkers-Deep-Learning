"""
Minimax with Alpha-Beta Pruning for Checkers
=============================================
Leaf nodes are scored either by a simple piece-count heuristic (fast, used for
the warm-start self-play data) or by a trained CheckersNet value network
(Professor Cho's approach: the CNN replaces the hand-written heuristic).

Scores are always from Red's (P1's) point of view: positive is good for Red.

When a network is used, the children of every depth-1 node are evaluated in a
single batched forward pass instead of one board at a time. That is the main
speed-up over the original version and is what makes depth 3-4 practical.
"""

import math
import numpy as np
import torch
from backend.checkers_logic import CheckersEnvironment, P1, P2, P1_KING, P2_KING, EMPTY, DRAW

WIN_SCORE = 100.0   # terminal win; network scores live in [-NET_SCALE, NET_SCALE]
NET_SCALE = 20.0    # (P(red win) - P(white win)) * 20, per the professor's scaling


def heuristic_eval(env):
    """
    Simple board evaluation heuristic.
    Positive = good for P1 (Red), Negative = good for P2 (White).

    - Regular piece = 1.0
    - King = 1.5
    - Center control bonus = 0.3 per piece in center 4 squares
    """
    score = 0.0
    center = {(3, 3), (3, 4), (4, 3), (4, 4)}
    total = 0

    for r in range(8):
        for c in range(8):
            piece = env.board[r][c]
            if piece == EMPTY:
                continue
            total += 1
            bonus = 0.3 if (r, c) in center else 0.0
            if piece == P1:
                score += 1.0 + bonus + 0.04 * (7 - r)   # small push toward promotion
            elif piece == P1_KING:
                score += 1.5 + bonus
            elif piece == P2:
                score -= 1.0 + bonus + 0.04 * r
            elif piece == P2_KING:
                score -= 1.5 + bonus
    # When ahead, trading pieces is good: scale the lead up as the board empties.
    # This stops a winning side from shuffling kings until the draw rule kicks in.
    return score * (1.0 + (24 - total) / 24.0)


def terminal_score(env, ply):
    """Score of a finished game. Faster wins (smaller ply) score higher."""
    if env.winner == P1:
        return WIN_SCORE - ply
    if env.winner == P2:
        return -WIN_SCORE + ply
    return 0.0  # DRAW


# Leaf positions where the side to move must capture are "noisy": a static
# evaluation there misses the exchange that is about to happen (horizon effect).
# Quiescence search keeps following forced captures, up to this many plies,
# and only evaluates once the position is quiet.
QUIESCENCE_PLIES = 6


def has_capture(env):
    moves = env.get_valid_moves()
    return bool(moves) and bool(moves[0].get("jumps"))


def static_eval(env, model):
    if model is not None:
        return net_eval_batch(model, [env])[0]
    return heuristic_eval(env)


def quiescence(env, model, ply, plies_left):
    """Evaluate a leaf, first resolving any forced captures (Red's point of view)."""
    if env.winner is not None:
        return terminal_score(env, ply)
    if plies_left <= 0 or not has_capture(env):
        return static_eval(env, model)
    maximizing = env.current_player == P1
    best = -math.inf if maximizing else math.inf
    for move in env.get_valid_moves():  # all captures, since capturing is forced
        child = env.clone()
        child.make_move(move)
        score = quiescence(child, model, ply + 1, plies_left - 1)
        best = max(best, score) if maximizing else min(best, score)
    return best


def encode_boards(envs):
    """Encode a list of environments into a (N, 5, 8, 8) float tensor."""
    from backend.model import encode_board_np
    return torch.from_numpy(np.stack([encode_board_np(e.board, e.current_player) for e in envs]))


def net_eval_batch(model, envs):
    """Network scores for a list of non-terminal environments (Red's point of view)."""
    with torch.no_grad():
        p_red, p_white = model(encode_boards(envs))
    return ((p_red - p_white) * NET_SCALE).tolist()


def minimax(env, depth, alpha, beta, maximizing, model=None, ply=1):
    """
    Minimax with alpha-beta pruning.

    Args:
        env: CheckersEnvironment instance
        depth: remaining search depth
        alpha, beta: alpha-beta bounds
        maximizing: True if the side to move is P1 (Red)
        model: optional CheckersNet used to score leaf positions
        ply: distance from the root (used to prefer quicker wins)

    Returns:
        (score, best_move)
    """
    if env.winner is not None:
        return terminal_score(env, ply), None

    if depth == 0:
        return quiescence(env, model, ply, QUIESCENCE_PLIES), None

    valid_moves = env.get_valid_moves()
    if not valid_moves:
        return (-WIN_SCORE + ply if maximizing else WIN_SCORE - ply), None

    children = []
    for move in valid_moves:
        child = env.clone()
        child.make_move(move)
        children.append(child)

    # One ply above the leaves: score every child in one batched network call.
    if depth == 1:
        scores = [None] * len(children)
        pending = []
        for i, ch in enumerate(children):
            if ch.winner is not None:
                scores[i] = terminal_score(ch, ply + 1)
            elif QUIESCENCE_PLIES and has_capture(ch):
                # Mid-exchange: play the captures out before trusting an evaluation
                scores[i] = quiescence(ch, model, ply + 1, QUIESCENCE_PLIES)
            else:
                pending.append(i)
        if pending:
            if model is not None:
                leaf_scores = net_eval_batch(model, [children[i] for i in pending])
            else:
                leaf_scores = [heuristic_eval(children[i]) for i in pending]
            for i, s in zip(pending, leaf_scores):
                scores[i] = s
        best = int(np.argmax(scores)) if maximizing else int(np.argmin(scores))
        return scores[best], valid_moves[best]

    best_move = None
    if maximizing:
        best_score = -math.inf
        for move, child in zip(valid_moves, children):
            score, _ = minimax(child, depth - 1, alpha, beta, child.current_player == P1, model, ply + 1)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if beta <= alpha:
                break  # Beta cutoff
    else:
        best_score = math.inf
        for move, child in zip(valid_moves, children):
            score, _ = minimax(child, depth - 1, alpha, beta, child.current_player == P1, model, ply + 1)
            if score < best_score:
                best_score, best_move = score, move
            beta = min(beta, score)
            if beta <= alpha:
                break  # Alpha cutoff
    return best_score, best_move


def score_root_moves(env, depth, model=None):
    """Minimax score of every legal move, from the mover's point of view."""
    valid_moves = env.get_valid_moves()
    maximizing = (env.current_player == P1)
    scores = []
    for move in valid_moves:
        child = env.clone()
        child.make_move(move)
        score, _ = minimax(child, depth - 1, -math.inf, math.inf,
                           child.current_player == P1, model, ply=1)
        scores.append(score)
    scores = np.array(scores, dtype=np.float64)
    if not maximizing:
        scores = -scores  # P2 wants the lowest Red score
    return valid_moves, scores


def get_best_move_minimax(env, depth=4, temperature=1.0, model=None):
    """
    Select a move using minimax scores + softmax temperature sampling.

    If `model` is provided (a CheckersNet), it is used as the leaf node evaluator
    instead of the piece-count heuristic, matching the professor's approach.

    At temperature=0, always picks the best move (greedy).
    At higher temperatures, samples proportionally to score quality.
    """
    valid_moves = env.get_valid_moves()
    if not valid_moves:
        return None
    if len(valid_moves) == 1:
        return valid_moves[0]

    valid_moves, scores = score_root_moves(env, max(1, depth), model)

    if temperature < 1e-4:
        best = np.flatnonzero(scores == scores.max())
        return valid_moves[int(np.random.choice(best))]

    # Softmax sampling
    logits = scores / temperature
    logits -= np.max(logits)  # Numerical stability
    probs = np.exp(logits)
    probs /= probs.sum()
    idx = np.random.choice(len(valid_moves), p=probs)
    return valid_moves[idx]
