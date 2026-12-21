"""Root move scores from Python minimax (heuristic leaves), for tests/js_search_parity.mjs."""
import json, random
from backend.checkers_logic import CheckersEnvironment
from backend.minimax import score_root_moves

random.seed(1)
cases = []
for g in range(40):
    env = CheckersEnvironment()
    for _ in range(random.randint(4, 40)):
        if env.winner is not None:
            break
        env.make_move(random.choice(env.get_valid_moves()))
    if env.winner is not None:
        continue
    moves, scores = score_root_moves(env, 3)
    cases.append({"state": env.get_state(), "scores": [float(s) for s in scores]})
print(json.dumps(cases))
