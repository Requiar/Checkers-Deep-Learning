"""Random games recorded for tests/js_parity.mjs (rules parity between Python and JS)."""
import json, random
from backend.checkers_logic import CheckersEnvironment
from backend.minimax import heuristic_eval

random.seed(0)
games = []
for g in range(300):
    env, steps = CheckersEnvironment(), []
    while env.winner is None and env.move_count < 400:
        moves = env.get_valid_moves()
        pick = random.randrange(len(moves))
        heur = heuristic_eval(env)
        env.make_move(moves[pick])
        steps.append({"moves": [{"start": list(m["start"]), "end": list(m["end"]),
                                 "jumps": [list(j) for j in m.get("jumps", [])]} for m in moves],
                      "pick": pick, "heur": heur, "winner_after": env.winner,
                      "no_progress_after": env.no_progress})
    games.append(steps)
print(json.dumps(games))
