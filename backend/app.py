from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from backend.checkers_logic import CheckersEnvironment, P1, P2
from backend.model import CheckersNet, encode_board
from backend.minimax import get_best_move_minimax
from backend.ranking import EloRanking
import torch
import json
import os

app = FastAPI(title="Checkers Deep Learning AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load all models from catalog
models_db = {}
model_agents = {}
model_metadata = {}

try:
    with open("backend/models/catalog.json", "r") as f:
        model_metadata = json.load(f)
        
    # Forceful nomenclature cleanup to prevent "Bot" reversion
    def sanitize_metadata(meta_dict):
        for model_id in meta_dict:
            name = meta_dict[model_id].get("name", "")
            # Remove "Bot", "Engine", and extra spaces
            clean_name = name.replace("Bot", "").replace("Engine", "").strip()
            # If it's the random model, ensure it's "Random Move"
            if model_id == "bot_random":
                clean_name = "Random Move"
            meta_dict[model_id]["name"] = clean_name

    sanitize_metadata(model_metadata)
        
    for model_id, data in model_metadata.items():
        if model_id == "bot_random":
            model_agents[model_id] = "RANDOM"
            continue
        if data.get("agent") == "heuristic":
            # Minimax with the piece-count evaluation: no network to load
            model_agents[model_id] = "HEURISTIC"
            continue
            
        cfg = data["config"]
        # Instantiate model with its specific shape
        m = CheckersNet(
            num_res_blocks=cfg.get("layers", 4),
            channels=cfg.get("channels", 64),
            dropout_rate=0.2 # Standard eval dropout
        )
        try:
            m.load_state_dict(torch.load(data["weight_path"], weights_only=True))
            m.eval()
            models_db[model_id] = m
            # Cache the agent ID
            model_agents[model_id] = "CNN"
        except Exception as e:
            print(f"Failed to load weights for {model_id}: {e}")
            
except FileNotFoundError:
    print("WARNING: catalog.json not found. Run train.py first to generate the multi-model catalog.")
    
# Load Elo Ratings
elo_ratings = {}
try:
    with open("backend/elo_ratings.json", "r") as f:
        elo_ratings = json.load(f)
except FileNotFoundError:
    print("WARNING: elo_ratings.json not found.")

class GameState(BaseModel):
    board: List[List[int]]
    current_player: int
    winner: Optional[int] = None
    move_count: int = 0
    no_progress: int = 0

class MoveRequest(BaseModel):
    state: GameState
    move: Dict[str, Any] # {"start": [r, c], "end": [r, c], "jumps": [...]}

class ModelMoveRequest(BaseModel):
    state: GameState
    temperature: float = 0.5
    model_id: str = "bot_v1_baseline"
    search_depth: int = 3 # Minimax depth (e.g. 3-4)

class WinProbRequest(BaseModel):
    state: GameState
    model_id: str = "bot_v1_baseline"

class TournamentRequest(BaseModel):
    num_games: int = 2 # games per pairing
    search_depth: int = 3
    temperature: float = 0.5
    max_moves: int = 150 # Prevent infinite loops

class SimulateMatchRequest(BaseModel):
    model1_id: str
    model2_id: str
    num_games: int = 10
    max_moves: int = 100
    search_depth: int = 3   # Minimax depth (3-4 is fast; was MCTS simulations count)
    temperature: float = 0.5

@app.get("/api/health")
def health_check():
    return {"status": "ok - version 2.0.1"}

@app.get("/api/models")
@app.get("/api/bots")
def get_models():
    """Returns the list of available models, configs, losses, and real-time Elo ratings."""
    models_payload = []
    for model_id, meta in model_metadata.items():
        model_info = dict(meta)
        model_info["id"] = model_id
        model_info["elo"] = elo_ratings.get(model_id, 1000)
        models_payload.append(model_info)
    return {"models": models_payload}

@app.post("/api/reset-elos")
def reset_elos():
    global elo_ratings
    elo_ratings = {model_id: 1000.0 for model_id in model_metadata.keys()}
    ranking = EloRanking(alpha=0.01)
    ranking.ratings = elo_ratings
    ranking.save("backend/elo_ratings.json")
    return {"status": "ok"}

@app.post("/api/start", response_model=GameState)
def start_game():
    env = CheckersEnvironment()
    return env.get_state()

@app.post("/api/valid-moves")
def get_valid_moves(req: GameState):
    env = CheckersEnvironment()
    env.set_state(req.dict())
    moves = env.get_valid_moves()
    
    # Format moves for JSON 
    formatted_moves = []
    for m in moves:
        formatted_moves.append({
            "start": list(m["start"]),
            "end": list(m["end"]),
            "jumps": [list(j) for j in m.get("jumps", [])]
        })
    return {"moves": formatted_moves}

@app.post("/api/move")
def make_move(req: MoveRequest):
    env = CheckersEnvironment()
    state_dict = req.state.dict()
    env.set_state(state_dict)
    
    formatted_move = {
        "start": tuple(req.move["start"]),
        "end": tuple(req.move["end"]),
        "jumps": [tuple(j) for j in req.move.get("jumps", [])]
    }
    
    # Strictly validate against engine's legal moves
    valid_moves = env.get_valid_moves()
    is_legal = False
    for vm in valid_moves:
        if vm["start"] == formatted_move["start"] and vm["end"] == formatted_move["end"]:
            # Also require jumps to match to prevent skipping multi-jumps
            if set(vm.get("jumps", [])) == set(formatted_move.get("jumps", [])):
                is_legal = True
                break
                
    if not is_legal:
         raise HTTPException(status_code=400, detail="Move is strictly illegal")
    
    success = env.make_move(formatted_move)
    if not success:
        raise HTTPException(status_code=400, detail="State error applying move")
        
    return env.get_state()

@app.post("/api/model-move")
def get_model_move(req: ModelMoveRequest):
    state_dict = req.state.dict()
    
    if state_dict["winner"] is not None:
         raise HTTPException(status_code=400, detail="Game is already over")
         
    env = CheckersEnvironment()
    env.set_state(state_dict)
    valid_moves = env.get_valid_moves()
    if not valid_moves:
         raise HTTPException(status_code=400, detail="No valid moves available")
         
    model_id = req.model_id
    if model_id not in model_agents:
         raise HTTPException(status_code=404, detail="Model ID not found")
         
    agent_type = model_agents[model_id]
    
    if agent_type == "RANDOM":
        import random
        move = random.choice(valid_moves)
    else:
        # Minimax with this bot's CNN as the leaf evaluator
        model = models_db.get(model_id)
        move = get_best_move_minimax(env, depth=req.search_depth, temperature=req.temperature, model=model)
        
    if move is None:
         raise HTTPException(status_code=500, detail="Model failed to generate a move")
    
    env.make_move(move)
    
    formatted_reply_move = {
        "start": list(move["start"]),
        "end": list(move["end"]),
        "jumps": [list(j) for j in move.get("jumps", [])]
    }
    
    return {
        "move": formatted_reply_move,
        "new_state": env.get_state()
    }

@app.post("/api/win-probability")
def get_win_probability(req: WinProbRequest):
    """
    Evaluates the board using the requested bot's Value Head.
    Returns a probability between 0 and 1 of current_player winning.
    """
    model_id = req.model_id
    if model_id == "bot_random" or model_id not in models_db:
        return {"win_probability": 0.5} # Neutral fallback
        
    model = models_db[model_id]
    state_dict = req.state.dict()
    
    board_tensor = encode_board(state_dict)
    with torch.no_grad():
        p_red, p_white = model(board_tensor)
        
    p_red = p_red.item()
    p_white = p_white.item()
    
    # Return probability from the perspective of the current player
    if state_dict["current_player"] == P1:
        win_prob = p_red
    else:
        win_prob = p_white
    
    return {
        "win_probability": win_prob,
        "p_red": p_red,
        "p_white": p_white
    }

@app.post("/api/simulate-match")
def simulate_match(req: SimulateMatchRequest):
    if req.model1_id not in model_agents or req.model2_id not in model_agents:
        raise HTTPException(status_code=404, detail="One or more Model IDs not found")

    # Cap depth to keep each move fast (depth 4 ≈ looks 4 plies ahead, ~50ms per move)
    depth = max(1, min(req.search_depth, 5))
    temperature = req.temperature

    # Each bot uses its own trained CNN as the minimax leaf evaluator (professor's approach).
    # Random bot has no model, so it falls back to the piece-count heuristic.
    model1 = models_db.get(req.model1_id, None)
    model2 = models_db.get(req.model2_id, None)

    env = CheckersEnvironment()
    move_count = 0

    while env.winner is None and move_count < req.max_moves:
        valid_moves = env.get_valid_moves()
        if not valid_moves:
            break

        current_id = req.model1_id if env.current_player == P1 else req.model2_id
        current_model = model1 if env.current_player == P1 else model2

        if current_id == "bot_random":
            import random
            move = random.choice(valid_moves)
        else:
            # Minimax with this bot's CNN as the leaf evaluator
            move = get_best_move_minimax(env, depth=depth, temperature=temperature, model=current_model)
            if move is None:
                break

        env.make_move(move)
        move_count += 1

    ranking = EloRanking(alpha=0.01)
    ranking.ratings = elo_ratings

    if env.winner == P1:
        ranking.update_ratings(req.model1_id, req.model2_id, outcome_i=1.0)
        winner_id = req.model1_id
    elif env.winner == P2:
        ranking.update_ratings(req.model1_id, req.model2_id, outcome_i=0.0)
        winner_id = req.model2_id
    else:
        ranking.update_ratings(req.model1_id, req.model2_id, outcome_i=0.5)
        winner_id = "Draw"

    ranking.save("backend/elo_ratings.json")

    return {
        "winner_id": winner_id,
        "moves": move_count,
        "new_elo_1": ranking.get_rating(req.model1_id),
        "new_elo_2": ranking.get_rating(req.model2_id)
    }

@app.post("/api/tournament")
def run_tournament(req: TournamentRequest):
    model_ids = list(model_agents.keys())
    if len(model_ids) < 2:
        raise HTTPException(status_code=400, detail="Not enough models loaded to run a tournament.")
        
    ranking = EloRanking(alpha=0.01)
    ranking.ratings = elo_ratings # load live dictionary
    
    results = []
    
    # Generate all unique pairs
    for i in range(len(model_ids)):
        for j in range(i + 1, len(model_ids)):
            model1_id = model_ids[i]
            model2_id = model_ids[j]
            
            agent1_type = model_agents[model1_id]
            agent2_type = model_agents[model2_id]
            
            model1 = models_db.get(model1_id)
            model2 = models_db.get(model2_id)
            
            wins_1 = 0
            wins_2 = 0
            draws = 0
            
            # Run games between this pair
            for game_idx in range(req.num_games):
                env = CheckersEnvironment()
                move_count = 0
                
                # Alternating sides for fairness
                id_red, id_white = (model1_id, model2_id) if game_idx % 2 == 0 else (model2_id, model1_id)
                
                while env.winner is None and move_count < req.max_moves:
                    valid_moves = env.get_valid_moves()
                    if not valid_moves:
                        break
                        
                    current_id = id_red if env.current_player == P1 else id_white
                    current_agent_type = model_agents[current_id]
                    current_model = models_db.get(current_id)
                    
                    if current_agent_type == "RANDOM":
                        import random
                        move = random.choice(valid_moves)
                    else:
                        move = get_best_move_minimax(env, depth=req.search_depth, temperature=req.temperature, model=current_model)
                        if move is None:
                            break
                            
                    env.make_move(move)
                    move_count += 1
                    
                if env.winner == P1:
                    if id_red == model1_id: wins_1 += 1
                    else: wins_2 += 1
                elif env.winner == P2:
                    if id_white == model1_id: wins_1 += 1
                    else: wins_2 += 1
                else:
                    draws += 1
            
            # Evaluate Elos for this pair
            for _ in range(wins_1):
                ranking.update_ratings(model1_id, model2_id, outcome_i=1.0)
            for _ in range(wins_2):
                ranking.update_ratings(model1_id, model2_id, outcome_i=0.0)
            for _ in range(draws):
                ranking.update_ratings(model1_id, model2_id, outcome_i=0.5)
                
            results.append({
                "matchup": f"{model_metadata[model1_id]['name']} vs {model_metadata[model2_id]['name']}",
                "model1_wins": wins_1,
                "model2_wins": wins_2,
                "draws": draws
            })
            
    ranking.save("backend/elo_ratings.json")
    
    # Build final stats list
    final_elos = { mid: round(ranking.get_rating(mid)) for mid in model_ids }
    
    return {
        "status": "Tournament Complete",
        "matches_played": len(results) * req.num_games,
        "matchups": results,
        "final_elos": final_elos
    }
