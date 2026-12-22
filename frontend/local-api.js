// Serves the same /api/* endpoints as backend/app.py, but inside the browser,
// using engine.js and the ONNX models in ./models. app.js calls apiFetch()
// instead of fetch(), so the UI code is unchanged.
//
// To use the Python backend instead, open the page with ?backend=http://localhost:8000

const BACKEND = new URLSearchParams(location.search).get('backend');
const API_URL = BACKEND ? `${BACKEND.replace(/\/$/, '')}/api` : 'local/api';

const ELO_KEY = 'checkers-elo-v2';
const local = {
    catalog: null,
    nets: {},
    elo: null,
};

async function loadCatalog() {
    if (local.catalog) return local.catalog;
    local.catalog = await (await fetch('models/catalog.json', { cache: 'no-cache' })).json();
    const saved = localStorage.getItem(ELO_KEY);
    if (saved) local.elo = JSON.parse(saved);
    else {
        try { local.elo = await (await fetch('models/elo_ratings.json')).json(); }
        catch { local.elo = {}; }
    }
    return local.catalog;
}

async function getNet(modelId) {
    const meta = (await loadCatalog())[modelId];
    if (!meta || !meta.onnx_path) return null;  // random mover has no network
    if (!local.nets[modelId]) local.nets[modelId] = NetEvaluator.load(meta.onnx_path);
    return local.nets[modelId];
}

function saveElo() { localStorage.setItem(ELO_KEY, JSON.stringify(local.elo)); }

// Same Bradley-Terry update as backend/ranking.py (alpha=0.01, K=32)
function updateElo(a, b, outcomeA) {
    const ra = local.elo[a] ?? 1000, rb = local.elo[b] ?? 1000;
    const pa = 1 / (1 + Math.exp(-0.01 * (ra - rb)));
    local.elo[a] = ra + 32 * (outcomeA - pa);
    local.elo[b] = rb + 32 * ((1 - outcomeA) - (1 - pa));
    saveElo();
}

async function pickMove(modelId, env, depth, temperature) {
    if (modelId === 'bot_random') {
        const moves = env.validMoves();
        return moves[Math.floor(Math.random() * moves.length)];
    }
    return chooseMove(env, depth, temperature, await getNet(modelId));
}

const handlers = {
    async models() {
        const catalog = await loadCatalog();
        return { models: Object.entries(catalog).map(([id, m]) => ({ ...m, id, elo: local.elo[id] ?? 1000 })) };
    },
    async bots() { return handlers.models(); },

    async 'reset-elos'() {
        const catalog = await loadCatalog();
        local.elo = Object.fromEntries(Object.keys(catalog).map(id => [id, 1000]));
        saveElo();
        return { status: 'ok' };
    },

    async start() { return new CheckersEnv().getState(); },

    async 'valid-moves'(state) {
        return { moves: new CheckersEnv(state).validMoves().map(m => ({ start: m.start, end: m.end, jumps: m.jumps })) };
    },

    async move({ state, move }) {
        const env = new CheckersEnv(state);
        const legal = env.validMoves().find(m => sameMove(m, move));
        if (!legal) throw { status: 400, detail: 'Move is strictly illegal' };
        env.makeMove(legal);
        return env.getState();
    },

    async 'model-move'({ state, temperature = 0.5, model_id, search_depth = 3 }) {
        const env = new CheckersEnv(state);
        if (env.winner !== null) throw { status: 400, detail: 'Game is already over' };
        const move = await pickMove(model_id, env, search_depth, temperature);
        if (!move) throw { status: 400, detail: 'No valid moves available' };
        env.makeMove(move);
        return { move: { start: move.start, end: move.end, jumps: move.jumps }, new_state: env.getState() };
    },

    async 'win-probability'({ state, model_id }) {
        const catalog = await loadCatalog();
        if (catalog[model_id] && catalog[model_id].agent === 'heuristic') {
            // Piece-count view, squashed into probabilities like the training prior
            const s = Math.tanh(heuristicEval(new CheckersEnv(state)) / 3);
            const pRed = 0.45 * (1 + s), pWhite = 0.45 * (1 - s);
            return { win_probability: state.current_player === RED ? pRed : pWhite, p_red: pRed, p_white: pWhite };
        }
        const net = model_id === 'bot_random' ? null : await getNet(model_id);
        if (!net) return { win_probability: 0.5 };
        const [p] = await net.probs([new CheckersEnv(state)]);
        return {
            win_probability: state.current_player === RED ? p.pRed : p.pWhite,
            p_red: p.pRed,
            p_white: p.pWhite,
        };
    },

    async 'simulate-match'({ model1_id, model2_id, max_moves = 100, search_depth = 3, temperature = 0.5 }) {
        await loadCatalog();
        const depth = Math.max(1, Math.min(search_depth, 4));
        const env = new CheckersEnv();
        let moves = 0;
        while (env.winner === null && moves < max_moves) {
            const id = env.current_player === RED ? model1_id : model2_id;
            const move = await pickMove(id, env, depth, temperature);
            if (!move) break;
            env.makeMove(move);
            moves++;
            if (moves % 4 === 0) await new Promise(r => setTimeout(r, 0));  // keep the page responsive
        }
        let winner_id = 'Draw';
        if (env.winner === RED) { updateElo(model1_id, model2_id, 1); winner_id = model1_id; }
        else if (env.winner === WHITE) { updateElo(model1_id, model2_id, 0); winner_id = model2_id; }
        else updateElo(model1_id, model2_id, 0.5);
        return { winner_id, moves, new_elo_1: local.elo[model1_id], new_elo_2: local.elo[model2_id] };
    },
};

// fetch()-compatible wrapper: returns an object with ok/status/json().
async function apiFetch(url, opts = {}) {
    if (BACKEND) return fetch(url, opts);
    const name = url.split('/api/')[1];
    const handler = handlers[name];
    if (opts.signal && opts.signal.aborted) throw new DOMException('Aborted', 'AbortError');
    const respond = (status, body) => ({ ok: status < 400, status, json: async () => body });
    if (!handler) return respond(404, { detail: 'Not found' });
    try {
        const body = opts.body ? JSON.parse(opts.body) : undefined;
        const result = await handler(body);
        if (opts.signal && opts.signal.aborted) throw new DOMException('Aborted', 'AbortError');
        return respond(200, result);
    } catch (e) {
        if (e instanceof DOMException) throw e;
        console.error(e);
        return respond(e.status || 500, { detail: e.detail || String(e) });
    }
}
