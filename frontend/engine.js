// In-browser Checkers engine: a direct port of backend/checkers_logic.py and
// backend/minimax.py. The trained networks run through onnxruntime-web, so the
// whole app works as a static site (GitHub Pages) with no Python server.

const SQ_EMPTY = 0, RED = 1, WHITE = 2, RED_KING = 3, WHITE_KING = 4;
const DRAW = 0;
const NO_PROGRESS_LIMIT = 80;  // 40 moves each with no capture and no man moved
const WIN_SCORE = 100.0;
const NET_SCALE = 20.0;

const isKing = p => p === RED_KING || p === WHITE_KING;
const isOwn = (player, p) => p !== SQ_EMPTY && (player === RED ? (p === RED || p === RED_KING) : (p === WHITE || p === WHITE_KING));
const isOpp = (player, p) => p !== SQ_EMPTY && !isOwn(player, p);

function directions(piece) {
    if (isKing(piece)) return [[-1, -1], [-1, 1], [1, -1], [1, 1]];
    if (piece === RED) return [[-1, -1], [-1, 1]];
    if (piece === WHITE) return [[1, -1], [1, 1]];
    return [];
}

class CheckersEnv {
    constructor(state) {
        if (state) {
            this.board = state.board.map(r => r.slice());
            this.current_player = state.current_player;
            this.winner = state.winner ?? null;
            this.move_count = state.move_count || 0;
            this.no_progress = state.no_progress || 0;
        } else {
            this.board = [];
            for (let r = 0; r < 8; r++) {
                const row = [];
                for (let c = 0; c < 8; c++) {
                    row.push((r + c) % 2 === 1 ? (r < 3 ? WHITE : r > 4 ? RED : SQ_EMPTY) : SQ_EMPTY);
                }
                this.board.push(row);
            }
            this.current_player = RED;
            this.winner = null;
            this.move_count = 0;
            this.no_progress = 0;
        }
    }

    getState() {
        return {
            board: this.board.map(r => r.slice()),
            current_player: this.current_player,
            winner: this.winner,
            move_count: this.move_count,
            no_progress: this.no_progress,
        };
    }

    clone() { return new CheckersEnv(this); }

    validMoves(player = this.current_player) {
        const jumps = [], moves = [];
        for (let r = 0; r < 8; r++) {
            for (let c = 0; c < 8; c++) {
                const piece = this.board[r][c];
                if (!isOwn(player, piece)) continue;
                const pj = this._jumps(r, c, player, piece, [[r, c]], [], this.board);
                if (pj.length) jumps.push(...pj);
                else if (!jumps.length) {
                    for (const [dr, dc] of directions(piece)) {
                        const nr = r + dr, nc = c + dc;
                        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && this.board[nr][nc] === SQ_EMPTY) {
                            moves.push({ start: [r, c], end: [nr, nc], jumps: [] });
                        }
                    }
                }
            }
        }
        return jumps.length ? jumps : moves;
    }

    _jumps(r, c, player, piece, path, jumped, board) {
        const found = [];
        for (const [dr, dc] of directions(piece)) {
            const nr = r + dr, nc = c + dc, jr = r + 2 * dr, jc = c + 2 * dc;
            if (jr < 0 || jr >= 8 || jc < 0 || jc >= 8) continue;
            if (!isOpp(player, board[nr][nc]) || board[jr][jc] !== SQ_EMPTY) continue;
            const nb = board.map(row => row.slice());
            nb[r][c] = SQ_EMPTY; nb[nr][nc] = SQ_EMPTY;
            let p = piece, promoted = false;
            if (piece === RED && jr === 0) { p = RED_KING; promoted = true; }
            else if (piece === WHITE && jr === 7) { p = WHITE_KING; promoted = true; }
            nb[jr][jc] = p;
            const newPath = path.concat([[jr, jc]]);
            const newJumped = jumped.concat([[nr, nc]]);
            const further = promoted ? [] : this._jumps(jr, jc, player, p, newPath, newJumped, nb);
            if (further.length) found.push(...further);
            else found.push({ start: newPath[0], end: [jr, jc], path: newPath, jumps: newJumped });
        }
        return found;
    }

    makeMove(move) {
        if (this.winner !== null) return false;
        const [r1, c1] = move.start, [r2, c2] = move.end;
        const piece = this.board[r1][c1];
        this.board[r1][c1] = SQ_EMPTY;
        this.board[r2][c2] = piece;
        for (const [jr, jc] of move.jumps || []) this.board[jr][jc] = SQ_EMPTY;
        if (piece === RED && r2 === 0) this.board[r2][c2] = RED_KING;
        else if (piece === WHITE && r2 === 7) this.board[r2][c2] = WHITE_KING;

        if ((move.jumps && move.jumps.length) || !isKing(piece)) this.no_progress = 0;
        else this.no_progress += 1;

        this.current_player = this.current_player === RED ? WHITE : RED;
        if (!this.validMoves().length) this.winner = this.current_player === RED ? WHITE : RED;
        else if (this.no_progress >= NO_PROGRESS_LIMIT) this.winner = DRAW;
        this.move_count += 1;
        return true;
    }
}

function sameMove(a, b) {
    if (a.start[0] !== b.start[0] || a.start[1] !== b.start[1]) return false;
    if (a.end[0] !== b.end[0] || a.end[1] !== b.end[1]) return false;
    const key = js => (js || []).map(j => j.join(',')).sort().join('|');
    return key(a.jumps) === key(b.jumps);
}

// ─── Evaluation ───────────────────────────────────────────────────────────

function heuristicEval(env) {
    let score = 0, total = 0;
    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            const p = env.board[r][c];
            if (p === SQ_EMPTY) continue;
            total++;
            const bonus = (r === 3 || r === 4) && (c === 3 || c === 4) ? 0.3 : 0;
            if (p === RED) score += 1.0 + bonus + 0.04 * (7 - r);
            else if (p === RED_KING) score += 1.5 + bonus;
            else if (p === WHITE) score -= 1.0 + bonus + 0.04 * r;
            else if (p === WHITE_KING) score -= 1.5 + bonus;
        }
    }
    return score * (1.0 + (24 - total) / 24.0);
}

function terminalScore(env, ply) {
    if (env.winner === RED) return WIN_SCORE - ply;
    if (env.winner === WHITE) return -WIN_SCORE + ply;
    return 0;
}

function encodeInto(buf, offset, env) {
    // Channels: 0 red men, 1 white men, 2 red kings, 3 white kings, 4 turn (1 = red to move)
    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            const p = env.board[r][c];
            if (p !== SQ_EMPTY) buf[offset + (p - 1) * 64 + r * 8 + c] = 1;
        }
    }
    if (env.current_player === RED) buf.fill(1, offset + 256, offset + 320);
}

// Wraps an onnxruntime-web session for a two-headed CheckersNet.
class NetEvaluator {
    constructor(session) { this.session = session; }

    static async load(url) {
        const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
        return new NetEvaluator(session);
    }

    // Returns [{pRed, pWhite}] for each env
    async probs(envs) {
        const n = envs.length;
        const data = new Float32Array(n * 320);
        envs.forEach((e, i) => encodeInto(data, i * 320, e));
        const out = await this.session.run({ board: new ort.Tensor('float32', data, [n, 5, 8, 8]) });
        const pr = out.p_red.data, pw = out.p_white.data;
        return Array.from({ length: n }, (_, i) => ({ pRed: pr[i], pWhite: pw[i] }));
    }

    async scores(envs) {
        return (await this.probs(envs)).map(p => (p.pRed - p.pWhite) * NET_SCALE);
    }
}

// ─── Search ───────────────────────────────────────────────────────────────

// Quiescence search (same as backend/minimax.py): at a leaf where the side to
// move must capture, play the forced captures out before evaluating.
const QUIESCENCE_PLIES = 6;

function hasCapture(env) {
    const moves = env.validMoves();
    return moves.length > 0 && moves[0].jumps.length > 0;
}

async function staticEval(env, net) {
    return net ? (await net.scores([env]))[0] : heuristicEval(env);
}

async function quiescence(env, net, ply, pliesLeft) {
    checkDeadline();
    if (env.winner !== null) return terminalScore(env, ply);
    if (pliesLeft <= 0 || !hasCapture(env)) return staticEval(env, net);
    const maximizing = env.current_player === RED;
    let best = maximizing ? -Infinity : Infinity;
    for (const m of env.validMoves()) {
        const ch = env.clone();
        ch.makeMove(m);
        const s = await quiescence(ch, net, ply + 1, pliesLeft - 1);
        best = maximizing ? Math.max(best, s) : Math.min(best, s);
    }
    return best;
}

async function minimax(env, depth, alpha, beta, net, ply) {
    checkDeadline();
    if (env.winner !== null) return terminalScore(env, ply);
    const maximizing = env.current_player === RED;
    if (depth === 0) return quiescence(env, net, ply, QUIESCENCE_PLIES);

    const moves = env.validMoves();
    const children = moves.map(m => { const ch = env.clone(); ch.makeMove(m); return ch; });

    if (depth === 1) {
        // Score every child at once: one batched network call
        const scores = [], pending = [];
        for (let i = 0; i < children.length; i++) {
            const ch = children[i];
            if (ch.winner !== null) scores.push(terminalScore(ch, ply + 1));
            else if (QUIESCENCE_PLIES && hasCapture(ch)) scores.push(await quiescence(ch, net, ply + 1, QUIESCENCE_PLIES));
            else { scores.push(null); pending.push(i); }
        }
        if (pending.length) {
            const leaf = net ? await net.scores(pending.map(i => children[i]))
                             : pending.map(i => heuristicEval(children[i]));
            pending.forEach((i, k) => { scores[i] = leaf[k]; });
        }
        return maximizing ? Math.max(...scores) : Math.min(...scores);
    }

    let best = maximizing ? -Infinity : Infinity;
    for (const child of children) {
        const s = await minimax(child, depth - 1, alpha, beta, net, ply + 1);
        if (maximizing) { best = Math.max(best, s); alpha = Math.max(alpha, s); }
        else { best = Math.min(best, s); beta = Math.min(beta, s); }
        if (beta <= alpha) break;
    }
    return best;
}

// Minimax score for every root move, then softmax sampling with temperature.
// Time limit per bot move. The search deepens one ply at a time (iterative
// deepening) and, if the limit is hit, plays from the deepest search that
// finished, so a high depth setting can never hang the page.
const THINK_TIME_MS = 3000;
const SEARCH_TIMEOUT = Symbol('search timeout');
let searchDeadline = null;

function checkDeadline() {
    if (searchDeadline !== null && performance.now() > searchDeadline) throw SEARCH_TIMEOUT;
}

async function scoreRootMoves(env, moves, depth, net) {
    const sign = env.current_player === RED ? 1 : -1;
    const scores = [];
    for (const m of moves) {
        const ch = env.clone();
        ch.makeMove(m);
        scores.push(sign * await minimax(ch, depth - 1, -Infinity, Infinity, net, 1));
    }
    return scores;
}

async function chooseMove(env, depth, temperature, net, timeLimitMs = THINK_TIME_MS) {
    const moves = env.validMoves();
    if (!moves.length) return null;
    if (moves.length === 1) return moves[0];
    depth = Math.max(1, depth);

    // Depth 1 always completes; deeper searches run until the time limit.
    searchDeadline = null;
    let scores = await scoreRootMoves(env, moves, 1, net);
    const start = performance.now();
    for (let d = 2; d <= depth; d++) {
        searchDeadline = start + timeLimitMs;
        try {
            scores = await scoreRootMoves(env, moves, d, net);
        } catch (e) {
            if (e !== SEARCH_TIMEOUT) throw e;
            break;  // out of time: keep the last completed depth
        } finally {
            searchDeadline = null;
        }
    }

    const max = Math.max(...scores);
    if (temperature < 1e-4) {
        const best = moves.filter((_, i) => scores[i] === max);
        return best[Math.floor(Math.random() * best.length)];
    }
    const w = scores.map(s => Math.exp((s - max) / temperature));
    let r = Math.random() * w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < moves.length; i++) { r -= w[i]; if (r <= 0) return moves[i]; }
    return moves[moves.length - 1];
}
