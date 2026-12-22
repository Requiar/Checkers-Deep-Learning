// API_URL and apiFetch() come from local-api.js (in-browser engine, or ?backend=URL)

let gameState = null;
let selectedPiece = null;
let validMoves = []; 
let validDestinationsMap = {}; 

let stateHistory = [];
let currentHistoryIndex = -1;

let availableModels = [];
let activeMatch = false;

const boardElement = document.getElementById('checkers-board');
const statusText = document.getElementById('game-status-text');
const btnStart = document.getElementById('btn-start');
const p1Select = document.getElementById('p1-select');
const p2Select = document.getElementById('p2-select');
const legendP1Text = document.getElementById('legend-p1-text');
const legendP2Text = document.getElementById('legend-p2-text');
const tempSlider = document.getElementById('temperature-slider');
const tempValue = document.getElementById('temp-value');
// Bots always search 3 plies deep (the depth used in the benchmarks), with a 3 s cap
const SEARCH_DEPTH = 3;
const loadingOverlay = document.getElementById('loading-overlay');
const btnPrev = document.getElementById('btn-prev');
const btnNext = document.getElementById('btn-next');
const btnCurrent = document.getElementById('btn-current');
const p1ProbContainer = document.getElementById('p1-prob-container');
const p1ProbText = document.getElementById('p1-prob-text');
const p1ProbFill = document.getElementById('p1-prob-bar-fill');
const p1ProbLabel = document.getElementById('p1-prob-label');

const p2ProbContainer = document.getElementById('p2-prob-container');
const p2ProbText = document.getElementById('p2-prob-text');
const p2ProbFill = document.getElementById('p2-prob-bar-fill');
const p2ProbLabel = document.getElementById('p2-prob-label');
const moveLimitSlider = document.getElementById('move-limit-slider');
const moveLimitValue = document.getElementById('move-limit-value');
const moveCounterDisplay = document.getElementById('move-counter-display');
const p1InfoBtn = document.getElementById('p1-info-btn');
const p2InfoBtn = document.getElementById('p2-info-btn');

// Details Modal Elements
const detailsModal = document.getElementById('details-modal');
const detailsTitle = document.getElementById('details-title');
const detailsBody = document.getElementById('details-body');
const detailsCloseBtn = document.getElementById('details-close-btn');


// Board Represents
const EMPTY = 0;
const P1 = 1;      // Red
const P2 = 2;      // White
const P1_KING = 3;
const P2_KING = 4;

// Initialization
async function initializeApp() {
    try {
        let response = await apiFetch(`${API_URL}/models`);
        
        // Robust Fallback: Try /api/bots if /api/models fails or 404s
        if (!response.ok) {
            console.warn("/api/models failed, falling back to /api/bots");
            response = await apiFetch(`${API_URL}/bots`);
        }

        if (!response.ok) throw new Error("Both model endpoints failed");

        const data = await response.json();
        const rawModels = data.models || data.bots || [];

        // FRONTEND SANITIZER: Forcefully strip "Bot" and "Engine" from names
        availableModels = rawModels.map(m => {
            const cleanName = m.name
                .replace(/Bot/g, "")
                .replace(/Engine/g, "")
                .trim();
            return { ...m, name: cleanName };
        });
        
        // Populate Dropdowns
        let modelOptionsHTML = '';
        availableModels.forEach(model => {
            modelOptionsHTML += `<option value="${model.id}">${model.name}</option>`;
        });
        
        p1Select.innerHTML = `<option value="human">Human</option>` + modelOptionsHTML;
        p2Select.innerHTML = `<option value="human">Human</option>` + modelOptionsHTML;
        
        // Default P2 to the baseline model if it exists
        if (availableModels.length > 0) p2Select.value = availableModels[0].id;
        
        // Initialize Core State
        gameState = getInitialState();
        stateHistory = [JSON.parse(JSON.stringify(gameState))];
        currentHistoryIndex = 0;
        
        renderBoard();
        updateStatus();
        updateWinProbability();
        
        // Initialize Panels
        updateInfoButtons();
        
    } catch (err) {
        console.error("Critical: Failed to initialize models", err);
        statusText.textContent = "Error Loading Models";
    }
}

function updateInfoButtons() {
    p1InfoBtn.style.display = p1Select.value === "human" ? "none" : "block";
    p2InfoBtn.style.display = p2Select.value === "human" ? "none" : "block";
}

p1Select.addEventListener('change', updateInfoButtons);
p2Select.addEventListener('change', updateInfoButtons);

p1InfoBtn.addEventListener('click', () => showModelDetails(p1Select.value));
p2InfoBtn.addEventListener('click', () => showModelDetails(p2Select.value));
detailsCloseBtn.addEventListener('click', () => detailsModal.classList.add('hidden'));

// Static training/benchmark summaries shipped with the models (see backend/export_onnx.py)
let trainingInfoCache = null;
async function loadTrainingInfo() {
    if (trainingInfoCache) return trainingInfoCache;
    const get = async (f) => { try { return await (await fetch(`models/${f}`)).json(); } catch { return null; } };
    trainingInfoCache = { log: await get('training_log.json'), bench: await get('benchmark.json') };
    return trainingInfoCache;
}

// Exact parameter count of a CheckersNet (see backend/model.py)
function countParams(blocks, ch) {
    const convIn = 5 * ch * 9 + 2 * ch;              // 3x3 input conv (no bias) + batch norm
    const block = 2 * (ch * ch * 9 + 2 * ch);        // two 3x3 convs + batch norms
    const head = (ch * 64 * 128 + 128) + (128 + 1);  // FC 128 -> FC 1
    return convIn + blocks * block + 2 * head;
}

const row = (label, value) => `<tr><th>${label}</th><td>${value}</td></tr>`;
const pct = r => r ? `${r.W}-${r.D}-${r.L} (${Math.round((r.W + r.D / 2) / (r.W + r.D + r.L) * 100)}%)` : 'n/a';

async function showModelDetails(modelId) {
    const model = availableModels.find(m => m.id === modelId);
    if (!model) return;
    detailsTitle.textContent = model.name;

    if (modelId === 'bot_random') {
        detailsBody.innerHTML = `
            <div class="details-section-title">How it plays</div>
            <p style="color: var(--text-secondary); line-height: 1.5;">Picks a uniformly random legal move. It has no network and does no search, and serves as the weakest baseline.</p>`;
        detailsModal.classList.remove('hidden');
        return;
    }

    if (model.agent === 'heuristic') {
        const { bench } = await loadTrainingInfo();
        const r = bench && bench.results && bench.results[`heuristic_d${bench.bot_depth}`];
        detailsBody.innerHTML = `
            <div class="details-section-title">How it plays</div>
            <p style="color: var(--text-secondary); line-height: 1.5;">The same minimax search as the trained bots (depth ${SEARCH_DEPTH}, alpha-beta pruning, capture quiescence), but it scores positions with a hand-written formula instead of a neural network: man = 1, king = 1.5, small bonuses for the centre and for advancing, and a lead counts for more as the board empties. It has no training. It is the baseline the networks are measured against.</p>
            ${r ? `<div class="details-section-title">Benchmark (depth ${bench.bot_depth}, ${bench.games_per_pairing} games each, W-D-L)</div>
            <table class="details-table">
                ${row('vs Random', pct(r['Random']))}
                ${row('vs Piece-count Minimax d2', pct(r['Minimax d2']))}
                ${row('vs Piece-count Minimax d3', pct(r['Minimax d3']))}
                ${row('vs Piece-count Minimax d4', pct(r['Minimax d4']))}
            </table>` : ''}`;
        detailsModal.classList.remove('hidden');
        return;
    }

    const cfg = model.config;
    const { log, bench } = await loadTrainingInfo();
    const warm = log && log.warm_start;
    const iters = (log && log.iterations) || [];
    const selfPlayGames = iters.reduce((a, it) => a + it.games, 0);
    const results = bench && bench.results && bench.results[modelId];

    let html = `
        <div class="details-section-title">Neural Architecture</div>
        <table class="details-table">
            ${row('Type', 'Residual CNN, two value heads: P(Black wins), P(White wins)')}
            ${row('Residual Blocks', cfg.layers)}
            ${row('Channels per Block', cfg.channels)}
            ${row('Head', 'FC 128 → dropout → FC 1 → sigmoid (×2)')}
            ${row('Dropout Rate', cfg.dropout)}
            ${row('Parameters', countParams(cfg.layers, cfg.channels).toLocaleString())}
        </table>

        <div class="details-section-title">Training Hyperparameters</div>
        <table class="details-table">
            ${row('Optimizer', `AdamW, one-cycle schedule, peak LR ${cfg.lr}`)}
            ${row('Epochs', cfg.epochs)}
            ${row('Batch Size', cfg.batch_size)}
            ${row('Loss', 'Binary cross-entropy on each head, summed')}
            ${row('Targets', '50% game result + 50% material-based prior')}
        </table>

        <div class="details-section-title">Dataset & Generation</div>
        <table class="details-table">
            ${row('Training Positions', model.training_samples.toLocaleString() + ' (incl. colour-flipped copies)')}
            ${warm ? row('Warm-start Games', `${warm.games.toLocaleString()} (piece-count minimax, depth 3)`) : ''}
            ${iters.length ? row('Self-play Games', `${selfPlayGames.toLocaleString()} over ${iters.length} rounds (network minimax, depth 2)`) : ''}
        </table>

        <div class="details-section-title">Performance Metrics</div>
        <table class="details-table">
            ${row('Final Training Loss', model.final_train_loss.toFixed(4))}
            ${row('Final Validation Loss', model.final_val_loss.toFixed(4))}
        </table>`;

    if (results) {
        html += `
        <div class="details-section-title">Benchmark (depth ${bench.bot_depth}, ${bench.games_per_pairing} games each, W-D-L)</div>
        <table class="details-table">
            ${row('vs Random', pct(results['Random']))}
            ${row('vs Piece-count Minimax d2', pct(results['Minimax d2']))}
            ${row('vs Piece-count Minimax d3', pct(results['Minimax d3']))}
            ${row('vs Piece-count Minimax d4', pct(results['Minimax d4']))}
        </table>`;
    }

    detailsBody.innerHTML = html;
    detailsModal.classList.remove('hidden');
}

window.addEventListener('DOMContentLoaded', initializeApp);

function getInitialState() {
    const board = Array(8).fill(null).map(() => Array(8).fill(EMPTY));
    for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 8; c++) {
            if ((r + c) % 2 === 1) board[r][c] = P2;
        }
    }
    for (let r = 5; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            if ((r + c) % 2 === 1) board[r][c] = P1;
        }
    }
    return {
        board: board,
        current_player: P1,
        winner: null,
        move_count: 0
    };
}

function updateHistoryControls() {
    if (btnPrev && btnNext && btnCurrent) {
        btnPrev.disabled = currentHistoryIndex <= 0;
        btnNext.disabled = currentHistoryIndex >= stateHistory.length - 1;
        btnCurrent.disabled = currentHistoryIndex === stateHistory.length - 1;
    }
}

if (btnPrev) {
    btnPrev.addEventListener('click', () => {
        if (currentHistoryIndex > 0) {
            currentHistoryIndex--;
            gameState = JSON.parse(JSON.stringify(stateHistory[currentHistoryIndex]));
            updateHistoryControls();
            selectedPiece = null;
            renderBoard();
            updateStatus();
        }
    });
}

if (btnNext) {
    btnNext.addEventListener('click', () => {
        if (currentHistoryIndex < stateHistory.length - 1) {
            currentHistoryIndex++;
            gameState = JSON.parse(JSON.stringify(stateHistory[currentHistoryIndex]));
            updateHistoryControls();
            selectedPiece = null;
            renderBoard();
            updateStatus();
        }
    });
}

if (btnCurrent) {
    btnCurrent.addEventListener('click', () => {
        currentHistoryIndex = stateHistory.length - 1;
        gameState = JSON.parse(JSON.stringify(stateHistory[currentHistoryIndex]));
        updateHistoryControls();
        selectedPiece = null;
        renderBoard();
        updateStatus();
    });
}

tempSlider.addEventListener('input', (e) => tempValue.textContent = e.target.value);

if (moveLimitSlider) {
    moveLimitSlider.addEventListener('input', () => {
        moveLimitValue.innerText = moveLimitSlider.value;
        if (gameState) updateStatus();
    });
}
btnStart.addEventListener('click', startGame);
// Re-orient the board as soon as the players are changed
[p1Select, p2Select].forEach(sel => sel.addEventListener('change', () => { if (gameState) renderBoard(); }));

async function updateWinProbability() {
    if (!gameState) return;
    
    // The random mover has no evaluation of its own, so it gets no bar
    const hasView = v => v !== "human" && v !== "bot_random";
    const p1ModelId = hasView(p1Select.value) ? p1Select.value : null;
    const p2ModelId = hasView(p2Select.value) ? p2Select.value : null;
    
    // If both human, display evaluation from first model but only one bar
    if (!p1ModelId && !p2ModelId) {
        if (availableModels.length > 0) {
            await fetchEval(availableModels[0].id, p2ProbContainer, p2ProbText, p2ProbFill, p2ProbLabel, "Evaluation", null);
            p1ProbContainer.classList.add('hidden');
        }
        return;
    }

    if (p1ModelId) {
        p1ProbContainer.classList.remove('hidden');
        const modelName = availableModels.find(m => m.id === p1ModelId)?.name || "P1 Model";
        await fetchEval(p1ModelId, p1ProbContainer, p1ProbText, p1ProbFill, p1ProbLabel, `${modelName} (Black)`, P1);
    } else {
        p1ProbContainer.classList.add('hidden');
    }

    if (p2ModelId) {
        p2ProbContainer.classList.remove('hidden');
        const modelName = availableModels.find(m => m.id === p2ModelId)?.name || "P2 Model";
        await fetchEval(p2ModelId, p2ProbContainer, p2ProbText, p2ProbFill, p2ProbLabel, `${modelName} (White)`, P2);
    } else {
        p2ProbContainer.classList.add('hidden');
    }
}

// side = P1 or P2: the bar shows that bot's own chance of winning and fills
// up as it rises. side = null (two humans): a neutral Black-vs-White split.
async function fetchEval(modelId, container, textEl, fillEl, labelEl, labelText, side) {
    try {
        const payload = { state: gameState, model_id: modelId };
        const response = await apiFetch(`${API_URL}/win-probability`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        
        const data = await response.json();
        labelEl.textContent = labelText;
        
        // The endpoint returns win_probability from perspective of CURRENT player.
        // We want to map this purely to Red (P1) vs White (P2).
        let redAdvantage = data.win_probability;
        if (data.p_red !== undefined && data.p_red + data.p_white > 0) {
            // Two-headed model: split the bar by Red's share of the decisive outcomes
            redAdvantage = data.p_red / (data.p_red + data.p_white);
        } else if (gameState.current_player === P2) {
             redAdvantage = 1.0 - redAdvantage;
        }
        
        const redPct = Math.round(redAdvantage * 100);
        const whitePct = 100 - redPct;
        
        if (side === null) {
            fillEl.classList.remove('white-fill');
            textEl.textContent = `Black ${redPct}%  ·  White ${whitePct}%`;
            fillEl.style.width = `${redPct}%`;
        } else {
            const own = side === P1 ? redPct : whitePct;
            fillEl.classList.toggle('white-fill', side === P2);
            textEl.textContent = `${own}% to win`;
            fillEl.style.width = `${own}%`;
        }
        
    } catch (err) {
        console.error(`Failed to fetch win probability for ${modelId}`, err);
    }
}

async function startGame() {
    try {
        const response = await apiFetch(`${API_URL}/start`, { method: 'POST' });
        gameState = await response.json();
        
        stateHistory = [JSON.parse(JSON.stringify(gameState))];
        currentHistoryIndex = 0;
        updateHistoryControls();
        activeMatch = true;
        
        p1Select.disabled = true;
        p2Select.disabled = true;
        
        checkAndExecuteTurn();
    } catch (err) {
        console.error("Failed to start game:", err);
        statusText.textContent = "Server Error";
    }
}

async function checkAndExecuteTurn() {
    if (!activeMatch || !gameState || gameState.winner !== null) {
        updateStatus();
        p1Select.disabled = false;
        p2Select.disabled = false;
        return;
    }
    
    await fetchValidMoves();
    await updateWinProbability();
    renderBoard();
    updateStatus();

    if (gameState.winner !== null) {
        p1Select.disabled = false;
        p2Select.disabled = false;
        return;
    }

    const isP1Turn = gameState.current_player === P1;
    const currentConfig = isP1Turn ? p1Select.value : p2Select.value;
    
    if (currentConfig !== "human") {
        // It's a model's turn. The search runs on the page's main thread and
        // would freeze the slide animation, so let the last move finish first.
        await waitForMoveAnimation();
        requestModelMove(currentConfig);
    }
}

// Resolves once the piece slide started by renderBoard() has finished and the
// final frame has been painted.
function waitForMoveAnimation() {
    return new Promise(resolve => setTimeout(
        () => requestAnimationFrame(() => requestAnimationFrame(resolve)), SLIDE_MS + 40));
}

async function fetchValidMoves() {
    if (!gameState || gameState.winner !== null) return;
    try {
        const response = await apiFetch(`${API_URL}/valid-moves`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(gameState)
        });
        const data = await response.json();
        validMoves = data.moves;
        
        validDestinationsMap = {};
        for (const m of validMoves) {
            const startKey = `${m.start[0]},${m.start[1]}`;
            if (!validDestinationsMap[startKey]) {
                validDestinationsMap[startKey] = [];
            }
            validDestinationsMap[startKey].push(m);
        }
    } catch (err) {
        console.error("Failed to fetch valid moves:", err);
    }
}

function isBoardFlipped() {
    return p2Select.value === 'human' && p1Select.value !== 'human';
}

// The board's 64 cells are built once and then updated in place, so a move only
// touches the squares that changed (no full-board redraw / flash). A single
// moved piece slides from its old square to its new one; captured pieces fade.
let boardCells = null;        // boardCells[r][c] -> cell element (logical coordinates)
let boardBuiltFlipped = null; // orientation the cells were built for
let shownBoard = null;        // board currently drawn
const SLIDE_MS = 280;         // keep in sync with .piece.sliding in style.css

function buildBoardCells(flipped) {
    boardElement.innerHTML = '';
    boardCells = Array.from({ length: 8 }, () => new Array(8));
    for (let dr = 0; dr < 8; dr++) {
        for (let dc = 0; dc < 8; dc++) {
            const r = flipped ? 7 - dr : dr;
            const c = flipped ? 7 - dc : dc;
            const cell = document.createElement('div');
            cell.dataset.r = r;
            cell.dataset.c = c;
            if ((r + c) % 2 === 0) {
                cell.classList.add('cell', 'light');
            } else {
                cell.classList.add('cell', 'dark');
                // Only dark squares can contain pieces and be clicked
                cell.addEventListener('click', () => handleCellClick(r, c));
            }
            boardCells[r][c] = cell;
            boardElement.appendChild(cell);
        }
    }
    boardBuiltFlipped = flipped;
    shownBoard = null;
}

function makePiece(pieceVal) {
    const piece = document.createElement('div');
    piece.classList.add('piece');
    if (pieceVal === P1 || pieceVal === P1_KING) piece.classList.add('p1');
    if (pieceVal === P2 || pieceVal === P2_KING) piece.classList.add('p2');
    if (pieceVal === P1_KING || pieceVal === P2_KING) piece.classList.add('king');
    piece.dataset.v = pieceVal;
    return piece;
}

const isP1Piece = v => v === P1 || v === P1_KING;

// If exactly one piece moved between two boards, return its [from, to] squares.
function findMovedPiece(prev, next) {
    const from = [], to = [];
    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            const a = prev[r][c], b = next[r][c];
            if (a === b) continue;
            if (a !== EMPTY && b === EMPTY) from.push([r, c, a]);
            else if (a === EMPTY && b !== EMPTY) to.push([r, c, b]);
        }
    }
    if (to.length !== 1) return null;
    const mover = to[0];
    // The mover's own colour left exactly one square; other vacated squares are captures
    const own = from.filter(f => isP1Piece(f[2]) === isP1Piece(mover[2]));
    return own.length === 1 ? [own[0], mover] : null;
}

function renderBoard() {
    const flipped = isBoardFlipped();
    if (!boardCells || boardBuiltFlipped !== flipped) buildBoardCells(flipped);

    let allowedDestinations = [];
    if (selectedPiece) {
        const startKey = `${selectedPiece.r},${selectedPiece.c}`;
        if (validDestinationsMap[startKey]) {
            allowedDestinations = validDestinationsMap[startKey].map(m => `${m.end[0]},${m.end[1]}`);
        }
    }

    const board = gameState.board;
    const moved = shownBoard ? findMovedPiece(shownBoard, board) : null;
    let captures = 0;

    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            const cell = boardCells[r][c];
            if ((r + c) % 2 === 0) continue;
            cell.classList.toggle('highlight', allowedDestinations.includes(`${r},${c}`));

            const want = board[r][c];
            let piece = cell.querySelector('.piece:not(.captured)');
            const have = piece ? Number(piece.dataset.v) : EMPTY;
            if (have !== want) {
                if (piece) {
                    if (want === EMPTY && moved && !(moved[0][0] === r && moved[0][1] === c)) {
                        // Captured: fade out, then remove
                        const dying = piece;  // `piece` is reassigned below
                        dying.classList.add('captured');
                        captures++;
                        setTimeout(() => dying.remove(), 250);
                    } else {
                        piece.remove();
                    }
                }
                piece = want !== EMPTY ? makePiece(want) : null;
                if (piece) {
                    // A piece captured here a moment ago may still be fading out
                    cell.querySelectorAll('.piece.captured').forEach(el => el.remove());
                    cell.appendChild(piece);
                }
            }
            if (piece) {
                piece.classList.toggle('selected', !!(selectedPiece && selectedPiece.r === r && selectedPiece.c === c));
            }
        }
    }

    // Slide the moved piece from its old square to the new one
    if (moved) {
        const [[fr, fc], [tr, tc]] = moved;
        const piece = boardCells[tr][tc].querySelector('.piece:not(.captured)');
        const a = boardCells[fr][fc].getBoundingClientRect();
        const b = boardCells[tr][tc].getBoundingClientRect();
        if (piece) {
            piece.style.transition = 'none';
            piece.style.translate = `${a.left - b.left}px ${a.top - b.top}px`;
            piece.style.zIndex = 20;
            piece.getBoundingClientRect(); // apply the start position before animating
            piece.style.transition = '';
            piece.classList.add('sliding');
            piece.style.translate = '0px 0px';
            setTimeout(() => { piece.classList.remove('sliding'); piece.style.zIndex = ''; }, SLIDE_MS + 20);
        }
        // Sound as the piece lands
        const from = shownBoard[fr][fc], to = board[tr][tc];
        const promoted = (from === P1 || from === P2) && (to === P1_KING || to === P2_KING);
        setTimeout(() => Sounds.play({ captures, promoted }), SLIDE_MS - 60);
    }
    shownBoard = board.map(row => row.slice());
}

async function handleCellClick(r, c) {
    if (!gameState || gameState.winner !== null) return;
    
    // Disable moves while in history review mode
    if (currentHistoryIndex !== stateHistory.length - 1) return;
    
    const isP1Turn = gameState.current_player === P1;
    const currentConfig = isP1Turn ? p1Select.value : p2Select.value;
    
    // Validate human turn
    if(currentConfig !== "human") return;
    
    const pID = gameState.current_player;

    const pieceVal = gameState.board[r][c];
    
    // Selecting own piece
    if ((pID === P1 && (pieceVal === P1 || pieceVal === P1_KING)) || 
        (pID === P2 && (pieceVal === P2 || pieceVal === P2_KING))) {
            
        // Deselect if already selected
        if (selectedPiece && selectedPiece.r === r && selectedPiece.c === c) {
            selectedPiece = null;
            renderBoard();
            return;
        }

        selectedPiece = { r, c };
        renderBoard();
        return;
    }

    // Moving selected piece to empty dark square
    if (selectedPiece && pieceVal === EMPTY) {
        // Find the exact valid move
        const startKey = `${selectedPiece.r},${selectedPiece.c}`;
        const possibleMoves = validDestinationsMap[startKey] || [];
        
        const matchedMove = possibleMoves.find(m => m.end[0] === r && m.end[1] === c);
        
        if (matchedMove) {
             await attemptMove(matchedMove);
        } else {
             // Clicked an invalid empty square; deselect
             selectedPiece = null;
             renderBoard();
        }
    }
}

async function attemptMove(moveObj) {
    const movePayload = {
        state: gameState,
        move: moveObj
    };

    try {
        const response = await apiFetch(`${API_URL}/move`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(movePayload)
        });

        if (!response.ok) {
            console.warn("Invalid move");
            selectedPiece = null;
            renderBoard();
            return;
        }

        gameState = await response.json();
        stateHistory.push(JSON.parse(JSON.stringify(gameState)));
        currentHistoryIndex = stateHistory.length - 1;
        updateHistoryControls();
        
        selectedPiece = null;
        checkAndExecuteTurn();
    } catch (err) {
        console.error("Move request failed", err);
    }
}

async function requestModelMove(modelId) {
    loadingOverlay.classList.remove('hidden');
    statusText.textContent = "Model is thinking...";
    
    const temperature = parseFloat(tempSlider.value);
    const searchDepth = SEARCH_DEPTH;
    
    try {
        const payload = { 
            state: gameState, 
            temperature: temperature,
            model_id: modelId,
            search_depth: searchDepth
        };
        const response = await apiFetch(`${API_URL}/model-move`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) throw new Error("Model move failed");

        const data = await response.json();
        gameState = data.new_state;
        
        stateHistory.push(JSON.parse(JSON.stringify(gameState)));
        currentHistoryIndex = stateHistory.length - 1;
        updateHistoryControls();
        
        // Minor delay for better UX
        setTimeout(async () => {
            loadingOverlay.classList.add('hidden');
            checkAndExecuteTurn();
        }, 500);

    } catch (err) {
        console.error("Model AI error", err);
        loadingOverlay.classList.add('hidden');
        statusText.textContent = "Model Error";
        // Re-enable UI
        p1Select.disabled = false;
        p2Select.disabled = false;
        activeMatch = false; 
    }
}

function updateStatus() {
    let prefix = currentHistoryIndex !== stateHistory.length - 1 ? "[REVIEW] " : "";
    
    if (gameState.winner !== null) {
        if (gameState.winner === P1) {
            statusText.innerText = prefix + "Game Over - Black Wins! 🏆";
            statusText.style.color = "var(--text-primary)";
        } else if (gameState.winner === P2) {
            statusText.innerText = prefix + "Game Over - White Wins! 🤖";
            statusText.style.color = "var(--text-primary)";
        } else if (gameState.winner === 0) {
            statusText.innerText = prefix + "Game Over - Draw (Move Limit)";
            statusText.style.color = "var(--text-secondary)";
        }
    } else if (gameState.move_count >= parseInt(moveLimitSlider.value)) {
        gameState.winner = 0; 
        statusText.innerText = prefix + "Game Over - Draw (Move Limit)";
        statusText.style.color = "var(--text-secondary)";
    } else {
        const turn = gameState.current_player === P1 ? "Black" : "White";
        const msg = activeMatch ? `${turn}'s Turn` : "Ready to Play";
        statusText.innerText = prefix + msg;
        statusText.style.color = "var(--text-secondary)";
    }
    
    if (moveCounterDisplay) {
        moveCounterDisplay.innerText = `Moves: ${gameState.move_count || 0}/${moveLimitSlider.value}`;
    }
}

// Sound toggle; audio can only start after the first click on the page
const soundBtn = document.getElementById('btn-sound');
function refreshSoundBtn() {
    const m = Sounds.isMuted();
    soundBtn.textContent = m ? '🔇' : '🔊';
    soundBtn.title = m ? 'Sound off (click to turn on)' : 'Sound on (click to mute)';
    soundBtn.setAttribute('aria-label', soundBtn.title);
}
soundBtn.addEventListener('click', () => {
    Sounds.setMuted(!Sounds.isMuted());
    refreshSoundBtn();
    Sounds.play();
});
document.addEventListener('pointerdown', () => Sounds.unlock(), { once: true });
refreshSoundBtn();
