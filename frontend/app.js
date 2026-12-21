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
const btnTourney = document.getElementById('btn-tourney');
const p1Select = document.getElementById('p1-select');
const p2Select = document.getElementById('p2-select');
const legendP1Text = document.getElementById('legend-p1-text');
const legendP2Text = document.getElementById('legend-p2-text');
const tempSlider = document.getElementById('temperature-slider');
const tempValue = document.getElementById('temp-value');
const depthSlider = document.getElementById('depth-slider');
const depthValue = document.getElementById('depth-value');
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

// Tourney Modal Elements
const tourneyModal = document.getElementById('tourney-modal');
const tCloseBtn = document.getElementById('t-close-btn');
const tGamesInput = document.getElementById('t-games');
const tMovesInput = document.getElementById('t-moves');
const tDepthInput = document.getElementById('t-depth');
const tTempInput = document.getElementById('t-temp');
const tGamesVal = document.getElementById('t-games-val');
const tMovesVal = document.getElementById('t-moves-val');
const tDepthVal = document.getElementById('t-depth-val');
const tTempVal = document.getElementById('t-temp-val');
const tStartBtn = document.getElementById('t-start-btn');
const tResetBtn = document.getElementById('t-reset-btn');
const tStatus = document.getElementById('t-status');
const tProgressLog = document.getElementById('t-progress-log');
const tStandingsBody = document.getElementById('t-standings-body');

let tourneyActive = false;
let tourneyStopped = false;
let abortController = null; // AbortController for cancelling in-flight tournament fetches
let modelRecords = {}; // { model_id: { w:0, l:0, d:0, elo:1000 } }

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
            modelOptionsHTML += `<option value="${model.id}">${model.name} (Elo: ${Math.round(model.elo)})</option>`;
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
        initTourneyRecords();
        renderStandings();
        updateInfoButtons();
        populateTourneyCheckboxes();
        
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

function showModelDetails(modelId) {
    const model = availableModels.find(m => m.id === modelId);
    if (!model) return;

    detailsTitle.textContent = model.name;
    
    let html = `
        <div class="details-section-title">Neural Architecture</div>
        <table class="details-table">
            <tr><th>Hidden Layers</th><td>${model.config.layers}</td></tr>
            <tr><th>Channels per Layer</th><td>${model.config.channels}</td></tr>
            <tr><th>Dropout Rate</th><td>${model.config.dropout}</td></tr>
        </table>

        <div class="details-section-title">Training Hyperparameters</div>
        <table class="details-table">
            <tr><th>Learning Rate</th><td>${model.config.lr}</td></tr>
            <tr><th>Discount Factor (γ)</th><td>${model.config.discount}</td></tr>
            <tr><th>Epochs</th><td>${model.config.epochs}</td></tr>
        </table>
        
        <div class="details-section-title">Dataset & Generation</div>
        <table class="details-table">
            <tr><th>Training Samples</th><td>${model.training_samples.toLocaleString()}</td></tr>
            <tr><th>Self-Play Games</th><td>${model.config.num_games}</td></tr>
            <tr><th>Minimax Depth (Training)</th><td>${model.config.gen_depth}</td></tr>
        </table>

        <div class="details-section-title">Performance Metrics</div>
        <table class="details-table">
            <tr><th>Final Training Loss</th><td>${model.final_train_loss.toFixed(6)}</td></tr>
            <tr><th>Final Validation Loss</th><td>${model.final_val_loss.toFixed(6)}</td></tr>
        </table>
    `;
    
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

function initTourneyRecords() {
    availableModels.forEach(m => {
        if (!modelRecords[m.id]) {
            modelRecords[m.id] = { name: m.name, w: 0, l: 0, d: 0, elo: Math.round(m.elo) };
        } else {
            modelRecords[m.id].elo = Math.round(m.elo);
        }
    });
}

function populateTourneyCheckboxes() {
    const container = document.getElementById('t-model-checkboxes');
    if (!container) return;
    container.innerHTML = '';
    availableModels.forEach(model => {
        const label = document.createElement('label');
        label.style.cssText = 'display:flex; align-items:center; gap:0.5rem; font-size:0.85rem; color:var(--text-primary); cursor:pointer;';
        label.innerHTML = `
            <input type="checkbox" data-model-id="${model.id}" checked
                style="width:14px; height:14px; accent-color: var(--secondary-color); cursor:pointer;">
            <span>${model.name}</span>
        `;
        container.appendChild(label);
    });
}

function renderStandings() {
    // Sort by Elo descending
    const sorted = Object.entries(modelRecords).sort((a, b) => b[1].elo - a[1].elo);
    tStandingsBody.innerHTML = '';
    
    sorted.forEach(([id, data], index) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td>#${index + 1}</td>
            <td style="color: #ffcc33; font-weight: 600;">${data.name}</td>
            <td style="font-weight: bold;">${data.elo}</td>
            <td><span style="color:#e8e8e8">${data.w}</span> - <span style="color:#a0a0a0">${data.l}</span> - <span style="color:#606060">${data.d}</span></td>
        `;
        tStandingsBody.appendChild(tr);
    });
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
if (depthSlider) {
    depthSlider.addEventListener('input', () => {
        depthValue.innerText = depthSlider.value;
    });
}

if (moveLimitSlider) {
    moveLimitSlider.addEventListener('input', () => {
        moveLimitValue.innerText = moveLimitSlider.value;
        if (gameState) updateStatus();
    });
}
tGamesInput.addEventListener('input', (e) => tGamesVal.textContent = e.target.value);
tMovesInput.addEventListener('input', (e) => tMovesVal.textContent = e.target.value);
tDepthInput.addEventListener('input', (e) => tDepthVal.textContent = e.target.value);
tTempInput.addEventListener('input', (e) => tTempVal.textContent = e.target.value);

btnTourney.addEventListener('click', () => {
    tourneyModal.classList.remove('hidden');
});

tCloseBtn.addEventListener('click', () => {
    if(!tourneyActive) tourneyModal.classList.add('hidden');
});

tResetBtn.addEventListener('click', async () => {
    if(tourneyActive) return;
    try {
        await apiFetch(`${API_URL}/reset-elos`, { method: 'POST' });
        tProgressLog.textContent = "Elo Rankings have been factory reset.";
        modelRecords = {}; // Force wipe
        await initializeApp();
    } catch (e) {
        console.error(e);
    }
});

tStartBtn.addEventListener('click', () => {
    if (tourneyActive) {
        tourneyStopped = true;
        if (abortController) abortController.abort(); // Cancel the in-flight fetch immediately
    } else {
        startLiveTournament();
    }
});
btnStart.addEventListener('click', startGame);

async function updateWinProbability() {
    if (!gameState) return;
    
    const p1ModelId = p1Select.value !== "human" ? p1Select.value : null;
    const p2ModelId = p2Select.value !== "human" ? p2Select.value : null;
    
    // If both human, display evaluation from first model but only one bar
    if (!p1ModelId && !p2ModelId) {
        if (availableModels.length > 0) {
            await fetchEval(availableModels[0].id, p2ProbContainer, p2ProbText, p2ProbFill, p2ProbLabel, "Evaluation");
            p1ProbContainer.classList.add('hidden');
        }
        return;
    }

    if (p1ModelId) {
        p1ProbContainer.classList.remove('hidden');
        const modelName = availableModels.find(m => m.id === p1ModelId)?.name || "P1 Model";
        await fetchEval(p1ModelId, p1ProbContainer, p1ProbText, p1ProbFill, p1ProbLabel, `${modelName}'s View`);
    } else {
        p1ProbContainer.classList.add('hidden');
    }

    if (p2ModelId) {
        p2ProbContainer.classList.remove('hidden');
        const modelName = availableModels.find(m => m.id === p2ModelId)?.name || "P2 Model";
        await fetchEval(p2ModelId, p2ProbContainer, p2ProbText, p2ProbFill, p2ProbLabel, `${modelName}'s View`);
    } else {
        p2ProbContainer.classList.add('hidden');
    }
}

async function fetchEval(modelId, container, textEl, fillEl, labelEl, labelText) {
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
        
        textEl.textContent = `${redPct}% / ${whitePct}%`;
        fillEl.style.width = `${redPct}%`;
        
    } catch (err) {
        console.error(`Failed to fetch win probability for ${modelId}`, err);
    }
}

async function startLiveTournament() {
    if (availableModels.length < 2) {
        alert("Not enough models to run a tournament.");
        return;
    }
    
    tourneyActive = true;
    tourneyStopped = false;
    abortController = new AbortController();
    tStartBtn.textContent = "Stop";
    tStartBtn.style.background = "#333333";
    tResetBtn.disabled = true;
    tCloseBtn.disabled = true;
    tStatus.textContent = "RUNNING";
    tStatus.style.color = "#d4a843";
    
    const gamesPerPair = parseInt(tGamesInput.value);
    const maxMoves = parseInt(tMovesInput.value);
    const depth = parseInt(tDepthInput.value);
    const temp = parseFloat(tTempInput.value);
    
    // Build schedule from only the checked models
    const checkboxes = document.querySelectorAll('#t-model-checkboxes input[type=checkbox]');
    const selectedIds = Array.from(checkboxes)
        .filter(cb => cb.checked)
        .map(cb => cb.dataset.modelId);
    const selectedModels = availableModels.filter(m => selectedIds.includes(m.id));

    if (selectedModels.length < 2) {
        alert("Please select at least 2 models for the tournament.");
        tourneyActive = false;
        tStartBtn.textContent = "Start Stream";
        tStartBtn.style.background = '';
        tResetBtn.disabled = false;
        tCloseBtn.disabled = false;
        tStatus.textContent = "IDLE";
        return;
    }

    // Generate schedule
    let schedule = [];
    for (let i = 0; i < selectedModels.length; i++) {
        for (let j = i + 1; j < selectedModels.length; j++) {
            for (let g = 0; g < gamesPerPair; g++) {
                if (g % 2 === 0) schedule.push([selectedModels[i].id, selectedModels[j].id]);
                else schedule.push([selectedModels[j].id, selectedModels[i].id]);
            }
        }
    }
    
    const totalGames = schedule.length;
    let gamesPlayed = 0;
    
    for (const [model1Id, model2Id] of schedule) {
        if (tourneyStopped) break;
        gamesPlayed++;
        const n1 = modelRecords[model1Id].name;
        const n2 = modelRecords[model2Id].name;
        
        tProgressLog.innerHTML = `Match <span style="color:#00f2fe">${gamesPlayed}</span> of ${totalGames}<br><strong>${n1}</strong> vs <strong>${n2}</strong>...`;
        
        const payload = {
            model1_id: model1Id,
            model2_id: model2Id,
            search_depth: depth,
            temperature: temp,
            max_moves: maxMoves
        };
        
        try {
            const response = await apiFetch(`${API_URL}/simulate-match`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
                signal: abortController.signal // Allow this fetch to be cancelled
            });
            const data = await response.json();
            
            // Record outcomes locally
            if (data.winner_id === model1Id) {
                modelRecords[model1Id].w += 1;
                modelRecords[model2Id].l += 1;
            } else if (data.winner_id === model2Id) {
                modelRecords[model2Id].w += 1;
                modelRecords[model1Id].l += 1;
            } else {
                modelRecords[model1Id].d += 1;
                modelRecords[model2Id].d += 1;
            }
            
            // Update live elos
            modelRecords[model1Id].elo = Math.round(data.new_elo_1);
            modelRecords[model2Id].elo = Math.round(data.new_elo_2);
            
            renderStandings();
            
        } catch (e) {
            if (e.name === 'AbortError') {
                // User clicked Stop — exit cleanly without logging an error
                break;
            }
            console.error("Match failed:", e);
            tProgressLog.textContent = "Error simulating match. Discarding.";
        }
    }
    
    const label = tourneyStopped 
        ? `Tournament Stopped after ${gamesPlayed - 1} of ${totalGames} games.` 
        : `Tournament Complete! Simulated ${totalGames} games.`;
    tProgressLog.innerHTML = `<strong>${label}</strong>`;
    tStatus.textContent = tourneyStopped ? "STOPPED" : "FINISHED";
    tStatus.style.color = "#c0392b";
    
    // Re-enable UI
    tourneyActive = false;
    tStartBtn.disabled = false;
    tStartBtn.textContent = "Start Stream";
    tStartBtn.style.background = '';
    tResetBtn.disabled = false;
    tCloseBtn.disabled = false;
    
    // Refresh the main app combo boxes
    await initializeApp();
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
        // It's a model's turn
        requestModelMove(currentConfig);
    }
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

function renderBoard() {
    boardElement.innerHTML = '';

    let allowedDestinations = [];
    if (selectedPiece) {
        const startKey = `${selectedPiece.r},${selectedPiece.c}`;
        if (validDestinationsMap[startKey]) {
            allowedDestinations = validDestinationsMap[startKey].map(m => `${m.end[0]},${m.end[1]}`);
        }
    }

    // Always render with Red at the bottom (Standard Orientation)
    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            
            const cell = document.createElement('div');
            cell.dataset.r = r;
            cell.dataset.c = c;
            
            // Checkerboard pattern
            if ((r + c) % 2 === 0) {
                cell.classList.add('cell', 'light');
            } else {
                cell.classList.add('cell', 'dark');
                
                // Highlight if it's a valid destination for the selected piece
                if (allowedDestinations.includes(`${r},${c}`)) {
                     cell.classList.add('highlight');
                }
                
                // Only dark squares can contain pieces and be clicked
                cell.addEventListener('click', () => handleCellClick(r, c));
            }

            const pieceVal = gameState.board[r][c];
            if (pieceVal !== EMPTY) {
                const piece = document.createElement('div');
                piece.classList.add('piece');
                piece.classList.add('anim-enter');
                
                // Color mapping
                if (pieceVal === P1 || pieceVal === P1_KING) piece.classList.add('p1');
                if (pieceVal === P2 || pieceVal === P2_KING) piece.classList.add('p2');
                if (pieceVal === P1_KING || pieceVal === P2_KING) piece.classList.add('king');

                if (selectedPiece && selectedPiece.r === r && selectedPiece.c === c) {
                    piece.classList.add('selected');
                }

                cell.appendChild(piece);
            }

            boardElement.appendChild(cell);
        }
    }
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
    const searchDepth = parseInt(depthSlider.value);
    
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
