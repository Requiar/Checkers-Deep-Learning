// Checks that frontend/engine.js follows exactly the same rules as backend/checkers_logic.py.
// Usage: python -m tests.gen_parity_games > /tmp/games.json && node tests/js_parity.mjs /tmp/games.json
import fs from 'fs';
import vm from 'vm';
const ctx = {};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(new URL('../frontend/engine.js', import.meta.url), 'utf8') + '\nthis.CheckersEnv = CheckersEnv; this.heuristicEval = heuristicEval;', ctx);
const games = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const key = m => `${m.start}>${m.end}|${(m.jumps || []).map(String).sort().join(';')}`;
let positions = 0;
for (const game of games) {
  const env = new ctx.CheckersEnv();
  for (const step of game) {
    const js = env.validMoves().map(key).sort();
    const py = step.moves.map(key).sort();
    if (JSON.stringify(js) !== JSON.stringify(py)) throw new Error(`move mismatch at ply ${env.move_count}`);
    if (Math.abs(ctx.heuristicEval(env) - step.heur) > 1e-9) throw new Error('heuristic mismatch');
    env.makeMove(step.moves[step.pick]);
    if (env.winner !== step.winner_after || env.no_progress !== step.no_progress_after) throw new Error('state mismatch');
    positions++;
  }
}
console.log(`OK: ${games.length} games, ${positions} positions identical`);
