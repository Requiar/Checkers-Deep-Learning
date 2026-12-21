// Checks frontend/engine.js minimax + quiescence gives the same root scores as Python.
// Usage: python -m tests.search_parity > /tmp/s.json && node tests/js_search_parity.mjs /tmp/s.json
import fs from 'fs';
import vm from 'vm';
const ctx = {};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(new URL('../frontend/engine.js', import.meta.url), 'utf8') +
  '\nthis.CheckersEnv = CheckersEnv; this.minimax = minimax; this.RED = RED;', ctx);
const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
for (const c of cases) {
  const env = new ctx.CheckersEnv(c.state);
  const sign = env.current_player === ctx.RED ? 1 : -1;
  const js = [];
  for (const m of env.validMoves()) {
    const ch = env.clone(); ch.makeMove(m);
    js.push(sign * await ctx.minimax(ch, 2, -Infinity, Infinity, null, 1));
  }
  js.forEach((s, i) => { if (Math.abs(s - c.scores[i]) > 1e-6) throw new Error(`score mismatch ${s} vs ${c.scores[i]}`); });
}
console.log(`OK: ${cases.length} positions, root scores identical`);
