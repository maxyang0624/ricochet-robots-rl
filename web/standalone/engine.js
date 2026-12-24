// Does the work of web/server.py inside the page: the rules, the agent's look-ahead and the
// exact solver. The page still "asks the server", but its requests are answered here.
// Background workers do the heavy part (engine.c), so the page stays responsive.
{
const N = 16, CELLS = 256, ACTIONS = 16, LINES = 64, MAX_MOVES = 20, STEP = [-N, N, -1, 1], OPPOSITE = [1, 0, 3, 2];
const MIDDLE = [119, 120, 135, 136];
const range = n => Array.from({length: n}, (_, i) => i);

// --- The rules, as in ricochet/game.py. walls: a number per cell, bit d for direction d ---

function slide(walls, robots, action) { // where the robot stops
  const d = action % 4;
  let cell = robots[action >> 2];
  while (!(walls[cell] >> d & 1) && !robots.includes(cell + STEP[d])) cell += STEP[d];
  return cell;
}

const move = (walls, robots, action) => robots.with(action >> 2, slide(walls, robots, action));

function newBoard() {
  const walls = Array(CELLS).fill(0), random = (low, high) => low + Math.floor(Math.random() * (high - low));
  const add = (cell, d) => { walls[cell] |= 1 << d; walls[cell + STEP[d]] |= 1 << OPPOSITE[d]; };
  for (let i = 0; i < N; i++) { walls[i] |= 1; walls[CELLS - N + i] |= 2; walls[i * N] |= 4; walls[i * N + N - 1] |= 8; }
  MIDDLE.forEach((cell, i) => { add(cell, i >> 1); add(cell, 2 + i % 2); });
  for (const [low, high] of [[1, 7], [8, 14]]) for (const line of [0, N - 1]) { // one wall in each half of each edge
    add(line * N + random(low, high), 3);
    add(random(low, high) * N + line, 1);
  }
  const far = (a, b, by) => Math.abs((a >> 4) - (b >> 4)) > by || Math.abs(a % N - b % N) > by;
  let free = range(CELLS).filter(c => c >> 4 > 0 && c >> 4 < N - 1 && c % N > 0 && c % N < N - 1 && MIDDLE.every(m => c !== m && far(c, m, 1)));
  const corners = range(17).map(k => { // one corner of each shape in each quarter, then one anywhere
    const choice = free.filter(c => k === 16 || (c >> 7) * 2 + (c % N >> 3) === k >> 2);
    const cell = choice[random(0, choice.length)], shape = k < 16 ? k % 4 : random(0, 4);
    add(cell, shape >> 1);
    add(cell, 2 + shape % 2);
    free = free.filter(c => far(c, cell, 1));
    return cell;
  });
  const target = corners[random(0, 17)], robots = [];
  while (robots.length < 4) {
    const cell = random(0, CELLS);
    if (cell !== target && !MIDDLE.includes(cell) && !robots.includes(cell)) robots.push(cell);
  }
  return {walls, corners, robots, target};
}

// --- The workers ---

function worker() { // runs on its own, so it can use nothing from outside
  const STACK = 1 << 20, WEIGHTS = STACK;
  let run, memory, at;
  onmessage = async ({data}) => {
    try {
      if (data.engine) {
        const size = data.weights.byteLength;
        at = {walls: WEIGHTS + size, robots: WEIGHTS + size + 1024, out: WEIGHTS + size + 1040, scratch: WEIGHTS + size + 1120};
        at.free = at.scratch + (1 << 18);
        memory = new WebAssembly.Memory({initial: Math.ceil(at.free / 65536)});
        new Float32Array(memory.buffer, WEIGHTS).set(data.weights);
        run = (await WebAssembly.instantiate(data.engine, {env: {
          __linear_memory: memory,
          __stack_pointer: new WebAssembly.Global({value: "i32", mutable: true}, STACK),
          __indirect_function_table: new WebAssembly.Table({initial: 0, element: "anyfunc"}),
        }})).exports;
        return postMessage({});
      }
      const {walls, robots, target, limit} = data;
      const put = (bytes, to) => new Uint8Array(memory.buffer).set(bytes, to);
      if (limit) { // the exact solver
        put(walls.flatMap(w => [w & 1, w >> 1 & 1, w >> 2 & 1, w >> 3 & 1]), at.walls);
        put(robots, at.robots);
        const start = performance.now(), length = run.shortest(at.walls, at.robots, target, limit, 3e6, at.out, at.free);
        const ms = performance.now() - start;
        return postMessage({result: {length, ms, route: Array.from(new Uint8Array(memory.buffer, at.out, Math.max(length, 0)))}});
      }
      put(walls, at.walls);
      postMessage({result: robots.map(r => {
        put(r, at.robots);
        run.evaluate(WEIGHTS, at.walls, at.robots, target, at.out, at.scratch);
        return Array.from(new Float32Array(memory.buffer, at.out, 17));
      })});
    } catch (error) { postMessage({error: String(error)}); }
  };
}

const bytes = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));

function halves(raw) { // 16-bit floats to normal ones
  const view = new DataView(raw.buffer);
  return Float32Array.from({length: raw.length / 2}, (_, i) => {
    const h = view.getUint16(2 * i, true), power = h >> 10 & 31, rest = h & 1023;
    return (h >> 15 ? -1 : 1) * (power ? 2 ** (power - 15) * (1 + rest / 1024) : 2 ** -24 * rest);
  });
}

const idle = [], waiting = [];

function next() {
  while (idle.length && waiting.length) {
    const {job, signal, done, failed} = waiting.shift();
    if (signal?.aborted) { failed(new Error("stopped")); continue; }
    const w = idle.pop();
    w.onmessage = ({data}) => { idle.push(w); next(); data.error ? failed(new Error(data.error)) : done(data.result); };
    w.postMessage(job);
  }
}

const ask = (job, signal) => new Promise((done, failed) => { waiting.push({job, signal, done, failed}); next(); });

const ready = (async () => {
  const engine = await WebAssembly.compile(bytes("ENGINE")), weights = halves(bytes("WEIGHTS"));
  const url = URL.createObjectURL(new Blob([`(${worker})()`], {type: "text/javascript"}));
  const count = Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 1)); // leave one for the page
  await Promise.all(range(count).map(() => new Promise((done, failed) => {
    const w = new Worker(url);
    w.onerror = () => failed(new Error("no worker"));
    w.onmessage = ({data}) => { if (data.error) return failed(new Error(data.error)); idle.push(w); done(); };
    w.postMessage({engine, weights});
  })));
})();
ready.catch(() => {}); // reported when the agent is asked

async function network(walls, positions, target, signal) { // 16 scores and a value for each position
  const parts = range(Math.ceil(positions.length / 4)).map(i => positions.slice(4 * i, 4 * i + 4));
  return (await Promise.all(parts.map(robots => ask({walls, robots, target}, signal)))).flat();
}

// --- The agent, as in ricochet/search.py and web/server.py ---

const code = ([blue, ...others]) => others.sort((a, b) => a - b).reduce((sum, c) => sum * CELLS + c, blue); // swapping blockers changes nothing

async function lookAhead(walls, robots, target, signal) {
  const seen = new Set([code(robots)]);
  let lines = [{robots, route: []}];
  for (let k = 0; k < MAX_MOVES && lines.length; k++) {
    const found = new Map();
    for (const line of lines) for (let action = 0; action < ACTIONS; action++) {
      const after = move(walls, line.robots, action), key = code(after);
      if (seen.has(key)) continue;
      seen.add(key);
      found.set(key, {robots: after, route: [...line.route, action]});
    }
    lines = [...found].sort((a, b) => a[0] - b[0]).map(entry => entry[1]); // the same order as search.py
    const solved = lines.findLast(line => line.robots[0] === target);
    if (solved) return [solved.route, "solved"];
    const out = await network(walls, lines.map(line => line.robots), target, signal);
    lines = lines.map((line, i) => ({...line, worth: out[i][ACTIONS]})).sort((a, b) => b.worth - a.worth).slice(0, LINES);
  }
  return [[], "not_found"];
}

async function bestGuess(walls, robots, target, signal) {
  const route = [], seen = new Set([robots.join()]);
  while (route.length < MAX_MOVES) {
    const scores = (await network(walls, [robots], target, signal))[0].slice(0, ACTIONS);
    route.push(scores.indexOf(Math.max(...scores)));
    robots = move(walls, robots, route.at(-1));
    if (robots[0] === target) return [route, "solved"];
    if (seen.has(robots.join())) return [route, "loop"]; // it has no memory, so it would now repeat itself
    seen.add(robots.join());
  }
  return [route, "move_limit"];
}

async function solve({walls, robots, target, mode}, signal) {
  if (robots[0] === target) return {already_solved: true};
  await ready;
  const start = performance.now();
  const [route, result] = await (mode === "look_ahead" ? lookAhead : bestGuess)(walls, robots, target, signal);
  const ms = performance.now() - start, exact = await ask({walls, robots, target, limit: MAX_MOVES}, signal);
  const steps = actions => {
    let now = robots;
    return actions.map(action => {
      now = move(walls, now, action);
      return {robot: action >> 2, direction: action % 4, to: now[action >> 2]};
    });
  };
  return {already_solved: false, max_moves: MAX_MOVES, agent: {result, route: steps(route), ms},
    solver: {result: exact.length >= 0 ? "solved" : exact.length === -1 ? "too_long" : "gave_up",
      moves: exact.length >= 0 ? exact.length : null, route: steps(exact.route), ms: exact.ms}};
}

// --- Answering the page ---

const answers = {
  "/api/board": newBoard,
  "/api/landings": ({walls, robots}) => ({landings: range(4).map(r => range(4).map(d => slide(walls, robots, 4 * r + d)))}),
  "/api/solve": solve,
};

window.fetch = async (url, {body, signal} = {}) => {
  try {
    const data = await answers[url](body && JSON.parse(body), signal);
    return {ok: true, json: async () => data};
  } catch (error) {
    if (signal?.aborted) throw error;
    console.error(error);
    return {ok: false, json: async () => ({error: "The agent can't run in this browser. Try an up-to-date Chrome, Firefox, Edge or Safari."})};
  }
};
}
