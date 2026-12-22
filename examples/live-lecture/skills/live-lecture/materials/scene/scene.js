// Draws a scene from its description and shows the state the lecture has reached.
// The host computes every step's whole state, so any step can be shown first.
(() => {
  const data = JSON.parse(document.getElementById("scene-data").textContent);
  const root = document.getElementById("scene");
  const MARKS = ["is-active", "is-changed", "is-ok", "is-err", "is-pointer", "is-empty"];
  const rendered = data.rendered ?? {};
  const plain = data.plain ?? {};
  const setRich = (element, text) => {
    const html = rendered[text];
    if (html && element.namespaceURI !== SVG) element.innerHTML = html;
    else element.textContent = plain[text] ?? text;
  };
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) setRich(element, text);
    return element;
  };
  const parts = new Map();
  const boxes = new Map();
  const cell = (id, label, note) => {
    const element = make("div", "mem-cell");
    if (label) element.append(make("span", "cell-name", label));
    element.append(make("span", "val"));
    if (note) element.append(make("span", "cell-addr", note));
    parts.set(id, element);
    return element;
  };

  const SVG = "http://www.w3.org/2000/svg";
  const drawn = (tag, attributes, text) => {
    const element = document.createElementNS(SVG, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (text !== undefined) element.textContent = plain[text] ?? text;
    return element;
  };
  // A graph: vertices where the host placed them, edges between, drawn in its own units and
  // scaled with the rest of the scene. A vertex is a part like a box of one value, so points
  // write to it and mark it the same way; its value stands under its circle.
  const joins = new Map();
  if (data.scene.graph) {
    const graph = data.scene.graph;
    const R = 24, PAD_X = 46, PAD_TOP = 34, PAD_BOTTOM = 52;
    const tall = graph.shape === "ring" ? 260 : graph.shape === "tree" ? 230 : 210;
    const WIDTH = 500, HEIGHT = tall + PAD_TOP + PAD_BOTTOM;
    const at = new Map(graph.nodes.map((node) => [node.id, [
      PAD_X + node.at[0] * (WIDTH - 2 * PAD_X), PAD_TOP + node.at[1] * tall,
    ]]));
    const picture = drawn("svg", { class: "scene-graph", viewBox: `0 0 ${WIDTH} ${HEIGHT}`, width: WIDTH, height: HEIGHT });
    const both = new Set(graph.edges.map((edge) => edge.id));
    for (const edge of graph.edges) {
      const [x1, y1] = at.get(edge.from), [x2, y2] = at.get(edge.to);
      const length = Math.hypot(x2 - x1, y2 - y1) || 1;
      const ux = (x2 - x1) / length, uy = (y2 - y1) / length;
      // Two edges between the same pair, one each way, bow apart so that both can be read.
      let bow = both.has(`${edge.to}-${edge.from}`) ? 16 : 0;
      // A straight line that would run through another vertex bows around it.
      for (const [id, [cx, cy]] of at) {
        if (id === edge.from || id === edge.to) continue;
        const along = (cx - x1) * ux + (cy - y1) * uy;
        const off = (cx - x1) * -uy + (cy - y1) * ux;
        if (along > 0 && along < length && Math.abs(off) < R + 10) bow = off > 0 ? -(R + 34) * 2 : (R + 34) * 2;
      }
      const sx = x1 + ux * R, sy = y1 + uy * R;
      const ex = x2 - ux * (R + (graph.directed ? 4 : 0)), ey = y2 - uy * (R + (graph.directed ? 4 : 0));
      const mx = (sx + ex) / 2 - uy * bow, my = (sy + ey) / 2 + ux * bow;
      const group = drawn("g", { class: "graph-edge" });
      group.append(drawn("path", { d: `M ${sx} ${sy} Q ${mx} ${my} ${ex} ${ey}` }));
      if (graph.directed) {
        const hx = ex - mx, hy = ey - my, h = Math.hypot(hx, hy) || 1;
        const ax = hx / h, ay = hy / h;
        group.append(drawn("path", {
          class: "graph-tip",
          d: `M ${ex - ax * 11 - ay * 6} ${ey - ay * 11 + ax * 6} L ${ex} ${ey} L ${ex - ax * 11 + ay * 6} ${ey - ay * 11 - ax * 6}`,
        }));
      }
      if (edge.label) {
        // Beside the middle of the line, on the side away from it.
        const lx = (sx + 2 * mx + ex) / 4 - uy * 13, ly = (sy + 2 * my + ey) / 4 + ux * 13;
        group.append(drawn("text", { class: "graph-weight", x: lx, y: ly }, edge.label));
      }
      picture.append(group);
      joins.set(edge.id, group);
    }
    for (const node of graph.nodes) {
      const [x, y] = at.get(node.id);
      const group = drawn("g", { class: "graph-node", transform: `translate(${x} ${y})` });
      group.append(drawn("circle", { r: R }), drawn("text", { class: "graph-name" }, node.label));
      group.append(drawn("text", { class: "val graph-value", y: R + 18 }));
      picture.append(group);
      if (!parts.has(node.id)) {
        parts.set(node.id, group);
        boxes.set(node.id, group);
      }
    }
    root.append(picture);
  }

  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", "scene-links");
  root.append(svg);
  const groups = make("div", "scene-groups");
  root.append(groups);
  const rows = new Map();
  for (const box of data.scene.boxes) {
    let row = rows.get(box.group);
    if (!row) {
      const group = make("section", box.group ? "scene-group" : "scene-group is-plain");
      if (box.group) group.append(make("h4", "", box.group));
      row = make("div", "scene-row");
      group.append(row);
      groups.append(group);
      rows.set(box.group, row);
    }
    const holder = make("div", "scene-box");
    const cells = make("div", "mem-grid scene-cells");
    const fields = Object.keys(box.fields);
    const compound = fields.length > 0 || box.cells.length > 0;
    if (compound) {
      // A record or an array is named over its cells, with its address beside the name.
      const name = make("div", "scene-name", box.name);
      if (box.note) name.append(make("span", "scene-note", box.note));
      holder.append(name);
    }
    if (fields.length > 0) for (const field of fields) cells.append(cell(`${box.id}.${field}`, field));
    else if (box.cells.length > 0) box.cells.forEach((_, index) => cells.append(cell(`${box.id}.${index}`, "", String(index))));
    else cells.append(cell(box.id, box.name, box.note));
    holder.append(cells);
    boxes.set(box.id, holder);
    row.append(holder);
  }
  let lines = [];
  if (data.scene.code.length > 0) {
    const panel = make("pre", "code-panel");
    const code = make("code");
    lines = data.scene.code.map((text) => {
      const line = make("span", "code-line", text);
      code.append(line);
      return line;
    });
    panel.append(code);
    root.append(panel);
  }

  // Positions in the drawing's own units, whatever zoom the page was fitted with.
  const placed = (element) => {
    const frame = svg.getBoundingClientRect();
    const box = element.getBoundingClientRect();
    const scale = svg.clientWidth ? frame.width / svg.clientWidth : 1;
    return {
      left: (box.left - frame.left) / scale, right: (box.right - frame.left) / scale,
      top: (box.top - frame.top) / scale, bottom: (box.bottom - frame.top) / scale,
    };
  };
  // `open` says whether the arrow may leave the source and reach the target from the side:
  // a cell in the middle of an array has neighbours there, so it is pointed at from above.
  const arrow = (from, to, open) => {
    const fromX = (from.left + from.right) / 2, fromY = (from.top + from.bottom) / 2;
    const toX = (to.left + to.right) / 2, toY = (to.top + to.bottom) / 2;
    const level = Math.min(from.bottom, to.bottom) - Math.max(from.top, to.top) > 0;
    const ahead = to.left - from.right, behind = from.left - to.right;
    let line, tip, heading;
    if (level && open.right && ahead > 4 && ahead < 130) {
      // The next box along: a short straight arrow, as a list is drawn on a board.
      tip = [to.left - 5, toY];
      heading = [1, 0];
      line = `M ${from.right + 1} ${fromY} L ${tip[0]} ${tip[1]}`;
    } else if (level && open.left && behind > 4 && behind < 130) {
      tip = [to.right + 5, toY];
      heading = [-1, 0];
      line = `M ${from.left - 1} ${fromY} L ${tip[0]} ${tip[1]}`;
    } else if (to.top > from.bottom + 8) {
      tip = [toX, to.top - 22];
      heading = [0, 1];
      const bend = (from.bottom + tip[1]) / 2;
      line = `M ${fromX} ${from.bottom + 4} C ${fromX} ${bend + 14}, ${toX} ${bend - 14}, ${tip[0]} ${tip[1]}`;
    } else if (to.bottom < from.top - 8) {
      tip = [toX, to.bottom + 22];
      heading = [0, -1];
      const bend = (from.top + tip[1]) / 2;
      line = `M ${fromX} ${from.top - 20} C ${fromX} ${bend - 14}, ${toX} ${bend + 14}, ${tip[0]} ${tip[1]}`;
    } else if (open.inside) {
      // Same row, into the middle of a row of cells: over the top and down onto the cell.
      const start = from.top - 20;
      tip = [toX, to.top - 6];
      heading = [0, 1];
      const rise = Math.min(start, tip[1]) - 26 - Math.abs(toX - fromX) * 0.08;
      line = `M ${fromX} ${start} C ${fromX} ${rise}, ${toX} ${rise}, ${tip[0]} ${tip[1]}`;
    } else {
      // Same row, further away: pass under the boxes between them.
      const start = from.bottom + 16;
      tip = [toX, to.bottom + 20];
      heading = [0, -1];
      const dip = Math.max(start, tip[1]) + 20 + Math.abs(toX - fromX) * 0.1;
      line = `M ${fromX} ${start} C ${fromX} ${dip}, ${toX} ${dip}, ${tip[0]} ${tip[1]}`;
    }
    const [dx, dy] = heading;
    const back = [tip[0] - dx * 10, tip[1] - dy * 10];
    return `${line} M ${back[0] - dy * 6} ${back[1] + dx * 6} L ${tip[0]} ${tip[1]} L ${back[0] + dy * 6} ${back[1] - dx * 6}`;
  };

  const paths = new Map();
  const end = (id) => parts.get(id) ?? boxes.get(id)?.querySelector(".scene-cells");
  const seen = (id, step) => step.shown[id.split(".")[0]];
  let current = 0;
  const draw = () => {
    const step = data.steps[current];
    for (const path of paths.values()) path.removeAttribute("d");
    for (const [source, target] of Object.entries(step.links)) {
      const from = end(source), to = end(target);
      if (!from || !to || !seen(source, step) || !seen(target, step)) continue;
      if (!paths.has(source)) {
        const path = document.createElementNS(svg.namespaceURI, "path");
        svg.append(path);
        paths.set(source, path);
      }
      const start = placed(from), goal = placed(to);
      // A vertex has no row of cells: it is pointed at as a thing standing alone.
      const row = (id) => boxes.get(id.split(".")[0]).querySelector(".scene-cells") ?? boxes.get(id.split(".")[0]);
      const startRow = placed(row(source)), goalRow = placed(row(target));
      const edge = (a, b) => Math.abs(a - b) < 2;
      paths.get(source).setAttribute("d", arrow(start, goal, {
        right: edge(start.right, startRow.right) && edge(goal.left, goalRow.left),
        left: edge(start.left, startRow.left) && edge(goal.right, goalRow.right),
        inside: !edge(goal.left, goalRow.left) || !edge(goal.right, goalRow.right),
      }));
    }
  };
  const show = (index) => {
    current = Math.max(0, Math.min(data.steps.length - 1, index));
    const step = data.steps[current];
    lines.forEach((line, number) => line.classList.toggle("is-active", number + 1 === step.line));
    for (const [id, holder] of boxes) holder.classList.toggle("is-hidden", !step.shown[id]);
    for (const [id, element] of parts) {
      const state = step.parts[id];
      setRich(element.querySelector(".val"), state.value);
      element.classList.remove(...MARKS);
      if (state.mark) element.classList.add(`is-${state.mark}`);
    }
    for (const [id, line] of joins) {
      line.classList.remove(...MARKS);
      if (step.edges?.[id]) line.classList.add(`is-${step.edges[id]}`);
    }
    requestAnimationFrame(draw);
  };

  let narrated = false;
  addEventListener("message", (event) => {
    const message = event.data;
    if (message?.type !== "interax-component-event" || message.topic !== "lecture:cue") return;
    narrated = true;
    const cue = message.payload ?? {};
    // Step 0 is the page's opening line and, with a lead box, step 1 is the lead: the scene
    // stands as it began until the first point is reached.
    show(cue.mode === "step" && Number.isInteger(cue.step) ? cue.step - data.offset : data.steps.length - 1);
  });
  // The scene is drawn as large as its slot allows. Shrinking it widens the room its groups
  // have to stand side by side, which makes it shorter again, so the largest size that fits is
  // searched for instead of being computed from the size it has unshrunk. Everything is measured
  // unzoomed at the width the zoom would give, which every browser reports alike.
  const MIN_ZOOM = 0.4, MAX_ZOOM = 1.3;
  // The room kept above and below every row is for arrows to pass through; a scene that never
  // draws one is set closer, which is most of the difference in how large it can be shown.
  root.classList.toggle("is-flat", data.steps.every((step) => Object.keys(step.links).length === 0));
  const fit = () => {
    const body = document.body;
    // Each value at the widest it will ever be, so that no later step outgrows the fit.
    for (const [id, element] of parts) {
      const values = data.steps.map((step) => String(step.parts[id].value ?? ""));
      element.querySelector(".val").textContent = values.reduce((a, b) => (b.length > a.length ? b : a), "");
    }
    for (const holder of boxes.values()) holder.classList.remove("is-hidden");
    const panel = root.querySelector(".code-panel");
    body.style.zoom = "1";
    root.style.minHeight = "0";
    const fits = (zoom) => {
      body.style.width = `${innerWidth / zoom}px`;
      return root.offsetHeight * zoom <= innerHeight + 1
        && groups.scrollWidth <= groups.clientWidth + 1
        && (!panel || panel.scrollWidth <= panel.clientWidth + 1);
    };
    // Tried from the largest down: a little smaller can let one more group into a row and so
    // fit where a little larger did not, and the other way round, so there is no bisecting.
    let zoom = MAX_ZOOM;
    while (zoom > MIN_ZOOM && !fits(zoom)) zoom -= 0.02;
    body.style.width = `${innerWidth / zoom}px`;
    body.style.zoom = String(zoom);
    // The slot's placeholder shows through wherever the scene does not reach.
    root.style.minHeight = `${innerHeight / zoom}px`;
    show(current);
  };
  fit();
  // Looked at without a lecture going on, the page shows all its points and the scene its end.
  setTimeout(() => { if (!narrated) show(data.steps.length - 1); }, 400);
  addEventListener("resize", fit);
  // Again once the fonts are in: they change how wide every label is.
  addEventListener("load", () => setTimeout(fit, 400));
})();
