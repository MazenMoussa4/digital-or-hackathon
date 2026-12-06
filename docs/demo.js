(() => {
  "use strict";

  const canvas = document.querySelector("#scene");
  const caption = document.querySelector("#demo-caption");
  const buttons = [...document.querySelectorAll("button[data-mode]")];
  const ctx = canvas.getContext("2d");
  const samples = [];
  const palette = {
    table: "#68e2cb",
    stand: "#ff917d",
    missed: "#ffd285",
  };

  function add(x, y, z, isTable) {
    samples.push({ x, y, z, isTable, maskVotes: 0, visibleVotes: 0 });
  }

  for (let x = -5; x <= 5; x += 1) {
    for (let y = -2; y <= 2; y += 1) add(x, y, 4, true);
  }
  for (const x of [-4, 4]) {
    for (const y of [-2, 2]) {
      for (let z = 0; z < 4; z += 1) add(x, y, z, true);
    }
  }
  for (let z = 0; z <= 7; z += 1) add(4, 3, z, false);
  for (const x of [3, 5]) {
    add(x, 3, 0, false);
    add(x, 3, 7, false);
  }

  // Reproduce the six synthetic observations in demo.py.
  for (const angle of [70, 90, 110, 180, 270, 0]) {
    const radians = (angle * Math.PI) / 180;
    const c = Math.cos(radians);
    const s = Math.sin(radians);
    const projected = samples.map((point) => ({
      point,
      pixel: [Math.round(s * point.x - c * point.y), point.z].join(","),
      depth: c * point.x + s * point.y,
    }));

    const front = new Map();
    for (const ray of projected) {
      if (!front.has(ray.pixel) || ray.depth > front.get(ray.pixel).depth) {
        front.set(ray.pixel, ray);
      }
    }
    for (const ray of projected) {
      const observed = front.get(ray.pixel);
      if (observed.point.isTable) continue;
      ray.point.maskVotes += 1;
      if (Math.abs(observed.depth - ray.depth) < 1e-8) ray.point.visibleVotes += 1;
    }
  }

  const modes = {
    initial: {
      retained: () => true,
      title: "Initial cluster",
      description: "The cluster includes the table and the nearby stand.",
    },
    masks: {
      retained: (point) => point.maskVotes < 2,
      title: "Mask voting",
      description: "Some real table points are removed when they project behind the stand.",
    },
    visibility: {
      retained: (point) => point.visibleVotes < 2,
      title: "Visibility check",
      description: "The depth check ignores occluded observations and preserves the table points.",
    },
  };

  function project(x, y, z) {
    return [440 + (0.91 * x + 0.58 * y) * 55, 367 + (0.29 * x - 0.45 * y) * 42 - z * 40];
  }

  function path(vertices) {
    ctx.beginPath();
    for (const [index, vertex] of vertices.entries()) {
      const [x, y] = project(...vertex);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
  }

  function line(a, b) {
    path([a, b]);
    ctx.stroke();
  }

  function drawRoom() {
    ctx.fillStyle = "#101f21";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const glow = ctx.createRadialGradient(420, 252, 50, 420, 252, 370);
    glow.addColorStop(0, "rgba(58, 134, 125, .18)");
    glow.addColorStop(1, "rgba(58, 134, 125, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(145, 210, 194, .13)";
    for (let x = -6; x <= 6; x += 1) {
      line([x, -4, 0], [x, 4, 0]);
    }
    for (let y = -4; y <= 4; y += 1) {
      line([-6, y, 0], [6, y, 0]);
    }

    path([[-5, -2, 4], [5, -2, 4], [5, 2, 4], [-5, 2, 4]]);
    ctx.closePath();
    ctx.fillStyle = "rgba(104, 226, 203, .055)";
    ctx.strokeStyle = "rgba(104, 226, 203, .20)";
    ctx.fill();
    ctx.stroke();

    for (const x of [-4, 4]) {
      for (const y of [-2, 2]) line([x, y, 0], [x, y, 4]);
    }
    ctx.strokeStyle = "rgba(255, 145, 125, .19)";
    line([4, 3, 0], [4, 3, 7]);
    line([3, 3, 7], [5, 3, 7]);
    line([3, 3, 0], [5, 3, 0]);
  }

  function drawPoint(point, retained) {
    const [x, y] = project(point.x, point.y, point.z);
    ctx.save();
    ctx.beginPath();
    if (point.isTable && !retained) {
      ctx.strokeStyle = palette.missed;
      ctx.lineWidth = 2;
      ctx.moveTo(x - 5, y - 5);
      ctx.lineTo(x + 5, y + 5);
      ctx.moveTo(x - 5, y + 5);
      ctx.lineTo(x + 5, y - 5);
      ctx.stroke();
    } else if (!point.isTable && !retained) {
      ctx.strokeStyle = palette.stand;
      ctx.globalAlpha = 0.49;
      ctx.lineWidth = 1.5;
      ctx.arc(x, y, 4.1, 0, 2 * Math.PI);
      ctx.stroke();
    } else {
      const color = point.isTable ? palette.table : palette.stand;
      ctx.fillStyle = color;
      ctx.shadowBlur = 9;
      ctx.shadowColor = color;
      ctx.arc(x, y, point.isTable ? 3.9 : 5, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.restore();
  }

  const byDepth = [...samples].sort((a, b) => (a.x - a.y) - (b.x - b.y));
  const tableTotal = samples.filter((point) => point.isTable).length;

  function setMode(name) {
    const mode = modes[name];
    const retained = samples.filter(mode.retained);
    const keptTable = retained.filter((point) => point.isTable).length;
    const keptStand = retained.length - keptTable;
    const missed = tableTotal - keptTable;
    const summary = `${mode.title}. ${keptTable} table points kept, ${keptStand} stand points kept, ${missed} table points removed.`;

    buttons.forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.mode === name));
    });
    canvas.setAttribute("aria-label", `Isometric synthetic operating table and stand. ${summary}`);
    caption.textContent = `${mode.description} ${keptTable} of ${tableTotal} table points kept, ${keptStand} of ${samples.length - tableTotal} stand points kept.`;

    const set = new Set(retained);
    drawRoom();
    byDepth.forEach((point) => drawPoint(point, set.has(point)));
  }

  buttons.forEach((button) => {
    button.addEventListener("click", () => setMode(button.dataset.mode));
  });
  setMode("initial");
})();
