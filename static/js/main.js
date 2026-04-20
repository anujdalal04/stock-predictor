/* ─────────────────────────────────────────────
   main.js – StockSense AI frontend logic
   ───────────────────────────────────────────── */

// ── Animated particle background ─────────────
(function initCanvas() {
  const canvas = document.getElementById("bg-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  let W, H, particles = [];

  function resize() {
    W = canvas.width  = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }

  function makeParticle() {
    return {
      x: Math.random() * W,
      y: Math.random() * H,
      r: Math.random() * 1.5 + 0.3,
      dx: (Math.random() - 0.5) * 0.35,
      dy: -Math.random() * 0.5 - 0.1,
      alpha: Math.random() * 0.6 + 0.2,
    };
  }

  function init() {
    particles = Array.from({ length: 120 }, makeParticle);
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    for (const p of particles) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(56,189,248,${p.alpha})`;
      ctx.fill();

      p.x += p.dx;
      p.y += p.dy;

      if (p.y < -2) {
        Object.assign(p, makeParticle(), { y: H + 2 });
      }
    }
    requestAnimationFrame(draw);
  }

  resize();
  init();
  draw();
  window.addEventListener("resize", () => { resize(); init(); });
})();


// ── Health check ──────────────────────────────
(async function checkHealth() {
  const badge = document.getElementById("health-badge");
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.status === "ok") {
      badge.textContent = "● API Online";
      badge.classList.add("ok");
    } else {
      badge.textContent = "⚠ Model Not Loaded";
      badge.classList.add("error");
    }
  } catch {
    badge.textContent = "✕ API Offline";
    badge.classList.add("error");
  }
})();


// ── Prediction form ───────────────────────────
const form        = document.getElementById("predict-form");
const btn         = document.getElementById("predict-btn");
const btnText     = btn.querySelector(".btn-text");
const btnSpinner  = btn.querySelector(".btn-spinner");
const resultPanel = document.getElementById("result-panel");
const resultValue = document.getElementById("result-value");
const resultMeta  = document.getElementById("result-meta");
const errorPanel  = document.getElementById("error-panel");
const errorMsg    = document.getElementById("error-msg");

function setLoading(loading) {
  btn.disabled = loading;
  btnText.classList.toggle("hidden", loading);
  btnSpinner.classList.toggle("hidden", !loading);
}

function showResult(predicted, inputs) {
  errorPanel.classList.add("hidden");
  resultValue.textContent = `$${predicted.toFixed(2)}`;
  resultMeta.innerHTML = `
    Open&nbsp;<strong>$${inputs.open}</strong> &nbsp;·&nbsp;
    High&nbsp;<strong>$${inputs.high}</strong> &nbsp;·&nbsp;
    Low&nbsp;<strong>$${inputs.low}</strong> &nbsp;·&nbsp;
    Vol&nbsp;<strong>${Number(inputs.volume).toLocaleString()}</strong>
  `;
  resultPanel.classList.remove("hidden");
}

function showError(msg) {
  resultPanel.classList.add("hidden");
  errorMsg.textContent = msg;
  errorPanel.classList.remove("hidden");
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const open   = parseFloat(document.getElementById("open-price").value);
  const high   = parseFloat(document.getElementById("high-price").value);
  const low    = parseFloat(document.getElementById("low-price").value);
  const volume = parseFloat(document.getElementById("volume").value);

  // Client-side validation
  if ([open, high, low, volume].some(isNaN)) {
    return showError("Please fill in all four fields with valid numbers.");
  }
  if (high < low) {
    return showError("High price must be greater than or equal to Low price.");
  }
  if (volume < 0) {
    return showError("Volume cannot be negative.");
  }

  setLoading(true);
  errorPanel.classList.add("hidden");

  try {
    const response = await fetch("/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ open, high, low, volume }),
    });

    const data = await response.json();

    if (!response.ok) {
      showError(data.error || `Server error (${response.status}).`);
    } else {
      showResult(data.predicted_close, data.inputs);
    }
  } catch (err) {
    showError("Could not reach the server. Is Flask running?");
  } finally {
    setLoading(false);
  }
});
