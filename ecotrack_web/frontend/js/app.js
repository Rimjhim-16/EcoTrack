"use strict";

const API = "";
const CATS = ["Plastic", "Paper", "Metal", "Organic", "E-waste", "Glass", "Trash"];
const CAT_COLOR = {
  Plastic: "#2f6fb5",
  Paper: "#5b8fd0",
  Metal: "#c99a1c",
  Organic: "#3f8f4a",
  "E-waste": "#c4402f",
  Glass: "#8a6fb0",
  Trash: "#2b2f2d"
};
const ALLOWED = ["jpg", "jpeg", "png", "webp"];
const MAX_MB = 8;

const $ = id => document.getElementById(id);
const arr = x => (Array.isArray(x) ? x : []);

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const binClass = n => "b-" + String(n).split(" ")[0].toLowerCase();

const store = (() => {
  const mem = {};
  return {
    get(k) {
      try {
        const v = window.localStorage.getItem(k);
        if (v !== null) return v;
      } catch (_) {}
      return Object.prototype.hasOwnProperty.call(mem, k) ? mem[k] : null;
    },
    set(k, v) {
      mem[k] = String(v);
      try {
        window.localStorage.setItem(k, String(v));
      } catch (_) {}
    }
  };
})();

let userId = Number(store.get("ecoUser")) || null;
let file = null;
let stream = null;
let historyRows = [];
let currentTab = "upload";

function toast(t) {
  const e = $("toast");
  if (!e) return;
  e.textContent = t;
  e.classList.add("show");
  setTimeout(() => e.classList.remove("show"), 2800);
}

function msg(t, cls) {
  const e = $("msg");
  if (!e) return;
  e.textContent = t;
  e.className = "msg " + (cls || "");
}

async function api(path, opts) {
  let r;
  try {
    r = await fetch(API + path, opts);
  } catch (_) {
    throw new Error("Cannot reach the server. Check that the backend is running.");
  }
  let d = {};
  try {
    d = await r.json();
  } catch (_) {}
  if (!r.ok) {
    throw new Error(d.error || "Request failed (" + r.status + ")");
  }
  return d;
}

/* ---------- users & login ---------- */
async function loadUsers(preferredId) {
  const users = arr(await api("/api/users"));
  if (!users.length) {
    throw new Error("No users available.");
  }
  $("userSelect").innerHTML = users
    .map(u => '<option value="' + u.user_id + '">' + esc(u.username) + "</option>")
    .join("");

  if (preferredId !== undefined && preferredId !== null) {
    userId = Number(preferredId);
  }
  if (!users.some(u => u.user_id === userId)) {
    userId = users[0].user_id;
  }

  store.set("ecoUser", userId);
  $("userSelect").value = String(userId);

  const active = users.find(u => u.user_id === userId);
  if (active && $("loginInput") && !$("loginInput").value) {
    $("loginInput").value = active.username;
  }

  await refreshPoints();
}

async function refreshPoints() {
  try {
    const d = await api("/api/dashboard?user_id=" + userId);
    $("pointsCount").textContent = d.user_points != null ? d.user_points : 0;
  } catch (e) {
    toast(e.message);
  }
}

$("userSelect").onchange = e => {
  userId = Number(e.target.value);
  store.set("ecoUser", userId);
  const opt = e.target.options[e.target.selectedIndex];
  if (opt && $("loginInput")) {
    $("loginInput").value = opt.textContent;
  }
  refreshPoints();
  loadTab(currentTab);
};

if ($("loginForm")) {
  $("loginForm").onsubmit = async e => {
    e.preventDefault();
    const username = ($("loginInput") ? $("loginInput").value : "").trim();
    if (!username) {
      return toast("Enter a username to log in.");
    }
    try {
      const d = await api("/api/users/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username })
      });
      await loadUsers(d.user.user_id);
      toast("Logged in as " + d.user.username);
      loadTab(currentTab);
    } catch (err) {
      toast(err.message);
    }
  };
}

/* ---------- tabs ---------- */
function loadTab(t) {
  currentTab = t;
  document.querySelectorAll(".tab").forEach(s => s.classList.toggle("on", s.id === "tab-" + t));
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === t));
  const fn = { bins: loadBins, stats: loadStats, history: loadHistory, board: loadBoard }[t];
  if (fn) {
    fn().catch(e => toast(e.message));
  }
}

$("tabs").onclick = e => {
  if (e.target.dataset && e.target.dataset.tab) {
    loadTab(e.target.dataset.tab);
  }
};

/* ---------- file selection & validation ---------- */
function setFile(f) {
  file = null;
  $("analyze").disabled = true;
  $("preview").hidden = true;
  if (!f) return;

  const ext = (f.name.split(".").pop() || "").toLowerCase();
  if (!ALLOWED.includes(ext)) {
    return msg("Invalid file type. Use .jpg, .jpeg, .png or .webp.", "err");
  }
  if (f.size > MAX_MB * 1024 * 1024) {
    return msg("File is larger than " + MAX_MB + " MB. Choose a smaller image.", "err");
  }

  file = f;
  msg("Ready: " + f.name);
  $("preview").src = URL.createObjectURL(f);
  $("preview").hidden = false;
  $("analyze").disabled = false;
}

const drop = $("drop");
drop.onclick = () => $("file").click();
drop.onkeydown = e => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("file").click();
  }
};
$("file").onchange = e => {
  setFile(e.target.files && e.target.files[0]);
  e.target.value = "";
};

["dragenter", "dragover", "dragleave", "drop"].forEach(ev => {
  drop.addEventListener(ev, e => {
    e.preventDefault();
    e.stopPropagation();
    drop.classList.toggle("over", ev === "dragenter" || ev === "dragover");
    if (ev === "drop") {
      setFile(e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]);
    }
  });
  document.addEventListener(ev, e => e.preventDefault());
});

/* ---------- camera modal ---------- */
function closeCam() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  $("video").srcObject = null;
  $("camModal").hidden = true;
}

$("camBtn").onclick = async () => {
  if (!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) {
    return msg("Camera is not available in this browser or connection. Use localhost/HTTPS or upload a photo.", "err");
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    $("video").srcObject = stream;
    $("camModal").hidden = false;
  } catch (_) {
    msg("Camera unavailable. Allow camera access or upload a photo instead.", "err");
  }
};

$("camClose").onclick = closeCam;
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !$("camModal").hidden) {
    closeCam();
  }
});

$("snap").onclick = () => {
  const v = $("video");
  const c = $("canvas");
  if (!v.videoWidth) {
    return toast("Camera is still starting. Try again in a moment.");
  }
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob(b => {
    if (b) {
      setFile(new File([b], "capture.jpg", { type: "image/jpeg" }));
    }
    closeCam();
  }, "image/jpeg", 0.92);
};

/* ---------- classify ---------- */
$("analyze").onclick = async () => {
  if (!file) return;
  const btn = $("analyze");
  btn.disabled = true;
  btn.textContent = "Classifying...";
  msg("");

  const fd = new FormData();
  fd.append("image", file);
  fd.append("user_id", userId);

  try {
    const d = await api("/api/predict", { method: "POST", body: fd });
    if (d.uncertain) {
      $("result").hidden = true;
      $("resultEmpty").hidden = false;
      msg(d.warning, "warn");
      return;
    }

    $("resultEmpty").hidden = true;
    $("result").hidden = false;
    $("resultImg").src = d.annotated_image_url;

    const b = $("catBadge");
    b.textContent = d.category;
    b.style.background = CAT_COLOR[d.category] || "#17392b";

    $("earned").textContent = "+" + d.points_awarded + " Eco-Points earned";
    const pct = (Number(d.confidence) * 100).toFixed(1);
    $("confPct").textContent = pct + "%";
    $("confBar").style.width = pct + "%";
    $("binName").textContent = d.recommended_bin;
    $("binCard").className = "bincard " + binClass(d.recommended_bin);
    $("pointsCount").textContent = d.total_user_points;
    toast("+" + d.points_awarded + " Eco-Points earned");
  } catch (e) {
    msg(e.message, "err");
  } finally {
    btn.textContent = "Classify waste";
    btn.disabled = !file;
  }
};

/* ---------- smart bins ---------- */
async function loadBins() {
  const d = await api("/api/dashboard");
  $("binGrid").innerHTML = arr(d.bins).map(b => {
    const cls = b.fill_percentage >= 100 ? "full" : b.fill_percentage >= 80 ? "nf" : "";
    const color = String(b.bin_name).split(" ")[0].toLowerCase();
    return '<div class="bin" style="border-left-color:var(--' + esc(color) + ')">' +
      "<h3>" + esc(b.bin_name) + "</h3><p>Accepts: " + esc(b.waste_categories_accepted) + "</p>" +
      '<div class="bar"><i class="' + cls + '" style="width:' + (Number(b.fill_percentage) || 0) + '%"></i></div>' +
      '<div class="meta"><span>' + (Number(b.fill_percentage) || 0) + "%</span>" +
      '<span class="st-' + esc(String(b.status).split(" ")[0]) + '">' + esc(b.status) + "</span></div></div>";
  }).join("");
}

$("resetBins").onclick = async () => {
  try {
    const d = await api("/api/bins/reset", { method: "POST" });
    toast(d.message);
    await loadBins();
  } catch (e) {
    toast(e.message);
  }
};

/* ---------- statistics ---------- */
async function loadStats() {
  const d = await api("/api/dashboard?user_id=" + userId);
  const counts = d.category_counts || {};
  const max = Math.max(1, ...CATS.map(c => counts[c] || 0));
  $("statCards").innerHTML =
    '<div class="card"><b>' + (d.total_items != null ? d.total_items : 0) + "</b><span>Total items</span></div>" +
    '<div class="card"><b>' + (d.total_points_awarded != null ? d.total_points_awarded : 0) + "</b><span>Points awarded</span></div>" +
    CATS.map(c => '<div class="card"><b style="color:' + CAT_COLOR[c] + '">' + (counts[c] || 0) + "</b><span>" + c + "</span></div>").join("");
  $("chart").innerHTML = CATS.map(c => '<div class="brow"><span>' + c + "</span>" +
    '<div class="bar"><i style="width:' + ((counts[c] || 0) / max * 100) + "%;background:" + CAT_COLOR[c] + '"></i></div>' +
    "<b>" + (counts[c] || 0) + "</b></div>").join("");
}

/* ---------- history ---------- */
$("hCat").innerHTML += CATS.map(c => '<option value="' + c + '">' + c + "</option>").join("");

async function loadHistory() {
  historyRows = arr(await api("/api/history"));
  renderHistory();
}

function renderHistory() {
  const q = $("hSearch").value.trim().toLowerCase();
  const cat = $("hCat").value;
  const rows = historyRows.filter(r => (!cat || r.predicted_category === cat) &&
    (!q || [r.username, r.recommended_bin, r.predicted_category].some(s => String(s).toLowerCase().includes(q))));
  $("hBody").innerHTML = rows.length ? rows.map(r => "<tr>" +
    '<td><img src="' + esc(r.image_url) + '" alt="' + esc(r.predicted_category) + ' thumbnail" loading="lazy"></td>' +
    '<td><span class="pill" style="background:' + (CAT_COLOR[r.predicted_category] || "#17392b") + '">' + esc(r.predicted_category) + "</span></td>" +
    "<td>" + (Number(r.confidence_score) * 100).toFixed(1) + "%</td><td>" + esc(r.recommended_bin) + "</td>" +
    "<td>+" + esc(r.points_awarded) + "</td><td>" + esc(r.username) + "</td><td>" + esc(r.created_at) + "</td></tr>").join("")
    : '<tr><td colspan="7" class="empty">No records match. Classify a photo or clear the filters.</td></tr>';
}

$("hSearch").oninput = renderHistory;
$("hCat").onchange = renderHistory;

/* ---------- leaderboard ---------- */
async function loadBoard() {
  const rows = arr(await api("/api/leaderboard"));
  $("lBody").innerHTML = rows.map(r => '<tr class="' + (r.user_id === userId ? "me" : "") + '">' +
    "<td>" + esc(r.rank) + "</td><td>" + esc(r.username) + (r.user_id === userId ? " (you)" : "") + "</td><td>" + esc(r.total_eco_points) + "</td></tr>").join("");
}

loadUsers().catch(e => msg("Cannot load users: " + e.message, "err"));