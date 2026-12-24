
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

const PAGE_TITLES = {
  upload: "Waste scanner",
  bins: "Smart bin overview",
  stats: "Waste analytics",
  history: "Scan history",
  board: "Eco leaderboard"
};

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

/* ---------- authentication ---------- */

async function restoreSession() {
  try {
    const data = await api("/api/users/me");
    userId = Number(data.user.user_id);
    store.set("ecoUser", userId);
    updateUserDisplay(data.user);
    await refreshPoints();
    $("authControls").classList.add("logged-in");
    $("loginInput").value = "";
    $("passwordInput").value = "";
    $("loginInput").hidden = true;
    $("passwordInput").hidden = true;
    $("loginBtn").hidden = true;
    $("signupBtn").hidden = true;
    $("logoutBtn").hidden = false;
    loadTab(currentTab);
  } catch (_) {
    userId = null;
    store.set("ecoUser", "");
    updateUserDisplay(null);
    $("loginInput").hidden = false;
    $("passwordInput").hidden = false;
    $("loginBtn").hidden = false;
    $("signupBtn").hidden = false;
    $("logoutBtn").hidden = true;
    $("pointsCount").textContent = "0";
  }
}

function updateUserDisplay(user) {
  $("activeUsername").textContent = user ? user.username : "Guest";
  $("userAvatar").textContent =
    user ? user.username.charAt(0).toUpperCase() : "U";
}

async function refreshPoints() {
  if (!userId) {
    $("pointsCount").textContent = "0";
    return;
  }

  const d = await api("/api/dashboard");
  $("pointsCount").textContent = d.user_points || 0;
}


async function authenticate(path) {
  const username = $("loginInput").value.trim();
  const password = $("passwordInput").value;

  if (!username || !password) {
    return toast("Enter both username and password.");
  }

  try {
    const d = await api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: username,
        password: password
      })
    });

    userId = Number(d.user.user_id);
    store.set("ecoUser", userId);
    updateUserDisplay(d.user);

    toast(d.message || "Welcome to EcoTrack!");
    await restoreSession();

  } catch (e) {
    toast(e.message);
  }
}

$("loginBtn").onclick = () => authenticate("/api/users/login");
$("signupBtn").onclick = () => authenticate("/api/users/signup");


$("logoutBtn").onclick = async () => {
  try {
    await api("/api/users/logout", { method: "POST" });
    userId = null;
    store.set("ecoUser", "");
    updateUserDisplay(null);
    $("loginInput").hidden = false;
    $("passwordInput").hidden = false;
    $("loginBtn").hidden = false;
    $("signupBtn").hidden = false;
    $("logoutBtn").hidden = true;
    $("loginInput").value = "";
    $("passwordInput").value = "";
    $("pointsCount").textContent = "0";
    toast("You have been logged out.");
    loadTab("upload");
  } catch (e) {
    toast(e.message);
  }
};

/* ---------- tabs ---------- */

function loadTab(t) {
  currentTab = t;

  const pageTitle = document.getElementById("pageTitle");

  if (pageTitle) {
    pageTitle.textContent = PAGE_TITLES[t] || "EcoTrack";
  }

  document.querySelectorAll(".tab").forEach(s =>
    s.classList.toggle("on", s.id === "tab-" + t)
  );

  document.querySelectorAll("#tabs button").forEach(b =>
    b.classList.toggle("on", b.dataset.tab === t)
  );

  const fn = {
    bins: loadBins,
    stats: loadStats,
    history: loadHistory,
    board: loadBoard
  }[t];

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

  const previewPlaceholder = $("previewPlaceholder");

  if (previewPlaceholder) {
    previewPlaceholder.hidden = false;
  }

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

  if (previewPlaceholder) {
    previewPlaceholder.hidden = true;
  }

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
    return msg(
      "Camera is not available in this browser or connection. Use localhost/HTTPS or upload a photo.",
      "err"
    );
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" }
    });

    $("video").srcObject = stream;
    $("camModal").hidden = false;

  } catch (_) {
    msg("Camera unavailable. Allow camera access or upload a photo instead.", "err");
  }
};

$("camClose").onclick = closeCam;

if ($("camCloseAlt")) {
  $("camCloseAlt").onclick = closeCam;
}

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

/* ---------- model comparison display ---------- */

function confidencePercent(value) {
  const n = Number(value);

  if (!Number.isFinite(n)) {
    return "—";
  }

  return (n <= 1 ? n * 100 : n).toFixed(1) + "%";
}

function renderModelComparison(data, target) {
  if (!target) return;

  let panel = document.getElementById("modelComparison");

  if (!panel) {
    panel = document.createElement("section");
    panel.id = "modelComparison";

    panel.style.cssText =
      "margin:16px 0;padding:14px;border:1px solid #d9e2dc;" +
      "border-radius:14px;background:#f8fbf9;color:#17392b;";

    target.appendChild(panel);

  } else if (panel.parentElement !== target) {
    target.appendChild(panel);
  }

  const yoloName =
    data.yolo_prediction || data.yolo_category || "Not available";

  const clipName =
    data.clip_prediction || data.clip_category || "Not available";

  const yoloConf = confidencePercent(data.yolo_confidence);
  const clipConf = confidencePercent(data.clip_confidence);

  const hasBoth =
    yoloName !== "Not available" &&
    clipName !== "Not available";

  const agree =
    data.models_agree === true ||
    (hasBoth &&
      String(yoloName).toLowerCase() === String(clipName).toLowerCase());

  const status =
    data.models_agree === false || (hasBoth && !agree)
      ? "Models disagree"
      : hasBoth
        ? "Models agree"
        : "Model comparison";

  panel.innerHTML =
    '<div style="font-weight:700;margin-bottom:10px;">AI model comparison</div>' +

    '<div style="display:flex;gap:12px;flex-wrap:wrap;">' +

      '<div style="flex:1;min-width:150px;padding:12px;background:#fff;' +
      'border:1px solid #e2e8e4;border-radius:10px;">' +

        '<div style="font-size:12px;color:#64746b;">YOLOv8 · Primary model</div>' +

        '<div style="font-size:18px;font-weight:700;margin:5px 0;">' +
        esc(yoloName) +
        '</div>' +

        '<div style="font-size:13px;">Confidence: ' +
        esc(yoloConf) +
        '</div>' +

      '</div>' +

      '<div style="flex:1;min-width:150px;padding:12px;background:#fff;' +
      'border:1px solid #e2e8e4;border-radius:10px;">' +

        '<div style="font-size:12px;color:#64746b;">CLIP · Comparison model</div>' +

        '<div style="font-size:18px;font-weight:700;margin:5px 0;">' +
        esc(clipName) +
        '</div>' +

        '<div style="font-size:13px;">Confidence: ' +
        esc(clipConf) +
        '</div>' +

      '</div>' +

    '</div>' +

    '<div style="font-size:13px;font-weight:700;margin-top:10px;">' +
    esc(status) +
    '</div>' +

    '<div style="font-size:12px;color:#64746b;margin-top:4px;">' +
    'The final bin and Eco-Points decision is based on YOLOv8.' +
    '</div>';
}

function showAcceptedResult(d) {
  $("resultEmpty").hidden = true;
  $("result").hidden = false;
  $("resultImg").src = d.annotated_image_url;

  const b = $("catBadge");
  b.textContent = d.category;
  b.style.background = CAT_COLOR[d.category] || "#17392b";

  $("earned").textContent = "+" + d.points_awarded + " Eco-Points earned";
  if (d.manual_confirmation) {
    $("confPct").textContent = "Manual";
    $("confBar").style.width = "100%";
  } else {
    const pct = (Number(d.confidence) * 100).toFixed(1);
    $("confPct").textContent = pct + "%";
    $("confBar").style.width = pct + "%";
  }

  $("binName").textContent = d.recommended_bin;
  $("binCard").className = "bincard " + binClass(d.recommended_bin);
  $("pointsCount").textContent = d.total_user_points;

  renderModelComparison(d, $("result"));
  if (d.model_warning) {
  const warning = document.createElement("p");
  warning.className = "msg warn";
  warning.textContent = d.model_warning;
  $("result").appendChild(warning);
}
  toast(d.manual_confirmation
    ? "Category confirmed. +" + d.points_awarded + " Eco-Points"
    : "+" + d.points_awarded + " Eco-Points earned");
}

function renderManualConfirmation(data) {
  const target = $("resultEmpty");
  target.hidden = false;
  $("result").hidden = true;
  renderModelComparison(data, target);

  let panel = document.getElementById("manualConfirmation");
  if (!panel) {
    panel = document.createElement("section");
    panel.id = "manualConfirmation";
    panel.style.cssText =
      "margin:14px 0;padding:14px;border:1px solid #d9b66b;" +
      "border-radius:12px;background:#fffaf0;color:#493719;";
    target.appendChild(panel);
  }

  const options = arr(data.categories).map(category =>
    '<option value="' + esc(category) + '">' + esc(category) + '</option>'
  ).join("");

  panel.innerHTML =
    '<h3 style="margin:0 0 8px;">Confirm the correct waste category</h3>' +
    '<p style="margin:0 0 10px;font-size:13px;">' +
    'The AI models could not agree. Select the correct category. ' +
    'No points or bin changes have been made yet.</p>' +
    '<label for="manualCategory">Correct category</label>' +
    '<select id="manualCategory" style="display:block;width:100%;padding:10px;margin:6px 0 12px;">' +
    '<option value="">Select category</option>' + options + '</select>' +
    '<button type="button" id="confirmCategory" style="padding:10px 16px;">Confirm category</button>';

  $("confirmCategory").onclick = async () => {
    const category = $("manualCategory").value;
    if (!category) return toast("Please select the correct category.");

    const button = $("confirmCategory");
    button.disabled = true;
    button.textContent = "Saving...";
    try {
      const saved = await api("/api/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: userId,
          pending_id: data.pending_id,
          category: category
        })
      });
      panel.remove();
      showAcceptedResult({
        ...saved,
        yolo_prediction: data.yolo_prediction,
        yolo_confidence: data.yolo_confidence,
        clip_prediction: data.clip_prediction,
        clip_confidence: data.clip_confidence,
        models_agree: false
      });
      await refreshPoints();
      if (currentTab === "history") await loadHistory();
    } catch (e) {
      toast(e.message);
      button.disabled = false;
      button.textContent = "Confirm category";
    }
  };
}

/* ---------- classify ---------- */

$("analyze").onclick = async () => {
  if (!file) return;

  const btn = $("analyze");

  btn.disabled = true;
  btn.textContent = "Classifying...";
  msg("");

  const fd = new FormData();

  fd.append("image", file);

  try {
    const d = await api("/api/predict", {
      method: "POST",
      body: fd
    });

    if (d.uncertain) {
      if (d.needs_confirmation && d.pending_id) {
        renderManualConfirmation(d);
      } else {
        $("result").hidden = true;
        $("resultEmpty").hidden = false;
        renderModelComparison(d, $("resultEmpty"));
      }

      msg(
        d.warning ||
        "Please verify the waste category. No points have been awarded yet.",
        "warn"
      );
      return;
    }

    showAcceptedResult(d);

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
    const cls =
      b.fill_percentage >= 100
        ? "full"
        : b.fill_percentage >= 80
          ? "nf"
          : "";

    const color = String(b.bin_name).split(" ")[0].toLowerCase();

    return '<div class="bin" style="border-left-color:var(--' +
      esc(color) + ')">' +

      "<h3>" + esc(b.bin_name) + "</h3>" +

      "<p>Accepts: " + esc(b.waste_categories_accepted) + "</p>" +

      '<div class="bar"><i class="' + cls +
      '" style="width:' + (Number(b.fill_percentage) || 0) + '%"></i></div>' +

      '<div class="meta"><span>' +
      (Number(b.fill_percentage) || 0) +
      "%</span>" +

      '<span class="st-' +
      esc(String(b.status).split(" ")[0]) +
      '">' + esc(b.status) + "</span></div></div>";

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

// Clicking a category row filters the history page to that category.

async function loadStats() {
  const d = await api("/api/dashboard?user_id=" + userId);

  const counts = d.category_counts || {};

  const max = Math.max(
    1,
    ...CATS.map(c => Number(counts[c] || 0))
  );

  $("statCards").innerHTML =
    '<div class="card"><b>' +
    (d.total_items != null ? d.total_items : 0) +
    '</b><span>Total items classified</span></div>' +

    '<div class="card"><b>' +
    (d.total_points_awarded != null ? d.total_points_awarded : 0) +
    '</b><span>Eco-Points awarded</span></div>' +

    '<div class="card"><b>' +
    (d.user_points != null ? d.user_points : 0) +
    '</b><span>Active user points</span></div>' +

    '<div class="card"><b>' +
    CATS.filter(c => Number(counts[c] || 0) > 0).length +
    '</b><span>Categories identified</span></div>';

  $("chart").innerHTML = CATS.map(c => {
    const count = Number(counts[c] || 0);

    const width = count
      ? Math.max(2, count / max * 100)
      : 0;

    return '<button type="button" class="brow chart-filter" data-category="' +
      esc(c) + '" title="View ' + esc(c) + ' scans">' +

      '<span>' + esc(c) + '</span>' +

      '<span class="bar"><i style="width:' +
      width + '%;background:' + CAT_COLOR[c] +
      '"></i></span>' +

      '<b>' + count + '</b></button>';

  }).join("");

  $("chart").querySelectorAll(".chart-filter").forEach(button => {
    button.style.width = "100%";
    button.style.padding = "0";
    button.style.border = "0";
    button.style.background = "transparent";
    button.style.textAlign = "left";
    button.style.cursor = "pointer";

    button.addEventListener("click", () => {
      $("hCat").value = button.dataset.category;
      loadTab("history");
    });
  });
}

/* ---------- history ---------- */

$("hCat").innerHTML += CATS.map(c =>
  '<option value="' + c + '">' + c + "</option>"
).join("");

async function loadHistory() {
  historyRows = arr(await api("/api/history"));
  renderHistory();
}

function renderHistory() {
  const q = $("hSearch").value.trim().toLowerCase();
  const cat = $("hCat").value;

  const rows = historyRows.filter(r =>
    (!cat || r.predicted_category === cat) &&
    (!q || [
      r.username,
      r.recommended_bin,
      r.predicted_category
    ].some(s => String(s).toLowerCase().includes(q)))
  );

  $("hBody").innerHTML = rows.length
    ? rows.map(r =>
        "<tr>" +

        '<td><img src="' + esc(r.image_url) +
        '" alt="' + esc(r.predicted_category) +
        ' thumbnail" loading="lazy"></td>' +

        '<td><span class="pill" style="background:' +
        (CAT_COLOR[r.predicted_category] || "#17392b") +
        '">' + esc(r.predicted_category) + "</span></td>" +

        "<td>" +
        (Number(r.confidence_score) * 100).toFixed(1) +
        "%</td>" +

        "<td>" + esc(r.recommended_bin) + "</td>" +

        "<td>+" + esc(r.points_awarded) + "</td>" +

        "<td>" + esc(r.username) + "</td>" +

        "<td>" + esc(r.created_at) + "</td></tr>"
      ).join("")

    : '<tr><td colspan="7" class="empty">' +
      'No records match. Classify a photo or clear the filters.' +
      '</td></tr>';
}

$("hSearch").oninput = renderHistory;
$("hCat").onchange = renderHistory;

/* ---------- leaderboard ---------- */

async function loadBoard() {
  const rows = arr(await api("/api/leaderboard"));

  $("lBody").innerHTML = rows.map(r =>
    '<tr class="' + (r.user_id === userId ? "me" : "") + '">' +

    "<td>" + esc(r.rank) + "</td>" +

    "<td>" + esc(r.username) +
    (r.user_id === userId ? " (you)" : "") +
    "</td>" +

    "<td>" + esc(r.total_eco_points) + "</td></tr>"

  ).join("");
}

restoreSession();
