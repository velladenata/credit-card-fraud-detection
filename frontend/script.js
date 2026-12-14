const API_BASE = "http://127.0.0.1:8000";

const button = document.getElementById("predict-button");
const buttonLabel = button.querySelector(".btn-label");
const result = document.getElementById("result");
const transaction = document.getElementById("transaction");

const resultBox = document.getElementById("result-box");
const statusBadge = document.getElementById("status-badge");
const scoreValue = document.getElementById("score-value");
const meterFill = document.getElementById("meter-fill");
const resultMascot = document.getElementById("result-mascot");

const apiStatus = document.getElementById("api-status");
const apiStatusText = document.getElementById("api-status-text");
const modelPill = document.getElementById("model-pill");

const sessionCountEl = document.getElementById("session-count");
const sessionBarEl = document.getElementById("session-bar");
const safeCountEl = document.getElementById("safe-count");
const fraudCountEl = document.getElementById("fraud-count");
const historyListEl = document.getElementById("history-list");
const panelGuide = document.getElementById("panel-guide");

const requiredFeatures = ["Time", "Amount"];
for (let i = 1; i <= 28; i++) {
  requiredFeatures.push("V" + i);
}

const SAMPLE_NORMAL = {
  Time: 0,
  V1: -1.3598071336738,
  V2: -0.0727811733098497,
  V3: 2.53634673796914,
  V4: 1.37815522427443,
  V5: -0.338320769942518,
  V6: 0.462387777762292,
  V7: 0.239598554061257,
  V8: 0.0986979012610507,
  V9: 0.363786969611213,
  V10: 0.0907941719789316,
  V11: -0.551599533260813,
  V12: -0.617800855762348,
  V13: -0.991389847235408,
  V14: -0.311169353699879,
  V15: 1.46817697209427,
  V16: -0.470400525259478,
  V17: 0.207971241929242,
  V18: 0.0257905801985591,
  V19: 0.403992960255733,
  V20: 0.251412098239705,
  V21: -0.018306777944153,
  V22: 0.277837575558899,
  V23: -0.110473910188767,
  V24: 0.0669280749146731,
  V25: 0.128539358273528,
  V26: -0.189114843888824,
  V27: 0.133558376740387,
  V28: -0.0210530534538215,
  Amount: 149.62,
};

const SAMPLE_FRAUD = {
  Time: 406,
  V1: -2.3122265423263,
  V2: 1.95199201064158,
  V3: -1.60985073229769,
  V4: 3.9979055875468,
  V5: -0.522187864667764,
  V6: -1.42654531920595,
  V7: -2.53738730624579,
  V8: 1.39165724829804,
  V9: -2.77008927719433,
  V10: -2.77227214465915,
  V11: 3.20203320709635,
  V12: -2.89990738849473,
  V13: -0.595221881324605,
  V14: -4.28925378244217,
  V15: 0.389724120274487,
  V16: -1.14074717980657,
  V17: -2.83005567450437,
  V18: -0.0168224681808257,
  V19: 0.416955705037907,
  V20: 0.126910559061474,
  V21: 0.517232370861764,
  V22: -0.0350493686052974,
  V23: -0.465211076182388,
  V24: 0.320198198514526,
  V25: 0.0445191674731724,
  V26: 0.177839798284401,
  V27: 0.261145002567677,
  V28: -0.143275874698919,
  Amount: 0.0,
};

const MASCOT_SVGS = {
  idle: `<svg viewBox="0 0 88 88" fill="none">
    <circle cx="44" cy="44" r="40" fill="#EDE9FE"/>
    <path d="M44 16L66 24.5V41.5C66 55 56.8 66.2 44 70.5C31.2 66.2 22 55 22 41.5V24.5L44 16Z" fill="#FFFFFF" stroke="#8B5CF6" stroke-width="3"/>
    <circle cx="36.5" cy="40" r="3.2" fill="#1E293B"/>
    <circle cx="51.5" cy="40" r="3.2" fill="#1E293B"/>
    <path d="M38 49.5C40.5 52.5 47.5 52.5 50 49.5" stroke="#8B5CF6" stroke-width="3" stroke-linecap="round"/>
    <circle cx="67" cy="22" r="5" fill="#FDE047"/>
  </svg>`,
  safe: `<svg viewBox="0 0 88 88" fill="none">
    <circle cx="44" cy="44" r="40" fill="#D1FAE5"/>
    <path d="M44 16L66 24.5V41.5C66 55 56.8 66.2 44 70.5C31.2 66.2 22 55 22 41.5V24.5L44 16Z" fill="#FFFFFF" stroke="#10B981" stroke-width="3"/>
    <circle cx="36.5" cy="39" r="3.2" fill="#065F46"/>
    <path d="M48 39.5C49.5 37.5 53.5 37.5 55 39.5" stroke="#065F46" stroke-width="3" stroke-linecap="round"/>
    <circle cx="31" cy="44" r="3" fill="#FDA4AF" fill-opacity="0.7"/>
    <circle cx="57" cy="44" r="3" fill="#FDA4AF" fill-opacity="0.7"/>
    <path d="M37 49.5C40 53.8 48 53.8 51 49.5" stroke="#10B981" stroke-width="3.2" stroke-linecap="round"/>
    <circle cx="66" cy="22" r="10" fill="#10B981"/>
    <path d="M62 22.3L64.8 25L70.5 19.3" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`,
  fraud: `<svg viewBox="0 0 88 88" fill="none">
    <circle cx="44" cy="44" r="40" fill="#FFE4E6"/>
    <path d="M44 16L66 24.5V41.5C66 55 56.8 66.2 44 70.5C31.2 66.2 22 55 22 41.5V24.5L44 16Z" fill="#FFFFFF" stroke="#E11D48" stroke-width="3"/>
    <path d="M33 36L40 40" stroke="#9F1239" stroke-width="2.6" stroke-linecap="round"/>
    <path d="M55 36L48 40" stroke="#9F1239" stroke-width="2.6" stroke-linecap="round"/>
    <circle cx="36.5" cy="42" r="3" fill="#9F1239"/>
    <circle cx="51.5" cy="42" r="3" fill="#9F1239"/>
    <path d="M38 54C40.8 50.5 47.2 50.5 50 54" stroke="#E11D48" stroke-width="3" stroke-linecap="round"/>
    <circle cx="66" cy="22" r="10" fill="#E11D48"/>
    <rect x="64.6" y="16.2" width="2.8" height="7" rx="1.4" fill="#FFFFFF"/>
    <circle cx="66" cy="26.2" r="1.6" fill="#FFFFFF"/>
  </svg>`,
  error: `<svg viewBox="0 0 88 88" fill="none">
    <circle cx="44" cy="44" r="40" fill="#FEF3C7"/>
    <path d="M44 16L66 24.5V41.5C66 55 56.8 66.2 44 70.5C31.2 66.2 22 55 22 41.5V24.5L44 16Z" fill="#FFFFFF" stroke="#D97706" stroke-width="3"/>
    <circle cx="36.5" cy="40" r="3" fill="#92400E"/>
    <circle cx="51.5" cy="40" r="3" fill="#92400E"/>
    <line x1="39" y1="51" x2="49" y2="51" stroke="#D97706" stroke-width="3" stroke-linecap="round"/>
  </svg>`,
};

const sessionHistory = [];
let activeFilter = "all";

function setResultUI(state, badgeText, message, percent = null) {
  resultBox.className = "pastel-card card-purple state-" + state;
  const tagClass =
    state === "safe"
      ? "tag-safe"
      : state === "fraud"
      ? "tag-fraud"
      : state === "error"
      ? "tag-error"
      : "tag-purple";
  statusBadge.className = "tag-pill " + tagClass;
  statusBadge.textContent = badgeText;
  result.textContent = message;
  resultMascot.innerHTML = MASCOT_SVGS[state] || MASCOT_SVGS.idle;

  if (percent === null) {
    scoreValue.textContent = "--%";
    meterFill.style.width = "0%";
  } else {
    const clamped = Math.max(0, Math.min(100, percent));
    scoreValue.textContent = clamped.toFixed(2) + "%";
    meterFill.style.width = clamped + "%";
  }
}

function renderHistory() {
  const safeCount = sessionHistory.filter((h) => !h.isFraud).length;
  const fraudCount = sessionHistory.filter((h) => h.isFraud).length;
  sessionCountEl.textContent = String(sessionHistory.length);
  safeCountEl.textContent = "Aman: " + safeCount;
  fraudCountEl.textContent = "Fraud: " + fraudCount;
  sessionBarEl.style.width = Math.min(100, sessionHistory.length * 10) + "%";

  const filtered = sessionHistory.filter((h) => {
    if (activeFilter === "safe") return !h.isFraud;
    if (activeFilter === "fraud") return h.isFraud;
    return true;
  });

  if (filtered.length === 0) {
    historyListEl.innerHTML =
      '<div class="history-empty">Belum ada data pada filter ini.</div>';
    return;
  }

  historyListEl.innerHTML = "";
  filtered.forEach((item) => {
    const el = document.createElement("div");
    el.className = "history-item";
    el.innerHTML = `
      <div class="history-top">
        <span class="history-badge ${item.isFraud ? "hb-fraud" : "hb-safe"}">${item.label}</span>
        <span class="history-score">${item.percent.toFixed(2)}%</span>
      </div>
      <div class="history-sub">Amount: $${Number(item.amount).toFixed(2)} &middot; ${item.timeLabel}</div>
    `;
    el.addEventListener("click", () => {
      transaction.value = JSON.stringify(item.payload, null, 2);
      setResultUI(
        item.isFraud ? "fraud" : "safe",
        item.label,
        "Hasil: " + item.label + " | Skor Fraud: " + item.percent.toFixed(2) + "%",
        item.percent
      );
    });
    historyListEl.appendChild(el);
  });
}

async function checkApiHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error("HTTP " + res.status);
    const info = await res.json();
    apiStatus.className = "api-pill api-online";
    apiStatusText.textContent = "API Terhubung";
    if (info.model) modelPill.textContent = info.model;
  } catch {
    apiStatus.className = "api-pill api-offline";
    apiStatusText.textContent = "API Offline (port 8000)";
  }
}

function loadSample(obj, labelText) {
  transaction.value = JSON.stringify(obj, null, 2);
  setResultUI("idle", "Siap Dicek", labelText);
  panelGuide.classList.add("hidden");
}

document.getElementById("sample-normal").addEventListener("click", () => {
  loadSample(SAMPLE_NORMAL, "Contoh transaksi normal dimuat. Klik Prediksi Transaksi!");
});

document.getElementById("sample-fraud").addEventListener("click", () => {
  loadSample(SAMPLE_FRAUD, "Contoh transaksi fraud dimuat. Klik Prediksi Transaksi!");
});

document.getElementById("format-json").addEventListener("click", () => {
  if (!transaction.value.trim()) return;
  try {
    transaction.value = JSON.stringify(JSON.parse(transaction.value), null, 2);
  } catch {
    setResultUI("error", "JSON Salah", "Format JSON belum valid untuk dirapikan.");
  }
});

document.getElementById("clear-json").addEventListener("click", () => {
  transaction.value = "";
  setResultUI("idle", "Menunggu Input", "Belum Ada Prediksi.");
});

// Sidebar navigation actions
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const act = btn.dataset.action;
    if (act === "load-normal") {
      loadSample(SAMPLE_NORMAL, "Contoh transaksi normal dimuat. Klik Prediksi Transaksi!");
    } else if (act === "load-fraud") {
      loadSample(SAMPLE_FRAUD, "Contoh transaksi fraud dimuat. Klik Prediksi Transaksi!");
    } else if (act === "toggle-guide") {
      panelGuide.classList.toggle("hidden");
    } else {
      panelGuide.classList.add("hidden");
      transaction.focus();
    }
  });
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    if (btn.dataset.view === "guide") {
      panelGuide.classList.remove("hidden");
    } else {
      panelGuide.classList.add("hidden");
    }
  });
});

document.querySelectorAll(".fpill").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".fpill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.filter;
    renderHistory();
  });
});

// Prediksi Transaksi (100% kompatibel dengan validasi & API backend)
button.addEventListener("click", async function () {
  try {
    const data = JSON.parse(transaction.value);

    if (data === null || typeof data !== "object" || Array.isArray(data)) {
      setResultUI(
        "error",
        "Input Tidak Valid",
        "Input harus berupa satu objek JSON berisi fitur transaksi."
      );
      return;
    }

    for (const feature of requiredFeatures) {
      if (!(feature in data)) {
        setResultUI("error", "Fitur Kurang", "Fitur wajib belum tersedia: " + feature);
        return;
      }
      if (!Number.isFinite(data[feature])) {
        setResultUI(
          "error",
          "Nilai Tidak Valid",
          "Nilai fitur harus berupa angka valid: " + feature
        );
        return;
      }
      if ((feature === "Time" || feature === "Amount") && data[feature] < 0) {
        setResultUI(
          "error",
          "Nilai Negatif",
          "Nilai fitur tidak boleh negatif: " + feature
        );
        return;
      }
    }

    button.disabled = true;
    buttonLabel.textContent = "Memproses...";

    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });

    if (!response.ok) {
      throw new Error("API mengembalikan status: " + response.status);
    }

    const predictionResult = await response.json();
    const fraudPercent = predictionResult.fraud_probability * 100;
    const isFraud =
      predictionResult.prediction === 1 ||
      String(predictionResult.label).toLowerCase() === "fraud";

    setResultUI(
      isFraud ? "fraud" : "safe",
      predictionResult.label,
      "Hasil: " + predictionResult.label + " | Skor Fraud: " + fraudPercent.toFixed(2) + "%",
      fraudPercent
    );

    const now = new Date();
    sessionHistory.unshift({
      label: predictionResult.label,
      isFraud,
      percent: fraudPercent,
      amount: data.Amount,
      payload: data,
      timeLabel: now.toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    });
    renderHistory();
  } catch (error) {
    setResultUI("error", "Gagal", "Gagal memperoleh transaksi: " + error.message);
  } finally {
    button.disabled = false;
    buttonLabel.textContent = "Prediksi Transaksi";
  }
});

checkApiHealth();
