/* StayFund — Editorial Field Desk (100% Client-Side Inference & Canvas Proof) */

let riskModel = null;
let metricsSummary = null;
let uploadedImage = null;
let certReceiptId = null;
let activePetId = "ea159d8da";
let lastRiskPct = 0;
let pendingDonation = { amountUsd: 2, amountMyr: 9, context: "queue", petKey: "bobi", label: "Bobi" };
let demoTotalMyr = 0;
let demoTotalUsd = 0;
let toastTimer = null;

const DAILY_CAP_MYR = 45;
const CARE_DAY_MYR = 9;
const CARE_DAY_USD = 2;
const MYR_PER_USD = 4.5;

const FEATURE_LABELS = {
  is_cat: "Species (Cat vs Dog)",
  log_age: "Age (months)",
  is_female: "Gender (Female)",
  is_mixed_breed: "Mixed breed",
  is_dark_color: "Dark coat",
  is_multi_color: "Multi-color coat",
  MaturitySize: "Maturity size",
  FurLength: "Fur length",
  vaccinated_yes: "Vaccinated",
  dewormed_yes: "Dewormed",
  sterilized_yes: "Sterilized (age proxy)",
  health_issue: "Health issue",
  is_group: "Group listing",
  is_free: "Free adoption fee",
  log_fee: "Fee amount",
  PhotoAmt: "Photo count",
  no_photo: "Missing photo",
  has_video: "Has video",
  has_name: "Has pet name",
  log_desc_len: "Description length",
  has_urgent_kw: "Urgent keywords",
  has_friendly_kw: "Friendly keywords",
};

const PRESETS = {
  senior_dog: {
    petName: "Bobi",
    petId: "ea159d8da",
    photo: "samples/bobi.jpg",
    isCat: "0",
    ageMonths: 84,
    isFemale: "0",
    maturitySize: "3",
    furLength: "1",
    fee: 100,
    photoAmt: 1,
    isMixedBreed: true,
    isDarkColor: true,
    isMultiColor: false,
    vaccinatedYes: false,
    dewormedYes: false,
    sterilizedYes: true,
    healthIssue: false,
    isGroup: false,
    hasVideo: false,
    description:
      "Urgent rescue! Senior stray dog found near market. Needs a patient home and daily meals.",
  },
  fluffy_kitten: {
    petName: "Mochi",
    petId: "4a9793dfb",
    photo: "samples/mochi.jpg",
    isCat: "1",
    ageMonths: 3,
    isFemale: "1",
    maturitySize: "1",
    furLength: "3",
    fee: 0,
    photoAmt: 6,
    isMixedBreed: false,
    isDarkColor: false,
    isMultiColor: true,
    vaccinatedYes: true,
    dewormedYes: true,
    sterilizedYes: false,
    healthIssue: false,
    isGroup: false,
    hasVideo: true,
    description:
      "Playful, sweet, healthy fluffy kitten! Litter trained, very friendly and loving with kids and other cats. Ready for her forever family.",
  },
  stray_cat: {
    petName: "Oyen",
    petId: "42e7de7c0",
    photo: "samples/oyen.jpg",
    isCat: "1",
    ageMonths: 36,
    isFemale: "0",
    maturitySize: "2",
    furLength: "1",
    fee: 50,
    photoAmt: 0,
    isMixedBreed: true,
    isDarkColor: false,
    isMultiColor: false,
    vaccinatedYes: false,
    dewormedYes: true,
    sterilizedYes: false,
    healthIssue: true,
    isGroup: true,
    hasVideo: false,
    description:
      "Rescued stray cat recovering from injury. Looking for sponsor or foster home.",
  },
};

const QUEUE_STATE = [
  { key: "oyen", name: "Oyen", petId: "42e7de7c0", presetKey: "stray_cat", photo: "samples/oyen.jpg", riskPct: null, fundedMyr: 0, verified: true },
  { key: "bobi", name: "Bobi", petId: "ea159d8da", presetKey: "senior_dog", photo: "samples/bobi.jpg", riskPct: null, fundedMyr: 9, verified: true },
  { key: "mochi", name: "Mochi", petId: "4a9793dfb", presetKey: "fluffy_kitten", photo: "samples/mochi.jpg", riskPct: null, fundedMyr: 0, verified: true },
];

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function showToast(msg) {
  const el = document.getElementById("toastBanner");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}

function makeReceiptId() {
  return "SF-DEMO-" + Math.random().toString(16).slice(2, 6).toUpperCase();
}

function getFormValues() {
  const desc = document.getElementById("description").value.trim();
  const feeClipMax = (riskModel && riskModel.fee_clip_max) || 1000;
  const age = Math.max(0, Math.min(240, Number(document.getElementById("ageMonths").value) || 0));
  const fee = Math.max(0, Math.min(feeClipMax, Number(document.getElementById("fee").value) || 0));
  const photoAmt = Math.max(0, Math.min(30, Number(document.getElementById("photoAmt").value) || 0));
  const petName = document.getElementById("petName").value.trim();

  return {
    petName: petName || "Pet",
    rawDesc: desc,
    feeRaw: fee,
    is_cat: Number(document.getElementById("isCat").value),
    log_age: Math.log1p(age),
    is_female: Number(document.getElementById("isFemale").value),
    is_mixed_breed: document.getElementById("isMixedBreed").checked ? 1 : 0,
    is_dark_color: document.getElementById("isDarkColor").checked ? 1 : 0,
    is_multi_color: document.getElementById("isMultiColor").checked ? 1 : 0,
    MaturitySize: Number(document.getElementById("maturitySize").value),
    FurLength: Number(document.getElementById("furLength").value),
    vaccinated_yes: document.getElementById("vaccinatedYes").checked ? 1 : 0,
    dewormed_yes: document.getElementById("dewormedYes").checked ? 1 : 0,
    sterilized_yes: document.getElementById("sterilizedYes").checked ? 1 : 0,
    health_issue: document.getElementById("healthIssue").checked ? 1 : 0,
    is_group: document.getElementById("isGroup").checked ? 1 : 0,
    is_free: fee === 0 ? 1 : 0,
    log_fee: Math.log1p(fee),
    PhotoAmt: photoAmt,
    no_photo: photoAmt === 0 ? 1 : 0,
    has_video: document.getElementById("hasVideo").checked ? 1 : 0,
    has_name: petName.length > 0 ? 1 : 0,
    log_desc_len: Math.log1p(Math.min(desc.length, 3000)),
    has_urgent_kw: /\b(urgent|rescue|stray|injured|abandon|sick|help|senior|blind)\b/i.test(desc) ? 1 : 0,
    has_friendly_kw: /\b(friendly|playful|gentle|sweet|loving|cute|calm|healthy|trained|litter|vaccine)\b/i.test(desc) ? 1 : 0,
  };
}

function evaluateAbuseGuardrails(v) {
  const flags = [];
  const urgentHits = (v.rawDesc.match(/\b(urgent|rescue|stray|injured|abandon|sick|help|senior|blind)\b/gi) || []).length;
  if (urgentHits >= 4) {
    flags.push(`Possible keyword stuffing (${urgentHits} urgency terms). Listings require manual PetID review before entering the paid donor queue.`);
  }
  if (v.no_photo === 1) {
    flags.push("Missing photo detected. Unverified zero-photo listings are held from automated donor routing until at least 1 photo is attached.");
  }
  if (v.rawDesc.length > 0 && v.rawDesc.length < 30) {
    flags.push("Very short description (<30 chars). Add verifiable context before requesting sponsorship.");
  }
  const box = document.getElementById("abuseGuardrailBox");
  const txt = document.getElementById("abuseGuardrailText");
  if (flags.length > 0) {
    txt.textContent = flags[0];
    box.hidden = false;
  } else {
    box.hidden = true;
  }
}

function scoreFeatures(v) {
  if (!riskModel) return { prob: 0, pct: 0, contribs: [] };
  let logit = riskModel.intercept;
  const contribs = [];

  riskModel.features.forEach((feat, i) => {
    const z = (v[feat] - riskModel.means[i]) / (riskModel.stds[i] || 1);
    const c = z * riskModel.weights[i];
    logit += c;
    let label = FEATURE_LABELS[feat] || feat;
    if (feat === "is_free") label = v[feat] === 1 ? "Free adoption fee" : "Paid adoption fee";
    else if (feat === "is_cat") label = v[feat] === 1 ? "Species: Cat" : "Species: Dog";
    else if (feat === "no_photo") label = v[feat] === 1 ? "Missing photo" : "Has photo(s)";
    else if (feat === "is_mixed_breed") label = v[feat] === 1 ? "Mixed breed" : "Single breed";
    else if (feat === "is_dark_color") label = v[feat] === 1 ? "Dark coat" : "Lighter coat";
    else if (feat === "sterilized_yes") label = v[feat] === 1 ? "Sterilized (age proxy)" : "Not sterilized";
    contribs.push({ label, val: c });
  });

  // Zero train-serving skew: L2 norm uses ALL 300 exported TF-IDF vocabulary words
  const tokens = (v.rawDesc || "").toLowerCase().match(/\b[a-z]{3,}\b/g) || [];
  if (tokens.length > 0 && riskModel.tfidf) {
    const counts = {};
    for (const t of tokens) counts[t] = (counts[t] || 0) + 1;
    let normSq = 0;
    const weighted = [];
    for (const [word, cnt] of Object.entries(counts)) {
      const entry = riskModel.tfidf[word];
      if (!entry) continue;
      const val = cnt * entry.idf;
      normSq += val * val;
      weighted.push({ word, val, w: entry.w });
    }
    const norm = Math.sqrt(normSq) || 1;
    for (const item of weighted) {
      const c = (item.val / norm) * item.w;
      logit += c;
      contribs.push({ label: `Word “${item.word}”`, val: c });
    }
  }

  const prob = sigmoid(logit);
  return { prob, pct: Math.round(prob * 100), contribs };
}

function presetToFeatures(p) {
  const feeClipMax = (riskModel && riskModel.fee_clip_max) || 1000;
  const age = Math.max(0, Math.min(240, Number(p.ageMonths) || 0));
  const fee = Math.max(0, Math.min(feeClipMax, Number(p.fee) || 0));
  const photoAmt = Math.max(0, Math.min(30, Number(p.photoAmt) || 0));
  const desc = (p.description || "").trim();
  return {
    petName: p.petName || "Pet",
    rawDesc: desc,
    feeRaw: fee,
    is_cat: Number(p.isCat),
    log_age: Math.log1p(age),
    is_female: Number(p.isFemale),
    is_mixed_breed: p.isMixedBreed ? 1 : 0,
    is_dark_color: p.isDarkColor ? 1 : 0,
    is_multi_color: p.isMultiColor ? 1 : 0,
    MaturitySize: Number(p.maturitySize),
    FurLength: Number(p.furLength),
    vaccinated_yes: p.vaccinatedYes ? 1 : 0,
    dewormed_yes: p.dewormedYes ? 1 : 0,
    sterilized_yes: p.sterilizedYes ? 1 : 0,
    health_issue: p.healthIssue ? 1 : 0,
    is_group: p.isGroup ? 1 : 0,
    is_free: fee === 0 ? 1 : 0,
    log_fee: Math.log1p(fee),
    PhotoAmt: photoAmt,
    no_photo: photoAmt === 0 ? 1 : 0,
    has_video: p.hasVideo ? 1 : 0,
    has_name: (p.petName || "").trim().length > 0 ? 1 : 0,
    log_desc_len: Math.log1p(Math.min(desc.length, 3000)),
    has_urgent_kw: /\b(urgent|rescue|stray|injured|abandon|sick|help|senior|blind)\b/i.test(desc) ? 1 : 0,
    has_friendly_kw: /\b(friendly|playful|gentle|sweet|loving|cute|calm|healthy|trained|litter|vaccine)\b/i.test(desc) ? 1 : 0,
  };
}

function refreshQueueScores() {
  if (!riskModel) return;
  QUEUE_STATE.forEach((item) => {
    const p = PRESETS[item.presetKey];
    if (p) {
      item.riskPct = scoreFeatures(presetToFeatures(p)).pct;
    }
  });
}

function predictAdoptionRisk() {
  if (!riskModel) return;
  const v = getFormValues();
  const { pct, contribs } = scoreFeatures(v);
  lastRiskPct = pct;

  document.getElementById("riskPercent").textContent = `${lastRiskPct}%`;
  const meterFill = document.getElementById("meterFill");
  meterFill.style.width = `${lastRiskPct}%`;

  const badge = document.getElementById("urgencyBadge");
  if (lastRiskPct >= 50) {
    badge.className = "status-tag status-critical";
    badge.textContent = "Critical urgency";
    meterFill.style.backgroundColor = "#b8422a";
  } else if (lastRiskPct >= 35) {
    badge.className = "status-tag status-high";
    badge.textContent = "High risk";
    meterFill.style.backgroundColor = "#b8422a";
  } else if (lastRiskPct >= 22) {
    badge.className = "status-tag status-warn";
    badge.textContent = "Moderate risk";
    meterFill.style.backgroundColor = "#8c5c12";
  } else {
    badge.className = "status-tag status-ok";
    badge.textContent = "Low risk";
    meterFill.style.backgroundColor = "#214034";
  }

  const basePct = (riskModel.base_rate * 100).toFixed(1);
  document.getElementById("riskSummary").textContent =
    `Dataset base rate: ${basePct}% unadopted past 100 days`;
  document.getElementById("baseTick").style.left = `${basePct}%`;
  document.getElementById("baseLabel").style.left = `${basePct}%`;
  document.getElementById("baseLabel").textContent = `Base ${Math.round(riskModel.base_rate * 100)}%`;

  evaluateAbuseGuardrails(v);

  contribs.sort((a, b) => Math.abs(b.val) - Math.abs(a.val));
  const top = contribs.slice(0, 6);
  const maxAbs = Math.max(0.25, ...top.map((d) => Math.abs(d.val)));
  document.getElementById("factorBars").innerHTML = top
    .map((d) => {
      const pct = Math.min(100, Math.round((Math.abs(d.val) / maxAbs) * 100));
      const cls = d.val >= 0 ? "risk" : "safe";
      const sign = d.val >= 0 ? "+" : "";
      return `
        <div class="driver-row">
          <span class="driver-name" title="${d.label}">${d.label}</span>
          <div class="driver-track"><div class="driver-fill ${cls}" style="width:${pct}%"></div></div>
          <span class="driver-val">${sign}${d.val.toFixed(2)}</span>
        </div>`;
    })
    .join("");

  const fixes = [];
  if (v.PhotoAmt < 3) fixes.push("Add 3–6 clear daylight photos; photo count strongly correlates with faster adoption.");
  if (v.rawDesc.length < 180) fixes.push("Expand the description past 180 characters with daily habits, temperament, and care needs.");
  if (!v.has_video) fixes.push("Attach a short 10-second video clip showing movement and interaction to raise adopter trust.");
  if (v.is_free === 0) fixes.push("Clarify what the MYR adoption fee covers (vaccines, deworming, transport).");
  if (!v.has_friendly_kw) fixes.push("Mention accurate positive traits (friendly, calm, playful, gentle, trained) where truthful.");
  if (fixes.length === 0) fixes.push("Listing fundamentals look strong. Share a free HD adoption poster to widen reach.");

  document.getElementById("fixList").innerHTML = fixes
    .slice(0, 3)
    .map((f, idx) => `<li><span class="list-dash">0${idx + 1}</span><span>${f}</span></li>`)
    .join("");

  document.getElementById("shelterActionTitle").textContent = `Publish ${v.petName}’s free adoption poster`;
  document.getElementById("shelterActionCopy").textContent =
    lastRiskPct >= 35
      ? `${v.petName} ranks at ${lastRiskPct}% long-wait risk and qualifies for priority placement in the donor queue once PetID is verified.`
      : `${v.petName} shows healthy adoption momentum (${lastRiskPct}% risk). Export a clean HD poster at zero cost.`;
}

function renderUrgentQueue() {
  const sorted = [...QUEUE_STATE].sort((a, b) => (b.riskPct ?? -1) - (a.riskPct ?? -1));
  document.getElementById("urgentQueueList").innerHTML = sorted
    .map((item) => {
      const capPct = Math.min(100, Math.round((item.fundedMyr / DAILY_CAP_MYR) * 100));
      const capped = item.fundedMyr >= DAILY_CAP_MYR;
      const riskVal = item.riskPct === null ? "--" : `${item.riskPct}% risk`;
      const riskCls = (item.riskPct ?? 0) >= 50 ? "status-critical" : (item.riskPct ?? 0) >= 35 ? "status-high" : "status-ok";
      return `
        <article class="queue-card">
          <div class="queue-top">
            <img src="${item.photo}" alt="${item.name}" width="48" height="48" />
            <div class="queue-meta">
              <strong>${item.name}</strong>
              <small>PetID ${item.petId} · Verified</small>
            </div>
            <span class="status-tag ${riskCls}" style="margin-left:auto;">${riskVal}</span>
          </div>
          <div>
            <div class="queue-cap-row">
              <span>Today: RM${item.fundedMyr} / RM${DAILY_CAP_MYR} cap</span>
              <span>${capPct}%</span>
            </div>
            <div class="meter-track"><div class="meter-fill ${capped ? "fill-muted" : "fill-signal"}" style="width:${capPct}%"></div></div>
          </div>
          <button type="button" class="btn btn-ink btn-sm" data-queue-sponsor="${item.key}" ${capped ? "disabled" : ""}>
            ${capped ? "Daily cap reached" : `Sponsor 1 day (RM${CARE_DAY_MYR} / ~$${CARE_DAY_USD})`}
          </button>
        </article>`;
    })
    .join("");

  document.querySelectorAll("[data-queue-sponsor]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = QUEUE_STATE.find((q) => q.key === btn.dataset.queueSponsor);
      if (!item) return;
      openDonationModal({ amountUsd: CARE_DAY_USD, amountMyr: CARE_DAY_MYR, context: "queue", petKey: item.key, label: item.name });
    });
  });

  document.getElementById("sessionTotalLabel").textContent = `RM${demoTotalMyr} (~$${demoTotalUsd.toFixed(0)})`;
}

function sendPetToStudio() {
  const name = document.getElementById("petName").value.trim() || "Bobi";
  document.getElementById("cardMode").value = "adoption";
  document.getElementById("cardPetName").value = name;
  document.getElementById("cardCaption").value =
    `${lastRiskPct}% long-wait risk · Visit PetFinder.my to sponsor 1 day for ${name}.`;
  updateCardModeUI();
  switchTab("studio", true);
  renderCard();
}

function updateCardModeUI() {
  const mode = document.getElementById("cardMode").value;
  const badge = document.getElementById("hdBadge");
  const primaryBtn = document.getElementById("downloadPrimaryBtn");
  const certBtn = document.getElementById("unlockCertBtn");
  const note = document.getElementById("certNote");

  if (mode === "adoption") {
    badge.className = "status-tag status-ok";
    badge.textContent = "Free HD · No watermark";
    primaryBtn.textContent = "Download Free HD Poster (PNG)";
    certBtn.hidden = true;
    note.textContent = "Shelter posters are always watermark-free and include a PetFinder.my donor link and QR placeholder.";
  } else if (certReceiptId) {
    badge.className = "status-tag status-ok";
    badge.textContent = `Receipt ${certReceiptId}`;
    primaryBtn.textContent = "Download Verified Certificate (PNG)";
    certBtn.hidden = true;
    note.textContent = `Demo receipt ${certReceiptId} issued. In production, this ID is signed by a server-side payment webhook.`;
  } else {
    badge.className = "status-tag status-warn";
    badge.textContent = "Optional donor reward";
    primaryBtn.textContent = "Download Preview (PNG)";
    certBtn.hidden = false;
    note.textContent = "Supporter Certificates are an optional reward for donors or pet owners sponsoring 1 day of shelter care (RM9 / ~$2 at 4.50 MYR/USD).";
  }
}

// ---------------------------------------------------------------------------
// CARD STUDIO: PIXEL CHECK & 1080x1350 POSTER WITH REALISTIC QR FOOTER
// ---------------------------------------------------------------------------
function loadSampleImage(src, petName, petId) {
  const img = new Image();
  img.onload = () => {
    uploadedImage = img;
    if (petName) document.getElementById("cardPetName").value = petName;
    if (petId) activePetId = petId;
    analyzeImagePixels(img);
    renderCard();
  };
  img.onerror = () => {
    document.getElementById("photoVerdict").className = "status-tag status-high";
    document.getElementById("photoVerdict").textContent = "Load failed";
    document.getElementById("photoScore").textContent = "--";
    document.getElementById("photoTips").innerHTML =
      `<li><span class="list-dash">01</span><span>Could not load sample image <code>${src}</code>. Upload a local photo instead.</span></li>`;
  };
  img.src = src;
}

function analyzeImagePixels(img) {
  const off = document.createElement("canvas");
  const maxDim = 256;
  const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
  off.width = Math.max(16, Math.round(img.width * scale));
  off.height = Math.max(16, Math.round(img.height * scale));
  const ctx = off.getContext("2d");
  ctx.drawImage(img, 0, 0, off.width, off.height);
  const { data, width, height } = ctx.getImageData(0, 0, off.width, off.height);

  const n = width * height;
  const lum = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const idx = i * 4;
    const y = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
    lum[i] = y;
    sum += y;
  }
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = lum[i] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / n);

  let lapSum = 0, lapSq = 0, count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const lap = -4 * lum[i] + lum[i - 1] + lum[i + 1] + lum[i - width] + lum[i + width];
      lapSum += lap;
      lapSq += lap * lap;
      count++;
    }
  }
  const lapMean = lapSum / (count || 1);
  const sharp = Math.sqrt(Math.max(0, lapSq / (count || 1) - lapMean * lapMean));

  const brightScore = Math.max(0, 100 - Math.abs(mean - 128) * 1.15);
  const contrastScore = Math.min(100, (std / 58) * 100);
  const sharpScore = Math.min(100, (sharp / 26) * 100);
  const resScore = Math.min(100, (Math.min(img.width, img.height) / 720) * 100);
  const total = Math.round(brightScore * 0.28 + contrastScore * 0.26 + sharpScore * 0.28 + resScore * 0.18);

  document.getElementById("photoScore").textContent = total;
  document.getElementById("mBright").textContent = `${Math.round((mean / 255) * 100)}%`;
  document.getElementById("mContrast").textContent = `${Math.round(std)}`;
  document.getElementById("mSharp").textContent = `${Math.round(sharp)}`;
  document.getElementById("mRes").textContent = `${img.width}×${img.height}`;

  const verdict = document.getElementById("photoVerdict");
  if (total >= 78) { verdict.className = "status-tag status-ok"; verdict.textContent = "Ready to share"; }
  else if (total >= 58) { verdict.className = "status-tag status-warn"; verdict.textContent = "Usable"; }
  else { verdict.className = "status-tag status-high"; verdict.textContent = "Retake advised"; }

  const tips = [];
  if (mean < 85) tips.push("Underexposed — move closer to window light or diffuse daylight.");
  if (mean > 195) tips.push("Overexposed — step out of harsh direct light or disable flash.");
  if (std < 36) tips.push("Low contrast — use a plain backdrop that separates fur from background.");
  if (sharp < 14) tips.push("Soft focus — steady the camera and tap to focus on the eyes.");
  if (Math.min(img.width, img.height) < 600) tips.push("Low resolution — upload the original camera file for crisp sharing.");
  if (tips.length === 0) tips.push("Balanced lighting, contrast, and edge sharpness for fundraising cards.");

  document.getElementById("photoTips").innerHTML = tips
    .slice(0, 3)
    .map((t, i) => `<li><span class="list-dash">0${i + 1}</span><span>${t}</span></li>`)
    .join("");
}

function drawQrPlaceholder(ctx, x, y, size, seedStr, fg, bg) {
  ctx.fillStyle = bg;
  ctx.fillRect(x, y, size, size);
  const cells = 9;
  const pad = Math.round(size * 0.1);
  const step = (size - pad * 2) / cells;
  ctx.fillStyle = fg;

  // Deterministic pseudo-QR finder pattern from PetID (visual placeholder for production QR URL)
  let h = 0;
  for (let i = 0; i < seedStr.length; i++) h = (h * 31 + seedStr.charCodeAt(i)) >>> 0;
  for (let r = 0; r < cells; r++) {
    for (let c = 0; c < cells; c++) {
      const inTL = r < 3 && c < 3;
      const inTR = r < 3 && c >= cells - 3;
      const inBL = r >= cells - 3 && c < 3;
      const corner = (inTL || inTR || inBL) && !(r === 1 && c === 1) && !(r === 1 && c === cells - 2) && !(r === cells - 2 && c === 1);
      h = (h * 1103515245 + 12345) >>> 0;
      if (corner || (h % 3 === 0)) {
        ctx.fillRect(x + pad + c * step, y + pad + r * step, step - 1, step - 1);
      }
    }
  }
}

function renderCard() {
  const canvas = document.getElementById("cardCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;

  const themeKey = document.getElementById("cardTheme").value;
  const mode = document.getElementById("cardMode").value;
  const name = document.getElementById("cardPetName").value.trim() || "Bobi";
  const caption = document.getElementById("cardCaption").value.trim() || "Sponsor one day of shelter care.";

  const themes = {
    forest: { bg: "#214034", ink: "#FBF9F5", sub: "#CFDCD4", rule: "rgba(251,249,245,0.28)" },
    rust: { bg: "#9E3B26", ink: "#FBF9F5", sub: "#F3D9D1", rule: "rgba(251,249,245,0.28)" },
    paper: { bg: "#F6F3EC", ink: "#1C1B19", sub: "#5C574E", rule: "#C9C1B2" },
  };
  const t = themes[themeKey] || themes.forest;

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = t.sub;
  ctx.font = "500 22px 'IBM Plex Mono', monospace";
  ctx.fillText(mode === "adoption" ? "ADOPTION & CARE POSTER" : "SUPPORTER CERTIFICATE", 68, 86);
  ctx.textAlign = "right";
  ctx.fillText(`PETID ${activePetId.toUpperCase()}`, W - 68, 86);
  ctx.textAlign = "left";

  ctx.strokeStyle = t.rule;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(68, 108);
  ctx.lineTo(W - 68, 108);
  ctx.stroke();

  const px = 68, py = 138, pw = W - 136, ph = 790;
  ctx.save();
  ctx.beginPath();
  ctx.rect(px, py, pw, ph);
  ctx.clip();

  if (uploadedImage) {
    const imgRatio = uploadedImage.width / uploadedImage.height;
    const boxRatio = pw / ph;
    let sx = 0, sy = 0, sw = uploadedImage.width, sh = uploadedImage.height;
    if (imgRatio > boxRatio) {
      sw = uploadedImage.height * boxRatio;
      sx = (uploadedImage.width - sw) / 2;
    } else {
      sh = uploadedImage.width / boxRatio;
      sy = (uploadedImage.height - sh) / 2;
    }
    ctx.drawImage(uploadedImage, sx, sy, sw, sh, px, py, pw, ph);
  } else {
    ctx.fillStyle = "#E6E0D3";
    ctx.fillRect(px, py, pw, ph);
  }

  // Only show preview bar on UNVERIFIED supporter certificates; shelter posters are always clean HD!
  if (mode === "supporter" && !certReceiptId) {
    ctx.fillStyle = "rgba(28, 27, 25, 0.72)";
    ctx.fillRect(px, py + ph - 52, pw, 52);
    ctx.fillStyle = "#FBF9F5";
    ctx.font = "500 20px 'IBM Plex Mono', monospace";
    ctx.fillText("SUPPORTER PREVIEW · CONFIRM RM9 (~$2) FOR RECEIPT ID", px + 24, py + ph - 19);
  }
  ctx.restore();

  ctx.fillStyle = t.ink;
  ctx.font = "400 88px 'Newsreader', Georgia, serif";
  ctx.fillText(name, 68, 1034);

  ctx.fillStyle = t.sub;
  ctx.font = "400 32px 'IBM Plex Sans', sans-serif";
  wrapText(ctx, caption, 68, 1092, W - 260, 44, 2);

  // Explicitly labeled DEMO QR placeholder for PetFinder.my sharing
  drawQrPlaceholder(ctx, W - 180, 996, 112, activePetId, "#1C1B19", "#FBF9F5");
  ctx.fillStyle = t.sub;
  ctx.font = "500 14px 'IBM Plex Mono', monospace";
  ctx.textAlign = "center";
  ctx.fillText("DEMO QR", W - 124, 1128);
  ctx.textAlign = "left";

  ctx.strokeStyle = t.rule;
  ctx.beginPath();
  ctx.moveTo(68, 1208);
  ctx.lineTo(W - 68, 1208);
  ctx.stroke();

  ctx.fillStyle = t.ink;
  ctx.font = "500 24px 'IBM Plex Mono', monospace";
  const footerLine = mode === "supporter" && certReceiptId
    ? `VERIFIED RECEIPT ${certReceiptId} · 1 CARE DAY FUNDED`
    : "VISIT PETFINDER.MY TO SPONSOR · RM9 (~$2) / DAY";
  ctx.fillText(footerLine, 68, 1260);

  ctx.fillStyle = t.sub;
  ctx.font = "400 21px 'IBM Plex Mono', monospace";
  ctx.fillText(`SEARCH PETID ${activePetId.toUpperCase()} ON PETFINDER.MY`, 68, 1296);
}

function wrapText(ctx, text, x, y, maxWidth, lineHeight, maxLines) {
  const words = text.split(/\s+/).filter(Boolean);
  let line = "";
  let lineCount = 0;
  for (let n = 0; n < words.length; n++) {
    const testLine = line ? `${line} ${words[n]}` : words[n];
    if (ctx.measureText(testLine).width > maxWidth && line) {
      ctx.fillText(line, x, y);
      line = words[n];
      y += lineHeight;
      lineCount++;
      if (lineCount >= maxLines - 1) {
        ctx.fillText(words.slice(n).join(" "), x, y, maxWidth);
        return;
      }
    } else {
      line = testLine;
    }
  }
  if (line) ctx.fillText(line, x, y, maxWidth);
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => {
      uploadedImage = img;
      analyzeImagePixels(img);
      renderCard();
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

function downloadCanvas(filename) {
  const a = document.createElement("a");
  a.download = filename;
  a.href = document.getElementById("cardCanvas").toDataURL("image/png");
  a.click();
}

// ---------------------------------------------------------------------------
// TAB 3: DYNAMICALLY POPULATED FROM metrics_summary.json (ZERO HARDCODED DRIFT)
// ---------------------------------------------------------------------------
function populateValidationTab() {
  if (!metricsSummary) return;

  const kb = (metricsSummary.unit_economics.bundle_size_bytes / 1024).toFixed(1);
  document.getElementById("bundleSizeLabel").textContent = `${kb} KB`;

  const gkf = metricsSummary.cv_results.stratified_group_kfold;
  const skf = metricsSummary.cv_results.stratified_kfold;
  document.getElementById("kpiAuc").textContent = gkf.deployed_tabular_nlp_lr.roc_auc.toFixed(4);

  const baseRev = metricsSummary.revenue_scenarios_per_1k.find((r) => r.scenario === "Base");
  if (baseRev) {
    document.getElementById("kpiNetRev").textContent = `$${baseRev.net_fpx_usd.toFixed(0)}`;
  }

  // Model A CV Table (both schemes)
  const modelRows = [
    ["Stratified · Baseline LogReg", skf.baseline_tabular_lr, false],
    ["Stratified · Tabular+300 TF-IDF", skf.deployed_tabular_nlp_lr, false],
    ["Stratified · LightGBM (Tab)", skf.lightgbm_benchmark, false],
    ["GroupKFold · Baseline LogReg", gkf.baseline_tabular_lr, false],
    ["GroupKFold · Deployed JSON (300w)", gkf.deployed_tabular_nlp_lr, true],
    ["GroupKFold · LightGBM (Tab)", gkf.lightgbm_benchmark, false],
  ];
  document.getElementById("modelATableBody").innerHTML = modelRows
    .map(([label, m, hi]) => `
      <tr class="${hi ? "row-selected" : ""}">
        <td>${hi ? `<strong>${label}</strong>` : label}</td>
        <td>${m.roc_auc.toFixed(4)}</td>
        <td>${m.pr_auc.toFixed(4)}</td>
        <td>${m.brier.toFixed(4)}</td>
      </tr>`)
    .join("");

  // Revenue table
  document.getElementById("revenueTableBody").innerHTML = metricsSummary.revenue_scenarios_per_1k
    .map((r) => `
      <tr class="${r.scenario === "Base" ? "row-selected" : ""}">
        <td><strong>${r.scenario}</strong> (${r.conversion_pct}% × $${r.avg_donation_usd})</td>
        <td>$${r.gross_usd.toFixed(0)}</td>
        <td><strong>$${r.net_fpx_usd.toFixed(2)}</strong> (RM${r.net_fpx_myr.toFixed(0)})</td>
        <td>$${r.net_stripe_usd.toFixed(2)}</td>
      </tr>`)
    .join("");

  // Subgroup error analysis table
  document.getElementById("subgroupTableBody").innerHTML = metricsSummary.subgroup_error_analysis
    .map((s) => `
      <tr>
        <td>${s.subgroup}</td>
        <td>${s.count.toLocaleString()}</td>
        <td>${s.base_rate_pct.toFixed(1)}%</td>
        <td>${s.mean_pred_pct.toFixed(1)}%</td>
        <td>${s.roc_auc.toFixed(4)}</td>
      </tr>`)
    .join("");

  const ec = metricsSummary.error_counts;
  document.getElementById("errorCountNote").textContent =
    `Unseen-rescuer error counts: ${ec.high_conf_fp_count} high-confidence false positives (pred ≥65%, adopted fast) and ${ec.high_conf_fn_count} false negatives (pred ≤15%, waited >100d). Seniors (≥60m) are slightly over-predicted due to linear age extrapolation.`;

  // Model B table
  const mb = metricsSummary.model_b_photo_appeal;
  document.getElementById("modelBTableBody").innerHTML = `
    <tr><td>Mean baseline</td><td>${mb.mean_baseline_rmse.toFixed(4)}</td><td>Always ${metricsSummary.datasets.pawpularity_mean}</td></tr>
    <tr class="row-selected"><td>Ridge (12 binary flags)</td><td>${mb.deployed_ridge_rmse.toFixed(4)}</td><td>Near-zero signal</td></tr>
    <tr><td>LightGBM benchmark</td><td>${mb.lightgbm_benchmark_rmse.toFixed(4)}</td><td>Weak metadata</td></tr>
  `;

  updateSimulation();
}

function updateSimulation() {
  if (!metricsSummary) return;
  const budget = Number(document.getElementById("budgetSelect").value);
  const row = metricsSummary.allocation_simulation.find((r) => r.budget_usd === budget);
  if (!row) return;
  const stayCount = row.stayfund_at_risk_reached ?? row.pawlift_at_risk_reached;
  const stayPct = row.precision_stayfund_pct ?? row.precision_pawlift_pct;
  document.getElementById("simRandomText").textContent =
    `${row.random_at_risk_reached} at-risk pets (${row.precision_random_pct}%)`;
  document.getElementById("simPawText").textContent =
    `${stayCount} at-risk pets (${stayPct}% · +${row.uplift_pct}%)`;
  document.getElementById("simRandomBar").style.width = `${Math.min(100, row.precision_random_pct)}%`;
  document.getElementById("simPawBar").style.width = `${Math.min(100, stayPct)}%`;
}

// ---------------------------------------------------------------------------
// NAVIGATION & MODAL
// ---------------------------------------------------------------------------
function switchTab(tabId, moveFocus = false) {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  tabs.forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
    if (active) {
      btn.scrollIntoView({ block: "nearest", inline: "nearest" });
      if (moveFocus) btn.focus();
    }
  });
  document.querySelectorAll('[role="tabpanel"]').forEach((panel) => {
    panel.hidden = panel.id === `tab-${tabId}` ? false : "until-found";
  });
  if (tabId === "studio") renderCard();
}

function openDonationModal(opts) {
  pendingDonation = opts;
  document.getElementById("modalPetTarget").textContent = opts.label;
  document.getElementById("modalAmount").textContent = `RM${opts.amountMyr} (~$${opts.amountUsd.toFixed(2)})`;
  const days = Math.max(1, Math.round(opts.amountUsd / 2));
  document.getElementById("modalImpact").textContent = `${days} day${days > 1 ? "s" : ""} of food & care`;
  document.getElementById("modalTitle").textContent =
    opts.context === "certificate" ? "Issue Verified Supporter Receipt" : "Sponsor Daily Shelter Care";
  document.getElementById("confirmDemoBtn").textContent =
    opts.context === "certificate" ? "Confirm demo donation & issue receipt" : "Confirm demo sponsorship";
  document.getElementById("donateModal").showModal();
}

function closeSponsorModal() {
  document.getElementById("donateModal").close();
}

// ---------------------------------------------------------------------------
// INIT
// ---------------------------------------------------------------------------
async function init() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  tabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        switchTab(tabs[nextIdx].dataset.tab, true);
      }
    });
  });

  document.querySelectorAll('[role="tabpanel"]').forEach((panel) => {
    panel.addEventListener("beforematch", () => switchTab(panel.id.replace("tab-", "")));
  });

  document.getElementById("sendToStudioBtn").addEventListener("click", sendPetToStudio);
  document.getElementById("sponsorDayBtn").addEventListener("click", () => {
    const petName = document.getElementById("petName").value.trim() || "Pet";
    const matched = QUEUE_STATE.find((q) => q.petId === activePetId);
    openDonationModal({
      amountUsd: CARE_DAY_USD,
      amountMyr: CARE_DAY_MYR,
      context: "shelter",
      petKey: matched ? matched.key : null,
      label: petName,
    });
  });

  // Reset activePetId when the user manually types a custom pet name (prevents stale Bobi PetID)
  document.getElementById("petName").addEventListener("input", () => {
    const typed = document.getElementById("petName").value.trim().toLowerCase();
    const match = Object.values(PRESETS).find((p) => p.petName.toLowerCase() === typed);
    activePetId = match ? match.petId : "DEMO-NEW";
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      activePetId = p.petId;
      document.getElementById("petName").value = p.petName;
      document.getElementById("isCat").value = p.isCat;
      document.getElementById("ageMonths").value = p.ageMonths;
      document.getElementById("isFemale").value = p.isFemale;
      document.getElementById("maturitySize").value = p.maturitySize;
      document.getElementById("furLength").value = p.furLength;
      document.getElementById("fee").value = p.fee;
      document.getElementById("photoAmt").value = p.photoAmt;
      document.getElementById("isMixedBreed").checked = p.isMixedBreed;
      document.getElementById("isDarkColor").checked = p.isDarkColor;
      document.getElementById("isMultiColor").checked = p.isMultiColor;
      document.getElementById("vaccinatedYes").checked = p.vaccinatedYes;
      document.getElementById("dewormedYes").checked = p.dewormedYes;
      document.getElementById("sterilizedYes").checked = p.sterilizedYes;
      document.getElementById("healthIssue").checked = p.healthIssue;
      document.getElementById("isGroup").checked = p.isGroup;
      document.getElementById("hasVideo").checked = p.hasVideo;
      document.getElementById("description").value = p.description;
      predictAdoptionRisk();
      if (p.photo) loadSampleImage(p.photo, p.petName, p.petId);
    });
  });

  document.getElementById("petForm").addEventListener("input", predictAdoptionRisk);
  document.getElementById("petForm").addEventListener("change", predictAdoptionRisk);

  const dropZone = document.getElementById("dropZone");
  const photoInput = document.getElementById("photoInput");
  photoInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); photoInput.click(); }
  });
  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });

  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => loadSampleImage(btn.dataset.sample, btn.dataset.name, btn.dataset.petid));
  });

  ["cardPetName", "cardTheme", "cardMode", "cardCaption"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      if (id === "cardPetName") {
        const typed = document.getElementById("cardPetName").value.trim().toLowerCase();
        const match = Object.values(PRESETS).find((p) => p.petName.toLowerCase() === typed);
        activePetId = match ? match.petId : "DEMO-NEW";
      }
      updateCardModeUI();
      renderCard();
    });
    document.getElementById(id).addEventListener("change", () => { updateCardModeUI(); renderCard(); });
  });

  document.getElementById("downloadPrimaryBtn").addEventListener("click", () => {
    const mode = document.getElementById("cardMode").value;
    downloadCanvas(mode === "adoption" ? "stayfund-shelter-poster-HD.png" : "stayfund-supporter-certificate.png");
    showToast(mode === "adoption" ? "Free HD Shelter Poster downloaded (no watermark)." : "Certificate PNG downloaded.");
  });

  document.getElementById("unlockCertBtn").addEventListener("click", () => {
    const name = document.getElementById("cardPetName").value.trim() || "Pet";
    const matched = QUEUE_STATE.find((q) => q.petId === activePetId);
    openDonationModal({
      amountUsd: CARE_DAY_USD,
      amountMyr: CARE_DAY_MYR,
      context: "certificate",
      petKey: matched ? matched.key : null,
      label: `${name} Supporter Certificate`,
    });
  });

  const dialog = document.getElementById("donateModal");
  document.getElementById("modalCloseBtn").addEventListener("click", closeSponsorModal);
  dialog.addEventListener("click", (e) => { if (e.target === dialog) closeSponsorModal(); });

  // Fixed: ALL confirmation contexts update live state + receipt toast!
  document.getElementById("confirmDemoBtn").addEventListener("click", () => {
    const receipt = makeReceiptId();
    demoTotalMyr += pendingDonation.amountMyr;
    demoTotalUsd += pendingDonation.amountUsd;

    const qItem = QUEUE_STATE.find((q) => q.key === pendingDonation.petKey);
    if (qItem) {
      qItem.fundedMyr = Math.min(DAILY_CAP_MYR, qItem.fundedMyr + pendingDonation.amountMyr);
    }

    if (pendingDonation.context === "certificate") {
      certReceiptId = receipt;
      updateCardModeUI();
      renderCard();
      showToast(`Demo receipt ${receipt} issued — RM${pendingDonation.amountMyr} (~$${pendingDonation.amountUsd}) routed to shelter care.`);
    } else {
      showToast(`Demo sponsorship logged (${receipt}): RM${pendingDonation.amountMyr} (~$${pendingDonation.amountUsd}) for ${pendingDonation.label}.`);
    }
    renderUrgentQueue();
    closeSponsorModal();
  });

  document.getElementById("budgetSelect").addEventListener("change", updateSimulation);

  renderUrgentQueue();
  updateCardModeUI();

  try {
    const [riskRes, sumRes] = await Promise.all([
      fetch("./models/adoption_risk_model.json?v=3"),
      fetch("./models/metrics_summary.json?v=3"),
    ]);
    if (!riskRes.ok || !sumRes.ok) {
      throw new Error(`HTTP ${riskRes.status} / ${sumRes.status} loading JSON models`);
    }
    riskModel = await riskRes.json();
    metricsSummary = await sumRes.json();

    refreshQueueScores();
    renderUrgentQueue();
    predictAdoptionRisk();
    populateValidationTab();
    loadSampleImage("samples/bobi.jpg", "Bobi", "ea159d8da");

    // Eliminate Google Fonts race condition on HTML5 Canvas
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => renderCard());
    }
  } catch (err) {
    console.error("Model load failed:", err);
    const banner = document.getElementById("loadErrorBanner");
    banner.textContent =
      `Could not load ML model artifacts (${err.message}). Make sure the app is served over HTTP with ./models/*.json accessible.`;
    banner.hidden = false;
  }
}

init();
