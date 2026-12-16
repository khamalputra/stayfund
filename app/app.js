/* PawLift — Editorial Field Desk (100% Client-Side Inference & Canvas Proof) */

let riskModel = null;
let metricsSummary = null;
let uploadedImage = null;
let hdUnlocked = false;
let lastRiskPct = 0;
let pendingModalContext = "hd";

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

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function getFormValues() {
  const desc = document.getElementById("description").value.trim();
  const age = Math.max(0, Math.min(240, Number(document.getElementById("ageMonths").value) || 0));
  const fee = Math.max(0, Math.min(2000, Number(document.getElementById("fee").value) || 0));
  const photoAmt = Math.max(0, Math.min(30, Number(document.getElementById("photoAmt").value) || 0));
  const petName = document.getElementById("petName").value.trim();

  return {
    petName: petName || "Pet",
    rawDesc: desc,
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

function predictAdoptionRisk() {
  if (!riskModel) return;
  const v = getFormValues();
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

  const tokens = v.rawDesc.toLowerCase().match(/\b[a-z]{3,}\b/g) || [];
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
  lastRiskPct = Math.round(prob * 100);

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

  document.getElementById("riskSummary").textContent =
    `Dataset base rate: ${(riskModel.base_rate * 100).toFixed(1)}% unadopted past 100 days`;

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
  if (v.PhotoAmt < 3) {
    fixes.push("Add 3–6 clear daylight photos; listing photo count strongly correlates with faster adoption.");
  }
  if (v.rawDesc.length < 180) {
    fixes.push("Expand the description past 180 characters with daily habits, temperament, and care needs.");
  }
  if (!v.has_video) {
    fixes.push("Attach a short 10-second video clip showing movement and interaction to raise donor trust.");
  }
  if (v.is_free === 0) {
    fixes.push("Clarify what the adoption fee covers (vaccines, deworming, transport) so adopters see value.");
  }
  if (!v.has_friendly_kw) {
    fixes.push("Mention accurate positive traits (friendly, calm, playful, gentle, trained) where truthful.");
  }
  if (fixes.length === 0) {
    fixes.push("Listing fundamentals look strong. Share a generated portrait card to widen reach.");
  }
  document.getElementById("fixList").innerHTML = fixes
    .slice(0, 3)
    .map((f, idx) => `<li><span class="list-dash">0${idx + 1}</span><span>${f}</span></li>`)
    .join("");

  document.getElementById("sponsorTitle").textContent = `Sponsor ${v.petName}’s care`;
  document.getElementById("sponsorCopy").textContent =
    lastRiskPct >= 35
      ? `${v.petName} ranks at ${lastRiskPct}% long-wait risk and is prioritized for daily meal sponsorship.`
      : `${v.petName} shows healthy adoption momentum (${lastRiskPct}% risk). Donations still offset shelter food costs.`;
}

function sendPetToStudio() {
  const name = document.getElementById("petName").value.trim() || "Bobi";
  document.getElementById("cardPetName").value = name;
  document.getElementById("cardCaption").value =
    `${lastRiskPct}% long-wait risk · Sponsor one day of care to help ${name}.`;
  switchTab("studio", true);
  renderCard();
}

// ---------------------------------------------------------------------------
// CARD STUDIO: REAL PIXEL ANALYSIS & 1080x1350 EDITORIAL PROOF RENDER
// ---------------------------------------------------------------------------
function loadSampleImage(src, petName) {
  const img = new Image();
  img.onload = () => {
    uploadedImage = img;
    if (petName) document.getElementById("cardPetName").value = petName;
    analyzeImagePixels(img);
    renderCard();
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
  if (total >= 78) {
    verdict.className = "status-tag status-ok";
    verdict.textContent = "Ready to share";
  } else if (total >= 58) {
    verdict.className = "status-tag status-warn";
    verdict.textContent = "Usable";
  } else {
    verdict.className = "status-tag status-high";
    verdict.textContent = "Retake advised";
  }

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
    forest: { bg: "#214034", ink: "#FBF9F5", sub: "#CFDCD4", rule: "rgba(251,249,245,0.28)", tag: "#B8422A" },
    rust: { bg: "#9E3B26", ink: "#FBF9F5", sub: "#F3D9D1", rule: "rgba(251,249,245,0.28)", tag: "#1C1B19" },
    paper: { bg: "#F6F3EC", ink: "#1C1B19", sub: "#5C574E", rule: "#C9C1B2", tag: "#B8422A" },
  };
  const t = themes[themeKey] || themes.forest;

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, W, H);

  // Top editorial hairline header
  ctx.fillStyle = t.sub;
  ctx.font = "500 22px 'IBM Plex Mono', monospace";
  ctx.fillText(mode === "adoption" ? "URGENT ADOPTION DISPATCH" : "SUPPORTER CERTIFICATE", 68, 86);

  ctx.textAlign = "right";
  ctx.fillText("PETFINDER.MY", W - 68, 86);
  ctx.textAlign = "left";

  ctx.strokeStyle = t.rule;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(68, 108);
  ctx.lineTo(W - 68, 108);
  ctx.stroke();

  // Sharp-cornered editorial photo plate
  const px = 68, py = 138, pw = W - 136, ph = 800;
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

  if (!hdUnlocked) {
    ctx.fillStyle = "rgba(28, 27, 25, 0.72)";
    ctx.fillRect(px, py + ph - 52, pw, 52);
    ctx.fillStyle = "#FBF9F5";
    ctx.font = "500 20px 'IBM Plex Mono', monospace";
    ctx.fillText("PAWLIFT PROOF  ·  UNLOCK CLEAN HD FOR $2", px + 24, py + ph - 19);
  }
  ctx.restore();

  // Title & caption
  ctx.fillStyle = t.ink;
  ctx.font = "400 88px 'Newsreader', Georgia, serif";
  ctx.fillText(name, 68, 1044);

  ctx.fillStyle = t.sub;
  ctx.font = "400 32px 'IBM Plex Sans', sans-serif";
  wrapText(ctx, caption, 68, 1102, W - 136, 44, 2);

  // Footer rule
  ctx.strokeStyle = t.rule;
  ctx.beginPath();
  ctx.moveTo(68, 1212);
  ctx.lineTo(W - 68, 1212);
  ctx.stroke();

  ctx.fillStyle = t.ink;
  ctx.font = "500 24px 'IBM Plex Mono', monospace";
  ctx.fillText(
    hdUnlocked ? "HD UNLOCKED · 1 DAY OF CARE SPONSORED" : "$2.00 = 1 DAY OF SHELTER CARE",
    68,
    1264
  );

  ctx.fillStyle = t.sub;
  ctx.font = "400 21px 'IBM Plex Mono', monospace";
  ctx.fillText("AI FUR GOOD · ZERO-COST CLIENT RENDER", 68, 1298);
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
        const rest = words.slice(n).join(" ");
        ctx.fillText(rest, x, y, maxWidth);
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
// SIMULATION
// ---------------------------------------------------------------------------
function updateSimulation() {
  if (!metricsSummary) return;
  const budget = Number(document.getElementById("budgetSelect").value);
  const row = metricsSummary.allocation_simulation.find((r) => r.budget_usd === budget);
  if (!row) return;
  document.getElementById("simRandomText").textContent =
    `${row.random_at_risk_reached} at-risk pets (${row.precision_random_pct}%)`;
  document.getElementById("simPawText").textContent =
    `${row.pawlift_at_risk_reached} at-risk pets (${row.precision_pawlift_pct}% · +${row.uplift_pct}%)`;
  document.getElementById("simRandomBar").style.width = `${Math.min(100, row.precision_random_pct)}%`;
  document.getElementById("simPawBar").style.width = `${Math.min(100, row.precision_pawlift_pct)}%`;
}

// ---------------------------------------------------------------------------
// ACCESSIBLE TABS & NATIVE DIALOG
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

function openSponsorModal(amount, context) {
  const dialog = document.getElementById("donateModal");
  pendingModalContext = context;
  const days = Math.max(1, Math.round(amount / 2));
  document.getElementById("modalAmount").textContent = `$${amount.toFixed(2)} USD`;
  document.getElementById("modalImpact").textContent = `${days} day${days > 1 ? "s" : ""} of food & care`;
  document.getElementById("modalTitle").textContent =
    context === "hd" ? "Unlock Clean HD Card" : "Record Demo Sponsorship";
  document.getElementById("confirmDemoBtn").textContent =
    context === "hd" ? "Confirm demo donation & unlock" : "Confirm demo sponsorship";
  dialog.showModal();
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

  document.getElementById("sponsorDayBtn").addEventListener("click", () => openSponsorModal(2, "shelter"));
  document.getElementById("sponsorWeekBtn").addEventListener("click", () => openSponsorModal(10, "shelter"));
  document.getElementById("sendToStudioBtn").addEventListener("click", sendPetToStudio);

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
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
      if (p.photo) loadSampleImage(p.photo, p.petName);
    });
  });

  document.getElementById("petForm").addEventListener("input", predictAdoptionRisk);
  document.getElementById("petForm").addEventListener("change", predictAdoptionRisk);

  const dropZone = document.getElementById("dropZone");
  const photoInput = document.getElementById("photoInput");
  photoInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      photoInput.click();
    }
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });

  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => loadSampleImage(btn.dataset.sample, btn.dataset.name));
  });

  ["cardPetName", "cardTheme", "cardMode", "cardCaption"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderCard);
    document.getElementById(id).addEventListener("change", renderCard);
  });

  document.getElementById("downloadFreeBtn").addEventListener("click", () => downloadCanvas("pawlift-proof.png"));
  document.getElementById("unlockHdBtn").addEventListener("click", () => {
    if (hdUnlocked) downloadCanvas("pawlift-HD.png");
    else openSponsorModal(2, "hd");
  });

  const dialog = document.getElementById("donateModal");
  document.getElementById("modalCloseBtn").addEventListener("click", closeSponsorModal);
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) closeSponsorModal();
  });
  document.getElementById("confirmDemoBtn").addEventListener("click", () => {
    if (pendingModalContext === "hd") {
      hdUnlocked = true;
      document.getElementById("hdBadge").textContent = "Clean HD unlocked";
      document.getElementById("hdBadge").className = "status-tag status-ok";
      document.getElementById("unlockHdBtn").textContent = "Download HD (PNG)";
      renderCard();
    }
    closeSponsorModal();
  });

  document.getElementById("budgetSelect").addEventListener("change", updateSimulation);

  try {
    const [riskRes, sumRes] = await Promise.all([
      fetch("./models/adoption_risk_model.json"),
      fetch("./models/metrics_summary.json"),
    ]);
    riskModel = await riskRes.json();
    metricsSummary = await sumRes.json();

    const kb = (metricsSummary.unit_economics.bundle_size_bytes / 1024).toFixed(1);
    document.getElementById("bundleSizeLabel").textContent = `${kb} KB`;
    document.getElementById("kpiAuc").textContent =
      metricsSummary.model_a_adoption_risk.deployed_tabular_nlp_lr.roc_auc.toFixed(4);
    const sim1k = metricsSummary.allocation_simulation.find((r) => r.budget_usd === 1000);
    if (sim1k) {
      document.getElementById("kpiUplift").textContent = `+${sim1k.uplift_pct}%`;
    }

    predictAdoptionRisk();
    updateSimulation();
    loadSampleImage("samples/bobi.jpg", "Bobi");
  } catch (err) {
    console.error("Model load failed:", err);
  }
}

init();
