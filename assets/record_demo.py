"""
Records a perfectly time-locked 1280x720 live demo of PawLift at http://localhost:8000,
driven by exact voiceover cue timestamps (monotonic clock sync) and muxed directly
with the untouched uploaded WAV voiceover into assets/pawlift_demo_final.mp4.
"""

import shutil
import subprocess
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT_DIR = Path("assets/video_tmp")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_MP4 = Path("assets/pawlift_demo_final.mp4")

UNSEEN_PHOTO = Path(
    r"C:\Users\khamal\.gemini\antigravity\brain\546a8bb8-3a13-4132-909d-e537a0d3c238\browser_sandbox\uploads\unseen_pet.jpg"
)
VO_WAV = Path(
    r"C:\Users\khamal\.gemini\antigravity\brain\546a8bb8-3a13-4132-909d-e537a0d3c238\.user_uploaded\uploaded_media_1797395778784.wav"
)

CAPTION_JS = """
(() => {
  if (document.getElementById('demoCaptionBar')) return;
  const bar = document.createElement('div');
  bar.id = 'demoCaptionBar';
  bar.style.cssText = `
    position: fixed;
    left: 50%;
    bottom: 22px;
    transform: translateX(-50%);
    max-width: 980px;
    width: calc(100% - 64px);
    background: rgba(28, 27, 25, 0.93);
    color: #FBF9F5;
    border: 1px solid rgba(251, 249, 245, 0.2);
    padding: 12px 22px;
    border-radius: 4px;
    font-family: "IBM Plex Sans", system-ui, sans-serif;
    font-size: 16.5px;
    line-height: 1.4;
    text-align: center;
    z-index: 99999;
    letter-spacing: -0.01em;
    pointer-events: none;
  `;
  document.body.appendChild(bar);
})();
"""

CURSOR_JS = """
(() => {
  if (document.getElementById('demoCursor')) return;
  const style = document.createElement('style');
  style.textContent = `
    #demoCursor {
      position: fixed;
      left: 640px;
      top: 320px;
      width: 26px;
      height: 26px;
      pointer-events: none;
      z-index: 100001;
      transform: translate(-3px, -2px);
      transition: transform 0.08s ease;
      filter: drop-shadow(0 2px 5px rgba(28,27,25,0.35));
    }
    .demo-ripple {
      position: fixed;
      width: 14px;
      height: 14px;
      margin-left: -7px;
      margin-top: -7px;
      border-radius: 50%;
      border: 2.5px solid #B8422A;
      background: rgba(184, 66, 42, 0.16);
      pointer-events: none;
      z-index: 100000;
      animation: demoRippleAnim 0.45s ease-out forwards;
    }
    @keyframes demoRippleAnim {
      from { transform: scale(0.7); opacity: 0.95; }
      to { transform: scale(3.4); opacity: 0; }
    }
  `;
  document.head.appendChild(style);
  const cur = document.createElement('div');
  cur.id = 'demoCursor';
  cur.innerHTML = `<svg width="26" height="26" viewBox="0 0 24 24" fill="none">
    <path d="M4.5 3.5L19 11.2L12.2 13L9.8 19.8L4.5 3.5Z" fill="#1C1B19" stroke="#FBF9F5" stroke-width="1.8" stroke-linejoin="round"/>
  </svg>`;
  document.body.appendChild(cur);

  window.__demoCurX = 640;
  window.__demoCurY = 320;
  window.__demoMoveTo = (tx, ty, ms = 420) => new Promise(res => {
    const sx = window.__demoCurX, sy = window.__demoCurY;
    const t0 = performance.now();
    function step(now) {
      const p = Math.min(1, (now - t0) / ms);
      const e = 1 - Math.pow(1 - p, 3);
      const cx = sx + (tx - sx) * e;
      const cy = sy + (ty - sy) * e;
      cur.style.left = cx + 'px';
      cur.style.top = cy + 'px';
      window.__demoCurX = cx;
      window.__demoCurY = cy;
      if (p < 1) requestAnimationFrame(step);
      else res();
    }
    requestAnimationFrame(step);
  });
  window.__demoClickFx = (tx, ty) => {
    cur.style.transform = 'translate(-3px, -2px) scale(0.84)';
    setTimeout(() => { cur.style.transform = 'translate(-3px, -2px) scale(1)'; }, 120);
    const r = document.createElement('div');
    r.className = 'demo-ripple';
    r.style.left = tx + 'px';
    r.style.top = ty + 'px';
    document.body.appendChild(r);
    setTimeout(() => r.remove(), 480);
  };
})();
"""

def set_caption(page, step, text):
    s = step.replace("'", "\\'")
    t = text.replace("'", "\\'")
    page.evaluate(f"""() => {{
      const bar = document.getElementById('demoCaptionBar');
      if (!bar) return;
      bar.innerHTML = '<span style="font-family:monospace;font-size:12px;color:#E07A5F;margin-right:10px;text-transform:uppercase;letter-spacing:0.06em;">{s}</span>{t}';
    }}""")

def move_to_selector(page, selector, ms=420):
    box = page.locator(selector).first.bounding_box()
    if not box:
        return None
    tx = box["x"] + box["width"] / 2
    ty = box["y"] + box["height"] / 2
    page.evaluate(f"window.__demoMoveTo({tx:.1f}, {ty:.1f}, {ms})")
    return (tx, ty)

def move_and_click(page, selector, ms=380):
    pt = move_to_selector(page, selector, ms)
    if pt:
        page.evaluate(f"window.__demoClickFx({pt[0]:.1f}, {pt[1]:.1f})")
        time.sleep(0.12)
    page.click(selector)

def smooth_scroll(page, y, duration_ms=600):
    page.evaluate(f"""() => new Promise(res => {{
      const start = window.scrollY;
      const diff = {y} - start;
      const t0 = performance.now();
      function step(now) {{
        const p = Math.min(1, (now - t0) / {duration_ms});
        const ease = 1 - Math.pow(1 - p, 3);
        window.scrollTo(0, start + diff * ease);
        if (p < 1) requestAnimationFrame(step);
        else res();
      }}
      requestAnimationFrame(step);
    }})""")

def main():
    raw_video_dir = OUT_DIR / "pw_sync"
    if raw_video_dir.exists():
        shutil.rmtree(raw_video_dir)
    raw_video_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(raw_video_dir),
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()
        page.goto("http://localhost:8000", wait_until="networkidle")
        page.evaluate(CAPTION_JS)
        page.evaluate(CURSOR_JS)

        # Anchor exact clock to frame 0 of the recorded scene
        t0 = time.monotonic()

        def at(sec):
            rem = (t0 + sec) - time.monotonic()
            if rem > 0:
                time.sleep(rem)

        # 00:00 – 00:14: Intro & PawLift overview
        set_caption(page, "01 / Problem", "Small shelters need urgency, not generic Donate Now buttons. PawLift runs 100% inside the browser at $0 server cost.")
        at(8.5)
        move_to_selector(page, ".runtime-spec", 500)

        # 00:14 – 00:19: Bobi 85% risk
        at(13.8)
        set_caption(page, "01 / Bobi (85%)", "Bobi, a senior mixed-breed dog, scores 85% risk of waiting past 100 days.")
        move_to_selector(page, '[data-preset="senior_dog"]', 420)

        # 00:19 – 00:26: Drivers & Fixes
        at(19.0)
        set_caption(page, "01 / Drivers", "Our 6.8 KB pure-JSON model explains each driver and suggests only controllable listing fixes.")
        smooth_scroll(page, 310, 550)
        move_to_selector(page, "#factorBars", 450)

        # 00:26 – 00:31: Switch to Mochi (13%)
        at(25.8)
        smooth_scroll(page, 0, 450)
        set_caption(page, "01 / Mochi (13%)", "Switching to Mochi, a young fluffy kitten, drops the predicted wait risk down to 13%.")
        move_and_click(page, '[data-preset="fluffy_kitten"]', 380)

        # 00:31 – 00:37: Route high-risk pet -> Open in Card Studio
        at(31.2)
        set_caption(page, "01 → 02", "High-risk pets are routed straight into Card Studio to generate a shareable fundraising card.")
        move_and_click(page, '[data-preset="senior_dog"]', 320)
        smooth_scroll(page, 540, 450)
        at(34.5)
        move_and_click(page, "#sendToStudioBtn", 380)
        smooth_scroll(page, 0, 400)

        # 00:37 – 00:46: Upload brand-new unseen photo (Porridge)
        at(37.0)
        set_caption(page, "02 / Porridge", "Uploading a brand-new unseen photo from test_images (Porridge), processed locally on HTML5 Canvas.")
        move_to_selector(page, "#dropZone", 400)
        if UNSEEN_PHOTO.exists():
            page.evaluate("window.__demoClickFx(window.__demoCurX, window.__demoCurY)")
            page.set_input_files("#photoInput", str(UNSEEN_PHOTO))
            at(39.8)
            move_and_click(page, "#cardPetName", 300)
            page.fill("#cardPetName", "Porridge")
            move_and_click(page, "#cardCaption", 300)
            page.fill("#cardCaption", "Unseen test photo · Sponsor one day of shelter care today.")
            move_to_selector(page, "#cardTheme", 300)
            page.select_option("#cardTheme", "paper")

        # 00:46 – 00:52: Pixel Quality Check
        at(46.0)
        set_caption(page, "02 / Pixel Check", "Live checks measure brightness, contrast, sharpness & resolution for practical photo tips.")
        smooth_scroll(page, 270, 500)
        move_to_selector(page, "#photoScore", 420)

        # 00:52 – 00:58: Unlock HD modal ($2 micro-donation)
        at(52.2)
        set_caption(page, "02 / $2 Micro-Donation", "Unlocking clean HD demonstrates a $2 micro-donation covering 1 full day of shelter care.")
        move_and_click(page, "#unlockHdBtn", 420)

        # 00:58 – 01:02: Confirm & watermark removed
        at(58.0)
        set_caption(page, "02 / HD Unlocked", "Confirming removes the watermark instantly in-browser, at zero server cost.")
        move_and_click(page, "#confirmDemoBtn", 380)

        # 01:02 – 01:13: Tab 3 Validation & Cost
        at(62.2)
        smooth_scroll(page, 0, 420)
        set_caption(page, "03 / Validation & Cost", "Honest 5-Fold CV: 0.7259 ROC-AUC after removing location leakage, and $0.00 per 1,000 users.")
        move_and_click(page, "#tab-btn-impact", 400)

        # 01:13 – 01:22: $5,000 budget simulation (+136.1% uplift)
        at(73.0)
        set_caption(page, "03 / $5,000 Simulation", "PawLift reaches 331 high-risk pets vs. 140 randomly: a +136.1% routing uplift.")
        move_to_selector(page, "#budgetSelect", 400)
        page.select_option("#budgetSelect", "5000")

        # 01:22 – 01:31.5: Negative result + Kaggle Notebook + closing
        at(82.0)
        set_caption(page, "03 / Honest Rigor", "We also report our negative result on Pawpularity metadata flags, reproducible on Kaggle.")
        smooth_scroll(page, 380, 550)
        move_to_selector(page, ".split-tables", 450)

        at(88.8)
        set_caption(page, "PawLift", "Built for PetFinder.my (AI Fur Good) · Public Kaggle Notebook Ready · Thank you!")

        at(91.8)
        video_path = page.video.path()
        context.close()
        browser.close()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    # Exact 1:1 mux with untouched voiceover WAV (NO global setpts stretch!)
    cmd = [
        ffmpeg, "-y",
        "-i", str(video_path),
        "-i", str(VO_WAV),
        "-map", "0:v",
        "-map", "1:a",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "21",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(FINAL_MP4),
    ]
    subprocess.run(cmd, check=True)
    size_mb = FINAL_MP4.stat().st_size / (1024 * 1024)
    print(f"DONE! Synced MP4 saved: {FINAL_MP4} ({size_mb:.2f} MB)")

if __name__ == "__main__":
    main()
