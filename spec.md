# Specification: `cv-portfolio` (GitHub Repo & Static Site)

## 1. Goal & Target Audience
Build a public GitHub repository (`cv-portfolio`, targeting `https://github.com/karnam-ui/cv-portfolio`) and a zero-build static site (plain HTML, CSS, and vanilla JS, deployable directly on GitHub Pages) showcasing **Suhaas Karnam's** computer vision and deep learning projects for internship applications.

- **2-Minute Recruiter Readability:** Each of the three core CV projects must lead with a concise executive summary (problem, approach, role, key numbers, honest limitations) scannable in under 2 minutes, with structured results tables and clear visual hierarchy.
- **Zero Build Step:** Plain semantic HTML5, CSS3 (with CSS custom properties for light/dark theming), and minimal vanilla JS (`theme.js` / `main.js`). No Node/npm build, no CSS/JS frameworks, no external CDN fonts/scripts required to render.

---

## 2. Content Integrity & Confidentiality Rules

1. **Strict Grounding (No Invented Facts):**
   - Use **only** metrics, dataset sizes, splits, model names, tools, and personal details provided in the three technical knowledge bases, user answers, and attached resume.
   - Never fabricate numbers, benchmarks, or claims. Never use superlatives like "state-of-the-art".
   - **No `"TODO"` markers anywhere** (per explicit user instruction): where a benchmark is unmeasured or pending, state the factual status directly (e.g., *"Quantitative detection gain not yet established"*, *"Edge hardware latency not yet benchmarked"*) using only the recorded metrics.
2. **Preserve Limitations & Negative Results Exactly:**
   - Every project must prominently include **Limitations & Failed Attempts** with exact caveats (e.g., validation gaps, suspicious/interrupted runs, dropped architectures, prototype-only measurements vs. formal benchmarks).
3. **Confidentiality & Privacy:**
   - **Project 1:** Refer to as *"All-Weather Aerial Image Enhancement and Object Detection (IIT Hyderabad Center of Excellence Project)"*. Omit sponsor-specific internal names, local/Windows machine paths, and private repo links.
   - **Project 2:** Refer to as *"Advanced Driver Assistance System — Edge Device"*. Describe company work at a high level only—include public model names (`YOLO11n`, `ByteTrack`, `SegFormer-B0`, `PIDNet-S`, `Depth Anything V2`), omit proprietary code, credentials, API keys, and private data.
   - **Project 3:** Refer to as *"AstroKriya: Procedure-Aware Human Activity Recognition (Smart India Hackathon 2026 — SIH26174)"*. Include the YouTube demo link (`https://youtu.be/Q1YCsA8F2n8?si=I4W18Bt-tsTFedjI`) with explicit attribution that the person appearing in the video is a teammate, and clearly distinguish evaluated baseline experiments (`VideoMAE`, `X3D-S`, `MoViNet-A1`, `YOLO`) from proposed/architecture-level components (`BiGRU + Attention`, `FSM`, payload-relative `3D/HMR`). Do **not** include mockup dashboard metrics as measured results.
   - **Personal Contact Privacy:** Include GitHub (`https://github.com/karnam-ui`), LinkedIn (`https://www.linkedin.com/in/suhaas-karnam-b8473331a`), and email (`karnamsuhaas@gmail.com`). Omit personal phone number from public web pages and `README.md` by default unless requested.

---

## 3. Repository & Page Architecture

### 3.1 File Structure
```text
/
├── README.md                    # Top-level GitHub README (intro, project index, contact links)
├── index.html                   # Main static site (Hero/Intro, 3 Core CV Projects, Resume/Background, Contact)
├── projects/
│   ├── uav-restoration.html     # Dedicated deep-dive page for Project 1 (optional jump from cards; keeps index fast)
│   ├── adas-edge.html           # Dedicated deep-dive page for Project 2
│   └── astrokriya.html          # Dedicated deep-dive page for Project 3
├── assets/
│   ├── css/
│   │   └── styles.css           # Responsive styles, light/dark theme tokens, accessible contrast
│   ├── js/
│   │   └── main.js              # Theme toggle (prefers-color-scheme + localStorage), mobile nav, copy-email
│   └── media/
│       └── placeholders/        # Clean SVG architecture/comparison placeholders (with real alt text)
├── .nojekyll                    # Ensures GitHub Pages serves static files directly without Jekyll
├── spec.md                      # This specification
└── plan.md                      # Implementation & verification plan
```

> **Design Choice — Multi-view Hybrid (`index.html` + `projects/*.html`):**
> `index.html` gives recruiters everything in <2 minutes: a crisp header, quick-scan cards + key metrics for all 3 CV projects (expanded inline or clickable to dedicated project pages with full structure & complete tables), plus the Resume/Background section (Education, Experience, Other AI/ML Projects `SpeakFlow` & `RAGSS`, Technical Skills, Achievements) and Contact footer. Dedicated `projects/*.html` pages hold the full 7-part technical breakdown so `index.html` stays scannable and uncluttered while every detail is one click away.
> *(Alternatively, if you prefer a single-page `index.html` with collapsible/full sections and no subpages, mention that in review and I'll adjust.)*

### 3.2 `README.md` Structure
1. **Title & One-Paragraph Intro:** Suhaas Karnam — B.Tech CSE (AI & ML) student at VNRVJIET (2024–2028, CGPA 8.9/10), focused on computer vision, video understanding, and efficient perception pipelines; seeking CV/DL internships.
2. **Project Index (One-Line Summaries):** Table/list linking to the 3 core CV projects (and live GitHub Pages site URL pattern).
3. **Full Per-Project Sections (or concise structured blocks in `README.md` matching the 7 required subsections):**
   - Problem
   - Approach
   - My Role
   - Results (exact numbers + dataset/test split table)
   - Limitations and Failed Attempts
   - What I Would Do Next
   - Images / Demo Media (SVG placeholder references / YouTube link for AstroKriya)
4. **Background Snapshot & Contact Links:** GitHub, LinkedIn, Email.

---

## 4. Per-Project Content Specification

Every project (on its project page and summarized in `README.md` / `index.html`) follows the exact 7-part structure:

### Project 1: All-Weather Aerial Image Enhancement and Object Detection (IIT Hyderabad CoE)
- **Media:** Private repository (no code link). SVG side-by-side placeholder diagram for *Degraded RGB → MixDehazeNet-S → Enhanced RGB → YOLO11s*.
- **Problem:** Weather degradations (rain, haze/fog) degrade aerial RGB imagery and threaten downstream UAV object detection, where small objects, arbitrary orientations, and eventual edge deployment constraints (NVIDIA Jetson AGX Orin 64 GB target; RTX 4080 16 GB dev) complicate restoration and detection.
- **Approach:** Two-stage modular cascade separating restoration (`MixDehazeNet_s`, 3,164,944 params, `[-1, 1]` normalization, internal multiple-of-4 padding) from detection (`YOLO11s` / `YOLO11n`). Prepared and labeled datasets (`Rain100H`, `Rain100L`, `Rain13K`, `Rain1400`, 30k-sample synthetic UAV dataset, and `GT-RAIN/SPA` with 26,124 train / 1,793 val pairs using both 1-clean-to-many-rain and sequence-aligned pairing). Fine-tuned from combined-rain checkpoint on `GT-RAIN` using CUDA AMP (`lr=2e-5`, 30 epochs, L1). Evaluated `YOLO11s` on `VisDrone` and `UAVDT`.
- **My Role:** Built the image enhancement and object detection pipeline—dataset preparation/labeling, `MixDehazeNet` training and `GT-RAIN` pairing/fine-tuning, evaluation debugging, and `YOLO` downstream integration.
- **Results Table (exact numbers + dataset/split):**
  - `MixDehazeNet-S` (Combined-rain ckpt) on `Rain100H` (100 images, test summary): PSNR `27.3346`, SSIM `0.8429`, LPIPS `0.182333`.
  - `MixDehazeNet-S` (`Rain100H` baseline, best epoch 96 / 100): PSNR `23.9327`, SSIM `0.7187`, LPIPS `0.251125`.
  - `MixDehazeNet-S` (`Rain100H` V2, 200 epochs): PSNR `23.6403`, SSIM `0.7100`, LPIPS `0.259454` (best val PSNR `25.04`).
  - `MixDehazeNet-S` (Combined-rain ckpt, cross-dataset reference): `Rain100L` (10 images, internal val fold) PSNR `35.4010`, SSIM `0.9650`, LPIPS `0.040253`; `Rain13K` (1,372 images, internal val fold) PSNR `30.6328`, SSIM `0.8955`, LPIPS `0.093445`; `Rain1400` (1,400 images, test summary) PSNR `30.1887`, SSIM `0.9068`, LPIPS `0.068822`.
  - `GT-RAIN` held-out test set (2,100 pairs): Fine-tuned epoch-30 PSNR `22.3098` (`22.31 dB`), SSIM `0.6518`, LPIPS `0.278820` vs. Original combined-rain PSNR `20.1047`, SSIM `0.6304`, LPIPS `0.282380`.
  - `YOLO11s` on `VisDrone`: mAP@50 `37.7%`, mAP@50-95 `21.9%`.
  - `YOLO11s` on `UAVDT` (40,290 train / 15,375 val; car, truck, bus): mAP@50 `92.4%`, mAP@50-95 `73.9%`, Precision `92.5%`, Recall `87.2%`, inference `~0.7 ms` (RTX 4080).
  - Preliminary raw-vs-derained demo (non-benchmark observation): raw `0.07` avg detections/img (conf `0.3278`, YOLO `43.69 ms`) vs. derained `0.23` avg detections/img (conf `0.4107`, derain `34.53 ms` + YOLO `6.67 ms` = `41.20 ms`).
- **Limitations & Failed Attempts:**
  - Extending `Rain100H` training from 100 to 200 epochs (`Rain V2`) slightly worsened average metrics (`23.93 → 23.64` PSNR).
  - `GT-RAIN` fine-tuning showed a train/val gap (train L1 dropped to `~0.06` while best val L1 plateaued at `~0.137–0.141`).
  - An interrupted cross-dataset run of the `GT-RAIN` fine-tuned model yielded suspiciously low metrics (`11.46–12.88` PSNR across `Rain100H/L/13K/1400`, ending in CUDA `device not ready`); a 10-image `Rain100H` range sanity check returned PSNR `19.0311` / SSIM `0.5036` with raw outputs exceeding `1.0` (`[-0.9832, 1.1076]`) before clipping.
  - Observed contrast loss on some foggy frames when feeding restored images to `YOLO`.
  - An OBB-to-HBB detection attempt produced an invalid baseline (`mAP@50 0.0138`, `mAP@50-95 0.00768`) due to COCO-mismatched/untrained weights.
  - Quantitative downstream detection gain (controlled raw-vs-enhanced mAP) is not yet established; `TensorRT`, `Jetson AGX Orin`, `ByteTrack`, `YOLO26`, and resolution sweeps remain uncompleted.
- **What I Would Do Next:** Audit cross-dataset tensor range/pairing/checkpoint consistency; run a controlled raw-vs-enhanced `YOLO` mAP benchmark with identical detector settings; perform single-variable loss ablations; benchmark TensorRT optimization on Jetson AGX Orin.

### Project 2: Advanced Driver Assistance System — Edge Device (Industry Internship)
- **Media:** No company code or proprietary visuals. SVG pipeline diagram placeholder (*Camera → YOLO11n → ByteTrack + SegFormer-B0 Road Mask → Pinhole Distance & TTC Fusion*).
- **Problem:** Real-time surrounding-road perception around a bus—detecting vehicles, tracking persistent IDs, isolating the drivable road region, and estimating approximate distance, relative velocity/acceleration, and Time-to-Collision (TTC)—while respecting an intended Raspberry Pi 4 (4 GB RAM) edge compute budget.
- **Approach:** Modular perception pipeline using `YOLO11n` for vehicle detection, `ByteTrack` for multi-object tracking (plus lightweight IoU fallback exploration), and `SegFormer-B0` fine-tuned on Cityscapes (with `PIDNet-S` explored in an earlier design state) for road-mask extraction instead of brittle lane-marking detection. Investigated `Depth Anything V2 Metric Outdoor Large` for monocular depth, then pivoted toward road-plane pinhole-camera geometry using bounding-box bottom-center points anchored to the road mask to compute per-vehicle distance, relative speed, acceleration, and TTC (`< 3 s` prototype alert logic). Added configurable detection cadence, mask/result caching, and a YOLO-checkpoint benchmark script.
- **My Role:** Vision model development only—object detection, road segmentation, and multi-object tracking pipeline development and accuracy–speed profiling (not edge hardware deployment).
- **Results Table (exact prototype numbers & caveats):**
  - Integrated full pipeline (detection + tracking + segmentation) on laptop hardware: `~8 FPS` (prototype observation; target output `25–30 FPS`).
  - Fast detection mode on laptop hardware: `~26 FPS`.
  - Geometric pinhole distance estimation (qualitative prototype observation): `~25 m` (vehicles ahead), `~15 m` (approaching vehicles).
  - Prototype collision-warning threshold logic: `TTC < 3 s`.
- **Limitations & Failed Attempts:**
  - `Depth Anything V2 Metric Outdoor Large` was too computationally heavy for the intended Raspberry Pi 4 (4 GB) target, requiring a pivot away from per-frame learned depth.
  - Full detection–tracking–segmentation ran at `~8 FPS` on laptop hardware, short of the `25–30 FPS` real-time target.
  - Pinhole geometry distance estimates are sensitive to camera height, pitch, FOV, calibration, road slope, bounding-box jitter, and bottom-center contact points; formal error against measured ground-truth distances was not benchmarked.
  - Tracking degrades under occlusion, missed detections, close crossings, and rapid motion.
  - Edge deployment benchmarks (Raspberry Pi 4 CPU, RAM, thermal throttling, end-to-end FPS) were not measured.
- **What I Would Do Next:** Benchmark inference vs. display cadence and mask-reuse intervals; calibrate pinhole geometry against measured ground-truth vehicle distances; test `PIDNet-S` vs. `SegFormer-B0` quantization/export latency on target edge hardware.

### Project 3: AstroKriya — Procedure-Aware Human Activity Recognition (Smart India Hackathon 2026 — SIH26174)
- **Media:** YouTube demo link (`https://youtu.be/Q1YCsA8F2n8?si=I4W18Bt-tsTFedjI` — explicitly labeled *"Demo video (teammate performing ground-analogue procedure)"*) + SVG architecture diagram placeholder (*Fixed Camera → Perception & Tracking → Spatial-Temporal Features → BiGRU + Attention → Temporal Confirmation → Deterministic SOP FSM → Voice/Logs*).
- **Problem:** Conventional Human Activity Recognition (HAR) classifies isolated actions (`PICK`, `HOLD`, `DISPENSE`) but cannot tell whether a step was performed on the right object/target or in the right order (e.g., dispensing into Tube B when the SOP expects Tube A). AstroKriya monitors benchtop/on-board experiment workflows to flag observable procedural deviations (`WRONG_OBJECT`, `WRONG_TARGET`, `OUT_OF_ORDER`) and guide recovery locally.
- **Approach:** Decoupled perception, temporal action recognition, and deterministic workflow logic:
  1. Multi-stream perception: `YOLO11n` (objects/person), `MediaPipe 0.10` (hand/pose landmarks), `HSV` color-coded prop detection/tracking, and `ByteTrack`.
  2. Spatial-temporal interaction engine: computes Euclidean and scale-normalized hand–object distance, proximity, approach/retreat trends, displacement, and motion correlation (52-dim per-frame feature vectors).
  3. Temporal modeling: Evaluated `VideoMAE`, `X3D-S`, and `MoViNet-A1` on trimmed video clips, then designed a lightweight 2-layer `BiGRU + Attention` (`~150K` params, hidden size 64, 8 classes: `PICK, PUT, INSERT, TURN, PULL, HIT, CUT, HOLD`, confidence gate `0.45`) with temporal confirmation.
  4. Deterministic `JSON/YAML` SOP Finite-State Machine (`WAITING`, `IN_PROGRESS`, `ERROR`, `RECOVERING`, `COMPLETED`) plus local voice guidance (`Piper TTS` / `pyttsx3`), `JSONL/SQLite` logging, and a local `React` dashboard (`MJPEG` + `SSE`).
- **My Role:** Pipeline development, model comparisons/benchmarking (`VideoMAE`, `X3D-S`, `MoViNet-A1`, `YOLO` variants), and dataset curation (public bootstrapping + custom ground-analogue fluid-transfer recordings).
- **Results Table (exact evaluated numbers + clear distinction from proposed BiGRU):**
  - `VideoMAE` (`videomae-small-finetuned-ssv2`, common-7 re-score, 196 valid clips / 200 MVBench-SSv2 subset; exploratory, not BiGRU & not official benchmark): Top-1 `73.47%`, Top-5 `98.47%`, Balanced Accuracy `30.27%`, Macro-F1 `33.55%`, mean latency `16.63 ms` (per-class F1: `POUR 0.6667`, `HOLD 0.3529`, `INSERT 0.25`, `PUT 0.24`, `PICK 0`, `OPEN 0`, `OTHER 0.8391`).
  - `VideoMAE` (initial 174-class run, 189 usable clips): Top-1 `16.4%` (`31/189`), Top-5 `33.3%` (`63/189`).
  - `X3D` pretrained (common-7): Top-1 `10.5%`, Top-5 `76.5%`, Balanced Accuracy `6.71%`, Macro-F1 `0.0552`, latency `0.4051 s/clip`.
  - `X3D-S` fine-tuned (125 clips: 101 train / 24 val): best val acc `66.67%`, Top-3 `83.33%`, Balanced Accuracy `30.95%`, Macro-F1 `0.3188`, weighted F1 `0.5698`, CPU latency `0.2866 s/clip` (`~3.49 clips/s`).
  - `MoViNet-A1` fine-tuned (common-7): Top-1 `18.5%`, Top-5 `61%`, Balanced Accuracy `14.2%`, Macro-F1 `0.098`, latency `1.8 s/clip` (`~0.56 FPS`).
  - `YOLO` object-detection benchmark (948-frame scissors test video, visible ~3–15 s):
    - `YOLO11n` (`960`, conf `0.3`): `61.58%` recall, `135` false-absent frames, `17.9 FPS`
    - `YOLO26n` (`640`, conf `0.5`): `51.04%` recall, `77` false-absent frames, `34.7 FPS`
    - `YOLOv8` (`960`, conf `0.3`): `57.42%` recall, `92` false-absent frames, `16.8 FPS`
    - `YOLO11n` (`960`, conf `0.5`): `49.38%` recall, `118` false-absent frames, `17.5 FPS`
    - `YOLO26n` (`960`, conf `0.3`): `49.24%` recall, `84` false-absent frames, `17.7 FPS`
    - `YOLOv8n` (`640`, conf `0.5`): `41.03%` raw detection (`42.44%` presence recall), `83` false-absent frames, `33.7 FPS`
    - `YOLO11n` (`640`, conf `0.5`): `34.81%` recall, `101` false-absent frames, `33.7 FPS`
- **Limitations & Failed Attempts:**
  - `VideoMAE`, `X3D-S`, and `MoViNet-A1` suffered from severe class imbalance / `OTHER`-class dominance (e.g., `VideoMAE` 73.47% Top-1 vs. 30.27% balanced accuracy; `X3D-S` overfit when unfreezing the final block and defaulted to `OTHER` on live webcam; `MoViNet-A1` ran at `0.56 FPS`). Both `X3D` and `MoViNet` were dropped.
  - Held-out per-class `BiGRU` accuracy, false-alert rate, and missed-deviation rate on the custom experiment recordings are not yet established as measured benchmarks; dashboard placeholder metrics are excluded.
  - `HSV` color tracking degrades under changing illumination, shadows, highlights, and reflections on transparent containers.
  - 2D hand–object geometry is sensitive to camera projection and landmark occlusion.
  - Tested on ground-analogue benchtop recordings only—not validated in microgravity or aboard the ISS; payload-relative `3D/HMR` (`GVHMR`, `4DHumans`, `WHAM`) is an architecture path, not implemented.
- **What I Would Do Next:** Benchmark the trained `BiGRU + Attention` model on held-out ground-analogue sessions (confusion matrix, macro-F1, false-alert/missed-deviation rates); evaluate payload-relative `3D/HMR` (`GVHMR` / `4DHumans`) for orientation-agnostic tracking; validate offline execution with networking disabled.

---

## 5. Resume / Profile Section (on `index.html`)
Integrated cleanly below the 3 core CV projects so recruiters get full context in one place:
- **Education:** VNRVJIET, Hyderabad — B.Tech CSE (AI & ML), 2024–2028, CGPA `8.9 / 10`; Coursework & Coursera Stanford ML/DL Specializations.
- **Additional Engineering Projects (Compact Cards):**
  - `SpeakFlow: AI Conversational English Coach` (`github.com/karnam-ui/speakflow`) — Local FastAPI + WebSockets + React voice-coaching pipeline (`Silero VAD`, `Faster-Whisper`, `Ollama`, `Piper TTS`) + PyTest suite.
  - `RPAgent: AI Research Discovery & Intelligence Platform` (`https://rpagent-iota.vercel.app`, `github.com/karnam-ui/RPAgent`) — Serverless 5-source academic search, SSE PDF/XML enrichment (`PyMuPDF`, `pdfplumber`, 90s PostgreSQL leases, SHA-256 cached 768-dim embeddings), and Hybrid `RRF (k=60)` + SQL metric comparability RAG on `FastAPI`, `React 19`, `Neon pgvector HNSW`, and `Gemini` (`0` fabricated citations, `100%` abstention accuracy on grounding evals; `2.002 ms` ranking for 50 papers; `33/33` backend tests, `mypy --strict` across 69 files, `7/7` `vitest`, Playwright E2E).
- **Technical Skills:** Languages, Deep Learning & CV, GenAI & Retrieval, Tools.
- **Achievements:** First Place, HackIndia TechSurge 2026; Winner, Build & Break '25; 500+ DSA problems (LeetCode max rating 1711).

---

## 6. UI, Accessibility & Technical Requirements
- **Visual Design:** Clean, editorial engineering aesthetic (high-contrast typography, subtle surface elevation, crisp monospace data tables, responsive grid). Zero external frameworks or build tools.
- **Light / Dark Mode:** Respects `prefers-color-scheme` on initial load, persisted in `localStorage`, toggled via an accessible `<button aria-pressed="...">` in the header.
- **Accessibility:**
  - Semantic landmarks (`<header>`, `<nav>`, `<main>`, `<section>`, `<footer>`), skip-to-content link, single `<h1>` per page, logical heading hierarchy.
  - WCAG AA contrast (≥ 4.5:1 body text, ≥ 3:1 large text/UI borders) verified in both light and dark modes.
  - Descriptive `alt` attributes on all SVG/media placeholders; `aria-label` on icon-only controls; visible `:focus-visible` outlines.
- **Mobile Responsiveness:** Mobile-first CSS (`375px` viewport up to desktop `1280px+`), horizontally scrollable responsive table wrappers (`overflow-x: auto`) so wide metric tables never cause page-level horizontal overflow, touch targets ≥ 44×44 px.
- **Performance:** Zero external blocking scripts/CSS, inline/local SVG placeholders, minimal JS (< 3 KB).
