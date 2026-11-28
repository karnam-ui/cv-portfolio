# Implementation & Verification Plan

## Phase 1: Approval Gate
- [ ] Present `spec.md` and `plan.md` to the user and obtain explicit approval before writing any HTML, CSS, JS, or `README.md` code.

## Phase 2: Repository & Assets Setup
1. Initialize `.nojekyll` and `assets/media/placeholders/` with three clean, semantic SVG diagrams (one per core CV project):
   - `uav-pipeline.svg` — Degraded RGB → `MixDehazeNet-S` → Enhanced RGB → `YOLO11s` flow + comparison placeholder frame.
   - `adas-pipeline.svg` — Camera → `YOLO11n` + `ByteTrack` + `SegFormer-B0` → Pinhole Distance & TTC Fusion flow.
   - `astrokriya-pipeline.svg` — Camera → Multi-stream Perception → Spatial-Temporal Features → `BiGRU + Attention` → `SOP FSM` → Local Voice/Logs.
2. Create `assets/css/styles.css` with:
   - Light and dark color tokens (`[data-theme="light"]`, `[data-theme="dark"]`, `@media (prefers-color-scheme: dark)` fallback).
   - Responsive layout, sticky accessible header, project cards, resume timeline/skills grid, and scrollable table containers.
   - Print-friendly and reduced-motion (`prefers-reduced-motion`) rules.
3. Create `assets/js/main.js` with:
   - Light/dark theme toggle + persistence (`localStorage`).
   - Mobile navigation drawer toggle with ARIA state updates.
   - One-click email copy helper with accessible status announcement (`aria-live="polite"`).

## Phase 3: Pages & Documentation
4. Build `index.html`:
   - Header/nav + theme toggle.
   - Hero section (Suhaas Karnam, concise CV/DL internship pitch, quick links to GitHub/LinkedIn/Email).
   - **Core CV Projects** section: 2-minute recruiter overview cards for Projects 1, 2, and 3 (Problem, Approach, Role, Headline Metrics, Key Limitations, Media/YouTube link, and link to deep-dive page).
   - **Experience & Education / Resume** section: VNRVJIET B.Tech, Quantum Oxigeno internship & IITH CoE research timeline, SpeakFlow & RAGSS compact cards, Technical Skills, and Achievements.
   - Contact footer.
5. Build the three dedicated deep-dive pages (`projects/uav-restoration.html`, `projects/adas-edge.html`, `projects/astrokriya.html`) implementing all 7 required subsections (`Problem`, `Approach`, `My Role`, `Results` tables, `Limitations & Failed Attempts`, `What I Would Do Next`, `Images / Demo Media`) with exact numbers and caveats from `spec.md` and zero `"TODO"` text.
6. Write top-level `README.md` with:
   - One-paragraph intro.
   - Project index with one-line summaries and relative links.
   - Full structured 7-part summaries per project (exact metrics + caveats, no `"TODO"`, no private code/paths).
   - Contact links (GitHub, LinkedIn, Email).

## Phase 4: Automated Checks & Self-Review
7. **Link Check:** Verify all internal links (`index.html`, `projects/*.html`, `assets/...`, `README.md` relative links) resolve to existing files and anchors exist.
8. **HTML Validity Check:** Validate `index.html` and `projects/*.html` using Python `html.parser` / Tidy / W3C-style structural checks (unclosed tags, duplicate IDs, missing `alt`, heading order, `<meta viewport>`).
9. **Mobile Responsiveness & Contrast Check:** Serve locally and inspect at desktop (`1280×800`) and mobile (`375×812`) viewports (checking zero horizontal overflow, light/dark theme toggle, table scrolling, focus states) using headless browser/Playwright or Chrome DevTools if available (or CSS/DOM geometry audit script if headless browser is unavailable).
10. **Spec Review & Gap Report:** Compare every generated file against `spec.md` (including checking for zero `"TODO"` strings, zero ungrounded claims or `"state-of-the-art"` wording, and no private paths/credentials) and present a clear gap review to the user.
