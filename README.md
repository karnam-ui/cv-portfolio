# Suhaas Karnam — Computer Vision & Deep Learning Portfolio

B.Tech Computer Science & Engineering (AI & ML) undergraduate at VNR Vignana Jyothi Institute of Engineering & Technology (VNRVJIET, 2024–2028, CGPA 8.9/10) building real-time computer vision, image restoration, and temporal video-understanding systems, seeking CV/DL internship opportunities.

Live site: **[https://karnam-ui.github.io/cv-portfolio/](https://karnam-ui.github.io/cv-portfolio/)** (entry: [`index.html`](index.html), zero-build plain HTML/CSS/JS on GitHub Pages).

---

## Project Index

| # | Project | Summary | Deep Dive |
| --- | --- | --- | --- |
| 1 | **All-Weather Aerial Image Enhancement & Object Detection** *(IIT Hyderabad CoE)* | `MixDehazeNet-S` rain/weather restoration (`22.31 dB` PSNR on 2,100 GT-RAIN test pairs) paired with `YOLO11s` UAV detection (`92.4%` mAP@50 on UAVDT; `37.7%` on VisDrone). | [Case study](projects/uav-restoration.html) |
| 2 | **Advanced Driver Assistance System — Edge Device** *(Industry Internship)* | Modular road-perception vision pipeline (`YOLO11n`, `ByteTrack`, `SegFormer-B0`, pinhole road geometry) profiled at `~26 FPS` fast / `~8 FPS` full on laptop hardware. | [Case study](projects/adas-edge.html) |
| 3 | **AstroKriya: Procedure-Aware Human Activity Recognition** *(SIH 2026 — SIH26174)* | Multi-stream perception (`YOLO11n`, `MediaPipe`, `HSV`, `ByteTrack`), 52-dim interaction features, exploratory `VideoMAE`/`X3D`/`MoViNet`/`YOLO` benchmarks, and `BiGRU + Attention` + SOP FSM. | [Case study](projects/astrokriya.html) · [YouTube Demo (teammate)](https://youtu.be/Q1YCsA8F2n8?si=I4W18Bt-tsTFedjI) |

---

## 1. All-Weather Aerial Image Enhancement & Object Detection (IIT Hyderabad CoE)

* **Images / Media:** Private CoE repository (code links omitted). ![UAV Pipeline Diagram](assets/media/placeholders/uav-pipeline.svg)
* **Problem:** Rain, haze, and fog degrade aerial RGB imagery and threaten downstream UAV object detection, where small targets, orientation variations, and eventual edge deployment (`Jetson AGX Orin 64 GB` target; `RTX 4080 16 GB` dev) require separating restoration quality from detector performance.
* **Approach:** Modular cascade (`Degraded RGB → MixDehazeNet-S (3,164,944 params) → Enhanced RGB → YOLO11s`). Prepared and labeled a 30k-sample synthetic UAV dataset alongside `Rain100H`, `Rain100L`, `Rain13K`, `Rain1400`, and `GT-RAIN/SPA` (26,124 train / 1,793 val pairs with 1-to-many and sequence-aligned pairing). Fine-tuned from the combined-rain checkpoint onto `GT-RAIN` with CUDA AMP (`lr=2e-5`, 30 epochs, L1) and evaluated `YOLO11s` on `VisDrone` and `UAVDT`.
* **My Role:** Built the image enhancement and object detection pipeline (dataset prep/labeling, `MixDehazeNet` training and `GT-RAIN` fine-tuning, evaluation debugging, and `YOLO` integration).
* **Results:**

| Model / Task | Dataset & Split | Pairs / Images | Key Metrics |
| --- | --- | --- | --- |
| `MixDehazeNet-S` (GT-RAIN fine-tuned, ep 30) | GT-RAIN held-out test | 2,100 | PSNR `22.3098`, SSIM `0.6518`, LPIPS `0.278820` |
| `MixDehazeNet-S` (original combined-rain) | GT-RAIN held-out test | 2,100 | PSNR `20.1047`, SSIM `0.6304`, LPIPS `0.282380` |
| `MixDehazeNet-S` (combined-rain ckpt) | Rain100H (test summary) | 100 | PSNR `27.3346`, SSIM `0.8429`, LPIPS `0.182333` |
| `MixDehazeNet-S` (`Rain100H` baseline, ep 96/100) | Rain100H | 100 | PSNR `23.9327`, SSIM `0.7187`, LPIPS `0.251125` |
| `MixDehazeNet-S` (`Rain100H` V2, 200 ep) | Rain100H (best val `25.04`) | 100 | PSNR `23.6403`, SSIM `0.7100`, LPIPS `0.259454` |
| `MixDehazeNet-S` (combined-rain ckpt) | Rain100L / Rain13K (internal val) / Rain1400 (test) | 10 / 1,372 / 1,400 | PSNR `35.4010` / `30.6328` / `30.1887`, SSIM `0.9650` / `0.8955` / `0.9068` |
| `YOLO11s` detector baseline | VisDrone | — | mAP@50 `37.7%`, mAP@50–95 `21.9%` |
| `YOLO11s` detector baseline | UAVDT (40,290 train / 15,375 val; car, truck, bus) | 15,375 val | mAP@50 `92.4%`, mAP@50–95 `73.9%`, Prec `92.5%`, Rec `87.2%`, `~0.7 ms` (RTX 4080) |
| Preliminary raw-vs-derained demo | Qualitative frames (non-benchmark) | — | Detections/img `0.07 → 0.23`, Conf `0.3278 → 0.4107`, Latency `43.69 ms` vs. `41.20 ms` |

* **Limitations & Failed Attempts:** Quantitative downstream mAP gain is not yet established; contrast loss appeared on some foggy frames. Extending `Rain100H` training to 200 epochs slightly degraded average PSNR (`23.93 → 23.64`). `GT-RAIN` fine-tuning showed a train/val gap (train L1 `~0.06`, best val L1 `~0.137–0.141`). An interrupted cross-dataset run (CUDA `device not ready`) yielded `11.46–12.88` PSNR and a 10-image sanity check showed raw outputs exceeding `1.0` (`[-0.9832, 1.1076]`) before clipping (`19.0311` PSNR / `0.5036` SSIM). An OBB-to-HBB attempt scored `mAP@50 0.0138` due to mismatched/untrained weights. `TensorRT` / Jetson AGX Orin benchmarks remain planned.
* **What I Would Do Next:** Audit tensor-range clipping and pairing across cross-dataset scripts, run a controlled raw-vs-enhanced `YOLO` mAP benchmark, run single-variable loss ablations, and benchmark TensorRT on Jetson AGX Orin.

---

## 2. Advanced Driver Assistance System — Edge Device (Industry Internship, Quantum Oxigeno GenAI Pvt. Ltd.)

* **Images / Media:** High-level summary only (no proprietary company code, credentials, or datasets). ![ADAS Pipeline Diagram](assets/media/placeholders/adas-pipeline.svg)
* **Problem:** Real-time road perception around a bus—vehicle detection, persistent tracking, drivable road-region segmentation, and approximate distance/relative velocity/TTC estimation—targeting a 4 GB Raspberry Pi 4 edge budget.
* **Approach:** Modular vision pipeline combining `YOLO11n` detection, `ByteTrack` tracking, and `SegFormer-B0` (Cityscapes; `PIDNet-S` explored earlier) road segmentation. Evaluated `Depth Anything V2 Metric Outdoor Large` and pivoted to pinhole road-plane geometry from bounding-box bottom-center points anchored to the road mask to estimate per-vehicle distance, relative speed, acceleration, and TTC (`< 3 s` prototype alert).
* **My Role:** Vision model development only—object detection, road segmentation, and multi-object tracking development and accuracy–speed profiling (not edge deployment).
* **Results:**

| Prototype Measurement | Observed Value | Context |
| --- | --- | --- |
| Fast detection mode | `~26 FPS` | Laptop hardware prototype |
| Full detection + tracking + segmentation | `~8 FPS` | Laptop hardware prototype (target output: `25–30 FPS`) |
| Pinhole distance (vehicles ahead / approaching) | `~25 m` / `~15 m` | Qualitative prototype observation |
| Collision-warning logic | `TTC < 3 s` | Prototype visualization threshold |

* **Limitations & Failed Attempts:** `Depth Anything V2` was too compute-heavy for a 4 GB Raspberry Pi 4. Full-pipeline throughput (`~8 FPS`) fell short of the `25–30 FPS` target. Pinhole distance is sensitive to camera height, pitch, FOV, road slope, and bbox jitter (known-distance error was not formally measured). Tracking degrades under occlusion and close crossings; Raspberry Pi 4 CPU/RAM/thermal benchmarks were not run.
* **What I Would Do Next:** Measure distance error against known ground truth, profile inference vs. display cadence and mask reuse, and benchmark quantized/exported models directly on Raspberry Pi 4.

---

## 3. AstroKriya: Procedure-Aware Human Activity Recognition (SIH 2026 — SIH26174)

* **Images / Media:** [Ground-Analogue Demo Video on YouTube](https://youtu.be/Q1YCsA8F2n8?si=I4W18Bt-tsTFedjI) *(person in video is a teammate)* · ![AstroKriya Architecture Diagram](assets/media/placeholders/astrokriya-pipeline.svg)
* **Problem:** Conventional HAR classifies isolated motions (`PICK`, `DISPENSE`) without checking whether the right tool or target was used—dispensing into Tube B instead of Tube A is a recognizable dispense action but a procedural error.
* **Approach:** Multi-stream perception (`YOLO11n`, `MediaPipe 0.10` hand/pose landmarks, `HSV` color-coded prop tracking, `ByteTrack`) feeding 52-dim spatial-temporal interaction features (normalized hand–object distance, proximity, approach/retreat trends, displacement, motion correlation). Benchmarked `VideoMAE`, `X3D-S`, `MoViNet-A1`, and `YOLO8/11/26` variants, and designed a 2-layer `BiGRU + Attention` (`~150K` params, 8 classes, conf gate `0.45`) with a deterministic `JSON/YAML` SOP Finite-State Machine and local voice/log outputs.
* **My Role:** Pipeline development, model comparisons/benchmarking, and dataset curation.
* **Results:**

| Model / Setting | Dataset / Split | Primary Metrics | Balanced Acc / Macro-F1 & Notes |
| --- | --- | --- | --- |
| `VideoMAE` (`ssv2`, common-7 re-score) | 196 valid clips / 200 (7 classes) | Top-1 `73.47%`, Top-5 `98.47%` | Bal. Acc `30.27%`, Macro-F1 `33.55%`, `16.63 ms` mean *(exploratory; not BiGRU)* |
| `VideoMAE` (initial 174-class eval) | 189 usable clips / 200 | Top-1 `16.4%`, Top-5 `33.3%` | 97 GT classes, 156 confusion pairs |
| `X3D` pretrained / `X3D-S` fine-tuned | Common-7 / 125 clips (101 train, 24 val) | Pre Top-1 `10.5%` / FT val `66.67%` (Top-3 `83.33%`) | FT Bal. Acc `30.95%`, Macro-F1 `0.3188`, `0.2866 s/clip` CPU *(dropped)* |
| `MoViNet-A1` fine-tuned (common-7) | Common-7 clip eval | Top-1 `18.5%`, Top-5 `61%` | Bal. Acc `14.2%`, Macro-F1 `0.098`, `1.8 s/clip` (`~0.56 FPS`) *(dropped)* |
| `YOLO11n` (960, conf 0.3) / `YOLO26n` (640, conf 0.5) | 948-frame scissors video | Recall `61.58%` / `51.04%` | `135` / `77` false-absent frames; `17.9` / `34.7 FPS` |
| `YOLOv8` (960, 0.3) / `YOLO11n` (960, 0.5) / `YOLO26n` (960, 0.3) | 948-frame scissors video | Recall `57.42%` / `49.38%` / `49.24%` | `16.8` / `17.5` / `17.7 FPS` |
| `YOLOv8n` (640, 0.5) / `YOLO11n` (640, 0.5) | 948-frame scissors video | `41.03%` raw (`42.44%` presence) / `34.81%` recall | `33.7` / `33.7 FPS` |

* **Limitations & Failed Attempts:** `VideoMAE` (30.27% balanced accuracy; `0.0` F1 on `PICK` and `OPEN`), `X3D-S` (overfit and predicted `OTHER` live), and `MoViNet-A1` (`0.56 FPS`) struggled with class imbalance; `X3D` and `MoViNet` were dropped. Held-out per-class `BiGRU` metrics on custom ground-analogue recordings are not yet established as measured benchmarks. `HSV` tracking degrades under lighting/reflection shifts, 2D geometry fails under landmark occlusion, and this ground-analogue prototype is not microgravity/ISS validated (payload-relative 3D/HMR is an architectural path only).
* **What I Would Do Next:** Benchmark the trained `BiGRU + Attention` model on session-split held-out ground-analogue runs (including error/recovery scenarios), verify offline execution with networking disabled, and explore payload-relative 3D/HMR (`GVHMR` / `4DHumans`).

---

## Other Selected Engineering Work

* **SpeakFlow — AI Conversational English Coach:** [`github.com/karnam-ui/speakflow`](https://github.com/karnam-ui/speakflow)
* **RPAgent — AI Research Discovery & Intelligence Platform:** [`rpagent-iota.vercel.app`](https://rpagent-iota.vercel.app) · [`github.com/karnam-ui/RPAgent`](https://github.com/karnam-ui/RPAgent) (5-source academic search, SSE PDF/XML enrichment with SHA-256 cached 768-dim `pgvector` HNSW chunks, Hybrid `RRF (k=60)` + SQL metric comparability RAG; `0` fabricated citations & `100%` abstention accuracy on grounding evals, `2.002 ms` ranking for 50 papers, `33/33` backend tests, `mypy --strict` across 69 files)

## Contact

* **GitHub:** [github.com/karnam-ui](https://github.com/karnam-ui)
* **LinkedIn:** [linkedin.com/in/suhaas-karnam-b8473331a](https://www.linkedin.com/in/suhaas-karnam-b8473331a)
* **Email:** [karnamsuhaas@gmail.com](mailto:karnamsuhaas@gmail.com)
