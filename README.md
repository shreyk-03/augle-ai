# Augle AI Intern Assignment — Curation, Vision Training & LLM Data Auditing

End-to-end pipeline that scrapes industrial robot-arm images, annotates them into
COCO JSON, trains a CNN from scratch, and audits the dataset through a
retrieval-augmented, tool-calling assistant.

All numbers in the **Verified results** section were produced by executing the
code in this repository on the author's Windows laptop (CPU only). Nothing below
is estimated or fabricated.

---

## 1. Architecture

```
Playwright (Chromium) ──► Wikimedia Commons (search API, MediaSearch, categories)
        │
        ├── data/images/                 160 unique JPG/PNG/WebP files (deduped by SHA-256)
        │
        ├── OpenCV saliency / Grounding DINO tiny  (zero-shot, optional)
        │        └── data/annotations/instances.json        COCO, validated
        │
        ├── OpenCV affine augmentation (rotate / scale / translate / flip)
        │        └── data/augmented/instances.json          320 images, 678 boxes
        │
        ├── PyTorch from-scratch CNN ──► runs/best_model.pt, runs/tensorboard events
        │        └── reports/training_log.jsonl (per-epoch metrics)
        │
        └── RAG auditor (Sentence-Transformers + FAISS)
                 ├── chunks: dataset summary, per-image annotation text, training epochs
                 ├── tools: bbox area / small-box audit, class distribution, training metrics
                 └── CLI + Streamlit UI
```

### Data collection
- **Playwright** launches headless Chromium, navigates to `commons.wikimedia.org`,
  queries the MediaWiki API through the browser context, renders
  `Special:MediaSearch` pages with scrolling, and reads category listings.
- Wikimedia throttles aggressively (HTTP 429); the scraper has exponential backoff
  and multiple discovery paths (search API → category API → MediaSearch DOM →
  category HTML). Downloads run in a 32-thread pool with hash de-duplication.
- **All 160 images are real downloads** from Wikimedia Commons; filenames are
  SHA-256 prefixes. Openverse was tested but rate-limited for anonymous use.

### Annotation
- **Grounding DINO tiny** (`IDEA-Research/grounding-dino-tiny`, Apache-2.0) is the
  default detector: zero-shot prompt *"robotic arm. industrial robot arm. robot
  manipulator."*, boxes rescaled to the original resolution.
- **CPU throughput measured at ~7.5–10 s/image** and a 24-image batch exceeded the
  time box (the process was stopped after >6 minutes). A **6-image subset** was
  annotated successfully with Grounding DINO (12 boxes) and merged into the main
  COCO file; the remaining images use the documented **OpenCV saliency fallback**
  (spectral residual + contours), tagged in COCO as
  `attributes.detector = "saliency"`.
- Annotation writes are **resumable** (`--resume`) and can target a custom
  `--output`; `merge` replaces boxes for overridden images.
- Every COCO file is validated (ids, bounds, positive area, category references).

### Training
- **Scope:** the CNN predicts **one objectness score and one box per image**
  (largest GT box as target). It is **not** a multi-object detector and cannot
  localize several arms in one frame; it exists to demonstrate a correct,
  hand-written training stack.
- `dataset.py`: custom `CocoRobotDataset`, OpenCV resize + ImageNet normalization,
  random flip / affine / brightness, exact bbox corner transformation, seeded
  train/val split, custom `collate_fn` for variable box counts.
- `train.py`: 866,533-parameter CNN from random initialization (4 conv blocks,
  BatchNorm, adaptive pooling, two heads), manual loop, custom **GIoU + BCE**
  loss, hand-written **momentum SGD** optimizer, **cosine + warmup** scheduler,
  early stopping, CPU/GPU auto-selection, TensorBoard scalars and a prediction
  image grid per epoch.

### RAG auditor
- Chunks COCO annotations (per image) and every epoch in `training_log.jsonl`.
- Embeds with `all-MiniLM-L6-v2` via Sentence-Transformers, stores normalized
  vectors in FAISS `IndexFlatIP` (`audit_index/`).
- **Optional hosted LLM** (OpenAI-compatible chat-completions endpoint) can call
  the analysis tools through native tool calling and answer grounded in the
  retrieved chunks. Without a key, a deterministic keyword router + template
  synthesis keeps the auditor fully offline and reproducible.
- Tools: `bbox_area_stats`, `class_distribution`, `training_metrics`.
- A hashing embedder fallback exists for machines without the Sentence-Transformers model.

### Annotation provenance
- `data/annotations/instances.json` records `info.detector = "mixed"`,
  `info.annotation_sources = {"saliency": 325, "grounding_dino": 12}` and a
  `provenance` string. Every annotation also stores
  `attributes.detector` (`saliency` or `grounding_dino`).
- `saliency` is the OpenCV spectral-residual heuristic: **proposals, not learned
  detections**. It is never reported as Grounding DINO output.
- `grounding_dino` boxes come from `IDEA-Research/grounding-dino-tiny` (zero-shot)
  and are isolated in `instances_gdino_subset.json` before the merge.

---

## 2. Verified results (executed on 2026-12-04, Windows 11, Python 3.11.9, CPU)

| Stage | Result |
|---|---|
| Images scraped | **160** valid unique images (`data/images`) |
| Full COCO annotation | **160 images, 339 boxes**, validation **passed** (OpenCV saliency fallback) |
| Grounding DINO subset | **6 images, 12 boxes**, validation passed; merged → 160 images, **337 boxes** |
| Provenance | `info.annotation_sources`: 325 `saliency` + 12 `grounding_dino`; detector `mixed` |
| Augmentation | **320 images, 678 boxes**, validation **passed**, 512×512 |
| Model | 866,533 params, CPU |
| Training | 8 max epochs, **early stopped after 4**, best val **1.3507** @ epoch 1 |
| TensorBoard | `runs/run_20261204_141503/` (scalars + prediction grid) |
| Auditor index | **165 documents**, MiniLM-384 embeddings, FAISS |
| LLM integration | Tool-calling client verified against a local mock endpoint (tool executed, grounded answer returned); no live provider key was available |
| Tests | **19 passed** (`python -m pytest tests -q`) |

Actual epoch log (`reports/training_log.jsonl`):

| epoch | train loss | val loss | val obj | val box | seconds |
|---|---|---|---|---|---|
| 1 | 1.6917 | **1.3507** | 0.0409 | 0.6549 | 59.3 |
| 2 | 1.5260 | 1.7489 | 0.0265 | 0.8612 | 45.4 |
| 3 | 1.4909 | 1.4134 | 0.0115 | 0.7009 | 47.8 |
| 4 | 1.4561 | 1.3904 | 0.0366 | 0.6769 | 48.9 |

The run stopped early because validation loss did not improve for 3 epochs. The
best checkpoint is `runs/best_model.pt`.

Real auditor output (excerpt):

```
Q: Are there suspiciously small bounding boxes in the dataset?
A: 337 boxes, median area 143325.0 px^2, mean coverage 19.72% of image;
   0 suspiciously small box(es) (< 1024 px^2 or < 0.50% of image).
tool_calls: bbox_area_stats
```

```
Q: What is the class distribution and is the dataset imbalanced?
A: Class counts: robotic_arm=337. Single-class detection dataset; imbalance is
   not meaningful across classes, so monitor spatial/area balance instead.
tool_calls: class_distribution
```

```
Q: How did the training and validation loss evolve over epochs?
A: Training: 4 epochs logged, train loss 1.6917 -> 1.4561, val loss 1.3507 ->
   1.3904, best epoch 1 (val 1.3507).
tool_calls: training_metrics
```

---

## 3. Setup

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows
pip install -r requirements.txt
python -m playwright install chromium
```

Python 3.11 is required (pinned wheels). Grounding DINO and Sentence-Transformers
weights download on first use (~700 MB and ~90 MB). The saliency detector and
hashing embedder work fully offline.

### Optional LLM mode

The auditor works with any OpenAI-compatible chat-completions endpoint
(OpenAI, Azure-style gateways, Ollama, vLLM, LM Studio). No key ships with the
repo and no call is made unless a key is present.

```bash
set AUGLE_LLM_API_KEY=sk-...                 # Windows (PowerShell: $env:...="sk-...")
set AUGLE_LLM_MODEL=gpt-4o-mini              # optional, this is the default
set AUGLE_LLM_BASE_URL=https://api.openai.com/v1   # optional; point at a local server if desired

python llm_auditor.py --llm --query "are there suspiciously small boxes?"
python llm_auditor.py --no-llm --query "class distribution?"   # force offline
```

In LLM mode the model receives the retrieved chunks plus three tool schemas,
invokes `bbox_area_stats` / `class_distribution` / `training_metrics` as needed,
and must ground its answer in those results (system prompt forbids inventing
numbers). If the call fails (no key, outage, timeout), the auditor logs the error
and automatically falls back to the deterministic offline path. `streamlit run app.py`
picks up the LLM automatically when the key is set.

`OPENAI_API_KEY`, `OPENAI_MODEL` and `OPENAI_BASE_URL` are accepted as aliases.

## 4. Commands

```bash
# 1) Collect (resumes an existing folder; target 160+)
python collect_and_annotate.py collect --count 160

# 2a) Full dataset with the fast OpenCV fallback (~1 min)
python collect_and_annotate.py annotate --detector saliency

# 2b) Grounding DINO on a small subset (slow on CPU), resumable
python collect_and_annotate.py annotate --detector grounding_dino --max-images 6 \
    --output data/annotations/instances_gdino_subset.json

# 2c) Merge subset boxes into the full COCO
python collect_and_annotate.py merge --base data/annotations/instances.json \
    --override data/annotations/instances_gdino_subset.json \
    --output data/annotations/instances.json

# 3) Augment
python collect_and_annotate.py augment --per-image 2 --size 512

# 4) Inspect dataset, train
python dataset.py
python train.py --epochs 8 --batch-size 16 --img-size 128 --lr 0.02 --patience 3
tensorboard --logdir runs          # then open http://localhost:6006

# Isolated smoke run (does not touch the real log/checkpoint)
python train.py --epochs 1 --max-batches 2 \
    --log-path reports/_smoke/training_log.jsonl \
    --checkpoint reports/_smoke/best.pt --runs-dir reports/_smoke/runs \
    --summary-path reports/_smoke/training_summary.json

# 5) Audit (CLI or UI) — offline by default, LLM with a key
python llm_auditor.py --demo
python llm_auditor.py --query "are there suspiciously small boxes?"
python llm_auditor.py --llm --query "are there small boxes?"
python llm_auditor.py --no-llm --interactive
streamlit run app.py

# 6) Tests
python -m pytest tests -q
```

GPU: `python train.py --device cuda` (auto-detected otherwise).

## 5. Repository layout

```
collect_and_annotate.py   Playwright scraper, detectors, COCO writer/validator,
                          bbox-safe affine augmentation, merge/resume CLI
dataset.py                COCO dataset, OpenCV transforms, DataLoader
train.py                  CNN, custom loss/optimizer/scheduler, early stop, TB
llm_auditor.py            chunking, embeddings, FAISS, tools, router, CLI
app.py                    optional Streamlit UI
tests/test_pipeline.py    19 unit tests (pipeline, LLM tool loop, provenance)
data/images/              scraped images (160)
data/annotations/         instances.json, instances_gdino_subset.json
data/augmented/           320 augmented images + COCO + preview grid
runs/                     checkpoints and TensorBoard event files
reports/                  training_log.jsonl, training_summary.json
audit_index/              persisted FAISS index + document store
```

## 6. Limitations (honest)

1. **Full-set annotation uses a heuristic.** Grounding DINO CPU inference is
   ~7.5–10 s/image (≈20–27 min for 160 images); a 24-image run exceeded the time
   box and was stopped, so a 6-image subset was annotated with it (12 boxes,
   merged) and the rest use OpenCV saliency. Saliency boxes are large (median
   143k px²), which is why the small-box audit currently reports 0.
2. **The scraped set is not a hand-curated benchmark.** Images come from Commons
   search/category/MediaSearch results and may include non-robot content; the
   annotations are automatic and not manually verified.
3. **Single class.** `robotic_arm` is the only category, so class imbalance is
   trivially not applicable; the auditor reports spatial coverage instead.
4. **Training objective is simplified.** The CNN predicts one objectness score and
   one box per image (largest GT box), not a full multi-box detector. Validation
   loss is noisy and the best checkpoint is epoch 1; this is a demonstration of a
   correct training stack, not a competitive detector.
5. **Rate limits.** Wikimedia returned HTTP 429 during several runs; the scraper
   backs off, and the 160-image set required multiple passes. Openverse anonymous
   access was rate-limited and could not be used as a supplement.
6. **LLM mode is optional and was not exercised against a live provider.** No API
   key was available, so LLM request/response handling and the tool-calling loop
   were verified against a local mock OpenAI-compatible server (2 rounds, tool
   executed, grounded answer returned). The offline deterministic auditor is the
   default and is fully tested; retrieval and tool calls are real in both modes.
7. Model downloads require network access; the fallback paths are documented but
   do not constitute a semantic detector.

## 7. Reproducibility

- Seeds fixed (`random`, NumPy, PyTorch) at 42 for collection order, splits,
  augmentation and training.
- Every epoch is appended to `reports/training_log.jsonl`; the auditor ingests it.
- COCO files are validated before use; the exact validation result is printed.
- Tests cover bbox affine correctness (verified against a warped image), COCO
  validation, dataset shapes, model/loss backward pass, custom optimizer step,
  scheduler/early stopping, and auditor tools/end-to-end flow.
