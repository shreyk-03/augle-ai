"""RAG data auditor over COCO annotations and training logs.

Components
----------
* Chunking: one document per image annotation set, plus dataset-level and
  training-log documents.
* Embeddings: Sentence-Transformers ``all-MiniLM-L6-v2`` (default). If the
  model cannot be loaded, a deterministic hashing embedder is used and clearly
  reported.
* Vector store: FAISS ``IndexFlatIP`` over L2-normalised vectors (persisted in
  ``audit_index/``).
* Tools (real Python functions, invoked through a tool registry):
    1. ``bbox_area_stats``  – area distribution + suspiciously small boxes.
    2. ``class_distribution`` – per-class counts and imbalance ratio.
    3. ``training_metrics`` – best/val loss trend from ``reports/training_log.jsonl``.
* Routing: deterministic keyword router selects tool calls; otherwise the query
  is answered by semantic retrieval over the index. This keeps the auditor
  runnable fully offline and reproducible; no API key is required.

Usage
-----
    python llm_auditor.py --demo
    python llm_auditor.py --query "are there suspiciously small boxes?"
    python llm_auditor.py --interactive
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

# huggingface_hub/urllib3 mis-parses the bracketed IPv6 entry some Windows shells
# put in NO_PROXY ("[::1]") and raises InvalidURL. Drop only that token.
if os.environ.get("NO_PROXY"):
    cleaned = ",".join(t for t in os.environ["NO_PROXY"].split(",") if t.strip() != "[::1]")
    os.environ["NO_PROXY"] = cleaned

ROOT = Path(__file__).resolve().parent
DEFAULT_COCO = ROOT / "data/annotations/instances.json"
DEFAULT_LOG = ROOT / "reports/training_log.jsonl"
INDEX_DIR = ROOT / "audit_index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------------------------------- #
# Documents and chunking
# --------------------------------------------------------------------------- #
@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict


def load_coco(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_documents(coco: dict, log_path: Path | None) -> list[Document]:
    docs: list[Document] = []
    images = {im["id"]: im for im in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    per_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        per_image.setdefault(ann["image_id"], []).append(ann)

    total_area = sum(im["width"] * im["height"] for im in coco["images"]) or 1
    covered = sum(a.get("area", 0.0) for a in coco["annotations"])
    docs.append(Document(
        "dataset_summary",
        f"Dataset summary: {len(coco['images'])} images, {len(coco['annotations'])} "
        f"annotations across {len(coco['categories'])} categories "
        f"({', '.join(cats.values())}). Total annotated area covers "
        f"{100.0 * covered / total_area:.2f}% of all pixels. Detector used: "
        f"{coco.get('info', {}).get('detector', 'unknown')}.",
        {"kind": "dataset", "n_images": len(coco["images"]),
         "n_annotations": len(coco["annotations"])}))

    for image_id, image in images.items():
        anns = per_image.get(image_id, [])
        area = image["width"] * image["height"]
        box_strs = []
        ratios = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            ratio = (w * h) / area if area else 0.0
            ratios.append(ratio)
            box_strs.append(f"[{x:.0f},{y:.0f},{w:.0f},{h:.0f}] ({ratio * 100:.2f}% of image)")
        text = (
            f"Image {image_id} '{image['file_name']}' is {image['width']}x{image['height']} "
            f"with {len(anns)} robotic arm annotations. "
            + ("Boxes: " + "; ".join(box_strs) if box_strs else "No boxes detected. ")
            + (f" Largest box covers {max(ratios) * 100:.2f}% of the image." if ratios else "")
        )
        docs.append(Document(f"image_{image_id}",
                             text,
                             {"kind": "image", "image_id": image_id,
                              "file_name": image["file_name"], "n_boxes": len(anns)}))

    if log_path and log_path.exists():
        lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") != "epoch":
                continue
            docs.append(Document(
                f"log_epoch_{rec.get('epoch', i)}",
                f"Training epoch {rec['epoch']} on {rec.get('device')} with "
                f"{rec.get('images')} images: learning rate {rec.get('lr')}, "
                f"train loss {rec.get('train_total')}, validation loss {rec.get('val_total')}, "
                f"objectness loss {rec.get('val_obj')}, box GIoU loss {rec.get('val_box')}.",
                {"kind": "training_log", "epoch": rec.get("epoch")}))
    return docs


# --------------------------------------------------------------------------- #
# Embedders and vector store
# --------------------------------------------------------------------------- #
class SentenceTransformerEmbedder:
    name = f"sentence-transformers:{EMBED_MODEL}"
    dim: int

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBED_MODEL)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=False)
        return vecs.astype(np.float32)


class HashingEmbedder:
    """Deterministic offline fallback: hashed character n-grams, L2-normalised."""

    name = "hashing-fallback"
    dim = 384

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"[a-z0-9%._-]+", text.lower())
        for word in words:
            for n in (3, 4, 5):
                for i in range(max(1, len(word) - n + 1)):
                    gram = word[i:i + n]
                    h = hash(gram) % self.dim
                    vec[h] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed_one(t) for t in texts]).astype(np.float32)


def get_embedder(force_fallback: bool = False):
    if force_fallback:
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder()
    except Exception as exc:
        print(f"[auditor] Sentence-Transformers unavailable ({type(exc).__name__}: {exc}); "
              "using hashing fallback embedder.")
        return HashingEmbedder()


class FaissVectorStore:
    def __init__(self, dim: int) -> None:
        import faiss
        self.faiss = faiss
        self.index = faiss.IndexFlatIP(dim)
        self.docs: list[Document] = []

    def add(self, docs: list[Document], vectors: np.ndarray) -> None:
        if len(docs) != len(vectors):
            raise ValueError("docs and vectors length mismatch")
        self.index.add(vectors)
        self.docs.extend(docs)

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[Document, float]]:
        if not self.docs:
            return []
        k = min(k, len(self.docs))
        scores, ids = self.index.search(query_vec.reshape(1, -1), k)
        return [(self.docs[i], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def save(self, directory: Path, embedder_name: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(directory / "index.faiss"))
        payload = {"embedder": embedder_name,
                   "docs": [{"doc_id": d.doc_id, "text": d.text, "metadata": d.metadata}
                            for d in self.docs]}
        (directory / "docs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
def tool_bbox_area_stats(coco: dict, min_pixels: int = 32 * 32,
                         min_area_ratio: float = 0.005, max_examples: int = 5) -> dict:
    """Bounding-box area distribution and suspiciously small boxes."""
    images = {im["id"]: im for im in coco["images"]}
    areas, ratios, suspicious = [], [], []
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        area = float(w * h)
        im = images.get(ann["image_id"], {"width": 1, "height": 1, "file_name": "?"})
        ratio = area / max(1, im["width"] * im["height"])
        areas.append(area)
        ratios.append(ratio)
        if area < min_pixels or ratio < min_area_ratio:
            suspicious.append({"annotation_id": ann["id"],
                               "image": im["file_name"],
                               "bbox": [round(v, 1) for v in ann["bbox"]],
                               "area_px2": round(area, 1),
                               "area_ratio": round(ratio, 4)})
    areas_np = np.array(areas) if areas else np.zeros(1)
    return {
        "tool": "bbox_area_stats",
        "n_boxes": len(areas),
        "mean_area_px2": round(float(areas_np.mean()), 1),
        "median_area_px2": round(float(np.median(areas_np)), 1),
        "max_area_px2": round(float(areas_np.max()), 1),
        "mean_area_ratio": round(float(np.mean(ratios)) if ratios else 0.0, 4),
        "suspicious_count": len(suspicious),
        "suspicious_examples": suspicious[:max_examples],
        "thresholds": {"min_pixels": min_pixels, "min_area_ratio": min_area_ratio},
    }


def tool_class_distribution(coco: dict) -> dict:
    """Per-class annotation counts and a simple imbalance ratio."""
    counts = {c["name"]: 0 for c in coco["categories"]}
    images_per_class = {c["name"]: set() for c in coco["categories"]}
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    for ann in coco["annotations"]:
        name = cat_name.get(ann["category_id"], str(ann["category_id"]))
        counts[name] = counts.get(name, 0) + 1
        images_per_class.setdefault(name, set()).add(ann["image_id"])
    nonzero = [c for c in counts.values() if c > 0]
    ratio = (max(nonzero) / min(nonzero)) if len(nonzero) > 1 else (float("inf") if nonzero else 0.0)
    total = sum(counts.values()) or 1
    distribution = {name: round(c / total, 4) for name, c in counts.items()}
    return {
        "tool": "class_distribution",
        "counts": counts,
        "images_per_class": {k: len(v) for k, v in images_per_class.items()},
        "distribution": distribution,
        "imbalance_ratio": None if math.isinf(ratio) else round(ratio, 2),
        "single_class_dataset": len(nonzero) <= 1,
        "imbalanced": bool(len(nonzero) > 1 and ratio > 3.0),
    }


def tool_training_metrics(log_path: Path = DEFAULT_LOG) -> dict:
    """Best epoch and loss trend from the training log."""
    if not log_path.exists():
        return {"tool": "training_metrics", "error": f"log not found: {log_path}"}
    epochs = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "epoch":
            epochs.append(rec)
    if not epochs:
        return {"tool": "training_metrics", "error": "no epoch records"}
    best = min(epochs, key=lambda r: r["val_total"])
    delta = epochs[-1]["val_total"] - epochs[0]["val_total"]
    return {
        "tool": "training_metrics",
        "epochs_logged": len(epochs),
        "first_train_loss": epochs[0]["train_total"],
        "final_train_loss": epochs[-1]["train_total"],
        "first_val_loss": epochs[0]["val_total"],
        "final_val_loss": epochs[-1]["val_total"],
        "best_epoch": best["epoch"],
        "best_val_loss": best["val_total"],
        "val_improved": bool(delta < 0),
    }


TOOLS: dict[str, Callable[..., dict]] = {
    "bbox_area_stats": tool_bbox_area_stats,
    "class_distribution": tool_class_distribution,
    "training_metrics": tool_training_metrics,
}

# OpenAI-compatible tool schemas exposed to an optional hosted LLM.
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "bbox_area_stats",
            "description": "Compute bounding-box area statistics and list suspiciously "
                           "small boxes. Use for questions about box size, tiny boxes, "
                           "coverage, or suspicious annotations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "min_pixels": {"type": "integer",
                                   "description": "Boxes smaller than this area (px^2) are suspicious."},
                    "min_area_ratio": {"type": "number",
                                       "description": "Boxes covering less than this fraction of the image are suspicious."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "class_distribution",
            "description": "Count annotations per class and report class imbalance. Use for "
                           "questions about classes, categories, or imbalance.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "training_metrics",
            "description": "Return epoch-level training and validation loss metrics, including "
                           "the best epoch. Use for questions about training or convergence.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

LLM_SYSTEM_PROMPT = (
    "You are a data auditor for a small COCO-format robotic-arm dataset built from automatically "
    "annotated images. Answer the user's question using ONLY the retrieved dataset context and "
    "the outputs of the provided tools; never invent counts, image names, or metrics. Call a tool "
    "when the question concerns box sizes, suspicious boxes, class distribution, imbalance, or "
    "training metrics. If the available evidence is insufficient, say exactly what is missing. "
    "Keep answers concise, state the numbers you relied on, and cite image/doc ids when relevant."
)


class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible chat client (no SDK dependency).

    Configuration (environment variables):
      AUGLE_LLM_API_KEY   / OPENAI_API_KEY   – API key (required)
      AUGLE_LLM_BASE_URL  / OPENAI_BASE_URL  – default https://api.openai.com/v1
      AUGLE_LLM_MODEL     / OPENAI_MODEL     – default gpt-4o-mini

    Any local OpenAI-compatible server (Ollama, vLLM, LM Studio) works by pointing
    AUGLE_LLM_BASE_URL at it. No key is bundled and no live call is made unless a
    key is present.
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: int = 90) -> None:
        self.api_key = (api_key or os.environ.get("AUGLE_LLM_API_KEY")
                        or os.environ.get("OPENAI_API_KEY"))
        self.base_url = (base_url or os.environ.get("AUGLE_LLM_BASE_URL")
                         or os.environ.get("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.model = (model or os.environ.get("AUGLE_LLM_MODEL")
                      or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Return the assistant message dict from a chat-completions response."""
        import requests

        if not self.api_key:
            raise RuntimeError("no API key configured")
        payload: dict = {"model": self.model, "messages": messages, "temperature": 0.0}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]


# --------------------------------------------------------------------------- #
# Router + auditor
# --------------------------------------------------------------------------- #
TOOL_KEYWORDS = {
    "bbox_area_stats": ["small box", "small boxes", "tiny", "area", "size", "suspicious",
                        "bounding box", "bbox", "biggest", "largest", "coverage"],
    "class_distribution": ["class", "imbalance", "imbalanced", "distribution", "category",
                           "categories", "how many annotations"],
    "training_metrics": ["loss", "epoch", "training", "converge", "val", "learning rate"],
}


class RAGAuditor:
    def __init__(self, coco_path: Path = DEFAULT_COCO, log_path: Path = DEFAULT_LOG,
                 force_fallback: bool = False, rebuild: bool = False, top_k: int = 4,
                 use_llm: bool | None = None, llm: OpenAICompatibleLLM | None = None) -> None:
        self.coco_path = Path(coco_path)
        self.coco = load_coco(self.coco_path)
        self.log_path = Path(log_path)
        self.top_k = top_k
        self.docs = build_documents(self.coco, self.log_path)
        self.embedder = get_embedder(force_fallback)
        self.store = FaissVectorStore(self.embedder.dim)
        self.llm = llm or OpenAICompatibleLLM()
        if use_llm is False:
            self.llm = None
        elif use_llm is True and not self.llm.available:
            print("[auditor] --llm requested but no API key is set "
                  "(AUGLE_LLM_API_KEY / OPENAI_API_KEY); using offline mode.")
        if self.llm is not None and self.llm.available:
            print(f"[auditor] LLM tool-calling enabled: {self.llm.model} @ {self.llm.base_url}")
        else:
            print("[auditor] LLM disabled: deterministic router + retrieval mode")
        cache_ok = (not rebuild and (INDEX_DIR / "docs.json").exists()
                    and (INDEX_DIR / "index.faiss").exists())
        if cache_ok:
            try:
                payload = json.loads((INDEX_DIR / "docs.json").read_text(encoding="utf-8"))
                if payload.get("embedder") == self.embedder.name:
                    import faiss
                    self.store.index = faiss.read_index(str(INDEX_DIR / "index.faiss"))
                    self.store.docs = [Document(d["doc_id"], d["text"], d["metadata"])
                                       for d in payload["docs"]]
                    print(f"[auditor] loaded cached index ({len(self.store.docs)} documents)")
                    return
            except Exception as exc:
                print(f"[auditor] cache unusable ({exc}); rebuilding")
        self.rebuild()
        print(f"[auditor] built index: {len(self.docs)} documents, embedder={self.embedder.name}")

    def rebuild(self) -> None:
        vectors = self.embedder.encode([d.text for d in self.docs])
        self.store = FaissVectorStore(self.embedder.dim)
        self.store.add(self.docs, vectors)
        self.store.save(INDEX_DIR, self.embedder.name)

    def route(self, query: str) -> list[str]:
        q = query.lower()
        chosen = [name for name, keys in TOOL_KEYWORDS.items()
                  if any(k in q for k in keys)]
        # A training-log question should not fire bbox tools on generic "box" hits.
        if "epoch" in q or "loss" in q:
            chosen = [c for c in chosen if c == "training_metrics"] or ["training_metrics"]
        return chosen

    def retrieve(self, query: str) -> list[tuple[dict, float]]:
        vec = self.embedder.encode([query])
        return [({"doc_id": d.doc_id, "text": d.text, "metadata": d.metadata}, score)
                for d, score in self.store.search(vec, self.top_k)]

    def _execute_tool(self, name: str, arguments: dict) -> dict:
        if name == "bbox_area_stats":
            allowed = {k: arguments[k] for k in ("min_pixels", "min_area_ratio")
                       if k in arguments}
            return tool_bbox_area_stats(self.coco, **allowed)
        if name == "class_distribution":
            return tool_class_distribution(self.coco)
        if name == "training_metrics":
            return tool_training_metrics(self.log_path)
        return {"tool": name, "error": f"unknown tool: {name}"}

    def ask(self, query: str) -> dict:
        if self.llm is not None and self.llm.available:
            try:
                return self._ask_llm(query)
            except Exception as exc:
                print(f"[auditor] LLM call failed ({type(exc).__name__}: {exc}); "
                      "falling back to offline auditor.")
                result = self._ask_offline(query)
                result["llm"] = {"used": False, "error": f"{type(exc).__name__}: {exc}"}
                return result
        result = self._ask_offline(query)
        result["llm"] = {"used": False, "reason": "no_api_key" if self.llm else "disabled"}
        return result

    def _ask_offline(self, query: str) -> dict:
        tool_names = self.route(query)
        results = [self._execute_tool(name, {}) for name in tool_names]
        sources = self.retrieve(query)
        answer = self._compose(query, results, sources)
        return {"query": query, "tool_calls": results, "sources": sources, "answer": answer}

    def _context_block(self, sources) -> str:
        if not sources:
            return "No retrieved context."
        lines = []
        for src, score in sources:
            lines.append(f"[{src['doc_id']} | similarity {score:.3f}] {src['text']}")
        return "\n".join(lines)

    def _ask_llm(self, query: str, max_tool_rounds: int = 4) -> dict:
        sources = self.retrieve(query)
        messages: list[dict] = [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Question: {query}\n\nRetrieved dataset context:\n{self._context_block(sources)}"},
        ]
        executed: list[dict] = []
        answer = ""
        for _ in range(max_tool_rounds):
            message = self.llm.chat(messages, TOOL_SCHEMAS)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                answer = (message.get("content") or "").strip()
                break
            messages.append({"role": "assistant", "content": message.get("content"),
                             "tool_calls": tool_calls})
            for call in tool_calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._execute_tool(name, args)
                executed.append(result)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": json.dumps(result, default=str)})
        if not answer and executed:
            answer = self._compose(query, executed, sources)
        return {"query": query, "tool_calls": executed, "sources": sources,
                "answer": answer or "The model returned an empty answer.",
                "llm": {"used": True, "model": self.llm.model,
                        "base_url": self.llm.base_url}}

    @staticmethod
    def _compose(query: str, results: list[dict], sources) -> str:
        if not results:
            if not sources:
                return "No indexed documents are available."
            top = sources[0][0]["text"]
            return f"Retrieved context: {top}"
        parts = []
        for r in results:
            if r["tool"] == "bbox_area_stats":
                parts.append(
                    f"{r['n_boxes']} boxes, median area {r['median_area_px2']} px^2, "
                    f"mean coverage {r['mean_area_ratio'] * 100:.2f}% of image; "
                    f"{r['suspicious_count']} suspiciously small box(es) "
                    f"(< {r['thresholds']['min_pixels']} px^2 or "
                    f"< {r['thresholds']['min_area_ratio'] * 100:.2f}% of image).")
                for ex in r["suspicious_examples"][:3]:
                    parts.append(f"  e.g. {ex['image']} ann #{ex['annotation_id']} "
                                 f"{ex['bbox']} ({ex['area_px2']} px^2).")
            elif r["tool"] == "class_distribution":
                dist = ", ".join(f"{k}={v}" for k, v in r["counts"].items())
                if r["single_class_dataset"]:
                    parts.append(f"Class counts: {dist}. Single-class detection dataset; "
                                 "imbalance is not meaningful across classes, so monitor "
                                 "spatial/area balance instead.")
                else:
                    parts.append(f"Class counts: {dist}. Imbalance ratio "
                                 f"{r['imbalance_ratio']} (imbalanced={r['imbalanced']}).")
            else:
                if "error" in r:
                    parts.append(f"Training metrics unavailable: {r['error']}.")
                else:
                    parts.append(
                        f"Training: {r['epochs_logged']} epochs logged, train loss "
                        f"{r['first_train_loss']} -> {r['final_train_loss']}, val loss "
                        f"{r['first_val_loss']} -> {r['final_val_loss']}, best epoch "
                        f"{r['best_epoch']} (val {r['best_val_loss']}).")
        parts.append(f"Retrieved {len(sources)} supporting chunk(s), top source: "
                     f"{sources[0][0]['doc_id'] if sources else 'none'}.")
        return " ".join(parts)


DEMO_QUERIES = [
    "Are there suspiciously small bounding boxes in the dataset?",
    "What is the class distribution and is the dataset imbalanced?",
    "How did the training and validation loss evolve over epochs?",
    "Find images where the robotic arm covers most of the frame.",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG auditor over COCO + training logs")
    parser.add_argument("--coco", default=str(DEFAULT_COCO))
    parser.add_argument("--log", default=str(DEFAULT_LOG))
    parser.add_argument("--query", help="single natural-language question")
    parser.add_argument("--demo", action="store_true", help="run scripted demo queries")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--rebuild", action="store_true", help="force index rebuild")
    parser.add_argument("--fallback-embedder", action="store_true",
                        help="skip Sentence-Transformers and use hashing embedder")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument("--llm", action="store_true",
                           help="require hosted LLM tool-calling (needs API key env var)")
    llm_group.add_argument("--no-llm", action="store_true",
                           help="force offline deterministic auditor")
    parser.add_argument("--llm-model", default=None,
                        help="override AUGLE_LLM_MODEL")
    parser.add_argument("--llm-base-url", default=None,
                        help="override AUGLE_LLM_BASE_URL (OpenAI-compatible endpoint)")
    args = parser.parse_args(argv)

    if not Path(args.coco).exists():
        raise SystemExit(f"Missing {args.coco}. Run collect_and_annotate.py first.")
    llm_client = OpenAICompatibleLLM(model=args.llm_model, base_url=args.llm_base_url)
    auditor = RAGAuditor(Path(args.coco), Path(args.log),
                         force_fallback=args.fallback_embedder,
                         rebuild=args.rebuild, top_k=args.top_k,
                         use_llm=False if args.no_llm else (True if args.llm else None),
                         llm=llm_client)

    def show(result: dict) -> None:
        if args.json:
            print(json.dumps(result, indent=2, default=str))
            return
        print(f"\nQ: {result['query']}")
        print(f"A: {result['answer']}")
        mode = result.get("llm", {})
        print("mode: " + (f"llm:{mode.get('model')}" if mode.get("used") else "offline"))
        if result["tool_calls"]:
            print("tool_calls: " + ", ".join(t["tool"] for t in result["tool_calls"]))
        print("sources:")
        for src, score in result["sources"][:3]:
            print(f"  - {src['doc_id']} (score {score:.3f}): {src['text'][:110]}...")

    if args.demo:
        for q in DEMO_QUERIES:
            show(auditor.ask(q))
    elif args.query:
        show(auditor.ask(args.query))
    elif args.interactive:
        print("RAG auditor ready. Type 'exit' to quit.")
        while True:
            try:
                q = input("\nQ: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                show(auditor.ask(q))
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
