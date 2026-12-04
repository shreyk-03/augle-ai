"""Unit tests for the curation/training/audit pipeline (no network required)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_and_annotate import (  # noqa: E402
    augment_dataset, bbox_to_corners, merge_coco_overrides, validate_coco,
)
import collect_and_annotate as ca  # noqa: E402
from dataset import (  # noqa: E402
    CocoRobotDataset, build_train_transform, clip_xywh, collate_fn, create_dataloaders,
)
from train import (  # noqa: E402
    CosineWarmupScheduler, DetectionLoss, EarlyStopping, MomentumSGD, RobotArmCNN,
    giou_loss, prepare_targets,
)
from llm_auditor import (  # noqa: E402
    HashingEmbedder, FaissVectorStore, TOOL_SCHEMAS, build_documents,
    tool_bbox_area_stats, tool_class_distribution, tool_training_metrics, RAGAuditor,
)


def make_coco(tmp_path: Path, n_images: int = 4) -> tuple[Path, Path]:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    images, anns = [], []
    rng = np.random.default_rng(0)
    for i in range(1, n_images + 1):
        arr = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        cv2.rectangle(arr, (40, 30), (110, 90), (20, 200, 20), -1)
        cv2.imwrite(str(img_dir / f"img{i}.jpg"), arr)
        images.append({"id": i, "file_name": f"img{i}.jpg", "width": 160, "height": 120})
        anns.append({"id": i, "image_id": i, "category_id": 1,
                     "bbox": [40.0, 30.0, 70.0, 60.0], "area": 4200.0, "iscrowd": 0})
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "robotic_arm"}]}
    path = tmp_path / "instances.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    return path, img_dir


# --------------------------------------------------------------------------- #
# COCO validation
# --------------------------------------------------------------------------- #
def test_validate_coco_ok(tmp_path):
    path, _ = make_coco(tmp_path)
    assert validate_coco(json.loads(path.read_text())) == []


def test_validate_coco_catches_bad_bbox(tmp_path):
    path, _ = make_coco(tmp_path)
    coco = json.loads(path.read_text())
    coco["annotations"][0]["bbox"] = [150, 110, 40, 40]  # exceeds bounds
    coco["annotations"][1]["bbox"] = [0, 0, -3, 5]
    errors = validate_coco(coco)
    assert any("exceeds" in e for e in errors)
    assert any("non-positive" in e for e in errors)


# --------------------------------------------------------------------------- #
# Bounding box transforms
# --------------------------------------------------------------------------- #
def test_affine_bbox_matches_warped_image():
    img = np.zeros((100, 100, 3), np.uint8)
    box = [20.0, 25.0, 40.0, 30.0]
    cv2.rectangle(img, (20, 25), (60, 55), (255, 255, 255), -1)
    matrix = cv2.getRotationMatrix2D((50, 50), 12.0, 1.05)
    matrix[:, 2] += (3.0, -2.0)
    warped = cv2.warpAffine(img, matrix, (100, 100))

    corners = bbox_to_corners(box).astype(np.float32)
    mapped = (np.hstack([corners, np.ones((4, 1), np.float32)]) @ matrix.T)
    expected = [mapped[:, 0].min(), mapped[:, 1].min(),
                mapped[:, 0].max() - mapped[:, 0].min(),
                mapped[:, 1].max() - mapped[:, 1].min()]

    ys, xs = np.where(warped[..., 0] > 200)
    actual = [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]
    assert np.allclose(expected, actual, atol=2.0)


def test_clip_xywh_drops_degenerate():
    assert clip_xywh([-10, -10, 5, 50], 100, 100) is None
    out = clip_xywh([10, 10, 30, 40], 100, 100)
    assert out == [10.0, 10.0, 30.0, 40.0]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def test_dataset_samples_and_collate(tmp_path):
    coco_path, img_dir = make_coco(tmp_path)
    ds = CocoRobotDataset(coco_path, img_dir, size=64,
                          transform=build_train_transform(64, seed=1))
    image, target = ds[0]
    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert target["obj"].item() == 1.0
    assert target["boxes"].shape[1] == 4
    if target["boxes"].numel():
        b = target["boxes"][0]
        assert (b >= 0).all() and (b <= 64).all()
    batch = collate_fn([ds[0], ds[1]])
    assert batch["images"].shape == (2, 3, 64, 64)
    assert batch["obj"].shape == (2,)


def test_dataloaders_split(tmp_path):
    coco_path, img_dir = make_coco(tmp_path, n_images=5)
    train_loader, val_loader, base = create_dataloaders(
        coco_path, img_dir, size=32, batch_size=2, val_fraction=0.2)
    assert len(base) == 5
    assert sum(len(b["images"]) for b in train_loader) == 4
    assert sum(len(b["images"]) for b in val_loader) == 1


# --------------------------------------------------------------------------- #
# Model / loss / optimiser
# --------------------------------------------------------------------------- #
def test_model_forward_and_loss_backward():
    model = RobotArmCNN()
    images = torch.randn(4, 3, 64, 64)
    obj_logit, box = model(images)
    assert obj_logit.shape == (4,)
    assert box.shape == (4, 4)
    assert (box >= 0).all() and (box <= 1).all()

    obj_t = torch.tensor([1.0, 1.0, 0.0, 1.0])
    has_box = obj_t > 0.5
    box_t = torch.tensor([[0.5, 0.5, 0.3, 0.3]] * 4)
    loss, parts = DetectionLoss()(obj_logit, box, obj_t, box_t, has_box)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_giou_loss_bounds():
    perfect = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    assert giou_loss(perfect, perfect).item() == pytest.approx(0.0, abs=1e-5)
    far = torch.tensor([[0.05, 0.05, 0.1, 0.1]])
    target = torch.tensor([[0.95, 0.95, 0.1, 0.1]])
    assert 1.0 <= giou_loss(far, target).item() <= 2.1


def test_custom_optimizer_updates_params():
    model = RobotArmCNN()
    before = model.obj_head.weight.detach().clone()
    opt = MomentumSGD(model.parameters(), lr=0.1, momentum=0.9)
    loss = sum(p.square().mean() for p in model.parameters())
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert not torch.allclose(before, model.obj_head.weight)


def test_scheduler_and_early_stopping():
    sched = CosineWarmupScheduler(0.1, warmup_epochs=2, total_epochs=10, min_lr=0.001)
    lrs = [sched.get_lr(e) for e in range(10)]
    assert lrs[0] == pytest.approx(0.05)
    assert lrs[1] == pytest.approx(0.1)
    assert lrs[-1] == pytest.approx(0.001, abs=1e-6)
    stopper = EarlyStopping(patience=2)
    assert not stopper.step(1.0)
    assert not stopper.step(1.05)
    assert stopper.step(1.05)


def test_prepare_targets_normalised():
    from torch.utils.data import DataLoader
    batch = {"images": torch.zeros(2, 3, 32, 32),
             "obj": torch.tensor([1.0, 0.0]),
             "boxes": [torch.tensor([[8.0, 8.0, 16.0, 16.0]]), torch.zeros(0, 4)],
             "paths": ["a", "b"]}
    obj, boxes, has = prepare_targets(batch, torch.device("cpu"), 32)
    assert has.tolist() == [True, False]
    assert boxes[0].tolist() == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-5)


# --------------------------------------------------------------------------- #
# Auditor
# --------------------------------------------------------------------------- #
def test_auditor_tools(tmp_path):
    coco_path, _ = make_coco(tmp_path)
    coco = json.loads(coco_path.read_text())
    coco["annotations"][0]["bbox"] = [0, 0, 4, 4]  # 16 px^2 -> suspicious
    stats = tool_bbox_area_stats(coco, min_pixels=1024)
    assert stats["n_boxes"] == 4
    assert stats["suspicious_count"] == 1
    dist = tool_class_distribution(coco)
    assert dist["counts"]["robotic_arm"] == 4
    assert dist["single_class_dataset"] is True

    log = tmp_path / "log.jsonl"
    log.write_text(
        json.dumps({"type": "epoch", "epoch": 1, "val_total": 2.0, "train_total": 3.0}) + "\n" +
        json.dumps({"type": "epoch", "epoch": 2, "val_total": 1.5, "train_total": 2.0}) + "\n",
        encoding="utf-8")
    metrics = tool_training_metrics(log)
    assert metrics["best_epoch"] == 2
    assert metrics["val_improved"] is True


def test_hashing_embedder_and_faiss(tmp_path):
    embedder = HashingEmbedder(dim=64)
    docs = build_documents({"images": [], "annotations": [],
                            "categories": [{"id": 1, "name": "robotic_arm"}]}, None)
    assert docs and "Dataset summary" in docs[0].text
    store = FaissVectorStore(embedder.dim)
    store.add(docs, embedder.encode([d.text for d in docs]))
    results = store.search(embedder.encode(["how many images are there"])[0], k=1)
    assert results and results[0][0].doc_id == "dataset_summary"


def test_auditor_end_to_end(tmp_path, monkeypatch):
    coco_path, _ = make_coco(tmp_path)
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"type": "epoch", "epoch": 1, "device": "cpu",
                               "images": 4, "lr": 0.01, "train_total": 2.2,
                               "val_total": 2.0, "val_obj": 1.1, "val_box": 0.9}) + "\n",
                   encoding="utf-8")
    monkeypatch.setattr(ca, "ANN_DIR", tmp_path / "ann")  # unused, safety
    import llm_auditor
    monkeypatch.setattr(llm_auditor, "INDEX_DIR", tmp_path / "index")
    auditor = RAGAuditor(coco_path, log, force_fallback=True, rebuild=True)
    assert auditor.route("are there tiny boxes?") == ["bbox_area_stats"]
    assert auditor.route("class imbalance?") == ["class_distribution"]
    assert auditor.route("how did validation loss evolve?") == ["training_metrics"]
    result = auditor.ask("are there suspiciously small boxes?")
    assert result["tool_calls"][0]["tool"] == "bbox_area_stats"
    assert result["sources"]
    assert result["llm"]["used"] is False


# --------------------------------------------------------------------------- #
# Optional hosted-LLM tool calling (stubbed client, no network)
# --------------------------------------------------------------------------- #
class StubLLM:
    model = "stub-model"
    base_url = "http://localhost/v1"

    def __init__(self, fail: bool = False) -> None:
        self.available = True
        self.fail = fail
        self.rounds = 0

    def chat(self, messages, tools=None):
        if self.fail:
            raise RuntimeError("simulated provider outage")
        assert tools, "tool schemas must be sent to the LLM"
        self.rounds += 1
        if self.rounds == 1:
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "bbox_area_stats",
                             "arguments": json.dumps({"min_pixels": 1024})}}]}
        return {"role": "assistant", "content": "4 boxes, 1 below 1024 px^2."}


def _auditor_with_llm(tmp_path, monkeypatch, llm):
    coco_path, _ = make_coco(tmp_path)
    log = tmp_path / "log.jsonl"
    log.write_text("", encoding="utf-8")
    import llm_auditor
    monkeypatch.setattr(llm_auditor, "INDEX_DIR", tmp_path / "index")
    return RAGAuditor(coco_path, log, force_fallback=True, rebuild=True,
                      use_llm=True, llm=llm)


def test_llm_tool_call_loop(tmp_path, monkeypatch):
    stub = StubLLM()
    auditor = _auditor_with_llm(tmp_path, monkeypatch, stub)
    result = auditor.ask("how many tiny boxes are there?")
    assert stub.rounds == 2
    assert [t["tool"] for t in result["tool_calls"]] == ["bbox_area_stats"]
    assert result["tool_calls"][0]["n_boxes"] == 4
    assert result["llm"]["used"] is True
    assert "1 below 1024" in result["answer"]


def test_llm_failure_falls_back_to_offline(tmp_path, monkeypatch):
    auditor = _auditor_with_llm(tmp_path, monkeypatch, StubLLM(fail=True))
    result = auditor.ask("what is the class distribution?")
    assert result["llm"]["used"] is False
    assert "error" in result["llm"]
    assert result["tool_calls"][0]["tool"] == "class_distribution"


def test_tool_schemas_cover_analysis_tools():
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert {"bbox_area_stats", "class_distribution", "training_metrics"} <= names


# --------------------------------------------------------------------------- #
# Annotation provenance
# --------------------------------------------------------------------------- #
def test_augment_to_custom_dir(tmp_path, monkeypatch):
    coco_path, img_dir = make_coco(tmp_path)
    import collect_and_annotate as ca_mod
    monkeypatch.setattr(ca_mod, "ANN_DIR", tmp_path)
    monkeypatch.setattr(ca_mod, "RAW_IMAGES", img_dir)
    out = tmp_path / "aug_out"
    result = augment_dataset(per_image=1, seed=1, size=32, out_dir=out)
    aug = json.loads(result.read_text())
    assert len(aug["images"]) == 4
    assert validate_coco(aug) == []
    assert (out / "augmentation_preview.jpg").exists()


def test_merge_preserves_detector_provenance(tmp_path):
    base, _ = make_coco(tmp_path)
    base_coco = json.loads(base.read_text())
    for ann in base_coco["annotations"]:
        ann["attributes"] = {"detector": "saliency"}
    base.write_text(json.dumps(base_coco), encoding="utf-8")

    override = tmp_path / "override.json"
    override.write_text(json.dumps({
        "images": [base_coco["images"][0]],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                         "bbox": [40, 30, 70, 60], "area": 4200, "iscrowd": 0,
                         "attributes": {"detector": "grounding_dino"}}],
        "categories": base_coco["categories"],
        "info": {"detector": "grounding_dino"},
    }), encoding="utf-8")
    out = tmp_path / "merged.json"
    merge_coco_overrides(base, override, out)
    merged = json.loads(out.read_text())
    assert merged["info"]["annotation_sources"] == {"saliency": 3, "grounding_dino": 1}
    assert merged["info"]["detector"] == "mixed"
    assert "grounding_dino" in merged["info"]["provenance"]
    assert validate_coco(merged) == []
