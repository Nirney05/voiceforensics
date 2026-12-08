"""Models (weeks 5-10) and explainability (weeks 11-12): shapes, MFM, fusion alignment and dropout,
fine-tuning parameter groups, late-fusion weight on validation only, IG / Grad-CAM / occlusion / sanity."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vf.audio.segment import Segment
from vf.config import load_config
from vf.data.guard import LockedSplitError
from vf.inference import RunArtifacts
from vf.models.cnn import SpecCNN
from vf.models.fusion import AlignmentError, FusionModel, assert_aligned, choose_late_weight, late_fusion
from vf.models.lcnn import LCNN, MFM2D
from vf.models.rawnet2 import RawNet2
from vf.models.wavlm import (
    LayerAggregator,
    WavLMEncoder,
    WavLMFineTune,
    WavLMHead,
    pooled_layer_embeddings,
    tiny_config,
)
from vf.reproduce import _reference_branch
from vf.xai import attribution as A
from vf.xai.segments import timeline


def test_mfm_is_elementwise_max() -> None:
    x = torch.randn(2, 6, 3, 3)
    assert torch.equal(MFM2D()(x), torch.maximum(x[:, :3], x[:, 3:]))


@pytest.mark.parametrize("model,inp", [(LCNN(60), torch.randn(2, 60, 398)), (SpecCNN(), torch.randn(2, 80, 398)),
                                       (RawNet2(res2=32, gru=64), torch.randn(2, 16000))])
def test_forward_shapes(model: torch.nn.Module, inp: torch.Tensor) -> None:
    model.eval()
    assert model(inp).shape == (2, 2)
    assert model.embed(inp).shape == (2, model.embed_dim)


def test_wavlm_tiny_layers_and_aggregators() -> None:
    torch.manual_seed(0)
    enc = WavLMEncoder(config=tiny_config())
    h = pooled_layer_embeddings(enc, torch.randn(2, 16000))
    assert h.shape == (2, enc.n_layers, enc.dim)
    for mode, sel in (("last", None), ("weighted", None), ("select", [1, 2])):
        assert LayerAggregator(enc.n_layers, mode, sel)(h).shape == (2, enc.dim)  # type: ignore[arg-type]
    assert WavLMHead(enc.n_layers, enc.dim)(h).shape == (2, 2)


def test_finetune_param_groups_and_freezing() -> None:
    m = WavLMFineTune(WavLMEncoder(config=tiny_config()), top_layers=1)
    groups = m.param_groups(2e-5, 1e-4, 0.0)
    assert groups[0]["lr"] == 2e-5 and groups[1]["lr"] == 1e-4
    frozen = [p for p in m.encoder.model.feature_extractor.parameters()]
    assert all(not p.requires_grad for p in frozen)
    assert any(p.requires_grad for p in m.encoder.model.encoder.layers[-1].parameters())


@pytest.mark.parametrize("strategy", ["concat", "gated", "attention"])
def test_fusion_strategies(strategy: str) -> None:
    m = FusionModel(60, 3, 32, d=16, strategy=strategy, modality_dropout=0.3)  # type: ignore[arg-type]
    m.train()
    assert m(torch.randn(4, 60, 398), torch.randn(4, 3, 32)).shape == (4, 2)


def test_modality_dropout_never_drops_both() -> None:
    m = FusionModel(60, 3, 32, d=8, modality_dropout=1.0)
    m.train()
    a, b = torch.ones(2000, 8), torch.ones(2000, 8)
    da, db = m._modality_dropout(a, b)
    both = ((da.sum(1) == 0) & (db.sum(1) == 0)).sum()
    assert both == 0 and (da.sum(1) == 0).any() and (db.sum(1) == 0).any()
    m.eval()
    assert torch.equal(m._modality_dropout(a, b)[0], a)


def test_alignment_check_fails_on_misalignment() -> None:
    meta = [{"audio_id": "x", "segment": 0, "start_sample": 0, "label": 1}]
    assert_aligned(meta, meta)
    with pytest.raises(AlignmentError):
        assert_aligned(meta, [{**meta[0], "start_sample": 16000}])
    with pytest.raises(AlignmentError):
        assert_aligned(meta, [{**meta[0], "label": 0}])


def test_late_fusion_weight_chosen_on_validation_only() -> None:
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    good = np.clip(y * 0.6 + 0.2 + rng.normal(0, 0.1, 400), 0, 1)
    bad = rng.uniform(0, 1, 400)
    a, trials = choose_late_weight(good, bad, y, "val")
    assert a >= 0.8 and len(trials) == 21
    assert np.allclose(late_fusion(good, bad, 1.0), good)
    with pytest.raises(LockedSplitError):
        choose_late_weight(good, bad, y, "test")


def test_cost_profile_reports_params_and_latency() -> None:
    from vf.models.cost import profile

    m = LCNN(60)
    out = profile(m, lambda d: (torch.randn(1, 60, 398, device=d),), runs=2)
    assert out["params"] > 0 and out["cpu"]["median_ms"] > 0 and (out["flops"] is None or out["flops"] > 0)


# ------------------------------------------------------------------ explainability
@pytest.fixture(scope="module")
def trained_lcnn() -> tuple[LCNN, torch.Tensor]:
    """LCNN fitted for a few steps to a planted cue (energy in rows 10-20, frames 100-150 => synthetic)."""
    torch.manual_seed(0)
    m = LCNN(60, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(60):
        x = torch.randn(16, 60, 200) * 0.5
        y = torch.randint(0, 2, (16,))
        x[y == 1, 10:20, 100:150] += 2.0
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    x = torch.randn(1, 60, 200) * 0.5
    x[0, 10:20, 100:150] += 2.0
    return m, x


def test_integrated_gradients_completeness_and_two_baselines(trained_lcnn) -> None:  # noqa: ANN001
    m, x = trained_lcnn
    z = A.integrated_gradients(m, x, A.baseline_for(x, "zeros"), steps=64)
    b = A.integrated_gradients(m, x, A.baseline_for(x, "blur"), steps=64)
    for r in (z, b):
        assert abs(r["delta"]) < 0.1 * max(1.0, abs(r["f_x"] - r["f_baseline"]))
    att = np.abs(z["attr"])
    assert att[10:20, 100:150].mean() > 2 * att.mean()  # attribution lands on the planted cue


def test_gradcam_and_occlusion_find_cue(trained_lcnn) -> None:  # noqa: ANN001
    m, x = trained_lcnn
    cam = A.grad_cam(m, x)
    assert cam.shape == (60, 200) and cam.max() == pytest.approx(1.0)
    occ_t = A.occlusion_feature(m, x, "time", 25)
    assert 90 <= int(np.argmax(occ_t)) <= 160
    occ_f = A.occlusion_feature(m, x, "freq", 5)
    assert 5 <= int(np.argmax(occ_f)) <= 25


def test_sanity_checks(trained_lcnn) -> None:  # noqa: ANN001
    m, x = trained_lcnn
    attr_fn = lambda mm, xx: A.integrated_gradients(mm, xx, A.baseline_for(xx, "zeros"), 16)["attr"]  # noqa: E731
    rnd = A.randomized_weights_test(m, x, attr_fn)
    assert rnd["spearman_trained_vs_random"] < 0.9
    d = A.deletion_curve(m, x, np.abs(attr_fn(m, x)), steps=8)
    assert d["auc_attributed"] < d["auc_random"]  # removing attributed cells hurts the score faster


def test_wave_occlusion_model_agnostic() -> None:
    w = np.zeros(32000, np.float32)
    w[16000:20000] = 1.0
    out = A.occlusion_wave(lambda y: float(np.mean(np.abs(y))), w, 16000, 0.25, 0.25)
    assert out["starts_s"][int(np.argmax(out["drop"]))] in (1.0, 1.25)


def test_timeline_max_and_consistency() -> None:
    sr = 16000
    segs = [Segment("a", 0, 0, 64000, sr, 0), Segment("a", 1, 48000, 112000, sr, 0)]  # overlap 3-4 s
    tl = timeline(np.array([0.9, 0.1]), segs, 7.0, threshold=0.5, frame_s=0.5)
    t = np.array(tl["t"])
    overlap = (t > 3) & (t < 4)
    assert np.allclose(np.array(tl["max_p"])[overlap], 0.9)
    assert set(np.array(tl["consistent"])[overlap]) == {"mixed"}
    assert tl["consistent"][0] == "synthetic" and tl["consistent"][-1] == "genuine"
    assert tl["n_effective_windows"] == 2 and tl["n_windows"] == 2


def test_timeline_partial_frame_and_uncovered_frames_are_valid_json() -> None:
    segment = Segment("a", 0, 1600, 32320, 16000, 0)
    tl = timeline(np.array([0.9]), [segment], 2.02, threshold=0.5)
    json.dumps(tl, allow_nan=False)
    assert tl["max_p"][0] is None
    assert tl["max_p"][-1] == pytest.approx(0.9)
    assert tl["t"][-1] == pytest.approx(2.01)
    assert tl["regions"][-1]["end_s"] == pytest.approx(2.02)


def test_fusion_reference_is_selected_from_validation_for_each_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    val_eer = {("lfcc_lcnn", "seed2"): 0.1, ("wavlm_frozen_mlp", "seed2"): 0.2,
               ("lfcc_lcnn", "seed10"): 0.3, ("wavlm_frozen_mlp", "seed10"): 0.15}

    def load(run: Path) -> SimpleNamespace:
        return SimpleNamespace(val_metrics={"val_eer": val_eer[(run.parent.name, run.name)]})

    monkeypatch.setattr(RunArtifacts, "load", load)
    cfg = load_config()
    assert _reference_branch(cfg, 2) == "lfcc_lcnn"
    assert _reference_branch(cfg, 10) == "wavlm_frozen_mlp"
