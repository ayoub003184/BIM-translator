"""Unit and integration tests for Member 2 slicer, loader, evaluator, and train.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from models.evaluate import (
    build_error_analysis_markdown,
    build_experiment_comparison_markdown,
    compute_classification_metrics,
    save_evaluation_artifacts,
)
from src.utils import config
from src.utils.vocabulary import get_class_ids
from src.utils.dataset_loader import (
    discover_clips_in_dir,
    generate_synthetic_dataset,
    iter_minibatches,
    load_dataset_splits,
    parse_clip_provenance,
    stratified_group_split,
    verify_no_split_leakage,
)
from src.vision.sequence_slicer import (
    SequenceBuffer,
    convert_clip_file,
    slice_sequence,
    slice_sliding_windows,
)


def _tf_keras_available() -> bool:
    try:
        import tensorflow as tf  # noqa: F401
        from tensorflow import keras  # noqa: F401
        _ = keras.layers
        return True
    except Exception:
        return False


REQUIRES_TF_KERAS = pytest.mark.skipif(
    not _tf_keras_available(),
    reason="Compatible TensorFlow + Keras 3 installation is required.",
)


def _write_mini_dictionary(tmp_path: Path, class_ids: list[str]) -> Path:
    payload = {
        "version": "1.0",
        "entries": [
            {
                "id": cid,
                "label_ms": cid.replace("_", " ").title(),
                "category": "test",
                "preview_asset": f"assets/sign_previews/{cid}.gif",
            }
            for cid in class_ids
        ],
    }
    dict_path = tmp_path / "bim_dictionary.json"
    dict_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dict_path


def _populate_raw_clips(
    raw_dir: Path,
    class_ids: list[str],
    *,
    clips_per_class: dict[str, int],
    feature_dim: int = 16,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    frame_lengths = [12, 30, 55, 18, 42]
    for cid in class_ids:
        cdir = raw_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(clips_per_class[cid]):
            n_frames = frame_lengths[i % len(frame_lengths)]
            arr = rng.standard_normal((n_frames, feature_dim)).astype(np.float32)
            np.save(cdir / f"{cid}_{i:04d}.npy", arr)


# ----------------------------------------------- sequence_slicer & SequenceBuffer


def test_slice_sequence_handles_short_exact_and_long_clips() -> None:
    feat_dim = 16
    short = np.arange(10 * feat_dim, dtype=np.float32).reshape(10, feat_dim)
    padded_zero = slice_sequence(short, target_length=30, feature_dim=feat_dim, pad_mode="zero")
    assert padded_zero.shape == (30, feat_dim)
    assert padded_zero.dtype == np.float32
    np.testing.assert_allclose(padded_zero[:10], short)
    np.testing.assert_allclose(padded_zero[10:], 0.0)

    padded_edge = slice_sequence(short, target_length=30, feature_dim=feat_dim, pad_mode="edge")
    np.testing.assert_allclose(padded_edge[10:], np.repeat(short[-1:], 20, axis=0))

    exact = np.ones((30, feat_dim), dtype=np.float32)
    out_exact = slice_sequence(exact, target_length=30, feature_dim=feat_dim)
    assert out_exact.shape == (30, feat_dim)
    np.testing.assert_allclose(out_exact, exact)

    long_clip = np.arange(100 * feat_dim, dtype=np.float32).reshape(100, feat_dim)
    uniform = slice_sequence(long_clip, target_length=30, feature_dim=feat_dim, trim_mode="uniform")
    assert uniform.shape == (30, feat_dim)
    np.testing.assert_allclose(uniform[0], long_clip[0])
    np.testing.assert_allclose(uniform[-1], long_clip[-1])

    center = slice_sequence(long_clip, target_length=30, feature_dim=feat_dim, trim_mode="center")
    np.testing.assert_allclose(center, long_clip[35:65])

    tail = slice_sequence(long_clip, target_length=30, feature_dim=feat_dim, trim_mode="tail")
    np.testing.assert_allclose(tail, long_clip[-30:])


def test_slice_sliding_windows_and_convert_clip_file(tmp_path: Path) -> None:
    feat_dim = 12
    short_clip = np.ones((15, feat_dim), dtype=np.float32)
    short_windows = slice_sliding_windows(short_clip, window_length=30, stride=10, feature_dim=feat_dim)
    assert len(short_windows) == 1
    assert short_windows[0].shape == (30, feat_dim)

    long_clip = np.arange(65 * feat_dim, dtype=np.float32).reshape(65, feat_dim)
    windows = slice_sliding_windows(long_clip, window_length=30, stride=15, feature_dim=feat_dim)
    # starts: 0, 15, 30, plus tail 35 -> 4 windows
    assert len(windows) == 4
    np.testing.assert_allclose(windows[-1], long_clip[-30:])

    capped = slice_sliding_windows(
        long_clip, window_length=30, stride=10, feature_dim=feat_dim, max_windows=2
    )
    assert len(capped) == 2

    in_path = tmp_path / "raw_clip.npy"
    out_path = tmp_path / "std_clip.npy"
    np.save(in_path, long_clip)
    orig_frames, saved_shape = convert_clip_file(
        in_path, out_path, target_length=30, feature_dim=feat_dim
    )
    assert orig_frames == 65
    assert saved_shape == (30, feat_dim)
    assert np.load(out_path).shape == (30, feat_dim)


def test_sequence_buffer_rolling_contract() -> None:
    buf = SequenceBuffer(sequence_length=4, feature_dim=3)
    assert not buf.is_full()
    with pytest.raises(ValueError, match="not full"):
        buf.get()

    for i in range(4):
        buf.push(np.full(3, float(i), dtype=np.float32))
    assert buf.is_full()
    assert len(buf) == 4
    np.testing.assert_allclose(buf.get()[:, 0], [0.0, 1.0, 2.0, 3.0])

    # Pushing 5th frame drops oldest frame (0.0)
    buf.push(np.full(3, 4.0, dtype=np.float32))
    np.testing.assert_allclose(buf.get()[:, 0], [1.0, 2.0, 3.0, 4.0])

    # Rejects wrong shape and NaN
    with pytest.raises(ValueError, match="shape"):
        buf.push(np.zeros(5, dtype=np.float32))
    with pytest.raises(ValueError, match="NaN"):
        buf.push(np.array([1.0, np.nan, 0.0], dtype=np.float32))

    buf.clear()
    assert len(buf) == 0
    assert not buf.is_full()


# ---------------------------------------------- dataset_loader & split integrity


def test_parse_clip_provenance_distinguishes_public_and_self_recorded() -> None:
    clip_id, group_id, src, signer, session = parse_clip_provenance(
        Path("terima_kasih_0012.npy"), "terima_kasih"
    )
    assert (clip_id, src, signer, session) == ("terima_kasih_0012", "public", None, None)
    assert group_id == "public:terima_kasih:terima_kasih_0012"

    # Windowed public clip shares the same base group_id
    clip_id_w, group_id_w, _, _, _ = parse_clip_provenance(
        Path("terima_kasih_0012_w02.npy"), "terima_kasih"
    )
    assert clip_id_w == clip_id
    assert group_id_w == group_id

    s_clip, s_group, s_src, s_signer, s_session = parse_clip_provenance(
        Path("self_S1_sess02_05.npy"), "tolong"
    )
    assert (s_clip, s_src, s_signer, s_session) == (
        "self_S1_sess02_05",
        "self_recorded",
        "S1",
        "sess02",
    )
    assert s_group == "self:S1:sess02"


def test_stratified_group_split_zero_leakage_capping_and_holdout(tmp_path: Path) -> None:
    class_ids = ["hi", "tolong", "air"]
    dict_path = _write_mini_dictionary(tmp_path, class_ids)
    raw_dir = tmp_path / "raw"
    _populate_raw_clips(
        raw_dir,
        class_ids,
        clips_per_class={"hi": 20, "tolong": 10, "air": 10},
        feature_dim=16,
    )
    # Add self-recorded clips for signer S2 to test cross-signer holdout
    np.save(
        raw_dir / "tolong" / "self_S2_s01_01.npy",
        np.zeros((20, 16), dtype=np.float32),
    )
    np.save(
        raw_dir / "tolong" / "self_S2_s01_02.npy",
        np.zeros((20, 16), dtype=np.float32),
    )

    records = discover_clips_in_dir(raw_dir, dict_path)
    tr, va, te = stratified_group_split(
        records,
        train_ratio=0.80,
        val_ratio=0.10,
        test_ratio=0.10,
        seed=42,
        max_samples_per_class=10,
        holdout_self_signers={"S2"},
    )
    # Every class appears in every split, hi was capped to 10 clips
    assert sum(1 for r in tr + va + te if r.class_id == "hi") == 10
    assert all(r.signer_id != "S2" for r in tr + va)
    assert sum(1 for r in te if r.signer_id == "S2") == 2

    # Determinism check
    tr2, va2, te2 = stratified_group_split(
        records,
        seed=42,
        max_samples_per_class=10,
        holdout_self_signers={"S2"},
    )
    assert [r.clip_id for r in tr] == [r.clip_id for r in tr2]
    assert [r.clip_id for r in va] == [r.clip_id for r in va2]
    assert [r.clip_id for r in te] == [r.clip_id for r in te2]

    # Leakage detector must catch overlap
    with pytest.raises(ValueError, match="leakage"):
        verify_no_split_leakage(["g1", "g2"], ["g2", "g3"], ["g4"])


def test_load_dataset_splits_with_sliding_windows_and_zscore(tmp_path: Path) -> None:
    class_ids = ["hi", "terima_kasih", "tolong"]
    dict_path = _write_mini_dictionary(tmp_path, class_ids)
    raw_dir = tmp_path / "raw"
    _populate_raw_clips(
        raw_dir,
        class_ids,
        clips_per_class={"hi": 10, "terima_kasih": 10, "tolong": 10},
        feature_dim=16,
    )

    train_s, val_s, test_s, meta = load_dataset_splits(
        raw_dir=raw_dir,
        dictionary_path=dict_path,
        sequence_length=20,
        feature_dim=16,
        use_sliding_windows=True,
        window_stride=10,
        normalization="zscore",
        seed=42,
    )
    assert train_s.X.shape[1:] == (20, 16)
    assert val_s.X.shape[1:] == (20, 16)
    assert test_s.X.shape[1:] == (20, 16)
    assert train_s.X.dtype == np.float32
    assert meta["split_report"]["leakage_check"]["leakage_free"] is True
    assert meta["preprocessing_config"]["normalization"] == "zscore"
    assert len(meta["class_weights"]) == 3


def test_iter_minibatches_balanced_sampling() -> None:
    X = np.zeros((12, 5, 4), dtype=np.float32)
    y = np.array([0] * 10 + [1] * 2, dtype=np.int32)
    seen_y = np.concatenate(
        [yb for _, yb in iter_minibatches(X, y, batch_size=4, seed=42, balanced_sampling=True)]
    )
    assert int(np.sum(seen_y == 0)) == 10
    assert int(np.sum(seen_y == 1)) == 10


# ------------------------------------------------------- evaluate.py & train.py


def test_compute_classification_metrics_and_artifact_saving(tmp_path: Path) -> None:
    class_ids = ["hi", "tolong", "air"]
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    # Sample index 3 (true=tolong) is misclassified as air
    probs = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.85, 0.10, 0.05],
            [0.05, 0.85, 0.10],
            [0.05, 0.25, 0.70],
            [0.05, 0.05, 0.90],
            [0.10, 0.10, 0.80],
        ],
        dtype=np.float32,
    )
    metrics = compute_classification_metrics(y_true, probs, class_ids)
    assert metrics["accuracy"] == pytest.approx(5 / 6, abs=1e-5)
    assert metrics["confusion_matrix"] == [[2, 0, 0], [0, 1, 1], [0, 0, 2]]
    assert metrics["top_confused_pairs"][0]["true_class"] == "tolong"
    assert metrics["top_confused_pairs"][0]["predicted_class"] == "air"
    assert metrics["weakest_classes"][0]["class_id"] == "tolong"

    md_err = build_error_analysis_markdown("demo_run", metrics)
    assert "tolong" in md_err and "air" in md_err

    comp_md = build_experiment_comparison_markdown(
        [
            {
                "run_name": "adam_lr1e-3",
                "optimizer": "adam",
                "learning_rate": 1e-3,
                "sequence_length": 30,
                "best_epoch": 5,
                "best_val_loss": 0.4,
                "best_val_accuracy": 0.88,
                "best_val_macro_f1": 0.87,
                "test_accuracy": 0.85,
                "test_macro_f1": 0.84,
                "latency_mean_ms": 12.3,
            }
        ]
    )
    assert "adam_lr1e-3" in comp_md

    history = [
        {
            "epoch": 1,
            "train_loss": 1.1,
            "train_accuracy": 0.5,
            "val_loss": 1.0,
            "val_accuracy": 0.6,
            "val_macro_f1": 0.58,
        }
    ]
    artifacts = save_evaluation_artifacts(
        tmp_path / "run_1",
        run_name="run_1",
        history=history,
        val_metrics=metrics,
        test_metrics=metrics,
        class_ids=class_ids,
    )
    assert Path(artifacts["metrics_json"]).is_file()
    assert Path(artifacts["confusion_matrix_csv"]).is_file()
    assert Path(artifacts["error_analysis_md"]).is_file()


def test_generate_synthetic_dataset_matches_project_dictionary() -> None:
    tr, va, te, meta = generate_synthetic_dataset(
        samples_per_class=5,
        sequence_length=10,
        feature_dim=16,
        seed=config.RANDOM_SEED,
    )
    assert meta["num_classes"] == len(get_class_ids(config.DICTIONARY_PATH)) == 117
    assert tr.X.shape[1:] == (10, 16)
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert meta["split_report"]["leakage_check"]["leakage_free"] is True


@REQUIRES_TF_KERAS
def test_train_cli_dry_run_end_to_end(tmp_path: Path) -> None:
    import train

    model_dir = tmp_path / "weights"
    logs_dir = tmp_path / "logs"
    result = train.main(
        [
            "--mode",
            "single",
            "--dry-run",
            "--dry-run-samples-per-class",
            "4",
            "--sequence-length",
            "8",
            "--feature-dim",
            "16",
            "--lstm-units",
            "16",
            "--dense-units",
            "16",
            "--epochs",
            "2",
            "--batch-size",
            "16",
            "--output-model-dir",
            str(model_dir),
            "--logs-dir",
            str(logs_dir),
        ]
    )
    assert result["export_manifest"]["within_size_budget"] is True
    assert result["verify_report"]["checksums_valid"] is True
    assert (logs_dir / "experiment_comparison.md").is_file()
