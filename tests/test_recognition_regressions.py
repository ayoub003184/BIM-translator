"""Regression coverage for feature drift, complete gestures, and false acceptance."""
import json

import numpy as np
import pytest

from models.export_package import signer_preprocessing_contract, validate_preprocessing_contract
from src.utils import config
from src.utils.model_adapter import ModelAdapter, ModelLoadError, StabilityFilter
from src.vision.sign_capture import SignCapture, resample_complete_sign


def frame(value=1):
    return np.full(config.FEATURE_DIM, value, dtype=np.float32)


def test_low_confidence_votes_do_not_make_one_confident_guess_stable():
    stability = StabilityFilter(threshold=.8, window=4, min_agree=3)
    for _ in range(3):
        assert not stability.update(4, .2)
    assert not stability.update(4, .95)
    assert not stability.update(4, .95)
    assert stability.update(4, .95)


def test_completed_prediction_requires_a_clear_top_class_margin():
    from src.utils.model_adapter import Prediction
    prediction = Prediction("terima_kasih", 0, "Terima kasih", .91, 0.0, False, .03)
    assert prediction.margin < config.MINIMUM_CLASS_MARGIN


def test_deployed_feature_transform_is_frozen():
    # These weights were trained with precisely this source; version new transforms.
    assert signer_preprocessing_contract() == {
        "version": "shoulder-centered-v1",
        "sha256": "589f953f2fb306e3af046f44010975e955717d374b7e16a15e9e8baa60b19f9b",
    }
    with pytest.raises(ValueError, match="Feature transform"):
        validate_preprocessing_contract({"normalization": "signer_zscore"}, require=True)
    with pytest.raises(ValueError, match="Feature transform"):
        validate_preprocessing_contract({"normalization": "signer_zscore", "feature_transform": {"version": "face-aware-v2"}})


def test_adapter_rejects_tampered_manifest_before_loading_model(tmp_path):
    model = tmp_path / "bim_bilstm.keras"
    labels = tmp_path / "label_map.json"
    preprocessing = tmp_path / "preprocessing.json"
    model.write_bytes(b"not a model")
    labels.write_text('{"classes": ["hi"]}')
    preprocessing.write_text(json.dumps({"sequence_length": 30, "feature_dim": 1662}))
    (tmp_path / "package_manifest.json").write_text('{"files": {}}')
    with pytest.raises(ModelLoadError, match="checksum"):
        ModelAdapter(model, labels, preprocessing)


def test_capture_waits_for_whole_gesture_and_discards_trailing_gap():
    capture = SignCapture(min_frames=4, gap_frames=3)
    for i in range(8):
        assert capture.push(frame(i), True, i * .1) is None
    assert capture.push(frame(-1), False, 1.0) is None
    assert capture.push(frame(-1), False, 1.1) is None
    complete = capture.push(frame(-1), False, 1.2)
    assert len(complete) == 8
    np.testing.assert_array_equal(complete[:, 0], np.arange(8))
    for i in range(12):
        assert capture.push(frame(-1), False, 2 + i * .1) is None
    sampled = resample_complete_sign(complete)
    assert sampled.shape == (30, 1662)
    assert sampled[0, 0] == 0 and sampled[-1, 0] == 7
    assert len(np.unique(sampled[:, 0])) == 8


def test_capture_preserves_brief_dropout_and_all_of_long_sign():
    capture = SignCapture(min_frames=4, gap_frames=3)
    for i in range(60):
        capture.push(frame(i), i != 20, i * .05)
    complete = None
    for i in range(8):
        result = capture.push(frame(-1), False, 3.1 + i * .1)
        if result is not None:
            complete = result
            break
    assert len(complete) == 59
    assert complete[20, 0] == 21
    assert resample_complete_sign(complete)[0, 0] == 0


def test_too_short_and_overlong_signs_are_rejected_until_gap():
    capture = SignCapture(min_frames=4, gap_frames=2, max_frames=6)
    capture.push(frame(), True, 0)
    assert capture.push(frame(0), False, .1) is None
    assert capture.push(frame(0), False, .2) is None
    assert "too short" in capture.status
    for i in range(12):
        assert capture.push(frame(), True, 1 + i * .1) is None
    assert capture.blocked and not capture.frames
    capture.push(frame(0), False, 3)
    assert capture.push(frame(0), False, 3.1) is None
    assert not capture.blocked


def test_dropout_augmentation_preserves_face_and_uses_missing_hand_values():
    from train import _augment_minibatch

    class ControlledRandom:
        def __init__(self):
            self.calls = iter([.9, .1])  # no time warp; yes missing-hand dropout
        def uniform(self, low, high, size):
            return np.ones(size)
        def normal(self, mean, std, size):
            return np.zeros(size)
        def random(self):
            return next(self.calls)
        def integers(self, low, high):
            return 4

    x = np.ones((1, 30, 1662), dtype=np.float32)
    metadata = {"normalization": "signer_zscore", "normalization_params": {
        "mean": [2.] * 1662, "std": [4.] * 1662}}
    augmented = _augment_minibatch(x, ControlledRandom(), metadata)
    np.testing.assert_array_equal(augmented[:, :, :1536], x[:, :, :1536])
    np.testing.assert_allclose(augmented[0, 4:6, 1536:], -.5)
    np.testing.assert_array_equal(x, 1.)


def test_invalid_package_disables_recognition_instead_of_using_fake_predictions(monkeypatch):
    from src.ui import app_window
    from src.utils.model_adapter import UnavailableModelAdapter
    def fail():
        raise ModelLoadError("mismatched preprocessing")
    monkeypatch.setattr(app_window, "ModelAdapter", fail)
    adapter, status = app_window.create_model_adapter()
    assert isinstance(adapter, UnavailableModelAdapter)
    assert "unavailable" in status
    with pytest.raises(ModelLoadError):
        adapter.predict_completed(np.zeros((30, 1662), dtype=np.float32))


def test_collector_saves_full_sign_including_frames_after_thirty(monkeypatch):
    from types import SimpleNamespace
    import collect_data
    class Camera:
        def read(self):
            return True, np.zeros((4, 4, 3), dtype=np.uint8)
    class Extractor:
        count = 0
        def extract(self, rgb):
            self.count += 1
            return frame(self.count), SimpleNamespace(
                left_hand_landmarks=object() if self.count <= 40 else None,
                right_hand_landmarks=None)
    monkeypatch.setattr(collect_data, "_draw_overlay", lambda rgb, results, **kw: rgb)
    monkeypatch.setattr(collect_data.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(collect_data.cv2, "waitKey", lambda *args: -1)
    sequence, hand_ratio, aborted = collect_data._record_single_clip(
        Camera(), Extractor(), class_id="hi", label_ms="Hai", saved_count=0,
        target_clips=1, countdown_sec=0, sequence_length=30, feature_dim=1662, window_name="test")
    assert not aborted and hand_ratio == 1.
    assert sequence.shape == (30, 1662)
    assert sequence[0, 0] == 1 and sequence[-1, 0] == 40


def test_collector_signer_names_roundtrip_into_grouped_splits():
    from pathlib import Path
    from collect_data import _validate_token
    from src.utils.dataset_loader import parse_clip_provenance
    signer = _validate_token("signer", "S-1")
    provenance = parse_clip_provenance(Path(f"self_{signer}_s01_001.npy"), "hi")
    assert provenance[2:] == ("self_recorded", signer, "s01")
    with pytest.raises(ValueError):
        _validate_token("signer", "S_1")


def test_anatomical_disambiguation_separates_apa_from_mohon_and_chin_signs_from_belajar():
    from src.utils.model_adapter import _refine_anatomical_probabilities

    id_to_idx = {"apa": 0, "mohon": 1, "mohon_2": 2, "baca": 3, "terima_kasih": 4, "belajar": 5}
    seq = np.zeros((30, 1662), dtype=np.float32)
    pose = seq[:, :132].reshape(30, 33, 4)
    face = seq[:, 132:1536].reshape(30, 468, 3)
    lh = seq[:, 1536:1599].reshape(30, 21, 3)
    rh = seq[:, 1599:1662].reshape(30, 21, 3)

    # Valid shoulders and face
    pose[:, 11] = [0.65, 0.55, 0.0, 0.95]
    pose[:, 12] = [0.35, 0.55, 0.0, 0.95]
    face[:, 10] = [0.50, 0.18, 0.0]   # forehead
    face[:, 1] = [0.50, 0.28, 0.0]    # nose
    face[:, 13] = [0.50, 0.34, 0.0]   # lips
    face[:, 152] = [0.50, 0.38, 0.0]  # chin

    # 1. Two-handed 'apa' with right 1-finger index point (joint 8 extended, 12/16/20 curled)
    lh[:, 0] = [0.60, 0.72, 0.0]
    lh[:, 9] = [0.60, 0.64, 0.0]
    rh[:, 0] = [0.40, 0.70, 0.0]
    rh[:, 9] = [0.45, 0.65, 0.0]      # palm length ~0.071
    rh[:, 8] = [0.55, 0.65, 0.0]      # index extended ~0.15 (>2.0x palm)
    rh[:, 12] = [0.44, 0.67, 0.0]     # middle curled
    rh[:, 16] = [0.43, 0.68, 0.0]     # ring curled
    rh[:, 20] = [0.42, 0.69, 0.0]     # pinky curled

    probs_mohon_top = np.array([0.12, 0.48, 0.15, 0.15, 0.05, 0.05], dtype=np.float32)
    refined = _refine_anatomical_probabilities(seq, probs_mohon_top, id_to_idx)
    assert int(np.argmax(refined)) == id_to_idx["apa"]

    # 2. One-handed chin/lips sign ('terima_kasih') should suppress 2-handed forehead 'belajar'
    lh[:] = 0.0
    rh[:, 0] = [0.48, 0.44, 0.0]
    rh[:, 4] = [0.50, 0.36, 0.0]
    rh[:, 8] = [0.50, 0.35, 0.0]
    probs_belajar_top = np.array([0.02, 0.02, 0.02, 0.02, 0.32, 0.60], dtype=np.float32)
    refined2 = _refine_anatomical_probabilities(seq, probs_belajar_top, id_to_idx)
    assert int(np.argmax(refined2)) == id_to_idx["terima_kasih"]


def _base_valid_seq() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    seq = np.zeros((30, 1662), dtype=np.float32)
    pose = seq[:, :132].reshape(30, 33, 4)
    face = seq[:, 132:1536].reshape(30, 468, 3)
    lh = seq[:, 1536:1599].reshape(30, 21, 3)
    rh = seq[:, 1599:1662].reshape(30, 21, 3)
    pose[:, 11] = [0.65, 0.55, 0.0, 0.95]
    pose[:, 12] = [0.35, 0.55, 0.0, 0.95]
    face[:, 10] = [0.50, 0.18, 0.0]   # forehead
    face[:, 70] = [0.44, 0.22, 0.0]   # right brow
    face[:, 300] = [0.56, 0.22, 0.0]  # left brow
    face[:, 234] = [0.42, 0.28, 0.0]  # right cheek/temple
    face[:, 454] = [0.58, 0.28, 0.0]  # left cheek/temple
    face[:, 1] = [0.50, 0.28, 0.0]    # nose
    face[:, 13] = [0.50, 0.34, 0.0]   # lips
    face[:, 152] = [0.50, 0.38, 0.0]  # chin
    return seq, pose, face, lh, rh


def test_panas_2_is_masked_out_and_never_predicted():
    from src.utils.model_adapter import _refine_anatomical_probabilities

    id_to_idx = {"panas": 0, "panas_2": 1, "hi": 2}
    probs = np.array([0.20, 0.70, 0.10], dtype=np.float32)
    refined = _refine_anatomical_probabilities(
        np.zeros((30, 1662), dtype=np.float32), probs, id_to_idx
    )
    assert refined[id_to_idx["panas_2"]] == pytest.approx(0.0)
    assert int(np.argmax(refined)) == id_to_idx["panas"]


def test_waalaikumussalam_w_handshape_at_forehead_beats_datuk_without_breaking_datuk():
    from src.utils.model_adapter import _refine_anatomical_probabilities

    id_to_idx = {"waalaikumussalam": 0, "datuk": 1, "pandai_2": 2, "assalamualaikum": 3}

    # 1. Right hand making "W" (index/middle/ring up, pinky curled, thumb tucked to pinky) at right temple
    seq, _pose, _face, _lh, rh = _base_valid_seq()
    rh[:, 0] = [0.38, 0.40, 0.0]    # wrist near upper cheek/temple
    rh[:, 9] = [0.38, 0.32, 0.0]    # palm length = 0.08
    rh[:, 5] = [0.40, 0.32, 0.0]
    rh[:, 17] = [0.35, 0.33, 0.0]
    rh[:, 6] = [0.40, 0.28, 0.0]
    rh[:, 8] = [0.40, 0.24, 0.0]    # index extended (2.0x palm)
    rh[:, 10] = [0.38, 0.27, 0.0]
    rh[:, 12] = [0.38, 0.23, 0.0]   # middle extended (2.1x palm)
    rh[:, 14] = [0.36, 0.28, 0.0]
    rh[:, 16] = [0.36, 0.25, 0.0]   # ring extended (1.9x palm)
    rh[:, 20] = [0.36, 0.34, 0.0]   # pinky curled (0.8x palm)
    rh[:, 4] = [0.36, 0.34, 0.0]    # thumb tucked onto pinky (0.8x palm)

    probs = np.array([0.01, 0.50, 0.40, 0.09], dtype=np.float32)
    refined = _refine_anatomical_probabilities(seq, probs, id_to_idx)
    assert int(np.argmax(refined)) == id_to_idx["waalaikumussalam"]
    assert float(refined[id_to_idx["waalaikumussalam"]]) >= 0.70

    # 2. Datuk has splayed thumb touching forehead (thumb NOT tucked to pinky) -> stays datuk
    rh[:, 4] = [0.49, 0.29, 0.0]    # thumb extended wide (~1.9x palm)
    refined_datuk = _refine_anatomical_probabilities(seq, probs, id_to_idx)
    assert int(np.argmax(refined_datuk)) == id_to_idx["datuk"]


def test_sejuk_two_closed_fists_shivering_at_shoulders_beats_confusers():
    from src.utils.model_adapter import _refine_anatomical_probabilities

    id_to_idx = {"sejuk": 0, "berlari": 1, "kereta": 2, "boleh": 3}
    seq, _pose, _face, lh, rh = _base_valid_seq()
    for t in range(30):
        shiver = 0.008 * ((-1) ** t)
        lh[t, 0] = [0.62 + shiver, 0.65, 0.0]
        lh[t, 9] = [0.62 + shiver, 0.57, 0.0]  # palm = 0.08
        for tip in (8, 12, 16, 20):
            lh[t, tip] = [0.62 + shiver, 0.59, 0.0]  # curled fist (0.75x palm)
        rh[t, 0] = [0.38 - shiver, 0.65, 0.0]
        rh[t, 9] = [0.38 - shiver, 0.57, 0.0]
        for tip in (8, 12, 16, 20):
            rh[t, tip] = [0.38 - shiver, 0.59, 0.0]  # curled fist (0.75x palm)

    probs = np.array([0.12, 0.52, 0.24, 0.12], dtype=np.float32)
    refined = _refine_anatomical_probabilities(seq, probs, id_to_idx)
    assert int(np.argmax(refined)) == id_to_idx["sejuk"]
    assert float(refined[id_to_idx["sejuk"]]) >= 0.70


def test_i_love_you_spiderman_pose_detection_and_rejection():
    from src.utils.model_adapter import _detect_i_love_you_confidence

    # 1. Valid Spiderman / ILY pose on right hand: thumb + index + pinky extended, middle + ring curled
    seq, _pose, _face, _lh, rh = _base_valid_seq()
    rh[:, 0] = [0.40, 0.65, 0.0]    # wrist
    rh[:, 9] = [0.40, 0.57, 0.0]    # palm = 0.08
    rh[:, 5] = [0.43, 0.58, 0.0]    # index MCP
    rh[:, 17] = [0.36, 0.59, 0.0]   # pinky MCP
    rh[:, 4] = [0.51, 0.56, 0.0]    # thumb extended wide outward
    rh[:, 6] = [0.43, 0.53, 0.0]
    rh[:, 8] = [0.43, 0.49, 0.0]    # index extended (2.0x palm)
    rh[:, 12] = [0.40, 0.59, 0.0]   # middle curled (0.75x palm)
    rh[:, 16] = [0.38, 0.60, 0.0]   # ring curled (0.65x palm)
    rh[:, 18] = [0.35, 0.54, 0.0]
    rh[:, 20] = [0.34, 0.50, 0.0]   # pinky extended (2.0x palm)

    conf = _detect_i_love_you_confidence(seq)
    assert conf >= 0.85

    # 2. Rock-on / horns pose (thumb tucked across palm toward pinky) must NOT trigger ILY
    seq_rock = seq.copy()
    rh_rock = seq_rock[:, 1599:1662].reshape(30, 21, 3)
    rh_rock[:, 4] = [0.38, 0.60, 0.0]
    assert _detect_i_love_you_confidence(seq_rock) == 0.0

    # 3. Open 5-finger palm must NOT trigger ILY
    seq_open = seq.copy()
    rh_open = seq_open[:, 1599:1662].reshape(30, 21, 3)
    rh_open[:, 12] = [0.40, 0.48, 0.0]
    rh_open[:, 16] = [0.38, 0.49, 0.0]
    assert _detect_i_love_you_confidence(seq_open) == 0.0

    # 4. Synthetic zero sequence must NOT trigger ILY
    assert _detect_i_love_you_confidence(np.zeros((30, 1662), dtype=np.float32)) == 0.0


def test_apa_index_point_on_open_palm_passes_confidence_threshold_without_breaking_bila():
    from src.utils.model_adapter import _refine_anatomical_probabilities

    id_to_idx = {"apa": 0, "baca": 1, "mohon": 2, "berlari": 3, "bila": 4}
    seq, _pose, _face, lh, rh = _base_valid_seq()
    # Left hand: open 4-finger flat palm
    lh[:, 0] = [0.62, 0.72, 0.0]
    lh[:, 9] = [0.56, 0.68, 0.0]    # palm ~0.072
    lh[:, 8] = [0.48, 0.64, 0.0]
    lh[:, 12] = [0.47, 0.67, 0.0]
    lh[:, 16] = [0.48, 0.70, 0.0]
    lh[:, 20] = [0.50, 0.72, 0.0]
    # Right hand: 1-finger index point touching left palm
    rh[:, 0] = [0.42, 0.70, 0.0]
    rh[:, 9] = [0.48, 0.68, 0.0]    # palm ~0.063
    rh[:, 8] = [0.55, 0.68, 0.0]    # index extended, near left palm (0.56, 0.68)
    rh[:, 12] = [0.46, 0.70, 0.0]
    rh[:, 16] = [0.45, 0.71, 0.0]
    rh[:, 20] = [0.44, 0.71, 0.0]

    probs = np.array([0.02, 0.44, 0.20, 0.24, 0.10], dtype=np.float32)
    refined = _refine_anatomical_probabilities(seq, probs, id_to_idx)
    assert int(np.argmax(refined)) == id_to_idx["apa"]
    assert float(refined[id_to_idx["apa"]]) >= 0.75

    # Both hands 1-finger index points ('bila' / When) must NOT be hijacked into 'apa'
    lh[:, 12] = [0.58, 0.71, 0.0]
    lh[:, 16] = [0.59, 0.72, 0.0]
    lh[:, 20] = [0.60, 0.72, 0.0]
    probs_bila = np.array([0.02, 0.05, 0.03, 0.05, 0.85], dtype=np.float32)
    refined_bila = _refine_anatomical_probabilities(seq, probs_bila, id_to_idx)
    assert int(np.argmax(refined_bila)) == id_to_idx["bila"]

    # Second hand dropped completely by MediaPipe during overlap (only Pose wrists 15 & 16 raised),
    # while right hand holds 1-finger index point in chest zone and raw model predicts 'mohon'
    seq_occ, pose_occ, _face_occ, lh_occ, rh_occ = _base_valid_seq()
    pose_occ[:, 15] = [0.60, 0.72, 0.0, 0.85]   # left wrist raised in chest zone
    pose_occ[:, 16] = [0.42, 0.70, 0.0, 0.85]   # right wrist raised in chest zone
    lh_occ[:] = 0.0                             # MediaPipe dropped overlapping left hand!
    rh_occ[:, 0] = [0.42, 0.70, 0.0]
    rh_occ[:, 9] = [0.48, 0.68, 0.0]
    rh_occ[:, 8] = [0.55, 0.68, 0.0]            # 1-finger index point
    rh_occ[:, 12] = [0.46, 0.70, 0.0]
    rh_occ[:, 16] = [0.45, 0.71, 0.0]
    rh_occ[:, 20] = [0.44, 0.71, 0.0]
    probs_req = np.array([0.01, 0.08, 0.76, 0.10, 0.05], dtype=np.float32)
    refined_occ = _refine_anatomical_probabilities(seq_occ, probs_req, id_to_idx)
    assert int(np.argmax(refined_occ)) == id_to_idx["apa"]
    assert float(refined_occ[id_to_idx["apa"]]) >= 0.75


def test_terima_kasih_flat_palm_from_chin_sweep_beats_makan_and_baik():
    from src.utils.model_adapter import _refine_anatomical_probabilities

    id_to_idx = {"terima_kasih": 0, "makan": 1, "baik_2": 2, "perempuan": 3}
    seq, _pose, _face, _lh, rh = _base_valid_seq()
    for t in range(30):
        # Start near chin (0.50, 0.38) then sweep smoothly downward/forward to chest (0.50, 0.68)
        frac = max(0.0, (t - 8) / 21.0)
        wy = 0.50 + 0.24 * frac
        rh[t, 0] = [0.49, wy, 0.0]
        rh[t, 9] = [0.50, wy - 0.07, 0.0]   # palm = 0.07
        rh[t, 8] = [0.49, wy - 0.14, 0.0]   # 2.0x palm (at t=0..8 -> y=0.36, touching chin!)
        rh[t, 12] = [0.50, wy - 0.15, 0.0]
        rh[t, 16] = [0.51, wy - 0.14, 0.0]
        rh[t, 20] = [0.52, wy - 0.12, 0.0]

    probs = np.array([0.12, 0.45, 0.33, 0.10], dtype=np.float32)
    refined = _refine_anatomical_probabilities(seq, probs, id_to_idx)
    assert int(np.argmax(refined)) == id_to_idx["terima_kasih"]
    assert float(refined[id_to_idx["terima_kasih"]]) >= 0.75

    # Fist at chin ('perempuan') must NOT trigger 'terima_kasih'
    rh[:, 8] = rh[:, 9] + [0.0, 0.02, 0.0]
    rh[:, 12] = rh[:, 9] + [0.0, 0.02, 0.0]
    rh[:, 16] = rh[:, 9] + [0.0, 0.02, 0.0]
    rh[:, 20] = rh[:, 9] + [0.0, 0.02, 0.0]
    probs_p = np.array([0.05, 0.05, 0.05, 0.85], dtype=np.float32)
    refined_p = _refine_anatomical_probabilities(seq, probs_p, id_to_idx)
    assert int(np.argmax(refined_p)) == id_to_idx["perempuan"]
