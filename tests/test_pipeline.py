from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from auto_mosaic.domain import (
    Detection,
    EffectType,
    ImageMode,
    ProcessingResult,
    ProcessingSettings,
)
from auto_mosaic.image_ops import load_image_bgr
from auto_mosaic.pipeline import MosaicPipeline


def _result(source: Path) -> ProcessingResult:
    return ProcessingResult(
        source_path=source,
        image_bgr=np.zeros((4, 4, 3), dtype=np.uint8),
        mask=np.zeros((4, 4), dtype=bool),
    )


def test_point_region_keeps_seed_component_and_reuses_embedding() -> None:
    from unittest.mock import Mock

    pipeline = MosaicPipeline(Path("models"))
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    mask = np.zeros((20, 30), dtype=bool)
    mask[2:6, 3:8] = True
    mask[12:18, 20:28] = True
    unrelated = np.zeros_like(mask)
    unrelated[12:18, 20:28] = True
    segmenter = Mock()
    embedding = ([], image.shape[:2])
    segmenter.encode.return_value = embedding
    segmenter.mask_candidates_from_point.return_value = [(unrelated, 0.99), (mask, 0.8)]
    pipeline._segmenter = segmenter
    region, encoded = pipeline.select_mask_region(image, (4, 3), 1.5)
    assert encoded is embedding
    assert region.sum() == 20
    assert region[3, 4] and not region[14, 22]
    segmenter.mask_candidates_from_point.assert_called_with(embedding, (4, 3), 1.5)
    empty, _ = pipeline.select_mask_region(image, (0, 0), -1.5, encoded)
    assert not empty.any()
    segmenter.encode.assert_called_once()


def test_save_uses_custom_suffix() -> None:
    with TemporaryDirectory() as temporary:
        output_dir = Path(temporary)
        pipeline = MosaicPipeline(Path("models"))
        source = output_dir / "sample.png"
        Image.new("RGB", (4, 4)).save(source)
        saved = pipeline.save(_result(source), output_dir, "_hidden")
        assert saved.name == "sample_hidden.png"
        assert saved.exists()


def test_save_allows_empty_suffix_without_overwrite() -> None:
    with TemporaryDirectory() as temporary:
        output_dir = Path(temporary)
        source = output_dir / "sample.png"
        Image.new("RGB", (4, 4)).save(source)
        original = source.read_bytes()
        pipeline = MosaicPipeline(Path("models"))
        saved = pipeline.save(_result(source), output_dir, "")
        assert saved.name == "sample_2.png"
        assert source.read_bytes() == original


def test_process_with_mask_uses_edited_mask_without_detection() -> None:
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "source.png"
        pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        Image.fromarray(pixels, "RGB").save(source)
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        detection = Detection("penis", 0.9, (8, 8, 24, 24))
        pipeline = MosaicPipeline(Path("models"))
        result = pipeline.process_with_mask(
            source,
            mask,
            ProcessingSettings(
                mode=ImageMode.ILLUSTRATION,
                targets=frozenset({"penis"}),
                confidence_threshold=0.25,
                effect=EffectType.MOSAIC,
                effect_size=8,
            ),
            [detection],
        )
        original = load_image_bgr(source)
        assert np.array_equal(result.mask, mask)
        assert result.mask is not mask
        assert result.detections == [detection]
        assert np.array_equal(result.image_bgr[~mask], original[~mask])
        assert np.any(result.image_bgr[mask] != original[mask])


class _FakeDetector:
    def detect(self, *_args):
        return [
            Detection("penis", 0.9, (20, 20, 40, 40)),
            Detection("penis", 0.2, (2, 2, 12, 12)),
        ]


class _FakeSegmenter:
    def __init__(self, candidates):
        self.candidates = candidates

    def encode(self, _image):
        return object()

    def mask_candidates_from_box(self, _embedding, _box, mask_threshold):
        self.mask_threshold = mask_threshold
        return self.candidates


def _analyze_with_candidates(candidates, mask_threshold=0.0):
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "source.png"
        Image.new("RGB", (64, 64), (120, 100, 80)).save(source)
        pipeline = MosaicPipeline(Path("models"))
        pipeline._get_detector = lambda _mode: _FakeDetector()  # type: ignore[method-assign]
        segmenter = _FakeSegmenter(candidates)
        pipeline._get_segmenter = lambda: segmenter  # type: ignore[method-assign]
        result = pipeline.analyze(
            source,
            ProcessingSettings(
                mode=ImageMode.PHOTO,
                targets=frozenset({"penis"}),
                confidence_threshold=0.25,
                mask_expansion=0,
                mask_threshold=mask_threshold,
            ),
        )
        assert segmenter.mask_threshold == mask_threshold
        return result


def test_analyze_prefers_centered_mask_over_higher_scored_unrelated_mask() -> None:
    unrelated = np.zeros((64, 64), dtype=bool)
    unrelated[21:27, 21:27] = True
    centered = np.zeros((64, 64), dtype=bool)
    centered[28:34, 28:34] = True
    result = _analyze_with_candidates([(unrelated, 0.99), (centered, 0.5)], 1.5)
    assert result.mask[30, 30]
    assert not result.mask[23, 23]
    assert result.used_box_fallbacks == 0
    assert result.detections == [Detection("penis", 0.9, (20, 20, 40, 40))]
    assert result.below_threshold_detections == [
        Detection("penis", 0.2, (2, 2, 12, 12))
    ]


def test_analyze_falls_back_to_detection_box_when_no_mask_is_centered() -> None:
    unrelated = np.zeros((64, 64), dtype=bool)
    unrelated[21:27, 21:27] = True
    result = _analyze_with_candidates([(unrelated, 0.99)])
    assert result.mask[30, 30]
    assert result.mask[23, 23]
    assert not result.mask[19, 19]
    assert result.used_box_fallbacks == 1


def _analyze_class(class_name, candidates_for_box, box=(16, 16, 48, 48)):
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "source.png"
        Image.new("RGB", (64, 64), (120, 100, 80)).save(source)
        pipeline = MosaicPipeline(Path("models"))

        class Detector:
            def detect(self, *_args):
                return [Detection(class_name, 0.9, box)]

        class Segmenter:
            def encode(self, _image):
                return object()

            def mask_candidates_from_box(self, _embedding, prompt_box, _threshold):
                return candidates_for_box(prompt_box)

        pipeline._get_detector = lambda _mode: Detector()  # type: ignore[method-assign]
        pipeline._get_segmenter = lambda: Segmenter()  # type: ignore[method-assign]
        return pipeline.analyze(
            source,
            ProcessingSettings(
                mode=ImageMode.ILLUSTRATION,
                targets=frozenset({class_name}),
                confidence_threshold=0.25,
                mask_expansion=0,
            ),
        )


def test_analyze_tightens_wide_vagina_mask_with_nested_inner_range() -> None:
    from auto_mosaic.mask_selection import centered_inner_box

    wide = np.zeros((64, 64), dtype=bool)
    wide[16:48, 16:48] = True
    inner = np.zeros((64, 64), dtype=bool)
    inner[24:40, 28:36] = True
    spur = inner.copy()
    spur[30:34, 20:28] = True
    box = (16, 16, 48, 48)
    inner_box = centered_inner_box(box)

    def candidates(prompt_box):
        if prompt_box == box:
            return [(wide, 0.95)]
        assert prompt_box == inner_box
        return [(spur, 0.92), (inner, 0.80)]

    result = _analyze_class("vagina", candidates, box)
    assert result.mask[30, 32]
    assert not result.mask[20, 20]
    assert not result.mask[32, 22]
    assert result.used_box_fallbacks == 0


def test_analyze_keeps_already_tight_vagina_mask() -> None:
    tight = np.zeros((64, 64), dtype=bool)
    tight[26:38, 30:34] = True
    box = (16, 16, 48, 48)

    def candidates(_prompt_box):
        return [(tight, 0.9)]

    result = _analyze_class("vagina", candidates, box)
    np.testing.assert_array_equal(result.mask, tight)


def test_analyze_does_not_tighten_penis_mask() -> None:
    wide = np.zeros((64, 64), dtype=bool)
    wide[16:48, 16:48] = True
    inner = np.zeros((64, 64), dtype=bool)
    inner[24:40, 28:36] = True
    box = (16, 16, 48, 48)

    def candidates(prompt_box):
        return [(wide, 0.95)] if prompt_box == box else [(inner, 0.9)]

    result = _analyze_class("penis", candidates, box)
    np.testing.assert_array_equal(result.mask, wide)
