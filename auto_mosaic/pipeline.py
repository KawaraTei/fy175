from __future__ import annotations

import shutil
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from auto_mosaic.detector import YoloOnnxDetector
from auto_mosaic.domain import Detection, ImageMode, ProcessingResult, ProcessingSettings
from auto_mosaic.image_ops import (
    apply_effect,
    load_image_bgr,
    save_image_bgr,
)
from auto_mosaic.model_catalog import (
    SAM_DECODER_FILENAME,
    SAM_ENCODER_FILENAME,
    detector_for,
)
from auto_mosaic.segmenter import Sam2OnnxSegmenter
from auto_mosaic.sidecar import load_sidecar
from auto_mosaic.mask_selection import (
    INNER_RETRY_FILL, INNER_RETRY_SCALE, alternative_prompt_points, centered_inner_box,
    choose_detection_mask, detection_box_fill, rank_alternative_masks, select_detection_mask,
    select_vagina_inner_range, vagina_mask_needs_inner_range,
)


BELOW_THRESHOLD_PREVIEW_LIMIT = 5


class MosaicPipeline:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._detectors: dict[ImageMode, YoloOnnxDetector] = {}
        self._segmenter: Sam2OnnxSegmenter | None = None
        self._lock = Lock()

    def restore(self, path: Path, settings: ProcessingSettings | None = None, *, sidecar_file: Path | None = None
                ) -> tuple[ProcessingResult, ProcessingSettings] | None:
        saved = load_sidecar(path, sidecar_file=sidecar_file)
        if saved is None:
            return None
        mask, saved_settings, detections, owned = saved
        result = self.process_with_mask(path, mask, settings or saved_settings,
                                        detections, detection_masks=owned)
        result.restored_from_sidecar = True
        return result, saved_settings

    def prepare(self, path: Path, settings: ProcessingSettings) -> ProcessingResult:
        restored = self.restore(path, settings)
        return restored[0] if restored is not None else self.analyze(path, settings)

    def analyze(self, path: Path, settings: ProcessingSettings) -> ProcessingResult:
        return self.analyze_image(load_image_bgr(path), settings, source_path=path)

    def analyze_image(
        self, image: np.ndarray, settings: ProcessingSettings, *, source_path: Path
    ) -> ProcessingResult:
        """Analyze an already composed image using the same detection/mask pipeline."""
        with self._lock:
            detector = self._get_detector(settings.mode)
            detection_candidates = detector.detect(
                image,
                settings.targets,
                settings.confidence_threshold,
                settings.iou_threshold,
                BELOW_THRESHOLD_PREVIEW_LIMIT,
            )
            detections = [
                detection
                for detection in detection_candidates
                if detection.confidence >= settings.confidence_threshold
            ]
            below_threshold_detections = [
                detection
                for detection in detection_candidates
                if detection.confidence < settings.confidence_threshold
            ][:BELOW_THRESHOLD_PREVIEW_LIMIT]
            combined_mask = np.zeros(image.shape[:2], dtype=bool)
            detection_masks = []
            fallback_count = 0
            if detections:
                segmenter = self._get_segmenter()
                embedding = segmenter.encode(image)
                for detection in detections:
                    candidate, fallback = self._mask_for_detection(
                        segmenter, embedding, image.shape[:2], detection, settings,
                    )
                    fallback_count += int(fallback)
                    combined_mask |= candidate
                    detection_masks.append(candidate)

            effected = apply_effect(
                image, combined_mask, settings.effect, settings.effect_size
            )
            return ProcessingResult(
                source_path=source_path,
                image_bgr=effected,
                mask=combined_mask,
                detections=detections,
                below_threshold_detections=below_threshold_detections,
                used_box_fallbacks=fallback_count,
                detection_masks=detection_masks,
            )

    def select_mask_region(
        self,
        image: np.ndarray,
        point: tuple[int, int],
        mask_threshold: float,
        embedding: tuple[list[np.ndarray], tuple[int, int]] | None = None,
    ) -> tuple[np.ndarray, tuple[list[np.ndarray], tuple[int, int]]]:
        """Select only the component containing the seed, without a box fallback."""
        x, y = point
        height, width = image.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("画像の範囲内をクリックしてください。")
        with self._lock:
            segmenter = self._get_segmenter()
            if embedding is None:
                embedding = segmenter.encode(image)
            candidates = segmenter.mask_candidates_from_point(
                embedding, point, mask_threshold
            )
            containing = [(mask, score) for mask, score in candidates if mask[y, x]]
            if not containing:
                return np.zeros((height, width), dtype=bool), embedding
            mask = max(containing, key=lambda item: item[1])[0]
            _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
            return labels == labels[y, x], embedding

    def detection_mask_alternatives(self, image, box, original, settings, embedding=None):
        """On-demand alternatives; keep normal automatic detection unchanged."""
        with self._lock:
            segmenter = self._get_segmenter()
            if embedding is None:
                embedding = segmenter.encode(image)
            candidates = segmenter.mask_candidates_from_box_points(
                embedding, box, settings.mask_threshold,
            )
            points, negative = alternative_prompt_points(original, box)
            for point in points:
                candidates.extend(segmenter.mask_candidates_from_box_points(
                    embedding, box, settings.mask_threshold, point, negative,
                ))
            return rank_alternative_masks(
                candidates, original, box, settings.mask_expansion, settings.mask_smoothing,
            ), embedding

    def detection_inner_range(self, image, box, settings, embedding=None):
        """Wide box mask and a nested inner range for one detection."""
        with self._lock:
            segmenter = self._get_segmenter()
            if embedding is None:
                embedding = segmenter.encode(image)
            candidates = segmenter.mask_candidates_from_box(
                embedding, box, settings.mask_threshold,
            )
            wide, fallback = select_detection_mask(
                candidates, image.shape[:2], box, settings.mask_expansion, settings.mask_smoothing,
            )
            base, _ = select_detection_mask(candidates, image.shape[:2], box, 0, 0)
            current = wide if fallback else base
            inner_candidates = segmenter.mask_candidates_from_box(
                embedding, centered_inner_box(box), settings.mask_threshold,
            )
            retry = None
            preview = select_vagina_inner_range(
                inner_candidates, None, current, box, settings.mask_expansion, settings.mask_smoothing,
            )
            if preview is not None and detection_box_fill(preview, box) >= INNER_RETRY_FILL:
                retry = segmenter.mask_candidates_from_box(
                    embedding, centered_inner_box(box, INNER_RETRY_SCALE), settings.mask_threshold,
                )
            inner = select_vagina_inner_range(
                inner_candidates, retry, current, box, settings.mask_expansion, settings.mask_smoothing,
            )
            return wide, inner, embedding

    def _mask_for_detection(self, segmenter, embedding, shape, detection, settings):
        candidates = segmenter.mask_candidates_from_box(
            embedding, detection.box, settings.mask_threshold,
        )
        inner_candidates = None
        if detection.class_name == "vagina":
            preview, fallback = select_detection_mask(
                candidates, shape, detection.box, 0, 0,
            )
            if vagina_mask_needs_inner_range(preview, detection.box, fallback):
                inner_candidates = self._inner_candidates(
                    segmenter, embedding, detection.box, preview, settings,
                )
        return choose_detection_mask(
            candidates, shape, detection.box, settings.mask_expansion, settings.mask_smoothing,
            detection.class_name, inner_candidates,
        )

    def _inner_candidates(self, segmenter, embedding, box, current, settings):
        primary = segmenter.mask_candidates_from_box(
            embedding, centered_inner_box(box), settings.mask_threshold,
        )
        preview = select_vagina_inner_range(
            primary, None, current, box, settings.mask_expansion, settings.mask_smoothing,
        )
        if preview is None or detection_box_fill(preview, box) < INNER_RETRY_FILL:
            return primary
        retry = segmenter.mask_candidates_from_box(
            embedding, centered_inner_box(box, INNER_RETRY_SCALE), settings.mask_threshold,
        )
        return primary, retry

    def save(
        self,
        result: ProcessingResult,
        output_dir: Path,
        filename_suffix: str = "_mosaic",
        *,
        output_path: Path | None = None,
    ) -> Path:
        if output_path is not None:
            if output_path.exists():
                raise FileExistsError(f"保存先が既に存在します: {output_path}")
            save_image_bgr(output_path, result.image_bgr, source_path=result.source_path)
            return output_path
        extension = result.source_path.suffix.lower()
        if extension not in {".png", ".jpg", ".jpeg"}:
            extension = ".png"
        output_stem = f"{result.source_path.stem}{filename_suffix}"
        output_path = output_dir / f"{output_stem}{extension}"
        sequence = 2
        while output_path.exists():
            output_path = output_dir / f"{output_stem}_{sequence}{extension}"
            sequence += 1
        save_image_bgr(output_path, result.image_bgr, source_path=result.source_path)
        return output_path

    @staticmethod
    def copy_original(source_path: Path, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / source_path.name
        sequence = 2
        while output_path.exists():
            output_path = output_dir / f"{source_path.stem}_{sequence}{source_path.suffix}"
            sequence += 1
        shutil.copy2(source_path, output_path)
        return output_path

    def process_with_mask(
        self,
        path: Path,
        mask: np.ndarray,
        settings: ProcessingSettings,
        detections: list[Detection],
        used_box_fallbacks: int = 0,
        below_threshold_detections: list[Detection] | None = None,
        detection_masks: list[np.ndarray] | None = None,
    ) -> ProcessingResult:
        image = load_image_bgr(path)
        if mask.shape != image.shape[:2]:
            raise ValueError("編集中のマスクサイズが画像と一致しません。")
        edited_mask = mask.astype(bool, copy=True)
        return ProcessingResult(
            source_path=path,
            image_bgr=apply_effect(
                image, edited_mask, settings.effect, settings.effect_size
            ),
            mask=edited_mask,
            detections=list(detections),
            below_threshold_detections=list(below_threshold_detections or []),
            used_box_fallbacks=used_box_fallbacks,
            detection_masks=[item & edited_mask for item in (detection_masks or [])],
        )

    def _get_detector(self, mode: ImageMode) -> YoloOnnxDetector:
        if mode not in self._detectors:
            spec = detector_for(mode)
            path = self.model_dir / spec.filename
            if not path.exists():
                raise FileNotFoundError(f"検出モデルがありません: {path}")
            self._detectors[mode] = YoloOnnxDetector(path, spec)
        return self._detectors[mode]

    def _get_segmenter(self) -> Sam2OnnxSegmenter:
        if self._segmenter is None:
            encoder = self.model_dir / SAM_ENCODER_FILENAME
            decoder = self.model_dir / SAM_DECODER_FILENAME
            if not encoder.exists() or not decoder.exists():
                raise FileNotFoundError(
                    "SAM2モデルがありません。scripts/download_models.pyを実行してください。"
                )
            self._segmenter = Sam2OnnxSegmenter(encoder, decoder)
        return self._segmenter
