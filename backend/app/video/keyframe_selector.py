from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from app.geometry.transforms import compute_inference_size
from app.video.decoder import PyAVVideoDecoder
from app.video.models import (
    KeyframeCandidate,
    KeyframeSelectionConfig,
    KeyframeSelectionResult,
    VideoMetadata,
)


@dataclass(frozen=True)
class _SampleMetrics:
    frame_index: int
    timestamp_sec: float
    sharpness: float
    motion_score: float
    visual_change: float
    cum_motion: float
    hist: np.ndarray
    thumb: np.ndarray


def _compute_hs_hist(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    total = float(hist.sum())
    if total > 0:
        hist = hist / total
    return hist.reshape(-1).astype(np.float32)


def _pair_similarity_raw(
    hist_a: np.ndarray,
    thumb_a: np.ndarray,
    hist_b: np.ndarray,
    thumb_b: np.ndarray,
) -> float:
    hist_sim = 1.0 - 0.5 * float(np.sum(np.abs(hist_a - hist_b)))
    thumb_diff = (
        np.mean(np.abs(thumb_a.astype(np.float32) - thumb_b.astype(np.float32)))
        / 255.0
    )
    thumb_sim = 1.0 - float(thumb_diff)
    return 0.5 * hist_sim + 0.5 * thumb_sim


def _pair_similarity(a: _SampleMetrics, b: _SampleMetrics) -> float:
    return _pair_similarity_raw(a.hist, a.thumb, b.hist, b.thumb)


def _estimate_flow_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
) -> float:
    corners = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=80,
        qualityLevel=0.02,
        minDistance=8,
        blockSize=7,
    )
    if corners is None or len(corners) == 0:
        return 0.0

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        corners,
        None,
        winSize=(15, 15),
        maxLevel=2,
    )
    if next_pts is None or status is None:
        return 0.0

    valid = status.reshape(-1) == 1
    if not np.any(valid):
        return 0.0

    displacements = np.linalg.norm(
        next_pts.reshape(-1, 2)[valid] - corners.reshape(-1, 2)[valid],
        axis=1,
    )
    diag = math.hypot(prev_gray.shape[1], prev_gray.shape[0])
    if diag <= 0:
        return 0.0
    return float(np.median(displacements) / diag)


class AdaptiveKeyframeSelector:
    def select(
        self,
        video_path: Path,
        metadata: VideoMetadata,
        decoder: PyAVVideoDecoder,
        config: KeyframeSelectionConfig | None = None,
    ) -> KeyframeSelectionResult:
        cfg = config or KeyframeSelectionConfig()
        if metadata.frame_count == 0:
            return KeyframeSelectionResult(
                selected=(),
                is_static_scene=True,
                analyzed_frame_count=0,
            )

        target_w, target_h = compute_inference_size(
            metadata.width,
            metadata.height,
            cfg.analysis_max_width,
        )

        if metadata.frame_count <= 240:
            sample_indices: set[int] | None = None
        else:
            sample_count = min(
                metadata.frame_count,
                max(240, cfg.target_count * 4),
                max(2000, cfg.target_count),
            )
            raw = np.linspace(0, metadata.frame_count - 1, sample_count)
            sample_indices = {int(round(v)) for v in raw}
            sample_indices.add(0)
            sample_indices.add(metadata.frame_count - 1)

        samples: list[_SampleMetrics] = []
        prev_gray: np.ndarray | None = None
        prev_sample: _SampleMetrics | None = None
        cum_motion = 0.0

        for idx, rgb in decoder.iter_decoded_frames(
            video_path,
            metadata,
            target_size=(target_w, target_h),
            indices=sample_indices,
        ):
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            hist = _compute_hs_hist(rgb)
            thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)

            if prev_gray is not None and prev_sample is not None:
                motion_score = _estimate_flow_motion(prev_gray, gray)
                visual_change = 1.0 - _pair_similarity_raw(
                    hist, thumb, prev_sample.hist, prev_sample.thumb
                )
            else:
                motion_score = 0.0
                visual_change = 0.0

            cum_motion += motion_score
            sample = _SampleMetrics(
                frame_index=idx,
                timestamp_sec=metadata.frames[idx].timestamp_sec,
                sharpness=sharpness,
                motion_score=motion_score,
                visual_change=visual_change,
                cum_motion=cum_motion,
                hist=hist,
                thumb=thumb,
            )
            samples.append(sample)
            prev_gray = gray
            prev_sample = sample

        if not samples:
            return KeyframeSelectionResult(
                selected=(),
                is_static_scene=True,
                analyzed_frame_count=0,
            )

        if len(samples) == 1:
            s = samples[0]
            return KeyframeSelectionResult(
                selected=(
                    KeyframeCandidate(
                        frame_index=s.frame_index,
                        timestamp_sec=s.timestamp_sec,
                        sharpness=round(s.sharpness, 2),
                        motion_score=0.0,
                        visual_change=0.0,
                        score=1.0,
                        reason="anchor_start",
                    ),
                ),
                is_static_scene=True,
                analyzed_frame_count=1,
            )

        total_motion = samples[-1].cum_motion
        max_thumb_diff = max(
            float(
                np.mean(
                    np.abs(
                        s.thumb.astype(np.float32) - samples[0].thumb.astype(np.float32)
                    )
                )
            )
            / 255.0
            for s in samples[1:]
        )
        is_static_scene = total_motion < 0.015 and max_thumb_diff < 0.04

        target_budget = min(
            len(samples),
            max(cfg.min_count, min(cfg.target_count, cfg.max_count)),
        )
        if is_static_scene:
            return self._select_static(samples, cfg, target_budget)

        return self._select_dynamic(samples, metadata, cfg, target_budget)

    def _select_static(
        self,
        samples: list[_SampleMetrics],
        cfg: KeyframeSelectionConfig,
        target_budget: int,
    ) -> KeyframeSelectionResult:
        keep_count = min(len(samples), max(1, min(cfg.min_count, target_budget)))
        if keep_count == 1:
            chosen = [(samples[0], "static_anchor", 1.0)]
        else:
            mid = len(samples) // 2
            first_half_best = max(samples[:mid], key=lambda s: s.sharpness)
            second_half_best = max(samples[mid:], key=lambda s: s.sharpness)
            chosen = [
                (first_half_best, "static_anchor", 1.0),
                (second_half_best, "static_anchor", 1.0),
            ]
        return KeyframeSelectionResult(
            selected=tuple(
                KeyframeCandidate(
                    frame_index=s.frame_index,
                    timestamp_sec=s.timestamp_sec,
                    sharpness=round(s.sharpness, 2),
                    motion_score=round(s.motion_score, 4),
                    visual_change=round(s.visual_change, 4),
                    score=score,
                    reason=reason,
                )
                for s, reason, score in chosen
            ),
            is_static_scene=True,
            analyzed_frame_count=len(samples),
        )

    def _select_dynamic(
        self,
        samples: list[_SampleMetrics],
        metadata: VideoMetadata,
        cfg: KeyframeSelectionConfig,
        target_budget: int,
    ) -> KeyframeSelectionResult:
        sharp_ref = float(
            np.percentile([s.sharpness for s in samples], 95)
        )
        sharp_denom = max(sharp_ref, 1e-6)
        duration = max(
            metadata.duration_sec,
            samples[-1].timestamp_sec - samples[0].timestamp_sec,
            1e-6,
        )
        motion_span = max(samples[-1].cum_motion, 1e-6)
        effective_min_gap = min(
            cfg.min_temporal_gap_sec,
            duration / max(target_budget * 1.5, 1.0),
        )

        selected_map: dict[int, tuple[float, str]] = {}

        edge_window = max(1, int(round(0.10 * len(samples))))
        start_idx = max(
            range(edge_window),
            key=lambda i: (samples[i].sharpness / sharp_denom)
            - 0.1 * (i / max(1, edge_window)),
        )
        selected_map[start_idx] = (1.0, "anchor_start")

        tail_start = max(len(selected_map), len(samples) - edge_window)
        end_idx = max(
            range(tail_start, len(samples)),
            key=lambda i: (samples[i].sharpness / sharp_denom)
            + 0.1 * ((i - tail_start) / max(1, len(samples) - tail_start)),
        )
        if end_idx not in selected_map and (
            samples[end_idx].timestamp_sec - samples[next(iter(selected_map))].timestamp_sec
            >= effective_min_gap
        ):
            selected_map[end_idx] = (0.95, "anchor_end")

        for i in range(1, len(samples)):
            if len(selected_map) >= target_budget:
                break
            if samples[i].visual_change < cfg.cut_threshold:
                continue
            if any(
                abs(samples[i].timestamp_sec - samples[s].timestamp_sec) < effective_min_gap
                for s in selected_map
            ):
                continue
            selected_map[i] = (
                round(min(1.0, 0.7 + 0.3 * (samples[i].sharpness / sharp_denom)), 4),
                "scene_cut",
            )

        while len(selected_map) < target_budget:
            best_idx: int | None = None
            best_score = -1.0
            best_reason = "motion_diversity"
            need_min = len(selected_map) < cfg.min_count

            for i, cand in enumerate(samples):
                if i in selected_map:
                    continue
                min_dt = min(
                    abs(cand.timestamp_sec - samples[s].timestamp_sec)
                    for s in selected_map
                )
                if min_dt < effective_min_gap and not need_min:
                    continue

                max_sim = max(_pair_similarity(cand, samples[s]) for s in selected_map)
                if max_sim >= cfg.similarity_threshold and not need_min:
                    continue

                min_dm = min(
                    abs(cand.cum_motion - samples[s].cum_motion)
                    for s in selected_map
                )
                motion_term = min(1.0, (min_dm * target_budget) / motion_span)
                time_term = min(1.0, (min_dt * target_budget) / duration)
                sharp_term = min(1.0, cand.sharpness / sharp_denom)
                novelty_term = max(0.0, 1.0 - max_sim)

                score = (
                    0.40 * motion_term
                    + 0.25 * time_term
                    + 0.20 * sharp_term
                    + 0.15 * novelty_term
                )
                if max_sim >= cfg.similarity_threshold:
                    score *= 0.2

                if score > best_score:
                    best_score = score
                    best_idx = i
                    best_reason = (
                        "motion_diversity"
                        if motion_term >= time_term
                        else "sharp_coverage"
                    )

            if best_idx is None:
                break
            if best_score < 0.08 and not need_min:
                break
            selected_map[best_idx] = (round(best_score, 4), best_reason)

        ordered = sorted(selected_map.items(), key=lambda item: samples[item[0]].frame_index)
        candidates = tuple(
            KeyframeCandidate(
                frame_index=samples[idx].frame_index,
                timestamp_sec=samples[idx].timestamp_sec,
                sharpness=round(samples[idx].sharpness, 2),
                motion_score=round(samples[idx].motion_score, 4),
                visual_change=round(samples[idx].visual_change, 4),
                score=score,
                reason=reason,
            )
            for idx, (score, reason) in ordered
        )
        return KeyframeSelectionResult(
            selected=candidates,
            is_static_scene=False,
            analyzed_frame_count=len(samples),
        )
