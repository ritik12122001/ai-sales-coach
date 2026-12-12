"""Lightweight acoustic + conversational speaker attribution for 2-party field calls."""

from __future__ import annotations

import re
import numpy as np

from ..schemas import TranscriptSegment


REP_OPENING_CUES = re.compile(
    r"\b(good morning|good afternoon|namaste|checking in|visiting|from cipla|our team|how is|how has|"
    r"which competing|how is your|how is stock|are doctors|are you comfortable|we are running|"
    r"we also have|shall we book|any objections|i will talk|noted on)\b",
    re.I,
)
RETAILER_CUES = re.compile(
    r"\b(business is|overall billing|sales are|footfall is|demand is|running low|out of stock|"
    r"remaining|left on|my main objection|nobody has|yes,? doctors|yes,? please|no objections|"
    r"delivery has been|margins are|pricing and margins|currently|please book|please send|khatam|bachi|"
    r"are pushing|is offering|still prefers?|slow moving)\b",
    re.I,
)


class AcousticSpeakerAttributor:
    """Assigns 'Sales Rep' vs 'Retailer' using f0/spectral clustering + turn-pause continuity."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def _extract_feature_vector(self, samples: np.ndarray, start_s: float, end_s: float) -> np.ndarray | None:
        s_idx = max(0, int(start_s * self.sample_rate))
        e_idx = min(len(samples), int(end_s * self.sample_rate))
        seg = samples[s_idx:e_idx]
        if len(seg) < int(0.8 * self.sample_rate):
            return None

        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        seg = seg / rms

        # Fundamental pitch (f0) distribution across voiced frames
        f0_vals = []
        win = int(0.03 * self.sample_rate)
        step = int(0.015 * self.sample_rate)
        min_lag = int(self.sample_rate / 320)
        max_lag = int(self.sample_rate / 75)
        for i in range(0, max(1, len(seg) - win), step):
            frame = seg[i : i + win]
            if np.sqrt(np.mean(frame ** 2)) < 0.35:
                continue
            frame = frame - np.mean(frame)
            ac = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
            if ac[0] <= 1e-6:
                continue
            ac = ac / ac[0]
            peak_lag = int(np.argmax(ac[min_lag:max_lag]) + min_lag)
            if ac[peak_lag] > 0.38:
                f0_vals.append(self.sample_rate / float(peak_lag))
        med_f0 = float(np.median(f0_vals)) if f0_vals else 155.0
        q25_f0 = float(np.percentile(f0_vals, 25)) if f0_vals else 140.0

        # Spectral centroid & low-vs-high spectral tilt
        n_fft = 512
        hop = 256
        mags = []
        for i in range(0, max(1, len(seg) - n_fft), hop):
            w = seg[i : i + n_fft] * np.hanning(n_fft)
            mags.append(np.abs(np.fft.rfft(w)) + 1e-6)
        if not mags:
            return None
        spec = np.mean(np.stack(mags), axis=0)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate)
        centroid = float(np.sum(freqs * spec) / np.sum(spec))

        low_e = float(np.log10(np.mean(spec[(freqs >= 90) & (freqs < 450)]) + 1e-6))
        mid_e = float(np.log10(np.mean(spec[(freqs >= 450) & (freqs < 2000)]) + 1e-6))
        high_e = float(np.log10(np.mean(spec[(freqs >= 2000) & (freqs < 5500)]) + 1e-6))

        # Emphasize f0 (weighted x1.6) so voice pitch dominates over channel noise
        return np.array(
            [1.6 * (med_f0 / 180.0), 1.2 * (q25_f0 / 160.0), centroid / 2500.0, low_e - high_e, mid_e],
            dtype=np.float32,
        )

    def attribute(self, samples: np.ndarray, segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
        if not segments:
            return segments

        feats: list[tuple[int, np.ndarray]] = []
        for idx, seg in enumerate(segments):
            if seg.confidence_flag == "overlapping_or_unclear":
                continue
            vec = self._extract_feature_vector(samples, seg.start, seg.end)
            if vec is not None:
                feats.append((idx, vec))

        cluster_assignments: dict[int, tuple[int, float]] = {}
        acoustic_separation = 0.0

        if len(feats) >= 4:
            mat = np.stack([v for _, v in feats])
            mean = np.mean(mat, axis=0)
            std = np.std(mat, axis=0) + 1e-5
            norm_mat = (mat - mean) / std

            # Initialize centroids by splitting along primary pitch axis (f0 = col 0)
            # so a single short outlier cannot hijack one entire cluster
            med_pitch = float(np.median(norm_mat[:, 0]))
            low_mask = norm_mat[:, 0] <= med_pitch
            high_mask = ~low_mask
            c0 = np.mean(norm_mat[low_mask], axis=0) if np.any(low_mask) else norm_mat[0].copy()
            c1 = np.mean(norm_mat[high_mask], axis=0) if np.any(high_mask) else norm_mat[-1].copy()

            labels = np.zeros(len(norm_mat), dtype=int)
            for _ in range(15):
                dist0 = np.linalg.norm(norm_mat - c0, axis=1)
                dist1 = np.linalg.norm(norm_mat - c1, axis=1)
                new_labels = (dist1 < dist0).astype(int)
                if np.array_equal(new_labels, labels):
                    break
                labels = new_labels
                if np.any(labels == 0):
                    c0 = np.mean(norm_mat[labels == 0], axis=0)
                if np.any(labels == 1):
                    c1 = np.mean(norm_mat[labels == 1], axis=0)

            min_frac = min(float(np.mean(labels == 0)), float(np.mean(labels == 1)))
            centroid_dist = float(np.linalg.norm(c0 - c1))
            within_spread = float(
                np.mean([np.linalg.norm(norm_mat[i] - (c0 if labels[i] == 0 else c1)) for i in range(len(norm_mat))])
            )
            acoustic_separation = (centroid_dist / max(within_spread, 1e-4)) if min_frac >= 0.2 else 0.0

            if acoustic_separation >= 1.15:
                for i, (seg_idx, _) in enumerate(feats):
                    d_self = float(np.linalg.norm(norm_mat[i] - (c0 if labels[i] == 0 else c1)))
                    d_other = float(np.linalg.norm(norm_mat[i] - (c1 if labels[i] == 0 else c0)))
                    margin = (d_other - d_self) / max(d_other + d_self, 1e-5)
                    cluster_assignments[seg_idx] = (int(labels[i]), float(margin))

        # Determine which cluster corresponds to Sales Rep vs Retailer
        cluster_rep_score = {0: 0.0, 1: 0.0}
        for seg_idx, (cid, _) in cluster_assignments.items():
            txt = segments[seg_idx].text
            if seg_idx == 0:
                cluster_rep_score[cid] += 1.5
            if "?" in txt:
                cluster_rep_score[cid] += 1.2
            cluster_rep_score[cid] += 1.0 * len(REP_OPENING_CUES.findall(txt))
            cluster_rep_score[cid] -= 1.0 * len(RETAILER_CUES.findall(txt))

        rep_cluster = 0 if cluster_rep_score[0] >= cluster_rep_score[1] else 1

        # Apply labels with turn-pause continuity & lexical tie-breaking
        prev_speaker = "Retailer"
        prev_end = -10.0
        for idx, seg in enumerate(segments):
            if seg.confidence_flag == "overlapping_or_unclear":
                seg.speaker = "Uncertain"
                seg.speaker_confidence = "low"
                prev_end = seg.end
                continue

            gap = seg.start - prev_end
            rep_hits = len(REP_OPENING_CUES.findall(seg.text)) + (1 if "?" in seg.text else 0)
            ret_hits = len(RETAILER_CUES.findall(seg.text))

            if gap < 0.22 and idx > 0 and prev_speaker in {"Sales Rep", "Retailer"} and rep_hits == 0 and ret_hits == 0:
                # Mid-sentence Whisper split within the same speaker turn
                seg.speaker = prev_speaker  # type: ignore[assignment]
                seg.speaker_confidence = "medium"
            elif idx in cluster_assignments:
                cid, margin = cluster_assignments[idx]
                acoustic_spk = "Sales Rep" if cid == rep_cluster else "Retailer"
                # Override only if strong conversational lexical cue directly contradicts weak acoustic margin
                if margin < 0.12 and ret_hits > rep_hits + 1:
                    seg.speaker = "Retailer"
                    seg.speaker_confidence = "inferred"
                elif margin < 0.12 and rep_hits > ret_hits + 1:
                    seg.speaker = "Sales Rep"
                    seg.speaker_confidence = "inferred"
                else:
                    seg.speaker = acoustic_spk  # type: ignore[assignment]
                    seg.speaker_confidence = "high" if (margin >= 0.18 and acoustic_separation >= 1.5) else "medium"
            else:
                if rep_hits > ret_hits:
                    seg.speaker = "Sales Rep"
                elif ret_hits > rep_hits:
                    seg.speaker = "Retailer"
                else:
                    seg.speaker = "Sales Rep" if (idx == 0 or prev_speaker == "Retailer") else "Retailer"
                seg.speaker_confidence = "inferred"

            prev_speaker = seg.speaker
            prev_end = seg.end

        return segments
