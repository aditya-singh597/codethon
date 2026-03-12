import argparse
import json
import math
import os
import random
import struct
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.signal as sp_signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


RHYTHM_AF_NOTES = {"(AFIB", "(AFL"}
RHYTHM_NORMAL_NOTE = "(N"
CLASS_TO_ID = {
    "non atrial fibrillation": 0,
    "persistent atrial fibrillation": 1,
    "paroxysmal atrial fibrillation": 2,
}
CLASS_NAMES = {0: "non_af", 1: "persistent_af", 2: "paroxysmal_af"}
CHALLENGE_R = np.array([[1.0, -1.0, -0.5], [-2.0, 1.0, 0.0], [-1.0, 0.0, 1.0]], dtype=np.float32)


@dataclass
class SignalChannel:
    file_name: str
    fmt: int
    gain: float
    baseline: int
    units: str
    description: str


@dataclass
class RecordHeader:
    record_name: str
    num_signals: int
    fs: int
    signal_length: int
    channels: List[SignalChannel]
    comments: List[str]


@dataclass
class Annotation:
    sample: int
    code: int
    aux_note: str = ""


@dataclass
class RecordMetadata:
    name: str
    patient_id: str
    directory: Path
    header: RecordHeader
    annotations: List[Annotation]
    record_class: int
    af_intervals: List[Tuple[int, int]]
    onset_samples: List[int]
    offset_samples: List[int]

    @property
    def fs(self) -> int:
        return self.header.fs

    @property
    def length(self) -> int:
        return self.header.signal_length


@dataclass
class Config:
    data_dir: str = "paf dataset"
    artifacts_dir: str = "artifacts"
    run_name: str = "paf_multitask"
    profile: str = "balanced"
    device: str = "auto"
    compile_model: bool = False
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    limit_records: int = 0
    window_seconds: float = 30.0
    window_stride_seconds: float = 10.0
    inference_stride_seconds: float = 5.0
    frame_hop: int = 40
    transition_radius_frames: int = 3
    min_episode_seconds: float = 5.0
    merge_gap_seconds: float = 3.0
    cache_size: int = 16
    batch_size: int = 16
    num_workers: int = 0
    grad_accum_steps: int = 1
    epochs: int = 20
    early_stopping_patience: int = 8
    lr: float = 2e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    dropout: float = 0.2
    base_dim: int = 96
    gru_hidden: int = 128
    transformer_layers: int = 2
    transformer_heads: int = 4
    ff_dim: int = 256
    state_pos_weight: float = 3.0
    event_pos_weight: float = 12.0
    state_loss_weight: float = 1.0
    onset_loss_weight: float = 1.5
    offset_loss_weight: float = 1.5
    state_focal_gamma: float = 1.0
    event_focal_gamma: float = 2.0
    dice_weight: float = 0.5
    state_threshold: float = 0.5
    smooth_kernel_size: int = 5
    tune_decoder: bool = True
    no_filter: bool = False
    target_accuracy: float = 0.98


@dataclass
class DecoderParams:
    state_threshold: float = 0.5
    merge_gap_seconds: float = 3.0
    min_episode_seconds: float = 5.0
    smooth_kernel_size: int = 5


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def patient_id_from_name(name: str) -> str:
    parts = name.split("_")
    return parts[1] if len(parts) >= 3 else name


def resolve_device(config: Config) -> torch.device:
    requested = config.device.lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is available in this environment.")
    return torch.device(requested)


def apply_profile(config: Config) -> Config:
    if config.profile == "fast":
        config.window_stride_seconds = max(config.window_stride_seconds, 20.0)
        config.inference_stride_seconds = max(config.inference_stride_seconds, 15.0)
        config.base_dim = min(config.base_dim, 80)
        config.gru_hidden = min(config.gru_hidden, 96)
        config.transformer_layers = min(config.transformer_layers, 1)
        config.ff_dim = min(config.ff_dim, 192)
        config.epochs = min(config.epochs, 12)
        config.cache_size = max(config.cache_size, 32)
    elif config.profile == "high_accuracy":
        config.window_seconds = max(config.window_seconds, 45.0)
        config.window_stride_seconds = min(config.window_stride_seconds, 8.0)
        config.inference_stride_seconds = min(config.inference_stride_seconds, 4.0)
        config.base_dim = max(config.base_dim, 128)
        config.gru_hidden = max(config.gru_hidden, 160)
        config.transformer_layers = max(config.transformer_layers, 3)
        config.transformer_heads = max(config.transformer_heads, 8)
        config.ff_dim = max(config.ff_dim, 384)
        config.dropout = min(config.dropout, 0.15)
        config.event_pos_weight = max(config.event_pos_weight, 16.0)
        config.epochs = max(config.epochs, 35)
        config.cache_size = max(config.cache_size, 64)
        config.dice_weight = max(config.dice_weight, 0.6)
        config.grad_accum_steps = max(config.grad_accum_steps, 2)
    return config


def infer_record_class(comments: Sequence[str]) -> int:
    text = " ".join(comments).lower()
    for phrase, class_id in CLASS_TO_ID.items():
        if phrase in text:
            return class_id
    raise ValueError(f"Could not infer AF class from comments: {comments}")


def parse_gain_token(token: str) -> Tuple[float, int, str]:
    gain = 200.0
    baseline = 0
    units = "adu"
    if "/" in token:
        left, units = token.split("/", 1)
    else:
        left = token
    if "(" in left and ")" in left:
        gain_str, baseline_str = left.split("(", 1)
        baseline_str = baseline_str.rstrip(")")
        if gain_str:
            gain = float(gain_str)
        if baseline_str:
            baseline = int(float(baseline_str))
    elif left:
        gain = float(left)
    if gain == 0:
        gain = 200.0
    return gain, baseline, units


def parse_header(header_path: Path) -> RecordHeader:
    lines = header_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    head = lines[0].split()
    record_name = head[0]
    num_signals = int(head[1])
    fs = int(float(head[2].split("/")[0]))
    signal_length = int(head[3])
    channels: List[SignalChannel] = []
    for line in lines[1 : 1 + num_signals]:
        parts = line.split()
        gain, baseline, units = parse_gain_token(parts[2] if len(parts) > 2 else "")
        channels.append(
            SignalChannel(
                file_name=parts[0],
                fmt=int(parts[1].split("+")[0].split("x")[0]),
                gain=gain,
                baseline=baseline,
                units=units,
                description=parts[-1] if parts else "",
            )
        )
    comments = [line[1:].strip() for line in lines if line.startswith("#")]
    return RecordHeader(
        record_name=record_name,
        num_signals=num_signals,
        fs=fs,
        signal_length=signal_length,
        channels=channels,
        comments=comments,
    )


def read_annotations(atr_path: Path) -> List[Annotation]:
    data = atr_path.read_bytes()
    annotations: List[Annotation] = []
    sample = 0
    cursor = 0
    while cursor + 1 < len(data):
        byte_0 = data[cursor]
        byte_1 = data[cursor + 1]
        cursor += 2
        code = byte_1 >> 2
        interval = ((byte_1 & 0x03) << 8) | byte_0
        if code == 0 and interval == 0:
            break
        if code == 59:
            if cursor + 3 >= len(data):
                break
            sample += struct.unpack(">I", data[cursor : cursor + 4])[0]
            cursor += 4
            continue
        sample += interval
        if code == 63:
            aux_len = interval
            aux_note = data[cursor : cursor + aux_len].decode("ascii", errors="ignore")
            cursor += aux_len + (aux_len % 2)
            if annotations:
                annotations[-1].aux_note = aux_note
            continue
        annotations.append(Annotation(sample=sample, code=code))
    return annotations


def extract_af_intervals(
    annotations: Sequence[Annotation], signal_length: int
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    intervals: List[Tuple[int, int]] = []
    onset_samples: List[int] = []
    offset_samples: List[int] = []
    current_start: Optional[int] = None
    for ann in annotations:
        if ann.aux_note in RHYTHM_AF_NOTES:
            onset_samples.append(ann.sample)
            if current_start is None:
                current_start = ann.sample
        elif ann.aux_note == RHYTHM_NORMAL_NOTE:
            offset_samples.append(ann.sample)
            if current_start is not None:
                intervals.append((current_start, min(ann.sample, signal_length - 1)))
                current_start = None
    if current_start is not None:
        intervals.append((current_start, signal_length - 1))
    return intervals, onset_samples, offset_samples


def read_signal(record: RecordMetadata) -> np.ndarray:
    channel_files = {channel.file_name for channel in record.header.channels}
    if len(channel_files) != 1:
        raise ValueError(f"Expected one shared DAT file, got {channel_files}")
    data_path = record.directory / next(iter(channel_files))
    raw = np.fromfile(data_path, dtype="<i2")
    expected = record.length * record.header.num_signals
    raw = raw[:expected].reshape(record.length, record.header.num_signals).astype(np.float32)
    signal = np.zeros_like(raw, dtype=np.float32)
    for idx, channel in enumerate(record.header.channels):
        signal[:, idx] = (raw[:, idx] - channel.baseline) / channel.gain
    return signal.T


def bandpass_filter(signal: np.ndarray, fs: int) -> np.ndarray:
    low = 0.5
    high = min(40.0, fs / 2 - 1.0)
    if high <= low:
        return signal
    sos = sp_signal.butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    return sp_signal.sosfiltfilt(sos, signal, axis=-1).astype(np.float32)


def robust_normalize(signal: np.ndarray, valid_length: Optional[int] = None) -> np.ndarray:
    end = signal.shape[-1] if valid_length is None else max(valid_length, 1)
    view = signal[..., :end]
    median = np.median(view, axis=-1, keepdims=True)
    mad = np.median(np.abs(view - median), axis=-1, keepdims=True)
    scale = 1.4826 * mad + 1e-6
    output = signal.copy()
    output[..., :end] = (view - median) / scale
    if end < signal.shape[-1]:
        output[..., end:] = 0.0
    return output.astype(np.float32)


def load_records(data_dir: Path, limit_records: int = 0) -> List[RecordMetadata]:
    records: List[RecordMetadata] = []
    for split_dir in ("Training_set_I", "Training_set_II"):
        directory = data_dir / split_dir
        if not directory.exists():
            continue
        for header_path in sorted(directory.glob("*.hea")):
            header = parse_header(header_path)
            annotations = read_annotations(directory / f"{header.record_name}.atr")
            af_intervals, onset_samples, offset_samples = extract_af_intervals(annotations, header.signal_length)
            records.append(
                RecordMetadata(
                    name=header.record_name,
                    patient_id=patient_id_from_name(header.record_name),
                    directory=directory,
                    header=header,
                    annotations=annotations,
                    record_class=infer_record_class(header.comments),
                    af_intervals=af_intervals,
                    onset_samples=onset_samples,
                    offset_samples=offset_samples,
                )
            )
    records.sort(key=lambda item: item.name)
    return records[:limit_records] if limit_records > 0 else records


def split_records(
    records: Sequence[RecordMetadata], val_ratio: float, test_ratio: float, seed: int
) -> Dict[str, List[RecordMetadata]]:
    idx = np.arange(len(records))
    groups = np.array([record.patient_id for record in records])
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        n = len(records)
        if n < 3:
            return {"train": list(records), "val": [], "test": []}
        train_end = max(1, int(round(n * (1.0 - val_ratio - test_ratio))))
        val_end = max(train_end + 1, int(round(n * (1.0 - test_ratio))))
        val_end = min(val_end, n - 1)
        return {
            "train": list(records[:train_end]),
            "val": list(records[train_end:val_end]),
            "test": list(records[val_end:]),
        }
    first = GroupShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, temp_idx = next(first.split(idx, groups=groups))
    second = GroupShuffleSplit(
        n_splits=1,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=seed + 1,
    )
    val_rel, test_rel = next(second.split(temp_idx, groups=groups[temp_idx]))
    return {
        "train": [records[i] for i in train_idx],
        "val": [records[temp_idx[i]] for i in val_rel],
        "test": [records[temp_idx[i]] for i in test_rel],
    }


def build_window_starts(length: int, window_samples: int, stride_samples: int, frame_hop: int) -> List[int]:
    if length <= window_samples:
        return [0]
    stride_samples = max(frame_hop, (stride_samples // frame_hop) * frame_hop)
    starts = list(range(0, length - window_samples + 1, stride_samples))
    last_start = ((length - window_samples) // frame_hop) * frame_hop
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


class SignalCache:
    def __init__(self, config: Config):
        self.config = config
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, record: RecordMetadata) -> np.ndarray:
        cached = self.cache.get(record.name)
        if cached is not None:
            self.cache.move_to_end(record.name)
            return cached
        signal = read_signal(record)
        if not self.config.no_filter:
            signal = bandpass_filter(signal, record.fs)
        signal = robust_normalize(signal)
        self.cache[record.name] = signal
        self.cache.move_to_end(record.name)
        while len(self.cache) > self.config.cache_size:
            self.cache.popitem(last=False)
        return signal


class PAFWindowDataset(Dataset):
    def __init__(self, records: Sequence[RecordMetadata], config: Config, training: bool):
        if not records:
            raise ValueError("Dataset received no records.")
        self.records = list(records)
        self.config = config
        self.training = training
        self.fs = self.records[0].fs
        self.window_samples = (round(config.window_seconds * self.fs) // config.frame_hop) * config.frame_hop
        self.stride_samples = max(
            config.frame_hop,
            (round(config.window_stride_seconds * self.fs) // config.frame_hop) * config.frame_hop,
        )
        self.num_frames = self.window_samples // config.frame_hop
        self.cache = SignalCache(config)
        self.frame_positions = np.arange(self.num_frames, dtype=np.float32)
        self.index: List[Tuple[int, int, float]] = []
        self.sample_weights: List[float] = []
        self._build_index()

    def _window_flags(self, record: RecordMetadata, start: int, end: int) -> Tuple[bool, bool]:
        has_af = any(interval_start < end and interval_end >= start for interval_start, interval_end in record.af_intervals)
        has_event = any(start <= sample < end for sample in record.onset_samples + record.offset_samples)
        return has_af, has_event

    def _build_index(self) -> None:
        for record_idx, record in enumerate(self.records):
            starts = build_window_starts(record.length, self.window_samples, self.stride_samples, self.config.frame_hop)
            for start in starts:
                end = start + self.window_samples
                has_af, has_event = self._window_flags(record, start, end)
                weight = 1.0 + (1.0 if has_af else 0.0) + (2.0 if has_event else 0.0)
                self.index.append((record_idx, start, weight))
                self.sample_weights.append(weight)

    def __len__(self) -> int:
        return len(self.index)

    def _build_targets(self, record: RecordMetadata, start: int, valid_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        frame_hop = self.config.frame_hop
        frame_starts = start + np.arange(self.num_frames, dtype=np.int64) * frame_hop
        frame_ends = frame_starts + frame_hop
        state = np.zeros(self.num_frames, dtype=np.float32)
        onset = np.zeros(self.num_frames, dtype=np.float32)
        offset = np.zeros(self.num_frames, dtype=np.float32)
        valid_frames = math.ceil(valid_samples / frame_hop) if valid_samples > 0 else 0
        mask = np.zeros(self.num_frames, dtype=np.float32)
        mask[:valid_frames] = 1.0
        for interval_start, interval_end in record.af_intervals:
            overlap_start = np.maximum(frame_starts, interval_start)
            overlap_end = np.minimum(frame_ends, interval_end + 1)
            overlap = np.clip(overlap_end - overlap_start, 0, frame_hop)
            state = np.maximum(state, overlap.astype(np.float32) / frame_hop)
        radius = self.config.transition_radius_frames
        for sample in record.onset_samples:
            center = (sample - start) / frame_hop
            proximity = np.clip(1.0 - np.abs(self.frame_positions - center) / (radius + 1.0), 0.0, 1.0)
            onset = np.maximum(onset, proximity.astype(np.float32))
        for sample in record.offset_samples:
            center = (sample - start) / frame_hop
            proximity = np.clip(1.0 - np.abs(self.frame_positions - center) / (radius + 1.0), 0.0, 1.0)
            offset = np.maximum(offset, proximity.astype(np.float32))
        target = np.stack([state * mask, onset * mask, offset * mask], axis=-1)
        return target, mask

    def _augment(self, signal: np.ndarray, valid_length: int) -> np.ndarray:
        output = signal.copy()
        if valid_length <= 0:
            return output
        if random.random() < 0.8:
            output[:, :valid_length] *= random.uniform(0.9, 1.1)
        if random.random() < 0.5:
            noise_std = random.uniform(0.001, 0.02)
            output[:, :valid_length] += np.random.normal(0.0, noise_std, size=(output.shape[0], valid_length)).astype(
                np.float32
            )
        if random.random() < 0.3:
            t = np.arange(valid_length, dtype=np.float32) / self.fs
            baseline = random.uniform(0.005, 0.05) * np.sin(2 * math.pi * random.uniform(0.05, 0.4) * t)
            output[:, :valid_length] += baseline
        if random.random() < 0.1:
            output[random.randrange(output.shape[0]), :valid_length] *= 0.1
        return output

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record_idx, start, _weight = self.index[idx]
        record = self.records[record_idx]
        signal = self.cache.get(record)
        valid_samples = max(0, min(self.window_samples, record.length - start))
        window = np.zeros((signal.shape[0], self.window_samples), dtype=np.float32)
        if valid_samples > 0:
            window[:, :valid_samples] = signal[:, start : start + valid_samples]
        window = robust_normalize(window, valid_samples)
        if self.training:
            window = self._augment(window, valid_samples)
        target, mask = self._build_targets(record, start, valid_samples)
        return {
            "signal": torch.from_numpy(window),
            "target": torch.from_numpy(target),
            "mask": torch.from_numpy(mask),
        }


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class ResidualDepthwiseBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            SqueezeExcitation(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class PAFNet(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        hop = config.frame_hop
        self.patch_embed = nn.Sequential(
            nn.Conv1d(2, config.base_dim, kernel_size=hop * 2, stride=hop, padding=hop // 2, bias=False),
            nn.BatchNorm1d(config.base_dim),
            nn.GELU(),
            nn.Conv1d(config.base_dim, config.base_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(config.base_dim),
            nn.GELU(),
        )
        self.tcn = nn.Sequential(
            ResidualDepthwiseBlock(config.base_dim, 5, 1, config.dropout),
            ResidualDepthwiseBlock(config.base_dim, 5, 2, config.dropout),
            ResidualDepthwiseBlock(config.base_dim, 5, 4, config.dropout),
            ResidualDepthwiseBlock(config.base_dim, 5, 8, config.dropout),
        )
        self.temporal_norm = nn.LayerNorm(config.base_dim)
        self.gru = nn.GRU(
            input_size=config.base_dim,
            hidden_size=config.gru_hidden,
            num_layers=2,
            dropout=config.dropout,
            bidirectional=True,
            batch_first=True,
        )
        self.position = SinusoidalPositionalEncoding(config.gru_hidden * 2, max_len=8192)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.gru_hidden * 2,
            nhead=config.transformer_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.transformer_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(config.gru_hidden * 2),
            nn.Linear(config.gru_hidden * 2, config.ff_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_dim, 3),
        )

    def forward(self, signal: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.patch_embed(signal)
        x = self.tcn(x).transpose(1, 2)
        x = self.temporal_norm(x)
        x, _ = self.gru(x)
        x = self.position(x)
        padding_mask = None if mask is None else ~mask.bool()
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        return self.head(x)


def focal_binary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    probs = torch.sigmoid(logits)
    p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
    modulation = (1.0 - p_t).pow(gamma)
    return modulation * bce


def soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mask = mask.unsqueeze(-1)
    probs = probs * mask
    targets = targets * mask
    intersection = (probs * targets).sum(dim=(0, 1))
    denominator = probs.sum(dim=(0, 1)) + targets.sum(dim=(0, 1))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def compute_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, config: Config) -> Tuple[torch.Tensor, Dict[str, float]]:
    pos_weight = torch.tensor(
        [config.state_pos_weight, config.event_pos_weight, config.event_pos_weight],
        device=logits.device,
        dtype=logits.dtype,
    )
    gamma = torch.tensor(
        [config.state_focal_gamma, config.event_focal_gamma, config.event_focal_gamma],
        device=logits.device,
        dtype=logits.dtype,
    )
    focal_loss = focal_binary_loss(logits, targets, pos_weight=pos_weight, gamma=gamma)
    channel_weights = torch.tensor(
        [config.state_loss_weight, config.onset_loss_weight, config.offset_loss_weight],
        device=logits.device,
        dtype=logits.dtype,
    )
    masked_loss = focal_loss * mask.unsqueeze(-1) * channel_weights
    denom = mask.sum().clamp_min(1.0)
    dice = soft_dice_loss(torch.sigmoid(logits), targets, mask)
    total = masked_loss.sum() / denom + config.dice_weight * dice
    denom_value = float(denom.detach().cpu())
    return total, {
        "loss": float(total.detach().cpu()),
        "state_loss": float(masked_loss[..., 0].sum().detach().cpu()) / denom_value,
        "onset_loss": float(masked_loss[..., 1].sum().detach().cpu()) / denom_value,
        "offset_loss": float(masked_loss[..., 2].sum().detach().cpu()) / denom_value,
        "dice_loss": float(dice.detach().cpu()),
    }


def batch_metrics(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    probs = torch.sigmoid(logits)
    state_pred = (probs[..., 0] >= 0.5).float()
    state_true = (targets[..., 0] >= 0.5).float()
    valid = mask > 0.5
    total = valid.sum().item()
    tp = (((state_pred == 1) & (state_true == 1)) & valid).sum().item()
    fp = (((state_pred == 1) & (state_true == 0)) & valid).sum().item()
    fn = (((state_pred == 0) & (state_true == 1)) & valid).sum().item()
    correct = ((state_pred == state_true) & valid).sum().item()
    return {
        "frame_accuracy": safe_div(correct, total),
        "state_precision": safe_div(tp, tp + fp),
        "state_recall": safe_div(tp, tp + fn),
    }


def mean_dict(items: Sequence[Dict[str, float]]) -> Dict[str, float]:
    keys = items[0].keys()
    return {key: float(np.mean([item[key] for item in items])) for key in keys}


def fill_small_gaps(binary: np.ndarray, max_gap_frames: int) -> np.ndarray:
    result = binary.copy()
    start = None
    for idx, value in enumerate(result):
        if value == 0 and start is None:
            start = idx
        elif value == 1 and start is not None:
            if start > 0 and 0 < idx - start <= max_gap_frames:
                result[start:idx] = 1
            start = None
    return result


def remove_short_segments(binary: np.ndarray, min_frames: int) -> np.ndarray:
    result = binary.copy()
    start = None
    padded = np.concatenate([result, np.array([0], dtype=result.dtype)])
    for idx, value in enumerate(padded):
        if value == 1 and start is None:
            start = idx
        elif value == 0 and start is not None:
            if idx - start < min_frames:
                result[start:idx] = 0
            start = None
    return result


def smooth_probabilities(values: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    if kernel_size <= 1:
        return values
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    return np.convolve(values, kernel, mode="same")


def decode_endpoints(
    state_prob: np.ndarray,
    onset_prob: np.ndarray,
    offset_prob: np.ndarray,
    record_length: int,
    config: Config,
    decoder: Optional[DecoderParams] = None,
) -> List[List[int]]:
    decoder = decoder or DecoderParams(
        state_threshold=config.state_threshold,
        merge_gap_seconds=config.merge_gap_seconds,
        min_episode_seconds=config.min_episode_seconds,
        smooth_kernel_size=config.smooth_kernel_size,
    )
    binary = (smooth_probabilities(state_prob, decoder.smooth_kernel_size) >= decoder.state_threshold).astype(np.int64)
    gap_frames = max(1, int(round(decoder.merge_gap_seconds * 200 / config.frame_hop)))
    min_frames = max(1, int(round(decoder.min_episode_seconds * 200 / config.frame_hop)))
    binary = fill_small_gaps(binary, gap_frames)
    binary = remove_short_segments(binary, min_frames)
    transitions = np.diff(np.pad(binary, (1, 1), constant_values=0))
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0] - 1
    endpoints: List[List[int]] = []
    for start_frame, end_frame in zip(starts, ends):
        onset_start = max(0, start_frame - config.transition_radius_frames)
        onset_end = min(len(onset_prob), start_frame + config.transition_radius_frames + 1)
        onset_frame = onset_start + int(np.argmax(onset_prob[onset_start:onset_end]))
        offset_start = max(0, end_frame - config.transition_radius_frames)
        offset_end = min(len(offset_prob), end_frame + config.transition_radius_frames + 1)
        offset_frame = offset_start + int(np.argmax(offset_prob[offset_start:offset_end]))
        start_sample = int(onset_frame * config.frame_hop)
        end_sample = int(min(record_length - 1, (offset_frame + 1) * config.frame_hop - 1))
        if end_sample >= start_sample:
            endpoints.append([start_sample, end_sample])
    return endpoints


@torch.no_grad()
def predict_record_probabilities(
    model: nn.Module,
    record: RecordMetadata,
    cache: SignalCache,
    config: Config,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    frame_hop = config.frame_hop
    window_samples = (round(config.window_seconds * record.fs) // frame_hop) * frame_hop
    stride_samples = max(frame_hop, (round(config.inference_stride_seconds * record.fs) // frame_hop) * frame_hop)
    num_frames = window_samples // frame_hop
    total_frames = math.ceil(record.length / frame_hop)
    state_sum = np.zeros(total_frames, dtype=np.float32)
    onset_sum = np.zeros(total_frames, dtype=np.float32)
    offset_sum = np.zeros(total_frames, dtype=np.float32)
    counts = np.zeros(total_frames, dtype=np.float32)
    signal = cache.get(record)
    for start in build_window_starts(record.length, window_samples, stride_samples, frame_hop):
        valid_samples = max(0, min(window_samples, record.length - start))
        window = np.zeros((signal.shape[0], window_samples), dtype=np.float32)
        if valid_samples > 0:
            window[:, :valid_samples] = signal[:, start : start + valid_samples]
        window = robust_normalize(window, valid_samples)
        mask = np.zeros(num_frames, dtype=np.float32)
        mask[: math.ceil(valid_samples / frame_hop)] = 1.0
        logits = model(
            torch.from_numpy(window).unsqueeze(0).to(device),
            torch.from_numpy(mask).unsqueeze(0).to(device),
        )
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        global_frame = start // frame_hop
        valid_frames = int(mask.sum())
        state_sum[global_frame : global_frame + valid_frames] += probs[:valid_frames, 0]
        onset_sum[global_frame : global_frame + valid_frames] += probs[:valid_frames, 1]
        offset_sum[global_frame : global_frame + valid_frames] += probs[:valid_frames, 2]
        counts[global_frame : global_frame + valid_frames] += 1.0
    counts = np.clip(counts, 1.0, None)
    state_prob = state_sum / counts
    onset_prob = onset_sum / counts
    offset_prob = offset_sum / counts
    return {
        "record": record.name,
        "state_prob": state_prob,
        "onset_prob": onset_prob,
        "offset_prob": offset_prob,
    }


@torch.no_grad()
def predict_record(
    model: nn.Module,
    record: RecordMetadata,
    cache: SignalCache,
    config: Config,
    device: torch.device,
    decoder: Optional[DecoderParams] = None,
) -> Dict[str, object]:
    pred = predict_record_probabilities(model, record, cache, config, device)
    pred["predict_endpoints"] = decode_endpoints(
        pred["state_prob"],
        pred["onset_prob"],
        pred["offset_prob"],
        record.length,
        config,
        decoder=decoder,
    )
    return pred


def endpoint_score_ranges(record: RecordMetadata) -> Tuple[np.ndarray, np.ndarray]:
    beat_loc = np.array([ann.sample for ann in record.annotations], dtype=np.int64)
    ann_note = np.array([ann.aux_note for ann in record.annotations], dtype=object)
    af_starts = np.where(np.isin(ann_note, list(RHYTHM_AF_NOTES)))[0]
    af_ends = np.where(ann_note == RHYTHM_NORMAL_NOTE)[0]
    onset_range = np.zeros(record.length, dtype=np.float32)
    offset_range = np.zeros(record.length, dtype=np.float32)

    def sample_at(idx: int) -> int:
        idx = int(np.clip(idx, 0, len(beat_loc) - 1))
        return int(np.clip(beat_loc[idx], 0, record.length - 1))

    for af_start in af_starts:
        if record.record_class == 2:
            if max(af_start - 1, 0) == 0:
                onset_range[: sample_at(af_start + 2)] += 1.0
            elif max(af_start - 2, 0) == 0:
                onset_range[sample_at(af_start - 1) : sample_at(af_start + 2)] += 1.0
                onset_range[: sample_at(af_start - 1)] += 0.5
            else:
                onset_range[sample_at(af_start - 1) : sample_at(af_start + 2)] += 1.0
                onset_range[sample_at(af_start - 2) : sample_at(af_start - 1)] += 0.5
            onset_range[sample_at(af_start + 2) : sample_at(af_start + 3)] += 0.5
        elif record.record_class == 1:
            onset_range[: sample_at(af_start + 2)] += 1.0
            onset_range[sample_at(af_start + 2) : sample_at(af_start + 3)] += 0.5

    for af_end in af_ends:
        if record.record_class == 2:
            if min(af_end + 1, len(beat_loc) - 1) == len(beat_loc) - 1:
                offset_range[sample_at(af_end - 2) :] += 1.0
            elif min(af_end + 2, len(beat_loc) - 1) == len(beat_loc) - 1:
                offset_range[sample_at(af_end - 2) : sample_at(af_end + 1)] += 1.0
                offset_range[sample_at(af_end + 1) :] += 0.5
            else:
                offset_range[sample_at(af_end - 2) : sample_at(af_end + 1)] += 1.0
                offset_range[sample_at(af_end + 1) : sample_at(af_end + 2)] += 0.5
            offset_range[sample_at(af_end - 3) : sample_at(af_end - 2)] += 0.5
        elif record.record_class == 1:
            offset_range[sample_at(af_end - 2) :] += 1.0
            offset_range[sample_at(af_end - 3) : sample_at(af_end - 2)] += 0.5
    return onset_range, offset_range


def challenge_score_record(record: RecordMetadata, endpoints_pred: Sequence[Sequence[int]]) -> float:
    endpoints_pred = np.array(endpoints_pred, dtype=np.int64)
    if endpoints_pred.size == 0:
        class_pred = 0
    elif len(endpoints_pred) == 1 and endpoints_pred[0, 0] == 0 and endpoints_pred[0, 1] >= record.length - 1:
        class_pred = 1
    else:
        class_pred = 2
    ur_score = float(CHALLENGE_R[record.record_class, class_pred])
    if record.record_class == 0:
        return ur_score
    onset_range, offset_range = endpoint_score_ranges(record)
    ma = max(len(record.af_intervals), 1)
    mr = max(len(endpoints_pred), 1)
    ue_score = 0.0
    for start, end in endpoints_pred.tolist():
        start = int(np.clip(start, 0, record.length - 1))
        end = int(np.clip(end, 0, record.length - 1))
        ue_score += float(onset_range[start]) + float(offset_range[end])
    return ur_score + ue_score * (ma / max(ma, mr))


def interval_iou(pred: Sequence[int], true: Sequence[int]) -> float:
    inter_start = max(pred[0], true[0])
    inter_end = min(pred[1], true[1])
    if inter_end < inter_start:
        return 0.0
    intersection = inter_end - inter_start + 1
    union = max(pred[1], true[1]) - min(pred[0], true[0]) + 1
    return safe_div(intersection, union)


def interval_f1(records: Sequence[RecordMetadata], predictions: Dict[str, List[List[int]]]) -> float:
    tp = fp = fn = 0
    for record in records:
        preds = predictions.get(record.name, [])
        truths = record.af_intervals
        matched = set()
        for pred in preds:
            best_idx = -1
            best_iou = 0.0
            for idx, truth in enumerate(truths):
                if idx in matched:
                    continue
                iou = interval_iou(pred, truth)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0 and best_iou >= 0.5:
                matched.add(best_idx)
                tp += 1
            else:
                fp += 1
        fn += len(truths) - len(matched)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return safe_div(2 * precision * recall, precision + recall)


def record_frame_accuracy(record: RecordMetadata, state_prob: np.ndarray, threshold: float) -> float:
    truth = np.zeros_like(state_prob, dtype=np.float32)
    frame_hop = max(1, int(math.ceil(record.length / max(len(state_prob), 1))))
    frame_starts = np.arange(len(state_prob), dtype=np.int64) * frame_hop
    frame_ends = np.minimum(frame_starts + frame_hop, record.length)
    for interval_start, interval_end in record.af_intervals:
        overlap_start = np.maximum(frame_starts, interval_start)
        overlap_end = np.minimum(frame_ends, interval_end + 1)
        overlap = np.clip(overlap_end - overlap_start, 0, frame_hop)
        truth = np.maximum(truth, overlap.astype(np.float32) / np.maximum(frame_ends - frame_starts, 1))
    pred = (state_prob >= threshold).astype(np.float32)
    return float(np.mean(pred == (truth >= 0.5)))


def tune_decoder(
    probability_cache: Dict[str, Dict[str, object]],
    records: Sequence[RecordMetadata],
    config: Config,
) -> DecoderParams:
    candidates_threshold = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
    candidates_gap = [1.0, 2.0, 3.0, 4.0, 5.0]
    candidates_min_len = [3.0, 5.0, 8.0, 12.0]
    candidates_smooth = [3, 5, 7]
    best_score = -float("inf")
    best_params = DecoderParams(
        state_threshold=config.state_threshold,
        merge_gap_seconds=config.merge_gap_seconds,
        min_episode_seconds=config.min_episode_seconds,
        smooth_kernel_size=config.smooth_kernel_size,
    )
    for threshold in candidates_threshold:
        for gap in candidates_gap:
            for min_len in candidates_min_len:
                for smooth in candidates_smooth:
                    decoder = DecoderParams(
                        state_threshold=threshold,
                        merge_gap_seconds=gap,
                        min_episode_seconds=min_len,
                        smooth_kernel_size=smooth,
                    )
                    predictions: Dict[str, List[List[int]]] = {}
                    challenge_scores: List[float] = []
                    frame_accuracies: List[float] = []
                    for record in records:
                        pred = probability_cache[record.name]
                        endpoints = decode_endpoints(
                            pred["state_prob"],
                            pred["onset_prob"],
                            pred["offset_prob"],
                            record.length,
                            config,
                            decoder=decoder,
                        )
                        predictions[record.name] = endpoints
                        challenge_scores.append(challenge_score_record(record, endpoints))
                        frame_accuracies.append(record_frame_accuracy(record, pred["state_prob"], threshold))
                    interval_score = interval_f1(records, predictions)
                    composite = float(np.mean(challenge_scores)) + interval_score + float(np.mean(frame_accuracies))
                    if composite > best_score:
                        best_score = composite
                        best_params = decoder
    return best_params


@torch.no_grad()
def evaluate_records(
    model: nn.Module,
    records: Sequence[RecordMetadata],
    config: Config,
    device: torch.device,
    output_dir: Optional[Path] = None,
    decoder: Optional[DecoderParams] = None,
) -> Dict[str, float]:
    cache = SignalCache(config)
    predictions: Dict[str, List[List[int]]] = {}
    scores: List[float] = []
    frame_accuracies: List[float] = []
    if output_dir is not None:
        ensure_dir(output_dir)
    for record in records:
        pred = predict_record(model, record, cache, config, device, decoder=decoder)
        predictions[record.name] = pred["predict_endpoints"]
        scores.append(challenge_score_record(record, pred["predict_endpoints"]))
        threshold = decoder.state_threshold if decoder is not None else config.state_threshold
        frame_accuracies.append(record_frame_accuracy(record, pred["state_prob"], threshold))
        if output_dir is not None:
            (output_dir / f"{record.name}.json").write_text(
                json.dumps({"predict_endpoints": pred["predict_endpoints"]}),
                encoding="utf-8",
            )
    return {
        "challenge_score": float(np.mean(scores)) if scores else 0.0,
        "interval_f1": interval_f1(records, predictions),
        "frame_accuracy": float(np.mean(frame_accuracies)) if frame_accuracies else 0.0,
    }


def make_loader(dataset: PAFWindowDataset, config: Config, shuffle: bool) -> DataLoader:
    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": True,
    }
    if config.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    if shuffle:
        sampler = WeightedRandomSampler(dataset.sample_weights, num_samples=len(dataset.sample_weights), replacement=True)
        return DataLoader(dataset, sampler=sampler, **loader_kwargs)
    return DataLoader(dataset, shuffle=False, **loader_kwargs)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    config: Config,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    stats: List[Dict[str, float]] = []
    use_amp = device.type == "cuda"
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, start=1):
        signal = batch["signal"].to(device)
        target = batch["target"].to(device)
        mask = batch["mask"].to(device)
        with autocast(enabled=use_amp):
            logits = model(signal, mask)
            loss, loss_parts = compute_loss(logits, target, mask, config)
            loss = loss / max(config.grad_accum_steps, 1)
        scaler.scale(loss).backward()
        if step % max(config.grad_accum_steps, 1) == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        stats.append({**loss_parts, **batch_metrics(logits.detach(), target, mask)})
    if len(loader) % max(config.grad_accum_steps, 1) != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return mean_dict(stats)


@torch.no_grad()
def validate_epoch(model: nn.Module, loader: DataLoader, config: Config, device: torch.device) -> Dict[str, float]:
    model.eval()
    stats: List[Dict[str, float]] = []
    use_amp = device.type == "cuda"
    for batch in loader:
        signal = batch["signal"].to(device)
        target = batch["target"].to(device)
        mask = batch["mask"].to(device)
        with autocast(enabled=use_amp):
            logits = model(signal, mask)
            _loss, loss_parts = compute_loss(logits, target, mask, config)
        stats.append({**loss_parts, **batch_metrics(logits, target, mask)})
    return mean_dict(stats)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: Config,
    epoch: int,
    metrics: Dict[str, float],
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": asdict(config),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> Tuple[PAFNet, Config, Dict[str, object]]:
    checkpoint = torch.load(path, map_location=device)
    config = Config(**checkpoint["config"])
    model = PAFNet(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, config, checkpoint


def save_decoder_params(path: Path, decoder: DecoderParams) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(asdict(decoder), indent=2), encoding="utf-8")


def load_decoder_params(path: Path) -> Optional[DecoderParams]:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return DecoderParams(**payload)


def print_split_summary(splits: Dict[str, Sequence[RecordMetadata]]) -> None:
    for split_name, records in splits.items():
        class_counts = Counter(CLASS_NAMES[record.record_class] for record in records)
        patients = len({record.patient_id for record in records})
        print(f"{split_name}: records={len(records)}, patients={patients}, classes={dict(class_counts)}")


def train_pipeline(config: Config) -> None:
    config = apply_profile(config)
    if config.num_workers <= 0 and os.cpu_count():
        config.num_workers = min(8, os.cpu_count())
    set_seed(config.seed)
    records = load_records(Path(config.data_dir), limit_records=config.limit_records)
    splits = split_records(records, config.val_ratio, config.test_ratio, config.seed)
    print_split_summary(splits)
    train_dataset = PAFWindowDataset(splits["train"], config, training=True)
    val_dataset = PAFWindowDataset(splits["val"], config, training=False)
    train_loader = make_loader(train_dataset, config, shuffle=True)
    val_loader = make_loader(val_dataset, config, shuffle=False)
    device = resolve_device(config)
    model = PAFNet(config).to(device)
    if config.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = GradScaler(enabled=device.type == "cuda")
    run_dir = Path(config.artifacts_dir) / config.run_name
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    decoder_path = run_dir / "decoder_params.json"
    best_metric = -float("inf")
    best_epoch = 0
    for epoch in range(1, config.epochs + 1):
        train_stats = train_epoch(model, train_loader, optimizer, scaler, config, device)
        val_stats = validate_epoch(model, val_loader, config, device)
        scheduler.step()
        metric = val_stats.get("frame_accuracy", 0.0) + 0.15 * val_stats.get("state_recall", 0.0)
        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            save_checkpoint(best_path, model, optimizer, config, epoch, {**train_stats, **val_stats})
        save_checkpoint(latest_path, model, optimizer, config, epoch, {**train_stats, **val_stats})
        print(
            f"epoch={epoch:02d} "
            f"train_loss={train_stats.get('loss', 0.0):.4f} "
            f"train_acc={train_stats.get('frame_accuracy', 0.0):.4f} "
            f"val_loss={val_stats.get('loss', 0.0):.4f} "
            f"val_acc={val_stats.get('frame_accuracy', 0.0):.4f} "
            f"val_prec={val_stats.get('state_precision', 0.0):.4f} "
            f"val_rec={val_stats.get('state_recall', 0.0):.4f}"
        )
        if epoch - best_epoch >= config.early_stopping_patience:
            print(f"early stopping at epoch {epoch} after {config.early_stopping_patience} stagnant epochs")
            break
    print(f"best validation frame accuracy: {best_metric:.4f}")
    best_model, best_config, _ = load_checkpoint(best_path, device)
    tuned_decoder: Optional[DecoderParams] = None
    if config.tune_decoder and splits["val"]:
        cache = SignalCache(best_config)
        probability_cache = {
            record.name: predict_record_probabilities(best_model, record, cache, best_config, device)
            for record in splits["val"]
        }
        tuned_decoder = tune_decoder(probability_cache, splits["val"], best_config)
        save_decoder_params(decoder_path, tuned_decoder)
        print(f"tuned decoder: {asdict(tuned_decoder)}")
    val_metrics = evaluate_records(
        best_model,
        splits["val"],
        best_config,
        device,
        output_dir=run_dir / "val_predictions",
        decoder=tuned_decoder,
    )
    test_metrics = evaluate_records(
        best_model,
        splits["test"],
        best_config,
        device,
        output_dir=run_dir / "test_predictions",
        decoder=tuned_decoder,
    )
    print(f"validation challenge score={val_metrics['challenge_score']:.4f}, interval_f1={val_metrics['interval_f1']:.4f}")
    print(
        f"test challenge score={test_metrics['challenge_score']:.4f}, "
        f"interval_f1={test_metrics['interval_f1']:.4f}, "
        f"frame_acc={test_metrics['frame_accuracy']:.4f}"
    )
    achieved_accuracy = test_metrics["frame_accuracy"]
    if achieved_accuracy < config.target_accuracy:
        print(
            f"warning: measured test frame accuracy {achieved_accuracy:.4f} is below the requested target {config.target_accuracy:.4f}. "
            "This code is a robust starting point, but the target still needs actual training and tuning."
        )


def select_records_for_mode(records: Sequence[RecordMetadata], config: Config, split_name: str) -> List[RecordMetadata]:
    splits = split_records(records, config.val_ratio, config.test_ratio, config.seed)
    if split_name == "all":
        return list(records)
    return list(splits[split_name])


def evaluate_pipeline(checkpoint_path: Path, split_name: str, output_dir: Optional[Path] = None, record_name: str = "") -> None:
    probe_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, checkpoint = load_checkpoint(checkpoint_path, probe_device)
    config = apply_profile(config)
    device = resolve_device(config)
    model = model.to(device)
    records = load_records(Path(config.data_dir), limit_records=config.limit_records)
    selected = select_records_for_mode(records, config, split_name)
    if record_name:
        selected = [record for record in selected if record.name == record_name]
    decoder = load_decoder_params(checkpoint_path.parent / "decoder_params.json")
    metrics = evaluate_records(model, selected, config, device, output_dir=output_dir, decoder=decoder)
    print(f"checkpoint_epoch={checkpoint.get('epoch', 'n/a')}")
    print(json.dumps(metrics, indent=2))


def predict_pipeline(checkpoint_path: Path, split_name: str, output_dir: Path, record_name: str = "") -> None:
    probe_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, _ = load_checkpoint(checkpoint_path, probe_device)
    config = apply_profile(config)
    device = resolve_device(config)
    model = model.to(device)
    records = load_records(Path(config.data_dir), limit_records=config.limit_records)
    selected = select_records_for_mode(records, config, split_name)
    if record_name:
        selected = [record for record in selected if record.name == record_name]
    decoder = load_decoder_params(checkpoint_path.parent / "decoder_params.json")
    metrics = evaluate_records(model, selected, config, device, output_dir=output_dir, decoder=decoder)
    print(json.dumps(metrics, indent=2))


def inspect_pipeline(config: Config) -> None:
    records = load_records(Path(config.data_dir), limit_records=config.limit_records)
    class_counts = Counter(CLASS_NAMES[record.record_class] for record in records)
    lengths = np.array([record.length for record in records], dtype=np.int64)
    episode_counts = np.array([len(record.af_intervals) for record in records], dtype=np.int64)
    print(f"records={len(records)}")
    print(f"patients={len({record.patient_id for record in records})}")
    print(f"classes={dict(class_counts)}")
    print(
        "length_samples="
        f"min:{int(lengths.min())} mean:{float(lengths.mean()):.1f} "
        f"median:{float(np.median(lengths)):.1f} max:{int(lengths.max())}"
    )
    print(
        "episodes_per_record="
        f"min:{int(episode_counts.min())} mean:{float(episode_counts.mean()):.2f} "
        f"median:{float(np.median(episode_counts)):.1f} max:{int(episode_counts.max())}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deep learning AF onset/offset detector for long-term ECG.")
    parser.add_argument("--mode", choices=["train", "evaluate", "predict", "inspect"], default="train")
    parser.add_argument("--data-dir", default="paf dataset")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--run-name", default="paf_multitask")
    parser.add_argument("--profile", choices=["fast", "balanced", "high_accuracy"], default="balanced")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--record", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--limit-records", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--window-seconds", type=float, default=30.0)
    parser.add_argument("--window-stride-seconds", type=float, default=10.0)
    parser.add_argument("--inference-stride-seconds", type=float, default=5.0)
    parser.add_argument("--frame-hop", type=int, default=40)
    parser.add_argument("--transition-radius-frames", type=int, default=3)
    parser.add_argument("--min-episode-seconds", type=float, default=5.0)
    parser.add_argument("--merge-gap-seconds", type=float, default=3.0)
    parser.add_argument("--cache-size", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--base-dim", type=int, default=96)
    parser.add_argument("--gru-hidden", type=int, default=128)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=256)
    parser.add_argument("--state-pos-weight", type=float, default=3.0)
    parser.add_argument("--event-pos-weight", type=float, default=12.0)
    parser.add_argument("--state-loss-weight", type=float, default=1.0)
    parser.add_argument("--onset-loss-weight", type=float, default=1.5)
    parser.add_argument("--offset-loss-weight", type=float, default=1.5)
    parser.add_argument("--state-focal-gamma", type=float, default=1.0)
    parser.add_argument("--event-focal-gamma", type=float, default=2.0)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--state-threshold", type=float, default=0.5)
    parser.add_argument("--smooth-kernel-size", type=int, default=5)
    parser.add_argument("--disable-decoder-tuning", action="store_true")
    parser.add_argument("--target-accuracy", type=float, default=0.98)
    parser.add_argument("--no-filter", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        run_name=args.run_name,
        profile=args.profile,
        device=args.device,
        compile_model=args.compile_model,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        limit_records=args.limit_records,
        window_seconds=args.window_seconds,
        window_stride_seconds=args.window_stride_seconds,
        inference_stride_seconds=args.inference_stride_seconds,
        frame_hop=args.frame_hop,
        transition_radius_frames=args.transition_radius_frames,
        min_episode_seconds=args.min_episode_seconds,
        merge_gap_seconds=args.merge_gap_seconds,
        cache_size=args.cache_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping_patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        base_dim=args.base_dim,
        gru_hidden=args.gru_hidden,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        ff_dim=args.ff_dim,
        state_pos_weight=args.state_pos_weight,
        event_pos_weight=args.event_pos_weight,
        state_loss_weight=args.state_loss_weight,
        onset_loss_weight=args.onset_loss_weight,
        offset_loss_weight=args.offset_loss_weight,
        state_focal_gamma=args.state_focal_gamma,
        event_focal_gamma=args.event_focal_gamma,
        dice_weight=args.dice_weight,
        state_threshold=args.state_threshold,
        smooth_kernel_size=args.smooth_kernel_size,
        tune_decoder=not args.disable_decoder_tuning,
        no_filter=args.no_filter,
        target_accuracy=args.target_accuracy,
    )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    if args.mode == "train":
        train_pipeline(config)
        return
    if args.mode == "inspect":
        inspect_pipeline(config)
        return
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for evaluate and predict modes.")
    checkpoint_path = Path(args.checkpoint)
    if args.mode == "evaluate":
        output_dir = Path(args.output_dir) if args.output_dir else None
        evaluate_pipeline(checkpoint_path, args.split, output_dir=output_dir, record_name=args.record)
    else:
        output_dir = Path(args.output_dir) if args.output_dir else Path("predictions")
        predict_pipeline(checkpoint_path, args.split, output_dir=output_dir, record_name=args.record)


if __name__ == "__main__":
    main()
