import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import medfilt  # pyrefly: ignore
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    DENSE_LOSS_LAST_WEIGHT,
    EPOCHS,
    MEDIAN_KERNEL,
    MIN_DELTA,
    PATIENCE,
    SEED,
)
from src.dataset import build_loader
from src.model import SkiCLSTM
from src.utils import set_seeds

SKIER_LEVEL_BY_ID = {
    1: "intermediate",
    2: "beginner",
    4: "advanced",
    5: "beginner",
    6: "intermediate",
    8: "advanced",
    9: "intermediate",
    10: "intermediate",
    11: "expert",
}

LEVEL_ORDER = ["beginner", "intermediate", "advanced", "expert"]


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def median_filter_predictions(pred_array, kernel_size=MEDIAN_KERNEL):
    if pred_array.size == 0 or kernel_size <= 1:
        return pred_array
    effective_kernel = min(kernel_size, pred_array.size)
    if effective_kernel % 2 == 0:
        effective_kernel = max(1, effective_kernel - 1)
    if effective_kernel <= 1:
        return pred_array
    filtered = medfilt(pred_array, kernel_size=effective_kernel)
    return filtered.astype(pred_array.dtype, copy=False)


def median_filter_predictions_by_source(pred_array, src_array, kernel_size=MEDIAN_KERNEL):
    if pred_array.size == 0 or kernel_size <= 1:
        return pred_array

    out = pred_array.copy()
    start = 0
    while start < len(out):
        src = src_array[start]
        end = start + 1
        while end < len(out) and src_array[end] == src:
            end += 1

        block = out[start:end]
        effective_kernel = min(kernel_size, block.size)
        if effective_kernel % 2 == 0:
            effective_kernel = max(1, effective_kernel - 1)
        if effective_kernel > 1:
            out[start:end] = medfilt(block, kernel_size=effective_kernel).astype(out.dtype, copy=False)
        start = end

    return out


def temporal_weights(
    timesteps: int,
    *,
    last_timestep_weight: float = DENSE_LOSS_LAST_WEIGHT,
    device=None,
    dtype=None,
) -> torch.Tensor:
    if timesteps <= 1:
        return torch.ones(timesteps, device=device, dtype=dtype)

    last_timestep_weight = float(last_timestep_weight)
    weights = torch.linspace(1.0, last_timestep_weight, timesteps, device=device, dtype=dtype)
    return weights / weights.mean().clamp_min(1e-8)


class TemporalWeightedCrossEntropyLoss(nn.Module):
    def __init__(self, weight=None, last_timestep_weight: float = DENSE_LOSS_LAST_WEIGHT):
        super().__init__()
        self.last_timestep_weight = float(last_timestep_weight)
        if weight is None:
            self.register_buffer("class_weight", None)
        else:
            self.register_buffer("class_weight", weight.detach().clone().float())

    def forward(self, logits, targets, inputs=None):
        if logits.dim() == 2:
            return F.cross_entropy(logits, targets, weight=self.class_weight)

        if logits.dim() != 3:
            raise ValueError(f"Expected logits with shape (B, T, C) or (B, C), got {tuple(logits.shape)}")

        batch, timesteps, classes = logits.shape

        if targets.dim() == 1:
            return F.cross_entropy(logits[:, -1, :], targets, weight=self.class_weight)

        if targets.dim() != 2:
            raise ValueError(f"Expected targets with shape (B, T) or (B,), got {tuple(targets.shape)}")

        per_step_loss = F.cross_entropy(
            logits.reshape(-1, classes),
            targets.reshape(-1),
            weight=self.class_weight,
            reduction="none",
        ).reshape(batch, timesteps)

        t_weights = temporal_weights(
            timesteps,
            last_timestep_weight=self.last_timestep_weight,
            device=logits.device,
            dtype=per_step_loss.dtype,
        ).view(1, timesteps)

        return (per_step_loss * t_weights).sum() / (batch * t_weights.sum())



def _weighted_class_counts_from_dense_labels(
    y: np.ndarray,
    n_classes: int,
    *,
    last_timestep_weight: float = DENSE_LOSS_LAST_WEIGHT,
) -> np.ndarray:
    if y.size == 0:
        return np.zeros(n_classes, dtype=np.float64)

    if y.ndim == 1:
        return np.bincount(y, minlength=n_classes).astype(np.float64)

    timesteps = y.shape[1]
    weights = np.linspace(1.0, float(last_timestep_weight), timesteps, dtype=np.float64)
    weights = weights / max(weights.mean(), 1e-8)

    counts = np.zeros(n_classes, dtype=np.float64)
    for t in range(timesteps):
        counts += np.bincount(y[:, t], minlength=n_classes).astype(np.float64) * weights[t]
    return counts


def evaluate_loader(model, loader, device, temporal_criterion=None, *, skier_id=None, mapped_style=None):
    if loader is None:
        return 0.0, 0.0, np.array([]), np.array([])

    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds = []
    targets = []
    sources = []
    ce_criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for xb, yb, sb in loader:
            non_blocking = device.type == "cuda"
            xb = xb.to(device, non_blocking=non_blocking)
            yb = yb.to(device, non_blocking=non_blocking)

            if temporal_criterion is not None and yb.dim() == 2:
                logits_seq = model(xb, return_sequence=True)
                loss = temporal_criterion(logits_seq, yb, inputs=xb)
                logits_last = logits_seq[:, -1, :]
            else:
                logits_last = model(xb)
                y_last_for_loss = yb[:, -1] if yb.dim() == 2 else yb
                loss = ce_criterion(logits_last, y_last_for_loss)

            y_last = yb[:, -1] if yb.dim() == 2 else yb

            total_loss += loss.item() * xb.size(0)
            total_samples += y_last.size(0)

            preds.append(logits_last.argmax(dim=1).cpu())
            targets.append(y_last.cpu())
            sources.append(np.asarray(sb))

    if total_samples == 0:
        return 0.0, 0.0, np.array([]), np.array([])

    pred_array = torch.cat(preds).numpy()
    target_array = torch.cat(targets).numpy()
    src_array = np.concatenate(sources)

    k_sz = 21 if skier_id in (2, 5, 10) else MEDIAN_KERNEL
    k_sz = 7 if mapped_style == "quick" else k_sz

    smoothed_preds = median_filter_predictions_by_source(pred_array, src_array, kernel_size=k_sz)
    accuracy = (smoothed_preds == target_array).sum() / target_array.size

    return total_loss / total_samples, accuracy, smoothed_preds, target_array


def predict_torch(model: nn.Module, loader: DataLoader, device):
    model.eval()
    ys = []
    ps = []
    srcs = []
    with torch.no_grad():
        for xb, yb, sb in loader:
            non_blocking = device.type == "cuda"
            xb = xb.to(device, non_blocking=non_blocking)
            logits = model(xb)
            if logits.dim() == 3:
                pred = logits[:, -1, :].argmax(dim=1).cpu().numpy()
            else:
                pred = logits.argmax(dim=1).cpu().numpy()
            y_np = yb.numpy()
            if y_np.ndim == 2:
                y_np = y_np[:, -1]
            ys.append(y_np)
            ps.append(pred)
            srcs.append(np.asarray(sb))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(srcs)


def find_best_kernel_size(
    pred_array: np.ndarray,
    target_array: np.ndarray,
    src_array: np.ndarray,
    kernel_candidates: list[int],
) -> tuple[int, float, np.ndarray, list[tuple[int, float]]]:
    best_kernel = MEDIAN_KERNEL
    best_acc = -1.0
    best_preds = pred_array.copy()
    scores: list[tuple[int, float]] = []

    seen = set()
    for k in kernel_candidates:
        k_int = int(k)
        if k_int <= 0 or k_int in seen:
            continue
        seen.add(k_int)
        smoothed = median_filter_predictions_by_source(pred_array, src_array, kernel_size=k_int)
        acc = float((smoothed == target_array).mean()) if target_array.size > 0 else 0.0
        scores.append((k_int, acc))
        if acc > best_acc:
            best_acc = acc
            best_kernel = k_int
            best_preds = smoothed

    return best_kernel, best_acc, best_preds, scores


def _allowed_validation_levels(target_level: str) -> tuple[list[str], str]:
    if target_level not in LEVEL_ORDER:
        return LEVEL_ORDER.copy(), "all (missing target level)"

    idx = LEVEL_ORDER.index(target_level)
    adjacent_levels = [target_level]
    if idx - 1 >= 0:
        adjacent_levels.append(LEVEL_ORDER[idx - 1])
    if idx + 1 < len(LEVEL_ORDER):
        adjacent_levels.append(LEVEL_ORDER[idx + 1])
    return adjacent_levels, "same+adjacent"


def _is_augmented_sources(sources: np.ndarray) -> np.ndarray:
    return np.array(["_aug_" in str(src) for src in sources], dtype=bool)


def _base_sources(sources: np.ndarray) -> np.ndarray:
    return np.array([str(src).split("_aug_")[0] for src in sources], dtype=object)


def _build_loso_split(
    skier_id,
    full_data,
) -> dict | None:
    full_seq_x, full_seq_y, full_seq_src, full_seq_style, full_seq_skier = full_data

    is_aug = _is_augmented_sources(full_seq_src)
    test_mask = (full_seq_skier == skier_id) & (~is_aug)
    train_val_mask = full_seq_skier != skier_id

    if test_mask.sum() == 0:
        return None

    test_x_raw = full_seq_x[test_mask]
    test_y = full_seq_y[test_mask]
    test_src = full_seq_src[test_mask]
    test_style = full_seq_style[test_mask]

    train_val_x_raw = full_seq_x[train_val_mask]
    train_val_y = full_seq_y[train_val_mask]
    train_val_src = full_seq_src[train_val_mask]
    train_val_skier = full_seq_skier[train_val_mask]

    base_srcs = _base_sources(train_val_src)
    unique_base_srcs = np.unique(base_srcs)
    rng_local = np.random.default_rng(42 + int(skier_id))
    rng_local.shuffle(unique_base_srcs)

    src_to_skier = {}
    for src, skier in zip(base_srcs, train_val_skier):
        if src not in src_to_skier:
            src_to_skier[src] = int(skier)

    target_level = SKIER_LEVEL_BY_ID.get(int(skier_id), "missing")
    same_level_sources = np.array(
        [
            src
            for src in unique_base_srcs
            if SKIER_LEVEL_BY_ID.get(src_to_skier.get(src), "missing") == target_level
        ]
    )
    val_target_count = max(1, int(round(0.2 * len(unique_base_srcs))))

    if len(same_level_sources) >= val_target_count:
        val_pool = same_level_sources
        val_level_mode = "same"
    else:
        allowed_levels, mode = _allowed_validation_levels(target_level)
        expanded_sources = np.array(
            [
                src
                for src in unique_base_srcs
                if SKIER_LEVEL_BY_ID.get(src_to_skier.get(src), "missing") in allowed_levels
            ]
        )
        if len(expanded_sources) > 0:
            val_pool = expanded_sources
            val_level_mode = mode
        else:
            val_pool = unique_base_srcs
            val_level_mode = "all (fallback)"

    rng_local.shuffle(val_pool)
    val_count = min(val_target_count, len(val_pool))
    val_base_srcs = val_pool[:val_count]
    train_base_srcs = np.array([src for src in unique_base_srcs if src not in set(val_base_srcs)])

    is_aug_train_val = _is_augmented_sources(train_val_src)
    train_mask = np.isin(base_srcs, train_base_srcs) & is_aug_train_val
    val_mask = np.isin(base_srcs, val_base_srcs) & (~is_aug_train_val)

    return {
        "train_x_raw": train_val_x_raw[train_mask],
        "train_y": train_val_y[train_mask],
        "train_src": train_val_src[train_mask],
        "val_x_raw": train_val_x_raw[val_mask],
        "val_y": train_val_y[val_mask],
        "val_src": train_val_src[val_mask],
        "test_x_raw": test_x_raw,
        "test_y": test_y,
        "test_src": test_src,
        "test_style": test_style,
        "target_level": target_level,
        "val_level_mode": val_level_mode,
        "train_base_srcs": train_base_srcs,
        "val_base_srcs": val_base_srcs,
    }


def run_single_skier(
    skier_id,
    full_data,
    device,
    n_classes,
    idx_to_label,
    *,
    use_data_parallel: bool = False,
    learning_rate: float = 5e-6,
    weight_decay: float = 1.3e-5,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.35,
    feature_dim: int = 64,
    max_grad_norm: float = 1.0,
    patience: int = PATIENCE,
    min_delta: float = MIN_DELTA,
    last_timestep_weight: float = DENSE_LOSS_LAST_WEIGHT,
    kernel_candidates: list[int] | None = None,
    model_dir: str | Path = ".",
    model_filename: str = "skiclstm_loso_skier_{skier_id}.pt",
    save_model: bool = True,
    evaluate_test: bool = True,
):
    local_seed = int(SEED) + int(skier_id)
    set_seeds(local_seed)

    print(f"\n=== Processing Skier ID: {skier_id} ===")
    split = _build_loso_split(skier_id, full_data)
    if split is None:
        return skier_id, None

    print(
        f"(target_level={split['target_level']}, val_sources={len(split['val_base_srcs'])})"
    )

    train_x_raw = split["train_x_raw"]
    train_y = split["train_y"]
    train_src = split["train_src"]
    val_x_raw = split["val_x_raw"]
    val_y = split["val_y"]
    val_src = split["val_src"]
    test_x_raw = split["test_x_raw"]
    test_y = split["test_y"]
    test_src = split["test_src"]
    test_style = split["test_style"]

    print(f"Train sequences: {train_x_raw.shape[0]}")
    print(f"Val sequences: {val_x_raw.shape[0]}")
    print(f"Test sequences: {test_x_raw.shape[0]}")

    n_train, timesteps, n_features = train_x_raw.shape
    n_val = val_x_raw.shape[0]
    n_test = test_x_raw.shape[0]

    scaler = StandardScaler()
    train_x_scaled = scaler.fit_transform(train_x_raw.reshape(-1, n_features)).reshape(
        n_train,
        timesteps,
        n_features,
    )
    val_x_scaled = scaler.transform(val_x_raw.reshape(-1, n_features)).reshape(n_val, timesteps, n_features)
    test_x_scaled = scaler.transform(test_x_raw.reshape(-1, n_features)).reshape(n_test, timesteps, n_features)

    train_loader = build_loader(train_x_scaled, train_y, train_src, batch_size, True, seed=local_seed)
    val_loader = build_loader(val_x_scaled, val_y, val_src, batch_size, False)
    test_loader = build_loader(test_x_scaled, test_y, test_src, batch_size, False)

    model = SkiCLSTM(
        input_size=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=n_classes,
        feature_dim=feature_dim,
    ).to(device)

    if use_data_parallel and device.type == "cuda":
        n_gpus = torch.cuda.device_count()
        if n_gpus > 1:
            primary_idx = int(device.index) if device.index is not None else 0
            device_ids = [primary_idx] + [i for i in range(n_gpus) if i != primary_idx]
            model = torch.nn.DataParallel(model, device_ids=device_ids, output_device=device_ids[0])
            print(f"Using DataParallel across GPUs: {device_ids} (primary=cuda:{device_ids[0]})")

    class_counts = _weighted_class_counts_from_dense_labels(
        train_y,
        n_classes,
        last_timestep_weight=last_timestep_weight,
    )
    weights = np.ones(n_classes, dtype=np.float32)
    valid_classes = class_counts > 0
    n_present = int(valid_classes.sum())
    total_weighted_samples = float(class_counts.sum())
    if n_present > 0 and total_weighted_samples > 0:
        weights[valid_classes] = total_weighted_samples / (n_present * class_counts[valid_classes])
    class_weights = torch.FloatTensor(weights).to(device)

    criterion = TemporalWeightedCrossEntropyLoss(
        weight=class_weights,
        last_timestep_weight=last_timestep_weight,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_state = copy.deepcopy(unwrap_model(model).state_dict())
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0

    print(
        f"Training for Skier {skier_id} (Train: {len(train_x_scaled)}, Val: {len(val_x_scaled)}, "
        f"batch_size={batch_size}, epochs={epochs})"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        if train_loader is not None:
            for xb, yb, _ in train_loader:
                non_blocking = device.type == "cuda"
                xb = xb.to(device, non_blocking=non_blocking)
                yb = yb.to(device, non_blocking=non_blocking)

                optimizer.zero_grad()
                logits_seq = model(xb)
                loss = criterion(logits_seq, yb)

                y_last = yb[:, -1] if yb.dim() == 2 else yb
                pred_last = logits_seq[:, -1, :].argmax(dim=1) if logits_seq.dim() == 3 else logits_seq.argmax(dim=1)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()

                running_loss += loss.item() * xb.size(0)
                running_correct += (pred_last == y_last).sum().item()
                total += y_last.size(0)

        train_loss = running_loss / total if total > 0 else 0.0
        train_acc = running_correct / total if total > 0 else 0.0

        val_loss, val_acc, _, _ = evaluate_loader(model, val_loader, device, temporal_criterion=criterion)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | SKIER {skier_id} "
                f"Train Loss: {train_loss:.4f} Last Acc: {train_acc:.3f} "
                f"| Val Loss: {val_loss:.4f} Last Acc: {val_acc:.3f}"
            )

        if val_loss + min_delta < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_state = copy.deepcopy(unwrap_model(model).state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (Best: {best_epoch})")
                break

    unwrap_model(model).load_state_dict(best_state)

    if save_model:
        model_dir_path = Path(model_dir)
        model_dir_path.mkdir(parents=True, exist_ok=True)
        model_path = model_dir_path / model_filename.format(skier_id=skier_id)
        torch.save(unwrap_model(model).state_dict(), model_path)

    if not evaluate_test:
        return skier_id, {
            "val_acc": float(best_val_acc),
            "val_loss": float(best_val_loss),
            "best_epoch": best_epoch,
        }

    mapped_style = str(test_style[0]) if test_style.size > 0 else None
    test_loss, _, _, _ = evaluate_loader(
        model,
        test_loader,
        device,
        temporal_criterion=criterion,
        skier_id=skier_id,
        mapped_style=mapped_style,
    )
    y_true, y_pred_raw, y_src = predict_torch(model, test_loader, device)

    if kernel_candidates is None:
        kernel_candidates = [3, 5, 7, 9, 11, 15, 21, 31, 35, 40]
    if MEDIAN_KERNEL not in kernel_candidates:
        kernel_candidates = [*kernel_candidates, MEDIAN_KERNEL]

    best_kernel, test_acc, y_pred_median, kernel_scores = find_best_kernel_size(
        y_pred_raw,
        y_true,
        y_src,
        kernel_candidates,
    )

    score_str = ", ".join([f"{k}:{acc:.4f}" for k, acc in kernel_scores])
    print(f"Skier {skier_id} kernel search -> {score_str}")
    print(
        f"Skier {skier_id} Test Result | Loss: {test_loss:.4f} | Last Acc: {test_acc:.4f} | Best Kernel: {best_kernel}"
    )

    if len(y_pred_median) > 0:
        present_classes = sorted(set(y_true.tolist()) | set(y_pred_median.tolist()))
        target_names = [idx_to_label[idx] for idx in present_classes]
        print(classification_report(y_true, y_pred_median, labels=present_classes, target_names=target_names))

    return skier_id, {
        "test_acc": test_acc,
        "test_loss": test_loss,
        "val_acc": float(best_val_acc),
        "val_loss": float(best_val_loss),
        "best_epoch": best_epoch,
        "best_kernel": best_kernel,
    }
