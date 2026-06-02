from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from src.model import SkiCLSTM


def resolve_device(device: Optional[torch.device | str] = None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def get_model_path(
    skier_id: int,
    model_dir: str | Path = ".",
    model_filename: str = "skiclstm_loso_skier_{skier_id}.pt",
) -> Path:
    return Path(model_dir) / model_filename.format(skier_id=skier_id)


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(key.startswith("module.") for key in state_dict):
        return state_dict
    return {key.replace("module.", "", 1): value for key, value in state_dict.items()}


def _infer_skiclstm_params(state_dict: dict[str, torch.Tensor]) -> dict[str, int]:
    inferred: dict[str, int] = {}

    calibration = state_dict.get("calibration.weight")
    if calibration is not None:
        inferred["input_size"] = int(calibration.shape[0])

    layer_indices: list[int] = []
    for key, value in state_dict.items():
        if not key.startswith("layers."):
            continue
        parts = key.split(".")
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        layer_indices.append(int(parts[1]))
        if key.endswith("weight_ih_l0") and "hidden_size" not in inferred:
            inferred["hidden_size"] = int(value.shape[0] // 4)
            inferred["feature_dim"] = int(value.shape[1])

    if layer_indices:
        inferred["num_layers"] = max(layer_indices) + 1

    classifier_weight = state_dict.get("classifier.3.weight")
    if classifier_weight is not None:
        inferred["num_classes"] = int(classifier_weight.shape[0])

    return inferred


def _validate_param(name: str, provided: Optional[int], inferred: Optional[int]) -> None:
    if provided is not None and inferred is not None and provided != inferred:
        raise ValueError(
            f"{name}={provided} does not match checkpoint value {inferred}. "
            "Pass the matching value or leave it as None to infer from the checkpoint."
        )


def load_skiclstm_model(
    model_path: str | Path,
    *,
    input_size: Optional[int] = None,
    n_classes: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    hidden_size: Optional[int] = None,
    num_layers: Optional[int] = None,
    feature_dim: Optional[int] = None,
    strict: bool = True,
) -> SkiCLSTM:
    resolved_device = resolve_device(device)
    state = torch.load(Path(model_path), map_location=resolved_device)
    if not isinstance(state, dict):
        raise TypeError("Expected a state_dict dictionary when loading the model checkpoint.")

    state = _strip_module_prefix(state)
    inferred = _infer_skiclstm_params(state)

    _validate_param("input_size", input_size, inferred.get("input_size"))
    _validate_param("n_classes", n_classes, inferred.get("num_classes"))
    _validate_param("hidden_size", hidden_size, inferred.get("hidden_size"))
    _validate_param("num_layers", num_layers, inferred.get("num_layers"))
    _validate_param("feature_dim", feature_dim, inferred.get("feature_dim"))

    resolved_input_size = input_size if input_size is not None else inferred.get("input_size")
    resolved_n_classes = n_classes if n_classes is not None else inferred.get("num_classes")
    resolved_hidden_size = hidden_size if hidden_size is not None else inferred.get("hidden_size", 128)
    resolved_num_layers = num_layers if num_layers is not None else inferred.get("num_layers", 2)
    resolved_feature_dim = feature_dim if feature_dim is not None else inferred.get("feature_dim", 64)

    if resolved_input_size is None or resolved_n_classes is None:
        raise ValueError("input_size and n_classes must be provided or inferred from the checkpoint.")

    model = SkiCLSTM(
        input_size=resolved_input_size,
        hidden_size=resolved_hidden_size,
        num_layers=resolved_num_layers,
        num_classes=resolved_n_classes,
        feature_dim=resolved_feature_dim,
    ).to(resolved_device)
    model.load_state_dict(state, strict=strict)
    model.eval()
    return model


def load_skiclstm_for_skier(
    skier_id: int,
    *,
    input_size: Optional[int] = None,
    n_classes: Optional[int] = None,
    model_dir: str | Path = ".",
    model_filename: str = "skiclstm_loso_skier_{skier_id}.pt",
    device: Optional[torch.device | str] = None,
    hidden_size: Optional[int] = None,
    num_layers: Optional[int] = None,
    feature_dim: Optional[int] = None,
    strict: bool = True,
) -> SkiCLSTM:
    model_path = get_model_path(
        skier_id,
        model_dir=model_dir,
        model_filename=model_filename,
    )
    return load_skiclstm_model(
        model_path,
        input_size=input_size,
        n_classes=n_classes,
        device=device,
        hidden_size=hidden_size,
        num_layers=num_layers,
        feature_dim=feature_dim,
        strict=strict,
    )
