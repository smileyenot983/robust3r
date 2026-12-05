"""Model adapter contract for Robust3R benchmark participants."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Protocol, Sequence


SUPPORTED_MODEL_UPDATE_TYPES = frozenset(
    {
        "cut3r",
        "ttt3r",
        "state_afg_img_ttt3r",
        "state_afg_pose_ttt3r",
    }
)


REQUIRED_PREDICTION_KEYS = frozenset(
    {"pts3d_in_self_view", "pts3d_in_other_view", "camera_pose"}
)


@dataclass
class AdapterOutput:
    views: Sequence[dict]
    predictions: Sequence[dict]


class BenchmarkAdapter(Protocol):
    def predict(self, batch: Sequence[dict]) -> AdapterOutput:
        """Run a scenario-transformed batch and return its canonical final pass."""

    def model_settings(self) -> dict:
        """Return the effective model settings used for this run."""


def move_batch_to_device(batch: Sequence[dict], device) -> None:
    ignore_keys = {"dataset", "label", "instance", "idx", "true_shape", "rng"}
    for view in batch:
        for name, value in list(view.items()):
            if name in ignore_keys:
                continue
            if isinstance(value, (tuple, list)):
                view[name] = [
                    x.to(device, non_blocking=True) if hasattr(x, "to") else x
                    for x in value
                ]
            elif hasattr(value, "to"):
                view[name] = value.to(device, non_blocking=True)


def bool_tensor_like(value: bool, reference):
    import torch

    return torch.full(
        reference.shape,
        bool(value),
        dtype=torch.bool,
        device=reference.device,
    )


def long_tensor_like(value: int, reference):
    import torch

    return torch.full(
        reference.shape,
        int(value),
        dtype=torch.long,
        device=reference.device,
    )


def apply_model_runtime_overrides(
    model: Any,
    *,
    model_update_type: str | None = None,
    afg_tau: float | None = None,
    afg_pose_tau: float | None = None,
) -> Any:
    if model_update_type is not None:
        if model_update_type not in SUPPORTED_MODEL_UPDATE_TYPES:
            raise ValueError(
                f"Unsupported model_update_type={model_update_type!r}; expected one of "
                f"{sorted(SUPPORTED_MODEL_UPDATE_TYPES)}"
            )
        if model_update_type == "state_afg_pose_ttt3r" and not bool(
            getattr(model, "pose_head_flag", False)
        ):
            raise ValueError("state_afg_pose_ttt3r requires a checkpoint with pose_head=True")
        model.model_update_type = model_update_type
    if afg_tau is not None:
        model.afg_tau = float(afg_tau)
    if afg_pose_tau is not None:
        model.afg_pose_tau = float(afg_pose_tau)
    return model


def validate_adapter_output(output: AdapterOutput, expected_views: int) -> AdapterOutput:
    if len(output.views) != expected_views or len(output.predictions) != expected_views:
        raise ValueError(
            "Adapter output length mismatch: "
            f"views={len(output.views)}, predictions={len(output.predictions)}, "
            f"expected={expected_views}"
        )
    for view_index, prediction in enumerate(output.predictions):
        missing = REQUIRED_PREDICTION_KEYS - set(prediction)
        if missing:
            raise KeyError(
                f"Adapter prediction {view_index} is missing keys {sorted(missing)}"
            )
    return output


def _validate_revisit(revisit: int) -> int:
    if isinstance(revisit, bool) or not isinstance(revisit, int) or revisit <= 0:
        raise ValueError(f"revisit must be a positive integer, got {revisit!r}")
    return revisit


def _repeat_views(batch: Sequence[dict], revisit: int) -> Sequence[dict]:
    """Repeat a transformed sequence without cloning its read-only tensors."""
    if revisit == 1:
        return batch
    return [
        dict(view)
        for _pass_index in range(revisit)
        for view in batch
    ]


class Blind3rAdapter:
    def __init__(
        self,
        model: Any,
        *,
        fast_inference: bool = False,
        fully_recurrent: bool = False,
        revisit: int = 1,
    ):
        self.model = model
        self.fast_inference = bool(fast_inference)
        self.fully_recurrent = bool(fully_recurrent)
        self.revisit = _validate_revisit(revisit)

    @classmethod
    def from_pretrained(
        cls,
        weights: str,
        device,
        *,
        model_update_type: str | None = None,
        afg_tau: float | None = None,
        afg_pose_tau: float | None = None,
        fast_inference: bool = False,
        fully_recurrent: bool = False,
        revisit: int = 1,
    ):
        if not weights:
            raise ValueError("Blind3r requires --weights")
        from dust3r.architectures.Blind3r import Blind3r

        model = Blind3r.from_pretrained(weights)
        apply_model_runtime_overrides(
            model,
            model_update_type=model_update_type,
            afg_tau=afg_tau,
            afg_pose_tau=afg_pose_tau,
        )
        model = model.to(device)
        model.eval()
        return cls(
            model,
            fast_inference=fast_inference,
            fully_recurrent=fully_recurrent,
            revisit=revisit,
        )

    def predict(self, batch: Sequence[dict]) -> AdapterOutput:
        inference_context = nullcontext()
        if self.fast_inference:
            from dust3r.inference import (
                annotate_blind3r_prior_presence,
                fast_inference_context,
            )

            annotate_blind3r_prior_presence(batch)
            inference_context = fast_inference_context(self.model)

        inference_batch = _repeat_views(batch, self.revisit)
        with inference_context:
            if self.fully_recurrent:
                predictions, views = self.model.forward_recurrent(
                    inference_batch, ret_state=False
                )
                normalized = AdapterOutput(views=views, predictions=predictions)
            else:
                output = self.model(inference_batch)
                normalized = AdapterOutput(
                    views=output.views, predictions=output.ress
                )
        validate_adapter_output(normalized, len(inference_batch))
        if self.revisit == 1:
            return normalized

        final_pass_start = (self.revisit - 1) * len(batch)
        final_output = AdapterOutput(
            views=normalized.views[final_pass_start:],
            predictions=normalized.predictions[final_pass_start:],
        )
        return validate_adapter_output(final_output, len(batch))

    def model_settings(self) -> dict:
        return {
            "model_update_type": self.model.model_update_type,
            "afg_tau": float(self.model.afg_tau),
            "afg_pose_tau": float(self.model.afg_pose_tau),
            "fast_inference": self.fast_inference,
            "fully_recurrent": self.fully_recurrent,
            "revisit": self.revisit,
        }


def create_adapter(
    model_name: str,
    weights: str,
    device,
    *,
    model_update_type: str | None = None,
    afg_tau: float | None = None,
    afg_pose_tau: float | None = None,
    fast_inference: bool = False,
    fully_recurrent: bool = False,
    revisit: int = 1,
) -> BenchmarkAdapter:
    if model_name.lower() != "blind3r":
        raise ValueError(
            f"Unsupported --model_name {model_name!r}; available adapters: Blind3r"
        )
    return Blind3rAdapter.from_pretrained(
        weights,
        device,
        model_update_type=model_update_type,
        afg_tau=afg_tau,
        afg_pose_tau=afg_pose_tau,
        fast_inference=fast_inference,
        fully_recurrent=fully_recurrent,
        revisit=revisit,
    )
