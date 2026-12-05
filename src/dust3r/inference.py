import torch
from dust3r.utils.device import to_cpu
from dust3r.utils.misc import invalid_to_nans
from dust3r.utils.geometry import depthmap_to_pts3d, geotrf
from dust3r.architectures.Blind3r import Blind3r


from accelerate import Accelerator
import re
import math
import traceback
from contextlib import contextmanager, nullcontext

PRIOR_CASE_NAMES = {
    1: "clean",
    2: "mild",
    3: "strong",
    4: "wrong",
}

NON_TENSOR_VIEW_KEYS = {
    "dataset",
    "label",
    "instance",
    "idx",
    "true_shape",
    "rng",
    "pose_drift_mode",
    "depth_sparsify_mode",
    "_blind3r_prior_presence",
}

INFERENCE_PRECISIONS = ("fp32", "tf32", "bf16", "fp16")


def _device_type(device):
    if isinstance(device, torch.device):
        return device.type
    return torch.device(device).type


@contextmanager
def inference_precision_context(precision="fp32", device="cuda"):
    """Scope inference matmul/autocast settings and restore global state."""
    precision = str(precision).lower()
    if precision not in INFERENCE_PRECISIONS:
        raise ValueError(
            f"unsupported inference precision={precision!r}; "
            f"expected one of {INFERENCE_PRECISIONS}"
        )

    if _device_type(device) != "cuda":
        # TF32 is CUDA-only, and CPU autocast is deliberately not enabled here:
        # CPU fallback should retain the historical FP32 behavior.
        with nullcontext():
            yield
        return

    old_matmul_precision = torch.get_float32_matmul_precision()
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    autocast_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }.get(precision)
    try:
        if precision == "fp32":
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        else:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        with torch.amp.autocast(
            "cuda",
            enabled=autocast_dtype is not None,
            dtype=autocast_dtype,
        ):
            yield
    finally:
        torch.set_float32_matmul_precision(old_matmul_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32


def _raw_model(model):
    return model.module if hasattr(model, "module") else model


def annotate_blind3r_prior_presence(views):
    """Attach CPU branch metadata used by Blind3r's exact absent-prior skips."""
    if not views:
        return
    presence_keys = ("pose_present", "intrinsics_present", "depth_present")
    if any(key not in view for view in views for key in presence_keys):
        return

    # One device-to-host synchronization at most, rather than one `.item()` per
    # modality and frame when callers already supplied CUDA tensors.
    presence = torch.stack(
        [
            torch.stack([view[key].bool().reshape(-1).any() for key in presence_keys])
            for view in views
        ]
    ).detach().cpu().tolist()
    for view, values in zip(views, presence):
        view["_blind3r_prior_presence"] = tuple(bool(value) for value in values)


@contextmanager
def fast_inference_context(model, enabled=True):
    """Temporarily enable Blind3r's output-preserving inference shortcuts."""
    raw_model = _raw_model(model)
    if not enabled or not isinstance(raw_model, Blind3r):
        with nullcontext():
            yield
        return
    old_value = getattr(raw_model, "fast_inference", False)
    raw_model.fast_inference = True
    try:
        yield
    finally:
        raw_model.fast_inference = old_value


def _move_view_to_device(view, device, extra_ignore_keys=()):
    ignore_keys = NON_TENSOR_VIEW_KEYS | set(extra_ignore_keys)
    for name in view.keys():  # pseudo_focal
        if name in ignore_keys:
            continue
        if isinstance(view[name], tuple) or isinstance(view[name], list):
            view[name] = [x.to(device, non_blocking=True) for x in view[name]]
        else:
            view[name] = view[name].to(device, non_blocking=True)


def custom_sort_key(key):
    text = key.split("/")
    if len(text) > 1:
        text, num = text[0], text[-1]
        return (text, int(num))
    else:
        return (key, -1)


def merge_chunk_dict(old_dict, curr_dict, add_number):
    new_dict = {}
    for key, value in curr_dict.items():

        match = re.search(r"(\d+)$", key)
        if match:

            num_part = int(match.group()) + add_number

            new_key = re.sub(r"(\d+)$", str(num_part), key, 1)
            new_dict[new_key] = value
        else:
            new_dict[key] = value
    new_dict = old_dict | new_dict
    return {k: new_dict[k] for k in sorted(new_dict.keys(), key=custom_sort_key)}


def _append_ttt3r_beta_diagnostics(loss_details, update_values):
    beta_values = []
    effective_update_values = []
    for update_dict in update_values:
        if "ttt3r_beta" not in update_dict:
            continue
        beta = update_dict["ttt3r_beta"].detach().float()
        beta_values.append(beta.reshape(-1))
        if "did_update" in update_dict:
            did_update = update_dict["did_update"].detach().float().view(-1, 1)
            effective_update_values.append((beta * did_update).reshape(-1))

    if beta_values:
        loss_details["blind3r/ttt3r_beta_mean"] = torch.cat(beta_values).mean().item()
    if effective_update_values:
        loss_details["blind3r/ttt3r_effective_update_mean"] = (
            torch.cat(effective_update_values).mean().item()
        )
    return loss_details


def _flatten_afg_values(update_values, key):
    values = [
        update_dict[key].detach().reshape(-1).float()
        for update_dict in update_values
        if key in update_dict
    ]
    return torch.cat(values) if values else None


def _append_afg_mean(loss_details, update_values, key, log_key):
    values = _flatten_afg_values(update_values, key)
    if values is None:
        return

    loss_details[log_key] = values.mean().item()


def _append_afg_diagnostics(loss_details, update_values):
    for key, log_key in [
        ("afg_alpha", "blind3r/afg/alpha_mean"),
        ("afg_distance", "blind3r/afg/distance_mean"),
        ("afg_effective_update", "blind3r/afg/effective_update_mean"),
    ]:
        _append_afg_mean(loss_details, update_values, key, log_key)

    return loss_details


def _append_depth_cross_attn_diagnostics(loss_details, raw_model):
    if not hasattr(raw_model, "depth_cross_attn_values") or not raw_model.depth_cross_attn_values:
        return loss_details

    for key, log_key in [
        ("residual_norm", "blind3r/depth_cross_attn/residual_norm"),
        ("residual_ratio", "blind3r/depth_cross_attn/residual_ratio"),
        ("depth_present", "blind3r/depth_cross_attn/depth_present_rate"),
    ]:
        values = [
            entry[key].detach().view(-1).float()
            for entry in raw_model.depth_cross_attn_values
            if key in entry
        ]
        if values:
            loss_details[log_key] = torch.cat(values).mean().item()
    return loss_details


def _append_plucker_prior_diagnostics(loss_details, raw_model):
    if not hasattr(raw_model, "plucker_prior_values") or not raw_model.plucker_prior_values:
        return loss_details

    for key, log_key in [
        ("plucker_d_norm", "blind3r/prior_plucker/plucker_d_norm"),
        ("plucker_m_norm", "blind3r/prior_plucker/plucker_m_norm"),
        ("plucker_m_max", "blind3r/prior_plucker/plucker_m_max"),
        ("pose_scale_token_norm", "blind3r/prior_plucker/pose_scale_token_norm"),
    ]:
        values = [
            entry[key].detach().view(-1).float()
            for entry in raw_model.plucker_prior_values
            if key in entry
        ]
        if values:
            loss_details[log_key] = torch.cat(values).mean().item()
    return loss_details


def _append_pose_adaln_diagnostics(loss_details, raw_model):
    if not hasattr(raw_model, "pose_adaln_values") or not raw_model.pose_adaln_values:
        return loss_details

    for key, log_key in [
        ("shift_norm", "blind3r/pose_adaln/shift_norm"),
        ("scale_norm", "blind3r/pose_adaln/scale_norm"),
        ("present", "blind3r/pose_adaln/present_rate"),
    ]:
        values = [
            entry[key].detach().view(-1).float()
            for entry in raw_model.pose_adaln_values
            if key in entry
        ]
        if values:
            loss_details[log_key] = torch.cat(values).mean().item()
    return loss_details


def _prior_case_tensor(view, key, batch_size, device):
    case = view.get(key)
    if case is None:
        return None
    if not isinstance(case, torch.Tensor):
        case = torch.as_tensor(case, device=device)
    case = case.to(device=device, dtype=torch.long).view(-1)
    if case.numel() == 1 and batch_size > 1:
        case = case.expand(batch_size)
    return case


def _case_for_prior_name(view, name, batch_size, device):
    if name in ("rotation", "translation"):
        return _prior_case_tensor(view, "pose_prior_case", batch_size, device)
    if name == "intrinsics":
        return _prior_case_tensor(view, "intrinsics_prior_case", batch_size, device)
    if name in ("depth", "depth_scale"):
        return _prior_case_tensor(view, "depth_prior_case", batch_size, device)
    if name in ("plucker", "pose_scale"):
        pose_case = _prior_case_tensor(view, "pose_prior_case", batch_size, device)
        intr_case = _prior_case_tensor(view, "intrinsics_prior_case", batch_size, device)
        if pose_case is None:
            return intr_case
        if intr_case is None:
            return pose_case
        return torch.maximum(pose_case, intr_case.to(pose_case.device))
    return None


def _append_case_rates(loss_details, batch):
    case_keys = [
        ("pose", "pose_prior_case"),
        ("intrinsics", "intrinsics_prior_case"),
        ("depth", "depth_prior_case"),
    ]
    for label, key in case_keys:
        values = []
        for view in batch:
            case = view.get(key)
            if case is None:
                continue
            if not isinstance(case, torch.Tensor):
                case = torch.as_tensor(case)
            values.append(case.detach().view(-1).long())
        if not values:
            continue
        cases = torch.cat(values)
        for code, name in PRIOR_CASE_NAMES.items():
            loss_details[f"blind3r/prior_case/{label}/{name}_rate"] = (
                cases == code
            ).float().mean().item()
    return loss_details


def _append_prior_feedback_diagnostics(loss_details, raw_model, batch=None):
    if not hasattr(raw_model, "prior_feedback_values") or not raw_model.prior_feedback_values:
        return loss_details

    feedback_names = ["rotation", "translation", "intrinsics", "plucker", "depth"]
    feedback_stats = {name: [] for name in feedback_names}
    feedback_case_stats = {
        name: {case_name: [] for case_name in PRIOR_CASE_NAMES.values()}
        for name in feedback_names
    }
    per_name_counts = {name: 0 for name in feedback_names}
    per_name_layers = {}
    if batch is not None:
        for name in feedback_names:
            count = sum(1 for entry in raw_model.prior_feedback_values if name in entry)
            per_name_layers[name] = count // max(len(batch), 1) if count else 0

    for entry in raw_model.prior_feedback_values:
        for name in feedback_names:
            if name not in entry:
                continue
            per_sample_norm = entry[name].detach().view(-1).float()
            present = entry.get(f"{name}_present")
            if present is None:
                present = torch.ones_like(per_sample_norm, dtype=torch.bool)
            else:
                present = present.detach().view(-1).bool().to(per_sample_norm.device)
            if present.any():
                feedback_stats[name].append(per_sample_norm[present])

            if batch is None:
                per_name_counts[name] += 1
                continue
            layers_per_view = per_name_layers.get(name, 0)
            if layers_per_view <= 0:
                per_name_counts[name] += 1
                continue
            view_idx = min(per_name_counts[name] // layers_per_view, len(batch) - 1)
            current_view = batch[view_idx]
            case = _case_for_prior_name(
                current_view,
                name,
                per_sample_norm.shape[0],
                per_sample_norm.device,
            )
            if case is not None:
                case = case.to(per_sample_norm.device)
                for code, case_name in PRIOR_CASE_NAMES.items():
                    mask = (case == code) & present
                    if mask.any():
                        feedback_case_stats[name][case_name].append(per_sample_norm[mask])
            per_name_counts[name] += 1

    feedback_means = {}
    for name, values in feedback_stats.items():
        feedback_means[name] = torch.cat(values).mean().item() if values else 0.0
        loss_details[f"blind3r/feedback/{name}/norm_mean_present"] = feedback_means[name]
        for case_name, case_values in feedback_case_stats[name].items():
            if case_values:
                loss_details[f"blind3r/feedback/{name}/norm_{case_name}"] = (
                    torch.cat(case_values).mean().item()
                )

    total_feedback = sum(feedback_means.values())
    for name, mean_value in feedback_means.items():
        loss_details[f"blind3r/feedback/{name}/share"] = (
            mean_value / total_feedback if total_feedback > 0 else 0.0
        )
    return loss_details


def _append_blind3r_diagnostics(loss_details, raw_model, batch):
    if not isinstance(raw_model, Blind3r) or not getattr(
        raw_model, "collect_diagnostics", True
    ):
        return loss_details

    _append_case_rates(loss_details, batch)

    if hasattr(raw_model, "update_values") and raw_model.update_values:
        update_stats = {}
        for key in [
            "img_present",
            "pose_present",
            "intrinsics_present",
            "depth_present",
            "prior_present",
            "usable_input",
            "update_requested",
            "did_read",
            "did_update",
        ]:
            values = [
                update_dict[key].detach().view(-1).bool()
                for update_dict in raw_model.update_values
                if key in update_dict
            ]
            if values:
                update_stats[key] = torch.cat(values)

        img_present = update_stats.get("img_present")
        depth_present = update_stats.get("depth_present")
        did_read = update_stats.get("did_read")
        did_update = update_stats.get("did_update")
        usable_input = update_stats.get("usable_input")

        if img_present is not None:
            img_present_f = img_present.float()
            loss_details["blind3r/img_present_rate"] = img_present_f.mean().item()
            loss_details["blind3r/img_missing_rate"] = (1.0 - img_present_f).mean().item()
        for name in ["pose_present", "intrinsics_present", "depth_present"]:
            if name in update_stats:
                loss_details[f"blind3r/{name}_rate"] = update_stats[name].float().mean().item()
        if did_read is not None:
            loss_details["blind3r/read_rate"] = did_read.float().mean().item()
        if did_update is not None:
            loss_details["blind3r/write_rate"] = did_update.float().mean().item()
            loss_details["blind3r/update_rate"] = did_update.float().mean().item()
        if did_update is not None and img_present is not None:
            loss_details["blind3r/write_from_rgb_rate"] = (did_update & img_present).float().mean().item()
        if did_update is not None and img_present is not None and depth_present is not None:
            loss_details["blind3r/write_from_depth_only_rate"] = (
                did_update & (~img_present) & depth_present
            ).float().mean().item()
        if usable_input is not None:
            loss_details["blind3r/no_input_rate"] = (~usable_input).float().mean().item()
        if "update_requested" in update_stats and (~update_stats["update_requested"]).any():
            loss_details["blind3r/skipped_update_rate"] = (
                update_stats["usable_input"] & (~update_stats["update_requested"])
            ).float().mean().item()

        _append_ttt3r_beta_diagnostics(loss_details, raw_model.update_values)
        _append_afg_diagnostics(loss_details, raw_model.update_values)

    loss_details["blind3r/prior_fusion_is_additive"] = float(
        getattr(raw_model, "prior_fusion_mode", "additive") == "additive"
    )
    loss_details["blind3r/prior_fusion_is_additive_plucker"] = float(
        getattr(raw_model, "prior_fusion_mode", "additive") == "additive_plucker"
    )

    loss_details["blind3r/prior_feedback_is_encoder_xs"] = float(
        getattr(raw_model, "prior_feedback_mode", "none") == "encoder_xs"
    )
    loss_details["blind3r/prior_feedback_is_interleaved_xs"] = float(
        getattr(raw_model, "prior_feedback_mode", "none") == "interleaved_xs"
    )

    _append_depth_cross_attn_diagnostics(loss_details, raw_model)
    _append_plucker_prior_diagnostics(loss_details, raw_model)
    _append_pose_adaln_diagnostics(loss_details, raw_model)
    _append_prior_feedback_diagnostics(loss_details, raw_model, batch)

    if hasattr(raw_model, "adapter_values") and raw_model.adapter_values:
        gate_names = ["rotation", "translation", "intrinsics", "plucker", "pose_scale", "depth", "depth_scale"]
        adapter_stats = {n: [] for n in gate_names}
        adapter_case_stats = {
            n: {case_name: [] for case_name in PRIOR_CASE_NAMES.values()}
            for n in gate_names
        }
        num_views = len(batch)
        num_layers_per_view = len(raw_model.adapter_values) // max(num_views, 1)

        def check_mask_on(m, b_idx):
            if m is None:
                return False
            if isinstance(m, torch.Tensor):
                return m[b_idx].item() if m.ndim > 0 else m.item()
            return bool(m)

        for layer_idx, adapter_dict in enumerate(raw_model.adapter_values):
            view_idx = layer_idx // max(num_layers_per_view, 1)
            current_view = batch[min(view_idx, num_views - 1)]

            for name in gate_names:
                if name not in adapter_dict:
                    continue
                per_sample_norm = adapter_dict[name].view(-1).float()
                batch_size = per_sample_norm.shape[0]
                for b_i in range(batch_size):
                    if name in ("rotation", "translation"):
                        is_on = check_mask_on(current_view.get("pose_present"), b_i)
                    elif name == "intrinsics":
                        is_on = check_mask_on(current_view.get("intrinsics_present"), b_i)
                    elif name in ("plucker", "pose_scale"):
                        is_on = check_mask_on(adapter_dict.get(f"{name}_present"), b_i)
                        if f"{name}_present" not in adapter_dict:
                            is_on = True
                    else:
                        is_on = check_mask_on(current_view.get("depth_present"), b_i)
                    if is_on:
                        adapter_stats[name].append(per_sample_norm[b_i].detach().reshape(1))
                        case = _case_for_prior_name(
                            current_view,
                            name,
                            batch_size,
                            per_sample_norm.device,
                        )
                        if case is not None and b_i < case.numel():
                            case_code = int(case[b_i].item())
                            case_name = PRIOR_CASE_NAMES.get(case_code)
                            if case_name is not None:
                                adapter_case_stats[name][case_name].append(
                                    per_sample_norm[b_i].detach().reshape(1)
                                )

        adapter_means = {}
        for name, values in adapter_stats.items():
            adapter_means[name] = torch.cat(values).mean().item() if values else 0.0
            loss_details[f"blind3r/adapter/{name}/norm_mean_present"] = adapter_means[name]
            for case_name, case_values in adapter_case_stats[name].items():
                if case_values:
                    loss_details[f"blind3r/adapter/{name}/norm_{case_name}"] = (
                        torch.cat(case_values).mean().item()
                    )

        total_adapter = sum(adapter_means.values())
        for name, mean_value in adapter_means.items():
            loss_details[f"blind3r/adapter/{name}/share"] = (
                mean_value / total_adapter if total_adapter > 0 else 0.0
            )

    return loss_details


def _interleave_imgs(img1, img2):
    res = {}
    for key, value1 in img1.items():
        value2 = img2[key]
        if isinstance(value1, torch.Tensor):
            value = torch.stack((value1, value2), dim=1).flatten(0, 1)
        else:
            value = [x for pair in zip(value1, value2) for x in pair]
        res[key] = value
    return res


def make_batch_symmetric(batch):
    view1, view2 = batch
    view1, view2 = (_interleave_imgs(view1, view2), _interleave_imgs(view2, view1))
    return view1, view2


def loss_of_one_batch(
    batch,
    model,
    criterion,
    accelerator: Accelerator,
    symmetrize_batch=False,
    use_amp=False,
    ret=None,
    img_mask=None,
    inference=False,
    lambda_reg=0.01,
):
    if len(batch) > 2:
        assert (
            symmetrize_batch is False
        ), "cannot symmetrize batch with more than 2 views"
    if symmetrize_batch:
        batch = make_batch_symmetric(batch)


    def check_tensor(t, name):
        if torch.isnan(t).any():
            print(f"[model output]NaN detected in {name}")
            return True
        if torch.isinf(t).any():
            print(f"[model output]Inf detected in {name}")
            return True
        print(f"[check_tensor] {name} is ok")
        print(f"[check_tensor] {name} |  torch.min(t): {torch.min(t)}")
        print(f"[check_tensor] {name} |  torch.max(t): {torch.max(t)}")
        return False

    for view in batch:
        _move_view_to_device(view, accelerator.device)

    with torch.amp.autocast(
        "cuda",
        enabled=(not inference) and use_amp,
        dtype=torch.bfloat16,
    ):
        if inference:
            output, state_args = model(batch, ret_state=True)
            preds, batch = output.ress, output.views
            result = dict(views=batch, pred=preds)
            return result[ret] if ret else result, state_args
        else:
            output = model(batch)
            preds, batch = output.ress, output.views

        with torch.amp.autocast("cuda", enabled=False):

            loss = criterion(batch, preds) if criterion is not None else None
            gate_names = ["rotation", "translation", "intrinsics", "plucker", "pose_scale", "depth", "depth_scale"]

            raw_model = model.module if hasattr(model, "module") else model
            if (
                loss is not None
                and not inference
                and getattr(raw_model, "collect_diagnostics", True)
            ):

                loss_val, loss_details = loss
                is_blind3r = isinstance(raw_model, Blind3r)

                # raw_model = model.module if hasattr(model, "module") else model

                final_reg_component = torch.tensor(0.0, device=loss_val.device)

                if hasattr(raw_model, "gate_values") and raw_model.gate_values:
                    gate_stats = {n: [] for n in gate_names}
                    
                    # 1. Map layers back to their specific views
                    num_views = len(batch)
                    num_layers_per_view = len(raw_model.gate_values) // num_views
                    
                    for layer_idx, gate_dict in enumerate(raw_model.gate_values):
                        # Find which view in the batch this layer was processing
                        view_idx = layer_idx // num_layers_per_view
                        current_view = batch[view_idx]
                        
                        for name in gate_names:
                            if name not in gate_dict:
                                continue
                                
                            raw_val = gate_dict[name] # Shape [Batch_Size, N, 1]
                            batch_size = raw_val.shape[0] 
                            
                            # Helper to safely extract boolean/tensor masks
                            def check_mask_on(m, b_idx):
                                if m is None: return False
                                if isinstance(m, torch.Tensor):
                                    return m[b_idx].item() if m.ndim > 0 else m.item()
                                return bool(m)

                            # 2. Iterate over actual batch elements
                            for b_i in range(batch_size): 
                                if name in ("rotation", "translation"):
                                    is_on = check_mask_on(current_view.get("pose_present"), b_i)
                                elif name == "intrinsics":
                                    is_on = check_mask_on(current_view.get("intrinsics_present"), b_i)
                                elif name in ("plucker", "pose_scale"):
                                    is_on = True
                                else:
                                    is_on = check_mask_on(current_view.get("depth_present"), b_i)
                                
                                if is_on:
                                    # 3. Append the RAW spatial tensor (flattened), NOT the mean.
                                    # This ensures our min/max calculations capture the true extremes.
                                    gate_stats[name].append(raw_val[b_i].detach().reshape(-1))

                    # 4. Concatenate and log true global stats
                    for name in gate_stats.keys():
                        if len(gate_stats[name]) > 0:
                            all_vals = torch.cat(gate_stats[name]) # Flattens all valid spatial patches together
                            loss_details[f"gate_val/{name}/mean"] = all_vals.mean().item()
                            loss_details[f"gate_val/{name}/min"] = all_vals.min().item()
                            loss_details[f"gate_val/{name}/max"] = all_vals.max().item()

                if is_blind3r and hasattr(raw_model, "update_values") and raw_model.update_values:
                    update_stats = {}
                    for key in [
                        "img_present",
                        "pose_present",
                        "intrinsics_present",
                        "depth_present",
                        "prior_present",
                        "usable_input",
                        "update_requested",
                        "did_read",
                        "did_update",
                    ]:
                        values = [
                            update_dict[key].detach().view(-1).bool()
                            for update_dict in raw_model.update_values
                            if key in update_dict
                        ]
                        if values:
                            update_stats[key] = torch.cat(values)

                    img_present = update_stats.get("img_present")
                    depth_present = update_stats.get("depth_present")
                    did_read = update_stats.get("did_read")
                    did_update = update_stats.get("did_update")
                    usable_input = update_stats.get("usable_input")

                    if img_present is not None:
                        img_present_f = img_present.float()
                        loss_details["blind3r/img_present_rate"] = img_present_f.mean().item()
                        loss_details["blind3r/img_missing_rate"] = (1.0 - img_present_f).mean().item()
                    for name in ["pose_present", "intrinsics_present", "depth_present"]:
                        if name in update_stats:
                            loss_details[f"blind3r/{name}_rate"] = update_stats[name].float().mean().item()
                    if did_read is not None:
                        loss_details["blind3r/read_rate"] = did_read.float().mean().item()
                    if did_update is not None:
                        loss_details["blind3r/write_rate"] = did_update.float().mean().item()
                        loss_details["blind3r/update_rate"] = did_update.float().mean().item()
                    if did_update is not None and img_present is not None:
                        loss_details["blind3r/write_from_rgb_rate"] = (did_update & img_present).float().mean().item()
                    if did_update is not None and img_present is not None and depth_present is not None:
                        loss_details["blind3r/write_from_depth_only_rate"] = (
                            did_update & (~img_present) & depth_present
                        ).float().mean().item()
                    if usable_input is not None:
                        loss_details["blind3r/no_input_rate"] = (~usable_input).float().mean().item()
                    if "update_requested" in update_stats and (~update_stats["update_requested"]).any():
                        loss_details["blind3r/skipped_update_rate"] = (
                            update_stats["usable_input"] & (~update_stats["update_requested"])
                        ).float().mean().item()

                    _append_ttt3r_beta_diagnostics(loss_details, raw_model.update_values)
                    _append_afg_diagnostics(loss_details, raw_model.update_values)

                # if is_blind3r and hasattr(raw_model, "fimg_window_values") and raw_model.fimg_window_values:
                #     fimg_delta_ratios = [
                #         entry["delta_ratio"].detach().view(-1).float()
                #         for entry in raw_model.fimg_window_values
                #         if entry.get("cache_present", False) and "delta_ratio" in entry
                #     ]
                #     fimg_cache_reads = [
                #         entry["cache_read"].detach().view(-1).float()
                #         for entry in raw_model.fimg_window_values
                #         if "cache_read" in entry
                #     ]
                #     if fimg_delta_ratios:
                #         loss_details["blind3r/fimg_window_delta_ratio"] = torch.cat(fimg_delta_ratios).mean().item()
                #     else:
                #         loss_details["blind3r/fimg_window_delta_ratio"] = 0.0
                #     if fimg_cache_reads:
                #         loss_details["blind3r/fimg_cache_read_rate"] = torch.cat(fimg_cache_reads).mean().item()

                if is_blind3r:

                    # fimg_fusion_mode = getattr(raw_model, "fimg_fusion_mode", "final")
                    # loss_details["blind3r/fimg_fusion_is_final"] = float(fimg_fusion_mode == "final")
                    # loss_details["blind3r/fimg_fusion_is_pre_decoder"] = float(fimg_fusion_mode == "pre_decoder")
                    # loss_details["blind3r/fimg_fusion_is_mid_decoder"] = float(fimg_fusion_mode == "mid_decoder")
                    
                    loss_details["blind3r/prior_fusion_is_additive"] = float(
                        getattr(raw_model, "prior_fusion_mode", "additive") == "additive"
                    )
                    loss_details["blind3r/prior_fusion_is_additive_plucker"] = float(
                        getattr(raw_model, "prior_fusion_mode", "additive") == "additive_plucker"
                    )
                    loss_details["blind3r/prior_fusion_is_additive_plucker_depth_cross"] = float(
                        getattr(raw_model, "prior_fusion_mode", "additive") == "additive_plucker_depth_cross"
                    )
                    loss_details["blind3r/prior_fusion_is_additive_plucker_pose_adaln"] = float(
                        getattr(raw_model, "prior_fusion_mode", "additive") == "additive_plucker_pose_adaln"
                    )
                    loss_details["blind3r/prior_fusion_is_additive_pose_adaln"] = float(
                        getattr(raw_model, "prior_fusion_mode", "additive") == "additive_pose_adaln"
                    )
                    loss_details["blind3r/prior_feedback_is_encoder_xs"] = float(
                        getattr(raw_model, "prior_feedback_mode", "none") == "encoder_xs"
                    )
                    loss_details["blind3r/prior_feedback_is_interleaved_xs"] = float(
                        getattr(raw_model, "prior_feedback_mode", "none") == "interleaved_xs"
                    )
                    _append_depth_cross_attn_diagnostics(loss_details, raw_model)
                    _append_plucker_prior_diagnostics(loss_details, raw_model)
                    _append_pose_adaln_diagnostics(loss_details, raw_model)
                    _append_prior_feedback_diagnostics(loss_details, raw_model, batch)

                if is_blind3r and hasattr(raw_model, "adapter_values") and raw_model.adapter_values:
                    adapter_stats = {n: [] for n in gate_names}
                    num_views = len(batch)
                    num_layers_per_view = len(raw_model.adapter_values) // max(num_views, 1)

                    def check_mask_on(m, b_idx):
                        if m is None:
                            return False
                        if isinstance(m, torch.Tensor):
                            return m[b_idx].item() if m.ndim > 0 else m.item()
                        return bool(m)

                    for layer_idx, adapter_dict in enumerate(raw_model.adapter_values):
                        view_idx = layer_idx // max(num_layers_per_view, 1)
                        current_view = batch[min(view_idx, num_views - 1)]

                        for name in gate_names:
                            if name not in adapter_dict:
                                continue
                            per_sample_norm = adapter_dict[name].view(-1).float()
                            batch_size = per_sample_norm.shape[0]
                            for b_i in range(batch_size):
                                if name in ("rotation", "translation"):
                                    is_on = check_mask_on(current_view.get("pose_present"), b_i)
                                elif name == "intrinsics":
                                    is_on = check_mask_on(current_view.get("intrinsics_present"), b_i)
                                elif name in ("plucker", "pose_scale"):
                                    is_on = check_mask_on(adapter_dict.get(f"{name}_present"), b_i)
                                    if f"{name}_present" not in adapter_dict:
                                        is_on = True
                                else:
                                    is_on = check_mask_on(current_view.get("depth_present"), b_i)
                                if is_on:
                                    adapter_stats[name].append(per_sample_norm[b_i].detach().reshape(1))

                    adapter_means = {}
                    for name, values in adapter_stats.items():
                        if values:
                            adapter_means[name] = torch.cat(values).mean()
                        else:
                            adapter_means[name] = torch.tensor(0.0, device=loss_val.device)
                        loss_details[f"blind3r/adapter/{name}/norm_mean_present"] = adapter_means[name].item()

                    total_adapter = sum(adapter_means.values(), torch.tensor(0.0, device=loss_val.device))
                    for name, mean_value in adapter_means.items():
                        share = mean_value / total_adapter.clamp_min(1e-12)
                        if total_adapter.item() <= 0:
                            share = torch.tensor(0.0, device=loss_val.device)
                        loss_details[f"blind3r/adapter/{name}/share"] = share.item()

                if is_blind3r:
                    _append_blind3r_diagnostics(loss_details, raw_model, batch)

                if (not is_blind3r) and hasattr(raw_model, "adapter_values") and raw_model.adapter_values:
                    adapter_stats = {n: [] for n in gate_names}
                    num_views = len(batch)
                    num_layers_per_view = len(raw_model.adapter_values) // num_views

                    for layer_idx, adapter_dict in enumerate(raw_model.adapter_values):
                        view_idx = layer_idx // num_layers_per_view
                        current_view = batch[view_idx]

                        def check_mask_on(m, b_idx):
                            if m is None:
                                return False
                            if isinstance(m, torch.Tensor):
                                return m[b_idx].item() if m.ndim > 0 else m.item()
                            return bool(m)

                        for name in gate_names:
                            if name not in adapter_dict:
                                continue
                            per_sample_norm = adapter_dict[name].view(-1).float()
                            batch_size = per_sample_norm.shape[0]
                            for b_i in range(batch_size):
                                if name in ("rotation", "translation"):
                                    is_on = check_mask_on(current_view.get("pose_present"), b_i)
                                elif name == "intrinsics":
                                    is_on = check_mask_on(current_view.get("intrinsics_present"), b_i)
                                elif name in ("plucker", "pose_scale"):
                                    is_on = check_mask_on(adapter_dict.get(f"{name}_present"), b_i)
                                    if f"{name}_present" not in adapter_dict:
                                        is_on = True
                                else:
                                    is_on = check_mask_on(current_view.get("depth_present"), b_i)
                                if is_on:
                                    adapter_stats[name].append(per_sample_norm[b_i].detach().reshape(1))

                    for name, values in adapter_stats.items():
                        if values:
                            all_vals = torch.cat(values)
                            loss_details[f"adapter/{name}/norm_mean"] = all_vals.mean().item()

                if not is_blind3r:
                    prior_specs = [
                        ("rotation", "pose_present"),
                        ("translation", "pose_present"),
                        ("intrinsics", "intrinsics_present"),
                        ("depth", "depth_present"),
                    ]
                    for name, present_key in prior_specs:
                        present_vals = []
                        for view in batch:
                            if present_key not in view:
                                continue
                            present = view[present_key].view(-1).float()
                            present_vals.append(present)

                        if present_vals:
                            present_all = torch.cat(present_vals)
                            loss_details[f"prior/{name}/present_rate"] = present_all.mean().item()

                # weighted_reg_loss = lambda_reg * final_reg_component
                # loss_val = loss_val + weighted_reg_loss

                loss = (loss_val, loss_details)


        if not math.isfinite(float(loss[0])):

            print(f"loss not finite, check model outputs")
            rank = os.environ.get("RANK", "unknown")
            local_rank = os.environ.get("LOCAL_RANK", "unknown")
            diag_path = f"nonfinite_inference_batch_rank{rank}_local{local_rank}.pth"

            for i in range(len(preds)):
                for name in preds[i]:
                    if isinstance(preds[i][name], torch.Tensor):
                        if check_tensor(preds[i][name], name):

                            print(f"error in i: {i} name: {name}")
                            torch.save(preds, "nan_inputs.pth")
                            torch.save(model.state_dict(), "nan_model_weights.pth")


            error_in_batch = False

            print(f"loss not finite, check model inputs")
            for idx, view_i in enumerate(batch):
                for key in view_i:
                    if isinstance(view_i[key], torch.Tensor):
                        if check_tensor(view_i[key], f"batch[{key}]"):
                            print(f"error in {key}")
                            error_in_batch = True
                        
                    if error_in_batch:
                        torch.save(
                            {
                                "batch": batch,
                                "preds": preds,
                                "loss": loss,
                                "rank": rank,
                                "local_rank": local_rank,
                            },
                            diag_path,
                        )
                        raise RuntimeError(
                            "Non-finite inference loss with invalid input tensor on "
                            f"rank={rank} local_rank={local_rank}; "
                            f"saved diagnostic batch to {diag_path}"
                        )

            torch.save(
                {
                    "batch": batch,
                    "preds": preds,
                    "loss": loss,
                    "rank": rank,
                    "local_rank": local_rank,
                },
                diag_path,
            )
            raise RuntimeError(
                f"Non-finite inference loss on rank={rank} local_rank={local_rank}; "
                f"saved diagnostic batch to {diag_path}"
            )

    result = dict(views=batch, pred=preds, loss=loss)
    return result[ret] if ret else result


def loss_of_one_batch_tbptt(
    batch, # LENGTH OF BATCH = LENGTH OF SEQUENCE, EVERY BATCH CONTAINS N parallel sequences(real batches) 
    model,
    criterion,
    chunk_size, # chunk_size corresponds to batch size
    loss_scaler,
    optimizer,
    accelerator: Accelerator,
    log_writer=None,
    symmetrize_batch=False,
    use_amp=False,
    ret=None,
    img_mask=None,
    inference=False,
):

    if len(batch) > 2:
        assert (
            symmetrize_batch is False
        ), "cannot symmetrize batch with more than 2 views"
    if symmetrize_batch:
        batch = make_batch_symmetric(batch)
    all_preds = []
    all_loss = 0.0
    all_loss_details = {}
    with torch.amp.autocast(
        "cuda",
        enabled=(not inference) and use_amp,
        dtype=torch.bfloat16,
    ):

        raw_model = accelerator.unwrap_model(model)
        with torch.no_grad():
            (feat, pos, shape), (
                init_state_feat,
                init_mem,
                state_feat,
                state_pos,
                mem,
            ) = raw_model._forward_encoder(batch)
        feat = [f.detach() for f in feat]
        pos = [p.detach() for p in pos]
        shape = [s.detach() for s in shape]
        init_state_feat = init_state_feat.detach()
        init_mem = init_mem.detach()

        # sequence length is split into chunks
        for chunk_id in range((len(batch) - 1) // chunk_size + 1):
            preds = []
            chunk = []
            state_feat = state_feat.detach()
            state_pos = state_pos.detach()
            mem = mem.detach()
            if hasattr(raw_model, "_detach_long_context_cache"):
                raw_model._detach_long_context_cache()
            if chunk_id < ((len(batch) - 1) // chunk_size + 1) - 4:
                with torch.no_grad():
                    for in_chunk_idx in range(chunk_size):
                        i = chunk_id * chunk_size + in_chunk_idx
                        if i >= len(batch):
                            break
                        res, (state_feat, mem) = raw_model._forward_decoder_step(
                            batch,
                            i,
                            feat_i=feat[i],
                            pos_i=pos[i],
                            shape_i=shape[i],
                            init_state_feat=init_state_feat,
                            init_mem=init_mem,
                            state_feat=state_feat,
                            state_pos=state_pos,
                            mem=mem,
                        )
                        preds.append(res)
                        all_preds.append({k: v.detach() for k, v in res.items()})
                        chunk.append(batch[i])
                with torch.amp.autocast("cuda", enabled=False):
                    loss, loss_details = (
                        criterion(chunk, preds, camera1=batch[0]["camera_pose"])
                        if criterion is not None
                        else None
                    )
                    all_loss += float(loss)
                    all_loss_details = merge_chunk_dict(
                        all_loss_details, loss_details, chunk_id * chunk_size
                    )
                    del loss
            else:
                for in_chunk_idx in range(chunk_size):
                    i = chunk_id * chunk_size + in_chunk_idx
                    if i >= len(batch):
                        break
                    res, (state_feat, mem) = raw_model._forward_decoder_step(
                        batch,
                        i,
                        feat_i=feat[i],
                        pos_i=pos[i],
                        shape_i=shape[i],
                        init_state_feat=init_state_feat,
                        init_mem=init_mem,
                        state_feat=state_feat,
                        state_pos=state_pos,
                        mem=mem,
                    )
                    preds.append(res)
                    all_preds.append({k: v.detach() for k, v in res.items()})
                    chunk.append(batch[i])
                with torch.amp.autocast("cuda", enabled=False):
                    loss, loss_details = (
                        criterion(chunk, preds, camera1=batch[0]["camera_pose"])
                        if criterion is not None
                        else None
                    )


                    all_loss += float(loss)
                    all_loss_details = merge_chunk_dict(
                        all_loss_details, loss_details, chunk_id * chunk_size
                    )
                    try:
                        loss_scaler(
                            loss,
                            optimizer,
                            parameters=model.parameters(),
                            update_grad=True,
                            clip_grad=1.0,
                        )
                        

                    except RuntimeError as e:
                        print("!!! Anomaly detected during backward. Full traceback follows:")
                        traceback.print_exc()
                        raise
                    optimizer.zero_grad()
                    del loss
    if not inference:
        all_loss_details = _append_blind3r_diagnostics(all_loss_details, raw_model, batch)
    result = dict(
        views=batch,
        pred=all_preds,
        loss=(all_loss / ((len(batch) - 1) // chunk_size + 1), all_loss_details),
        already_backprop=True,
    )
    return result[ret] if ret else result


@torch.inference_mode()
def inference(
    groups,
    model,
    device,
    verbose=True,
    depth=False,
    *,
    precision="fp32",
    return_cpu=True,
):
    if isinstance(_raw_model(model), Blind3r):
        annotate_blind3r_prior_presence(groups)
    for view in groups:
        _move_view_to_device(view, device)

    if verbose:
        print(f">> Inference with model on {len(groups)} image/raymaps")

    with fast_inference_context(model), inference_precision_context(precision, device):
        output, state_args = model(groups, ret_state=True)
        res = dict(views=output.views, pred=output.ress)
    result = to_cpu(res) if return_cpu else res
    return result, state_args


@torch.inference_mode()
def inference_step(
    view,
    state_args,
    model,
    device,
    verbose=True,
    *,
    precision="fp32",
    return_cpu=True,
):
    if isinstance(_raw_model(model), Blind3r):
        annotate_blind3r_prior_presence([view])
    _move_view_to_device(view, device, extra_ignore_keys=("depthmap",))

    with fast_inference_context(model), inference_precision_context(precision, device):
        state_feat, state_pos, init_state_feat, mem, init_mem = state_args
        pred, _ = model.inference_step(
            view, state_feat, state_pos, init_state_feat, mem, init_mem
        )

    res = dict(pred=pred)
    result = to_cpu(res) if return_cpu else res
    return result


@torch.inference_mode()
def inference_recurrent(
    groups,
    model,
    device,
    verbose=True,
    *,
    precision="fp32",
    return_cpu=True,
):
    if isinstance(_raw_model(model), Blind3r):
        annotate_blind3r_prior_presence(groups)
    for view in groups:
        _move_view_to_device(view, device, extra_ignore_keys=("depthmap",))

    if verbose:
        print(f">> Inference with model on {len(groups)} image/raymaps")

    with fast_inference_context(model), inference_precision_context(precision, device):
        preds, batch, state_args = model.forward_recurrent(
            groups, device, ret_state=True
        )
        res = dict(views=batch, pred=preds)
    result = to_cpu(res) if return_cpu else res
    return result, state_args


def check_if_same_size(pairs):
    shapes1 = [img1["img"].shape[-2:] for img1, img2 in pairs]
    shapes2 = [img2["img"].shape[-2:] for img1, img2 in pairs]
    return all(shapes1[0] == s for s in shapes1) and all(
        shapes2[0] == s for s in shapes2
    )


def get_pred_pts3d(gt, pred, use_pose=False, inplace=False):
    if "depth" in pred and "pseudo_focal" in pred:
        try:
            pp = gt["camera_intrinsics"][..., :2, 2]
        except KeyError:
            pp = None
        pts3d = depthmap_to_pts3d(**pred, pp=pp)

    elif "pts3d" in pred:

        pts3d = pred["pts3d"]

    elif "pts3d_in_other_view" in pred:

        assert use_pose is True
        return (
            pred["pts3d_in_other_view"]
            if inplace
            else pred["pts3d_in_other_view"].clone()
        )

    if use_pose:
        camera_pose = pred.get("camera_pose")
        assert camera_pose is not None
        pts3d = geotrf(camera_pose, pts3d)

    return pts3d


def find_opt_scaling(
    gt_pts1,
    gt_pts2,
    pr_pts1,
    pr_pts2=None,
    fit_mode="weiszfeld_stop_grad",
    valid1=None,
    valid2=None,
):
    assert gt_pts1.ndim == pr_pts1.ndim == 4
    assert gt_pts1.shape == pr_pts1.shape
    if gt_pts2 is not None:
        assert gt_pts2.ndim == pr_pts2.ndim == 4
        assert gt_pts2.shape == pr_pts2.shape

    nan_gt_pts1 = invalid_to_nans(gt_pts1, valid1).flatten(1, 2)
    nan_gt_pts2 = (
        invalid_to_nans(gt_pts2, valid2).flatten(1, 2) if gt_pts2 is not None else None
    )

    pr_pts1 = invalid_to_nans(pr_pts1, valid1).flatten(1, 2)
    pr_pts2 = (
        invalid_to_nans(pr_pts2, valid2).flatten(1, 2) if pr_pts2 is not None else None
    )

    all_gt = (
        torch.cat((nan_gt_pts1, nan_gt_pts2), dim=1)
        if gt_pts2 is not None
        else nan_gt_pts1
    )
    all_pr = torch.cat((pr_pts1, pr_pts2), dim=1) if pr_pts2 is not None else pr_pts1

    dot_gt_pr = (all_pr * all_gt).sum(dim=-1)
    dot_gt_gt = all_gt.square().sum(dim=-1)

    if fit_mode.startswith("avg"):

        scaling = dot_gt_pr.nanmean(dim=1) / dot_gt_gt.nanmean(dim=1)
    elif fit_mode.startswith("median"):
        scaling = (dot_gt_pr / dot_gt_gt).nanmedian(dim=1).values
    elif fit_mode.startswith("weiszfeld"):

        scaling = dot_gt_pr.nanmean(dim=1) / dot_gt_gt.nanmean(dim=1)

        for iter in range(10):

            dis = (all_pr - scaling.view(-1, 1, 1) * all_gt).norm(dim=-1)

            w = dis.clip_(min=1e-8).reciprocal()

            scaling = (w * dot_gt_pr).nanmean(dim=1) / (w * dot_gt_gt).nanmean(dim=1)
    else:
        raise ValueError(f"bad {fit_mode=}")

    if fit_mode.endswith("stop_grad"):
        scaling = scaling.detach()

    scaling = scaling.clip(min=1e-3)

    return scaling
