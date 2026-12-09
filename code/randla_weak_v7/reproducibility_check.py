"""V7-A 两次独立初始化的 20 步重复性验收。"""
import hashlib
import traceback
import warnings
import torch


def tensor_sha256(named):
    # 哈希同时包含名称、类型、形状和实际 CPU 字节。
    signature = hashlib.sha256()
    for name, tensor in named:
        cpu = tensor.detach().cpu().contiguous()
        signature.update(repr((name, str(cpu.dtype), tuple(cpu.shape))).encode())
        signature.update(cpu.numpy().tobytes())
    return signature.hexdigest()


def inputs_sha256(inputs, orig_idx):
    tensors = [("orig_idx", torch.from_numpy(orig_idx))]
    for field, value in inputs.items():
        if isinstance(value, list):
            tensors.extend((f"{field}/{i}", t) for i, t in enumerate(value))
        else:
            tensors.append((field, value))
    return tensor_sha256(tensors)


def supervision_sha256(target, weights):
    return tensor_sha256([("target", target), ("E2_weight", weights)])


def check_repeatability(initialize, run_step, step_indices, strict):
    # 同一进程内重新播种、构建全新模型及优化器。两个探针均独立于正式训练。
    torch.use_deterministic_algorithms(True, warn_only=not strict)
    checks = []
    for run in range(1, 3):
        model, optimizer, initial = initialize()
        state = {"run": run, "initial_state_sha256": initial, "steps": []}
        checks.append(state)
        capture = []
        try:
            for step, j in enumerate(step_indices, 1):
                with warnings.catch_warnings(record=True) as capture:
                    warnings.simplefilter("always")
                    state["steps"].append(dict(step=step, **run_step(model, optimizer, j, "V7-A", True)))
                if capture:
                    state.setdefault("warnings", []).extend(str(w.message) for w in capture if "determin" in str(w.message).lower())
        except RuntimeError as error:
            state["error"] = dict(step=step, block_list_index=int(j), message=str(error), traceback=traceback.format_exc(),
                                  warnings=[str(w.message) for w in capture])
            return dict(status="ERROR", strict=strict, runs=checks)
        finally:
            del model, optimizer
    deltas = []
    first, second = checks
    for a, b in zip(first["steps"], second["steps"]):
        different = [k for k in ("input_sha256", "supervision_sha256", "loss", "gradient_sha256", "post_update_state_sha256") if a[k] != b[k]]
        if different:
            deltas.append(dict(step=a["step"], fields=different, absolute_loss_difference=abs(a["loss"] - b["loss"])))
    init_equal = first["initial_state_sha256"] == second["initial_state_sha256"]
    return dict(status="PASS" if init_equal and not deltas else "FAIL", strict=strict, runs=checks,
                initial_states_exact=init_equal, step_differences=deltas)
