from peft import PeftModel


_STATE_ATTR = "_dlmr_adapter_trainable"


def set_adapter_trainable(model: PeftModel, adapter_name: str, trainable: bool) -> None:
    state = getattr(model, _STATE_ATTR, None)
    if state is None:
        state = {}
        setattr(model, _STATE_ATTR, state)
    state[adapter_name] = bool(trainable)
    restore_adapter_trainability(model)


def is_adapter_trainable(model: PeftModel, adapter_name: str) -> bool:
    state = getattr(model, _STATE_ATTR, {})
    return bool(state.get(adapter_name, False))


def restore_adapter_trainability(model: PeftModel) -> None:
    state = getattr(model, _STATE_ATTR, {})
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            continue
        for adapter_name, trainable in state.items():
            if f".{adapter_name}." in name:
                parameter.requires_grad = trainable
                break
