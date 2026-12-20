from .baseline import MultiTaskBaseline
from .baseline_strong import StrongBaseline
from .encoder import count_parameters
from .improved_model import ImprovedMultiTaskModel
from .improved_v11 import ImprovedV11
from .improved_v15 import ImprovedV15
from .improved_v16 import ImprovedV16
from .improved_v17 import ImprovedV17


def build_model(model_name, vocab_size, **kwargs):
    if model_name == "baseline":
        return MultiTaskBaseline(vocab_size=vocab_size, **kwargs)
    if model_name == "improved":
        return ImprovedMultiTaskModel(vocab_size=vocab_size, **kwargs)
    if model_name == "baseline_strong":
        return StrongBaseline(vocab_size=vocab_size, **kwargs)
    if model_name == "improved_v11":
        return ImprovedV11(vocab_size=vocab_size, **kwargs)
    if model_name == "improved_v15":
        return ImprovedV15(vocab_size=vocab_size, **kwargs)
    if model_name == "improved_v16":
        return ImprovedV16(vocab_size=vocab_size, **kwargs)
    if model_name == "improved_v17":
        return ImprovedV17(vocab_size=vocab_size, **kwargs)
    raise ValueError(f"未知模型：{model_name}")


__all__ = [
    "MultiTaskBaseline",
    "StrongBaseline",
    "ImprovedMultiTaskModel",
    "ImprovedV11",
    "ImprovedV15",
    "ImprovedV16",
    "ImprovedV17",
    "build_model",
    "count_parameters",
]
