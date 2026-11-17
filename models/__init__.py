from .baseline import MultiTaskBaseline
from .encoder import count_parameters
from .improved_model import ImprovedMultiTaskModel


def build_model(model_name, vocab_size, **kwargs):
    if model_name == "baseline":
        return MultiTaskBaseline(vocab_size=vocab_size, **kwargs)
    if model_name == "improved":
        return ImprovedMultiTaskModel(vocab_size=vocab_size, **kwargs)
    raise ValueError(f"未知模型：{model_name}")


__all__ = ["MultiTaskBaseline", "ImprovedMultiTaskModel", "build_model", "count_parameters"]
