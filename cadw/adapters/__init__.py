"""Optional lightweight mini-batch adapters for neural networks (O(batch + weights) RAM)."""
from cadw.adapters.neural_adapter import MiniBatchNeuralAdapter
from cadw.adapters.onnx_predictor import ONNXPredictor

__all__ = ["MiniBatchNeuralAdapter", "ONNXPredictor"]
