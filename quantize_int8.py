import torch
import os
# Import the model and functions from baseline_fp32
from baseline_fp32 import model, benchmark_inference, get_model_size_mb

print("Quantizing model to INT8...")

# 1. Apply Dynamic Quantization to the Linear layers
quantized_model = torch.quantization.quantize_dynamic(
    model, 
    {torch.nn.Linear}, 
    dtype=torch.qint8
)

if __name__ == "__main__":
    # Define the text locally so we don't have import issues
    test_text = "This optimization pipeline is going to look amazing on my resume!"
    
    print("\n--- PyTorch INT8 Quantization ---")
    print(f"Quantized Size: {get_model_size_mb(quantized_model):.2f} MB")
    print(f"Avg CPU Latency: {benchmark_inference(quantized_model, test_text):.2f} ms")