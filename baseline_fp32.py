import time
import torch
import os
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 1. Load the standard PyTorch model and Tokenizer
model_id = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

def get_model_size_mb(model_obj):
    """Saves the model temporarily to disk to measure its exact footprint."""
    torch.save(model_obj.state_dict(), "temp.p")
    size_mb = os.path.getsize("temp.p") / 1e6
    os.remove("temp.p")
    return size_mb

def benchmark_inference(model_obj, text, runs=100):
    """Measures the average time it takes the model to process a single request."""
    inputs = tokenizer(text, return_tensors="pt")
    
    # Warmup runs (loads the model into memory caches before timing starts)
    for _ in range(10):
        _ = model_obj(**inputs)
        
    # Timed runs
    start_time = time.time()
    with torch.no_grad(): # Disables gradient calculations (crucial for inference)
        for _ in range(runs):
            _ = model_obj(**inputs)
            
    avg_latency = ((time.time() - start_time) / runs) * 1000
    return avg_latency

if __name__ == "__main__":
    test_text = "This optimization pipeline is going to look amazing on my resume!"
    print("--- PyTorch FP32 Baseline ---")
    print(f"Model Size: {get_model_size_mb(model):.2f} MB")
    print(f"Avg CPU Latency: {benchmark_inference(model, test_text):.2f} ms")