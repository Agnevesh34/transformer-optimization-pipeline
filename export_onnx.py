import time
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

model_id = "distilbert-base-uncased-finetuned-sst-2-english"
save_directory = "onnx_model_dir"

# 1. Exporting to ONNX
# Setting export=True tells Optimum to trace the PyTorch graph and convert it to ONNX format
print("Exporting PyTorch model to ONNX Runtime format...")
ort_model = ORTModelForSequenceClassification.from_pretrained(model_id, export=True)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 2. Save the converted model locally so it can be deployed without redownloading
ort_model.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)
print(f"ONNX Model saved to ./{save_directory}/")

def benchmark_onnx(model_dir, text, runs=100):
    # Load the optimized ONNX model from our local directory
    model = ORTModelForSequenceClassification.from_pretrained(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    inputs = tok(text, return_tensors="pt")
    
    for _ in range(10): # Warmup
        _ = model(**inputs)
        
    start_time = time.time()
    for _ in range(runs): # Timed
        _ = model(**inputs)
        
    avg_latency = ((time.time() - start_time) / runs) * 1000
    return avg_latency

if __name__ == "__main__":
    test_text = "This optimization pipeline is going to look amazing on my resume!"
    print("\n--- ONNX Runtime Baseline ---")
    print(f"Avg CPU Latency: {benchmark_onnx(save_directory, test_text):.2f} ms")