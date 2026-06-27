# benchmark_dashboard.py
import matplotlib.pyplot as plt

# 1. Plug in the exact numbers your machine generated
formats = ['PyTorch FP32 Baseline', 'PyTorch INT8 Quantized', 'ONNX Runtime Optimized']
latencies = [32.49, 42.69, 10.72]  # Lower is better
sizes = [267.85, 138.71, 267.50]    # Lower is better

# 2. Create the plotting figure
fig, ax1 = plt.subplots(figsize=(10, 6))

# Plot Latency (Bars)
color = 'skyblue'
ax1.set_xlabel('Optimization Strategy', fontweight='bold', labelpad=15)
ax1.set_ylabel('Inference Latency (ms) - LOWER IS BETTER', color='navy', fontweight='bold')
bars = ax1.bar(formats, latencies, color=color, width=0.4, edgecolor='black', alpha=0.8)
ax1.tick_params(axis='y', labelcolor='navy')

# Add values on top of bars
for bar in bars:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval} ms", ha='center', va='bottom', fontweight='bold')

# Plot Model Size (Line)
ax2 = ax1.twinx()  
color = 'crimson'
ax2.set_ylabel('Model Size (MB) - LOWER IS BETTER', color=color, fontweight='bold')
line = ax2.plot(formats, sizes, color=color, marker='o', linewidth=2.5, label='Model Size (MB)')
ax2.tick_params(axis='y', labelcolor=color)

# Add values next to line markers
for i, txt in enumerate(sizes):
    ax2.annotate(f"{txt} MB", (formats[i], sizes[i]), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold', color='crimson')

plt.title('Hugging Face Model Optimization & Deployment Benchmarks', fontsize=14, fontweight='bold', pad=20)
fig.tight_layout()

# 3. Save the performance plot locally
plt.savefig('optimization_benchmarks.png', dpi=300)
print("Dashboard visualization successfully saved as 'optimization_benchmarks.png'!")