import torch
import time
from transformers import AutoProcessor, LlavaForConditionalGeneration
import os
import requests
from PIL import Image
import gc


os.environ["CUDA_VISIBLE_DEVICES"] = "3"


model_id = "llava-hf/llava-1.5-7b-hf"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16


num_warmup = 5
num_runs = 10


def clean_gpu(device="cuda"):
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    gc.collect()

    torch.cuda.synchronize()
    print("[CLEAN] GPU cache & allocator cleared")


print(f"[INFO] Loading model: {model_id}")

model_dir = "/home/sungrae/.cache/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9"

model = LlavaForConditionalGeneration.from_pretrained(
    model_dir,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto",
    attn_implementation="eager",
)

processor = AutoProcessor.from_pretrained(model_dir)


model.model.language_model.attention_score_threshold = 0.2
model.model.language_model.last_n_layer = 2


conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the image in detail."},
            {"type": "image"},
        ],
    },
]


prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)


print(prompt)


# image_file = "http://images.cocodataset.org/val2017/000000039769.jpg"
# raw_image = Image.open(requests.get(image_file, stream=True).raw)
image_path = "/home/sungrae/ntw/000000039769.jpg"
raw_image = Image.open(image_path).convert("RGB")
inputs = processor(images=raw_image, text=prompt, return_tensors="pt").to(device, dtype)


base_gen_args = {
    "do_sample": False,
    "top_p": 1.0,
    "num_beams": 1,
    "eos_token_id": None,
    "pad_token_id": processor.tokenizer.eos_token_id,
    "use_cache": True,
}


decode_lengths = [64, 128, 256, 512, 1024, 2048]


model.eval()


print("[INFO] Start evaluation for multiple decode lengths...")


results = []


for max_tokens in decode_lengths:
    gen_args = dict(base_gen_args)
    gen_args["max_new_tokens"] = max_tokens

    print("\n========================================")
    print(f"[INFO] Testing decode length: {max_tokens}")

    clean_gpu()
    print("[INFO] GPU cache cleared.")
    
    for _ in range(num_warmup):
        _ = model.generate(**inputs, **gen_args)
    torch.cuda.synchronize()

    total_wall_time = 0.0
    total_gpu_time = 0.0
    total_layer_sum = 0.0
    total_layer_count = 0

    for i in range(num_runs):
        torch.cuda.synchronize()
        start_wall = time.time()

        start_gpu = torch.cuda.Event(enable_timing=True)
        end_gpu = torch.cuda.Event(enable_timing=True)
        start_gpu.record()

        with torch.inference_mode(), torch.profiler.record_function("llava_inference"):
            output = model.generate(**inputs, **gen_args)

        end_gpu.record()
        torch.cuda.synchronize()
        end_wall = time.time()

        wall_elapsed = end_wall - start_wall
        gpu_elapsed = start_gpu.elapsed_time(end_gpu) / 1000.0 
        total_wall_time += wall_elapsed
        total_gpu_time += gpu_elapsed

        if hasattr(model.model.language_model, "get_avg_used_layers"):
            run_avg_layers = model.model.language_model.get_avg_used_layers()
        else:
            run_avg_layers = -1

        if run_avg_layers > 0:
            total_layer_sum += model.model.language_model.layer_sum
            total_layer_count += model.model.language_model.layer_count

        generated_text = processor.tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"\n[Generated Text Run {i+1}, Decode={max_tokens}]")
        print(generated_text[:500])
        print("="*80)
        print(f"[Run {i+1}] Wall: {wall_elapsed:.3f}s | GPU: {gpu_elapsed:.3f}s | Layers: {run_avg_layers:.1f}")

        model.model.language_model.layer_sum = 0
        model.model.language_model.layer_count = 0

    avg_wall = total_wall_time / num_runs
    avg_gpu = total_gpu_time / num_runs
    avg_layers = (total_layer_sum / total_layer_count) if total_layer_count > 0 else -1

    print(f"[AVG] Decode={max_tokens} | Wall={avg_wall:.3f}s | GPU={avg_gpu:.3f}s | Avg Layers={avg_layers:.1f}")

    results.append({
        "decode_len": max_tokens,
        "avg_wall": avg_wall,
        "avg_gpu": avg_gpu,
        "avg_layers": avg_layers,
    })

print("\n========================================")
print("✅ Summary (Average per decode length)")
print("========================================")
print(f"{'DecodeLen':>10} | {'Avg Wall (s)':>12} | {'Avg GPU (s)':>10} | {'Tokens/s (GPU)':>15} | {'Avg Layers':>11}")
print("-" * 70)

for r in results:
    tok_per_sec = r["decode_len"] / r["avg_gpu"]
    print(f"{r['decode_len']:>10} | {r['avg_wall']:>12.3f} | {r['avg_gpu']:>10.3f} | {tok_per_sec:>15.1f} | {r['avg_layers']:>11.1f}")

print("========================================")
