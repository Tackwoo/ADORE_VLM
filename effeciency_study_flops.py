import torch
import time
from transformers import AutoProcessor, LlavaForConditionalGeneration
import os
import requests
from PIL import Image
import gc
from torch.profiler import profile, ProfilerActivity

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

#model_id = "llava-hf/llava-1.5-7b-hf"
model_id = "/home/sungrae/.cache/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16

def clean_gpu(device="cuda"):
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    gc.collect()
    torch.cuda.synchronize()
    print("[CLEAN] GPU cache & allocator cleared")

print(f"[INFO] Loading model: {model_id}")
model = LlavaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    device_map="auto",
    attn_implementation="eager",
)
processor = AutoProcessor.from_pretrained(model_id)
model.eval()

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

decode_lengths = [64,128,256,512,1024,2048]

print("[INFO] Start evaluation for multiple decode lengths...")
results = []

for max_tokens in decode_lengths:
    gen_args = dict(base_gen_args)
    gen_args["max_new_tokens"] = max_tokens

    print("\n========================================")
    print(f"[INFO] Testing decode length: {max_tokens}")

    clean_gpu()
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        with_flops=True,
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        with torch.inference_mode():
            output = model.generate(**inputs, **gen_args)
            torch.cuda.synchronize()
            prof.step() 

    torch.cuda.synchronize()

    events = prof.key_averages()
    total_flops = sum([evt.flops for evt in events if hasattr(evt, "flops")])

    #print(prof.key_averages().table(sort_by="flops", row_limit=15))
    
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))

    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=30))
    
    print(f"✅ Total FLOPs during generation: {total_flops/1e12:.2f} TFLOPs")

    results.append({
        "decode_len": max_tokens,
        "total_flops_tflops": total_flops / 1e12,
    })

print("\nSummary:")
for r in results:
    print(f"Decode={r['decode_len']} | FLOPs={r['total_flops_tflops']:.2f} TFLOPs")


# ### ===========================================
# ### Prefill FLOPs measurement
# ### ===========================================

# clean_gpu()

# with profile(
#     activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
#     with_flops=True,
#     record_shapes=True,
# ) as prof_prefill:
#     with torch.inference_mode():
#         # Prefill: forward pass to compute initial KV cache
#         _ = model(
#             input_ids=inputs["input_ids"],
#             attention_mask=inputs["attention_mask"],
#             pixel_values=inputs["pixel_values"],
#             output_hidden_states=False,
#             use_cache=False,
#         )
#         torch.cuda.synchronize()

# events_prefill = prof_prefill.key_averages()
# prefill_flops = sum([evt.flops for evt in events_prefill if hasattr(evt, "flops")])
# print(prof_prefill.key_averages().table(sort_by="flops", row_limit=15))
# print(f"✅ Prefill FLOPs: {prefill_flops/1e12:.2f} TFLOPs")



"""
[Baseline, 25==layer_idx 에서 고정 Exit]
========================================
[INFO] Testing decode length: 64
[CLEAN] GPU cache & allocator cleared
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  Total MFLOPs  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                           aten::matmul         6.29%     154.777ms        31.77%     781.420ms      41.994us       0.000us         0.00%        1.296s      69.663us         18608            --  
                                           aten::linear         1.66%      40.915ms        30.87%     759.253ms      52.197us       0.000us         0.00%        1.244s      85.547us         14546            --  
                                               aten::mm         8.08%     198.662ms        17.18%     422.531ms      29.342us        1.237s        76.44%        1.237s      85.927us         14400   8629897.921  
ampere_fp16_s16816gemm_fp16_64x64_sliced1x2_ldg8_f2f...         0.00%       0.000us         0.00%       0.000us       0.000us     596.320ms        36.84%     596.320ms      59.159us         10080            --  
ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64...         0.00%       0.000us         0.00%       0.000us       0.000us     487.599ms        30.12%     487.599ms     120.932us          4032            --  
                                              aten::cat         3.08%      75.717ms         5.13%     126.149ms      15.159us      88.719ms         5.48%      88.719ms      10.661us          8322            --  
                                              aten::mul         6.52%     160.428ms        10.45%     256.973ms      12.350us      69.728ms         4.31%      69.728ms       3.351us         20808      1430.451  
void at::native::(anonymous namespace)::CatArrayBatc...         0.00%       0.000us         0.00%       0.000us       0.000us      67.430ms         4.17%      67.430ms      16.993us          3968            --  
ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_3...         0.00%       0.000us         0.00%       0.000us       0.000us      66.688ms         4.12%      66.688ms     416.797us           160            --  
void cutlass::Kernel<cutlass_80_tensorop_f16_s16816g...         0.00%       0.000us         0.00%       0.000us       0.000us      60.150ms         3.72%      60.150ms     939.839us            64            --  
                                              aten::bmm         2.90%      71.436ms         4.86%     119.579ms      28.417us      59.128ms         3.65%      59.128ms      14.051us          4208    243673.517  
                                              aten::add         4.29%     105.469ms         7.09%     174.385ms      12.016us      41.083ms         2.54%      41.083ms       2.831us         14513       789.649  
                                            aten::copy_         2.56%      62.896ms         5.08%     124.993ms      11.332us      36.203ms         2.24%      36.203ms       3.282us         11030            --  
                                               aten::to         0.81%      19.969ms         9.72%     238.993ms      15.400us       0.000us         0.00%      35.068ms       2.260us         15519            --  
                                         aten::_to_copy         2.15%      52.792ms         8.90%     219.024ms      20.320us       0.000us         0.00%      35.068ms       3.253us         10779            --  
void at::native::elementwise_kernel<128, 4, at::nati...         0.00%       0.000us         0.00%       0.000us       0.000us      31.814ms         1.97%      31.814ms       3.853us          8257            --  
std::enable_if<true, void>::type internal::gemvx::ke...         0.00%       0.000us         0.00%       0.000us       0.000us      23.393ms         1.45%      23.393ms      13.291us          1760            --  
void cutlass::Kernel<cutlass_80_tensorop_f16_s16816g...         0.00%       0.000us         0.00%       0.000us       0.000us      21.913ms         1.35%      21.913ms     337.130us            65            --  
std::enable_if<!(false), void>::type internal::gemvx...         0.00%       0.000us         0.00%       0.000us       0.000us      21.040ms         1.30%      21.040ms      11.955us          1760            --  
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      20.902ms         1.29%      20.902ms       2.556us          8177            --  
void at::native::(anonymous namespace)::CatArrayBatc...         0.00%       0.000us         0.00%       0.000us       0.000us      20.693ms         1.28%      20.693ms       4.974us          4160            --  
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      18.287ms         1.13%      18.287ms       2.875us          6360            --  
                                             aten::mean         1.73%      42.510ms         2.60%      63.983ms      15.381us      18.122ms         1.12%      18.122ms       4.356us          4160            --  
void at::native::reduce_kernel<512, 1, at::native::R...         0.00%       0.000us         0.00%       0.000us       0.000us      18.122ms         1.12%      18.122ms       4.356us          4160            --  
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      17.124ms         1.06%      17.124ms       2.777us          6167            --  
void at::native::unrolled_elementwise_kernel<at::nat...         0.00%       0.000us         0.00%       0.000us       0.000us      16.472ms         1.02%      16.472ms       3.841us          4288            --  
                                              aten::neg         1.21%      29.730ms         2.14%      52.615ms      12.845us      13.563ms         0.84%      13.563ms       3.311us          4096            --  
void at::native::elementwise_kernel<128, 4, at::nati...         0.00%       0.000us         0.00%       0.000us       0.000us      13.563ms         0.84%      13.563ms       3.311us          4096            --  
                                          aten::softmax         0.18%       4.379ms         1.47%      36.075ms      17.411us       0.000us         0.00%      13.214ms       6.377us          2072            --  
                                         aten::_softmax         0.56%      13.796ms         1.29%      31.696ms      15.297us      13.214ms         0.82%      13.214ms       6.377us          2072            --  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 2.460s
Self CUDA time total: 1.619s

-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  Total MFLOPs  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                           aten::matmul         6.29%     154.777ms        31.77%     781.420ms      41.994us       0.000us         0.00%        1.296s      69.663us         18608            --  
                                           aten::linear         1.66%      40.915ms        30.87%     759.253ms      52.197us       0.000us         0.00%        1.244s      85.547us         14546            --  
                                       cudaLaunchKernel        30.16%     741.821ms        30.16%     741.821ms       7.722us       0.000us         0.00%       0.000us       0.000us         96071            --  
                                               aten::mm         8.08%     198.662ms        17.18%     422.531ms      29.342us        1.237s        76.44%        1.237s      85.927us         14400   8629897.921  
                                              aten::mul         6.52%     160.428ms        10.45%     256.973ms      12.350us      69.728ms         4.31%      69.728ms       3.351us         20808      1430.451  
                                               aten::to         0.81%      19.969ms         9.72%     238.993ms      15.400us       0.000us         0.00%      35.068ms       2.260us         15519            --  
                                         aten::_to_copy         2.15%      52.792ms         8.90%     219.024ms      20.320us       0.000us         0.00%      35.068ms       3.253us         10779            --  
                                              aten::add         4.29%     105.469ms         7.09%     174.385ms      12.016us      41.083ms         2.54%      41.083ms       2.831us         14513       789.649  
                                              aten::cat         3.08%      75.717ms         5.13%     126.149ms      15.159us      88.719ms         5.48%      88.719ms      10.661us          8322            --  
                                            aten::copy_         2.56%      62.896ms         5.08%     124.993ms      11.332us      36.203ms         2.24%      36.203ms       3.282us         11030            --  
                                              aten::bmm         2.90%      71.436ms         4.86%     119.579ms      28.417us      59.128ms         3.65%      59.128ms      14.051us          4208    243673.517  
                                                aten::t         1.37%      33.594ms         3.22%      79.160ms       5.442us       0.000us         0.00%       0.000us       0.000us         14547            --  
                                              aten::pow         1.66%      40.888ms         3.13%      77.104ms      18.535us      10.523ms         0.65%      10.523ms       2.530us          4160            --  
                                            aten::addmm         0.31%       7.625ms         3.08%      75.661ms     518.229us       7.179ms         0.44%       7.179ms      49.169us           146    372655.522  
                                        aten::transpose         2.20%      54.009ms         3.02%      74.246ms       2.973us       0.000us         0.00%       0.000us       0.000us         24972            --  
                                           aten::conv2d         0.00%      16.750us         2.80%      68.934ms      68.934ms       0.000us         0.00%     290.945us     290.945us             1       693.633  
                                      aten::convolution         0.00%       8.487us         2.80%      68.918ms      68.918ms       0.000us         0.00%     290.945us     290.945us             1            --  
                                     aten::_convolution         0.00%      30.615us         2.80%      68.909ms      68.909ms       0.000us         0.00%     290.945us     290.945us             1            --  
                                aten::cudnn_convolution         2.20%      54.201ms         2.80%      68.878ms      68.878ms     290.945us         0.02%     290.945us     290.945us             1            --  
                                             aten::mean         1.73%      42.510ms         2.60%      63.983ms      15.381us      18.122ms         1.12%      18.122ms       4.356us          4160            --  
                                          aten::reshape         1.63%      40.100ms         2.27%      55.792ms       2.206us       0.000us         0.00%       0.000us       0.000us         25293            --  
                                              aten::neg         1.21%      29.730ms         2.14%      52.615ms      12.845us      13.563ms         0.84%      13.563ms       3.311us          4096            --  
                                            aten::rsqrt         0.96%      23.639ms         1.97%      48.465ms      11.650us       9.599ms         0.59%       9.599ms       2.308us          4160            --  
                                    aten::empty_strided         1.86%      45.806ms         1.86%      45.806ms       4.250us       0.000us         0.00%       0.000us       0.000us         10779            --  
                                            aten::slice         1.40%      34.401ms         1.75%      43.034ms       2.836us       0.000us         0.00%       0.000us       0.000us         15173            --  
                   VmappedVmappedVmappedVmappedModIndex         1.31%      32.333ms         1.65%      40.701ms     635.959us       0.000us         0.00%     544.610us       8.510us            64            --  
                                     aten::masked_fill_         0.03%     647.884us         1.55%      38.219ms     597.172us     152.708us         0.01%     152.708us       2.386us            64            --  
                                   cudaFuncSetAttribute         1.49%      36.622ms         1.49%      36.622ms      67.443us       0.000us         0.00%       0.000us       0.000us           543            --  
                                          aten::softmax         0.18%       4.379ms         1.47%      36.075ms      17.411us       0.000us         0.00%      13.214ms       6.377us          2072            --  
                                       aten::as_strided         1.43%      35.086ms         1.43%      35.086ms       0.653us       0.000us         0.00%       0.000us       0.000us         53754            --  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 2.460s
Self CUDA time total: 1.619s



[Ours EE]
========================================
[INFO] Testing decode length: 64
[CLEAN] GPU cache & allocator cleared
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  Total MFLOPs  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                           aten::matmul         5.51%     131.055ms        28.72%     682.963ms      42.667us       0.000us         0.00%        1.129s      70.505us         16007            --  
                                           aten::linear         1.54%      36.525ms        28.70%     682.457ms      54.496us       0.000us         0.00%        1.086s      86.753us         12523            --  
                                               aten::mm         7.36%     175.036ms        15.74%     374.300ms      30.242us        1.079s        75.97%        1.079s      87.196us         12377   8512925.073  
ampere_fp16_s16816gemm_fp16_64x64_sliced1x2_ldg8_f2f...         0.00%       0.000us         0.00%       0.000us       0.000us     510.510ms        35.94%     510.510ms      59.121us          8635            --  
ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64...         0.00%       0.000us         0.00%       0.000us       0.000us     417.302ms        29.37%     417.302ms     120.817us          3454            --  
                                              aten::cat         2.60%      61.824ms         4.06%      96.549ms      13.964us      71.938ms         5.06%      71.938ms      10.405us          6914            --  
ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_3...         0.00%       0.000us         0.00%       0.000us       0.000us      65.952ms         4.64%      65.952ms     412.201us           160            --  
                                              aten::mul         5.89%     140.079ms         9.54%     226.920ms      12.301us      62.351ms         4.39%      62.351ms       3.380us         18448      1409.302  
void cutlass::Kernel<cutlass_80_tensorop_f16_s16816g...         0.00%       0.000us         0.00%       0.000us       0.000us      59.486ms         4.19%      59.486ms     929.475us            64            --  
void at::native::(anonymous namespace)::CatArrayBatc...         0.00%       0.000us         0.00%       0.000us       0.000us      53.281ms         3.75%      53.281ms      16.958us          3142            --  
                                              aten::bmm         2.63%      62.621ms         4.46%     105.991ms      29.199us      49.345ms         3.47%      49.345ms      13.594us          3630    239322.549  
                                              aten::add         3.86%      91.720ms         6.48%     153.997ms      12.330us      35.772ms         2.52%      35.772ms       2.864us         12490       776.415  
                                            aten::copy_         2.38%      56.521ms         4.87%     115.908ms      11.387us      33.482ms         2.36%      33.482ms       3.289us         10179            --  
                                               aten::to         0.71%      16.781ms         8.75%     208.146ms      14.773us       0.000us         0.00%      31.161ms       2.212us         14090            --  
                                         aten::_to_copy         1.91%      45.479ms         8.05%     191.365ms      20.362us       0.000us         0.00%      31.161ms       3.316us          9398            --  
void at::native::elementwise_kernel<128, 4, at::nati...         0.00%       0.000us         0.00%       0.000us       0.000us      27.685ms         1.95%      27.685ms       3.899us          7101            --  
void cutlass::Kernel<cutlass_80_tensorop_f16_s16816g...         0.00%       0.000us         0.00%       0.000us       0.000us      21.925ms         1.54%      21.925ms     337.308us            65            --  
                                             aten::mean         2.10%      49.852ms         3.13%      74.525ms      16.598us      19.952ms         1.40%      19.952ms       4.444us          4490            --  
std::enable_if<true, void>::type internal::gemvx::ke...         0.00%       0.000us         0.00%       0.000us       0.000us      18.592ms         1.31%      18.592ms      13.290us          1399            --  
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      18.117ms         1.28%      18.117ms       2.580us          7021            --  
void at::native::(anonymous namespace)::CatArrayBatc...         0.00%       0.000us         0.00%       0.000us       0.000us      18.062ms         1.27%      18.062ms       5.048us          3578            --  
std::enable_if<!(false), void>::type internal::gemvx...         0.00%       0.000us         0.00%       0.000us       0.000us      16.713ms         1.18%      16.713ms      11.946us          1399            --  
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      16.397ms         1.15%      16.397ms       2.985us          5493            --  
void at::native::reduce_kernel<512, 1, at::native::R...         0.00%       0.000us         0.00%       0.000us       0.000us      15.904ms         1.12%      15.904ms       4.440us          3582            --  
void at::native::vectorized_elementwise_kernel<4, at...         0.00%       0.000us         0.00%       0.000us       0.000us      15.030ms         1.06%      15.030ms       2.836us          5300            --  
void at::native::unrolled_elementwise_kernel<at::nat...         0.00%       0.000us         0.00%       0.000us       0.000us      14.388ms         1.01%      14.388ms       3.878us          3710            --  
                                              aten::neg         1.20%      28.494ms         2.08%      49.429ms      14.050us      11.687ms         0.82%      11.687ms       3.322us          3518            --  
void at::native::elementwise_kernel<128, 4, at::nati...         0.00%       0.000us         0.00%       0.000us       0.000us      11.687ms         0.82%      11.687ms       3.322us          3518            --  
                                          aten::softmax         0.16%       3.773ms         1.64%      38.901ms      21.818us       0.000us         0.00%      11.532ms       6.468us          1783            --  
                                         aten::_softmax         0.50%      11.820ms         1.48%      35.128ms      19.702us      11.532ms         0.81%      11.532ms       6.468us          1783            --  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 2.378s
Self CUDA time total: 1.421s

-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  Total MFLOPs  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                       cudaLaunchKernel        29.44%     700.179ms        29.44%     700.179ms       8.085us       0.000us         0.00%       0.000us       0.000us         86604            --  
                                           aten::matmul         5.51%     131.055ms        28.72%     682.963ms      42.667us       0.000us         0.00%        1.129s      70.505us         16007            --  
                                           aten::linear         1.54%      36.525ms        28.70%     682.457ms      54.496us       0.000us         0.00%        1.086s      86.753us         12523            --  
                                               aten::mm         7.36%     175.036ms        15.74%     374.300ms      30.242us        1.079s        75.97%        1.079s      87.196us         12377   8512925.073  
                                              aten::mul         5.89%     140.079ms         9.54%     226.920ms      12.301us      62.351ms         4.39%      62.351ms       3.380us         18448      1409.302  
                                               aten::to         0.71%      16.781ms         8.75%     208.146ms      14.773us       0.000us         0.00%      31.161ms       2.212us         14090            --  
                                         aten::_to_copy         1.91%      45.479ms         8.05%     191.365ms      20.362us       0.000us         0.00%      31.161ms       3.316us          9398            --  
                                              aten::add         3.86%      91.720ms         6.48%     153.997ms      12.330us      35.772ms         2.52%      35.772ms       2.864us         12490       776.415  
                                            aten::copy_         2.38%      56.521ms         4.87%     115.908ms      11.387us      33.482ms         2.36%      33.482ms       3.289us         10179            --  
                                              aten::bmm         2.63%      62.621ms         4.46%     105.991ms      29.199us      49.345ms         3.47%      49.345ms      13.594us          3630    239322.549  
                                              aten::cat         2.60%      61.824ms         4.06%      96.549ms      13.964us      71.938ms         5.06%      71.938ms      10.405us          6914            --  
                                       aten::is_nonzero         0.04%       1.033ms         3.61%      85.830ms     118.878us       0.000us         0.00%     850.658us       1.178us           722            --  
                                            aten::addmm         0.23%       5.454ms         3.57%      84.944ms     581.810us       7.181ms         0.51%       7.181ms      49.186us           146    372655.522  
                                             aten::item         0.05%       1.221ms         3.57%      84.797ms     117.447us       0.000us         0.00%     850.658us       1.178us           722            --  
                              aten::_local_scalar_dense         0.15%       3.601ms         3.51%      83.576ms     115.756us     850.658us         0.06%     850.658us       1.178us           722            --  
                                  cudaStreamSynchronize         3.19%      75.937ms         3.19%      75.937ms      89.024us       0.000us         0.00%       0.000us       0.000us           853            --  
                                             aten::mean         2.10%      49.852ms         3.13%      74.525ms      16.598us      19.952ms         1.40%      19.952ms       4.444us          4490            --  
                                              aten::pow         1.52%      36.055ms         2.93%      69.626ms      19.438us       9.273ms         0.65%       9.273ms       2.589us          3582            --  
                                           aten::conv2d         0.00%      15.598us         2.87%      68.157ms      68.157ms       0.000us         0.00%     290.272us     290.272us             1       693.633  
                                      aten::convolution         0.00%       9.118us         2.87%      68.141ms      68.141ms       0.000us         0.00%     290.272us     290.272us             1            --  
                                     aten::_convolution         0.00%      33.908us         2.87%      68.132ms      68.132ms       0.000us         0.00%     290.272us     290.272us             1            --  
                                aten::cudnn_convolution         2.28%      54.133ms         2.86%      68.098ms      68.098ms     290.272us         0.02%     290.272us     290.272us             1            --  
                                                aten::t         1.20%      28.543ms         2.80%      66.649ms       5.322us       0.000us         0.00%       0.000us       0.000us         12524            --  
                                        aten::transpose         1.91%      45.445ms         2.61%      62.112ms       2.888us       0.000us         0.00%       0.000us       0.000us         21504            --  
                                              aten::neg         1.20%      28.494ms         2.08%      49.429ms      14.050us      11.687ms         0.82%      11.687ms       3.322us          3518            --  
                                          aten::reshape         1.45%      34.398ms         2.01%      47.791ms       2.190us       0.000us         0.00%       0.000us       0.000us         21825            --  
                                            aten::slice         1.50%      35.722ms         1.89%      44.894ms       2.613us       0.000us         0.00%       0.000us       0.000us         17182            --  
                                            aten::rsqrt         0.91%      21.602ms         1.86%      44.226ms      12.347us       8.276ms         0.58%       8.276ms       2.310us          3582            --  
                                    aten::empty_strided         1.77%      41.987ms         1.77%      41.987ms       4.468us       0.000us         0.00%       0.000us       0.000us          9398            --  
                                   cudaFuncSetAttribute         1.75%      41.617ms         1.75%      41.617ms      76.643us       0.000us         0.00%       0.000us       0.000us           543            --  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 2.378s
Self CUDA time total: 1.421s

✅ Total FLOPs during generation: 9.13 TFLOPs




"""