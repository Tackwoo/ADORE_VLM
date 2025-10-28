import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns





coco_confidence = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,2,120,347,315,167,427,241,436,522,248,97,157,48]
coco_shift = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,4,11,29,67,83,354,261,387,1003,1271]

vqav2_val_confidence = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11, 6, 38, 31, 50, 16, 23, 33, 28, 4, 1, 0]
vqav2_val_shift = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 7, 7, 93, 42, 26, 116, 117]

stvqa_confidence = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 16, 23, 18, 40, 35, 44, 76, 33, 42, 21, 6]
stvqa_shift = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 4, 72, 18, 38, 141, 130]

scienceqa_confidence = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 41, 16, 3, 42, 9, 13, 74, 1, 0, 4, 0]
scienceqa_shift = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 3, 24, 55, 41, 15, 106]

coco_w_mean = [0.02332, 0.05, 0.02983, 0.01788, 0.02345, 0.02298, 0.01926, 0.02667, 0.02963, 0.032, 0.032, 0.0352, 0.03613, 0.04062, 0.0514, 0.0531, 0.06122, 0.0506, 0.04202, 0.03278, 0.02644, 0.02054, 0.023, 0.0181, 0.01721, 0.01438, 0.01399, 0.02744, 0.02359, 0.02956, 0.02577, 0.0514,]
coco_c_mean = [0.04694, 0.225, 0.516, 0.4824, 0.769, 0.86, 0.826, 1.058, 1.518, 1.601, 2.537, 2.297, 1.83, 2.209, 3.092, 3.324, 4.33, 3.576, 3.492, 3.256, 2.512, 2.11, 2.198, 2.131, 2.001, 2.555, 2.25, 4.816, 3.914, 4.668, 4.96, 7.055]

vqav2_val_w_mean = [0.02534, 0.08, 0.04556, 0.0203, 0.03333, 0.042, 0.02477, 0.04733, 0.04178, 0.06113, 0.06824, 0.05917, 0.05692, 0.0669, 0.0825, 0.0849, 0.0868, 0.0763, 0.0552, 0.04398, 0.03336, 0.02739, 0.02151, 0.02025, 0.02629, 0.02333, 0.0407, 0.03214, 0.04175, 0.03806, 0.03256, 0.07104]
vqav2_val_c_mean = [0.0572, 0.3323, 0.7603, 0.4492, 0.7866, 1.298, 0.7705, 2.219, 2.05, 2.83, 3.523, 3.73, 2.912, 3.623, 4.895, 6.035, 6.008, 5.656, 4.426, 3.938, 2.693, 3.248, 3.04, 3.193, 3.387, 2.846, 4.74, 4.203, 7.83, 5.39, 6.047, 7.812]

stvqa_w_mean = [0.0251, 0.0811, 0.04242, 0.02106, 0.02924, 0.03992, 0.02425, 0.0417, 0.04102, 0.05383, 0.06604, 0.0497, 0.04443, 0.0619, 0.0783, 0.08856, 0.083, 0.07446, 0.06305, 0.04816, 0.03678, 0.02815, 0.02191, 0.02124, 0.03078, 0.0324, 0.0382, 0.0436, 0.03995, 0.0434, 0.0444, 0.0862]
stvqa_c_mean = [0.05588, 0.313, 0.714, 0.4934, 0.729, 1.29, 0.851, 1.871, 1.944, 2.443, 3.412, 3.38, 2.277, 3.281, 4.57, 5.812, 5.496, 4.844, 5.57, 4.26, 3.83, 3.285, 3.016, 3.135, 3.535, 4.406, 4.85, 5.395, 6.273, 5.45, 7.6, 9.31]

scienceqa_w_mean = [0.02043, 0.0809, 0.039, 0.01796, 0.02646, 0.04517, 0.02173, 0.038, 0.04187, 0.04633, 0.0666, 0.05817, 0.0597, 0.06775, 0.07825, 0.0998, 0.0746, 0.0704, 0.05597, 0.0512, 0.03062, 0.02061, 0.0183, 0.01898, 0.02328, 0.0237, 0.04745, 0.03622, 0.05173, 0.05002, 0.04156, 0.08636]
scienceqa_c_mean = [0.05524, 0.2822, 0.6797, 0.4329, 0.6265, 1.353, 0.7285, 1.419, 1.739, 2.291, 3.377, 3.896, 3.094, 3.895, 5.387, 6.414, 4.086, 4.297, 4.88, 3.504, 2.48, 1.7295, 1.592, 2.08, 1.898, 1.864, 5.035, 2.775, 8.9, 7.594, 5.69, 7.355]

generated_tokens = np.array([64, 128, 256, 512, 1024, 2048])

baseline_latency = np.array([1, 1, 1, 1, 1, 1])
adainfer_latency = np.array([0.957458877, 0.951670644, 0.949221702, 0.950916528, 0.944714662, 0.937581367])
deebert_latency = np.array([0.961996597,0.970465394, 0.962067402, 0.96000606, 0.9470538, 0.929787955])
ours_latency = np.array([0.829835508, 0.825775656, 0.817591053, 0.828889562, 0.814131363, 0.807393933])

baseline_tflops = np.array([1, 1, 1, 1, 1, 1])
adainfer_tflops = np.array([0.995675676, 0.993083004, 0.988195616, 0.981144343, 0.972468917, 0.963978495])
deebert_tflops = np.array([0.996756757, 0.995059289, 1.00084317, 1.006501951, 1.011545293, 1.013978495])
ours_tflops = np.array([0.974054054, 0.95256917, 0.91989882, 0.874512354, 0.826820604, 0.786290323])

dec_only_baseline_latency = np.array([1, 1, 1, 1, 1, 1])
dec_only_adainfer_latency = np.array([0.953041845, 0.949155202, 0.947916398, 0.950292136, 0.944372147, 0.937396219])
dec_only_deebert_latency = np.array([0.958050715, 0.968928179, 0.961092309, 0.959497296, 0.946725777, 0.92957969])
dec_only_ours_latency = np.array([0.81216738, 0.816707642, 0.812902059, 0.826712863, 0.812979832, 0.80682262])

dec_only_baseline_tflops = np.array([1, 1, 1, 1, 1, 1])
dec_only_adainfer_tflops = np.array([0.942857143, 0.955414013, 0.957703927, 0.957540264, 0.955619184, 0.953228621])
dec_only_deebert_tflops = np.array([0.957142857, 0.968152866, 1.003021148, 1.014641288, 1.01861131, 1.018150087])
dec_only_ours_tflops = np.array([0.785714286, 0.828025478, 0.84592145, 0.853587116, 0.856836077, 0.858987784])


#plt.style.use("seaborn-v0_8-whitegrid")

x = np.arange(len(coco_w_mean))

plt.figure(figsize=(9, 6), dpi=300)
plt.plot(x, coco_w_mean, label="COCO Karpathy", color="#1f77b4", linewidth=2.0, marker='o', markersize=4)
plt.plot(x, vqav2_val_w_mean, label="VQAv2", color="#ff7f0e", linewidth=2.0, marker='s', markersize=4)
plt.plot(x, stvqa_w_mean, label="STVQA", color="#2ca02c", linewidth=2.0, marker='^', markersize=4)
plt.plot(x, scienceqa_w_mean, label="ScienceQA-IMG", color="#9467bd", linewidth=2.0, marker='D', markersize=4)

plt.title("Attention Score of the Last Token", fontsize=11, weight='bold')
plt.xlabel("Layer Index", fontsize=11)
plt.ylabel("Attention Score", fontsize=11)
plt.xlim(-0.5, len(x) - 0.5)
plt.ylim(0, 0.12) 
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
#plt.legend(frameon=False, fontsize=11, loc="upper left")
plt.tight_layout()
plt.savefig("/home/sungrae/ntw/score.png", bbox_inches="tight")
plt.close()


plt.figure(figsize=(9, 6), dpi=300)
plt.plot(x, coco_c_mean, label="COCO Karpathy", color="#1f77b4", linewidth=2.0, marker='o', markersize=4)
plt.plot(x, vqav2_val_c_mean, label="VQAv2", color="#ff7f0e", linewidth=2.0, marker='s', markersize=4)
plt.plot(x, stvqa_c_mean, label="STVQA", color="#2ca02c", linewidth=2.0, marker='^', markersize=4)
plt.plot(x, scienceqa_c_mean, label="ScienceQA-IMG", color="#9467bd", linewidth=2.0, marker='D', markersize=4)

plt.title("Attention Contribution of the Last Token", fontsize=11, weight='bold')
plt.xlabel("Layer Index", fontsize=11)
plt.ylabel("Attention Contribution", fontsize=11)
plt.xlim(-0.5, len(x) - 0.5)
plt.ylim(0, 10)
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
plt.legend(frameon=False, fontsize=11, loc="upper left")
plt.tight_layout()
plt.savefig("/home/sungrae/ntw/contribution.png", bbox_inches="tight")
plt.close()




# # --- Confidence & Shift Plot ---
width = 0.5

conf_colors = "#2E8B57"
shift_colors = "#FFA95B"

plt.figure(figsize=(8, 5), facecolor="white")
plt.bar(x - width/2, coco_confidence, width=width, color=conf_colors, label="Confidence ≥ 0.8", edgecolor="black", linewidth=1.5, alpha=0.95)
plt.bar(x + width/2, coco_shift, width=width, color=shift_colors, label="Token Shift", edgecolor="black", linewidth=1.5, alpha=0.95)

plt.title("Confidence Stabilization and Token Shift across Layers", fontsize=12, weight='bold')
plt.xlabel("Layer Index", fontsize=11)
plt.ylabel("Count", fontsize=11)
plt.xticks(x, [str(i) for i in x])
#plt.legend(frameon=False, fontsize=11, loc="upper left")
plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

plt.tight_layout()
plt.savefig("/home/sungrae/ntw/coco_conf_shift_plot.png", dpi=300, bbox_inches="tight")
plt.close()



plt.figure(figsize=(8, 5), facecolor="white")
plt.bar(x - width/2, stvqa_confidence, width=width, color=conf_colors, label="Confidence ≥ 0.8", edgecolor="black", linewidth=1.5, alpha=0.95)
plt.bar(x + width/2, stvqa_shift, width=width, color=shift_colors, label="Token Shift", edgecolor="black", linewidth=1.5, alpha=0.95)

plt.title("Confidence Stabilization and Token Shift across Layers", fontsize=12, weight='bold')
plt.xlabel("Layer Index", fontsize=11)
plt.ylabel("Count", fontsize=11)
plt.xticks(x, [str(i) for i in x])
#plt.legend(frameon=False, fontsize=11, loc="upper left")
plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

plt.tight_layout()
plt.savefig("/home/sungrae/ntw/stvqa_conf_shift_plot.png", dpi=300, bbox_inches="tight")
plt.close()



plt.figure(figsize=(8, 5), facecolor="white")
plt.bar(x - width/2, vqav2_val_confidence, width=width, color=conf_colors, label="Confidence ≥ 0.8", edgecolor="black", linewidth=1.5, alpha=0.95)
plt.bar(x + width/2, vqav2_val_shift, width=width, color=shift_colors, label="Token Shift", edgecolor="black", linewidth=1.5, alpha=0.95)

plt.title("Confidence Stabilization and Token Shift across Layers", fontsize=12, weight='bold')
plt.xlabel("Layer Index", fontsize=11)
plt.ylabel("Count", fontsize=11)
plt.xticks(x, [str(i) for i in x])
#plt.legend(frameon=False, fontsize=11, loc="upper left")
plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

plt.tight_layout()
plt.savefig("/home/sungrae/ntw/vqav2_val_conf_shift_plot.png", dpi=300, bbox_inches="tight")
plt.close()



plt.figure(figsize=(8, 5), facecolor="white")
plt.bar(x - width/2, scienceqa_confidence, width=width, color=conf_colors, label="Confidence ≥ 0.8", edgecolor="black", linewidth=1.5, alpha=0.95)
plt.bar(x + width/2, scienceqa_shift, width=width, color=shift_colors, label="Token Shift", edgecolor="black", linewidth=1.5, alpha=0.95)

plt.title("Confidence Stabilization and Token Shift across Layers", fontsize=12, weight='bold')
plt.xlabel("Layer Index", fontsize=11)
plt.ylabel("Count", fontsize=11)
plt.xticks(x, [str(i) for i in x])
#plt.legend(frameon=False, fontsize=11, loc="upper left")
plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

plt.tight_layout()
plt.savefig("/home/sungrae/ntw/sciqa_conf_shift_plot.png", dpi=300, bbox_inches="tight")
plt.close()



generated_tokens = np.array([64, 128, 256, 512, 1024, 2048])


# --- Plot Config ---

plt.figure(figsize=(7, 8), facecolor="white")
x = np.arange(len(generated_tokens))
width = 0.18

colors = {
    "ours": "#2E8B57",     
    "adainfer": "#98C379",   
    "deebert": "#D9EAD3",    
    "baseline": "#B0B0B0"    
}

bar_style = dict(linewidth=1.3, edgecolor="black", alpha=0.95)

# ========== (a) Latency ==========
plt.subplot(2, 1, 1)

plt.bar(x - 1.5*width, ours_latency, width=width, color=colors["ours"], label="Ours", **bar_style)
plt.bar(x - 0.5*width, adainfer_latency, width=width, color=colors["adainfer"], label="AdaInfer", **bar_style)
plt.bar(x + 0.5*width, deebert_latency, width=width, color=colors["deebert"], label="DeeBERT", **bar_style)
plt.bar(x + 1.5*width, baseline_latency, width=width, color=colors["baseline"], label="Baseline", **bar_style)

# # Text annotation (ours 값)
# for i, val in enumerate(ours_latency):
#     plt.text(x[i] - 1.5*width, val + 0.015, f"{val:.2f}×",
#              ha='center', va='bottom', fontsize=9, color="#b2182b", fontweight='bold')
    
# Text annotation (감소율 표시)
for i, val in enumerate(ours_latency):
    reduction = (1 - val / baseline_latency[i]) * 100
    plt.text(x[i] - 1.5*width, val + 0.015, f"−{reduction:.0f}%",
             ha='center', va='bottom', fontsize=9, color="#b2182b", fontweight='bold')


plt.title("(a) Normalized Latency vs. Generated Tokens", fontsize=12, weight="bold")
plt.ylabel("Normalized Latency", fontsize=11)
plt.xticks(x, [str(i) for i in generated_tokens])
plt.ylim(0.7, 1.05)
plt.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
plt.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
plt.legend(frameon=False, fontsize=9, loc="upper left", ncol=4)

# ========== (b) TFLOPs ==========
plt.subplot(2, 1, 2)

plt.bar(x - 1.5*width, ours_tflops, width=width, color=colors["ours"], label="Ours", **bar_style)
plt.bar(x - 0.5*width, adainfer_tflops, width=width, color=colors["adainfer"], label="AdaInfer", **bar_style)
plt.bar(x + 0.5*width, deebert_tflops, width=width, color=colors["deebert"], label="DeeBERT", **bar_style)
plt.bar(x + 1.5*width, baseline_tflops, width=width, color=colors["baseline"], label="Baseline", **bar_style)

# # Text annotation (ours 값)
# for i, val in enumerate(ours_tflops):
#     plt.text(x[i] - 1.5*width, val + 0.015, f"{val:.2f}×",
#              ha='center', va='bottom', fontsize=9, color="#b2182b", fontweight='bold')

# Text annotation (감소율 표시)
for i, val in enumerate(ours_tflops):
    reduction = (1 - val / baseline_tflops[i]) * 100
    plt.text(x[i] - 1.5*width, val + 0.015, f"−{reduction:.0f}%",
             ha='center', va='bottom', fontsize=9, color="#b2182b", fontweight='bold')


plt.title("(b) Normalized TFLOPs vs. Generated Tokens", fontsize=12, weight="bold")
plt.xlabel("Number of Generated Tokens", fontsize=11)
plt.ylabel("Normalized TFLOPs", fontsize=11)
plt.xticks(x, [str(i) for i in generated_tokens])
plt.ylim(0.6, 1.1)
plt.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
plt.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
plt.legend(frameon=False, fontsize=9, loc="upper left", ncol=4)

plt.tight_layout()
plt.savefig("/home/sungrae/ntw/efficiency_eval_figure.png", dpi=400, bbox_inches="tight")
plt.close()


# --- Plot Config (Decoder-Only Results) ---

x = np.arange(len(generated_tokens))
width = 0.18

colors = {
    "ours": "#2E8B57",
    "adainfer": "#98C379",
    "deebert": "#D9EAD3",
    "baseline": "#B0B0B0"
}

bar_style = dict(linewidth=1.3, edgecolor="black", alpha=0.95)


# =====================================================
# (a) Latency Plot
# =====================================================
plt.figure(figsize=(7, 4), facecolor="white")

plt.bar(x - 1.5*width, dec_only_ours_latency, width=width, color=colors["ours"], label="Ours", **bar_style)
plt.bar(x - 0.5*width, dec_only_adainfer_latency, width=width, color=colors["adainfer"], label="AdaInfer", **bar_style)
plt.bar(x + 0.5*width, dec_only_deebert_latency, width=width, color=colors["deebert"], label="DeeBERT", **bar_style)
plt.bar(x + 1.5*width, dec_only_baseline_latency, width=width, color=colors["baseline"], label="Baseline", **bar_style)

# Text annotation
for i, val in enumerate(dec_only_ours_latency):
    reduction = (1 - val / dec_only_baseline_latency[i]) * 100
    plt.text(x[i] - 1.5*width, val + 0.015, f"−{reduction:.0f}%",
             ha='center', va='bottom', fontsize=11, color="#b2182b", fontweight='bold')

plt.ylabel("Normalized Latency", fontsize=11)
plt.xticks(x, [str(i) for i in generated_tokens], fontsize=12)
plt.yticks(fontsize=12)
plt.ylim(0.7, 1.05)
plt.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
plt.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
plt.tight_layout()
plt.savefig("/home/sungrae/ntw/efficiency_eval_decoder_latency.png", dpi=400, bbox_inches="tight")
plt.close()


# =====================================================
# (b) TFLOPs Plot
# =====================================================
plt.figure(figsize=(7, 4), facecolor="white")

plt.bar(x - 1.5*width, dec_only_ours_tflops, width=width, color=colors["ours"], label="Ours", **bar_style)
plt.bar(x - 0.5*width, dec_only_adainfer_tflops, width=width, color=colors["adainfer"], label="AdaInfer", **bar_style)
plt.bar(x + 0.5*width, dec_only_deebert_tflops, width=width, color=colors["deebert"], label="DeeBERT", **bar_style)
plt.bar(x + 1.5*width, dec_only_baseline_tflops, width=width, color=colors["baseline"], label="Baseline", **bar_style)

# Text annotation
for i, val in enumerate(dec_only_ours_tflops):
    reduction = (1 - val / dec_only_baseline_tflops[i]) * 100
    plt.text(x[i] - 1.5*width, val + 0.015, f"−{reduction:.0f}%",
             ha='center', va='bottom', fontsize=11, color="#b2182b")

plt.ylabel("Normalized TFLOPs", fontsize=11)
plt.xticks(x, [str(i) for i in generated_tokens], fontsize=12)
plt.yticks(fontsize=12)
plt.ylim(0.6, 1.1)
plt.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
plt.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
plt.tight_layout()
plt.savefig("/home/sungrae/ntw/efficiency_eval_decoder_tflops.png", dpi=400, bbox_inches="tight")
plt.close()


# x = np.arange(len(confidence))
# width = 0.4

# plt.figure(figsize=(10, 5), facecolor="white")
# plt.bar(x - width/2, confidence, width=width, color="#66c2a5", label="Confidence ≥ 0.8")
# plt.bar(x + width/2, shift, width=width, color="#fc8d62", label="Token Shift")

# plt.title("Confidence Stabilization and Token Shift across Layers")
# plt.xlabel("Layer Index", fontsize=12)
# plt.ylabel("Count", fontsize=12)
# plt.xticks(x, [str(i) for i in x])
# plt.legend(frameon=False, fontsize=10)
# plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

# plt.tight_layout()
# plt.savefig("/home/sungrae/ntw/conf_shift_plot.png", dpi=300, bbox_inches="tight")
# plt.close()



# colors = plt.cm.Greens(np.linspace(0.4, 0.8, len(x)))

# # --- Score Plot ---
# plt.figure(figsize=(10, 5), facecolor="white")
# plt.bar(x, w_mean, color=colors, linewidth=0, edgecolor="none")
# plt.title("Attention Score of the Last Token")
# plt.xlabel("Layers")
# plt.ylabel("Score")
# plt.xlim(-0.5, len(x) - 0.5)
# tick_step = max(1, len(x) // 20)
# plt.xticks(x[::tick_step], [str(i) for i in x[::tick_step]])
# plt.legend()
# plt.tight_layout()

# plt.savefig("/home/sungrae/ntw/score.png", dpi=300, bbox_inches="tight")
# plt.close()

# # --- Contribution Plot ---
# plt.figure(figsize=(10, 5), facecolor="white")
# plt.bar(x, c_mean, color=colors, linewidth=0, edgecolor="none")
# plt.title("Attention Contribution of the Last Token")
# plt.xlabel("Layers")
# plt.ylabel("Contribution")
# plt.xlim(-0.5, len(x) - 0.5)
# plt.xticks(x[::tick_step], [str(i) for i in x[::tick_step]])
# plt.legend()
# plt.tight_layout()

# plt.savefig("/home/sungrae/ntw/contribution.png", dpi=300, bbox_inches="tight")
# plt.close()