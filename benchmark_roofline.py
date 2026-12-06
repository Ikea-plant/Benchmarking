import time
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
import matplotlib.pyplot as plt

DRAM_BW_GBPS = 67.0
PEAK_GFLOPS_REF = {
    "cpu": 120.0,     # Approximate reference ceiling for plotting context
    "mps": 2600.0,    # Approximate FP16/FP32 MPS reference ceiling
    "coreml": 5500.0, # Approximate ANE/CoreML reference ceiling
}


class SmallVisionBlock(nn.Module):
    """Compact vision-like projection + FFN model with clear named layers."""
    def __init__(self, embed_dim=256, mlp_dim=1024):
        super().__init__()
        self.patch_conv = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16, bias=False)
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.attn_out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.ffn_up = nn.Linear(embed_dim, mlp_dim, bias=False)
        self.ffn_down = nn.Linear(mlp_dim, embed_dim, bias=False)

    def forward(self, img):
        # img: [B, 3, 224, 224] -> tokens: [B, 196, embed_dim]
        x = self.patch_conv(img).flatten(2).transpose(1, 2)
        _ = self.qkv_proj(x)
        y = self.attn_out(x)
        h = torch.relu(self.ffn_up(y))
        out = self.ffn_down(h)
        return out


def estimate_layer_flops_and_bytes(layer_name, x_shape, out_shape, weight_numel, dtype_bytes=4):
    """Estimate MAC FLOPs and minimum read+write bytes (ignoring intermediate cache hits)."""
    out_elems = int(np.prod(out_shape))
    in_elems = int(np.prod(x_shape))

    if layer_name == "patch_conv":
        # Conv2d: [B, C_in, H_out, W_out], kernel 16x16, C_out = out_shape[1]
        _, _, h_out, w_out = out_shape
        c_in = x_shape[1]
        k_area = 16 * 16
        macs = int(np.prod(out_shape)) * c_in * k_area
    else:
        # Linear: x [B, T, K] -> out [B, T, N], weight_numel = K * N
        in_features = x_shape[-1]
        macs = out_elems * in_features

    flops = 2.0 * macs
    bytes_moved = (in_elems + out_elems + weight_numel) * dtype_bytes
    ai = flops / max(1.0, float(bytes_moved))
    return flops, bytes_moved, ai


def time_torch_layer(module, inp, device, warmup=15, iters=50):
    module = module.to(device).eval()
    inp = inp.to(device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = module(inp)
        if device.type == "mps":
            torch.mps.synchronize()

        times = []
        for _ in range(iters):
            if device.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            _ = module(inp)
            if device.type == "mps":
                torch.mps.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)

    return float(np.median(times))


def time_coreml_layer(module, inp, warmup=10, iters=30):
    module = module.cpu().eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, inp.cpu())
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=inp.shape)],
        compute_units=ct.ComputeUnit.ALL,
    )
    sample = {"input": inp.cpu().numpy()}

    for _ in range(warmup):
        _ = mlmodel.predict(sample)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = mlmodel.predict(sample)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    return float(np.median(times))


def main():
    batch_size = 1
    embed_dim = 256
    mlp_dim = 1024
    num_tokens = (224 // 16) * (224 // 16)  # 196

    model = SmallVisionBlock(embed_dim=embed_dim, mlp_dim=mlp_dim).eval()
    img = torch.randn(batch_size, 3, 224, 224)

    with torch.inference_mode():
        feat_tokens = model.patch_conv(img).flatten(2).transpose(1, 2)
        feat_attn = model.attn_out(feat_tokens)
        feat_up = torch.relu(model.ffn_up(feat_attn))

        layer_specs = [
            ("patch_conv", model.patch_conv, img, feat_tokens.transpose(1, 2).reshape(batch_size, embed_dim, 14, 14), model.patch_conv.weight.numel()),
            ("qkv_proj", model.qkv_proj, feat_tokens, model.qkv_proj(feat_tokens), model.qkv_proj.weight.numel()),
            ("attn_out", model.attn_out, feat_tokens, feat_attn, model.attn_out.weight.numel()),
            ("ffn_up", model.ffn_up, feat_attn, model.ffn_up(feat_attn), model.ffn_up.weight.numel()),
            ("ffn_down", model.ffn_down, feat_up, model.ffn_down(feat_up), model.ffn_down.weight.numel()),
        ]

    backends = ["cpu"]
    if torch.backends.mps.is_available():
        backends.append("mps")
    backends.append("coreml")

    records = []
    for name, mod, inp, out, w_numel in layer_specs:
        flops, _, ai = estimate_layer_flops_and_bytes(name, inp.shape, out.shape, w_numel, dtype_bytes=4)
        for be in backends:
            if be == "cpu":
                dt = time_torch_layer(mod, inp, torch.device("cpu"))
            elif be == "mps":
                dt = time_torch_layer(mod, inp, torch.device("mps"))
            else:
                dt = time_coreml_layer(mod, inp)

            achieved_gflops = (flops / dt) / 1e9
            bw_cap_gflops = ai * DRAM_BW_GBPS
            records.append({
                "layer": name,
                "backend": be,
                "ai": ai,
                "latency_ms": dt * 1e3,
                "achieved_gflops": achieved_gflops,
                "bw_cap_gflops": bw_cap_gflops,
            })
            print(
                f"{name:10s} | {be:6s} | AI={ai:6.2f} FLOP/B | "
                f"Lat={dt*1e3:6.3f} ms | Perf={achieved_gflops:7.2f} GFLOP/s"
            )

    # Plot Roofline chart
    plt.figure(figsize=(9, 6))
    ai_grid = np.logspace(-1, 3, 200)
    bw_line = ai_grid * DRAM_BW_GBPS
    plt.loglog(ai_grid, bw_line, "--", color="black", linewidth=1.8, label=f"DRAM BW Ceiling ({DRAM_BW_GBPS} GB/s)")

    for be, peak in PEAK_GFLOPS_REF.items():
        if be in backends:
            roof = np.minimum(peak, bw_line)
            plt.loglog(ai_grid, roof, linewidth=1.5, alpha=0.75, label=f"{be.upper()} Roofline ({peak:.0f} GFLOP/s)")

    markers = {"cpu": "o", "mps": "^", "coreml": "s"}
    for be in backends:
        sub = [r for r in records if r["backend"] == be]
        xs = [r["ai"] for r in sub]
        ys = [r["achieved_gflops"] for r in sub]
        plt.scatter(xs, ys, marker=markers.get(be, "o"), s=75, label=f"Measured ({be})")
        for r in sub:
            plt.annotate(r["layer"], (r["ai"], r["achieved_gflops"]), textcoords="offset points", xytext=(4, 4), fontsize=8)

    plt.xlabel("Arithmetic Intensity (FLOPs / Byte)")
    plt.ylabel("Attained Performance (GFLOP/s)")
    plt.title("M1 Layer Roofline Analysis (67 GB/s Memory Bandwidth Ceiling)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig("m1_roofline.png", dpi=160)
    print("Saved Roofline plot to m1_roofline.png")


if __name__ == "__main__":
    main()