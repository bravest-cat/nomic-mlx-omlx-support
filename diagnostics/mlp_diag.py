print("=" * 70)
print("MLP INTERNAL DIAGNOSTIC")
print("=" * 70)

# HF
with torch.no_grad():
    hf_x = hf_norm1
    hf_y = hf.encoder.layers[0].mlp.fc11(hf_x)
    hf_gate = hf.encoder.layers[0].mlp.fc12(hf_x)
    hf_silu = torch.nn.functional.silu(hf_gate)
    hf_mul = hf_y * hf_silu
    hf_out = hf.encoder.layers[0].mlp.fc2(hf_mul)

# MLX
mlx_x = mx.array(hf_norm1.detach().cpu().numpy())

mlx_layer = mlx.layers[0]

mlx_y = mlx_layer.mlp.fc11(mlx_x)
mlx_gate = mlx_layer.mlp.fc12(mlx_x)
mlx_silu = mx.sigmoid(mlx_gate) * mlx_gate
mlx_mul = mlx_y * mlx_silu
mlx_out = mlx_layer.mlp.fc2(mlx_mul)

mx.eval(
    mlx_y,
    mlx_gate,
    mlx_silu,
    mlx_mul,
    mlx_out,
)

def compare(name, a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    print("\n" + name)
    print("-" * 70)
    print("max diff :", np.max(np.abs(a - b)))
    print("mean diff:", np.mean(np.abs(a - b)))

    aa = a.reshape(-1)
    bb = b.reshape(-1)

    print(
        "cosine   :",
        np.dot(aa, bb) /
        (np.linalg.norm(aa) * np.linalg.norm(bb))
    )

compare(
    "FC11",
    hf_y.cpu().numpy(),
    mlx_y,
)

compare(
    "FC12 / GATE",
    hf_gate.cpu().numpy(),
    mlx_gate,
)

compare(
    "SILU",
    hf_silu.cpu().numpy(),
    mlx_silu,
)

compare(
    "GATED PRODUCT",
    hf_mul.cpu().numpy(),
    mlx_mul,
)

compare(
    "FC2 / FINAL MLP",
    hf_out.cpu().numpy(),
    mlx_out,
)
