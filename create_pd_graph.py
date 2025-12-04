import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
def build_pd_points_and_labels(pd_list, samples_per_dim=150):
    births = []
    deaths = []
    labels = []

    for dim, arr in enumerate(pd_list):
        arr = np.asarray(arr)  

        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected shape (N, 2) for dim {dim}, got {arr.shape}")

     
        finite_mask = np.isfinite(arr).all(axis=1)
        arr = arr[finite_mask]

        if arr.size == 0:
            continue


        pers = arr[:, 1] - arr[:, 0]

        if samples_per_dim is not None and arr.shape[0] > samples_per_dim:
            idx = np.argsort(pers)[::-1][:samples_per_dim]
            arr = arr[idx]

        n_points = arr.shape[0]

        births.append(arr[:, 0])
        deaths.append(arr[:, 1])
        labels.append(np.full(n_points, dim, dtype=int))

    if not births:
        raise ValueError("No points left after filtering.")

    birth_all = np.concatenate(births)
    death_all = np.concatenate(deaths)
    dim_labels = np.concatenate(labels)

    return birth_all, death_all, dim_labels

pd = [np.load(os.path.join("/home/ubuntu/data/raw_data/CBIS-DDSM/persistence_diagram/1.3.6.1.4.1.9590.100.1.2.47414316010368386519740343172775938548", f'dim_{x}.npy')) for x in range(0, 2)]

birth, death, dim_labels = build_pd_points_and_labels(pd, samples_per_dim=150)

colors = np.where(dim_labels == 0, "blue", "red")

fig, ax = plt.subplots(figsize=(6, 6))

ax.scatter(birth, death, c=colors, s=10, alpha=0.8)
dmin = min(birth.min(), death.min())
dmax = max(birth.max(), death.max())
ax.plot([dmin, dmax], [dmin, dmax], "k--", linewidth=1)

ax.set_xlabel("Birth")
ax.set_ylabel("Death")
ax.set_title("Persistence Diagram (H₀ = blue, H₁ = red)")
ax.set_aspect("equal", adjustable="box")
from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="blue", label="H₀"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="red",  label="H₁"),
]
ax.legend(handles=legend_elems)

plt.tight_layout()
plt.savefig("pd_birth_death_raw.png", dpi=300, bbox_inches="tight")
plt.close(fig)
