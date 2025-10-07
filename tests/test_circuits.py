import json
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

def load_circuit_profile(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)

def plot_circuit_from_json(profile_data, show_apex=True):
    corners = profile_data["corners"]

    x = [corner['X'] for corner in corners]
    y = [corner['Y'] for corner in corners]
    labels = [corner['Corner'] for corner in corners]

    plt.figure(figsize=(10, 8))
    plt.plot(x, y, '-o', label='Track corners')

    if show_apex:
        apex_x = [corner['ApexX'] for corner in corners if corner.get('ApexX') is not None]
        apex_y = [corner['ApexY'] for corner in corners if corner.get('ApexY') is not None]
        plt.scatter(apex_x, apex_y, color='red', marker='x', label='Apex points')

    for i, (cx, cy) in enumerate(zip(x, y)):
        plt.text(cx, cy, str(labels[i]), fontsize=8, ha='center', va='center')

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(f"Circuit Track: {profile_data['circuit_name'].replace('_', ' ').title()}")
    plt.axis('equal')
    plt.legend()
    plt.grid(True)
    plt.show()

# Example usage:
json_path = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles/2018_monaco_grand_prix_circuit_profile.json")
json_path2 = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles/2023_monaco_grand_prix_circuit_profile.json")


def statistical_apex(apex_rows, method="median_s"):
    # apex_rows: list of dicts from apex_from_window with 'apex_s','apex_x','apex_y'
    s_vals = np.array([r["apex_s"] for r in apex_rows])
    x_vals = np.array([r["apex_x"] for r in apex_rows])
    y_vals = np.array([r["apex_y"] for r in apex_rows])

    if method == "median_xy":
        return {
            "apex_ref_s": float(np.median(s_vals)),
            "apex_ref_x": float(np.median(x_vals)),
            "apex_ref_y": float(np.median(y_vals)),
        }
    else:  # median in s, then take nearest xy to keep on-track
        s_med = float(np.median(s_vals))
        j = int(np.argmin(np.abs(s_vals - s_med)))
        return {
            "apex_ref_s": s_med,
            "apex_ref_x": float(x_vals[j]),
            "apex_ref_y": float(y_vals[j]),
        }

def apex_offsets(lap_apex, ref):
    return {
        **lap_apex,
        "apex_offset_s": lap_apex["apex_s"] - ref["apex_ref_s"],
        "apex_offset_xy": float(np.hypot(lap_apex["apex_x"]-ref["apex_ref_x"],
                                         lap_apex["apex_y"]-ref["apex_ref_y"]))
    }

import json
import matplotlib.pyplot as plt

def load_circuit_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def plot_circuit(ax, data, label):
    corners = data['corners']
    
    x_vals = [corner['X'] for corner in corners]
    y_vals = [corner['Y'] for corner in corners]
    apex_x = [corner['ApexX'] for corner in corners if corner['ApexX'] is not None]
    apex_y = [corner['ApexY'] for corner in corners if corner['ApexY'] is not None]
    corner_labels = [corner['Corner'] for corner in corners]

    ax.plot(x_vals, y_vals, marker='o', label='Track corners')
    ax.scatter(apex_x, apex_y, color='red', marker='x', label='Apex points')
    
    for i, txt in enumerate(corner_labels):
        ax.annotate(txt, (x_vals[i], y_vals[i]), fontsize=7)
    
    ax.set_title(f"Monaco {label}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.axis('equal')
    ax.legend()

# === Paths to your JSON profiles ===
monaco_2018_path = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles/2018_monaco_grand_prix_circuit_profile.json")
monaco_2023_path = Path("/Users/nooralindeflaten/f1_ML_predictor/data/processed/circuit_profiles/2023_monaco_grand_prix_circuit_profile.json")

# === Load and plot ===
monaco_2018 = load_circuit_json(monaco_2018_path)
monaco_2023 = load_circuit_json(monaco_2023_path)

fig, axs = plt.subplots(1, 2, figsize=(14, 6))

plot_circuit(axs[0], monaco_2018, "2018")
plot_circuit(axs[1], monaco_2023, "2023")

plt.tight_layout()
plt.show()
