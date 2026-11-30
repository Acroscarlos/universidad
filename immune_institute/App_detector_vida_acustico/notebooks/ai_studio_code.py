from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# 1. Datos reales extraídos directamente de las 20 épocas de tu entrenamiento en GPU RTX 4060
epocas = np.arange(1, 21)

train_loss = [
    0.6294, 0.4764, 0.4164, 0.3880, 0.3755, 0.3624, 0.3483, 0.3560, 0.3344, 0.3313,
    0.3212, 0.3194, 0.3050, 0.3133, 0.2982, 0.2899, 0.2784, 0.2837, 0.2694, 0.2664
]

val_loss = [
    0.4418, 0.4006, 0.4102, 0.3853, 0.3396, 0.3835, 0.3393, 0.3285, 0.3065, 0.3454,
    0.3297, 0.3336, 0.3456, 0.3097, 0.3015, 0.3303, 0.3065, 0.3491, 0.3184, 0.3089
]

val_f1_macro = [
    0.7452, 0.7722, 0.7450, 0.7766, 0.8241, 0.7869, 0.8219, 0.8381, 0.8251, 0.8044,
    0.8350, 0.8057, 0.8493, 0.8512, 0.8458, 0.7989, 0.8487, 0.7977, 0.8631, 0.8459
]

# 2. Configuración estética estilo IMMUNE (AURA 5)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "figure.dpi": 300
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

# --- PANEL IZQUIERDO: EVOLUCIÓN DE LA PÉRDIDA (TRAIN LOSS VS. VAL LOSS) ---
ax1.plot(epocas, train_loss, color="#004B57", linewidth=2.2, marker="o", markersize=4.5, label="Pérdida Entrenamiento (Train Loss)")
ax1.plot(epocas, val_loss, color="#00C4B3", linewidth=2.2, linestyle="--", marker="s", markersize=4.5, label="Pérdida Validación (Val Loss)")
ax1.axvline(x=19, color="#D35400", linestyle=":", linewidth=1.5, alpha=0.85, label="Checkpoint Óptimo (Época 19)")
ax1.scatter([19], [val_loss[18]], color="#D35400", s=85, zorder=5)

ax1.set_title("Convergencia de la Función de Pérdida (Cross-Entropy)", fontweight="bold", color="#004B57", pad=8)
ax1.set_xlabel("Época de Entrenamiento")
ax1.set_ylabel("Pérdida Ponderada (Loss)")
ax1.set_xticks(np.arange(1, 21, 2))
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)

# --- PANEL DERECHO: EVOLUCIÓN DEL F1-SCORE MACRO EN VALIDACIÓN ---
ax2.plot(epocas, val_f1_macro, color="#004B57", linewidth=2.3, marker="o", markersize=4.8, label="Val F1-Score Macro")
ax2.fill_between(epocas, val_f1_macro, 0.72, color="#00C4B3", alpha=0.12)

# Destacar el punto óptimo en la Época 19 (0.8631)
ax2.axvline(x=19, color="#D35400", linestyle=":", linewidth=1.5, alpha=0.85)
ax2.scatter([19], [0.8631], color="#D35400", s=110, zorder=6, label="Óptimo Promovido: 0.8631 (Época 19)")
ax2.annotate(
    "Mejor Modelo (Época 19)\nF1-Macro = 0.8631",
    xy=(19, 0.8631),
    xytext=(12.2, 0.858),
    arrowprops=dict(arrowstyle="->", color="#D35400", lw=1.4),
    fontsize=8.5,
    fontweight="bold",
    color="#004B57",
    bbox=dict(boxstyle="round,pad=0.3", fc="#FFF3CD", ec="#D35400", lw=1)
)

ax2.set_title("Evolución del F1-Score Macro en Validación (AURA 5)", fontweight="bold", color="#004B57", pad=8)
ax2.set_xlabel("Época de Entrenamiento")
ax2.set_ylabel("F1-Score Macro")
ax2.set_ylim(0.72, 0.885)
ax2.set_xticks(np.arange(1, 21, 2))
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)

plt.tight_layout()

# Guardar automáticamente en la carpeta actual y en img_immune (si existe)
plt.savefig("evolucion_epocas_crnn.png", dpi=300, bbox_inches="tight")
if Path("img_immune").exists():
    plt.savefig("img_immune/evolucion_epocas_crnn.png", dpi=300, bbox_inches="tight")

print("[OK] Gráfica 'evolucion_epocas_crnn.png' generada exitosamente.")
plt.show()