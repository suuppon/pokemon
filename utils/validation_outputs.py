import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def save_confusion_matrix(output_dir, y_true, y_pred, class_label_map, filename_prefix):
    labels = list(range(len(class_label_map)))
    class_names = [label for label, _ in sorted(class_label_map.items(), key=lambda item: item[1])]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    matrix_df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    csv_path = output_dir / f"{filename_prefix}_confusion_matrix.csv"
    png_path = output_dir / f"{filename_prefix}_confusion_matrix.png"
    matrix_df.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title(f"{filename_prefix} Validation Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    return csv_path, png_path


def save_validation_confusion_matrices(output_dir, validation_results, class_label_map):
    saved_paths = []
    y_true = validation_results["y_true"]
    for model_name in ["decision_tree", "mlp", "ensemble"]:
        y_pred = validation_results[f"{model_name}_pred"]
        saved_paths.append(
            save_confusion_matrix(
                output_dir,
                y_true,
                y_pred,
                class_label_map,
                f"validation_{model_name}",
            )
        )
    return saved_paths
