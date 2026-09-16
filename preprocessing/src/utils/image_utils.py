import matplotlib.pyplot as plt
import numpy as np

def plot_before_after(original: np.ndarray, processed: np.ndarray, title: str = "Comparación"):
    """
    Utilidad para QA visual.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Ajuste si es float o no
    if original.dtype != np.uint8 and original.max() <= 1.0:
        original = np.clip(original, 0, 1)
        
    if processed.dtype != np.uint8 and processed.max() <= 1.0:
        processed = np.clip(processed, 0, 1)
        
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    axes[1].imshow(processed)
    axes[1].set_title("Procesada")
    axes[1].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
