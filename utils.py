import numpy as np


def _vectorized_conv_rgb(img_rgb: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Vectorized 2D convolution per RGB channel using shift-and-weight accumulation.
    Expects img in shape (H, W, 4) RGBA. Alpha channel is passed through unchanged.
    """
    h, w, c = img_rgb.shape
    assert c == 4, "Expected RGBA input"

    k = kernel.astype(np.float64)
    ksize = k.shape[0]
    pad = ksize // 2

    # Split channels
    rgb = img_rgb[:, :, :3].astype(np.float64)
    alpha = img_rgb[:, :, 3:4].astype(np.float64)

    # Pad spatially with edge values to maintain size
    padded = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    out = np.zeros_like(rgb, dtype=np.float64)
    for i in range(ksize):
        for j in range(ksize):
            weight = k[i, j]
            if weight == 0:
                continue
            out += weight * padded[i:i+h, j:j+w, :]
    return np.concatenate([
        np.clip(out, 0, 255).astype(np.uint8),
        np.clip(alpha, 0, 255).astype(np.uint8)
    ], axis=2)


def _normalize_kernel(kernel: np.ndarray) -> np.ndarray:
    s = kernel.sum()
    if abs(s) > 1e-12:
        return kernel / s
    return kernel  # Avoid divide-by-zero for edge/emboss kernels


def apply_convolution(img_rgba: np.ndarray, kernel: np.ndarray, *, normalize: bool = True, grayscale: bool = False) -> np.ndarray:
    """Apply 2D convolution to an RGBA image with a square 3x3 or 5x5 kernel.

    - normalize=True: kernel values are scaled to sum to 1 when sum != 0
    - grayscale=True: convert to perceptual luma before convolution, then re-expand to RGBA
    """
    if normalize:
        kernel = _normalize_kernel(kernel)

    if grayscale:
        # Perceptual luma (Rec. 601) on RGB, preserve alpha
        rgb = img_rgba[:, :, :3].astype(np.float64)
        a = img_rgba[:, :, 3:4]
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float64)
        h, w = luma.shape
        ksize = kernel.shape[0]
        pad = ksize // 2
        padded = np.pad(luma, ((pad, pad), (pad, pad)), mode="edge")
        out = np.zeros_like(luma)
        for i in range(ksize):
            for j in range(ksize):
                weight = kernel[i, j]
                if weight == 0:
                    continue
                out += weight * padded[i:i+h, j:j+w]
        out = np.clip(out, 0, 255).astype(np.uint8)
        out_rgb = np.stack([out, out, out], axis=2)
        return np.concatenate([out_rgb, a], axis=2)

    return _vectorized_conv_rgb(img_rgba, kernel)