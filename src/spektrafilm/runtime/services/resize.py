from __future__ import annotations

import numpy as np
from skimage.transform import rescale

from spektrafilm.utils.crop_resize import crop_image


class ResizingService:
    """Shared resize/crop operations used by runtime stages."""

    def __init__(self, io_params, film_format_mm: float):
        self._io = io_params
        self.film_format_mm = film_format_mm
        self.pixel_size_um = None

    def crop_and_rescale(self, image: np.ndarray) -> np.ndarray:
        self.pixel_size_um = self.film_format_mm * 1000 / np.max(image.shape[0:2])

        if self._io.crop:
            image = crop_image(image, center=self._io.crop_center, size=self._io.crop_size)            

        if self._io.upscale_factor != 1.0:
            self.pixel_size_um /= self._io.upscale_factor
            image = rescale(
                image,
                self._io.upscale_factor,
                channel_axis=2,
                order=3,
            )
        return image
    
    def small_preview(self, image: np.ndarray,
                      max_size: int = 256) -> np.ndarray:
        """Block-mean downsample for exposure metering.

        Replaces skimage.rescale(order=0), whose implicit anti-aliasing
        Gaussian (sigma ~ factor/2, single-threaded scipy) cost ~1 s on a
        16 MP frame. An integer block average reads the image once and is
        a better luminance estimator than blur + nearest sampling anyway.
        """
        factor = int(np.ceil(max(image.shape[0:2]) / max_size))
        if factor <= 1:
            return image
        h = (image.shape[0] // factor) * factor
        w = (image.shape[1] // factor) * factor
        if h == 0 or w == 0:
            return image
        # Two partial sums over contiguous trailing axes: ~5x faster than a
        # single mean(axis=(1, 3)) on the 5-D view.
        tail = image.shape[2:]
        rows = image[:h, :w].reshape(h // factor, factor, -1).sum(axis=1)
        cols = rows.reshape(h // factor, w // factor, factor, *tail).sum(axis=2)
        return cols / (factor * factor)
