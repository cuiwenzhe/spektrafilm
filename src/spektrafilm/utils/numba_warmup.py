from spektrafilm.utils.fast_stats import warmup_fast_stats
from spektrafilm.utils.lut import warmup_luts
from spektrafilm.utils.fast_interp import warmup_fast_interp
from spektrafilm.utils.fast_gaussian_filter import warmup_fast_gaussian_filter
from spektrafilm.utils.numba_boost_hightlights import warmup_boost_highlights
from spektrafilm.utils.fast_cam16ucs import warmup_fast_cam16ucs
from spektrafilm.model.grain import warmup_grain_kernels
from spektrafilm.utils.fast_color import warmup_fast_color
from spektrafilm.utils.fast_math import warmup_fast_math
from spektrafilm.model.glare import warmup_glare

# precompile numba functions
def warmup():
    warmup_fast_stats()
    warmup_luts()
    warmup_fast_interp()
    warmup_fast_gaussian_filter()
    warmup_boost_highlights()
    warmup_fast_cam16ucs()
    warmup_grain_kernels()
    warmup_fast_color()
    warmup_fast_math()
    warmup_glare()
