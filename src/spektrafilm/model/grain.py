import numpy as np
import scipy
import scipy.ndimage
from spektrafilm.model.density_curves import interp_density_cmy_layers
from spektrafilm.runtime.params_schema import GrainParams
from numba import njit, prange
from spektrafilm.utils.dtypes import as_image, image_dtype, is_gpu_array, like
from spektrafilm.utils.fast_stats import fast_binomial, fast_poisson, fast_lognormal_from_mean_std, _binomial_one, _poisson_one
from spektrafilm.utils.fast_gaussian_filter import fast_gaussian_filter

################################################################################
# Grain (very simple model)
################################################################################


################################################################################
# Fused numba kernels (use_fast_stats=True path)
#
# One pass per pixel over all sublayers and channels: clip, saturation,
# Poisson seeds, Binomial development and scaling are computed in registers
# instead of as six full-size numpy temporaries per layer. Same distribution
# as layer_particle_model(method='poisson_binomial', use_fast_stats=True).
################################################################################

@njit(inline='always', cache=True)
def _grain_sample(density, density_max, n_particles, uniformity):
    p = np.float64(density) / density_max
    if p < 1e-6:
        p = 1e-6
    elif p > 1.0 - 1e-6:
        p = 1.0 - 1e-6
    saturation = 1.0 - p * uniformity * (1.0 - 1e-6)
    # Binomial(Poisson(lam), p) is exactly Poisson(lam * p) (Poisson
    # thinning), so one draw replaces the seeds + development pair.
    developed = _poisson_one(n_particles / saturation * p)
    return developed * (density_max / n_particles) * saturation


@njit(parallel=True, cache=True)
def _grain_layers_fused(density_layers, density_max_layers, n_particles, uniformity, out):
    # density_layers: (H, W, S, C); density_max_layers, n_particles: (S, C);
    # uniformity: (C,); out: (H, W, C) receives the sum over sublayers.
    H, W, S, C = density_layers.shape
    for i in prange(H):
        for j in range(W):
            for ch in range(C):
                acc = 0.0
                for sl in range(S):
                    acc += _grain_sample(density_layers[i, j, sl, ch],
                                         density_max_layers[sl, ch],
                                         n_particles[sl, ch],
                                         uniformity[ch])
                out[i, j, ch] = acc


@njit(parallel=True, cache=True)
def _grain_layer_single(density_layers, sl, ch, density_max, n_particles, uniformity, out2d):
    H, W = out2d.shape
    for i in prange(H):
        for j in range(W):
            out2d[i, j] = _grain_sample(density_layers[i, j, sl, ch],
                                        density_max, n_particles, uniformity)


@njit(parallel=True, cache=True)
def _multiply_lognormal_clumping(data, std):
    # In-place data *= LogNormal(mean=1, std=std), same parametrisation as
    # fast_lognormal_from_mean_std with mean_arr == 1.
    sigma2 = np.log(1.0 + std * std)
    sigma = np.sqrt(sigma2)
    mu = -sigma2 / 2.0
    flat = data.ravel()
    for i in prange(flat.shape[0]):
        flat[i] = np.float64(flat[i]) * np.exp(mu + sigma * np.random.randn())


def _dye_cloud_blur_is_identity(sigma, truncate=3.0):
    # fast_gaussian_filter builds a FIR kernel of radius int(truncate*sigma+0.5);
    # radius 0 is a single unit tap, i.e. an exact copy.
    return int(truncate * float(sigma) + 0.5) == 0


def warmup_grain_kernels():
    d = np.full((4, 4, 3, 3), 0.5)
    dm = np.full((3, 3), 2.0)
    npp = np.full((3, 3), 50.0)
    u = np.full(3, 0.98)
    out = np.zeros((4, 4, 3))
    _grain_layers_fused(d, dm, npp, u, out)
    _grain_layer_single(d, 0, 0, 2.0, 50.0, 0.98, out[:, :, 0].copy())
    _multiply_lognormal_clumping(out, 0.3)

def layer_particle_model(density,
                         density_max=2.2,
                         n_particles_per_pixel=10,
                         grain_uniformity=0.98,
                         seed=None,
                         blur_particle=0.0,
                         method='poisson_binomial',
                         use_fast_stats=False,
                         ):
    if seed is not None:
        np.random.seed(seed) # scipy uses np.random
    
    probability_of_development = density/density_max
    probability_of_development = np.clip(probability_of_development, 1e-6, 1-1e-6) # for safe calc
    od_particle = density_max/n_particles_per_pixel
    
    grain = np.zeros_like(density)
    if method=='gamma_beta':
        gamma_rvs = scipy.stats.gamma.rvs
        beta_rvs = scipy.stats.beta.rvs
        seeds = gamma_rvs(n_particles_per_pixel/(1-grain_uniformity+1e-6), size=density.shape) * (1-grain_uniformity+1e-6)
        grain = beta_rvs(probability_of_development*n_particles_per_pixel,
                        (1-probability_of_development)*n_particles_per_pixel)*seeds*od_particle
    elif method=='poisson_binomial':
        if use_fast_stats:
            binom_rvs = fast_binomial
            poisson_rvs = fast_poisson
        else:
            binom_rvs = scipy.stats.binom.rvs
            poisson_rvs = scipy.stats.poisson.rvs
        saturation = 1 - probability_of_development*grain_uniformity*(1-1e-6)
        seeds = poisson_rvs(n_particles_per_pixel/saturation)
        grain = binom_rvs(seeds, probability_of_development)
        grain = np.double(grain)*od_particle*saturation
    
    if blur_particle>0:
        # grain = scipy.ndimage.gaussian_filter(grain, blur_particle*np.sqrt(od_particle))
        grain = fast_gaussian_filter(grain, blur_particle*np.sqrt(od_particle))
    return grain

def add_micro_structure(density_cmy_out, micro_structure, pixel_size_um):
    grain_micro_structure_blur_pixel = micro_structure[0]/pixel_size_um
    grain_micro_structure_sigma = micro_structure[1]*0.001/pixel_size_um  # grain microstructure[1] is in nm
    if grain_micro_structure_sigma > 0.05:
        if grain_micro_structure_blur_pixel>0.4:
            if is_gpu_array(density_cmy_out):
                from spektrafilm.gpu import kernels as G
                clumping = G.lognormal_const(density_cmy_out.shape, 1.0, grain_micro_structure_sigma, dtype=density_cmy_out.dtype)
            else:
                clumping = fast_lognormal_from_mean_std(np.ones_like(density_cmy_out),
                                                        np.ones_like(density_cmy_out)*grain_micro_structure_sigma)
            # clumping = scipy.ndimage.gaussian_filter(clumping, (grain_micro_structure_blur_pixel,
            #                                                     grain_micro_structure_blur_pixel, 0))
            clumping = fast_gaussian_filter(clumping, grain_micro_structure_blur_pixel, overwrite=True)
            density_cmy_out *= clumping
        else:
            density_cmy_out = as_image(density_cmy_out)
            if is_gpu_array(density_cmy_out):
                from spektrafilm.gpu import kernels as G
                G.lognormal_multiply_inplace(density_cmy_out, float(grain_micro_structure_sigma))
            else:
                _multiply_lognormal_clumping(density_cmy_out, float(grain_micro_structure_sigma))
    return density_cmy_out

def apply_grain_to_density(density_cmy,
                           pixel_size_um=10,
                           particle_area_um2=0.2,
                           particle_scale=[1,0.8,3],
                           density_min=[0.03,0.06,0.04],
                           density_max_curves=[2.2,2.2,2.2],
                           grain_uniformity=[0.98,0.98,0.98],
                           grain_blur=1.0,
                           n_sub_layers=1,
                           fixed_seed=None,
                           use_fast_stats=False,
                           ):
    density_min = np.array(density_min)
    density_max = density_max_curves + density_min
    pixel_area_um2 = pixel_size_um**2
    particle_area_um2 = particle_area_um2*np.array(particle_scale)
    n_particles_per_pixel = pixel_area_um2/particle_area_um2
    sigma_blur_pixel = grain_blur
    
    if fixed_seed is not None:
        seed = None
    else:
        seed = [0, 1, 2]
    
    if n_sub_layers>1:
        n_particles_per_pixel /= n_sub_layers
    
    density_cmy += density_min
    density_cmy_out = np.zeros_like(density_cmy)
    for ch in np.arange(3):
        for sl in np.arange(n_sub_layers):
            density_cmy_out[:,:,ch] += layer_particle_model(density_cmy[:,:,ch],
                                                            density_max=density_max[ch],
                                                            n_particles_per_pixel=n_particles_per_pixel[ch],
                                                            grain_uniformity=grain_uniformity[ch],
                                                            seed=seed[ch] + sl*10,
                                                            use_fast_stats=use_fast_stats)
    density_cmy_out /= n_sub_layers
    density_cmy_out -= density_min
    
    if sigma_blur_pixel>0.4:
        # density_cmy_out = scipy.ndimage.gaussian_filter(density_cmy_out, (sigma_blur_pixel, sigma_blur_pixel, 0))
        density_cmy_out = fast_gaussian_filter(density_cmy_out, sigma_blur_pixel)
        
    return density_cmy_out


def _is_deferred(density_cmy_layers):
    # the GPU handle from interp_density_cmy_layers(..., deferred=True)
    return hasattr(density_cmy_layers, 'materialize')


def _apply_grain_layers_fast(density_cmy_layers, density_cmy_out,
                             density_max_layers, n_particles_per_pixel,
                             grain_uniformity, grain_blur_dye_clouds_um):
    on_gpu = _is_deferred(density_cmy_layers)
    if not on_gpu:
        density_cmy_layers = as_image(density_cmy_layers)
    density_max_layers = np.ascontiguousarray(density_max_layers, dtype=np.float64)
    n_particles_per_pixel = np.ascontiguousarray(n_particles_per_pixel, dtype=np.float64)
    uniformity = np.ascontiguousarray(grain_uniformity, dtype=np.float64)
    od_particle = density_max_layers / n_particles_per_pixel
    sigma_blur = grain_blur_dye_clouds_um * np.sqrt(od_particle)
    blur_is_identity = grain_blur_dye_clouds_um <= 0 or all(_dye_cloud_blur_is_identity(sg) for sg in sigma_blur.ravel())
    if on_gpu:
        from spektrafilm.gpu import kernels as G
        # One pass draws every sublayer. Only those whose dye clouds are wide
        # enough to blur come back on their own; the rest are summed in place.
        blurred = [] if blur_is_identity else [
            (sl, ch) for ch in range(3) for sl in range(3)
            if not _dye_cloud_blur_is_identity(sigma_blur[sl, ch])]
        _, planes = G.grain_layers(density_cmy_layers, density_max_layers, n_particles_per_pixel, uniformity,
                                   separate=blurred, out=density_cmy_out)
        for (sl, ch), grain in zip(blurred, planes):
            density_cmy_out[:, :, ch] += fast_gaussian_filter(grain, float(sigma_blur[sl, ch]), overwrite=True)
        return
    if blur_is_identity:
        _grain_layers_fused(density_cmy_layers, density_max_layers, n_particles_per_pixel,
                            uniformity, density_cmy_out)
        return
    grain = np.empty(density_cmy_out.shape[:2], dtype=density_cmy_out.dtype)
    for ch in range(3):
        for sl in range(3):
            _grain_layer_single(density_cmy_layers, sl, ch,
                                float(density_max_layers[sl, ch]),
                                float(n_particles_per_pixel[sl, ch]),
                                float(uniformity[ch]), grain)
            if _dye_cloud_blur_is_identity(sigma_blur[sl, ch]):
                density_cmy_out[:, :, ch] += grain
            else:
                density_cmy_out[:, :, ch] += fast_gaussian_filter(grain, float(sigma_blur[sl, ch]))


# experimental
def apply_grain_to_density_layers(density_cmy_layers, # x,y,sublayers,rgb
                                  density_max_layers, # 3x3 [sublayers,rgb]
                                  pixel_size_um=10,
                                  particle_area_um2=0.2,
                                  particle_scale=[1,0.8,3], # rgb
                                  particle_scale_layers=[3,1,0.3], # sublayers
                                  density_min=[0.03,0.06,0.04],
                                  grain_uniformity=[0.98,0.98,0.98],
                                  grain_blur=1.0,
                                  grain_blur_dye_clouds_um=1.0,
                                  grain_micro_structure=(0.1, 30),
                                  fixed_seed=None,
                                  use_fast_stats=False,
                                  ):
    density_max_total = np.sum(density_max_layers, axis=0) # [sublayers,rgb]
    density_max_fractions = density_max_layers/density_max_total[None,:]
    density_min_layers = density_max_fractions*np.array(density_min)[None,:]
    density_max_layers = density_max_layers + density_min_layers
    
    pixel_area_um2 = pixel_size_um**2
    particle_area_um2_layers = (particle_area_um2 * 
                                    np.array(particle_scale)[None,:] * 
                                    np.array(particle_scale_layers)[:,None]) # layers, rgb
    n_particles_per_pixel = pixel_area_um2*density_max_fractions/particle_area_um2_layers

    
    if fixed_seed is not None:
        seed = None
    else:
        seed = [0, 1, 2]
    
    if _is_deferred(density_cmy_layers) and not use_fast_stats:
        density_cmy_layers = density_cmy_layers.materialize()
    if _is_deferred(density_cmy_layers):
        import cupy as cp
        density_cmy_layers += density_min_layers
        density_cmy_out = cp.zeros(density_cmy_layers.shape[0:3], dtype=density_cmy_layers.dtype)
    else:
        density_cmy_layers += like(density_min_layers, density_cmy_layers)
        density_cmy_out = like(np.zeros(density_cmy_layers.shape[0:3], dtype=image_dtype(density_cmy_layers)), density_cmy_layers)
    if use_fast_stats:
        _apply_grain_layers_fast(density_cmy_layers, density_cmy_out,
                                 density_max_layers, n_particles_per_pixel,
                                 grain_uniformity, grain_blur_dye_clouds_um)
    else:
      for ch in np.arange(3): # rgb channels
        for sl in np.arange(3): # sublayers
            density_cmy_out[:,:,ch] += layer_particle_model(density_cmy_layers[:,:,sl,ch],
                                                            density_max=density_max_layers[sl,ch],
                                                            n_particles_per_pixel=n_particles_per_pixel[sl,ch],
                                                            grain_uniformity=grain_uniformity[ch],
                                                            seed=seed[ch] + sl*10,
                                                            blur_particle=grain_blur_dye_clouds_um,
                                                            use_fast_stats=use_fast_stats)
    
    # micro-structure
    density_cmy_out = add_micro_structure(density_cmy_out, grain_micro_structure, pixel_size_um)

    # final
    density_cmy_out -= like(np.asarray(density_min, dtype=float), density_cmy_out)
    if grain_blur>0:
        # density_cmy_out = scipy.ndimage.gaussian_filter(density_cmy_out, (grain_blur, grain_blur, 0))
        density_cmy_out = fast_gaussian_filter(density_cmy_out, grain_blur, overwrite=True)
    return density_cmy_out


def apply_grain(
    density_cmy,
    pixel_size_um,
    grain: GrainParams,
    density_curves,
    density_curves_layers,
    profile_type,
    bypass_grain=False,
    use_fast_stats=False,
):
    if not grain.active or bypass_grain:
        return density_cmy

    if not grain.sublayers_active:
        density_max = np.nanmax(density_curves, axis=0)
        return apply_grain_to_density(
            density_cmy,
            pixel_size_um=pixel_size_um,
            particle_area_um2=grain.particle_area_um2,
            particle_scale=grain.particle_scale,
            density_min=grain.density_min,
            density_max_curves=density_max,
            grain_uniformity=grain.uniformity,
            grain_blur=grain.blur,
            n_sub_layers=grain.n_sub_layers,
            use_fast_stats=use_fast_stats,
        )

    density_cmy_layers = interp_density_cmy_layers(
        density_cmy,
        density_curves,
        density_curves_layers,
        positive_film=profile_type == 'positive',
        deferred=True,
    )
    density_max_layers = np.nanmax(density_curves_layers, axis=0)
    return apply_grain_to_density_layers(
        density_cmy_layers,
        density_max_layers=density_max_layers,
        pixel_size_um=pixel_size_um,
        particle_area_um2=grain.particle_area_um2,
        particle_scale=grain.particle_scale,
        particle_scale_layers=grain.particle_scale_layers,
        density_min=grain.density_min,
        grain_uniformity=grain.uniformity,
        grain_blur=grain.blur,
        grain_blur_dye_clouds_um=grain.blur_dye_clouds_um,
        grain_micro_structure=grain.micro_structure,
        use_fast_stats=use_fast_stats,
    )

# TODO: make grain parameter with RMS granularity

if __name__=='__main__':
    density = np.ones((128,128))*2
    g1 = layer_particle_model(density, density_max=2, n_particles_per_pixel=10, grain_uniformity=0.99, sigma_blur=0.)
    g2 = layer_particle_model(density, density_max=2, n_particles_per_pixel=10, grain_uniformity=0.96, sigma_blur=0.)
    print('g1 ------------------')
    print('Density Test')
    print('Mean', np.mean(g1))
    print('RMS', np.std(g1)*1000)
    print('Skewness', scipy.stats.skew(g1.flatten()))
    print('Kurtosis', scipy.stats.kurtosis(g1.flatten()))
    print('g2 ------------------')
    print('Mean', np.mean(g2))
    print('RMS', np.std(g2)*1000)
    print('Skewness', scipy.stats.skew(g2.flatten()))
    print('Kurtosis', scipy.stats.kurtosis(g2.flatten()))
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1,2)
    axs[0].imshow(g1, vmin=0, vmax=2.2)
    axs[0].set_title('Uniformity=0.99')
    axs[1].imshow(g2, vmin=0, vmax=2.2)
    axs[1].set_title('Uniformity=0.96')
    fig.suptitle('Fully saturated density with different uniformity')
    plt.show()
