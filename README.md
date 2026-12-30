# ContinuWave

**A lenslet-free wavefront sensor using a thin diffuser.**

![ContinuWave measuring a lens](docs/screenshot.png)

Put a thin holographic diffuser in front of a camera and light makes a speckle-like pattern on the
chip. Local tilts of the wavefront shift the pattern. ContinuWave tracks those shifts relative to a
reference image and shows the wavefront and its Zernike coefficients live. Unlike a Shack-Hartmann
sensor there is no lenslet array: the diffuser is continuous. The wavefront must be smooth. The
method is that of [Berto et al. 2017](https://doi.org/10.1364/OL.42.005117).


## Install and run

With [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/SWC-Advanced-Microscopy/continuwave
cd continuwave
uv sync --extra basler
uv run continuwave
```

No camera? Run `uv run continuwave --simulated`, press **Set reference**, change the scene to "lens"
and press **Live**.

Only Basler cameras are supported so far, and **that code has not yet been tested on a real camera**.


## Use

1. Enter the pixel size, wavelength and diffuser distance. The size of the wavefront depends on them.
2. Press **Set reference**.
3. Change the optics, then press **Measure** or **Live**.

Or from Python:

```python
from continuwave.core.sensor import SensorSettings, WavefrontSensor

sensor = WavefrontSensor(SensorSettings(pixel_size_um=3.45, diffuser_distance_mm=16))
sensor.set_reference(reference_image)
wavefront = sensor.measure(test_image)  # .phase_rad, .zernike_rad, .zernike_names
```


## Hardware and MATLAB version

The [MATLAB version](https://github.com/SWC-Advanced-Microscopy/diffuserwavefrontsensor) has a parts
list for building the sensor. Saved files work in both. ContinuWave takes about 17 ms per 1024 px
image pair on an Apple M2, against 233 ms in MATLAB (see `benchmarks/`).


## Licence

GPL-3.0
