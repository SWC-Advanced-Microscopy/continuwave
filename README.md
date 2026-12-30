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
and press **Live**. You can also [simulate optics](docs/working_without_a_camera.md), including those
of a design open in [RayCrafter](https://github.com/raycrafter-optical-design/raycrafter).

Only Basler cameras are supported so far. **That code has been tested with Basler's camera emulator,
but not yet with a real camera**.

### With RayCrafter

ContinuWave simulates a camera chip with a diffuser in the light of your RayCrafter design. You choose
its size, place and angle, so that it can also [face a scanned
beam](docs/working_without_a_camera.md#placing-the-sensor). Run `uv sync --extra basler --extra raycrafter`, start both programs in
any order, from any terminal, and choose the **RayCrafter** camera. It finds the window opened last
on this computer (through `~/.raycrafter/agent_link.json`), unless that was started with
`--no-agent-link`.


## Use

1. Enter the pixel size, wavelength and diffuser distance. The size of the wavefront depends on them.
2. Press **Set reference**.
3. Change the optics, then press **Measure** or **Live**.

Signs and Zernike coefficients (waves RMS, Noll's order) are Zemax's, so they can be compared with
Zemax and RayCrafter. Terms such as tilt or defocus can be subtracted. The Strehl ratio is always
shown without tilt. **PSF** shows the focal spot the wavefront would give in an objective whose
pupil it fills.

The Zernike terms and the Strehl ratio are for the largest circle in the analysed area, whose diameter
is shown. Aberrations shrink quickly with its size, so:

- Use a **region of interest** that matches the part of the beam your optics use, such as the back
  aperture of the objective.
- Keep that circle inside the light. If more than 8% of it is dark there is no result.
- Only compare results from regions of the same size. The focal length hardly depends on it.

The focal length is that of whatever was added since the reference: positive if it converges the
light. If the lens is not right at the diffuser, use a collimated reference and enter the gap.
To check and calibrate the sensor, see [testing with lenses](docs/testing_with_lenses.md).

Or from Python:

```python
from continuwave.core.sensor import SensorSettings, WavefrontSensor

sensor = WavefrontSensor(SensorSettings(pixel_size_um=3.45, diffuser_distance_mm=16))
sensor.set_reference(reference_image)
wavefront = sensor.measure(test_image)  # .opd_waves, .zernike_waves, .zernike_names
```


## Hardware and MATLAB version

The [MATLAB version](https://github.com/SWC-Advanced-Microscopy/diffuserwavefrontsensor) has a parts
list for building the sensor. Saved files work in both. ContinuWave takes about 17 ms per 1024 px
image pair on an Apple M2, against 233 ms in MATLAB (see `benchmarks/`).


## Licence

GPL-3.0
