# Working without a camera

Choose one of these under **Camera**. Each shows collimated light or the optics, chosen under
**Scene**: set the reference on the first and measure the second.

| Camera | What it shows |
|---|---|
| Example images | Two real images from a diffuser sensor: reference and lens |
| Virtual optics | A perfect lens of any focal length, and one Zernike aberration (until its rays cross) |
| RayCrafter | The design open in [RayCrafter](https://github.com/raycrafter-optical-design/raycrafter) |

The last two simulate the diffuser. Its distance from the chip and the pixel size are those under
**Sensor**, so these cameras cannot show that you entered a wrong value there.

## RayCrafter

Install it with `uv sync --extra raycrafter` (add `--extra basler` to keep the camera driver). Then:

1. Open a design in RayCrafter and put a **rectangular detector** on the image plane. It is the
   camera chip. Leave room in front of it for the diffuser, which exists only in ContinuWave.
2. In ContinuWave choose the **RayCrafter** camera. The first start can take a minute.
3. Set the same wavelength in both programs.
4. With the scene **Collimated light**, press **Set reference**. Or use the design itself as the
   reference: set it, and then change something in RayCrafter.
5. Choose the scene **RayCrafter design** and press **Live**. Changes in RayCrafter show at once.

ContinuWave only reads the design. It follows the rays of the selected field to the detector, and
back from there to where the diffuser would be.

### Comparing with RayCrafter's Zernike coefficients

Both programs use Zemax's definition, but two things differ:

- RayCrafter fits the whole beam and ContinuWave the largest circle on the chip. If the beam has `k`
  times the radius of that circle, astigmatism and defocus are about `k²` times larger in RayCrafter.
- Tilt cannot be compared, because RayCrafter leaves out that of the beam as a whole. Nor can defocus,
  unless the light is nearly collimated: otherwise RayCrafter measures it from the image point.

## What is not simulated

- Diffraction, and changes of a real diffuser's pattern with the angle or curvature of the light.
- Light that reaches one point of the chip from several directions, as near a focus. The program
  says so instead of showing an image.
- The profile of a laser beam: the light is taken to be even across it.
