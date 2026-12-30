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

1. Open a design in RayCrafter, with its image plane where the sensor should be. Leave room in front
   of it for the diffuser. The sensor exists only in ContinuWave: a detector in the design is ignored.
2. In ContinuWave choose the **RayCrafter** camera. The first start can take a minute.
3. Set the same wavelength in both programs.
4. With the scene **Collimated light**, press **Set reference**. Or use the design itself as the
   reference: set it, and then change something in RayCrafter.
5. Choose the scene **RayCrafter design** and press **Live**. Changes in RayCrafter show at once.

ContinuWave only reads the design. It follows the rays of the selected field to the image plane, on
or back from there to the chip, and back to where the diffuser would be.

### Placing the sensor

Under **Sensor in the design** you set the size of the chip and where it stands:

- **Offsets** are of the chip's centre, from where the axis meets the image plane. Positive z is
  further along the light.
- **Tilts** turn the chip about its centre, about x and then about y, by the right-hand rule.
- **Face the beam** centres the chip on the beam of the selected field and turns it square to it. It
  then stays there, so that changes to the design move the beam and not the sensor.

A beam at a large angle can only be measured by a sensor that is turned towards it. Every field keeps
its own placement, by its number, until you close the camera. Select another field in RayCrafter to
go from one scan angle to the next.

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
