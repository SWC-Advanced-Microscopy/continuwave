# Testing the sensor with lenses of known focal length

This checks the whole system, and calibrates the distance from the diffuser to the camera chip.

## Procedure

1. Enter the pixel size, wavelength and diffuser distance.
2. Send **collimated** light onto the sensor, with no lens, and press **Set reference**.
3. Add a lens that is wider than the sensor. Centre it roughly and keep it square to the beam.
4. Enter the gap between the lens and the diffuser in **Lens to diffuser (mm)**.
5. Press **Measure** and compare the focal length. Diverging lenses give negative values.

Start with long focal lengths (1 m, 500 mm) and then go shorter. In simulations of a 10 mm wide
sensor with the diffuser at 16 mm, 100 mm could still be tracked and 75 mm could not. The limit of a
real diffuser may differ. The program says so if too little of the pattern was tracked.

## Why the gap matters

The sensor sees only the light that reaches the diffuser, so it measures the distance from the
diffuser to the focus. The gap has to be added to get the focal length:

```
lens                diffuser                          focus
 |<----- gap ------>|<------- what is measured ------>|
 |<------------------ focal length ------------------>|
```

Leaving out a gap of 30 mm gives:

| Lens | Reads | Error |
|---|---|---|
| 100 mm | 70 mm | 30% |
| 500 mm | 470 mm | 6% |
| 2 m | 1.97 m | 1.5% |

A ruler is good enough for long lenses. For 100 to 200 mm, measure to about 1 mm, from the principal
plane of the lens (about the middle of a thin lens).

The light must be collimated because only then is the focus one focal length behind the lens. If the
lens is right against the diffuser the gap is about zero, and a bare fibre will do as well.

## If the results are wrong

Test several lenses, because the pattern of the errors shows the cause:

| Error | Likely cause | Correction |
|---|---|---|
| Same percentage for every lens | Diffuser distance (diffuser to camera chip) | Change it by that percentage: if lenses read 5% long, it is 5% too large. Then measure again |
| Same number of mm for every lens | Gap from lens to diffuser | Measure the gap again |
| Grows with focal length | Too little defocus to measure, or a reference that is not collimated | Use shorter lenses, or check the collimation |

This test cannot reveal a wrong pixel size or wavelength. Neither changes the focal length, but both
change the wavefront in radians, so check them against the data sheets.
