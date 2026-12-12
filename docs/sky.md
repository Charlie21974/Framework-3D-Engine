# Sky

Open **Window → Sky** or start with the Lighting workspace. Turn on **Physical sky** to use atmospheric scattering and drive the sun from local solar time. The physical sky overrides the panorama while enabled.

Set Time of day, Day of year and Latitude to position the sun. North rotates the solar path around the vertical axis. The panel shows sunrise and sunset when available. Play advances the day/night cycle at the configured speed in simulated hours per second. A negative speed runs the cycle backward. Haze and Stars control the look of the sky.

Volumetric clouds have coverage, density, base altitude and thickness controls. Wind direction and speed move the cloud field. **Cloud shadows** lets clouds attenuate sunlight in the scene. The **Fast** and **High** options change cloud rendering quality. Height fog uses a density and a vertical falloff. Set density to zero to disable it.

## Set the sky with an agent

Call `lighting_set` with the following input to set a fixed afternoon sky with clouds and height fog. Omitted fields keep their current values.

```json
{
  "sky": {
    "enabled": true,
    "time_of_day": {"hour": 16, "playing": false},
    "clouds": {"enabled": true, "coverage": 0.45, "shadows": true},
    "fog_density": 0.01,
    "fog_falloff": 0.2
  }
}
```

The cloud quality values in tool input are `Performance` and `Quality`. See the [tool schema](ai/tools.md#lighting_set), [Sky panel](../src/atmosphere/ui.rs) and [solar time code](../src/atmosphere/time_of_day.rs).
