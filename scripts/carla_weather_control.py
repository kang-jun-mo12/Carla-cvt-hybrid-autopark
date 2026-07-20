"""Runtime CARLA weather preset selection for the live parking UI."""

from __future__ import print_function


WEATHER_PRESET_ORDER = (
    "ClearNoon",
    "CloudyNoon",
    "WetNoon",
    "WetCloudyNoon",
    "SoftRainNoon",
    "MidRainyNoon",
    "HardRainNoon",
    "ClearSunset",
    "CloudySunset",
    "WetSunset",
    "WetCloudySunset",
    "SoftRainSunset",
    "MidRainSunset",
    "HardRainSunset",
    "ClearNight",
    "CloudyNight",
    "WetNight",
    "WetCloudyNight",
    "SoftRainNight",
    "MidRainyNight",
    "HardRainNight",
    "DustStorm",
)

CVT_COLLECTION_WEATHER_PRESET_ORDER = (
    "HardRainNoon",
    "ClearSunset",
    "CloudySunset",
    "WetSunset",
    "WetCloudySunset",
    "ClearNight",
    "CloudyNight",
    "WetNight",
    "WetCloudyNight",
    "SoftRainNight",
    "MidRainyNight",
    "HardRainNight",
)

_WEATHER_FIELD_SCALES = (
    ("cloudiness", 100.0),
    ("precipitation", 100.0),
    ("precipitation_deposits", 100.0),
    ("wind_intensity", 100.0),
    ("sun_altitude_angle", 90.0),
    ("fog_density", 100.0),
    ("fog_distance", 1000.0),
    ("wetness", 100.0),
)

_WEATHER_PARAMETER_FIELDS = (
    "cloudiness",
    "precipitation",
    "precipitation_deposits",
    "wind_intensity",
    "sun_azimuth_angle",
    "sun_altitude_angle",
    "fog_density",
    "fog_distance",
    "fog_falloff",
    "wetness",
    "scattering_intensity",
    "mie_scattering_scale",
    "rayleigh_scattering_scale",
    "dust_storm",
)


def _available_presets_in_order(weather_parameters, names):
    output = []
    seen = set()
    for name in names:
        preset = getattr(weather_parameters, name, None)
        if preset is not None:
            output.append((name, preset))
            seen.add(name)
    return output, seen


def available_weather_presets(carla_module):
    """Return ordered ``(name, WeatherParameters)`` pairs available in CARLA."""
    weather_parameters = getattr(carla_module, "WeatherParameters", None)
    if weather_parameters is None:
        return []
    output, _ = _available_presets_in_order(
        weather_parameters,
        WEATHER_PRESET_ORDER,
    )
    return output


def available_cvt_collection_weather_presets(carla_module):
    """Return the requested adverse/sunset/all-night CVT collection presets."""
    weather_parameters = getattr(carla_module, "WeatherParameters", None)
    if weather_parameters is None:
        return []
    output, seen = _available_presets_in_order(
        weather_parameters,
        CVT_COLLECTION_WEATHER_PRESET_ORDER,
    )
    # Include any additional Night preset exposed by a newer CARLA release.
    extra_night_names = sorted(
        name
        for name in dir(weather_parameters)
        if name.endswith("Night") and name not in seen
    )
    for name in extra_night_names:
        preset = getattr(weather_parameters, name, None)
        if preset is not None:
            output.append((name, preset))
    return output


def weather_distance(current, preset):
    """Small normalized distance used to identify the current CARLA preset."""
    total = 0.0
    observed = 0
    for field, scale in _WEATHER_FIELD_SCALES:
        if not hasattr(current, field) or not hasattr(preset, field):
            continue
        delta = (float(getattr(current, field)) - float(getattr(preset, field))) / float(scale)
        total += delta * delta
        observed += 1
    if observed == 0:
        return float("inf")
    return float(total)


def nearest_weather_preset_index(current, presets):
    if not presets:
        return -1
    return min(range(len(presets)), key=lambda index: weather_distance(current, presets[index][1]))


def matching_weather_preset_index(current, presets, max_distance=1e-8):
    """Return an exact-enough preset index, or -1 for a custom/other preset."""
    index = nearest_weather_preset_index(current, presets)
    if index < 0:
        return -1
    if weather_distance(current, presets[index][1]) > float(max_distance):
        return -1
    return int(index)


def weather_parameters_to_dict(weather):
    """Serialize the CARLA weather fields needed to reproduce a sample."""
    return {
        field: float(getattr(weather, field))
        for field in _WEATHER_PARAMETER_FIELDS
        if hasattr(weather, field)
    }


def weather_metadata(current, presets):
    index = matching_weather_preset_index(current, presets)
    return {
        "preset": presets[index][0] if index >= 0 else "Custom",
        "parameters": weather_parameters_to_dict(current),
    }


def step_weather(world, presets, current_index, reverse=False):
    """Apply the next/previous preset and return ``(index, preset_name)``."""
    if not presets:
        raise RuntimeError("CARLA exposes no supported weather presets")
    if int(current_index) < 0:
        next_index = len(presets) - 1 if bool(reverse) else 0
    else:
        step = -1 if bool(reverse) else 1
        next_index = (int(current_index) + step) % len(presets)
    name, weather = presets[next_index]
    world.set_weather(weather)
    return int(next_index), str(name)
