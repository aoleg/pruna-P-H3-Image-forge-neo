"""The "P-H3-Image" and "MiniMax-H3-Image" UI presets (architectures "ph3" and "h3image"), added at runtime. Forge Neo
since its presets rewrite (2026-12-11) takes an extension's preset through presets.register_arch, which has to run again
before every UI build (Forge Neo clears the registrations first), so it goes in an on_ui_settings callback. An older
Forge Neo keeps one PresetArch member per preset and builds its options through presets.register, as in the Qwen-Image
2.1 extension. The P-H3-Image and H3-Image schedules join Forge's scheduler list.
"""

from enum import Enum

from modules_forge import presets

from ..profiles import ALL, SCHEDULERS

PROFILES = ALL
PRESETS = tuple(profile.name for profile in PROFILES)


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def preset_dict(profile) -> dict:
    """The profile's preset in Forge Neo's JSON shape: a width or height of 0 leaves the page's size as it is; shift says
    whether the Shift slider shows (a model on its own sigma grid ignores it)."""
    t2i = {"sampler": profile.sampler, "scheduler": profile.scheduler, "step": profile.steps, "cfg": profile.cfg,
           "width": 0, "height": 0, "batch_size": 1, "shift": profile.shift}
    hr = {**t2i, "sampler": "Use same sampler", "scheduler": "Use same scheduler"}
    return {"name": profile.label, "arch": profile.name, "shift": profile.shift_used, "t2i": t2i, "hr": hr,
            "i2i": dict(t2i)}


def _register_arch(*args, **kwargs) -> None:
    for profile in PROFILES:
        try:
            presets.register_arch(profile.name, preset_dict(profile))
        except ValueError:
            pass  # already registered for this UI build


def selected_preset():
    """Forge Neo's selected UI preset (a presets.Preset), or None in an older Forge Neo, where the selection is the
    architecture's name itself."""
    try:
        from modules import shared
        from modules_forge import main_entry

        return getattr(main_entry, "ALL_PRESETS", {}).get(getattr(shared.opts, "forge_preset", None))
    except Exception:
        return None


def selected_arch():
    """The architecture of the selected UI preset: "ph3" for the P-H3-Image preset and for any copy of it."""
    preset = selected_preset()
    if preset is not None:
        return preset.arch
    try:
        from modules import shared

        return getattr(shared.opts, "forge_preset", None)
    except Exception:
        return None


def preset_values(profile, kind):
    """(sampler, scheduler, cfg, shift) of the profile's preset for kind "t2i" or "i2i": the selected preset when it is
    the profile's (a user's copy too), else the profile's own; None for a value the preset does not hold."""
    if hasattr(presets, "register_arch"):
        preset = selected_preset()
        if preset is None or preset.arch != profile.name:
            try:
                from modules_forge import main_entry

                preset = getattr(main_entry, "DEFAULTS", {}).get(profile.name)
            except Exception:
                preset = None
        sampling = getattr(preset, kind, None)
        if sampling is None:
            return None, None, None, None
        return sampling.sampler, sampling.scheduler, sampling.cfg, sampling.shift
    try:
        from modules import shared

        opts = shared.opts
    except (ImportError, AttributeError):
        opts = None
    return tuple(getattr(opts, f"{profile.name}_{kind}_{key}", None) for key in ("sampler", "scheduler", "cfg", "dcfg"))


def _is_preset_option(key: str) -> bool:
    return any(key.startswith(f"{name}_") or key.endswith(f"_{name}") for name in PRESETS)


def register() -> None:
    """Call on every load of the extension's script: Reload UI drops the callbacks registered before it."""
    if hasattr(presets, "register_arch"):
        from modules import script_callbacks

        script_callbacks.on_ui_settings(_register_arch)
        return

    for profile in PROFILES:
        arch = _add_enum_member(presets.PresetArch, profile.name)
        presets.SAMPLERS[arch] = profile.sampler
        presets.SCHEDULERS[arch] = profile.scheduler
        presets.STEPS[arch] = profile.steps
        presets.CFG[arch] = profile.cfg
        # a negative shift hides the Shift slider by default (Forge's own convention): a model on its own sigma
        # grid ignores it
        presets.SHIFT[arch] = profile.shift if profile.shift_used else -abs(profile.shift)

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if _is_preset_option(key) and key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)


def register_sampler() -> None:
    """The H3-Image LCM sampler as a Forge k-diffusion sampler, before the UI lists the samplers."""
    from modules import sd_samplers, sd_samplers_common, sd_samplers_kdiffusion

    from ..sampler import SAMPLER, sample_h3_image_lcm

    data = sd_samplers_common.SamplerData(
        SAMPLER, lambda model: sd_samplers_kdiffusion.KDiffusionSampler(sample_h3_image_lcm, model), ["h3_image_lcm"], {})
    sd_samplers.add_sampler(data)


def register_scheduler() -> None:
    """The models' own schedules as Forge schedules, before the UI lists the schedules."""
    from modules import sd_schedulers

    hidden = getattr(sd_schedulers.shared.opts, "hide_schedulers", ())
    for name, label, function in SCHEDULERS:
        if any(s.label == label for s in sd_schedulers.all_schedulers):
            continue
        # the model's schedule linker, for the [H3] Resolution shift (profiles.follow_grid)
        scheduler = sd_schedulers.Scheduler(name, label, function, need_inner_model=True)
        sd_schedulers.all_schedulers.append(scheduler)
        if scheduler.label not in hidden:
            sd_schedulers.schedulers.append(scheduler)
            sd_schedulers.schedulers_map[scheduler.name] = scheduler
            sd_schedulers.schedulers_map[scheduler.label] = scheduler
