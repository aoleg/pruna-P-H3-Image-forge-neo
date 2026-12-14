"""H3 inside Forge's own txt2img flow, through script callbacks.

Forge loads the model (native/patches.py registers it), samples and decodes as usual. The callbacks here check the
request and let Forge save the picture. MiniMax-H3-Image samples Forge's own image latent [B, 24, H/16, W/16] (the
plain latent); P-H3-Image, and MiniMax-H3-Image with the [H3] Packed latent fallback, sample the packed video+audio
noise of one still image instead.
"""

from fractions import Fraction
from pathlib import Path

from . import blank_reference, pictures
from .contracts import GenerationRequest, H3Error, set_pending_error
from .models import inspect_model, resolve_components
from .resolution_shift import odds_factor
from .sampler import (
    S_NOISE_END,
    S_NOISE_END_INFOTEXT,
    S_NOISE_START,
    S_NOISE_START_INFOTEXT,
    SAMPLER,
    noise_settings,
)

# StableDiffusionProcessing.distilled_cfg_scale when a request does not set it
API_DEFAULT_DISTILLED_CFG = 3.5
# img2img Resize mode "Just resize (latent upscale)": Forge interpolates the encoded input image to the output size,
# which only the plain latent can take (the packed one has no image axes)
LATENT_UPSCALE = 3
# what a refusal that the plain latent lifts adds to its message
PLAIN_HINT = "(MiniMax-H3-Image, with Settings > MiniMax H3 > [H3] Packed latent off)"
# Forge's Hires. fix choices that keep the first pass's model
SAME_CHECKPOINT = "Use same checkpoint"
SAME_MODULES = "Use same choices"


def checkpoint_info(value):
    # the same lookup Forge applies to a checkpoint override: alias, then title substring, with or without the hash
    from modules import sd_models
    return sd_models.get_closet_checkpoint_match(value)


def select_h3(p):
    """The selected checkpoint when it is an H3 diffusion model; read from its header, before Forge loads it."""
    from modules import shared
    overrides = getattr(p, "override_settings", {})
    info = checkpoint_info(overrides.get("sd_model_checkpoint", shared.opts.sd_model_checkpoint))
    if info is None:
        return None
    item = inspect_model(info.filename)
    return info if item is not None and item.role == "dit" else None


def module_paths(values):
    from modules_forge import main_entry
    result = []
    for value in values or []:
        # Forge Neo keys its list by file name; with "Show filenames without folder" off the dropdown sends the path
        # under models/VAE or models/text_encoder, which Forge itself reduces to the file name (modules_change)
        path = main_entry.module_list.get(value) or main_entry.module_list.get(Path(value).name, value)
        if not Path(path).is_file():
            raise H3Error(f"Selected H3 component is unavailable: {Path(value).name}. Refresh the model list.")
        result.append(str(Path(path).resolve()))
    return result


def hires_requested(p) -> bool:
    """Hires. fix, or the Upscale button on a finished txt2img picture (Forge's txt2img_upscale, a Hires. fix pass)."""
    return bool(getattr(p, "enable_hr", False) or getattr(p, "txt2img_upscale", False))


def seed_resized(p) -> bool:
    return getattr(p, "seed_resize_from_w", -1) > 0 and getattr(p, "seed_resize_from_h", -1) > 0


def validate_processing(p, plain=False, edit=False):
    """plain: the generation runs on the plain latent, where Forge's masks and seed tools work on an image latent;
    edit: img2img is an H3 edit ([H3] Enable Reference on)."""
    if getattr(p, "batch_size", 1) != 1 and not plain:
        raise H3Error(f"A batch size above 1 needs the plain latent {PLAIN_HINT}; otherwise set Batch Size to 1 and "
                      "use Batch Count.")
    if hires_requested(p):
        if not plain:
            raise H3Error(f"Hires. fix needs the plain latent {PLAIN_HINT}; otherwise disable Hires. fix.")
        checkpoint = getattr(p, "hr_checkpoint_name", None)
        if checkpoint and checkpoint != SAME_CHECKPOINT:
            raise H3Error(f"H3's Hires. fix runs on the same model: set Hires Checkpoint to {SAME_CHECKPOINT}.")
        modules = getattr(p, "hr_additional_modules", None)
        if modules is None:
            # an API request that leaves it out: Forge would reload the model with no VAE and text encoder
            p.hr_additional_modules = [SAME_MODULES]
        elif SAME_MODULES not in modules:
            raise H3Error(f"H3's Hires. fix runs on the same model: set Hires VAE / Text Encoder to {SAME_MODULES}.")
    if getattr(p, "restore_faces", False):
        raise H3Error("Disable Restore faces for H3 generation.")
    if getattr(p, "image_mask", None) is not None:
        if not plain:
            raise H3Error(f"H3 inpainting needs the plain latent {PLAIN_HINT}.")
        if edit and getattr(p, "inpaint_full_res", False):
            # "Only masked" generates a crop of the picture, while <Picture 1> is the whole input image
            raise H3Error("A masked H3 edit generates the whole picture: set Inpaint area to Whole picture.")
    if not plain and (getattr(p, "subseed_strength", 0) > 0 or seed_resized(p)):
        raise H3Error(f"Variation seed and seed resize need the plain latent {PLAIN_HINT}; otherwise disable them.")
    # Scripts (X/Y/Z plot, Prompts from file and the like) are allowed: they run Forge's processing once per picture,
    # and each run passes the checks above


def before_process(p):
    """Before Forge loads the model: check the request and set up the H3 generation."""
    p.h3_request = None
    set_pending_error(None)
    try:
        _before_process(p)
    except H3Error as error:
        set_pending_error(error)
        raise


def script_before_process(p):
    """before_process as Forge's script runner calls it: a rejected request prints one line instead of the traceback
    Forge logs for any exception; the error stays pending and stops the generation when the model is first called."""
    try:
        before_process(p)
    except H3Error as error:
        print(f"[MiniMax H3] {error}")


REFERENCE_SETTING = "h3_do_reference"
OUTPUT_SCALE_SETTING = "h3_output_scale"
RESOLUTION_SHIFT_SETTING = "h3_resolution_shift"
# MiniMax-H3-Image samples the plain latent [B, 24, H/16, W/16] unless this fallback setting is on; P-H3-Image always
# samples the packed one
PACKED_LATENT_SETTING = "h3_packed_latent"
# Forge pastes a checkbox setting back from "True" / "False" (infotext_utils), so the infotext carries the bool
PACKED_LATENT_INFOTEXT = "H3 Packed latent"
# the opt-in setting of 0.22 to 0.26, still honoured as a per-generation override (API calls, scripts)
LEGACY_PLAIN_SETTING = "h3_plain_latent"
# pixels per latent pixel of the H3 VAE: Forge's processing.opt_f while an H3 model is loaded
LATENT_FACTOR = 16
# the setting's choices and the fraction of each side that is kept
OUTPUT_SCALES = {"1": Fraction(1), "3/4": Fraction(3, 4), "2/3": Fraction(2, 3), "1/2": Fraction(1, 2),
                 "1/4": Fraction(1, 4)}


def _bool_setting(p, name: str, default: bool) -> bool:
    """A checkbox setting for this generation, its override (an API call, an X/Y/Z axis, a pasted infotext) first:
    Forge applies p.override_settings to shared.opts only after the scripts' before_process."""
    from modules import shared
    overrides = getattr(p, "override_settings", None) or {}
    value = overrides[name] if name in overrides else getattr(shared.opts, name, default)
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def reference_mode(p=None) -> bool:
    """The [H3] Enable Reference setting (Forge's klein_do_reference and the like): on, img2img is an edit with the
    input image as <Picture 1>; off, img2img is Forge's standard one, the input image noised at Denoising strength."""
    return _bool_setting(p, REFERENCE_SETTING, True)


def output_scale() -> tuple[str, Fraction]:
    """The [H3] Output scale setting: its label and the fraction of each side of the decoded picture that is kept."""
    from modules import shared
    label = str(getattr(shared.opts, OUTPUT_SCALE_SETTING, "1"))
    return (label, OUTPUT_SCALES[label]) if label in OUTPUT_SCALES else ("1", Fraction(1))


def resolution_shift() -> float:
    """The [H3] Resolution shift setting: the strength of the grid's move with picture size, -1 to 1 (0 is off).
    Above 0 the grid drops below 16 MP (SD3's direction); below 0 it rises below 16 MP."""
    from modules import shared
    try:
        strength = float(getattr(shared.opts, RESOLUTION_SHIFT_SETTING, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return min(max(strength, -1.0), 1.0)


def plain_latent_requested(p) -> bool:
    """Whether this generation asks for the plain latent: yes unless [H3] Packed latent is on (an override, from an
    X/Y/Z axis or a pasted infotext, first). An override of the old opt-in setting still counts; its value saved in
    config.json does not, since 0.22 to 0.26 saved its default off."""
    overrides = getattr(p, "override_settings", None) or {}
    if LEGACY_PLAIN_SETTING in overrides and PACKED_LATENT_SETTING not in overrides:
        value = overrides[LEGACY_PLAIN_SETTING]
        return value.strip().lower() == "true" if isinstance(value, str) else bool(value)
    return not _bool_setting(p, PACKED_LATENT_SETTING, False)


def model_loaded(sd_model) -> None:
    """Forge's model_loaded callback: Forge has just set processing.opt_f from the VAE's ratio, which is 8 for H3's
    (a 3D VAE patcher); H3's is 16. Forge sizes its own noise, masks and latent upscales with opt_f, which the plain
    latent uses; the packed latent replaces Forge's noise and refuses the rest, so it never depended on it."""
    if getattr(sd_model, "is_h3", False):
        from modules import processing
        processing.opt_f = LATENT_FACTOR


def validate_img2img(p, components, reference, plain=False):
    if not getattr(p, "init_images", None):
        role = "<Picture 1>, the picture to edit" if reference else "the picture to start from"
        raise H3Error(f"Add an input image for H3 in img2img: it becomes {role}.")
    if getattr(p, "resize_mode", 0) == LATENT_UPSCALE:
        if reference:
            # an edit starts from noise: there is no input latent to upscale
            raise H3Error("An H3 edit does not take the latent upscale resize mode. Choose another Resize mode.")
        if not plain:
            raise H3Error(f"The latent upscale resize mode needs the plain latent {PLAIN_HINT}; otherwise choose "
                          "another Resize mode.")


_precision_noted = False


def note_precision_flags(components=None):
    """Once per session: where Forge's launch flags differ from the models' ComfyUI reference. A checkpoint that
    declares INT8 attention for its blocks (MiniMax-H3-Image) runs it in ComfyUI by default, and in Forge Neo only
    with --use-ck-attention; for the others the flag runs below the reference's precision."""
    global _precision_noted
    if _precision_noted:
        return
    _precision_noted = True
    try:
        from backend.args import args
    except ImportError:
        return
    notes = []
    declared = components is not None and components.wants_int8_attention
    if declared and not getattr(args, "use_ck_attention", False):
        print(f"[MiniMax H3] note: {components.dit.path.name} asks for comfy-kitchen's INT8 attention, which ComfyUI "
              "then uses; Forge Neo runs it with --use-ck-attention (faster, less VRAM at large sizes).")
    if getattr(args, "use_ck_attention", False) and not declared:
        notes.append("--use-ck-attention runs INT8 attention in the DiT and the VAE decoder")
    if getattr(args, "fast_fp16", False):
        notes.append("--fast-fp16 accumulates fp16 matmuls in fp16 (the VAE decoder, a fp16 text encoder)")
    if notes:
        print("[MiniMax H3] note: " + "; ".join(notes) + ". The reference runs full precision there: compare without "
              "the flag if small details come out garbled.")


def drop_refiner(p):
    """Forge's Refiner swaps another checkpoint in partway through sampling, which an H3 generation cannot take. The
    panel hides and clears it while an H3 checkpoint is selected, but a value from another preset or an API call can
    still arrive here; Forge reads it only after the scripts' before_process, so H3 runs without it."""
    if getattr(p, "refiner_checkpoint", None) not in (None, "", "None", "none"):
        print("[MiniMax H3] The Refiner does not apply to H3; this generation runs without it.")
    p.refiner_checkpoint = None
    p.refiner_switch_at = None


def _before_process(p):
    p.h3_references = []
    info = select_h3(p)
    if info is None:
        return
    drop_refiner(p)
    from modules import processing, shared
    overrides = getattr(p, "override_settings", {})
    components = resolve_components(info.filename, module_paths(overrides.get("forge_additional_modules", shared.opts.forge_additional_modules)))
    note_precision_flags(components)
    profile = components.profile
    refs, vision = [], []
    p.h3_standard_img2img = False
    # P-H3-Image's DiT samples a two-token audio stub with the picture, which only the packed latent carries
    h3_image = profile.name == pictures.H3_IMAGE_PROFILE
    p.h3_plain = h3_image and plain_latent_requested(p)
    # MiniMax-H3-Image on the packed latent: the [H3] Packed latent fallback
    p.h3_packed_fallback = h3_image and not p.h3_plain
    img2img = isinstance(p, processing.StableDiffusionProcessingImg2Img)
    reference = img2img and reference_mode(p)
    validate_processing(p, plain=p.h3_plain, edit=reference)
    p.h3_hires = not img2img and hires_requested(p)
    # a masked edit: the model regenerates the picture from <Picture 1> while Forge blends the encoded input image
    # back in outside the mask at every step
    p.h3_masked_edit = reference and getattr(p, "image_mask", None) is not None
    detail = ", packed latent" if p.h3_packed_fallback else ""
    if p.h3_hires:
        detail += ", then Hires. fix"
    if getattr(p, "image_mask", None) is not None:
        detail += ", inpainting"
    if img2img:
        validate_img2img(p, components, reference, plain=p.h3_plain)
        if reference:
            # the original pictures, sized for the VAE and for the text encoder as the model's ComfyUI node does
            images = pictures.collect(p, profile.max_pictures, profile.label)
            refs, vision = pictures.edit_inputs(profile, images, p.width, p.height)
            # the model generates the whole picture from noise, conditioned on <Picture 1>: the input image is never noised
            p.denoising_strength = 1.0
            if profile.edit_prefix:
                p.prompt = pictures.edit_prompt(p.prompt)
            detail += f", editing <Picture 1> with {len(refs)} pictures"
        else:
            # Forge's own img2img: the input image is encoded (engine.encode_first_stage) and noised at Denoising strength
            p.h3_standard_img2img = True
            detail += f", img2img at denoising strength {p.denoising_strength:g}"
    request = GenerationRequest(width=p.width, height=p.height, references=len(refs))
    p.h3_request = request
    p.h3_components = components
    p.h3_references = refs
    p.h3_vision = vision
    experimental = f" (experimental: {components.experimental})" if components.experimental else ""
    print(f"[MiniMax H3] {profile.label}{experimental}: still image at {request.width}x{request.height}{detail}")


def process(p, blank=False, blank_from=blank_reference.DEFAULT_START, blank_to=blank_reference.DEFAULT_END):
    """blank, blank_from, blank_to: the H3 panel's Blank reference box and its from / to sliders (percent of the
    denoising)."""
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    if not getattr(p.sd_model, "is_h3", False):
        raise H3Error("Forge did not load the H3 model. Check the VAE / Text Encoder selection and the console.")
    from .native.presets import preset_values, selected_arch

    engine = p.sd_model
    profile = p.h3_components.profile
    refs = getattr(p, "h3_references", [])
    vision = getattr(p, "h3_vision", None) if refs else None
    window = blank_reference.window(blank, blank_from, blank_to)
    if window is not None and refs:
        print("[MiniMax H3] Blank reference is off for an edit: its pictures are the references")
        window = None
    if window is not None and profile.name != pictures.H3_IMAGE_PROFILE:
        # P-H3-Image sizes an edit's pictures at the generated size: a blank one would double every step's sequence
        print(f"[MiniMax H3] Blank reference is for MiniMax-H3-Image; it is off for {profile.label}")
        window = None
    if window is not None:
        # a black <Picture 1>, sized as the model's edit sizes any picture (blank_reference.py)
        refs, vision = pictures.edit_inputs(profile, [blank_reference.blank_picture()], p.width, p.height)
        p.extra_generation_params[blank_reference.INFOTEXT] = window.label()
    elif not refs and profile.name == pictures.H3_IMAGE_PROFILE:
        # recorded off too, so pasting this picture's infotext unticks a box ticked by default (ui-config.json)
        p.extra_generation_params[blank_reference.INFOTEXT] = blank_reference.OFF
    # Forge caches the conditioning by prompt, which knows nothing of the pictures before it
    if refs or engine.condition_images():
        p.clear_prompt_cache()
        clear_hires_prompt_cache(p)
    engine.set_references(refs, vision, profile.picture_label)
    engine.set_blank_window(window)
    plain = getattr(p, "h3_plain", False)
    hires = getattr(p, "h3_hires", False)
    # the input image is encoded for standard img2img, and for Hires. fix, which encodes the upscaled first pass (or,
    # with the Upscale button, the finished picture)
    engine.set_img2img(getattr(p, "h3_standard_img2img", False) or hires or getattr(p, "h3_masked_edit", False))
    engine.set_plain(plain)
    # the output scale applies to the last decode only, not to the first pass that Hires. fix upscales
    engine.set_hires(hires)
    if getattr(p, "h3_packed_fallback", False):
        p.extra_generation_params[PACKED_LATENT_INFOTEXT] = True
    if plain:
        # Forge makes its noise for this generation after scripts.process; normally model_loaded has set this already
        from modules import processing
        processing.opt_f = LATENT_FACTOR
    scale_label, scale = output_scale()
    engine.set_output_scale(scale)
    if scale < 1:
        p.extra_generation_params["H3 Output scale"] = scale_label
    if getattr(p, "sampler_name", None) == SAMPLER:
        # recorded under the settings' infotext names, so pasting the infotext sets the sliders back
        first, last = noise_settings()
        if (first, last) != (S_NOISE_START, S_NOISE_END):
            p.extra_generation_params[S_NOISE_START_INFOTEXT] = f"{first:g}"
            p.extra_generation_params[S_NOISE_END_INFOTEXT] = f"{last:g}"
    strength = resolution_shift()
    factor = odds_factor(p.width, p.height, strength)
    if engine.set_resolution_shift(factor) and strength:
        p.extra_generation_params["H3 Resolution shift"] = f"{strength:g} (x{factor:.2f})"
    if request.references:
        p.extra_generation_params["H3 Edit pictures"] = request.references

    p.extra_generation_params["H3 Model"] = profile.label
    if p.h3_components.experimental:
        p.extra_generation_params["H3 Experimental"] = p.h3_components.experimental
    if selected_arch() != profile.name:
        # outside the profile's preset the slider is another model's Shift or Distilled CFG; keep the profile's own
        # shift (and infotext)
        p.distilled_cfg_scale = profile.shift
    elif getattr(p, "is_api", False) and p.distilled_cfg_scale == API_DEFAULT_DISTILLED_CFG:
        # an API request that leaves distilled_cfg_scale out gets Forge's Flux default; use the preset's Shift
        shift = preset_values(profile, "t2i")[3]
        p.distilled_cfg_scale = profile.shift if shift is None else shift
    if hires and (selected_arch() != profile.name or (getattr(p, "is_api", False)
                                                     and getattr(p, "hr_distilled_cfg", None) == API_DEFAULT_DISTILLED_CFG)):
        # the same for Hires. fix's slider, so its infotext ("Hires Shift") is not another model's default
        p.hr_distilled_cfg = p.distilled_cfg_scale


def before_sampling(p, noise):
    from .native import patches
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    if getattr(p, "h3_plain", False):
        _before_plain_sampling(p, request, noise)
        patches.begin_sampling()
        return
    from modules import rng
    shape = p.sd_model.prepare(request.width, request.height, int(p.seeds[0]))
    # Forge made p.rng for an image latent; the samplers that add noise on the way (ancestral, SDE, res_multistep)
    # draw from it too, so it has to give the packed shape
    p.rng = rng.ImageRNG(shape, p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength,
                         seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)
    p.modified_noise = p.rng.next().to(device=noise.device, dtype=noise.dtype)
    if getattr(p, "init_latent", None) is not None:
        if getattr(p, "h3_standard_img2img", False):
            # standard img2img: Forge noises the encoded input image at Denoising strength
            if tuple(p.init_latent.shape) != tuple(p.modified_noise.shape):
                error = H3Error("The img2img input image did not reach H3. Set Settings > VAE > VAE for Encoding to "
                                "Full, and check the console for an earlier error.")
                set_pending_error(error)
                raise error
        else:
            # an edit samples from init_latent at full denoise: the packed start is pure noise
            import torch
            p.init_latent = torch.zeros_like(p.modified_noise)
    patches.begin_sampling()


def check_batch_prompts(p) -> None:
    """A batch shares one model call per step; Forge pads prompts of different lengths to one length by repeating the
    last token, which H3 would read as more text. A batch has to share its prompt and its negative prompt (Batch
    Count runs each picture alone)."""
    for name in ("prompts", "negative_prompts", "hr_prompts", "hr_negative_prompts"):
        prompts = list(getattr(p, name, None) or [])
        if len(set(map(str, prompts))) > 1:
            error = H3Error("The pictures of an H3 batch need one prompt (wildcards and the like give each its own): "
                            "set Batch Size to 1 and use Batch Count.")
            set_pending_error(error)
            raise error


def clear_hires_prompt_cache(p) -> None:
    """Forge's Hires. fix conditioning cache (cached_hr_c / cached_hr_uc, shared with the class), which
    clear_prompt_cache leaves: emptied in place, for this generation and the next."""
    for name in ("cached_hr_c", "cached_hr_uc"):
        cache = getattr(p, name, None)
        if isinstance(cache, list):
            cache[:] = [None] * len(cache)


def _before_plain_sampling(p, request, noise):
    """The plain latent: Forge's own noise [B, 24, H/16, W/16] and its own RNG stay, variation seeds included. Seeded
    noise has the same values in either shape, so a picture matches its packed twin. Forge's noise has to fit the
    requested size: one made at another latent factor (opt_f) would be generated at another size. Seed resize is
    remade at H3's latent factor. Inpainting masks are Forge's own: it blends the encoded input image back in at every
    step."""
    width, height = request.width, request.height
    if getattr(p, "is_hr_pass", False) and noise.ndim == 4:
        # Hires. fix's second pass: Forge made its noise at the target size // 16, which is the size it runs at (up to
        # 15 px under a target that is not a multiple of 16)
        width, height = noise.shape[-1] * LATENT_FACTOR, noise.shape[-2] * LATENT_FACTOR
        p.sd_model.set_hires(False)
        print(f"[MiniMax H3] Hires. fix: second pass at {width}x{height}")
    check_batch_prompts(p)
    shape = p.sd_model.prepare(width, height, int(p.seeds[0]))
    # each batch item's seed, so an item of a batch equals the single picture of its seed
    p.sd_model.generation.seeds = [int(seed) for seed in p.seeds]
    if noise.ndim != 4 or tuple(noise.shape[1:]) != tuple(shape):
        error = H3Error(f"Forge made a {tuple(noise.shape)} latent for H3's plain latent, not [B, {shape[0]}, "
                        f"{shape[1]}, {shape[2]}]: another extension may have changed the latent size. Turn on "
                        "[H3] Packed latent and report this.")
        set_pending_error(error)
        raise error
    if seed_resized(p):
        # Forge's ImageRNG sizes the "resize seed from" noise as width // 8 and height // 8 (rng.py), an SD latent; H3's
        # is 16x, and halving the sizes gives exactly width // 16 and height // 16 for any width and height
        from modules import rng
        p.rng = rng.ImageRNG(shape, p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength,
                             seed_resize_from_h=int(p.seed_resize_from_h) // 2,
                             seed_resize_from_w=int(p.seed_resize_from_w) // 2)
        p.modified_noise = p.rng.next().to(device=noise.device, dtype=noise.dtype)
    if getattr(p, "init_latent", None) is not None:
        if getattr(p, "h3_standard_img2img", False) or getattr(p, "h3_masked_edit", False):
            # standard img2img noises the encoded input image; a masked edit starts from noise (Denoising 1) and
            # Forge's mask blend pins the encoded input image outside the mask
            if tuple(p.init_latent.shape) != tuple(noise.shape):
                error = H3Error("The img2img input image did not reach H3. Set Settings > VAE > VAE for Encoding to "
                                "Full, and check the console for an earlier error.")
                set_pending_error(error)
                raise error
        else:
            # an edit samples from init_latent at full denoise: the start is pure noise
            import torch
            p.init_latent = torch.zeros_like(noise)


def after_sampling(p):
    from .native import patches
    if getattr(p, "h3_request", None) is not None:
        patches.end_sampling()


def postprocess(p, processed):
    """After Forge's own outputs: drop the decoded picture."""
    if getattr(p, "h3_request", None) is None:
        return
    from .native import patches
    patches.end_sampling()
    p.sd_model.release_generation()
