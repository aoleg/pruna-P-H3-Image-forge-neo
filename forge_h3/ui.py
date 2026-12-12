"""Small H3 accordion and native-control events for Forge's Gradio interface."""

import html
import logging

import gradio as gr

from . import blank_reference
from .contracts import H3Error
from .integration import checkpoint_info
from .models import ROLE_LABELS, inspect_model
from .profiles import H3_IMAGE, H3_IMAGE_REFERENCE

COMPONENTS = {}
NATIVE_CONTROLS = ("sampling", "scheduler", "cfg_scale")
# Forge's InputAccordions that do nothing for H3, by elem_id after the tab: Hires. fix, and the Refiner when
# Settings shows it (Forge Neo's processing script names it just "enable"); hidden and turned off while an H3
# checkpoint is selected, shown again after
HIDDEN_ACCORDIONS = ("hr", "enable")
# Hires. fix works on the plain latent: shown for MiniMax-H3-Image unless [H3] Packed latent is on
PLAIN_ACCORDIONS = ("hr",)
PANELS = []
logger = logging.getLogger("forge_h3")


def _in_blocks():
    # Forge also creates components outside the UI build (on page load); events can only be bound inside it
    return gr.context.Context.root_block is not None


def capture(component, **kwargs):
    elem_id = getattr(component, "elem_id", None)
    if elem_id:
        COMPONENTS[elem_id] = component
        if elem_id in ("setting_sd_model_checkpoint", "setting_sd_modules", "forge_ui_preset"):
            bind_all(elem_id)


class Panel:
    def __init__(self, is_img2img):
        self.tab = "img2img" if is_img2img else "txt2img"
        self.is_img2img = is_img2img
        self.saved = gr.State({"active": False})
        with gr.Accordion("MiniMax H3", open=False, visible=False, elem_id=f"{self.tab}_h3_panel") as self.accordion:
            self.status = gr.Markdown("Select the H3 text encoder and VAE in VAE / Text Encoder.")
            if is_img2img:
                gr.Markdown("With **[H3] Enable Reference** on (Settings → MiniMax H3), img2img is an **edit** with "
                            "MiniMax-H3-Image or P-H3-Image: the input image is `<Picture 1>`, the picture to edit; the "
                            "**ImageStitch Integrated** gallery holds the references, `<Picture 2>` onwards (16 pictures "
                            "in all for MiniMax-H3-Image, 8 for P-H3-Image). Name them in the prompt (\"the hat from "
                            "<Picture 2>\"). The picture is generated at Width x Height; Resize mode and Denoising "
                            "strength are not used. With the setting off, img2img is Forge's own: the input image is "
                            "noised at Denoising strength, with either model.")
            with gr.Accordion("Components", open=False):
                self.summary = gr.Markdown("")
            # no gr.Group (or anything else that renders a .styler) inside the panel: sd-webui-tabs-extension takes a
            # script block with one for an extension and hides it behind a tab named after the first inner accordion
            self.blank = gr.Checkbox(False, label="Blank reference", elem_id=f"{self.tab}_h3_blank",
                                     info="a black picture as an edit's <Picture 1>, without editing anything: denser "
                                          "colour and less pixel-level grit at 16 MP, and a different composition. "
                                          "Not used in an img2img edit, which has its own pictures.")
            self.blank_from = gr.Slider(0, 100, value=blank_reference.DEFAULT_START, step=1, label="Blank reference from (% of denoising)",
                                        elem_id=f"{self.tab}_h3_blank_from", visible=False,
                                        info="each sixth is one of MiniMax-H3-Image's six steps: 33 starts at the "
                                             "third, 50 at the fourth; the plain prompt shapes the steps before")
            self.blank_to = gr.Slider(0, 100, value=blank_reference.DEFAULT_END, step=1, label="Blank reference to (% of denoising)",
                                      elem_id=f"{self.tab}_h3_blank_to", visible=False)
            self.blank_controls = [self.blank_from, self.blank_to]
            if _in_blocks():
                self.blank.change(self.show_blank, inputs=[self.blank], outputs=self.blank_controls, queue=False,
                                  show_progress=False)
                # a box ticked by ui-config.json starts ticked without a change event: show its sliders on page load
                gr.context.Context.root_block.load(self.show_blank, inputs=[self.blank], outputs=self.blank_controls,
                                                   queue=False, show_progress=False)
        self.bound = False
        self.attempts = []
        PANELS.append(self)

    def show_blank(self, on):
        # Gradio takes one update per output, as a list for several
        return [gr.update(visible=bool(on)) for _ in self.blank_controls]

    @property
    def inputs(self):
        # the script's args, in integration.process's order
        return [self.blank, self.blank_from, self.blank_to]

    @property
    def infotext_fields(self):
        # "H3 Blank reference: 33-100%" ticks the box and sets the sliders, "off" unticks it, and an infotext without the
        # entry (older pictures, other models) leaves them as they are: None makes Forge skip the field
        def state(d):
            return blank_reference.pasted(d.get(blank_reference.INFOTEXT))

        def enabled(d):
            pasted = state(d)
            return None if pasted is None else pasted[0]

        def bound(d, index):
            pasted = state(d)
            return None if pasted is None or pasted[1] is None else (pasted[1].start, pasted[1].end)[index]
        return [(self.blank, enabled), (self.blank_from, lambda d: bound(d, 0)), (self.blank_to, lambda d: bound(d, 1))]

    @property
    def needed(self):
        ids = [f"{self.tab}_{name}" for name in NATIVE_CONTROLS]
        return ids + ["setting_sd_model_checkpoint", "setting_sd_modules"]

    def bind(self, trigger="?"):
        if self.bound:
            return
        if not _in_blocks():
            self.attempts.append(f"{trigger}: outside Blocks")
            return
        ids = [f"{self.tab}_{name}" for name in NATIVE_CONTROLS]
        needed = self.needed
        if any(name not in COMPONENTS for name in needed):
            self.attempts.append(f"{trigger}: waiting for {', '.join(n for n in needed if n not in COMPONENTS)}")
            logger.debug("Waiting for H3 native controls for %s.", self.tab)
            return
        native = [COMPONENTS[name] for name in ids]
        checkpoint = COMPONENTS["setting_sd_model_checkpoint"]
        modules = COMPONENTS["setting_sd_modules"]
        preset = COMPONENTS.get("forge_ui_preset")
        defaults = [{key: getattr(c, key) for key in ("minimum", "maximum", "step", "label", "visible", "choices", "interactive")
                     if hasattr(c, key)} for c in native]
        preset_input = [preset] if preset is not None else []
        hidden_names = [name for name in HIDDEN_ACCORDIONS
                        if f"{self.tab}_{name}" in COMPONENTS and f"{self.tab}_{name}-checkbox" in COMPONENTS]
        hidden = [(COMPONENTS[f"{self.tab}_{name}"], COMPONENTS[f"{self.tab}_{name}-checkbox"]) for name in hidden_names]
        inputs = [checkpoint, modules, self.saved] + native + preset_input
        outputs = ([self.accordion, self.status, self.summary, self.saved] + native + preset_input
                   + [component for pair in hidden for component in pair])

        def update(value, module_values, saved, *values):
            values = values[:len(native)]
            info = checkpoint_info(value)
            error = ""
            active = False
            if info:
                try:
                    item = inspect_model(info.filename)
                    active = item is not None and item.role == "dit"
                except H3Error as exc:
                    error = str(exc)
            saved = dict(saved or {"active": False})
            entering = active and not saved.get("active")
            leaving = not active and saved.get("active")
            if entering:
                saved["native"] = [dict(config, value=value) for config, value in zip(defaults, values)]
            summary = ""
            profile = None
            if active:
                try:
                    from .integration import module_paths
                    from .models import resolve_components
                    components = resolve_components(info.filename, module_paths(module_values))
                    profile = components.profile
                    experimental = f" (experimental: {components.experimental})" if components.experimental else ""
                    summary = "  \n".join([f"**Model:** {profile.label}{experimental}"]
                                          + [f"**{ROLE_LABELS[m.role].title()}:** {html.escape(m.path.name)} ({m.quantization})"
                                             for m in components.models])
                    error = ""
                except H3Error as exc:
                    error = str(exc)
            updates = [gr.update() for _ in native]
            # the profile's recipe when its text encoder and VAE are selected, else the one saved last, on entering
            # and when the selected modules change it
            if active and profile is not None and (entering or saved.get("profile") != profile.name):
                sampler, scheduler, cfg = preset_settings(self.tab, profile)
                updates[0] = gr.update(value=sampler)
                updates[1] = gr.update(value=scheduler)
                updates[2] = gr.update(value=cfg) if cfg is not None else gr.update()
                saved["profile"] = profile.name
            elif leaving:
                updates = [gr.update(**config) for config in saved.get("native", [])]
                saved.pop("native", None)
                saved.pop("profile", None)
            saved["active"] = active
            if error:
                status = html.escape(error)
            elif profile is not None:
                shift = f"Shift {profile.shift:g}, " if profile.shift_used else ""
                status = (f"{profile.label} makes one still image per generation: {profile.sampler}, {profile.scheduler}, "
                          f"{profile.steps} steps, CFG {profile.cfg:g}, {shift}best at about {profile.size}x{profile.size} "
                          f"(the {profile.label} UI preset).")
                if profile is H3_IMAGE:
                    sampler, scheduler, steps = H3_IMAGE_REFERENCE
                    status += f" MiniMax's reference recipe is {sampler}, {scheduler}, {steps} steps."
            else:
                status = "H3 makes one still image per generation."
            return ([gr.update(visible=active), status, summary, saved] + updates
                    + ([gr.update()] if preset is not None else [])
                    + hidden_updates(hidden_names, active, leaving, shown_accordions(profile)))

        for event in (checkpoint.change, modules.change):
            event(update, inputs=inputs, outputs=outputs, queue=False, show_progress=False)
        gr.context.Context.root_block.load(update, inputs=inputs, outputs=outputs, queue=False, show_progress=False)
        self.bound = True
        logger.info("H3 native controls connected for %s.", self.tab)


def preset_settings(tab, profile=H3_IMAGE):
    """The sampler, schedule and CFG saved for the profile's preset in Settings, which start from the profile's recipe
    (every Forge sampler and schedule works); a CFG of 0 there keeps the current one (None), as Forge's presets do."""
    from .native.presets import preset_values

    kind = "i2i" if tab == "img2img" else "t2i"
    sampler, scheduler, cfg, _shift = preset_values(profile, kind)
    sampler = sampler or profile.sampler
    scheduler = scheduler or profile.scheduler
    if cfg is None:
        cfg = profile.cfg
    return sampler, scheduler, cfg if cfg > 0 else None


def shown_accordions(profile) -> tuple[str, ...]:
    """The hidden accordions that stay shown for this profile: Hires. fix for MiniMax-H3-Image on the plain latent
    (its default). The [H3] Packed latent setting is read when the checkpoint or the modules change and on page
    load."""
    if profile is not H3_IMAGE:
        return ()
    from modules import shared

    from .integration import PACKED_LATENT_SETTING
    return () if getattr(shared.opts, PACKED_LATENT_SETTING, False) else PLAIN_ACCORDIONS


def hidden_updates(names, active, leaving, shown=()):
    """For each hidden accordion (by name): the accordion, then its checkbox (the value Forge reads). shown: the
    ones H3 takes right now, which stay as the user left them."""
    updates = []
    for name in names:
        if active and name in shown:
            updates += [gr.update(visible=True), gr.update()]
        elif active:
            updates += [gr.update(visible=False), gr.update(value=False)]
        elif leaving:
            updates += [gr.update(visible=True), gr.update()]
        else:
            updates += [gr.update(), gr.update()]
    return updates


def bind_all(trigger="ui_tabs"):
    for panel in PANELS:
        panel.bind(trigger)
    return []


def check_bindings(*_args):
    # Forge also builds panel instances it never renders; a tab is fine as long as one of its panels is bound
    for tab in dict.fromkeys(panel.tab for panel in PANELS):
        panels = [panel for panel in PANELS if panel.tab == tab]
        if any(panel.bound for panel in panels):
            continue
        missing = sorted({name for panel in panels for name in panel.needed if name not in COMPONENTS})
        attempts = [attempt for panel in panels for attempt in panel.attempts]
        logger.error("H3 native controls were not found for %s (missing: %s; attempts: %s); restart Forge after "
                     "updating it.", tab, ", ".join(missing) or "none", "; ".join(attempts) or "none")


def reset():
    COMPONENTS.clear()
    PANELS.clear()
