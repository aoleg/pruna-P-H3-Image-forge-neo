"""What the stand-alone Snapback extension asks a model: whether the picture just made is an edit, and what to restore
it from. Snapback puts back, from the picture that was edited, the pixels an edit did not change; it calls the
engine's snapback_info(p, image) (native/engine.py), answered here. This extension has no snapback of its own.

An edit Snapback can restore is an img2img edit ([H3] Enable Reference on) whose <Picture 1>, the input image, has
the proportions of the result: the model then redraws the picture in place, at the result's size. The VAE does not
see <Picture 1> at that size: MiniMax-H3-Image holds its short edge between 1024 and 2048 pixels, P-H3-Image within
the result's area (pictures.edit_inputs). "seen_size" says so, so that Snapback can treat detail finer than the
model saw as redrawn, not changed. Not one: a <Picture 1> of other proportions (the result is laid out anew), plain
image-to-image, and a picture made without an input image (a blank reference included).
"""

from PIL import Image

INFO_VERSION = 1
# how far the proportions of <Picture 1> and of the result may differ (relative) for the edit to line up with it;
# the VAE's 32-pixel grid alone moves them by up to about 1.5 % at a 1024-pixel short edge
ASPECT_TOLERANCE = 0.02


def edit_info(p, image: Image.Image):
    """None, or for an edit of <Picture 1>: that picture at the size of `image` ("reference"), the size the VAE saw it
    at ("seen_size"), the model's profile as the preset ("preset") and the layout version ("version")."""
    if getattr(p, "h3_request", None) is None or getattr(p, "h3_standard_img2img", False):
        return None
    references = getattr(p, "h3_references", None)
    if not references or getattr(p, "image_mask", None) is not None:
        return None
    pictures = getattr(p, "init_images", None)
    if not pictures or not isinstance(pictures[0], Image.Image):
        return None
    picture = pictures[0]
    width, height = image.size
    if abs((picture.width / picture.height) / (width / height) - 1.0) > ASPECT_TOLERANCE:
        return None
    from modules import images
    from modules.shared import opts

    picture = images.flatten(picture, opts.img2img_background_color)
    if picture.size != image.size:
        picture = picture.resize(image.size, Image.Resampling.LANCZOS)
    seen = references[0]
    profile = getattr(getattr(p, "h3_components", None), "profile", None)
    return {"version": INFO_VERSION, "reference": picture, "seen_size": (int(seen.shape[2]), int(seen.shape[1])),
            "preset": getattr(profile, "name", "h3")}
