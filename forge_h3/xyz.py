"""The "[H3] Packed latent" axis of Forge's X/Y/Z plot: False / True per cell, for A/B grids of MiniMax-H3-Image's
plain latent (False, the default) against the packed one of earlier versions (True).

The axis sets the setting as a per-generation override (xyz_grid.apply_override), which
integration.plain_latent_requested reads before the setting itself.
"""

from .integration import PACKED_LATENT_SETTING

AXIS_LABEL = "[H3] Packed latent"


def find_xyz_grid():
    """Forge's X/Y/Z plot script module, or None when it is not loaded."""
    from modules import scripts

    for data in scripts.scripts_data:
        if data.script_class.__module__ in ("xyz_grid.py", "scripts.xyz_grid") and hasattr(data.module, "AxisOption"):
            return data.module
    return None


def add_axis(xyz_grid=None) -> bool:
    """Add the axis once (Forge runs on_before_ui again on every UI reload). Returns whether the axis is there."""
    xyz_grid = xyz_grid or find_xyz_grid()
    if xyz_grid is None:
        return False
    if any(option.label == AXIS_LABEL for option in xyz_grid.axis_options):
        return True
    xyz_grid.axis_options.append(xyz_grid.AxisOption(
        AXIS_LABEL, str, xyz_grid.apply_override(PACKED_LATENT_SETTING, boolean=True),
        choices=xyz_grid.boolean_choice(reverse=True)))
    return True


def register(*args, **kwargs) -> None:
    try:
        if not add_axis():
            print("[MiniMax H3] Forge's X/Y/Z plot is not loaded: no [H3] Packed latent axis")
    except Exception as e:
        # the setting still works without the axis
        print(f"[MiniMax H3] could not add the [H3] Packed latent axis to the X/Y/Z plot: {e}")
