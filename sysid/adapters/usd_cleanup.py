"""Repair one known URDF-importer visual-reference defect before scene cloning.

Merged fixed links can leave references to visual prims absent from the generated
physics layer. Thousands of clones repeat the same omni.usd warning. Remove only
those provably dangling visual references without changing physics data. Import
warnings are temporarily muted on the USD channel; errors remain visible.
"""
from pathlib import Path
from contextlib import contextmanager


@contextmanager
def quiet_usd_import():
    """Mute only USD-channel warnings while the importer creates broken visuals.

    Errors remain visible. Restore the exact previous channel setting, including
    inheritance, before simulation starts. This is not a global log-level change.
    The generated references are repaired before the population is cloned.
    """
    import omni.log

    log = omni.log.get_log()
    status, level, behavior = log.get_channel_level("omni.usd")
    if status != 0:  # A not-yet-registered channel inherits the global setting.
        level, behavior = omni.log.Level.WARN, omni.log.SettingBehavior.INHERIT
    log.set_channel_level(
        "omni.usd", omni.log.Level.ERROR, omni.log.SettingBehavior.OVERRIDE
    )
    try:
        yield
    finally:
        log.set_channel_level("omni.usd", level, behavior)


def repair_visual_references(usd_directory):
    from pxr import Sdf

    removed = []
    for path in sorted(Path(usd_directory).rglob("*.usd")):
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            continue
        paths = []
        layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)
        changed = False
        for prim_path in paths:
            prim = layer.GetPrimAtPath(prim_path)
            if not prim or prim.name != "visuals" or not prim.HasInfo("references"):
                continue
            for ref in list(prim.referenceList.GetAppliedItems()):
                if not str(ref.primPath).startswith("/visuals/"):
                    continue
                if ref.assetPath:
                    target_path = Sdf.ComputeAssetPathRelativeToLayer(
                        layer, ref.assetPath
                    )
                    target = Sdf.Layer.FindOrOpen(target_path)
                else:
                    # The importer uses internal references. Restrict repair to
                    # its self-contained visual library, not arbitrary composed
                    # references whose targets could live in another sublayer.
                    if not layer.GetPrimAtPath("/visuals"):
                        continue
                    target = layer
                # A missing *file* or any nonvisual reference remains visible as
                # an error/warning. Only an existing layer with a missing visual
                # prim matches the importer defect reported by the user.
                if target is not None and not target.GetPrimAtPath(ref.primPath):
                    prim.referenceList.RemoveItemEdits(ref)
                    removed.append(
                        dict(
                            layer=path.name,
                            prim=str(prim_path),
                            target=str(ref.primPath),
                        )
                    )
                    changed = True
        if changed:
            layer.Save()
    return removed
