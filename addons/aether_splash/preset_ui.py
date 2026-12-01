"""The two preset sections every Aether panel shares.

Blue "Apply to Selected" presets only change the selected objects (settings and look).
Orange "Demo Scenes" build something new: their own objects, camera and lights."""

OBJECT_ICON = "COLLECTION_COLOR_05"
SCENE_ICON = "COLLECTION_COLOR_02"


def _grid(layout, columns):
    return layout.grid_flow(row_major=True, columns=columns, even_columns=True, even_rows=True, align=True)


def _names(objs):
    if not objs:
        return ""
    return objs[0].name if len(objs) == 1 else f"{objs[0].name} + {len(objs) - 1} more"


def object_presets(layout, op, items, targets, need="Select a mesh", title="Apply to Selected",
                   columns=2, default_closed=False):
    """items: (id, label) pairs; op takes a `pid` string. targets: the objects the presets will change."""
    header, body = layout.panel("aether_object_presets", default_closed=default_closed)
    header.label(text=title, icon=OBJECT_ICON)
    if body is None:
        return
    box = body.box()
    if targets:
        box.label(text=f"Turns {_names(targets)} into:", icon="RESTRICT_SELECT_OFF")
    else:
        box.label(text=need, icon="ERROR")
    grid = _grid(box, columns)
    grid.enabled = bool(targets)
    for pid, label in items:
        grid.operator(op, text=label, icon=OBJECT_ICON).pid = pid


def scene_presets(layout, op, items, title="Demo Scenes",
                  note="Builds a full example: new objects, camera, lights", columns=2, default_closed=True):
    header, body = layout.panel("aether_scene_presets", default_closed=default_closed)
    header.label(text=title, icon=SCENE_ICON)
    if body is None:
        return
    box = body.box()
    if note:
        box.label(text=note, icon="INFO")
    grid = _grid(box, columns)
    for pid, label in items:
        grid.operator(op, text=label, icon=SCENE_ICON).pid = pid
