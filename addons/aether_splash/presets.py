"""Splash presets: a style, its settings and a liquid look. Values not listed fall back to the node defaults."""

from . import splash

S, M, C = splash.STYLE_INDEX["STREAM"], splash.STYLE_INDEX["SMEAR"], splash.STYLE_INDEX["CROWN"]

# id: (label, description, look, values)
PRESETS = {
    # ---- streams
    "WATER_POUR": ("Water Pour", "Clear pouring stream that beads and breaks into drops at the end", "WATER",
                   {"Style": S, "Thickness": 0.02, "Taper Start": 0.05, "Taper End": 0.25, "Beads": 0.15,
                    "Bead Length": 6.0, "Breakup": 0.25, "Spray": 0.04, "Spray Spread": 3.0, "Wobble": 0.12,
                    "Smooth": 2}),
    "LONG_STREAK": ("Splash Streak", "A flying streak of liquid flung through the air, shedding spray", "WATER",
                    {"Style": S, "Thickness": 0.018, "Taper Start": 0.6, "Taper End": 0.1, "Beads": 0.3,
                     "Bead Length": 3.5, "Breakup": 0.45, "Spray": 0.18, "Spray Spread": 5.0, "Spray Size": 0.35,
                     "Wobble": 0.35, "Smooth": 2}),
    "DROPLET_TRAIL": ("Droplet Trail", "A string of separate drops along the stroke", "WATER",
                      {"Style": S, "Thickness": 0.012, "Taper Start": 0.1, "Taper End": 0.4, "Beads": 0.6,
                       "Bead Length": 3.0, "Breakup": 1.0, "Spray": 0.0, "Wobble": 0.1, "Smooth": 1}),
    "HONEY_DRIZZLE": ("Honey Drizzle", "Thick, smooth honey ribbon", "HONEY",
                      {"Style": S, "Thickness": 0.012, "Taper Start": 0.05, "Taper End": 0.15, "Beads": 0.06,
                       "Bead Length": 8.0, "Breakup": 0.0, "Spray": 0.0, "Wobble": 0.05, "Smooth": 3}),
    "CHOCOLATE_POUR": ("Chocolate Pour", "Heavy molten chocolate stream", "CHOCOLATE",
                       {"Style": S, "Thickness": 0.03, "Taper Start": 0.03, "Taper End": 0.12, "Beads": 0.1,
                        "Bead Length": 7.0, "Breakup": 0.0, "Spray": 0.0, "Wobble": 0.08, "Smooth": 3}),
    "SLIME_STRAND": ("Slime Strand", "Gooey stretched strand with lumps", "SLIME",
                     {"Style": S, "Thickness": 0.015, "Taper Start": 0.3, "Taper End": 0.3, "Beads": 0.45,
                      "Bead Length": 4.0, "Breakup": 0.0, "Spray": 0.0, "Wobble": 0.25, "Smooth": 3}),
    # ---- smears and brush strokes
    "PAINT_STROKE": ("Paint Brush Stroke", "Oil-paint brush stroke with bristle grooves", "PAINT",
                     {"Style": M, "Thickness": 0.008, "Width": 0.06, "Bristles": 0.55, "Bristle Count": 14,
                      "Ridge": 0.5, "Taper Start": 0.08, "Taper End": 0.3, "Wobble": 0.2, "Wobble Scale": 12.0,
                      "Drips": 0.0, "Smooth": 1, "Detail": 3.5}),
    "IMPASTO": ("Impasto", "Thick buttery paint piled high at the edges", "PAINT",
                {"Style": M, "Thickness": 0.016, "Width": 0.08, "Bristles": 0.7, "Bristle Count": 12,
                 "Ridge": 1.0, "Taper Start": 0.05, "Taper End": 0.2, "Wobble": 0.3, "Wobble Scale": 8.0,
                 "Smooth": 1, "Detail": 3.0}),
    "PAINT_DRIPS": ("Dripping Paint", "Wet paint stroke that runs down walls", "PAINT",
                    {"Style": M, "Thickness": 0.01, "Width": 0.08, "Bristles": 0.2, "Ridge": 0.4,
                     "Drips": 0.6, "Drip Length": 0.35, "Taper Start": 0.05, "Taper End": 0.15, "Wobble": 0.15,
                     "Smooth": 2}),
    "WET_STREAK": ("Wet Streak", "Thin water smear left on glass or a countertop", "WATER",
                   {"Style": M, "Thickness": 0.004, "Width": 0.04, "Bristles": 0.0, "Ridge": 0.8,
                    "Taper Start": 0.2, "Taper End": 0.5, "Wobble": 0.4, "Wobble Scale": 20.0, "Drips": 0.0,
                    "Smooth": 2, "Detail": 3.0}),
    "BLOOD_SMEAR": ("Blood Smear", "Dark glossy smear with runs", "BLOOD",
                    {"Style": M, "Thickness": 0.006, "Width": 0.07, "Bristles": 0.3, "Ridge": 0.6,
                     "Drips": 0.35, "Drip Length": 0.2, "Taper Start": 0.1, "Taper End": 0.6, "Wobble": 0.35,
                     "Smooth": 2}),
    # ---- crowns and splats
    "MILK_CROWN": ("Milk Crown", "Classic milk-drop crown with spikes and droplets", "MILK",
                   {"Style": C, "Thickness": 0.01, "Crown Height": 0.7, "Flare": 0.45, "Spikes": 22,
                    "Spike Length": 0.55, "Tilt": 0.12, "Droplets": 0.85, "Wall": 0.06, "Pool": 1.8, "Smooth": 2}),
    "WATER_CROWN": ("Water Crown", "Clear water crown splash", "WATER",
                    {"Style": C, "Thickness": 0.01, "Crown Height": 0.55, "Flare": 0.35, "Spikes": 16,
                     "Spike Length": 0.45, "Tilt": 0.2, "Droplets": 0.7, "Wall": 0.05, "Pool": 2.2, "Smooth": 2}),
    "COFFEE_SPLASH": ("Coffee Splash", "Tall, wild coffee splash with long fingers", "COFFEE",
                      {"Style": C, "Thickness": 0.01, "Crown Height": 0.9, "Flare": 0.6, "Spikes": 14,
                       "Spike Length": 0.9, "Tilt": 0.3, "Droplets": 0.9, "Wall": 0.055, "Pool": 1.4, "Smooth": 2}),
    "PAINT_SPLAT": ("Paint Splat", "Flat splat with radiating fingers and flung drops", "PAINT",
                    {"Style": C, "Thickness": 0.01, "Crown Height": 0.06, "Flare": 0.0, "Spikes": 26,
                     "Spike Length": 0.9, "Tilt": 1.0, "Droplets": 0.9, "Wall": 0.05, "Pool": 1.0, "Smooth": 2}),
    "INK_SPLATTER": ("Ink Splatter", "Explosive ink splatter with many thin rays", "INK",
                     {"Style": C, "Thickness": 0.008, "Crown Height": 0.03, "Flare": 0.0, "Spikes": 44,
                      "Spike Length": 1.4, "Tilt": 1.0, "Droplets": 1.0, "Wall": 0.035, "Pool": 0.9, "Smooth": 1}),
    "LAVA_BLOB": ("Lava Splat", "Glowing molten splat", "LAVA",
                  {"Style": C, "Thickness": 0.02, "Crown Height": 0.25, "Flare": 0.2, "Spikes": 10,
                   "Spike Length": 0.35, "Tilt": 0.7, "Droplets": 0.4, "Wall": 0.1, "Pool": 1.3, "Smooth": 4}),
}

GROUPS = (("Streams", ("WATER_POUR", "LONG_STREAK", "DROPLET_TRAIL", "HONEY_DRIZZLE", "CHOCOLATE_POUR", "SLIME_STRAND")),
          ("Brush & Smears", ("PAINT_STROKE", "IMPASTO", "PAINT_DRIPS", "WET_STREAK", "BLOOD_SMEAR")),
          ("Crowns & Splats", ("MILK_CROWN", "WATER_CROWN", "COFFEE_SPLASH", "PAINT_SPLAT", "INK_SPLATTER", "LAVA_BLOB")))

DEFAULTS = {p[0]: p[2] for p in splash.PARAMS if p[1] in ("Int", "Float")}


def enum_items():
    items, i = [], 0
    for _group, ids in GROUPS:
        for pid in ids:
            lab, desc, _look, vals = PRESETS[pid]
            icon = splash.STYLES[vals["Style"]][3]
            items.append((pid, lab, desc, icon, i))
            i += 1
    return items


def values(pid):
    """Full value set: node defaults overridden by the preset, so switching presets never leaks old values."""
    out = dict(DEFAULTS)
    out.update(PRESETS[pid][3])
    return out
