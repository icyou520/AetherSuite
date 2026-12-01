"""Starting points. Each preset picks a type, a real-world size and nudges the type's defaults."""

# id, label, description, settings
PRESETS = (
    ("FAIR_CUMULUS", "Fair-Weather Cumulus", "Classic sunny-day puff",
     dict(kind="CUMULUS", size=800.0)),
    ("BIG_CUMULUS", "Big Billowing Cumulus", "Large, dense cauliflower cloud",
     dict(kind="CUMULUS", size=1600.0, density_mult=1.3, octaves_add=1, height=1.25)),
    ("TOWER", "Towering Cumulus", "Tall growing tower",
     dict(kind="CONGESTUS", size=1500.0, height=1.1)),
    ("ANVIL", "Thunderstorm Anvil", "Full cumulonimbus with anvil top",
     dict(kind="CUMULONIMBUS", size=6000.0, density_mult=1.2)),
    ("OVERCAST", "Overcast Stratus", "Flat grey sheet",
     dict(kind="STRATUS", size=4000.0)),
    ("STRATOCU", "Stratocumulus Deck", "Lumpy deck with blue gaps",
     dict(kind="STRATOCUMULUS", size=3000.0, coverage=0.45)),
    ("MACKEREL", "Mackerel Sky", "Rows of small altocumulus puffs",
     dict(kind="ALTOCUMULUS", size=3000.0)),
    ("RIPPLES", "Cirrocumulus Ripples", "Fine high ripples",
     dict(kind="CIRROCUMULUS", size=2500.0)),
    ("CIRRUS", "Cirrus Wisps", "Hooked mares' tails",
     dict(kind="CIRRUS", size=5000.0)),
    ("RAIN_LAYER", "Rain Layer", "Dark nimbostratus with a ragged base",
     dict(kind="NIMBOSTRATUS", size=5000.0, density_mult=1.2)),
    ("LENTICULAR", "Lenticular UFO", "Smooth stacked lens",
     dict(kind="LENTICULAR", size=2000.0)),
    ("MAMMATUS", "Mammatus Sky", "Storm pouches",
     dict(kind="MAMMATUS", size=3000.0)),
    ("GROUND_FOG", "Ground Fog", "Low patchy fog bank",
     dict(kind="FOG", size=300.0)),
    ("MIST", "Valley Mist", "Thin, very soft mist",
     dict(kind="FOG", size=600.0, density_mult=0.5, soft_mult=1.5, height=0.7)),
    ("CARTOON", "Cartoon Puff", "Clean stylised cloud",
     dict(kind="CARTOON", size=20.0)),
    ("WISPY_CUMULUS", "Wispy Cumulus", "Torn, dissolving cumulus",
     dict(kind="CUMULUS", size=900.0, erosion_mult=2.2, density_mult=0.6, soft_mult=2.5, warp_mult=2.5,
          coverage=0.3)),
    ("STORM_WALL", "Storm Wall", "Very dense, towering cumulonimbus",
     dict(kind="CUMULONIMBUS", size=9000.0, density_mult=1.6, height=1.2, octaves_add=1)),
)
PRESET_IDS = [p[0] for p in PRESETS]

# everything a preset may set, with the neutral value used when it doesn't
NEUTRAL = dict(density_mult=1.0, erosion_mult=1.0, freq_mult=1.0, soft_mult=1.0, warp_mult=1.0,
               octaves_add=0, height=1.0, width=1.0, coverage=0.5)


def get(pid):
    for p in PRESETS:
        if p[0] == pid:
            return p
    return PRESETS[0]
