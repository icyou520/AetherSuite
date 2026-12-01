"""Real-world destruction presets (SI units: m, kg/m³, MPa, m/s, s).

Glue strength is the *effective* tensile strength of the pre-scored crack
network, i.e. what VFX artists dial into rigid-body glue: intact material is
stronger, but a pre-fractured object only has to beat the weakest seam.
"""

DEFAULT_PRESET = "CONCRETE_WALL"

PRESETS = {
    "CONCRETE_WALL": dict(
        label="Concrete Wall · Wrecking Ball",
        desc="4 × 3 m reinforced-look concrete wall hit by a 1.8 t wrecking ball at 9 m/s",
        demo="WALL", demo_size=(4.0, 0.3, 3.0), material="CONCRETE",
        pattern="VORONOI", num_pieces=150, seed=7,
        impact_uvw=(0.5, 0.0, 0.55), impact_dir=(0.0, 1.0, 0.0),
        impact_cluster=0.6, cluster_radius_m=0.8,
        shatter_radius_m=0.0,
        noise_amp_m=0.025, noise_freq=5.0, detail_m=0.09,
        density=2400.0, glue_mpa=0.3, friction=0.9, restitution=0.0,
        lin_damp=0.1, ang_damp=0.5,
        anchor="BASE", anchor_band_m=0.2,
        trigger="WRECKING_BALL", impact_frame=14, speed_ms=9.0,
        impactor_radius_m=0.45, impactor_mass_kg=1800.0, punch_depth_m=1.4,
        frame_start=1, frame_end=110, substeps=30, iterations=150,
        max_debris=1800, debris_min_m=0.006, debris_max_m=0.045,
        debris_elong=1.3, debris_spread_ms=2.8, debris_per_m2=220.0,
    ),
    "BRICK_WALL": dict(
        label="Brick Wall · Wrecking Ball",
        desc="Running-bond clay brick wall (215 × 65 mm bricks, weak lime mortar)",
        demo="WALL", demo_size=(2.6, 0.1025, 1.95), material="BRICK",
        pattern="BRICK", num_pieces=0, seed=3,
        brick_size_m=(0.225, 0.1025, 0.075),
        impact_uvw=(0.45, 0.0, 0.5), impact_dir=(0.0, 1.0, 0.0),
        impact_cluster=1.0, cluster_radius_m=0.35,
        shatter_radius_m=0.55,
        noise_amp_m=0.006, noise_freq=18.0, detail_m=0.035,
        density=1900.0, glue_mpa=0.6, friction=0.85, restitution=0.0,
        lin_damp=0.1, ang_damp=0.5,
        anchor="BASE", anchor_band_m=0.16,
        trigger="WRECKING_BALL", impact_frame=12, speed_ms=7.0,
        impactor_radius_m=0.35, impactor_mass_kg=900.0, punch_depth_m=1.0,
        frame_start=1, frame_end=110, substeps=30, iterations=220,
        max_debris=1400, debris_min_m=0.004, debris_max_m=0.03,
        debris_elong=1.4, debris_spread_ms=2.0, debris_per_m2=600.0,
    ),
    "GLASS_PANE": dict(
        label="Glass Pane · Thrown Rock",
        desc="8 mm float-glass window in a fixed frame, hit by a 0.3 kg rock at 16 m/s",
        demo="PANE", demo_size=(1.2, 0.008, 1.0), material="GLASS",
        pattern="GLASS", num_pieces=170, seed=11,
        glass_rings=9, glass_spokes=17,
        impact_uvw=(0.42, 0.0, 0.58), impact_dir=(0.0, 1.0, 0.0),
        impact_cluster=0.0, cluster_radius_m=0.06,
        shatter_radius_m=0.18,
        noise_amp_m=0.0, noise_freq=0.0, detail_m=1.0,
        density=2500.0, glue_mpa=0.4, friction=0.35, restitution=0.08,
        lin_damp=0.04, ang_damp=0.2,
        anchor="BORDER", anchor_band_m=0.03,
        trigger="PROJECTILE", impact_frame=10, speed_ms=16.0,
        impactor_radius_m=0.03, impactor_mass_kg=0.3, punch_depth_m=6.0,
        frame_start=1, frame_end=100, substeps=30, iterations=150,
        max_debris=1600, debris_min_m=0.002, debris_max_m=0.018,
        debris_elong=2.5, debris_spread_ms=3.5, debris_per_m2=9000.0,
    ),
    "WOOD_PLANK": dict(
        label="Pine Plank · Falling Weight",
        desc="2 m pine plank (650 kg/m³) on two supports, snapped by a falling 60 kg weight",
        demo="PLANK", demo_size=(2.0, 0.2, 0.045), material="WOOD",
        pattern="WOOD", num_pieces=60, seed=5, grain_stretch=7.0,
        impact_uvw=(0.5, 0.5, 1.0), impact_dir=(0.0, 0.0, -1.0),
        impact_cluster=0.55, cluster_radius_m=0.25,
        shatter_radius_m=0.0,
        noise_amp_m=0.004, noise_freq=25.0, detail_m=0.02,
        density=650.0, glue_mpa=0.5, friction=0.6, restitution=0.03,
        lin_damp=0.08, ang_damp=0.4,
        anchor="ENDS", anchor_band_m=0.12,
        trigger="WRECKING_BALL", impact_frame=12, speed_ms=6.5,
        impactor_radius_m=0.18, impactor_mass_kg=60.0, punch_depth_m=0.8,
        frame_start=1, frame_end=100, substeps=30, iterations=150,
        max_debris=900, debris_min_m=0.004, debris_max_m=0.03,
        debris_elong=6.0, debris_spread_ms=2.0, debris_per_m2=1800.0,
    ),
    "MARBLE_COLUMN": dict(
        label="Marble Column · Topple & Drop",
        desc="1.8 m Carrara marble column (2700 kg/m³) dropped 1.2 m, tilted 14°",
        demo="COLUMN", demo_size=(0.5, 0.5, 1.8), material="MARBLE",
        pattern="VORONOI", num_pieces=110, seed=21,
        impact_uvw=(0.5, 0.5, 0.0), impact_dir=(0.0, 0.0, -1.0),
        impact_cluster=0.4, cluster_radius_m=0.5,
        shatter_radius_m=0.0,
        noise_amp_m=0.012, noise_freq=9.0, detail_m=0.05,
        density=2700.0, glue_mpa=0.35, friction=0.8, restitution=0.0,
        lin_damp=0.08, ang_damp=0.5,
        anchor="NONE", anchor_band_m=0.0,
        trigger="DROP", impact_frame=1, speed_ms=0.0, drop_height_m=1.2, tilt_deg=14.0,
        impactor_radius_m=0.0, impactor_mass_kg=0.0, punch_depth_m=0.0,
        frame_start=1, frame_end=110, substeps=30, iterations=150,
        max_debris=1400, debris_min_m=0.004, debris_max_m=0.035,
        debris_elong=1.3, debris_spread_ms=2.2, debris_per_m2=700.0,
    ),
    "CONCRETE_BLAST": dict(
        label="Concrete Block · Explosion",
        desc="1.6 m concrete block with a centre charge, fragments thrown at ~14 m/s",
        demo="BLOCK", demo_size=(1.6, 1.6, 1.6), material="CONCRETE",
        pattern="VORONOI", num_pieces=220, seed=13,
        impact_uvw=(0.5, 0.5, 0.45), impact_dir=(0.0, 0.0, 1.0),
        impact_cluster=0.45, cluster_radius_m=0.45,
        shatter_radius_m=0.9,
        noise_amp_m=0.02, noise_freq=6.0, detail_m=0.07,
        density=2400.0, glue_mpa=0.8, friction=0.9, restitution=0.0,
        lin_damp=0.08, ang_damp=0.45,
        anchor="NONE", anchor_band_m=0.0,
        trigger="EXPLOSION", impact_frame=10, speed_ms=14.0,
        impactor_radius_m=0.35, impactor_mass_kg=0.0, punch_depth_m=0.0,
        frame_start=1, frame_end=110, substeps=30, iterations=150,
        max_debris=2500, debris_min_m=0.005, debris_max_m=0.04,
        debris_elong=1.3, debris_spread_ms=6.0, debris_per_m2=260.0,
    ),
}

# Defaults for keys a preset may omit.
COMMON = dict(
    brick_size_m=(0.225, 0.1025, 0.075), glass_rings=8, glass_spokes=16,
    grain_stretch=1.0, drop_height_m=0.0, tilt_deg=0.0, shatter_radius_m=0.0,
)


# One-click materials for the user's own mesh: (label, description, preset the material settings come from)
OBJECT_PRESETS = {
    "CONCRETE": ("Concrete", "Reinforced-look concrete: chunky Voronoi pieces, dusty debris", "CONCRETE_WALL"),
    "BRICK": ("Brick", "Running-bond clay bricks in weak lime mortar", "BRICK_WALL"),
    "GLASS": ("Glass", "Float glass: radial and ring cracks, sharp shards", "GLASS_PANE"),
    "WOOD": ("Wood", "Pine: long splinters along the grain", "WOOD_PLANK"),
    "MARBLE": ("Marble", "Veined marble: heavy, brittle chunks", "MARBLE_COLUMN"),
}

# Preset keys that describe the material; the rest (trigger, anchor, timing) describe the event.
MATERIAL_KEYS = ("material", "pattern", "num_pieces", "seed", "glass_rings", "glass_spokes", "brick_size_m",
                 "impact_cluster", "cluster_radius_m", "shatter_radius_m", "noise_amp_m", "noise_freq", "detail_m",
                 "grain_stretch", "density", "glue_mpa", "friction", "restitution", "lin_damp", "ang_damp",
                 "substeps", "iterations", "max_debris", "debris_min_m", "debris_max_m", "debris_elong",
                 "debris_spread_ms", "debris_per_m2")


def get(pid):
    p = dict(COMMON)
    p.update(PRESETS.get(pid, PRESETS[DEFAULT_PRESET]))
    return p


def enum_items():
    return [(k, v["label"], v["desc"]) for k, v in PRESETS.items()]
