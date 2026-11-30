"""PMCO vFinal: validated baseline weights + optional scene-aware genre experiment.

The survey (9 raters / 10 photos) did NOT validate replacing the baseline
Energy / Valence weights. For genre diversification, explicitly set
genre_strategy='scene_experiment'; it is not a validated quality improvement.

PMCO: interpretable prototype image-feature to music-parameter mapping.

These heuristics are design hypotheses, NOT scientifically validated perceptual laws.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from io import BytesIO
from typing import Optional
import numpy as np
from PIL import Image

@dataclass
class ImageFeatures:
    brightness: float
    saturation: float
    contrast: float
    complexity: float
    warmth: float

@dataclass
class MusicPlan:
    energy: float
    valence: float
    bpm: int
    genre: str
    instrument: str
    dynamics: str
    explanation: dict

def _clip01(n):
    return float(np.clip(n, 0.0, 1.0))

def extract_features(image: Image.Image | bytes) -> ImageFeatures:
    """Return five [0,1] proxies. 'complexity' is local edge magnitude, not scene motion."""
    if isinstance(image, bytes):
        image = Image.open(BytesIO(image))
    image = image.convert('RGB')
    image.thumbnail((512, 512))
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sat = np.asarray(image.convert('HSV'), dtype=np.float32)[..., 1] / 255.0
    diff_h = np.abs(np.diff(y, axis=1)).mean() if y.shape[1] > 1 else 0.0
    diff_v = np.abs(np.diff(y, axis=0)).mean() if y.shape[0] > 1 else 0.0
    # Approximate scaling is a project hypothesis; adjust using labeled data.
    return ImageFeatures(
        brightness=_clip01(y.mean()),
        saturation=_clip01(sat.mean()),
        contrast=_clip01(y.std() / 0.35),
        complexity=_clip01((diff_h + diff_v) / 0.28),
        warmth=_clip01(0.5 + float((r - b).mean()) * 0.9),
    )

def map_music(features: ImageFeatures, energy_override: Optional[float]=None,
              weights: tuple[float,float,float]=(0.40, 0.35, 0.25)) -> MusicPlan:
    """Transparent deterministic mapping: complexity, saturation, contrast -> energy."""
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('weights must be nonnegative and sum to a positive value')
    w /= w.sum()
    contributions = {
        'complexity': float(w[0] * features.complexity),
        'saturation': float(w[1] * features.saturation),
        'contrast': float(w[2] * features.contrast),
    }
    raw = sum(contributions.values())
    energy = _clip01(raw if energy_override is None else energy_override)
    valence = _clip01(0.45 * features.brightness + 0.35 * features.warmth + 0.20 * features.saturation)
    bpm = round(55 + 95 * energy)
    if energy < 0.33:
        genre, dynamics = 'ambient / minimalist', 'soft, slow development'
        instrument = 'warm piano, airy pads' if features.warmth > 0.5 else 'felt piano, soft strings'
    elif energy < 0.67:
        genre, dynamics = 'acoustic / cinematic', 'gentle pulse, moderate intensity'
        instrument = 'acoustic guitar, strings' if features.warmth > 0.5 else 'piano, light percussion'
    else:
        genre, dynamics = 'cinematic / energetic', 'rhythmic, lively accents'
        instrument = 'bright percussion, plucked strings' if features.warmth > 0.5 else 'synths, drums'
    return MusicPlan(energy=energy, valence=valence, bpm=bpm, genre=genre,
                     instrument=instrument, dynamics=dynamics, explanation={
                         'weight_complexity': round(float(w[0]), 3),
                         'weight_saturation': round(float(w[1]), 3),
                         'weight_contrast': round(float(w[2]), 3),
                         'weighted_complexity': round(contributions['complexity'], 4),
                         'weighted_saturation': round(contributions['saturation'], 4),
                         'weighted_contrast': round(contributions['contrast'], 4),
                         'computed_energy_before_override': round(raw, 4),
                         'energy_overridden': energy_override is not None,
                     })

def build_music_prompt(plan: MusicPlan, scene_description: str='') -> str:
    scene = scene_description.strip().replace('\n', ' ')[:500]
    return (
        'Create an original instrumental music clip. No vocals, no lyrics, '
        'no imitation of copyrighted recordings or named artists. '
        f'Target tempo approximately {plan.bpm} BPM. '
        f'Energy {plan.energy:.2f}/1, emotional brightness {plan.valence:.2f}/1. '
        f'Style: {plan.genre}. Instruments: {plan.instrument}. '
        f'Dynamics: {plan.dynamics}. '
        'Express the visual atmosphere with musical texture, not literal sounds. '
        + (f'Image scene notes: {scene}.' if scene else '')
    )

def plan_record(filename: str, features: ImageFeatures, plan: MusicPlan) -> dict:
    base={'filename':filename, **asdict(features)}
    for k,v in asdict(plan).items():
        if k != 'explanation': base[k] = v
    for k,v in plan.explanation.items(): base[k] = v
    return base


# Two explicit experiment profiles; neither is validated as "better" without human labels.
WEIGHT_PROFILES = {
    "baseline": (0.40, 0.35, 0.25),
    "complexity_experiment": (0.50, 0.20, 0.30),
    "contrast_experiment": (0.35, 0.25, 0.40),
}

def map_music_profile(features: ImageFeatures, profile: str = "baseline",
                      energy_override: Optional[float] = None) -> MusicPlan:
    """Use an explicitly selected experiment profile; baseline is unchanged."""
    if profile not in WEIGHT_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose {list(WEIGHT_PROFILES)}")
    return map_music(features, energy_override=energy_override,
                     weights=WEIGHT_PROFILES[profile])


# ============================================================================
# PMCO final-stage EXPERIMENT: scene-aware music mapping.
#
# The baseline functions above remain unchanged. Results of a 10-image human
# survey did NOT establish a better set of energy/valence feature weights.
# Therefore, experimental options below default to baseline numerical weights.
# Scene labels from Wikimedia searches are candidate labels, not verified AI
# image classifications. This genre heuristic has NOT been validated by humans.
# ============================================================================


def _validated_weights(values: tuple[float, float, float], name: str) -> np.ndarray:
    w = np.asarray(values, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"{name} must contain three finite, nonnegative values with positive sum")
    return w / w.sum()


def _scene_genre_candidate(scene_type: str, energy: float, valence: float):
    """Return (genre, instrument, dynamics) for a *hypothesis* based on scene.

    Scene labels are candidate categories from metadata; inspect the photos to
    confirm them. The thresholds and music descriptions are design choices.
    """
    scene = (scene_type or "").strip().lower()
    if scene == "city":
        if energy >= 0.55:
            return ("urban electronic / cinematic", "synth pulse, electric piano",
                    "driving urban rhythm, crisp accents")
        if valence < 0.42:
            return ("urban ambient / downtempo", "soft synths, muted piano",
                    "restrained beat, atmospheric layers")
        return ("chill electronic / cinematic", "electric piano, gentle synths",
                "moderate pulse, spacious textures")
    if scene == "sports":
        if energy >= 0.55:
            return ("energetic / percussive", "drums, bass, plucked synths",
                    "rhythmic drive with distinct accents")
        return ("rhythmic / cinematic", "light drums, plucked strings",
                "steady rhythmic pulse, controlled intensity")
    if scene == "festival":
        if valence < 0.42:
            return ("cinematic / atmospheric", "hand percussion, piano",
                    "layered rhythmic atmosphere")
        if energy >= 0.48:
            return ("festive / upbeat", "bright percussion, acoustic guitar",
                    "playful rhythmic accents")
        return ("acoustic / celebratory", "guitar, soft percussion",
                "light buoyant rhythm")
    if scene in {"nature", "landscape"}:
        if energy < 0.40:
            return ("ambient / nature cinematic", "felt piano, airy pads",
                    "slow evolving textures")
        return ("acoustic / nature cinematic", "piano, strings",
                "gentle melodic motion")
    return None


def map_music_final(
    features: ImageFeatures,
    scene_type: Optional[str] = None,
    energy_weights: tuple[float, float, float] = (0.40, 0.35, 0.25),
    valence_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
    valence_spread: float = 1.0,
    genre_strategy: str = "baseline",
) -> MusicPlan:
    """Construct a candidate scene-aware music plan without altering the baseline.

    - Default numeric feature weights are identical to PMCO v2.
    - valence_spread=1.0 preserves v2 valence. Values >1 only widen its
      distribution around 0.5; they are NOT proof of improved perceptual fit.
    - DEFAULT genre_strategy='baseline' preserves v2 energy-based genre rules.
    - genre_strategy='scene_experiment' selects experimental genre descriptions
      for known scene labels; unknown scenes fall back to the baseline.
    """
    _validated_weights(energy_weights, "energy_weights")
    vw = _validated_weights(valence_weights, "valence_weights")
    if not np.isfinite(valence_spread) or valence_spread <= 0:
        raise ValueError("valence_spread must be a finite positive number")
    if genre_strategy not in {"baseline", "scene_experiment"}:
        raise ValueError("genre_strategy must be 'baseline' or 'scene_experiment'")

    baseline = map_music(features, weights=energy_weights)
    raw_valence = float(
        vw[0] * features.brightness +
        vw[1] * features.warmth +
        vw[2] * features.saturation
    )
    new_valence = _clip01(0.5 + valence_spread * (raw_valence - 0.5))

    scene_mapping = None
    if genre_strategy == "scene_experiment" and scene_type:
        scene_mapping = _scene_genre_candidate(scene_type, baseline.energy, new_valence)

    explanation = dict(baseline.explanation)
    explanation.update({
        "baseline_valence": round(baseline.valence, 4),
        "valence_spread_experiment": float(valence_spread),
        "valence_weight_brightness": round(float(vw[0]), 3),
        "valence_weight_warmth": round(float(vw[1]), 3),
        "valence_weight_saturation": round(float(vw[2]), 3),
        "scene_type_candidate": scene_type or "unknown",
        "genre_strategy": genre_strategy,
        "scene_mapping_applied": bool(scene_mapping),
        "human_validated_improvement": False,
    })
    if scene_mapping is None:
        return MusicPlan(
            energy=baseline.energy,
            valence=new_valence,
            bpm=baseline.bpm,
            genre=baseline.genre,
            instrument=baseline.instrument,
            dynamics=baseline.dynamics,
            explanation=explanation,
        )

    genre, instrument, dynamics = scene_mapping
    return MusicPlan(
        energy=baseline.energy,
        valence=new_valence,
        bpm=baseline.bpm,
        genre=genre,
        instrument=instrument,
        dynamics=dynamics,
        explanation=explanation,
    )


if __name__ == "__main__":
    # Local smoke test: no API keys, network calls or image downloads required.
    example = ImageFeatures(
        brightness=0.43, saturation=0.06, contrast=0.79,
        complexity=0.41, warmth=0.51,
    )
    old = map_music(example)
    new = map_music_final(example, scene_type="sports", genre_strategy="scene_experiment")
    print("PMCO baseline  :", old.genre, "| Energy:", round(old.energy, 3),
          "| Valence:", round(old.valence, 3), "| BPM:", old.bpm)
    print("PMCO experiment:", new.genre, "| Energy:", round(new.energy, 3),
          "| Valence:", round(new.valence, 3), "| BPM:", new.bpm)
    print("Note: scene-based genre selection is an unvalidated experimental rule.")
