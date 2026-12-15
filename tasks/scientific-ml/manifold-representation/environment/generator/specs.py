"""The nine suites: what each one varies in the geometry, the support, the noise, the prevalence,
the coherence and the scale of its data.

A suite is one setting of the generator in zoo.py. A set is one draw of all nine: make_suites.py
adds its seed, a long random integer, to every suite's base seed here and draws the suite's
number of objects around n_factors, so two sets share the settings and nothing else (not the
objects, not how many there are, not their frames, not the rows). The base seeds only keep the
nine suites of a set apart.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    seed: int
    ambient_dim: int
    n_factors: int
    support_mean: float
    support_max: int
    n_train: int
    n_match: int
    n_score: int
    curved_fraction: float
    noise_std: float = 0.0
    correlation: float = 0.0
    coherence: float = 0.0
    zipf_exponent: float = 0.0
    test_zipf_exponent: float | None = None
    amplitude_sigma: float = 0.0
    signed_amplitude: bool = False
    test_support_mean: float | None = None
    test_support_max: int | None = None
    null_fraction: float = 0.04
    anchor_fraction: float = 0.14
    counterfactual_fraction: float = 0.18
    min_active_norm: float = 0.25
    lift_extra_dims: int = 1
    zoo_profile: str = "core"
    empirical_families: tuple[int, ...] = ()
    # The cap on learned objects that a program is handed in config.json. It is the same in every
    # suite and above every suite's number of objects, so it says nothing about which suite a
    # program is on or how many objects there are to find.
    max_features: int = 48


_BASE = SuiteSpec(
    name="core_balanced",
    seed=9_531_101,
    ambient_dim=36,
    n_factors=12,
    support_mean=3.0,
    support_max=6,
    n_train=1_900,
    n_match=420,
    n_score=720,
    curved_fraction=0.67,
    noise_std=0.01,
)


SUITES: dict[str, SuiteSpec] = {
    _BASE.name: _BASE,
    # Four of the objects are clouds of real network activations (the coordinate bank), not
    # analytic shapes. Which four families is a set's own choice (make_suites.py), and the ones
    # here only say how many.
    "neural_hybrid": replace(
        _BASE,
        name="neural_hybrid",
        seed=9_532_101,
        ambient_dim=48,
        n_factors=16,
        support_mean=3.8,
        support_max=7,
        n_train=2_300,
        n_match=480,
        n_score=820,
        curved_fraction=0.75,
        noise_std=0.02,
        empirical_families=(2, 3, 6, 7),
        lift_extra_dims=2,
    ),
    # More kinds of shape, most of them curved.
    "extended_topologies": replace(
        _BASE,
        name="extended_topologies",
        seed=9_532_551,
        ambient_dim=64,
        n_factors=24,
        support_mean=4.2,
        support_max=8,
        n_train=2_900,
        n_match=620,
        n_score=980,
        curved_fraction=0.88,
        noise_std=0.025,
        amplitude_sigma=0.20,
        zoo_profile="extended",
        lift_extra_dims=2,
    ),
    # Objects that tend to appear together, so co-occurrence does not separate them.
    "correlated_supports": replace(
        _BASE,
        name="correlated_supports",
        seed=9_533_101,
        ambient_dim=48,
        n_factors=16,
        support_mean=3.7,
        support_max=7,
        n_train=2_500,
        n_match=520,
        n_score=880,
        curved_fraction=0.65,
        correlation=0.78,
        anchor_fraction=0.20,
        noise_std=0.02,
    ),
    # Objects whose subspaces overlap, so a direction does not name one object.
    "coherent_subspaces": replace(
        _BASE,
        name="coherent_subspaces",
        seed=9_534_101,
        ambient_dim=44,
        n_factors=15,
        support_mean=3.2,
        support_max=6,
        n_train=2_500,
        n_match=520,
        n_score=880,
        curved_fraction=0.70,
        coherence=0.58,
        anchor_fraction=0.18,
        noise_std=0.025,
    ),
    # Training rows see a steeply skewed prevalence, so some objects are rare there, and
    # evaluation rows see a nearly uniform one.
    "long_tail": replace(
        _BASE,
        name="long_tail",
        seed=9_535_101,
        ambient_dim=48,
        n_factors=20,
        support_mean=4.0,
        support_max=7,
        n_train=2_700,
        n_match=570,
        n_score=920,
        curved_fraction=0.70,
        zipf_exponent=1.25,
        test_zipf_exponent=0.35,
        noise_std=0.025,
    ),
    # Heavy noise, and amplitudes that vary widely and change sign.
    "noisy_amplitudes": replace(
        _BASE,
        name="noisy_amplitudes",
        seed=9_536_101,
        ambient_dim=56,
        n_factors=18,
        support_mean=3.8,
        support_max=7,
        n_train=2_800,
        n_match=570,
        n_score=920,
        curved_fraction=0.72,
        noise_std=0.11,
        amplitude_sigma=0.55,
        signed_amplitude=True,
    ),
    # Evaluation rows hold about twice as many objects as training rows.
    "support_shift": replace(
        _BASE,
        name="support_shift",
        seed=9_537_101,
        ambient_dim=50,
        n_factors=18,
        support_mean=2.4,
        support_max=5,
        test_support_mean=4.8,
        test_support_max=8,
        n_train=2_700,
        n_match=570,
        n_score=920,
        curved_fraction=0.70,
        noise_std=0.035,
        amplitude_sigma=0.30,
    ),
    # The largest: the most dimensions, objects and rows.
    "scaled_mixture": replace(
        _BASE,
        name="scaled_mixture",
        seed=9_538_101,
        ambient_dim=72,
        n_factors=24,
        support_mean=4.8,
        support_max=9,
        n_train=3_500,
        n_match=680,
        n_score=1_020,
        curved_fraction=0.72,
        noise_std=0.04,
        amplitude_sigma=0.25,
        lift_extra_dims=2,
    ),
}
