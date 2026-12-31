SOURCE = (
    'https://www.kaggle.com/datasets/nafeesalmahadi/oct2026-retinal-oct2017-balanced-701515-split'
)

SIGMAS = (0.0, 0.1, 0.2, 0.3, 0.4)
TRIAL_SEEDS = (101, 102, 103, 104, 105)

# One clean control
CONDITIONS = ((0.0, 0),) + tuple((s, t) for s in SIGMAS[1:] for t in TRIAL_SEEDS)
