"""
Pruebas para B6: `cosine_warmup`
- época 0 = lr_start
- época warmup_epochs = lr_peak
- última época = lr_end
- estrictamente creciente en warmup y decreciente después.
"""

import numpy as np
from src.training.callbacks import make_cosine_warmup_schedule


def test_cosine_warmup_schedule_properties():
    lr_start = 1e-5
    lr_peak = 5e-5
    lr_end = 1e-6
    warmup_epochs = 2
    total_epochs = 40

    sched = make_cosine_warmup_schedule(
        lr_start=lr_start,
        lr_peak=lr_peak,
        lr_end=lr_end,
        warmup_epochs=warmup_epochs,
        total_epochs=total_epochs,
    )

    lrs = [sched(e) for e in range(total_epochs)]

    assert np.isclose(lrs[0], lr_start, rtol=1e-6)
    assert np.isclose(lrs[warmup_epochs], lr_peak, rtol=1e-6)
    assert np.isclose(lrs[-1], lr_end, rtol=1e-6)

    # Creciente durante warmup (0 -> warmup_epochs)
    for e in range(warmup_epochs):
        assert lrs[e + 1] > lrs[e], f"No crece en warmup entre épocas {e} y {e+1}"

    # Decreciente después del pico (warmup_epochs -> total_epochs - 1)
    for e in range(warmup_epochs, total_epochs - 1):
        assert lrs[e + 1] < lrs[e], f"No decrece tras warmup entre épocas {e} y {e+1}"

