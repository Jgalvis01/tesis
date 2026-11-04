"""El N de val y el soporte por clase del reporte de cribado salen de las etiquetas, no de constantes."""

import numpy as np

from scripts.report_main_v2_screen import CLASS_ORDER, per_class_header, val_support


def test_val_support_from_labels():
    y = np.repeat(np.arange(7), [47, 74, 157, 16, 159, 958, 20])
    n, sup = val_support(y)
    assert n == 1431
    assert list(sup) == list(CLASS_ORDER)
    assert list(sup.values()) == [47, 74, 157, 16, 159, 958, 20]


def test_val_support_keeps_empty_classes():
    n, sup = val_support(np.array([0, 0, 5]))
    assert n == 3 and sup["vasc"] == 0 and sup["akiec"] == 2


def test_per_class_header_uses_support():
    _, sup = val_support(np.repeat(np.arange(7), [47, 74, 157, 16, 159, 958, 20]))
    h = per_class_header(sup)
    assert "`akiec` (n=47)" in h and "`nv` (n=958)" in h and "`vasc` (n=20)" in h
    assert h.endswith("| **Macro-F1** | **Weighted-F1** |")
