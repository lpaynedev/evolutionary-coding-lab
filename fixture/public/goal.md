# Build a synthetic sensor anomaly detector

Implement `detect(reference, cases)` in `detector.py` using Python 3.10+ and
the standard library. Inputs are lists of rows. Each row has three finite
numeric measurements: temperature, power, and vibration. The reference rows
are known-normal observations for the current batch. Cases can include
unusually high or low measurements and combinations that are unusual together
even when no single measurement looks extreme. Batches can have different
centers. Do not use network access or persist state between calls.

Return a plain list with exactly one built-in Python bool per case, in input
order. `True` means anomaly; `False` means normal. Do not change the input.
A case's batch-derived scale and relationships may matter more than its
absolute values. See `visible.json` for labeled cases you may use in development.

Ranking metric: balanced accuracy, the arithmetic mean of recall on anomalous
cases and recall on normal cases. The grader also reports the numbers of
correct and incorrect predictions in each class. Missing, extra, or non-boolean
predictions are invalid rather than eligible for partial credit.
