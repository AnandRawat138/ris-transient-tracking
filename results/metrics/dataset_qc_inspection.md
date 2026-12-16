# Manual inspection of QC flags (dataset openems_v1)

The automatic spectral-spike detector (robust z > 50 of |dGamma/df|) flagged 2 states:
88238743fb46 (P=10 mm, C=2.072 pF, R=1 ohm) and cfbb1813a16e (P=10 mm, C=1.718 pF, R=1 ohm).
Inspection: the large derivative extends smoothly over many neighbouring frequency points
(|dGamma| per step ~0.10-0.11 on both sides of the maximum) at the resonance (4.7-4.8 GHz),
i.e. a physically sharp, low-loss (R = 1 ohm) resonance, not a numerical spike.
Decision: both states retained unchanged. (Inspected 2026-12-14.)
