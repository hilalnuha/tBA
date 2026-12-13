"""Examples from the WSEAS paper."""
from tba import tba, tba_labels, t_from_cost

ts = [1, 0.5, 0, -0.5]

# Binary 90:10
cm = [[86, 4], [4, 6]]
print("Binary 90:10      ", [round(tba(cm, t), 4) for t in ts])

# Majority predictor
cm = [[90, 0], [10, 0]]
print("Majority predictor", [round(tba(cm, t), 4) for t in ts])

# Three classes 70:20:10
cm = [[64, 4, 2], [3, 14, 3], [3, 3, 4]]
print("3-class 70:20:10  ", [round(tba(cm, t), 4) for t in ts])

# Class 3 absent from the test set: use dataset prevalence and smoothing a=1
y_true = [0] * 7 + [1] * 5
y_pred = [0] * 6 + [1] + [1] * 4 + [0]
print("Absent class, BA  ", round(tba_labels(y_true, y_pred, t=0, p=[0.55, 0.35, 0.10],
                                           a=1, labels=[0, 1, 2]), 4))

# Rare class counts 4x the majority (70% vs 10%)
print("t for cost ratio 4", round(t_from_cost(4, 0.10, 0.70), 4))
