# Tempered Balanced Accuracy (tBA)

tBA is a weighted mean of per-class recalls. The weights are the class prevalences raised to one exponent `t`:

```
tBA_t = sum_k w_k r_k,   w_k = p_k^t / sum_j p_j^t
```

- `t = 1` gives standard accuracy
- `t = 0` gives balanced accuracy
- `t < 0` weights rare classes above parity

## Usage

Only `numpy` is needed.

```python
from tba import tba, tba_labels, t_from_cost

tba([[86, 4], [4, 6]], t=0.5)              # from a confusion matrix -> 0.8667
tba_labels(y_true, y_pred, t=0)            # from label vectors (t=0 is BA)
tba_labels(y_true, y_pred, t=0, p=p, a=1)  # absent class: dataset prevalence p, smoothing a=1
t_from_cost(4, 0.10, 0.70)                 # rare class counts 4x the majority -> -0.7124
```

Run the examples from the paper:

```
python example.py
```

If the class distribution is unknown, use `t = 0`.

## Citation

If you use tBA, please cite:

```bibtex
@article{nuha2027tba,
  title   = {{tBA}: Tempered Balanced Accuracy},
  author  = {Nuha, Hilal H. and Sailellah, Hassan Rizky Putra and Izza, Yusril},
  journal = {WSEAS Transactions on Systems and Control},
  year    = {2027},
  note    = {Accepted, in press}
}

@article{nuha2026tempered,
  title   = {Tempered Balanced Accuracy ({tBA})},
  author  = {Nuha, Hilal H. and Sailellah, Hassan Rizky Putra},
  journal = {International Journal of Artificial Intelligence and Machine Learning},
  volume  = {6},
  number  = {3},
  pages   = {1433--1444},
  year    = {2026}
}
```

## License

MIT
