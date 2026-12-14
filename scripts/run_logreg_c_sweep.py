"""Check the README's explanation of LogReg's underconfidence: weaken the L2 penalty.

Logistic loss is a proper scoring rule, so an unpenalized fit should be close to
calibrated. If L2 regularization is what makes the default (C = 1) model
underconfident, raising C (a weaker penalty) should push probabilities toward
0/1 and lower raw ECE. Writes artifacts/logreg_c_sweep.json.
"""
from _common import parse_args

from spamguard.evaluate import expected_calibration_error
from spamguard.pipeline import fit_base, get_splits, load_config, save_json

args = parse_args(__doc__)
cfg = load_config(args.config)
splits = get_splits(cfg, args.smoke)
y = splits.test["label"].to_numpy()
n_bins = cfg["calibration"]["n_bins"]

rows = {}
for C in (1, 10, 100):
    cfg["model"]["C"] = C
    raw = fit_base(cfg, splits.train, "logreg").scores(splits.test["text"])
    rows[f"C={C}"] = {
        "raw_ece": round(expected_calibration_error(y, raw, n_bins), 4),
        "mean_p_spam_emails": round(float(raw[y == 1].mean()), 3),
        "mean_p_ham_emails": round(float(raw[y == 0].mean()), 3),
    }
save_json(rows, "logreg_c_sweep.json")
