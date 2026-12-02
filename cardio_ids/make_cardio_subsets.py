"""Rebuild the two cardiovascular subsets from the original Kaggle file.

The Kaggle "Cardiovascular Disease dataset" (sulianova) has an Unknown licence,
so the subsets themselves are not published. This script recreates them
exactly from your own copy of cardio_train.csv and the published id lists.

Usage:
    python make_cardio_subsets.py path/to/cardio_train.csv OUTPUT_DIR

Writes OUTPUT_DIR/cardio_balanced_10k.csv and OUTPUT_DIR/cardio_final_test_1500.csv.
The id lists (cardio_ids_working_10k.csv, cardio_ids_selection_1500.csv) are
read from the folder this script lives in. Standard library only.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Kaggle column -> subset column, in the subset's column order.
COLUMNS = [
    ("age", "Age"),
    ("gender", "Gender"),
    ("height", "Height"),
    ("weight", "Weight"),
    ("ap_hi", "Systolic_BP"),
    ("ap_lo", "Diastolic_BP"),
    ("cholesterol", "Cholesterol"),
    ("gluc", "Glucose"),
    ("smoke", "Smoking"),
    ("alco", "Alcohol_Intake"),
    ("active", "Physical_Activity"),
    ("cardio", "Heart_Disease"),
]


def weight_compact(s):
    """78.0 -> '78', 65.5 -> '65.5' (format used in cardio_balanced_10k.csv)."""
    f = float(s)
    return str(int(f)) if f.is_integer() else repr(f)


def weight_float(s):
    """78 -> '78.0', 65.5 -> '65.5' (format used in cardio_final_test_1500.csv)."""
    return repr(float(s))


def as_int(s):
    return str(int(s))


# (id list, output file, weight formatter, line terminator)
SUBSETS = [
    ("cardio_ids_working_10k.csv", "cardio_balanced_10k.csv", weight_compact, "\r\n"),
    ("cardio_ids_selection_1500.csv", "cardio_final_test_1500.csv", weight_float, "\n"),
]


def read_ids(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != ["id"]:
        raise SystemExit(f"{path}: expected a single 'id' column")
    return [int(r[0]) for r in rows[1:] if r]


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    kaggle_path, out_dir = sys.argv[1], sys.argv[2]

    with open(kaggle_path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        missing = {"id", *(k for k, _ in COLUMNS)} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{kaggle_path}: missing columns {sorted(missing)}")
        by_id = {int(r["id"]): r for r in reader}

    os.makedirs(out_dir, exist_ok=True)
    for id_file, out_name, fmt_weight, eol in SUBSETS:
        ids = read_ids(os.path.join(HERE, id_file))
        absent = [i for i in ids if i not in by_id]
        if absent:
            raise SystemExit(f"{id_file}: {len(absent)} ids not in {kaggle_path}, e.g. {absent[:5]}")
        lines = [",".join(new for _, new in COLUMNS)]
        for i in ids:
            r = by_id[i]
            lines.append(",".join(
                fmt_weight(r[old]) if old == "weight" else as_int(r[old])
                for old, _ in COLUMNS
            ))
        out_path = os.path.join(out_dir, out_name)
        with open(out_path, "w", newline="") as fh:
            fh.write(eol.join(lines) + eol)
        print(f"wrote {out_path} ({len(ids)} rows)")


if __name__ == "__main__":
    main()
