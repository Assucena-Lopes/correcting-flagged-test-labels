import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import OUTPUTS, ROOT

KEY = ["table", "row", "column", "printed"]


def decimals(text):
    return len(text.split(".")[1]) if "." in text else 0


def computed_value(tables, table, row, column):
    t = tables[(tables.table == table) & (tables.row == row)].set_index("column").value
    if ":" in column:
        op, configs = column.split(":")
        values = t if configs == "all" else t.reindex(configs.split(","))
        return values.min() if op == "min" else values.max()
    return t.get(column, float("nan"))


def main():
    expected = pd.read_csv(ROOT / "paper_values.csv", dtype=str)
    known = pd.read_csv(ROOT / "known_differences.csv", dtype=str)
    files = sorted(f for f in (OUTPUTS / "tables").glob("*.csv") if f.name != "all_tables.csv") if (OUTPUTS / "tables").exists() else []
    tables = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame(columns=["table", "row", "column", "value"])
    rows = []
    for _, e in expected.iterrows():
        if not (tables.table == e.table).any():
            rows.append(dict(e, computed=float("nan"), status="not run"))
            continue
        value = computed_value(tables, e.table, e.row, e.column)
        if pd.isna(value):
            rows.append(dict(e, computed=value, status="not run"))
            continue
        ok = abs(value - float(e.printed)) <= 0.5 * 10 ** -decimals(e.printed) + 1e-9
        is_known = ((known.table == e.table) & (known.row == e.row) & (known.column == e.column) & (known.printed == e.printed)).any()
        rows.append(dict(e, computed=value, status="reproduced" if ok else "known difference" if is_known else "difference"))
    report = pd.DataFrame(rows)
    report.to_csv(OUTPUTS / "check_against_paper.csv", index=False)
    run = report[report.status != "not run"]
    print(run.groupby("table").status.value_counts().unstack(fill_value=0).to_string())
    for status in ("known difference", "difference"):
        part = report[report.status == status]
        if len(part):
            print(f"\n{status}s:")
            print(part[KEY + ["computed"]].to_string(index=False))
    counts = report.status.value_counts()
    print(f"\n{len(run)} of {len(report)} printed values checked in this run: {counts.get('reproduced', 0)} reproduced, "
          f"{counts.get('known difference', 0)} known differences (see README), {counts.get('difference', 0)} unexpected differences; "
          f"{counts.get('not run', 0)} not checked because their scripts were not run")
    sys.exit(1 if counts.get("difference", 0) else 0)


if __name__ == "__main__":
    main()
