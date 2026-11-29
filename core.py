"""core.py - مدل کوله‌پشتی چندبعدی 0/1 با وابستگی و انحصار متقابل.

حل دقیق: ILP با scipy.optimize.milp (HiGHS)
حل حریصانه: مرتب‌سازی بر اساس Value / Cost
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

RESOURCES = ["gpu", "ram", "energy"]
RES_LABELS = {
    "gpu": "GPU (ساعت)",
    "ram": "RAM (GB)",
    "energy": "انرژی (kWh)",
}


def default_jobs() -> pd.DataFrame:
    """داده‌های نمونه؛ در این سناریو روش حریصانه می‌تواند زیربهینه باشد."""
    rows = [
        ("DataPrep", 6, 15, 25, 12, "", ""),
        ("FeatureStore", 8, 15, 20, 12, "DataPrep", ""),
        ("ResNet-Train", 60, 35, 35, 30, "DataPrep", "ViT-Train"),
        ("ViT-Train", 75, 50, 55, 45, "DataPrep", "ResNet-Train"),
        ("FineTune-LLM", 130, 55, 45, 40, "FeatureStore", ""),
        ("Churn-Model", 35, 20, 15, 15, "FeatureStore", ""),
        ("A/B-Testing", 22, 15, 10, 10, "", ""),
        ("Recsys-Retrain", 50, 30, 30, 25, "DataPrep", ""),
        ("Anomaly-Detector", 18, 14, 12, 8, "", ""),
        ("Embedding-Service", 26, 18, 24, 14, "FeatureStore", ""),
        ("Monitoring", 12, 6, 8, 5, "", ""),
        ("Report-Generator", 9, 5, 10, 4, "", ""),
    ]
    return pd.DataFrame(
        rows,
        columns=["name", "value", *RESOURCES, "requires", "excludes"],
    )


def default_capacities() -> dict[str, float]:
    return {"gpu": 120.0, "ram": 130.0, "energy": 100.0}


def _parse_list(value) -> list[str]:
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def clean_jobs(df: pd.DataFrame) -> pd.DataFrame:
    """پاک‌سازی و اعتبارسنجی داده‌های وظایف."""
    required_columns = {"name", "value", *RESOURCES, "requires", "excludes"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError("ستون‌های لازم وجود ندارند: " + ", ".join(sorted(missing)))

    df = df.copy()
    df["name"] = df["name"].fillna("").astype(str).str.strip()
    df = df[df["name"] != ""].reset_index(drop=True)

    if df["name"].duplicated().any():
        duplicates = df.loc[df["name"].duplicated(keep=False), "name"].unique()
        raise ValueError("نام وظیفه‌ها باید یکتا باشند: " + ", ".join(duplicates))

    for column in ["value", *RESOURCES]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        values = df[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"ستون «{column}» باید فقط شامل عددهای معتبر باشد.")
        if (values < 0).any():
            raise ValueError(f"مقدارهای ستون «{column}» نمی‌توانند منفی باشند.")

    for column in ["requires", "excludes"]:
        df[column] = df[column].fillna("").astype(str).str.strip()

    # نام‌های مرجع باید موجود باشند؛ اشاره به خود وظیفه نیز خطاست.
    known_names = set(df["name"])
    for _, row in df.iterrows():
        for column, relation_label in [("requires", "وابستگی"), ("excludes", "انحصار متقابل")]:
            for referenced_name in _parse_list(row[column]):
                if referenced_name not in known_names:
                    raise ValueError(
                        f"وظیفه «{row['name']}» در ستون «{relation_label}» "
                        f"به نام ناموجود «{referenced_name}» اشاره می‌کند."
                    )
                if referenced_name == row["name"]:
                    raise ValueError(
                        f"وظیفه «{row['name']}» نمی‌تواند در ستون «{relation_label}» به خودش اشاره کند."
                    )
    return df


def validate_capacities(caps: dict) -> dict[str, float]:
    """بررسی کامل بودن، معتبر بودن و نامنفی بودن ظرفیت منابع."""
    normalized = {}
    for resource in RESOURCES:
        if resource not in caps:
            raise ValueError(f"ظرفیت منبع «{resource}» مشخص نشده است.")
        try:
            value = float(caps[resource])
        except (TypeError, ValueError):
            raise ValueError(f"ظرفیت منبع «{resource}» باید عددی باشد.") from None
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"ظرفیت منبع «{resource}» باید عددی متناهی و نامنفی باشد.")
        normalized[resource] = value
    return normalized


def build_relations(df: pd.DataFrame):
    """خروجی: فهرست (child, parent) و جفت‌های ناسازگار (a, b)."""
    idx = {name: i for i, name in enumerate(df["name"])}
    deps = []
    excl = set()

    for i, row in df.reset_index(drop=True).iterrows():
        for parent_name in _parse_list(row["requires"]):
            if parent_name not in idx:
                raise ValueError(
                    f"وابستگی ناموجود «{parent_name}» برای وظیفه «{row['name']}»."
                )
            parent = idx[parent_name]
            if parent == i:
                raise ValueError(f"وظیفه «{row['name']}» نمی‌تواند پیش‌نیاز خودش باشد.")
            deps.append((i, parent))

        for other_name in _parse_list(row["excludes"]):
            if other_name not in idx:
                raise ValueError(
                    f"وظیفه ناسازگار «{other_name}» برای «{row['name']}» وجود ندارد."
                )
            other = idx[other_name]
            if other == i:
                raise ValueError(f"وظیفه «{row['name']}» نمی‌تواند با خودش ناسازگار باشد.")
            excl.add(tuple(sorted((i, other))))

    # حذف تکرار وابستگی‌های تکرارشده
    deps = list(dict.fromkeys(deps))
    return deps, sorted(excl)


def phases(df: pd.DataFrame, deps) -> list[int]:
    """عمق هر وظیفه در گراف وابستگی؛ در صورت وجود حلقه خطا می‌دهد."""
    n = len(df)
    parents = {i: [] for i in range(n)}
    for child, parent in deps:
        parents[child].append(parent)

    memo: dict[int, int] = {}

    def depth(i, stack):
        if i in memo:
            return memo[i]
        if i in stack:
            raise ValueError("وابستگی‌ها حلقه دارند (Cycle).")
        current_depth = 0
        for parent in parents[i]:
            current_depth = max(current_depth, depth(parent, stack | {i}) + 1)
        memo[i] = current_depth
        return current_depth

    return [depth(i, frozenset()) for i in range(n)]


def _prepare_model(df: pd.DataFrame, caps: dict):
    """اعتبارسنجی مشترک برای حل‌کننده‌ها."""
    jobs = clean_jobs(df)
    capacities = validate_capacities(caps)
    deps, excl = build_relations(jobs)
    phases(jobs, deps)  # رد کردن گراف‌های دارای حلقه
    return jobs, capacities, deps, excl


def solve_ilp(df: pd.DataFrame, caps: dict):
    """حل دقیق: بیشینه‌سازی ارزش با محدودیت ظرفیت، وابستگی و انحصار."""
    jobs, capacities, deps, excl = _prepare_model(df, caps)
    n = len(jobs)
    if n == 0:
        return np.zeros(0, dtype=bool), 0.0

    values = jobs["value"].to_numpy(dtype=float)
    rows, upper_bounds = [], []

    for resource in RESOURCES:
        rows.append(jobs[resource].to_numpy(dtype=float))
        upper_bounds.append(capacities[resource])

    for child, parent in deps:
        row = np.zeros(n)
        row[child], row[parent] = 1.0, -1.0
        rows.append(row)
        upper_bounds.append(0.0)

    for first, second in excl:
        row = np.zeros(n)
        row[first], row[second] = 1.0, 1.0
        rows.append(row)
        upper_bounds.append(1.0)

    result = milp(
        c=-values,
        constraints=LinearConstraint(
            np.vstack(rows),
            -np.inf,
            np.asarray(upper_bounds, dtype=float),
        ),
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        options={"disp": False},
    )

    # status == 0 یعنی حل با موفقیت و بهینگی پایان یافته است.
    if not result.success or result.status != 0 or result.x is None:
        message = getattr(result, "message", "وضعیت حل‌کننده مشخص نیست.")
        raise RuntimeError(f"حل‌کننده نتوانست جواب بهینه را تأیید کند: {message}")

    selected = np.rint(result.x).astype(bool)
    return selected, float(values[selected].sum())


def solve_greedy(df: pd.DataFrame, caps: dict):
    """حل حریصانه با نسبت ارزش به هزینه‌ی نرمال‌شده‌ی منابع."""
    jobs, capacities, deps, excl = _prepare_model(df, caps)
    n = len(jobs)
    if n == 0:
        return np.zeros(0, dtype=bool), 0.0, np.zeros(0)

    parents = {i: [] for i in range(n)}
    for child, parent in deps:
        parents[child].append(parent)

    conflicts = {i: set() for i in range(n)}
    for first, second in excl:
        conflicts[first].add(second)
        conflicts[second].add(first)

    # ظرفیت صفر نباید باعث تقسیم بر صفر شود؛ منبع با ظرفیت صفر سهم هزینه‌ی
    # مثبت/قابل‌مصرف ندارد، اما هر مصرف مثبت بعداً به‌وسیله‌ی قید ظرفیت رد می‌شود.
    normalized_cost = np.zeros(n, dtype=float)
    for resource in RESOURCES:
        capacity = capacities[resource]
        usage = jobs[resource].to_numpy(dtype=float)
        if capacity > 0:
            normalized_cost += usage / capacity
        else:
            normalized_cost += np.where(usage > 0, np.inf, 0.0)

    ratio = np.divide(
        jobs["value"].to_numpy(dtype=float),
        normalized_cost,
        out=np.where(jobs["value"].to_numpy(dtype=float) > 0, np.inf, 0.0),
        where=normalized_cost > 0,
    )
    order = list(np.argsort(-ratio, kind="stable"))

    selected = np.zeros(n, dtype=bool)
    used = {resource: 0.0 for resource in RESOURCES}

    # چند گذر باعث می‌شود اگر پیش‌نیاز بعداً انتخاب شد، فرزند دوباره بررسی شود.
    changed = True
    while changed:
        changed = False
        for i in order:
            if selected[i] or any(not selected[parent] for parent in parents[i]):
                continue
            if any(selected[other] for other in conflicts[i]):
                continue
            if any(
                used[resource] + float(jobs[resource].iloc[i])
                > capacities[resource] + 1e-9
                for resource in RESOURCES
            ):
                continue

            selected[i] = True
            for resource in RESOURCES:
                used[resource] += float(jobs[resource].iloc[i])
            changed = True

    total_value = float(jobs["value"].to_numpy(dtype=float)[selected].sum())
    return selected, total_value, ratio


def utilization(df: pd.DataFrame, x: np.ndarray, caps: dict) -> dict:
    capacities = validate_capacities(caps)
    return {
        resource: (
            float(df[resource].to_numpy(dtype=float)[x].sum()) / capacities[resource]
            if capacities[resource] > 0
            else 0.0
        )
        for resource in RESOURCES
    }


def bottleneck_table(df: pd.DataFrame, caps: dict, bump: float = 0.10) -> pd.DataFrame:
    """حساسیت: افزایش نسبی ظرفیت هر منبع و تغییر ارزش بهینه."""
    capacities = validate_capacities(caps)
    if not np.isfinite(bump) or bump < 0:
        raise ValueError("میزان افزایش ظرفیت (bump) باید عددی متناهی و نامنفی باشد.")

    _, base_value = solve_ilp(df, capacities)
    output = []
    for resource in RESOURCES:
        adjusted = dict(capacities)
        adjusted[resource] = capacities[resource] * (1.0 + bump)
        _, new_value = solve_ilp(df, adjusted)
        output.append({
            "منبع": RES_LABELS[resource],
            "key": resource,
            "افزایش ارزش": new_value - base_value,
        })
    return pd.DataFrame(output).sort_values(
        "افزایش ارزش", ascending=False, ignore_index=True
    )


def roadmap(df: pd.DataFrame, x: np.ndarray) -> pd.DataFrame:
    """ساخت نقشه‌ی راه مرحله‌ای برای وظایف انتخاب‌شده."""
    jobs = clean_jobs(df)
    selected = np.asarray(x, dtype=bool)
    if selected.size != len(jobs):
        raise ValueError("طول بردار انتخاب با تعداد وظایف برابر نیست.")

    deps, _ = build_relations(jobs)
    phase_numbers = phases(jobs, deps)
    result = jobs.loc[selected].copy()
    result["مرحله"] = [phase_numbers[i] + 1 for i in result.index]
    return result.sort_values(["مرحله", "value"], ascending=[True, False])[
        ["مرحله", "name", "value", *RESOURCES, "requires"]
    ].reset_index(drop=True)


if __name__ == "__main__":
    jobs = clean_jobs(default_jobs())
    capacities = default_capacities()
    ilp_selection, ilp_value = solve_ilp(jobs, capacities)
    greedy_selection, greedy_value, _ = solve_greedy(jobs, capacities)

    print("ILP   :", ilp_value, list(jobs.loc[ilp_selection, "name"]))
    print("Greedy:", greedy_value, list(jobs.loc[greedy_selection, "name"]))
    print(bottleneck_table(jobs, capacities).to_string(index=False))
