"""app.py - داشبورد تخصیص منابع ابری و نقشه راه وظایف هوش مصنوعی.

اجرا:
    streamlit run app.py
"""
import pandas as pd
import streamlit as st

from core import (
    RES_LABELS,
    RESOURCES,
    bottleneck_table,
    build_relations,
    clean_jobs,
    default_capacities,
    default_jobs,
    phases,
    roadmap,
    solve_greedy,
    solve_ilp,
    utilization,
)

st.set_page_config(page_title="Resource Allocation Dashboard", layout="wide")
st.title("داشبورد تخصیص منابع و نقشه راه وظایف هوش مصنوعی")
st.caption("کوله‌پشتی چندبعدی 0/1 با وابستگی و انحصار متقابل — ILP در برابر حریصانه")

# ورودی ظرفیت‌ها
default_caps = default_capacities()
st.sidebar.header("ظرفیت منابع ماه آینده")
caps = {
    resource: float(
        st.sidebar.number_input(
            RES_LABELS[resource],
            min_value=0.0,
            value=float(default_caps[resource]),
            step=5.0,
            key=f"capacity_{resource}",
        )
    )
    for resource in RESOURCES
}
st.sidebar.markdown("---")
st.sidebar.caption("نام وظایف در ستون‌های وابستگی و ناسازگاری با ویرگول جدا شوند.")

st.subheader("۱) وظایف")
jobs_in = st.data_editor(
    default_jobs(),
    num_rows="dynamic",
    key="jobs",
    column_config={
        "name": st.column_config.TextColumn("نام وظیفه", required=True),
        "value": st.column_config.NumberColumn("ارزش", min_value=0.0, required=True),
        **{
            resource: st.column_config.NumberColumn(
                RES_LABELS[resource], min_value=0.0, required=True
            )
            for resource in RESOURCES
        },
        "requires": st.column_config.TextColumn("نیازمند (وابستگی)"),
        "excludes": st.column_config.TextColumn("ناسازگار با"),
    },
)

try:
    jobs = clean_jobs(jobs_in)
    if jobs.empty:
        st.info("حداقل یک وظیفه وارد کنید.")
        st.stop()

    deps, excludes = build_relations(jobs)
    phases(jobs, deps)  # اعتبارسنجی حلقه‌های وابستگی
except ValueError as error:
    st.error(str(error))
    st.stop()

try:
    ilp_selection, ilp_value = solve_ilp(jobs, caps)
    greedy_selection, greedy_value, _ = solve_greedy(jobs, caps)
except (ValueError, RuntimeError) as error:
    st.error(f"امکان حل مسئله وجود ندارد: {error}")
    st.stop()

gap = (
    (ilp_value - greedy_value) / abs(ilp_value) * 100
    if abs(ilp_value) > 1e-12
    else 0.0
)

st.subheader("۲) مقایسه‌ی حل‌کننده‌ها")
metric1, metric2, metric3 = st.columns(3)
metric1.metric("ارزش بهینه (ILP)", f"{ilp_value:g}")
metric2.metric(
    "ارزش حریصانه",
    f"{greedy_value:g}",
    f"اختلاف با بهینه: {ilp_value - greedy_value:g}",
)
metric3.metric("شکاف نسبت به بهینه", f"{gap:.1f}%")

comparison = pd.DataFrame({
    "وظیفه": jobs["name"],
    "ارزش": jobs["value"],
    "ILP": ["انتخاب‌شده" if chosen else "" for chosen in ilp_selection],
    "Greedy": ["انتخاب‌شده" if chosen else "" for chosen in greedy_selection],
})
left, right = st.columns([3, 2])
left.dataframe(comparison, hide_index=True, use_container_width=True)

util = pd.DataFrame({
    "ILP": utilization(jobs, ilp_selection, caps),
    "Greedy": utilization(jobs, greedy_selection, caps),
}) * 100
util.index = [RES_LABELS[resource] for resource in util.index]
right.markdown("**درصد مصرف منابع**")
right.bar_chart(util)

# گلوگاه
st.subheader("۳) شناسایی گلوگاه")
try:
    bottlenecks = bottleneck_table(jobs, caps)
    top = bottlenecks.iloc[0]
    if top["افزایش ارزش"] > 1e-9:
        st.warning(
            f"گلوگاه اصلی در این آزمایش: **{top['منبع']}**؛ "
            f"افزایش ۱۰٪ ظرفیت آن، ارزش بهینه را {top['افزایش ارزش']:g} واحد بالا می‌برد."
        )
    else:
        st.info(
            "افزایش ۱۰٪ ظرفیت هیچ منبعی ارزش بهینه را افزایش نداده است؛ "
            "ممکن است محدودیت‌های وابستگی، ناسازگاری یا گسسته‌بودن مسئله تعیین‌کننده باشند."
        )
    st.dataframe(
        bottlenecks[["منبع", "افزایش ارزش"]],
        hide_index=True,
        use_container_width=True,
    )
except (ValueError, RuntimeError) as error:
    st.error(f"تحلیل گلوگاه انجام نشد: {error}")

# نقشه راه
st.subheader("۴) مسیر اجرایی وظایف انتخاب‌شده")
try:
    roadmap_df = roadmap(jobs, ilp_selection)
    if roadmap_df.empty:
        st.info("با این ظرفیت هیچ وظیفه‌ای قابل اجرا نیست.")
    else:
        st.dataframe(roadmap_df, hide_index=True, use_container_width=True)
except ValueError as error:
    st.error(f"ساخت نقشه‌ی راه انجام نشد: {error}")

# نمودار وابستگی و ناسازگاری
st.subheader("۵) نمودار وابستگی‌ها و ناسازگاری‌ها")
names = list(jobs["name"])
dot = [
    'digraph G { rankdir=LR; node [shape=box, style=filled, fontname="Helvetica"];'
]
for index, name in enumerate(names):
    color = "#9be7a8" if ilp_selection[index] else "#e6e6e6"
    # Escape double quote and backslash to avoid invalid DOT labels.
    safe_name = name.replace("\\", "\\\\").replace('"', '\\"')
    dot.append(
        f'"{safe_name}" [fillcolor="{color}", '
        f'label="{safe_name}\\nv={jobs["value"].iloc[index]:g}"];'
    )

for child, parent in deps:
    parent_name = names[parent].replace("\\", "\\\\").replace('"', '\\"')
    child_name = names[child].replace("\\", "\\\\").replace('"', '\\"')
    dot.append(f'"{parent_name}" -> "{child_name}";')

for first, second in excludes:
    first_name = names[first].replace("\\", "\\\\").replace('"', '\\"')
    second_name = names[second].replace("\\", "\\\\").replace('"', '\\"')
    dot.append(
        f'"{first_name}" -> "{second_name}" '
        '[dir=both, style=dashed, color=red, constraint=false];'
    )

dot.append("}")
st.graphviz_chart("\n".join(dot), use_container_width=True)
st.caption("سبز: انتخاب‌شده در حل بهینه • فلش: وابستگی • خط‌چین قرمز: ناسازگاری")

# تحلیل
with st.expander("۶) تحلیل تفاوت جواب حریصانه و جواب بهینه"):
    only_ilp = [
        name for name, exact, greedy in zip(names, ilp_selection, greedy_selection)
        if exact and not greedy
    ]
    only_greedy = [
        name for name, exact, greedy in zip(names, ilp_selection, greedy_selection)
        if greedy and not exact
    ]
    if ilp_value > greedy_value + 1e-9:
        st.markdown(
            f"- فقط ILP انتخاب کرده: **{', '.join(only_ilp) or '—'}**\n"
            f"- فقط حریصانه انتخاب کرده: **{', '.join(only_greedy) or '—'}**\n"
            f"- اختلاف ارزش: **{ilp_value - greedy_value:g}** واحد "
            f"({gap:.1f}% نسبت به ارزش ILP)\n\n"
            "روش حریصانه بر اساس نسبت ارزش به هزینه تصمیم می‌گیرد و انتخاب‌های قبلی "
            "ممکن است منابع را برای ترکیب بهتر وظایف باقی نگذارند. همچنین زنجیره‌ی "
            "وابستگی ممکن است شامل پیش‌نیازهایی باشد که ارزش مستقلی کم‌تری دارند. "
            "در مقابل، ILP کل مجموعه را هم‌زمان بهینه می‌کند."
        )
    else:
        st.success(
            "در این تنظیمات، روش حریصانه به ارزش جواب بهینه رسیده است. "
            "این اتفاق به معنی برابر بودن همیشگی دو روش نیست؛ ورودی‌ها و ظرفیت‌ها را تغییر دهید."
        )
