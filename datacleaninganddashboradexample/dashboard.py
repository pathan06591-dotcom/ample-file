
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Sales Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# 2. DASHBOARD TITLE
# =====================================================
st.title("📊 Sales & Order Analytics Dashboard")
st.caption("Interactive dashboard built using Python, Streamlit, Plotly and Excel")

# =====================================================
# 3. LOAD EXCEL FILE - UPDATED FULL PATH
# =====================================================
file_path = Path(
    r"C:\Users\mohammad zabi ullah\python practice\datacleaninganddashboradexample\cleaned_data.xlsx"
)

if not file_path.exists():
    st.error(f"Excel file not found: {file_path}")
    st.info(
        "Check that cleaned_data.xlsx exists in "
        r"C:\Users\mohammad zabi ullah\python practice\datacleaninganddashboradexample"
    )
    st.stop()

try:
    df = pd.read_excel(file_path, engine="openpyxl")
except Exception as e:
    st.error(f"Error reading Excel file: {e}")
    st.stop()

# =====================================================
# 4. CLEAN AND VALIDATE COLUMN NAMES
# =====================================================
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
)

required_columns = [
    "record_id",
    "employee_name",
    "department",
    "city",
    "order_date",
    "product",
    "quantity",
    "unit_price",
    "total_amount",
    "status",
    "rating",
    "order_month",
    "order_year"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        "Missing columns in Excel file: "
        + ", ".join(missing_columns)
    )
    st.write("Columns found in your file:", df.columns.tolist())
    st.stop()

if df.empty:
    st.warning("The Excel file contains no data rows.")
    st.stop()

# =====================================================
# 5. DATA TYPE CONVERSION
# =====================================================
df["order_date"] = pd.to_datetime(
    df["order_date"], errors="coerce"
)

for col in [
    "quantity",
    "unit_price",
    "total_amount",
    "rating",
    "order_year"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove records without valid sales amounts
df = df.dropna(subset=["total_amount"]).copy()

if df.empty:
    st.warning("No valid total_amount values were found.")
    st.stop()

# =====================================================
# 6. SIDEBAR FILTERS
# =====================================================
st.sidebar.title("🔎 Dashboard Filters")
st.sidebar.caption("Choose values to filter all charts.")

filtered = df.copy()


def apply_filter(data, label, column):
    values = sorted(
        data[column].dropna().unique().tolist(),
        key=str
    )

    selected = st.sidebar.multiselect(
        label,
        options=values,
        default=values,
        key=f"filter_{column}"
    )

    return data[data[column].isin(selected)]


filtered = apply_filter(filtered, "Department", "department")
filtered = apply_filter(filtered, "City", "city")
filtered = apply_filter(filtered, "Product", "product")
filtered = apply_filter(filtered, "Order Status", "status")
filtered = apply_filter(filtered, "Employee", "employee_name")

years = sorted(
    df["order_year"].dropna().unique().tolist()
)

selected_years = st.sidebar.multiselect(
    "Order Year",
    options=years,
    default=years,
    key="filter_order_year"
)

filtered = filtered[
    filtered["order_year"].isin(selected_years)
]

st.sidebar.divider()
st.sidebar.write(f"Total records: {len(df):,}")
st.sidebar.write(f"Filtered records: {len(filtered):,}")

if filtered.empty:
    st.warning(
        "No records match your filters. "
        "Select more values in the sidebar."
    )
    st.stop()

# =====================================================
# 7. KEY PERFORMANCE INDICATORS (KPI CARDS)
# =====================================================
total_revenue = filtered["total_amount"].sum()

total_orders = (
    filtered["record_id"].nunique()
    if filtered["record_id"].notna().any()
    else len(filtered)
)

total_units = filtered["quantity"].sum()
average_rating = filtered["rating"].mean()
average_order_value = (
    total_revenue / total_orders if total_orders else 0
)

st.subheader("📌 Key Performance Indicators")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "💰 Total Revenue",
    f"{total_revenue:,.2f}"
)

col2.metric(
    "🛒 Total Orders",
    f"{total_orders:,.0f}"
)

col3.metric(
    "📦 Units Sold",
    f"{total_units:,.0f}"
    if pd.notna(total_units) else "N/A"
)

col4.metric(
    "⭐ Average Rating",
    f"{average_rating:.2f} / 5"
    if pd.notna(average_rating) else "N/A"
)

col5.metric(
    "🧾 Avg. Order Value",
    f"{average_order_value:,.2f}"
)

st.divider()

# =====================================================
# 8. MONTHLY REVENUE TREND
# =====================================================
st.subheader("📈 Monthly Revenue Trend")

monthly_data = filtered.dropna(
    subset=["order_date"]
).copy()

if not monthly_data.empty:
    monthly_data["month"] = (
        monthly_data["order_date"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_revenue = (
        monthly_data.groupby("month", as_index=False)
        .agg(Revenue=("total_amount", "sum"))
        .sort_values("month")
    )

    fig = px.line(
        monthly_revenue,
        x="month",
        y="Revenue",
        markers=True,
        title="Revenue by Month",
        template="plotly_white",
        labels={
            "month": "Month",
            "Revenue": "Total Revenue"
        }
    )

    fig.update_layout(
        hovermode="x unified",
        xaxis_title="Month",
        yaxis_title="Revenue"
    )

    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No valid order dates are available for the trend chart.")

# =====================================================
# 9. PRODUCT AND DEPARTMENT CHARTS
# =====================================================
left, right = st.columns(2)

with left:
    st.subheader("🏆 Revenue by Product")

    product_sales = (
        filtered.groupby("product", as_index=False)
        .agg(Revenue=("total_amount", "sum"))
        .sort_values("Revenue", ascending=False)
        .head(10)
    )

    fig = px.bar(
        product_sales,
        x="product",
        y="Revenue",
        color="Revenue",
        title="Top 10 Products",
        template="plotly_white",
        labels={
            "product": "Product",
            "Revenue": "Revenue"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("🏢 Revenue by Department")

    department_sales = (
        filtered.groupby("department", as_index=False)
        .agg(Revenue=("total_amount", "sum"))
        .sort_values("Revenue", ascending=False)
    )

    fig = px.bar(
        department_sales,
        x="department",
        y="Revenue",
        color="department",
        title="Department Performance",
        template="plotly_white",
        labels={
            "department": "Department",
            "Revenue": "Revenue"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 10. CITY-WISE REVENUE AND ORDER STATUS
# =====================================================
left, right = st.columns(2)

with left:
    st.subheader("🌆 Revenue by City")

    city_sales = (
        filtered.groupby("city", as_index=False)
        .agg(Revenue=("total_amount", "sum"))
        .sort_values("Revenue", ascending=False)
    )

    fig = px.bar(
        city_sales,
        x="city",
        y="Revenue",
        color="city",
        title="City-wise Sales",
        template="plotly_white",
        labels={
            "city": "City",
            "Revenue": "Revenue"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("📌 Order Status Distribution")

    status_counts = (
        filtered["status"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Orders")
    )

    fig = px.pie(
        status_counts,
        names="Status",
        values="Orders",
        hole=0.45,
        title="Orders by Status"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 11. EMPLOYEE PERFORMANCE
# =====================================================
st.subheader("👤 Top 10 Employees by Revenue")

employee_sales = (
    filtered.groupby("employee_name", as_index=False)
    .agg(Revenue=("total_amount", "sum"))
    .sort_values("Revenue", ascending=False)
    .head(10)
)

fig = px.bar(
    employee_sales,
    x="Revenue",
    y="employee_name",
    orientation="h",
    color="Revenue",
    title="Employee Sales Performance",
    template="plotly_white",
    labels={
        "employee_name": "Employee",
        "Revenue": "Revenue"
    }
)

fig.update_layout(
    yaxis={"categoryorder": "total ascending"}
)

st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 12. CUSTOMER RATING DISTRIBUTION
# =====================================================
st.subheader("⭐ Customer Rating Distribution")

rating_data = filtered.dropna(subset=["rating"])

if not rating_data.empty:
    fig = px.histogram(
        rating_data,
        x="rating",
        title="Distribution of Ratings",
        template="plotly_white",
        labels={"rating": "Rating"},
        nbins=10
    )

    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No valid ratings are available.")

# =====================================================
# 13. QUANTITY SOLD BY PRODUCT
# =====================================================
st.subheader("📦 Quantity Sold by Product")

quantity_data = (
    filtered.groupby("product", as_index=False)
    .agg(Quantity=("quantity", "sum"))
    .sort_values("Quantity", ascending=False)
    .head(10)
)

fig = px.bar(
    quantity_data,
    x="product",
    y="Quantity",
    color="Quantity",
    title="Top 10 Products by Quantity Sold",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 14. UNIT PRICE VS QUANTITY
# =====================================================
st.subheader("🔎 Unit Price vs Quantity")

scatter_data = filtered.dropna(
    subset=["unit_price", "quantity"]
)

if not scatter_data.empty:
    fig = px.scatter(
        scatter_data,
        x="unit_price",
        y="quantity",
        color="department",
        hover_data=[
            "product",
            "city",
            "employee_name"
        ],
        title="Unit Price and Quantity Relationship",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No valid price and quantity data are available.")

# =====================================================
# 15. FILTERED DATA TABLE
# =====================================================
st.subheader("📋 Filtered Sales Data")

st.dataframe(
    filtered,
    use_container_width=True,
    hide_index=True
)

# =====================================================
# 16. DOWNLOAD FILTERED DATA
# =====================================================
csv_data = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Filtered Data as CSV",
    data=csv_data,
    file_name="filtered_sales_data.csv",
    mime="text/csv"
)

# =====================================================
# 17. FOOTER
# =====================================================
st.divider()
st.caption(
    f"Source: {file_path.name} | "
    f"Records analyzed: {len(filtered):,}"
)

st.success("Dashboard loaded successfully!")
