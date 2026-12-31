import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from PIL import Image
from src.ui_theme import apply_platform_style, show_overview_welcome

from src.ingestion.loader import load_uploaded_file
from src.cleaning.standardize import (
    standardize_columns,
)

from src.cleaning.quality import (
    check_required_columns,
    generate_quality_report,
)

from src.analytics.sales import (
    prepare_sales_data,
    calculate_kpis,
    top_products,
    sales_by_category,
)
from src.analytics.inventory import (
    calculate_inventory_metrics,
    add_stock_status,
    inventory_summary,
)

from src.forecasting.product_service import forecast_products
from src.analytics.purchase_intelligence import (
    build_purchase_recommendations,
)
from src.optimization.purchase_optimizer import (
    optimize_purchase_plan,
)
# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

LOGO_PATH = Path(__file__).resolve().parent / "src" / "tshong-kheyp-logo.png"

st.set_page_config(
    page_title="Tshong Kheyp",
    page_icon=Image.open(LOGO_PATH),
    layout="wide",
)


apply_platform_style()

px.defaults.color_discrete_sequence = [
    "#315FC7", "#173B80", "#6488E5", "#83A7F0",
    "#436AA9", "#A9C3F5", "#244CA9",
]

# ---------------------------------------------------------
# APPLICATION NAVIGATION
# ---------------------------------------------------------

logo_column, brand_column = st.sidebar.columns([1, 2.8], vertical_alignment="center")
with logo_column:
    st.image(str(LOGO_PATH), width=64)
with brand_column:
    st.markdown("**Tshong Kheyp**")
    st.caption("Business Analytics")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    [
        "Business Overview",
        "Inventory Intelligence",
        "AI Forecast & Reorder",
        "Purchase Intelligence",
    ],
)

if page == "Business Overview":
    show_overview_welcome()

# ---------------------------------------------------------
# PAGE ROUTING
# ---------------------------------------------------------



# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.header("📂 Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload your sales data",
    type=["csv", "xlsx", "xls"],
)
inventory_file = st.sidebar.file_uploader(
    "Upload your inventory data (optional)",
    type=["csv", "xlsx", "xls"],
    key="inventory_upload",
)

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
inventory_df = pd.DataFrame()

if "sample_data_loaded" not in st.session_state:
    st.session_state.sample_data_loaded = False


if uploaded_file is None:

    if page == "Business Overview":
        st.info(
            "Upload a CSV or Excel sales file from the sidebar "
            "to begin analyzing your business."
        )
        st.subheader("🧪 Development Mode")
        st.write(
            "You can also test the dashboard using our sample "
            "Bhutanese retail dataset."
        )
        if st.button("Load Sample Retail Data"):
            st.session_state.sample_data_loaded = True

    if not st.session_state.sample_data_loaded:
        if page != "Business Overview":
            st.title(page)
            st.caption(
                "Upload sales data in the sidebar or load sample data "
                "from Business Overview to continue."
            )
        st.stop()

    try:

        df = pd.read_csv(
            "data/sample/retail_sales.csv"
        )
        inventory_df = pd.read_csv(
            "data/sample/retail_inventory.csv"
        )

        if page == "Business Overview":
            st.success("Sample retail dataset loaded successfully.")

    except Exception as e:

        st.error(
            f"Could not load sample data: {e}"
        )

        st.stop()

else:

    # A real uploaded file takes priority over sample data.
    st.session_state.sample_data_loaded = False

    try:

        df = load_uploaded_file(
            uploaded_file,
            uploaded_file.name,
        )

        if inventory_file is not None:
            try:
                inventory_df = load_uploaded_file(
                    inventory_file,
                    inventory_file.name,
                )

                if page == "Business Overview":
                    st.success("Inventory dataset loaded successfully.")

            except Exception as e:
                st.error(
                    f"Could not load inventory data: {e}"
                )
                st.stop()

        if page == "Business Overview":
            st.success(f"Successfully loaded: {uploaded_file.name}")

    except Exception as e:

        st.error(
            f"Could not read the uploaded file: {e}"
        )

        st.stop()


# ---------------------------------------------------------
# PREPARE DATA
# ---------------------------------------------------------

# ---------------------------------------------------------
# SMART COLUMN DETECTION
# ---------------------------------------------------------

df, detection = standardize_columns(df)

mapping = detection["mapping"]
unmapped_columns = detection["unmapped_columns"]


# ---------------------------------------------------------
# SHOW COLUMN MAPPING
# ---------------------------------------------------------

if page == "Business Overview":
    with st.expander("🧠 Detected Data Structure", expanded=False):

        if mapping:

            st.write("### Recognized Columns")

            mapping_df = pd.DataFrame(
                [
                    {
                        "Uploaded Column": original,
                        "Standard Column": standard,
                    }
                    for original, standard in mapping.items()
                ]
            )

            st.dataframe(
                mapping_df,
                use_container_width=True,
                hide_index=True,
            )

        if unmapped_columns:

            st.write("### Other Columns")

            st.write(
                ", ".join(
                    str(column)
                    for column in unmapped_columns
                )
            )

# ---------------------------------------------------------
# REQUIRED COLUMN CHECK
# ---------------------------------------------------------

missing_columns = check_required_columns(df)

if missing_columns:

    st.error(
        "This dataset is missing required columns: "
        + ", ".join(missing_columns)
    )

    st.info(
        """
        Required fields:

        • Date
        • Product name
        • Quantity
        • Unit price
        """
    )

    st.stop()


# ---------------------------------------------------------
# DATA QUALITY REPORT
# ---------------------------------------------------------

quality = generate_quality_report(df)


if page == "Business Overview":
    with st.expander("🩺 Data Quality Report"):

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Rows",
                f"{quality['total_rows']:,}",
            )

        with col2:

            st.metric(
                "Columns",
                f"{quality['total_columns']:,}",
            )

        with col3:

            st.metric(
                "Duplicates",
                f"{quality['duplicate_rows']:,}",
            )

        with col4:

            st.metric(
                "Missing Values",
                f"{quality['missing_values']:,}",
            )

        st.write(
            f"**Invalid dates:** "
            f"{quality['invalid_dates']:,}"
        )

        st.write(
            f"**Invalid quantities:** "
            f"{quality['invalid_quantities']:,}"
        )

        st.write(
            f"**Invalid prices:** "
            f"{quality['invalid_prices']:,}"
        )

# ---------------------------------------------------------
# PREPARE DATA
# ---------------------------------------------------------

try:

    df = prepare_sales_data(df)

except Exception as e:

    st.error(
        f"The dataset could not be processed: {e}"
    )

    st.stop()

# ---------------------------------------------------------
# DATA OVERVIEW
# ---------------------------------------------------------

if page == "Business Overview":
    with st.expander("🔎 View Raw Data"):

        st.dataframe(
            df,
            use_container_width=True,
        )

# ---------------------------------------------------------
# PURCHASE INTELLIGENCE
# ---------------------------------------------------------

if page == "Purchase Intelligence":

    st.title("🛒 Purchase Intelligence")

    st.markdown(
        """
        Build a data-driven purchasing plan using sales forecasts,
        current inventory, supplier quotations, and your available
        purchasing budget.
        """
    )

    # -----------------------------------------------------
    # VALIDATE INVENTORY
    # -----------------------------------------------------

    required_inventory_columns = {
        "product_name",
        "closing_stock",
    }

    missing_columns = (
        required_inventory_columns - set(inventory_df.columns)
    )

    if missing_columns:

        st.error(
            "Purchase Intelligence requires inventory data "
            "containing product_name and closing_stock."
        )

        st.write(
            "Missing columns: "
            + ", ".join(sorted(missing_columns))
        )

        st.stop()

    if df.empty:

        st.warning("No sales records are available.")

        st.stop()

    # -----------------------------------------------------
    # PURCHASE SETTINGS
    # -----------------------------------------------------

    st.subheader("1. Purchasing Settings")

    col1, col2, col3 = st.columns(3)

    with col1:

        budget = st.number_input(
            "Available purchasing budget (Nu.)",
            min_value=0.0,
            value=10000.0,
            step=500.0,
            key="purchase_budget",
        )

    with col2:

        horizon = st.selectbox(
            "Forecast horizon",
            options=[7, 14, 30],
            index=1,
            format_func=lambda value: f"{value} days",
            key="purchase_forecast_horizon",
        )

    with col3:

        lead_time_days = st.number_input(
            "Supplier lead time (days)",
            min_value=0,
            value=5,
            step=1,
            key="purchase_lead_time",
        )

    safety_stock = st.number_input(
        "Additional safety stock (units)",
        min_value=0.0,
        value=0.0,
        step=1.0,
        key="purchase_safety_stock",
    )

    st.caption(
        "The budget is a spending limit, not a target. "
        "The optimizer will not deliberately spend more than "
        "the available budget."
    )

    # -----------------------------------------------------
    # GENERATE FORECAST-BASED RECOMMENDATIONS
    # -----------------------------------------------------

    st.subheader("2. Generate Purchase Recommendations")

    if st.button(
        "Generate AI Purchase Recommendations",
        type="primary",
        use_container_width=True,
    ):

        with st.spinner(
            "Forecasting demand and calculating reorder quantities..."
        ):

            try:

                recommendations, skipped_products = forecast_products(
                    sales_df=df,
                    inventory_df=inventory_df,
                    horizon=int(horizon),
                    lead_time_days=int(lead_time_days),
                    safety_stock=float(safety_stock),
                )

                if recommendations is None:
                    recommendations = pd.DataFrame()

                if not isinstance(recommendations, pd.DataFrame):
                    recommendations = pd.DataFrame(recommendations)

                if recommendations.empty:

                    st.session_state.pop(
                        "purchase_recommendations",
                        None,
                    )

                    st.warning(
                        "No purchase recommendations were generated. "
                        "Check the sales history and inventory data."
                    )

                elif "recommended_order_quantity" not in recommendations.columns:

                    st.error(
                        "The forecasting engine did not return "
                        "recommended_order_quantity. Please check "
                        "the forecast service output."
                    )

                    st.session_state.pop(
                        "purchase_recommendations",
                        None,
                    )

                else:

                    recommendations = recommendations.copy()

                    st.session_state[
                        "purchase_recommendations"
                    ] = recommendations

                    # Create a fresh supplier quotation table.
                    st.session_state[
                        "purchase_supplier_prices"
                    ] = pd.DataFrame(
                        {
                            "product_name": recommendations[
                                "product_name"
                            ].astype(str).tolist(),
                            "supplier_name": [
                                ""
                            ] * len(recommendations),
                            "unit_cost": [
                                None
                            ] * len(recommendations),
                            "minimum_order_quantity": [
                                1
                            ] * len(recommendations),
                        }
                    )

                    st.session_state.pop(
                        "purchase_optimization_result",
                        None,
                    )

                    st.success(
                        f"Generated recommendations for "
                        f"{len(recommendations)} products."
                    )

                    if skipped_products is not None:

                        if isinstance(
                            skipped_products,
                            pd.DataFrame,
                        ) and not skipped_products.empty:

                            st.info(
                                f"{len(skipped_products)} products "
                                "could not be forecast. Review their "
                                "sales history before relying on the "
                                "purchase plan."
                            )

            except Exception as exc:

                st.error(
                    f"Could not generate purchase recommendations: {exc}"
                )

    # -----------------------------------------------------
    # SUPPLIER QUOTATIONS
    # -----------------------------------------------------

    if "purchase_recommendations" in st.session_state:

        recommendations = st.session_state[
            "purchase_recommendations"
        ].copy()

        st.divider()

        st.subheader("3. Enter Supplier Quotations")

        st.write(
            "Enter the actual supplier price for each product "
            "and specify the minimum order quantity if required. "
            "Leave unquoted products blank; they will not be "
            "treated as free stock."
        )

        supplier_prices = st.data_editor(
            st.session_state["purchase_supplier_prices"],
            key="purchase_supplier_editor",
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            column_config={
                "product_name": st.column_config.TextColumn(
                    "Product",
                    disabled=True,
                ),
                "supplier_name": st.column_config.TextColumn(
                    "Supplier",
                    help="Enter the supplier providing this quotation.",
                ),
                "unit_cost": st.column_config.NumberColumn(
                    "Unit Price (Nu.)",
                    min_value=0.01,
                    step=0.5,
                    format="%.2f",
                    help="Actual quoted price for one unit.",
                ),
                "minimum_order_quantity": st.column_config.NumberColumn(
                    "Minimum Order Qty",
                    min_value=1,
                    step=1,
                    format="%d",
                ),
            },
        )

        # -------------------------------------------------
        # VALIDATE QUOTATIONS
        # -------------------------------------------------

        st.divider()

        st.subheader("4. Optimize the Purchase Plan")

        st.caption(
            "The optimizer considers forecast-based order "
            "recommendations, actual supplier unit prices, "
            "product priorities, minimum order quantities, "
            "and the available budget. Pack sizes are ignored."
        )

        if st.button(
            "Optimize Purchases Within Budget",
            type="primary",
            use_container_width=True,
        ):

            try:

                prices = supplier_prices.copy()

                                # Ensure the optimizer always receives the expected MOQ.
                if "minimum_order_quantity" not in prices.columns:
                    prices["minimum_order_quantity"] = 1

                prices["minimum_order_quantity"] = pd.to_numeric(
                    prices["minimum_order_quantity"],
                    errors="coerce",
                ).fillna(1)

                prices["minimum_order_quantity"] = (
                    prices["minimum_order_quantity"]
                    .clip(lower=1)
                    .astype(int)
                )

                prices["supplier_name"] = (
                    prices["supplier_name"]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                )

                prices["unit_cost"] = pd.to_numeric(
                    prices["unit_cost"],
                    errors="coerce",
                )

                # Only complete, positive-price quotations are passed
                # to the optimizer. Other products remain unquoted.
                valid_price_mask = (
                    prices["supplier_name"].ne("")
                    & prices["unit_cost"].notna()
                    & prices["unit_cost"].gt(0)
                )

                valid_prices = prices.loc[
                    valid_price_mask
                ].copy()

                if valid_prices.empty:

                    st.warning(
                        "Enter a supplier name and a valid positive "
                        "unit price for at least one product."
                    )

                else:

                    with st.spinner(
                        "Optimizing quantities against your budget..."
                    ):

                        result = optimize_purchase_plan(
                            recommendations_df=recommendations,
                            supplier_prices_df=valid_prices,
                            budget=float(budget),
                        )

                    st.session_state[
                        "purchase_optimization_result"
                    ] = result

                    st.success(
                        "Purchase optimization completed."
                    )

            except Exception as exc:

                st.error(
                    f"Could not optimize the purchase plan: {exc}"
                )

    # -----------------------------------------------------
    # DISPLAY OPTIMIZED PLAN
    # -----------------------------------------------------

    if "purchase_optimization_result" in st.session_state:

        result = st.session_state[
            "purchase_optimization_result"
        ]

        plan = result["plan"].copy()
        summary = result["summary"]

        st.divider()

        st.subheader("5. Optimized Purchasing Summary")

        metric1, metric2, metric3, metric4 = st.columns(4)

        with metric1:

            st.metric(
                "Allocated Budget",
                f"Nu. {float(summary['allocated_budget']):,.2f}",
            )

        with metric2:

            st.metric(
                "Planned Purchase Cost",
                f"Nu. {float(summary['planned_purchase_cost']):,.2f}",
            )

        with metric3:

            remaining_budget = float(
                summary["budget_remaining"]
            )

            st.metric(
                "Remaining Budget",
                f"Nu. {remaining_budget:,.2f}",
            )

        with metric4:

            st.metric(
                "Budget Utilization",
                f"{float(summary['budget_utilisation_pct']):.1f}%",
            )

        st.caption(
            f"Optimization solver status: {result['solver_status']}"
        )

        # -------------------------------------------------
        # FULL PURCHASE PLAN
        # -------------------------------------------------

        st.subheader("6. Product-wise Purchase Plan")

        st.dataframe(
            plan,
            use_container_width=True,
            hide_index=True,
        )

        # -------------------------------------------------
        # INDIVIDUAL PRODUCT DETAILS
        # -------------------------------------------------

        if not plan.empty:

            st.subheader("7. Inspect an Individual Product")

            product_options = plan["product_name"].astype(str).tolist()

            selected_product = st.selectbox(
                "Select a product",
                options=product_options,
                key="purchase_selected_product",
            )

            selected_rows = plan.loc[
                plan["product_name"].astype(str)
                == selected_product
            ]

            if not selected_rows.empty:

                product = selected_rows.iloc[0]

                detail1, detail2, detail3 = st.columns(3)

                with detail1:

                    st.metric(
                        "Recommended Order Quantity",
                        f"{float(product.get('recommended_order_quantity', 0)):,.0f}",
                    )

                with detail2:

                    st.metric(
                        "Optimized Order Quantity",
                        f"{float(product.get('optimized_order_quantity', 0)):,.0f}",
                    )

                with detail3:

                    unit_cost = product.get("unit_cost", None)

                    if pd.isna(unit_cost):
                        price_display = "Not quoted"
                    else:
                        price_display = f"Nu. {float(unit_cost):,.2f}"

                    st.metric(
                        "Supplier Unit Price",
                        price_display,
                    )

                cost_value = product.get(
                    "planned_purchase_cost",
                    0,
                )

                if pd.isna(cost_value):
                    cost_display = "Not available"
                else:
                    cost_display = f"Nu. {float(cost_value):,.2f}"

                st.write(
                    f"**Supplier:** "
                    f"{product.get('supplier_name', 'Not available')}"
                )

                st.write(
                    f"**Planned purchase cost:** {cost_display}"
                )

                st.write(
                    f"**Current stock:** "
                    f"{product.get('current_stock', 'Not available')}"
                )

                st.write(
                    f"**Forecast demand:** "
                    f"{product.get('forecast_demand', 'Not available')}"
                )

                st.write(
                    f"**Stock risk:** "
                    f"{product.get('stock_risk', 'Not available')}"
                )

                if bool(
                    product.get("missing_supplier_quote", False)
                ):

                    st.warning(
                        "This product has no valid supplier quotation "
                        "and was not included in the optimized purchases."
                    )

    st.stop()

# ---------------------------------------------------------
# INVENTORY INTELLIGENCE
# ---------------------------------------------------------

if page == "Inventory Intelligence":

    st.title("📦 Inventory Intelligence")

    inventory_columns = {
        "product_id",
        "product_name",
        "category",
        "closing_stock",
    }

    missing_inventory_columns = (
        inventory_columns - set(inventory_df.columns)
    )

    if missing_inventory_columns:

        st.warning(
            "This dataset does not contain enough inventory "
            "information."
        )

        st.write(
            "Missing columns:"
        )

        st.write(
            ", ".join(
                sorted(missing_inventory_columns)
            )
        )

        st.info(
            """
            Inventory analysis requires:

            • Product ID
            • Product name
            • Category
            • Closing stock
            """
        )

        st.stop()

    # -----------------------------------------------------
    # INVENTORY CALCULATIONS
    # -----------------------------------------------------

    inventory_metrics = calculate_inventory_metrics(
        sales_df=df,
        inventory_df=inventory_df,
    )

    inventory_metrics = add_stock_status(
        inventory_metrics
    )

    summary = inventory_summary(
        inventory_metrics
    )

    # -----------------------------------------------------
    # INVENTORY KPIs
    # -----------------------------------------------------

    st.subheader("Inventory Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Products",
            f"{summary['products']:,}",
        )

    with col2:

        st.metric(
            "Low Stock",
            f"{summary['low_stock']:,}",
        )

    with col3:

        st.metric(
            "Out of Stock",
            f"{summary['out_of_stock']:,}",
        )

    with col4:

        st.metric(
            "Overstocked",
            f"{summary['overstocked']:,}",
        )

    # -----------------------------------------------------
    # STOCK STATUS
    # -----------------------------------------------------

    st.subheader("🚦 Stock Status")

    status_counts = (
        inventory_metrics["stock_status"]
        .value_counts()
        .reset_index()
    )

    status_counts.columns = [
        "status",
        "products",
    ]

    fig_status = px.bar(
        status_counts,
        x="status",
        y="products",
        title="Products by Stock Status",
    )

    st.plotly_chart(
        fig_status,
        use_container_width=True,
    )

    # -----------------------------------------------------
    # INVENTORY TABLE
    # -----------------------------------------------------

    st.subheader("📋 Inventory Details")

    display_columns = [
        "product_name",
        "category",
        "units_sold",
        "closing_stock",
        "average_daily_sales",
        "days_of_stock",
        "stock_status",
    ]

    inventory_display = inventory_metrics[
        display_columns
    ].copy()

    inventory_display[
        "average_daily_sales"
    ] = inventory_display[
        "average_daily_sales"
    ].round(2)

    inventory_display[
        "days_of_stock"
    ] = inventory_display[
        "days_of_stock"
    ].round(1)

    st.dataframe(
        inventory_display,
        use_container_width=True,
        hide_index=True,
    )

    # -----------------------------------------------------
    # LOW STOCK ALERTS
    # -----------------------------------------------------

    low_stock = inventory_metrics[
        inventory_metrics["stock_status"] == "Low Stock"
    ]

    if not low_stock.empty:

        st.subheader("⚠️ Low Stock Alerts")

        st.warning(
            f"{len(low_stock)} product(s) "
            "may need attention."
        )

        st.dataframe(
            low_stock[
                [
                    "product_name",
                    "closing_stock",
                    "average_daily_sales",
                    "days_of_stock",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.success(
            "No low-stock products detected."
        )

    st.stop()

# ---------------------------------------------------------
# AI FORECAST & REORDER
# ---------------------------------------------------------

if page == "AI Forecast & Reorder":

    st.title("🤖 AI Forecast & Reorder")

    st.markdown(
        """
        Use historical sales data to forecast future demand and
        generate inventory reorder recommendations.
        """
    )

    st.subheader("Forecast Settings")

    col1, col2, col3 = st.columns(3)

    with col1:
        horizon = st.selectbox(
            "Forecast Horizon",
            options=[7, 14, 30],
            index=1,
            format_func=lambda x: f"{x} days",
        )

    with col2:
        lead_time_days = st.number_input(
            "Supplier Lead Time",
            min_value=0,
            value=5,
            step=1,
        )

    with col3:
        safety_stock = st.number_input(
            "Safety Stock",
            min_value=0.0,
            value=0.0,
            step=1.0,
        )

    st.info(
        "The forecasting engine automatically evaluates historical "
        "patterns and selects the best-performing model using "
        "time-series backtesting."
    )

    run_forecast = st.button(
        "🔮 Run AI Forecast",
        type="primary",
        use_container_width=True,
    )

    if run_forecast:

        inventory_columns = {
            "product_name",
            "closing_stock",
        }

        missing_inventory_columns = (
            inventory_columns - set(inventory_df.columns)
        )

        if missing_inventory_columns:

            st.error(
                "Forecasting requires inventory information."
            )

            st.write(
                "Missing columns: "
                + ", ".join(
                    sorted(missing_inventory_columns)
                )
            )

            st.info(
                """
                Your dataset needs at least:

                • Product name
                • Closing stock
                """
            )

            st.stop()

        with st.spinner(
            "Analyzing demand patterns and generating forecasts..."
        ):

            forecast_results, skipped_products = forecast_products(
                sales_df=df,
                inventory_df=inventory_df,
                horizon=horizon,
                lead_time_days=lead_time_days,
                safety_stock=safety_stock,
            )

        if forecast_results.empty:

            st.warning(
                "No products could be forecasted from the "
                "available data."
            )

        else:

            # -------------------------------------------------
            # FORECAST SUMMARY
            # -------------------------------------------------

            reorder_count = int(
                (
                    forecast_results["status"]
                    == "Reorder"
                ).sum()
            )

            sufficient_count = int(
                (
                    forecast_results["status"]
                    == "Sufficient Stock"
                ).sum()
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Products Forecasted",
                    f"{len(forecast_results):,}",
                )

            with col2:
                st.metric(
                    "Products Needing Reorder",
                    f"{reorder_count:,}",
                )

            with col3:
                st.metric(
                    "Sufficient Stock",
                    f"{sufficient_count:,}",
                )

            # -------------------------------------------------
            # STOCK ACTION SUMMARY
            # -------------------------------------------------

            st.subheader("📌 Stock Action Summary")

            reorder_count = int(
                (
                    forecast_results["status"]
                    == "Reorder"
                ).sum()
            )

            sufficient_count = int(
                (
                    forecast_results["status"]
                    == "Sufficient Stock"
                ).sum()
            )

            monitor_count = len(forecast_results) - (
                reorder_count + sufficient_count
            )

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            with summary_col1:
                st.error(
                    f"🔴 Reorder Now\n\n"
                    f"**{reorder_count}** product(s)"
                )

            with summary_col2:
                st.warning(
                    f"🟡 Monitor Stock\n\n"
                    f"**{monitor_count}** product(s)"
                )

            with summary_col3:
                st.success(
                    f"🟢 Stock Sufficient\n\n"
                    f"**{sufficient_count}** product(s)"
                )

            st.divider()

            # -------------------------------------------------
            # REORDER ALERTS
            # -------------------------------------------------

            reorder_products = forecast_results[
                forecast_results["status"] == "Reorder"
            ].copy()

            if not reorder_products.empty:

                st.subheader("🚨 Products Needing Reorder")

                st.warning(
                    f"{len(reorder_products)} product(s) "
                    "should be reviewed for replenishment."
                )

                for _, product in reorder_products.iterrows():

                    product_name = product["product_name"]
                    forecast_demand = product["forecast_demand"]
                    current_stock = product["current_stock"]
                    reorder_point = product["reorder_point"]
                    recommended_order = product[
                        "recommended_order_quantity"
                    ]

                    with st.expander(
                        f"🔴 {product_name} — Reorder Now",
                        expanded=True,
                    ):

                        col1, col2, col3, col4 = st.columns(4)

                        with col1:
                            st.metric(
                                "Expected Demand",
                                f"{forecast_demand:.0f}",
                            )

                        with col2:
                            st.metric(
                                "Current Stock",
                                f"{current_stock:.0f}",
                            )

                        with col3:
                            st.metric(
                                "Reorder Point",
                                f"{reorder_point:.0f}",
                            )

                        with col4:
                            st.metric(
                                "Recommended Order",
                                f"{recommended_order:.0f}",
                            )

                        st.write(
                            f"**Business action:** Consider ordering "
                            f"**{recommended_order:.0f} units** of "
                            f"**{product_name}**."
                        )

                        st.caption(
                            f"Forecast model: {product['best_model']} · "
                            f"Backtested WAPE: {product['wape']:.1f}% · "
                            f"Reliability: "
                            f"{product['reliability_score']:.0f}/100"
                        )

            else:

                st.success(
                    "✅ No products currently require a reorder."
                )
            # -------------------------------------------------
            # BUSINESS RECOMMENDATIONS
            # -------------------------------------------------

            st.subheader(
                "📊 Business Recommendations"
            )

            st.caption(
                "Use these recommendations to decide what to reorder "
                "and how much stock may be needed."
            )

            business_display = forecast_results[
                [
                    "product_name",
                    "forecast_demand",
                    "current_stock",
                    "reorder_point",
                    "recommended_order_quantity",
                    "status",
                ]
            ].copy()

            business_display.columns = [
                "Product",
                f"Expected Demand ({horizon} Days)",
                "Current Stock",
                "Reorder Point",
                "Recommended Order",
                "Stock Decision",
            ]

            st.dataframe(
                business_display,
                use_container_width=True,
                hide_index=True,
            )

            # -------------------------------------------------
            # MODEL PERFORMANCE
            # -------------------------------------------------

            st.subheader(
                "🧠 Forecast Model Performance"
            )

            model_summary = (
                forecast_results[
                    [
                        "product_name",
                        "best_model",
                        "wape",
                        "reliability_score",
                    ]
                ]
                .copy()
                .sort_values("wape")
            )

            model_summary.columns = [
                "Product",
                "Selected Model",
                "Backtested WAPE (%)",
                "Reliability Score",
            ]

            st.dataframe(
                model_summary,
                use_container_width=True,
                hide_index=True,
            )

            # -------------------------------------------------
            # AI DEMAND INSIGHTS
            # -------------------------------------------------

            st.subheader(
                "🧠 AI Demand Insights"
            )

            st.caption(
                "Trend insights are based on historical demand "
                "patterns. Evidence strength reflects how much "
                "historical data is available to support the "
                "trend interpretation."
            )

            for _, product in forecast_results.iterrows():

                with st.expander(
                    f"{product['product_name']} — "
                    f"{str(product['trend']).title()}"
                ):

                    insight_col1, insight_col2, insight_col3 = (
                        st.columns(3)
                    )

                    with insight_col1:
                        st.metric(
                            "Trend",
                            str(
                                product["trend"]
                            ).title(),
                        )

                    with insight_col2:
                        st.metric(
                            "Evidence",
                            str(
                                product["trend_evidence"]
                            ).replace("_", " ").title(),
                        )

                    with insight_col3:
                        st.metric(
                            "Confidence",
                            str(
                                product["trend_confidence"]
                            ).replace("_", " ").title(),
                        )

                    st.markdown(
                        "**Business Interpretation**"
                    )

                    st.write(
                        product["trend_statement"]
                    )

                    st.markdown(
                        "**Forecast Reliability**"
                    )

                    st.write(
                        product["reliability_rating"]
                        .replace("_", " ")
                        .title()
                        + " — "
                        + product["caution_statement"]
                    )

        # -----------------------------------------------------
        # SKIPPED PRODUCTS
        # -----------------------------------------------------

        if not skipped_products.empty:

            st.subheader(
                "⚠️ Products Not Forecasted"
            )

            st.warning(
                f"{len(skipped_products)} product(s) "
                "could not be forecasted."
            )

            skipped_display = skipped_products.copy()

            skipped_display.columns = [
                "Product",
                "Reason",
            ]

            st.dataframe(
                skipped_display,
                use_container_width=True,
                hide_index=True,
            )

    st.stop()


# ---------------------------------------------------------
# KPI CALCULATIONS
# ---------------------------------------------------------

kpis = calculate_kpis(df)

# ---------------------------------------------------------
# KPI CALCULATIONS
# ---------------------------------------------------------

kpis = calculate_kpis(df)


# ---------------------------------------------------------
# KPI CARDS
# ---------------------------------------------------------

st.subheader("📊 Business Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Revenue",
        f"Nu. {kpis['revenue']:,.0f}",
    )

with col2:

    st.metric(
        "Gross Profit",
        f"Nu. {kpis['profit']:,.0f}",
    )

with col3:

    st.metric(
        "Transactions",
        f"{kpis['transactions']:,}",
    )

with col4:

    st.metric(
        "Profit Margin",
        f"{kpis['profit_margin']:.2f}%",
    )


# ---------------------------------------------------------
# SECONDARY KPIs
# ---------------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Cost",
        f"Nu. {kpis['cost']:,.0f}",
    )

with col2:

    st.metric(
        "Average Order Value",
        f"Nu. {kpis['average_order_value']:,.0f}",
    )

with col3:

    st.metric(
        "Products Sold",
        f"{df['product_name'].nunique():,}",
    )


# ---------------------------------------------------------
# REVENUE TREND
# ---------------------------------------------------------

daily_sales = (
    df.groupby("date", as_index=False)
    .agg(
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
    )
)

fig_revenue = px.line(
    daily_sales,
    x="date",
    y="revenue",
    markers=True,
    title="Daily Revenue",
)

fig_revenue.update_layout(
    xaxis_title="Date",
    yaxis_title="Revenue (Nu.)",
)

with st.container(border=True, key="overview_visual_revenue"):
    st.subheader("📈 Revenue Trend")
    st.plotly_chart(fig_revenue, width="stretch")


# ---------------------------------------------------------
# PRODUCT & CATEGORY ANALYSIS
# ---------------------------------------------------------

col1, col2 = st.columns(2)


with col1.container(border=True, key="overview_visual_products"):

    st.subheader("🏆 Top Products")

    products = top_products(df)

    fig_products = px.bar(
        products.sort_values("revenue"),
        x="revenue",
        y="product_name",
        orientation="h",
        title="Top Products by Revenue",
    )

    st.plotly_chart(fig_products, width="stretch")


with col2.container(border=True, key="overview_visual_categories"):

    st.subheader("📦 Sales by Category")

    categories = sales_by_category(df)

    fig_categories = px.pie(
        categories,
        values="revenue",
        names="category",
        title="Revenue Distribution",
    )

    st.plotly_chart(fig_categories, width="stretch")


# ---------------------------------------------------------
# PRODUCT TABLE
# ---------------------------------------------------------

products_display = top_products(df)

products_display["revenue"] = (
    products_display["revenue"]
    .round(2)
)

products_display["profit"] = (
    products_display["profit"]
    .round(2)
)

with st.container(border=True, key="overview_visual_table"):
    st.subheader("📋 Product Performance")
    st.dataframe(products_display, width="stretch")


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Bhutan Business Intelligence AI — MVP v0.1"
)


