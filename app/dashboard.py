import duckdb
import streamlit as st

con = duckdb.connect("warehouse.duckdb", read_only=True)
df = con.sql("select * from main_marts.fct_daily_revenue order by order_date").df()

st.title("Retail overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total revenue", f"{df.revenue.sum():,.0f}")
c2.metric("Orders", f"{df.orders.sum():,}")
c3.metric("Avg order value", f"{df.revenue.sum() / df.orders.sum():,.2f}")

st.subheader("Daily revenue")
st.line_chart(df.set_index("order_date")["revenue"])