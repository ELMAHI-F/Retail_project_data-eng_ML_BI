"""
Retail AI Assistant — Gradio-based chat interface that answers questions about
the Olist retail dataset and the late-delivery prediction model.

Features:
  - Natural language Q&A over PostgreSQL warehouse (or DuckDB fallback)
  - Late-delivery risk lookup by order ID
  - Business KPIs summarised on demand
  - Seller / product / route insights

Environment variables:
  WAREHOUSE_HOST      PostgreSQL host (default: localhost)
  WAREHOUSE_PORT      PostgreSQL port (default: 5433)
  DUCKDB_PATH         Local DuckDB path as fallback (default: warehouse.duckdb)
  GEMINI_API_KEY      Gemini API key for full AI-powered Q&A
  PORT                Port to serve Gradio on (default: 7860)

Run:
  python app/ai_assistant.py

Then open http://localhost:7860 in your browser.
"""

import os
import re
import textwrap
import warnings
from pathlib import Path

import gradio as gr
import pandas as pd

warnings.filterwarnings("ignore")

# ── Gemini setup ──────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import google.generativeai as genai
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        USE_GEMINI = True
    else:
        USE_GEMINI = False
        print("ℹ GEMINI_API_KEY not set – running in rule-based fallback mode.")
except ImportError:
    USE_GEMINI = False
    print("ℹ google-generativeai not installed – running in rule-based fallback mode.")

_GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_gemini_model = None


# ── Database connection: PostgreSQL first, DuckDB fallback ────────────────────
_HOST = os.getenv("WAREHOUSE_HOST", "localhost")
_PORT = os.getenv("WAREHOUSE_PORT", "5433")
_ROOT = Path(__file__).parent.parent
_DB_PATH = os.getenv("DUCKDB_PATH", str(_ROOT / "warehouse.duckdb"))

def _format_df(df: pd.DataFrame) -> str:
    if df.empty:
        return "*(query returned no rows)*"
    display = df.head(20)
    try:
        return display.to_markdown(index=False)
    except Exception:
        return f"```\n{display.to_string(index=False)}\n```"


def _run_sql(sql: str) -> str:
    """Execute SQL against PostgreSQL; fall back to DuckDB only on connection errors."""
    from sqlalchemy import create_engine
    from sqlalchemy.exc import OperationalError

    try:
        engine = create_engine(
            f"postgresql+psycopg2://retail:retail@{_HOST}:{_PORT}/retail",
            pool_pre_ping=True,
            connect_args={"connect_timeout": 5},
        )
        try:
            with engine.connect() as conn:
                df = pd.read_sql(sql, conn)
            return _format_df(df)
        finally:
            engine.dispose()
    except OperationalError as conn_err:
        # Only fall back to DuckDB when PostgreSQL itself cannot be reached
        try:
            import duckdb
            con = duckdb.connect(_DB_PATH, read_only=True)
            df = con.execute(sql).df()
            con.close()
            return _format_df(df)
        except Exception as duck_err:
            return f"⚠️ Database connection error (PostgreSQL: `{conn_err}`; DuckDB: `{duck_err}`)"
    except Exception as sql_err:
        return f"⚠️ SQL error: `{sql_err}`"


# ── Schema introspection (cached at startup) ──────────────────────────────────
_DB_LABEL = f"PostgreSQL ({_HOST}:{_PORT}/retail)"

def _fetch_schema() -> str:
    global _DB_LABEL
    try:
        from sqlalchemy import create_engine, inspect
        engine = create_engine(
            f"postgresql+psycopg2://retail:retail@{_HOST}:{_PORT}/retail",
            pool_pre_ping=True, connect_args={"connect_timeout": 5},
        )
        insp = inspect(engine)
        lines = ["Available tables:"]
        for schema in ("raw", "staging", "marts"):
            try:
                for tbl in insp.get_table_names(schema=schema) + insp.get_view_names(schema=schema):
                    cols = insp.get_columns(tbl, schema=schema)
                    col_str = ", ".join(f"{c['name']} ({str(c['type'])})" for c in cols[:12])
                    lines.append(f"  {schema}.{tbl}: {col_str}")
            except Exception:
                pass
        engine.dispose()
        _DB_LABEL = f"PostgreSQL ({_HOST}:{_PORT}/retail)"
        return "\n".join(lines) if len(lines) > 1 else "(Schema load failed)"
    except Exception as e:
        _DB_LABEL = f"DuckDB fallback ({_DB_PATH})"
        return f"(Could not load PostgreSQL schema: {e})"


SCHEMA_INFO = _fetch_schema()

SYSTEM_PROMPT = textwrap.dedent(f"""
You are a friendly, expert Retail Data Analyst AI assistant for the Olist Brazilian
e-commerce dataset. You answer questions about sales, deliveries, customers,
sellers, products, and the late-delivery prediction model.

DATABASE SCHEMA:
{SCHEMA_INFO}

GUIDELINES:
1. When a question requires data, generate a standard PostgreSQL-compatible SQL query
   wrapped in a ```sql ... ``` code block. Keep queries concise and efficient.
   IMPORTANT: In PostgreSQL, cast float/double precision values to ::numeric before
   calling ROUND(x::numeric, 2).
2. Do not invent numbers before the SQL runs; explain what the query computes and
   the system will automatically execute your SQL block and show the result table.
3. For late-delivery risk, check the marts.pred_late_risk table using the exact
   columns shown in the schema above (e.g. order_id, late_probability, y_true, model_name).
4. If a question is out of scope, say so politely.
5. Prefer aggregated insights. Limit raw result rows to 20 unless asked otherwise.
6. Use emojis sparingly to keep the tone approachable.
""").strip()

if USE_GEMINI:
    _gemini_model = genai.GenerativeModel(
        _GEMINI_MODEL_NAME,
        system_instruction=SYSTEM_PROMPT,
    )



# ── Regex to extract SQL blocks from LLM responses ───────────────────────────
_SQL_RE = re.compile(r"```sql\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


# ── Pre-canned quick answers (rule-based, no LLM) ────────────────────────────
def _quick_answer(question: str):
    q = question.lower().strip()

    # Order-specific risk lookup (e.g. "order abc123" or 32-char hex order_id)
    m_order = re.search(r"\border\s+([a-z0-9_-]+)", q)
    if ("risk" in q or "late" in q) and m_order and m_order.group(1) not in {"is", "was", "placed", "for", "by"}:
        oid = m_order.group(1)
        sql = (
            "SELECT order_id, order_date::date AS order_date, "
            "ROUND((late_probability * 100)::numeric, 1) AS late_risk_pct, "
            "y_true AS actual_late, model_name "
            f"FROM marts.pred_late_risk WHERE order_id = '{oid}'"
        )
        res = _run_sql(sql)
        if "no rows" in res:
            sample = _run_sql(
                "SELECT order_id, ROUND((late_probability * 100)::numeric, 1) AS late_risk_pct, "
                "y_true AS actual_late FROM marts.pred_late_risk "
                "ORDER BY late_probability DESC LIMIT 5"
            )
            return f"Order `{oid}` was not found in `marts.pred_late_risk`.\n\nTop 5 highest-risk orders you can look up:\n\n{sample}"
        return f"**Order risk lookup** (`{oid}`):\n\n{res}"

    rules = [
        (["seller state", "seller states"], "Late rate by seller state (min 50 orders)", (
            "SELECT seller_state, COUNT(*) AS orders, "
            "ROUND((100.0 * AVG(label_is_late))::numeric, 2) AS late_rate_pct "
            "FROM marts.ml_late_features "
            "GROUP BY seller_state HAVING COUNT(*) >= 50 "
            "ORDER BY late_rate_pct DESC LIMIT 15"
        )),
        (["route", "routes"], "Most risky routes (seller → customer state, min 50 orders)", (
            "SELECT seller_state || ' -> ' || customer_state AS route, COUNT(*) AS orders, "
            "ROUND((100.0 * AVG(label_is_late))::numeric, 2) AS late_rate_pct "
            "FROM marts.ml_late_features "
            "GROUP BY seller_state, customer_state HAVING COUNT(*) >= 50 "
            "ORDER BY late_rate_pct DESC LIMIT 15"
        )),
        (["month by month", "monthly", "changed month"], "Monthly late delivery rate", (
            "SELECT TO_CHAR(DATE_TRUNC('month', order_date), 'YYYY-MM') AS month, "
            "COUNT(*) AS orders, "
            "ROUND((100.0 * AVG(is_late))::numeric, 2) AS late_rate_pct "
            "FROM marts.fct_orders WHERE is_late IS NOT NULL "
            "GROUP BY 1 ORDER BY 1"
        )),
        (["review score", "review"], "Average review score: late vs on-time orders", (
            "SELECT CASE WHEN is_late = 1 THEN 'Late' ELSE 'On-time' END AS delivery_status, "
            "COUNT(*) AS orders, "
            "ROUND(AVG(review_score)::numeric, 2) AS avg_review_score "
            "FROM marts.fct_orders WHERE is_late IS NOT NULL AND review_score IS NOT NULL "
            "GROUP BY 1 ORDER BY avg_review_score DESC"
        )),
        (["2017", "2018", "by year", "yearly"], "Orders and revenue by year", (
            "SELECT EXTRACT(YEAR FROM order_date)::int AS year, "
            "COUNT(*) AS orders, "
            "ROUND(SUM(items_revenue)::numeric, 2) AS items_revenue "
            "FROM marts.fct_orders GROUP BY 1 ORDER BY 1"
        )),
        (["categor", "top 10 product"], "Top 10 product categories by revenue", (
            "SELECT COALESCE(p.category, 'unknown') AS category, "
            "COUNT(DISTINCT oi.order_id) AS orders, "
            "ROUND(SUM(oi.price)::numeric, 2) AS revenue "
            "FROM marts.fct_order_items oi "
            "LEFT JOIN marts.dim_product p ON oi.product_id = p.product_id "
            "GROUP BY 1 ORDER BY revenue DESC LIMIT 10"
        )),
        (["highest risk", "customers at", "risky orders"], "Highest late-risk orders & customer states", (
            "SELECT p.order_id, c.customer_state, "
            "ROUND((p.late_probability * 100)::numeric, 1) AS late_risk_pct, "
            "p.y_true AS actual_late, p.model_name "
            "FROM marts.pred_late_risk p "
            "JOIN marts.fct_orders f ON p.order_id = f.order_id "
            "JOIN marts.dim_customer c ON f.customer_id = c.customer_id "
            "ORDER BY p.late_probability DESC LIMIT 15"
        )),
        (["feature", "important", "predicting"], "Model summary & top late-delivery drivers", (
            "SELECT model_name, COUNT(*) AS scored_orders, "
            "ROUND((100.0 * AVG(y_true))::numeric, 2) AS actual_late_pct, "
            "ROUND((100.0 * AVG(late_probability))::numeric, 2) AS avg_pred_prob_pct "
            "FROM marts.pred_late_risk GROUP BY model_name"
        )),
        (["late rate", "late delivery rate", "overall late"], "Overall late delivery rate", (
            "SELECT COUNT(*) AS delivered_orders, SUM(is_late) AS late_orders, "
            "ROUND((100.0 * AVG(is_late))::numeric, 2) AS late_rate_pct "
            "FROM marts.fct_orders WHERE is_late IS NOT NULL"
        )),
        (["top seller", "best seller"], "Top 10 sellers by orders", (
            "SELECT oi.seller_id, s.seller_state, COUNT(DISTINCT oi.order_id) AS orders, "
            "ROUND(SUM(oi.price)::numeric, 2) AS revenue "
            "FROM marts.fct_order_items oi "
            "LEFT JOIN marts.dim_seller s ON oi.seller_id = s.seller_id "
            "GROUP BY oi.seller_id, s.seller_state ORDER BY orders DESC LIMIT 10"
        )),
        (["total orders", "how many orders"], "Total orders", (
            "SELECT COUNT(*) AS total_orders, "
            "COUNT(*) FILTER (WHERE order_status = 'delivered') AS delivered_orders "
            "FROM marts.fct_orders"
        )),
        (["revenue", "sales"], "Total revenue", (
            "SELECT ROUND(SUM(items_revenue)::numeric, 2) AS total_items_revenue, "
            "ROUND(SUM(freight)::numeric, 2) AS total_freight, "
            "ROUND(SUM(paid)::numeric, 2) AS total_paid, "
            "COUNT(*) AS total_orders "
            "FROM marts.fct_orders"
        )),
    ]

    for keywords, title, sql in rules:
        if any(kw in q for kw in keywords):
            result = _run_sql(sql)
            return f"**{title}:**\n\n{result}"
    return None


# ── LLM call ─────────────────────────────────────────────────────────────────
def _call_llm(history_messages: list[dict]) -> str:
    if not USE_GEMINI:
        return (
            "🤖 I'm running in **rule-based mode** (no Gemini API key found).\n\n"
            "I can answer basic questions like:\n"
            "- *What is the overall late rate?*\n"
            "- *How many total orders are there?*\n"
            "- *What is the total revenue?*\n\n"
            "To unlock full AI-powered Q&A, set the `GEMINI_API_KEY` environment "
            "variable and restart."
        )

    # Build Gemini chat history in a single pass (only send the latest user message)
    gemini_history = []
    for msg in history_messages[:-1]:
        role = "user" if msg["role"] == "user" else "model"
        gemini_history.append({"role": role, "parts": [msg["content"]]})

    try:
        chat_session = _gemini_model.start_chat(history=gemini_history)
        response = chat_session.send_message(history_messages[-1]["content"])
        return response.text if response else "*(no response)*"
    except Exception as e:
        fallback = _quick_answer(history_messages[-1]["content"])
        if fallback:
            return f"*(Gemini API unavailable: `{e}` — using built-in query)*\n\n{fallback}"
        return f"⚠️ Gemini API error: `{e}`"


# ── Core chat function ────────────────────────────────────────────────────────
def chat(user_message: str, history: list[list[str]]):
    """
    Main chat handler called by Gradio.
    history: list of [user_msg, bot_msg] pairs.
    """
    if not user_message.strip():
        yield history, ""
        return

    # Build message list
    messages = []
    for user, bot in history:
        messages.append({"role": "user",    "content": user})
        messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": user_message})

    # 1. Try rule-based quick answer
    quick = _quick_answer(user_message)
    if quick and not USE_GEMINI:
        history = history + [[user_message, quick]]
        yield history, ""
        return

    # 2. Call LLM
    bot_response = _call_llm(messages)

    # 3. If the LLM returned SQL, execute it and append the results
    sql_matches = _SQL_RE.findall(bot_response)
    if sql_matches:
        result_blocks = []
        for sql in sql_matches:
            result_blocks.append(f"\n\n**Query result:**\n\n{_run_sql(sql.strip())}")
        bot_response += "".join(result_blocks)

    history = history + [[user_message, bot_response]]
    yield history, ""


# ── Gradio UI ─────────────────────────────────────────────────────────────────
def _build_ui():
    with gr.Blocks(
        title="🛒 Retail AI Assistant",
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css="""
            #chatbot { height: 520px; }
            .header { text-align: center; padding: 1rem; }
        """,
    ) as demo:
        gr.HTML("""
            <div class='header'>
                <h1>🛒 Retail AI Assistant</h1>
                <p style='color:#555'>Ask anything about sales, deliveries,
                customers, sellers, products, or the late-delivery prediction model.</p>
            </div>
        """)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(elem_id="chatbot", label="Chat")
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask a question…",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("Send ➤", variant="primary", scale=1)
                clear_btn = gr.Button("🗑 Clear conversation")

            with gr.Column(scale=1):
                gr.Markdown("### 💡 Example questions")
                examples = [
                    "What is the overall late delivery rate?",
                    "Which seller states have the highest late rate?",
                    "Show me the top 10 product categories by revenue.",
                    "What is the late delivery risk for order abc123?",
                    "Which routes (seller → customer state) are most risky?",
                    "How has the late rate changed month by month?",
                    "What features are most important for predicting late delivery?",
                    "How many orders were placed in 2017 vs 2018?",
                    "What is the average review score for late vs on-time orders?",
                    "Show me customers at the highest risk of receiving a late order.",
                ]
                for ex in examples:
                    gr.Button(ex, size="sm").click(
                        fn=lambda x=ex: x,
                        outputs=msg_box,
                    )

        # Status bar
        status = gr.Markdown(
            f"**Status:** {'🟢 Gemini AI active' if USE_GEMINI else '🟡 Rule-based mode (set GEMINI_API_KEY)'} "
            f"| DB: `{_DB_LABEL}`"
        )

        # Wire up events
        send_btn.click(
            fn=chat,
            inputs=[msg_box, chatbot],
            outputs=[chatbot, msg_box],
        )
        msg_box.submit(
            fn=chat,
            inputs=[msg_box, chatbot],
            outputs=[chatbot, msg_box],
        )
        clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg_box])

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo = _build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share=False,
        show_error=True,
    )
