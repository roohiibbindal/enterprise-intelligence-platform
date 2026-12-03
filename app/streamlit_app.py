"""Enterprise Intelligence Platform: the analyst's web interface.

Start the API first (python scripts\\run_api.py), then: python scripts\\run_ui.py
The UI calls the API for everything; it loads no models itself.
"""

from __future__ import annotations

import streamlit as st

from eip.config import get_settings
from eip.ui.client import APIClient, APIError
from eip.ui.components import (
    brief_checks,
    chart_height,
    highlight_entities,
    reasons_chart,
    routing_chart,
)

st.set_page_config(
    page_title="Enterprise Intelligence Platform", page_icon=":material/insights:", layout="wide"
)

ROUTER_CHOICE = "Let the router decide"
COMPONENT_NAMES = {
    "risk_model": "Relief-risk model",
    "router": "Product router",
    "documents": "Documents",
    "llm": "LLM",
}
EXAMPLE = (
    "I disputed a {$450.00} charge on my credit card in XX/XX/XXXX because the merchant never "
    "delivered the item. The bank closed my dispute without any investigation, did not send me "
    "a written explanation, and is now charging interest on the disputed amount. I want the "
    "charge reversed and the interest refunded."
)
EXAMPLE_QUESTIONS = [
    "Can a debt collector call me at work?",
    "How long does a bank have to investigate an electronic transfer error?",
    "Can a bank charge overdraft fees on ATM withdrawals without my consent?",
]


# --------------------------------------------------------------------------------------
# Shared
# --------------------------------------------------------------------------------------
def client() -> APIClient:
    """API client (tests put a fake one in session_state)."""
    if "api_client" not in st.session_state:
        s = get_settings()
        st.session_state.api_client = APIClient(
            s.api_url, s.api_key.get_secret_value(), llm_timeout=s.llm_timeout_seconds + 30
        )
    return st.session_state.api_client


def call(fn, *args, **kwargs):
    """Run an API call; show the error and return None if it fails."""
    try:
        return fn(*args, **kwargs)
    except APIError as exc:
        st.error(str(exc), icon=":material/error:")
        return None


def model_info() -> dict | None:
    if "models" not in st.session_state:
        try:
            st.session_state.models = client().models()
        except APIError:
            return None
    return st.session_state.models


def sidebar() -> None:
    # A local tool has nothing to deploy: hide Streamlit's "Deploy" button.
    st.markdown(
        "<style>[data-testid='stAppDeployButton']{display:none}</style>", unsafe_allow_html=True
    )
    with st.sidebar:
        st.subheader("Connection")
        try:
            health = client().health()
            st.success(f"API online (v{health['version']})", icon=":material/check_circle:")
        except APIError as exc:
            st.error(str(exc), icon=":material/cloud_off:")
        st.caption(f"[API documentation]({client().base_url}/docs)")
        st.divider()
        st.caption(
            "Models assist an analyst; they do not decide cases. Relief probability is an "
            "estimate from past complaints, and answers must be checked against their sources."
        )


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def triage() -> None:
    st.title("Complaint triage")
    st.caption("Score a complaint, route it to a team, find its key facts and draft a brief.")

    info = model_info() or {}
    products = [ROUTER_CHOICE, *info.get("products", [])]
    if st.button("Use an example complaint", icon=":material/edit_note:"):
        st.session_state.narrative = EXAMPLE
    narrative = st.text_area(
        "Complaint narrative",
        key="narrative",
        height=180,
        placeholder="Paste the consumer's complaint text here.",
    )
    c1, c2, c3, c4 = st.columns([3, 3, 3, 1])
    product_choice = c1.selectbox("Product", products, help="Leave it to the router if unknown")
    issue = c2.text_input("Issue (optional)")
    company = c3.text_input("Company (optional)")
    state = c4.text_input("State", max_chars=2, help="Two-letter code, e.g. CA (optional)")
    st.caption(
        "Empty fields are scored as 'missing', which the model treats as information. "
        "Fill in what you know: the explanation below shows each field's effect."
    )

    if st.button(
        "Analyse", type="primary", icon=":material/analytics:", disabled=len(narrative.strip()) < 10
    ):
        api = client()
        with st.spinner("Running the models..."):
            routing = call(api.route, narrative)
            entities = call(api.entities, narrative)
            product = product_choice
            if product == ROUTER_CHOICE:
                product = routing["suggestions"][0]["product"] if routing else None
            record = {
                "narrative": narrative,
                "product": product,
                "issue": issue or None,
                "company": company or None,
                "state": state.strip().upper() or None,
            }
            risk = call(api.risk, record) if product else None
        st.session_state.triage = {
            "routing": routing,
            "entities": entities,
            "risk": risk,
            "product": product,
            "product_source": "router" if product_choice == ROUTER_CHOICE else "given",
            "issue": issue,
            "company": company,
            "narrative": narrative,
        }
        st.session_state.pop("brief", None)

    result = st.session_state.get("triage")
    if not result:
        return
    risk, routing, entities = result["risk"], result["routing"], result["entities"]

    st.divider()
    m1, m2, m3 = st.columns(3)
    if risk:
        m1.metric(
            "Relief probability",
            f"{100 * risk['probability']:.0f}%",
            help="Estimated chance the company gives monetary or non-monetary relief",
        )
        m2.metric(
            "Queue",
            "Priority review" if risk["flagged"] else "Standard",
            help=f"Flagged when the probability is at least {100 * risk['threshold']:.0f}%",
        )
    m3.metric(
        "Product",
        result["product"] or "unknown",
        help="Chosen by the router" if result["product_source"] == "router" else "Given",
    )

    left, right = st.columns([3, 2])
    with left:
        if risk and risk.get("reasons"):
            st.subheader("Why this score")
            st.altair_chart(
                reasons_chart(risk["reasons"]),
                width="stretch",
                height=chart_height(len(risk["reasons"])),
            )
            st.caption(
                "SHAP contributions for this complaint: red raises the probability, "
                "blue lowers it. They explain the model, not the merits of the case."
            )
    with right:
        if routing:
            st.subheader("Routing")
            st.altair_chart(
                routing_chart(routing["suggestions"]),
                width="stretch",
                height=chart_height(len(routing["suggestions"]), extra=60),
            )
    if entities:
        st.subheader("Key facts found")
        if entities["entities"]:
            st.markdown(
                highlight_entities(entities["text"], entities["entities"]), unsafe_allow_html=True
            )  # every piece of text is escaped first
        else:
            st.caption("No amounts, laws, account types or organizations found.")

    st.divider()
    st.subheader("Case brief")
    st.caption(
        "The LLM writes a draft from the model outputs above and the regulation "
        "passages. It takes about a minute on a laptop."
    )
    if st.button("Write case brief", icon=":material/description:"):
        with st.spinner("Writing the brief (local LLM)..."):
            st.session_state.brief = call(
                client().brief,
                result["narrative"],
                None if result["product_source"] == "router" else result["product"],
                result["issue"] or None,
                result["company"] or None,
            )
    brief = st.session_state.get("brief")
    if brief:
        if brief["mode"] == "template":
            st.info("No LLM is configured: this is a template brief from the model outputs.")
        st.markdown(brief["brief"].replace("\n", "  \n"))
        for warning in brief_checks(brief):
            st.warning(warning, icon=":material/rule:")
        with st.expander("Passages the brief could use"):
            for p in brief["passages"]:
                st.markdown(f"**[{p['n']}] {p['filename']}, {p['page_label']}**")
                st.caption(p["text"])


def ask() -> None:
    st.title("Ask the documents")
    st.caption(
        "Answers come only from your indexed documents, with a citation for every "
        "sentence. If the documents do not answer, the assistant says so."
    )
    history = st.session_state.setdefault("history", [])

    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, q in zip(cols, EXAMPLE_QUESTIONS, strict=True):
        if col.button(q, width="stretch"):
            st.session_state.pending_question = q
    question = st.chat_input("Ask a question about your documents")
    question = question or st.session_state.pop("pending_question", None)
    if question:
        with st.spinner("Searching and writing the answer..."):
            answer = call(client().ask, question)
        if answer:
            history.insert(0, answer)

    for item in history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.write(item["answer"])
            if item["unsupported"]:
                st.warning(
                    "This answer cites none of the passages: treat it as unverified.",
                    icon=":material/rule:",
                )
            if item["sources"]:
                st.caption(
                    "Sources: "
                    + "; ".join(
                        f"[{s['n']}] {s['filename']}, {s['page_label']}" for s in item["sources"]
                    )
                )
            meta = f"{item['seconds']:.0f} s"
            if item.get("model"):
                meta += f" · {item['model']}"
            with st.expander(f"Passages ({meta})"):
                for p in item["passages"]:
                    cited = " (cited)" if any(s["n"] == p["n"] for s in item["sources"]) else ""
                    st.markdown(f"**[{p['n']}] {p['filename']}, {p['page_label']}**{cited}")
                    st.caption(p["text"])


def documents() -> None:
    st.title("Documents")
    st.caption(
        "PDF, DOCX and TXT files the assistant answers from. Scanned PDFs without a "
        "text layer cannot be read."
    )
    uploads = st.file_uploader(
        "Add documents", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )
    if uploads and st.button("Index these files", type="primary", icon=":material/upload:"):
        for f in uploads:
            with st.spinner(f"Indexing {f.name}..."):
                result = call(client().upload, f.name, f.getvalue())
            if not result:
                continue
            if result["status"] == "added":
                st.success(f"{f.name}: {result['pages']} pages, {result['chunks']} chunks")
            elif result["status"] == "skipped":
                st.info(f"{f.name}: already indexed")
            else:
                st.error(f"{f.name}: {result.get('error')}")

    listing = call(client().documents)
    if not listing:
        return
    st.subheader(
        f"Indexed: {len(listing['documents'])} documents, {listing['total_chunks']:,} chunks"
    )
    if not listing["documents"]:
        st.info(
            "Nothing indexed yet. Upload files above, or run python scripts\\ingest_documents.py"
        )
        return
    st.dataframe(
        listing["documents"],
        width="stretch",
        hide_index=True,
        column_config={"doc_id": "ID", "filename": "File", "chunks": "Chunks", "pages": "Pages"},
    )
    with st.expander("Remove a document"):
        names = {f"{d['filename']} ({d['doc_id']})": d["doc_id"] for d in listing["documents"]}
        choice = st.selectbox("Document", list(names))
        removing = st.button("Remove from the index", icon=":material/delete:")
        if removing and call(client().delete, names[choice]):
            st.success(f"Removed {choice}")
            st.rerun()


def monitoring() -> None:
    st.title("Monitoring")
    st.caption(
        "Is the relief-risk model still fit for use? Drift and performance by period "
        "(from python scripts\\monitor.py) and live traffic through the API."
    )
    report = call(client().monitoring)
    if not report:
        return
    decision = report["windows"][-1]
    box = {"ok": st.success, "warn": st.warning, "alert": st.error}.get(decision["status"], st.info)
    box(f"**{decision['name']}:** {report['recommendation']}", icon=":material/insights:")

    m = decision.get("metrics") or {}
    c = st.columns(4)
    c[0].metric(
        "PR-AUC (newest complete data)",
        f"{m.get('pr_auc', 0):.3f}",
        delta=f"{m.get('pr_auc', 0) - (report['baseline_pr_auc'] or 0):+.3f} vs test",
        delta_color="normal",
    )
    c[1].metric("Score drift (PSI)", f"{decision['score_psi']:.3f}", help="Below 0.10 is stable")
    c[2].metric("Observed relief rate", f"{100 * m.get('base_rate', 0):.1f}%")
    c[3].metric(
        "Mean predicted",
        f"{100 * (m.get('base_rate', 0) - (decision['calibration_gap'] or 0)):.1f}%",
    )

    if decision["alerts"]:
        st.subheader("Alerts")
        for a in decision["alerts"]:
            (st.error if a["level"] == "alert" else st.warning)(
                f"**{a['check']}**: {a['detail']}", icon=":material/warning:"
            )

    st.subheader("By period")
    rows = [
        {
            "Period": w["name"],
            "Data": w["kind"],
            "Rows": w["rows"],
            "Volume": f"{100 * w['completeness']:.0f}%",
            "Status": w["status"],
            "Max input PSI": max(w["feature_psi"].values()),
            "Score PSI": w["score_psi"],
            "PR-AUC": (w["metrics"] or {}).get("pr_auc"),
        }
        for w in report["windows"]
    ]
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Max input PSI": st.column_config.NumberColumn(format="%.3f"),
            "Score PSI": st.column_config.NumberColumn(format="%.3f"),
            "PR-AUC": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption(
        "Provisional periods are incomplete in the source data (the CFPB publishes "
        "complaints after the company responds), so their alerts are informational."
    )

    st.subheader("Live API traffic")
    live = report["live"]
    if not live["records"]:
        st.info("No predictions logged yet. Use the app, or run python scripts\\replay_stream.py")
        return
    st.caption(
        f"{live['records']:,} logged results, {live['first'][:16]} to "
        f"{live['last'][:16]} UTC: " + ", ".join(f"{k} {v:,}" for k, v in live["by_kind"].items())
    )
    cols = st.columns(3)
    if "risk" in live:
        r = live["risk"]
        cols[0].metric("Relief scores served", f"{r['n']:,}")
        cols[1].metric(
            "Live score PSI",
            "n/a" if r["score_psi"] is None else f"{r['score_psi']:.3f}",
            help="Needs at least 500 scores (fewer give a noisy PSI)",
        )
        cols[2].metric("Flagged for review", f"{100 * r['flagged_share']:.0f}%")
    if "ask" in live:
        a = live["ask"]
        cols = st.columns(3)
        cols[0].metric("Questions answered", f"{a['n']:,}")
        cols[1].metric("Refused", f"{100 * a['refused']:.0f}%")
        cols[2].metric("Without citation", f"{100 * a['unsupported']:.0f}%")
    for a in live["alerts"]:
        st.warning(f"**{a['check']}**: {a['detail']}", icon=":material/warning:")


def status() -> None:
    st.title("System status")
    check = st.toggle("Also check the LLM (slower)", value=True)
    ready = call(client().ready, check_llm=check)
    if ready:
        if ready["ready"]:
            st.success("All components are available.", icon=":material/check_circle:")
        for name, comp in ready["components"].items():
            icon = ":material/check_circle:" if comp["available"] else ":material/error:"
            (st.success if comp["available"] else st.warning)(
                f"**{COMPONENT_NAMES.get(name, name)}**: {comp['detail']}", icon=icon
            )

    info = model_info()
    if not info:
        return
    st.subheader("Model card")
    risk, router = info.get("risk_model"), info.get("router")
    if risk:
        t = risk["test_metrics"]
        st.markdown(
            f"**Relief-risk model:** `{risk['model_name']}`, trained "
            f"{(risk['trained_at_utc'] or '')[:10]}"
        )
        c = st.columns(4)
        c[0].metric(
            "Test PR-AUC",
            f"{t.get('pr_auc', 0):.3f}",
            help=f"Base rate {t.get('base_rate', 0):.3f}: what a random model scores",
        )
        c[1].metric("Test ROC-AUC", f"{t.get('roc_auc', 0):.3f}")
        c[2].metric("Recall at threshold", f"{100 * t.get('recall', 0):.0f}%")
        c[3].metric("Flagged share", f"{100 * t.get('flagged_share', 0):.0f}%")
    if router:
        st.markdown(f"**Product router:** `{router['model_name']}`")
        c = st.columns(4)
        c[0].metric("Test macro-F1", f"{router['test_macro_f1'] or 0:.3f}")
        c[1].metric("Test accuracy", f"{100 * (router['test_accuracy'] or 0):.1f}%")
    st.markdown(
        f"**LLM:** `{info.get('llm_model') or 'none'}` · "
        f"**Embeddings:** `{info['embedding_model']}`"
    )


# --------------------------------------------------------------------------------------
sidebar()
page = st.navigation(
    [
        st.Page(triage, title="Complaint triage", icon=":material/assignment:", default=True),
        st.Page(ask, title="Ask the documents", icon=":material/forum:"),
        st.Page(documents, title="Documents", icon=":material/folder:"),
        st.Page(monitoring, title="Monitoring", icon=":material/insights:"),
        st.Page(status, title="System status", icon=":material/monitor_heart:"),
    ]
)
page.run()
