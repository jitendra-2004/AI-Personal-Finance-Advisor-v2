from __future__ import annotations

from math import isfinite
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ai_helper import GeminiFinanceHelper
from auth_helper import authenticate_user, normalize_username, register_user
from calculators import (
    TaxBreakdown,
    calculate_dashboard_metrics,
    compare_tax_regimes,
    estimate_monthly_epf_contribution,
    normalize_debts,
    project_retirement_corpus,
    simulate_debt_payoff,
)
from storage_helper import load_json_file_with_status, save_json_file


st.set_page_config(
    page_title="AI Personal Finance Advisor (India)",
    page_icon="Rs",
    layout="wide",
)

DATA_ROOT = Path(__file__).resolve().parent / "local_data"
PROFILES_DIR = DATA_ROOT / "profiles"
PROFILE_KEYS = [
    "age",
    "monthly_income",
    "monthly_expenses",
    "basic_salary",
    "total_debt",
    "current_investments",
    "risk_tolerance",
]
RISK_TOLERANCE_OPTIONS = ["Conservative", "Balanced", "Growth"]
LEGACY_USER_DATA_PATH = Path(__file__).resolve().parent / "user_data.json"
PERSISTED_STATE_KEYS = [
    "age",
    "monthly_income",
    "monthly_expenses",
    "basic_salary",
    "current_investments",
    "risk_tolerance",
    "debts_df",
    "extra_monthly_payment",
    "retirement_current_epf_balance",
    "retirement_monthly_epf",
    "retirement_target_age",
    "retirement_inflation",
    "retirement_market_return",
    "retirement_monthly_sip",
    "tax_annual_income",
    "tax_is_salaried",
    "tax_80c",
    "tax_80d",
    "tax_24b",
    "tax_80ccd_1b",
]
DEBT_COLUMNS = ["Name", "Balance", "Interest Rate", "Min Payment"]
MAX_CURRENCY_INPUT = 1_000_000_000.0
MAX_DEDUCTION_INPUT = 100_000_000.0


def get_user_data_path(username: str) -> Path:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = normalize_username(username)
    if not safe_name:
        safe_name = "default"
    return PROFILES_DIR / f"{safe_name}_data.json"


def get_authenticated_username() -> str | None:
    username = st.session_state.get("auth_user")
    return str(username) if username else None


def get_active_user_data_path(username: str | None = None) -> Path:
    active_username = username or get_authenticated_username() or "default"
    return get_user_data_path(active_username)


def get_load_user_data_path(username: str | None = None) -> Path:
    active_username = username or get_authenticated_username() or "default"
    active_path = get_active_user_data_path(active_username)
    current_user = normalize_username(active_username)
    if active_path.exists():
        return active_path
    legacy_account_path = Path(__file__).resolve().parent / f"{current_user}_data.json"
    if current_user and legacy_account_path.exists():
        return legacy_account_path
    if current_user in {"", "guest", "default"} and LEGACY_USER_DATA_PATH.exists():
        return LEGACY_USER_DATA_PATH
    return active_path


def format_inr(value: float, decimals: int = 0) -> str:
    amount = float(value or 0.0)
    sign = "-" if amount < 0 else ""
    absolute_amount = abs(amount)
    whole_part, _, fraction_part = f"{absolute_amount:.{decimals}f}".partition(".")

    if len(whole_part) > 3:
        last_three = whole_part[-3:]
        remaining = whole_part[:-3]
        groups: list[str] = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        whole_part = ",".join(groups + [last_three])

    if decimals > 0:
        return f"{sign}INR {whole_part}.{fraction_part}"
    return f"{sign}INR {whole_part}"


def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #f7f6f2;
            --panel: #ffffff;
            --accent: #0e7490;
            --text: #14213d;
            --muted: #526071;
            --border: #d7dee5;
        }
        .stApp {
            background:
                radial-gradient(circle at top right, #dff7fb 0%, rgba(223, 247, 251, 0) 30%),
                linear-gradient(180deg, #fcfcfa 0%, var(--bg) 100%);
            color: var(--text);
        }
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        h1, h2, h3 {
            color: var(--text);
            letter-spacing: -0.02em;
        }
        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        div[data-testid="stMetricLabel"] {
            color: var(--muted);
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            font-size: clamp(1.25rem, 2vw, 2rem);
            line-height: 1.15;
            white-space: normal;
            overflow-wrap: anywhere;
        }
        div[data-testid="stSidebar"] {
            background: #f3f8fb;
            border-left: 1px solid var(--border);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid var(--border);
            border-radius: 12px 12px 0 0;
            padding: 0.75rem 1rem;
        }
        .stTabs [aria-selected="true"] {
            border-bottom-color: transparent;
            box-shadow: inset 0 2px 0 var(--accent);
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        div[data-testid="stDataFrame"] {
            border-radius: 14px;
        }
        input, textarea {
            text-overflow: clip !important;
        }
        .advisor-panel {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.04);
        }
        .small-note {
            color: var(--muted);
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def default_debts_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Name": "Credit Card",
                "Balance": 75000.0,
                "Interest Rate": 36.0,
                "Min Payment": 5000.0,
            },
            {
                "Name": "Personal Loan",
                "Balance": 250000.0,
                "Interest Rate": 15.0,
                "Min Payment": 8500.0,
            },
        ]
    )


def default_finance_state() -> dict[str, object]:
    return {
        "age": 30,
        "monthly_income": 100000.0,
        "monthly_expenses": 55000.0,
        "basic_salary": 50000.0,
        "total_debt": 325000.0,
        "current_investments": 500000.0,
        "risk_tolerance": "Balanced",
        "chat_history": [],
        "debts_df": default_debts_dataframe(),
        "extra_monthly_payment": 5000.0,
        "retirement_current_epf_balance": 0.0,
        "retirement_monthly_epf": 6000.0,
        "retirement_epf_auto_value": 6000.0,
        "retirement_target_age": 60,
        "retirement_inflation": 6.0,
        "retirement_market_return": 12.0,
        "retirement_monthly_sip": 15000.0,
        "tax_annual_income": 1200000.0,
        "tax_auto_annual_income": 1200000.0,
        "tax_is_salaried": True,
        "tax_80c": 150000.0,
        "tax_80d": 25000.0,
        "tax_24b": 0.0,
        "tax_80ccd_1b": 0.0,
    }


def _clone_default_value(value: object) -> object:
    if isinstance(value, pd.DataFrame):
        return value.copy(deep=True)
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    return value


def validate_number(
    value: object,
    *,
    default: float = 0.0,
    minimum: float = 0.0,
    maximum: float = MAX_CURRENCY_INPUT,
) -> float:
    try:
        cleaned = float(value)
    except (TypeError, ValueError):
        return default

    if not isfinite(cleaned):
        return default
    return min(max(cleaned, minimum), maximum)


def validate_integer(
    value: object,
    *,
    default: int = 0,
    minimum: int = 0,
    maximum: int = 100,
) -> int:
    cleaned = validate_number(
        value,
        default=float(default),
        minimum=float(minimum),
        maximum=float(maximum),
    )
    return int(round(cleaned))


def sanitize_chat_history(raw_history: object) -> list[dict[str, str]]:
    if not isinstance(raw_history, list):
        return []

    sanitized_history: list[dict[str, str]] = []
    for entry in raw_history[-25:]:
        if not isinstance(entry, dict):
            continue
        role = "user" if entry.get("role") == "user" else "assistant"
        content = str(entry.get("content", "")).strip()
        if content:
            sanitized_history.append({"role": role, "content": content})
    return sanitized_history


def sanitize_debts_dataframe(raw_value: object) -> pd.DataFrame:
    if isinstance(raw_value, pd.DataFrame):
        working_df = raw_value.copy(deep=True)
    else:
        try:
            working_df = pd.DataFrame(raw_value)
        except Exception:
            return default_debts_dataframe()

    if working_df.empty:
        return pd.DataFrame(columns=DEBT_COLUMNS)

    row_count = len(working_df.index)
    sanitized_df = pd.DataFrame(index=range(row_count))

    if "Name" in working_df.columns:
        name_series = working_df["Name"]
    else:
        name_series = pd.Series([""] * row_count)
    sanitized_df["Name"] = name_series.fillna("").astype(str).str.strip()

    for column in DEBT_COLUMNS[1:]:
        if column in working_df.columns:
            source = working_df[column]
        else:
            source = pd.Series([0.0] * row_count)
        sanitized_df[column] = (
            pd.to_numeric(source, errors="coerce")
            .fillna(0.0)
            .clip(lower=0.0, upper=MAX_CURRENCY_INPUT)
            .astype(float)
        )

    return sanitized_df[DEBT_COLUMNS]


def initialize_session_state() -> None:
    defaults = {
        "auth_user": None,
        "_auth_notice": "",
        "_pending_login_user": None,
        "_pending_logout": False,
        **default_finance_state(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = _clone_default_value(value)


def reset_finance_state() -> None:
    for key, value in default_finance_state().items():
        st.session_state[key] = _clone_default_value(value)
    for transient_key in (
        "_pending_profile_payload",
        "_pending_profile_source_name",
        "_pending_profile_notice_level",
        "_pending_profile_notice_message",
        "_profile_load_notice",
        "_profile_warning_notice",
    ):
        st.session_state.pop(transient_key, None)


def sanitize_profile_state() -> None:
    st.session_state["age"] = validate_integer(st.session_state.get("age"), default=30, minimum=0, maximum=100)
    st.session_state["monthly_income"] = validate_number(st.session_state.get("monthly_income"), default=0.0)
    st.session_state["monthly_expenses"] = validate_number(st.session_state.get("monthly_expenses"), default=0.0)
    st.session_state["basic_salary"] = validate_number(st.session_state.get("basic_salary"), default=0.0)
    st.session_state["total_debt"] = validate_number(st.session_state.get("total_debt"), default=0.0)
    st.session_state["current_investments"] = validate_number(st.session_state.get("current_investments"), default=0.0)
    st.session_state["chat_history"] = sanitize_chat_history(st.session_state.get("chat_history"))
    st.session_state["debts_df"] = sanitize_debts_dataframe(st.session_state.get("debts_df"))
    st.session_state["extra_monthly_payment"] = validate_number(
        st.session_state.get("extra_monthly_payment"),
        default=0.0,
    )
    st.session_state["retirement_current_epf_balance"] = validate_number(
        st.session_state.get("retirement_current_epf_balance"),
        default=0.0,
    )
    st.session_state["retirement_monthly_epf"] = validate_number(
        st.session_state.get("retirement_monthly_epf"),
        default=0.0,
    )
    st.session_state["retirement_epf_auto_value"] = validate_number(
        st.session_state.get("retirement_epf_auto_value"),
        default=0.0,
    )
    st.session_state["retirement_target_age"] = validate_integer(
        st.session_state.get("retirement_target_age"),
        default=max(60, st.session_state["age"]),
        minimum=st.session_state["age"],
        maximum=100,
    )
    st.session_state["retirement_inflation"] = validate_number(
        st.session_state.get("retirement_inflation"),
        default=6.0,
        minimum=-5.0,
        maximum=20.0,
    )
    st.session_state["retirement_market_return"] = validate_number(
        st.session_state.get("retirement_market_return"),
        default=12.0,
        minimum=-20.0,
        maximum=30.0,
    )
    st.session_state["retirement_monthly_sip"] = validate_number(
        st.session_state.get("retirement_monthly_sip"),
        default=0.0,
    )
    st.session_state["tax_annual_income"] = validate_number(st.session_state.get("tax_annual_income"), default=0.0)
    st.session_state["tax_auto_annual_income"] = validate_number(
        st.session_state.get("tax_auto_annual_income"),
        default=0.0,
    )
    st.session_state["tax_80c"] = validate_number(
        st.session_state.get("tax_80c"),
        default=0.0,
        maximum=MAX_DEDUCTION_INPUT,
    )
    st.session_state["tax_80d"] = validate_number(
        st.session_state.get("tax_80d"),
        default=0.0,
        maximum=MAX_DEDUCTION_INPUT,
    )
    st.session_state["tax_24b"] = validate_number(
        st.session_state.get("tax_24b"),
        default=0.0,
        maximum=MAX_DEDUCTION_INPUT,
    )
    st.session_state["tax_80ccd_1b"] = validate_number(
        st.session_state.get("tax_80ccd_1b"),
        default=0.0,
        maximum=MAX_DEDUCTION_INPUT,
    )
    st.session_state["tax_is_salaried"] = bool(st.session_state.get("tax_is_salaried"))
    if st.session_state.get("risk_tolerance") not in RISK_TOLERANCE_OPTIONS:
        st.session_state["risk_tolerance"] = "Balanced"


def sync_epf_estimate_with_basic_salary() -> None:
    current_estimate = estimate_monthly_epf_contribution(float(st.session_state["basic_salary"]))
    previous_auto_value = float(st.session_state.get("retirement_epf_auto_value", 0.0) or 0.0)
    current_epf_value = float(st.session_state.get("retirement_monthly_epf", 0.0) or 0.0)
    if abs(current_epf_value - previous_auto_value) < 0.01:
        st.session_state["retirement_monthly_epf"] = current_estimate
    st.session_state["retirement_epf_auto_value"] = current_estimate


def sync_salaried_status() -> None:
    st.session_state["tax_is_salaried"] = float(st.session_state.get("basic_salary", 0.0) or 0.0) > 0


def sync_tax_annual_income_with_profile() -> None:
    current_estimate = max(float(st.session_state["monthly_income"]) * 12.0, 0.0)
    previous_auto_value = float(st.session_state.get("tax_auto_annual_income", 0.0) or 0.0)
    current_tax_value = float(st.session_state.get("tax_annual_income", 0.0) or 0.0)
    if abs(current_tax_value - previous_auto_value) < 0.01:
        st.session_state["tax_annual_income"] = current_estimate
    st.session_state["tax_auto_annual_income"] = current_estimate


def default_profile_payload() -> dict[str, object]:
    defaults = default_finance_state()
    payload: dict[str, object] = {}
    for key in PERSISTED_STATE_KEYS:
        value = _clone_default_value(defaults[key])
        if key == "debts_df":
            payload[key] = sanitize_debts_dataframe(value).fillna("").to_dict(orient="records")
        elif key == "tax_is_salaried":
            payload[key] = bool(value)
        else:
            payload[key] = value
    return payload


def build_profile_payload_from_session() -> dict[str, object]:
    payload = default_profile_payload()
    for key in PERSISTED_STATE_KEYS:
        value = st.session_state.get(key, payload.get(key))
        if key == "debts_df":
            payload[key] = sanitize_debts_dataframe(value).fillna("").to_dict(orient="records")
        elif key == "tax_is_salaried":
            payload[key] = bool(value)
        else:
            payload[key] = value
    return payload


def merge_profile_payload(raw_payload: object) -> dict[str, object]:
    merged = default_profile_payload()
    if not isinstance(raw_payload, dict):
        return merged

    for key in PERSISTED_STATE_KEYS:
        if key not in raw_payload:
            continue
        if key == "debts_df":
            merged[key] = sanitize_debts_dataframe(raw_payload.get(key, merged[key])).fillna("").to_dict(orient="records")
        elif key == "tax_is_salaried":
            merged[key] = bool(raw_payload.get(key))
        else:
            merged[key] = raw_payload[key]
    return merged


def load_profile_payload_for_user(username: str | None = None) -> dict[str, object]:
    resolved_username = username or get_authenticated_username() or "default"
    user_data_path = get_load_user_data_path(resolved_username)
    default_payload = default_profile_payload()
    status, raw_payload = load_json_file_with_status(user_data_path, default_payload)
    payload = merge_profile_payload(raw_payload)

    if status == "backup":
        message = f"Main profile file could not be read. Loaded backup data for {user_data_path.name}."
    elif status == "error":
        message = f"Profile data for {user_data_path.name} was unreadable. Loaded default values instead."
    elif status == "missing":
        message = f"No saved profile found for {resolved_username} yet."
    else:
        message = f"Profile loaded from {user_data_path.name}."

    return {
        "status": status,
        "payload": payload,
        "path": user_data_path,
        "message": message,
    }


def queue_profile_payload(profile_result: dict[str, object]) -> bool:
    status = str(profile_result.get("status", "error"))
    if status == "missing":
        return False

    payload = profile_result.get("payload")
    if not isinstance(payload, dict):
        return False

    st.session_state["_pending_profile_payload"] = payload
    st.session_state["_pending_profile_source_name"] = str(Path(profile_result["path"]).name)
    st.session_state["_pending_profile_notice_level"] = "success" if status == "ok" else "warning"
    st.session_state["_pending_profile_notice_message"] = str(profile_result.get("message", "")).strip()
    return True


def save_user_profile() -> dict[str, object]:
    auth_user = get_authenticated_username()
    if not auth_user:
        raise RuntimeError("You must log in before saving a profile.")

    payload = build_profile_payload_from_session()
    user_data_path = get_active_user_data_path(auth_user)
    save_json_file(user_data_path, payload, indent=2, make_backup=True)
    return {
        "status": "ok",
        "path": user_data_path,
        "message": "Data saved successfully.",
    }


def load_user_profile() -> bool:
    auth_user = get_authenticated_username()
    if not auth_user:
        return False

    return queue_profile_payload(load_profile_payload_for_user(auth_user))


def apply_pending_profile_load() -> None:
    payload = st.session_state.pop("_pending_profile_payload", None)
    if not isinstance(payload, dict):
        return

    for key in PERSISTED_STATE_KEYS:
        if key not in payload:
            continue
        if key == "debts_df":
            st.session_state[key] = sanitize_debts_dataframe(payload.get(key, default_debts_dataframe()))
        else:
            st.session_state[key] = payload[key]

    # Recalculate total_debt from the restored debts_df so the Profile tab shows the correct value.
    sync_total_debt_from_dataframe(st.session_state.get("debts_df"))

    source_name = st.session_state.pop("_pending_profile_source_name", get_active_user_data_path().name)
    notice_level = st.session_state.pop("_pending_profile_notice_level", "success")
    notice_message = st.session_state.pop("_pending_profile_notice_message", "").strip()
    if not notice_message:
        notice_message = f"Profile loaded from {source_name}."
    if notice_level == "warning":
        st.session_state["_profile_warning_notice"] = notice_message
    else:
        st.session_state["_profile_load_notice"] = notice_message


def queue_profile_load_for_user(username: str) -> None:
    queue_profile_payload(load_profile_payload_for_user(username))


def apply_pending_auth_transition() -> None:
    if st.session_state.pop("_pending_logout", False):
        reset_finance_state()
        st.session_state["auth_user"] = None
        st.session_state["login_password"] = ""
        st.session_state["register_password"] = ""
        st.session_state["register_confirm_password"] = ""
        st.session_state["_auth_notice"] = "Logged out successfully."

    pending_login_user = st.session_state.pop("_pending_login_user", None)
    if pending_login_user:
        reset_finance_state()
        st.session_state["auth_user"] = pending_login_user
        st.session_state["login_username"] = pending_login_user
        st.session_state["login_password"] = ""
        st.session_state["register_password"] = ""
        st.session_state["register_confirm_password"] = ""
        queue_profile_load_for_user(pending_login_user)
        st.session_state["_auth_notice"] = f"Logged in as {pending_login_user}."


def sync_total_debt_from_dataframe(debts_df: pd.DataFrame | None = None) -> float:
    working_df = debts_df if debts_df is not None else st.session_state.get("debts_df", default_debts_dataframe())
    if not isinstance(working_df, pd.DataFrame):
        working_df = pd.DataFrame(working_df)
    debt_records = working_df.fillna("").to_dict(orient="records") if not working_df.empty else []
    normalized_debts = normalize_debts(debt_records)
    total_debt = sum(debt.balance for debt in normalized_debts)
    st.session_state["total_debt"] = total_debt
    return total_debt


def render_auth_sidebar() -> None:
    with st.sidebar:
        st.markdown("## Account")

        auth_notice = st.session_state.pop("_auth_notice", "")
        if auth_notice:
            st.success(auth_notice)

        authenticated_user = get_authenticated_username()
        if authenticated_user:
            active_path = get_active_user_data_path(authenticated_user)
            st.success(f"Logged in as `{authenticated_user}`")
            st.caption(f"Profile file: `{active_path.name}`")
            st.caption("Your saved finance data is isolated to this local account.")
            if st.button("Logout", use_container_width=True):
                st.session_state["_pending_logout"] = True
                st.rerun()
            st.divider()
            return

        login_tab, register_tab = st.tabs(["Login", "Register"])

        with login_tab:
            with st.form("login_form", clear_on_submit=False):
                login_username = st.text_input("Username", key="login_username")
                login_password = st.text_input("Password", type="password", key="login_password")
                login_submitted = st.form_submit_button("Login", use_container_width=True)

            if login_submitted:
                success, message, normalized_username = authenticate_user(login_username, login_password)
                if success and normalized_username:
                    st.session_state["_pending_login_user"] = normalized_username
                    st.rerun()
                st.error(message)

        with register_tab:
            with st.form("register_form", clear_on_submit=False):
                register_username = st.text_input("Choose a username", key="register_username")
                register_password = st.text_input("Create a password", type="password", key="register_password")
                register_confirm_password = st.text_input(
                    "Confirm password",
                    type="password",
                    key="register_confirm_password",
                )
                register_submitted = st.form_submit_button("Register", use_container_width=True)

            if register_submitted:
                if register_password != register_confirm_password:
                    st.error("Passwords do not match.")
                else:
                    success, message, normalized_username = register_user(register_username, register_password)
                    if success and normalized_username:
                        st.session_state["_pending_login_user"] = normalized_username
                        st.rerun()
                    st.error(message)

        st.caption("Accounts are stored locally on this machine with salted password hashes.")
        st.divider()


def render_sidebar_chat() -> None:
    assistant = GeminiFinanceHelper()

    with st.sidebar:
        st.markdown("## AI Finance Chat")
        if assistant.is_available:
            st.caption("Gemini chat is ready.")
        else:
            st.warning(assistant.unavailable_reason)

        chat_container = st.container()
        with chat_container:
            if not st.session_state["chat_history"]:
                st.caption("Ask about tax, debt, savings, or retirement. Your current profile is added automatically.")
            for message in st.session_state["chat_history"]:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        with st.form("finance_chat_form", clear_on_submit=True):
            prompt = st.text_area(
                "Ask a finance question",
                height=100,
                placeholder="Example: How should I think about balancing debt payoff and SIP investing?",
            )
            submitted = st.form_submit_button(
                "Send",
                use_container_width=True,
                disabled=not assistant.is_available,
            )

        action_columns = st.columns(2)
        if action_columns[0].button("Clear Chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()
        action_columns[1].markdown("<div class='small-note'>Context: age, income, debt</div>", unsafe_allow_html=True)

        if submitted and prompt.strip():
            user_message = prompt.strip()
            prior_history = list(st.session_state["chat_history"])
            st.session_state["chat_history"].append({"role": "user", "content": user_message})
            try:
                reply = assistant.generate_reply(
                    user_message=user_message,
                    age=float(st.session_state["age"]),
                    monthly_income=float(st.session_state["monthly_income"]),
                    monthly_expenses=float(st.session_state["monthly_expenses"]),
                    total_debt=float(st.session_state["total_debt"]),
                    current_investments=float(st.session_state["current_investments"]),
                    risk_tolerance=str(st.session_state["risk_tolerance"]),
                    chat_history=prior_history,
                )
            except Exception:  # pragma: no cover - depends on runtime/API.
                reply = "- I couldn't reach Gemini right now.\n- Please try again in a moment."
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
            st.rerun()


def tax_breakdown_panel(title: str, breakdown: TaxBreakdown) -> None:
    st.markdown(f"### {title}")
    st.metric("Final Tax", format_inr(breakdown.final_tax))
    st.caption(
        f"Taxable income: {format_inr(breakdown.taxable_income)} | "
        f"Base tax: {format_inr(breakdown.base_tax)} | "
        f"Rebate: {format_inr(breakdown.rebate)} | "
        f"Cess: {format_inr(breakdown.cess)}"
    )


def debt_summary_panel(title: str, months: int, completed: bool, interest_paid: float, payoff_order: list[str], message: str = "") -> None:
    st.markdown(f"### {title}")
    if completed:
        st.metric("Months to Debt-Free", f"{months}")
    else:
        st.metric("Months to Debt-Free", "Not achievable")
    st.metric("Total Interest Paid", format_inr(interest_paid))
    if payoff_order:
        st.caption("Payoff order: " + " -> ".join(payoff_order))
    if message:
        st.warning(message)


initialize_session_state()
apply_pending_auth_transition()
apply_pending_profile_load()
sanitize_profile_state()
sync_tax_annual_income_with_profile()
sync_salaried_status()
sync_epf_estimate_with_basic_salary()
apply_custom_css()
if get_authenticated_username():
    sync_total_debt_from_dataframe()
render_auth_sidebar()

st.title("AI Personal Finance Advisor (India)")
st.caption("Single-page dashboard for Indian households with tax, debt, retirement, and contextual AI guidance.")

if not get_authenticated_username():
    st.info("Register or log in from the sidebar to access your private dashboard.")
    st.markdown("### Private Local Accounts")
    st.write(
        "Each account keeps its own locally saved finance profile, debt table, and planner inputs. "
        "Once you log out, the app resets the working state so the next user starts with only their own data."
    )
    st.stop()

metric_columns = st.columns(3)
monthly_surplus_metric = metric_columns[0].empty()
savings_rate_metric = metric_columns[1].empty()
debt_to_income_metric = metric_columns[2].empty()

profile_tab, tax_tab, debt_tab, retirement_tab = st.tabs(
    ["Profile & Dashboard", "Tax Calculator", "Debt Simulator", "Retirement Planner"]
)

with profile_tab:
    st.markdown('<div class="advisor-panel">', unsafe_allow_html=True)
    st.subheader("Profile")
    input_columns = st.columns(3)

    input_columns[0].number_input(
        "Age",
        min_value=0,
        max_value=100,
        step=1,
        key="age",
    )
    input_columns[0].number_input(
        "Monthly Income",
        min_value=0.0,
        step=5000.0,
        format="%.2f",
        key="monthly_income",
    )
    input_columns[0].number_input(
        "Monthly Expenses",
        min_value=0.0,
        step=5000.0,
        format="%.2f",
        key="monthly_expenses",
    )

    input_columns[1].number_input(
        "Basic Salary (Monthly)",
        min_value=0.0,
        step=5000.0,
        format="%.2f",
        key="basic_salary",
    )
    input_columns[1].number_input(
        "Total Debt (Calculated from Debt Tab)",
        min_value=0.0,
        step=10000.0,
        value=float(st.session_state["total_debt"]),
        format="%.2f",
        disabled=True,
    )
    input_columns[1].number_input(
        "Current Investments",
        min_value=0.0,
        step=10000.0,
        format="%.2f",
        key="current_investments",
    )

    input_columns[2].selectbox(
        "Risk Tolerance",
        options=RISK_TOLERANCE_OPTIONS,
        key="risk_tolerance",
    )

    sync_tax_annual_income_with_profile()
    sync_salaried_status()
    sync_epf_estimate_with_basic_salary()

    action_columns = st.columns([2, 1])
    active_user_data_path = get_active_user_data_path()
    if action_columns[0].button("Save Changes", use_container_width=True):
        try:
            save_result = save_user_profile()
        except Exception:
            st.error("Profile save failed. Please try again.")
        else:
            st.success(str(save_result.get("message", "Data saved successfully.")))
    action_columns[1].markdown(
        f"<div class='small-note'>Account file: <code>{active_user_data_path.name}</code></div>",
        unsafe_allow_html=True,
    )
    load_notice = st.session_state.pop("_profile_load_notice", None)
    if load_notice:
        st.success(load_notice)
    warning_notice = st.session_state.pop("_profile_warning_notice", None)
    if warning_notice:
        st.warning(warning_notice)
    st.caption("Your profile auto-loads when you log in. Use Save Changes to update your local account data.")

    st.markdown("### Snapshot")
    snapshot_columns = st.columns(3)
    snapshot_columns[0].metric("Annual Income", format_inr(float(st.session_state["monthly_income"]) * 12.0))
    snapshot_columns[1].metric("Annual Expenses", format_inr(float(st.session_state["monthly_expenses"]) * 12.0))
    snapshot_columns[2].metric("Risk Profile", st.session_state["risk_tolerance"])
    st.markdown("</div>", unsafe_allow_html=True)

with tax_tab:
    st.subheader("Indian Income Tax Comparison")
    st.caption(
        "Assumptions: resident individual, salaried standard deduction when applicable, no special-rate income, and no surcharge. "
        "Note: The New Regime ₹12L rebate applies to taxable income (after ₹75K standard deduction), not gross income."
    )

    input_columns = st.columns(5)
    annual_income = input_columns[0].number_input(
        "Annual Gross Income",
        min_value=0.0,
        step=50000.0,
        format="%.2f",
        key="tax_annual_income",
    )
    is_salaried = input_columns[1].toggle(
        "Salaried User",
        key="tax_is_salaried",
    )
    deduction_80c = input_columns[2].number_input(
        "Section 80C",
        min_value=0.0,
        step=10000.0,
        format="%.2f",
        key="tax_80c",
    )
    deduction_80d = input_columns[3].number_input(
        "Section 80D",
        min_value=0.0,
        step=5000.0,
        format="%.2f",
        key="tax_80d",
    )
    deduction_80ccd_1b = input_columns[4].number_input(
        "Section 80CCD(1B)",
        min_value=0.0,
        step=5000.0,
        format="%.2f",
        key="tax_80ccd_1b",
    )

    home_loan_interest = st.number_input(
        "Section 24b Home Loan Interest",
        min_value=0.0,
        step=10000.0,
        format="%.2f",
        key="tax_24b",
    )

    try:
        tax_comparison = compare_tax_regimes(
            annual_income,
            age=float(st.session_state["age"]),
            is_salaried=is_salaried,
            deduction_80c=deduction_80c,
            deduction_80d=deduction_80d,
            home_loan_interest_24b=home_loan_interest,
            deduction_80ccd_1b=deduction_80ccd_1b,
        )
    except Exception:
        st.error("Tax calculation failed. Please review the inputs and try again.")
    else:
        comparison_columns = st.columns(2)
        with comparison_columns[0]:
            tax_breakdown_panel("New Regime (AY 2026-27)", tax_comparison.new_regime)
        with comparison_columns[1]:
            tax_breakdown_panel("Old Regime", tax_comparison.old_regime)

        notes: list[str] = []
        if deduction_80c > 150000.0:
            notes.append(f"80C capped to {format_inr(150000)}")
        if deduction_80d > 100000.0:
            notes.append(f"80D capped to {format_inr(100000)}")
        if home_loan_interest > 200000.0:
            notes.append(f"Section 24b capped to {format_inr(200000)}")
        if deduction_80ccd_1b > 50000.0:
            notes.append(f"80CCD(1B) capped to {format_inr(50000)}")
        if notes:
            st.info(" | ".join(notes))

        if tax_comparison.recommended_regime == "Either":
            st.success("Both regimes produce the same tax in this scenario.")
        else:
            st.success(
                f"Recommended: {tax_comparison.recommended_regime} "
                f"with estimated savings of {format_inr(tax_comparison.savings_amount)}."
            )

with debt_tab:
    st.subheader("Debt Payoff Simulator")
    st.caption("Minimum payments automatically roll over into the next debt after a balance is cleared.")

    edited_debts = st.data_editor(
        st.session_state["debts_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "Name": st.column_config.TextColumn("Name", width="medium", required=True),
            "Balance": st.column_config.NumberColumn("Balance", min_value=0.0, format="%.2f", width="large"),
            "Interest Rate": st.column_config.NumberColumn(
                "Interest Rate (% p.a.)",
                min_value=0.0,
                format="%.2f",
                width="medium",
            ),
            "Min Payment": st.column_config.NumberColumn(
                "Min Payment",
                min_value=0.0,
                format="%.2f",
                width="large",
            ),
        },
    )
    edited_debts = sanitize_debts_dataframe(edited_debts)
    st.session_state["debts_df"] = edited_debts

    st.number_input(
        "Extra Monthly Payment",
        min_value=0.0,
        step=1000.0,
        format="%.2f",
        key="extra_monthly_payment",
    )

    debt_records = edited_debts.fillna("").to_dict(orient="records")
    debts = normalize_debts(debt_records)
    sync_total_debt_from_dataframe(edited_debts)

    if debts:
        try:
            avalanche_result = simulate_debt_payoff(
                debts,
                extra_monthly_payment=float(st.session_state["extra_monthly_payment"]),
                strategy="avalanche",
            )
            snowball_result = simulate_debt_payoff(
                debts,
                extra_monthly_payment=float(st.session_state["extra_monthly_payment"]),
                strategy="snowball",
            )
        except Exception:
            st.error("Debt simulation failed. Please review the debt values and try again.")
        else:
            summary_columns = st.columns(2)
            with summary_columns[0]:
                debt_summary_panel(
                    "Avalanche",
                    avalanche_result.months_to_debt_free,
                    avalanche_result.completed,
                    avalanche_result.total_interest_paid,
                    avalanche_result.payoff_order,
                    avalanche_result.message,
                )
            with summary_columns[1]:
                debt_summary_panel(
                    "Snowball",
                    snowball_result.months_to_debt_free,
                    snowball_result.completed,
                    snowball_result.total_interest_paid,
                    snowball_result.payoff_order,
                    snowball_result.message,
                )

            combined_history = pd.concat(
                [
                    pd.DataFrame(avalanche_result.balance_history),
                    pd.DataFrame(snowball_result.balance_history),
                ],
                ignore_index=True,
            )
            figure = px.line(
                combined_history,
                x="month",
                y="total_balance",
                color="strategy",
                markers=True,
                labels={
                    "month": "Month",
                    "total_balance": "Outstanding Balance",
                    "strategy": "Method",
                },
                color_discrete_sequence=["#0e7490", "#ef4444"],
            )
            figure.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=420,
                legend_title_text="Strategy",
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis_title="Outstanding Balance (INR)",
                xaxis_title="Month",
            )
            figure.update_traces(hovertemplate="Month %{x}<br>Balance INR %{y:,.0f}<extra></extra>")
            st.plotly_chart(figure, use_container_width=True)
    else:
        st.info("Add at least one debt with a positive balance to run the simulator.")

with retirement_tab:
    st.subheader("Retirement Planner")
    st.caption("Market investments compound at your chosen rate. EPF is projected separately at a fixed 8.25%.")
    st.session_state["retirement_target_age"] = min(
        100,
        max(int(st.session_state["retirement_target_age"]), int(st.session_state["age"])),
    )

    planner_columns = st.columns(4)
    target_age = planner_columns[0].number_input(
        "Target Retirement Age",
        min_value=int(st.session_state["age"]),
        max_value=100,
        step=1,
        key="retirement_target_age",
    )
    inflation_rate = planner_columns[1].number_input(
        "Expected Inflation (%)",
        min_value=-5.0,
        max_value=20.0,
        step=0.5,
        format="%.2f",
        key="retirement_inflation",
    )
    market_return = planner_columns[2].number_input(
        "Expected Market Return (%)",
        min_value=-20.0,
        max_value=30.0,
        step=0.5,
        format="%.2f",
        key="retirement_market_return",
    )
    monthly_sip = planner_columns[3].number_input(
        "Monthly SIP Amount",
        min_value=0.0,
        step=1000.0,
        format="%.2f",
        key="retirement_monthly_sip",
    )

    detail_columns = st.columns(2)
    current_epf_balance = detail_columns[0].number_input(
        "Current EPF Balance",
        min_value=0.0,
        step=10000.0,
        format="%.2f",
        key="retirement_current_epf_balance",
    )
    monthly_epf = detail_columns[1].number_input(
        "Monthly EPF Contribution",
        min_value=0.0,
        step=500.0,
        format="%.2f",
        help="Editable estimate. Default is 12% of your monthly basic salary.",
        key="retirement_monthly_epf",
    )

    try:
        projection = project_retirement_corpus(
            current_age=float(st.session_state["age"]),
            target_retirement_age=float(target_age),
            current_market_investments=float(st.session_state["current_investments"]),
            current_epf_balance=float(current_epf_balance),
            monthly_sip_amount=float(monthly_sip),
            monthly_epf_contribution=float(monthly_epf),
            expected_inflation_rate=float(inflation_rate),
            expected_market_return=float(market_return),
        )
    except Exception:
        st.error("Retirement projection failed. Please review the planner inputs and try again.")
    else:
        outcome_columns = st.columns(4)
        outcome_columns[0].metric("Years to Retirement", f"{projection.years_to_retirement:.1f}")
        outcome_columns[1].metric("Nominal Future Corpus", format_inr(projection.nominal_future_value))
        outcome_columns[2].metric("Inflation-Adjusted Value", format_inr(projection.inflation_adjusted_value))
        outcome_columns[3].metric("EPF at Retirement", format_inr(projection.epf_future_value))

        retirement_history = pd.DataFrame(projection.history)
        chart_data = retirement_history.melt(
            id_vars=["month", "age"],
            value_vars=["market_balance", "epf_balance", "total_balance"],
            var_name="series",
            value_name="value",
        )
        chart_data["series"] = chart_data["series"].map(
            {
                "market_balance": "Market Investments",
                "epf_balance": "EPF",
                "total_balance": "Total Corpus",
            }
        )
        retirement_chart = px.line(
            chart_data,
            x="month",
            y="value",
            color="series",
            labels={"month": "Month", "value": "Corpus Value", "series": "Series"},
            color_discrete_sequence=["#0284c7", "#16a34a", "#111827"],
        )
        retirement_chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="Corpus Value (INR)",
            xaxis_title="Month",
        )
        retirement_chart.update_traces(hovertemplate="Month %{x}<br>Value INR %{y:,.0f}<extra></extra>")
        st.plotly_chart(retirement_chart, use_container_width=True)

        st.caption(
            f"Current market corpus comes from your profile investments ({format_inr(float(st.session_state['current_investments']))}). "
            "Inflation-adjusted purchasing power is shown in today's rupees."
        )

render_sidebar_chat()

try:
    dashboard_metrics = calculate_dashboard_metrics(
        monthly_income=float(st.session_state["monthly_income"]),
        monthly_expenses=float(st.session_state["monthly_expenses"]),
        total_debt=float(st.session_state["total_debt"]),
    )
except Exception:
    monthly_surplus_metric.metric("Monthly Surplus", format_inr(0))
    savings_rate_metric.metric("Savings Rate", "0.0%")
    debt_to_income_metric.metric("Debt-to-Income", "0.0%")
    st.error("Dashboard metrics could not be calculated. Please review your profile inputs.")
else:
    monthly_surplus_metric.metric(
        "Monthly Surplus",
        format_inr(dashboard_metrics.monthly_surplus),
        delta=None if dashboard_metrics.monthly_surplus >= 0 else "Expenses exceed income",
        delta_color="inverse",
    )
    savings_rate_metric.metric("Savings Rate", f"{dashboard_metrics.savings_rate_pct:.1f}%")
    debt_to_income_metric.metric("Debt-to-Income", f"{dashboard_metrics.debt_to_income_ratio_pct:.1f}%")
    if dashboard_metrics.monthly_surplus < 0:
        st.warning(
            f"⚠️ Your monthly expenses exceed income by {format_inr(abs(dashboard_metrics.monthly_surplus))}. "
            "Review your expenses or increase income to build savings."
        )


