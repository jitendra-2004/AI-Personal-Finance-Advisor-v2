from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal


DebtStrategy = Literal["avalanche", "snowball"]
MAX_FINANCIAL_VALUE = 1_000_000_000.0
MAX_AGE = 120.0


@dataclass(frozen=True)
class DashboardMetrics:
    monthly_surplus: float
    savings_rate_pct: float
    debt_to_income_ratio_pct: float


@dataclass(frozen=True)
class TaxBreakdown:
    regime_name: str
    gross_income: float
    standard_deduction: float
    total_deductions: float
    taxable_income: float
    base_tax: float
    rebate: float
    cess: float
    final_tax: float
    capped_80c: float = 0.0
    capped_80d: float = 0.0
    capped_24b: float = 0.0
    capped_80ccd_1b: float = 0.0


@dataclass(frozen=True)
class TaxComparison:
    new_regime: TaxBreakdown
    old_regime: TaxBreakdown
    recommended_regime: str
    savings_amount: float


@dataclass(frozen=True)
class Debt:
    name: str
    balance: float
    interest_rate: float
    min_payment: float


@dataclass(frozen=True)
class DebtSimulationResult:
    strategy: DebtStrategy
    completed: bool
    months_to_debt_free: int
    total_interest_paid: float
    total_paid: float
    ending_balance: float
    payoff_order: list[str]
    balance_history: list[dict[str, float | str]]
    message: str = ""


@dataclass(frozen=True)
class RetirementProjection:
    months_to_retirement: int
    years_to_retirement: float
    nominal_future_value: float
    inflation_adjusted_value: float
    market_future_value: float
    epf_future_value: float
    history: list[dict[str, float]]


def safe_float(
    value: object,
    min_val: float = 0.0,
    max_val: float = MAX_FINANCIAL_VALUE,
) -> float | None:
    try:
        cleaned = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(cleaned):
        return None
    if cleaned < min_val or cleaned > max_val:
        return None
    return cleaned


def _require_number(
    label: str,
    value: object,
    *,
    minimum: float = 0.0,
    maximum: float = MAX_FINANCIAL_VALUE,
) -> float:
    cleaned = safe_float(value, min_val=minimum, max_val=maximum)
    if cleaned is None:
        raise ValueError(f"Invalid {label}.")
    return cleaned


def _sanitize_number(
    value: object,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if value is None:
        cleaned = 0.0
    else:
        try:
            cleaned = float(value)
        except (TypeError, ValueError):
            cleaned = 0.0
    if not isfinite(cleaned):
        cleaned = 0.0
    if minimum is not None:
        cleaned = max(cleaned, minimum)
    if maximum is not None:
        cleaned = min(cleaned, maximum)
    return cleaned


def calculate_savings(monthly_income: float, monthly_expenses: float) -> float:
    income = _require_number("income", monthly_income)
    expenses = _require_number("expenses", monthly_expenses)
    return income - expenses


def _annual_rate_to_monthly(rate_percent: float) -> float:
    rate_decimal = _sanitize_number(rate_percent) / 100.0
    rate_decimal = max(rate_decimal, -0.9999)
    return (1.0 + rate_decimal) ** (1.0 / 12.0) - 1.0


def _progressive_tax(income: float, slabs: list[tuple[float | None, float]]) -> float:
    taxable_income = _sanitize_number(income, minimum=0.0)
    previous_limit = 0.0
    tax = 0.0

    for upper_limit, rate in slabs:
        if upper_limit is None:
            taxable_at_rate = max(0.0, taxable_income - previous_limit)
        else:
            taxable_at_rate = max(0.0, min(taxable_income, upper_limit) - previous_limit)

        tax += taxable_at_rate * rate

        if upper_limit is None or taxable_income <= upper_limit:
            break
        previous_limit = upper_limit

    return tax


def calculate_dashboard_metrics(
    monthly_income: float,
    monthly_expenses: float,
    total_debt: float,
) -> DashboardMetrics:
    income = _require_number("monthly income", monthly_income)
    expenses = _require_number("monthly expenses", monthly_expenses)
    debt = _require_number("total debt", total_debt)

    monthly_surplus = calculate_savings(income, expenses)
    savings_rate_pct = (monthly_surplus / income * 100.0) if income > 0 else 0.0
    annual_income = income * 12.0
    debt_to_income_ratio_pct = (debt / annual_income * 100.0) if annual_income > 0 else 0.0

    return DashboardMetrics(
        monthly_surplus=monthly_surplus,
        savings_rate_pct=savings_rate_pct,
        debt_to_income_ratio_pct=debt_to_income_ratio_pct,
    )


def _old_regime_basic_exemption(age: float) -> float:
    cleaned_age = _sanitize_number(age, minimum=0.0)
    if cleaned_age >= 80:
        return 500000.0
    if cleaned_age >= 60:
        return 300000.0
    return 250000.0


def calculate_new_regime_tax(
    annual_income: float,
    *,
    is_salaried: bool = True,
) -> TaxBreakdown:
    gross_income = _require_number("annual income", annual_income)
    standard_deduction = min(75000.0, gross_income) if is_salaried else 0.0
    taxable_income = max(0.0, gross_income - standard_deduction)

    slabs = [
        (400000.0, 0.00),
        (800000.0, 0.05),
        (1200000.0, 0.10),
        (1600000.0, 0.15),
        (2000000.0, 0.20),
        (2400000.0, 0.25),
        (None, 0.30),
    ]
    base_tax = _progressive_tax(taxable_income, slabs)

    rebate = 0.0
    if taxable_income <= 1200000.0:
        rebate = base_tax
    elif base_tax > (taxable_income - 1200000.0):
        rebate = base_tax - (taxable_income - 1200000.0)

    tax_after_rebate = max(0.0, base_tax - rebate)
    cess = tax_after_rebate * 0.04
    final_tax = tax_after_rebate + cess

    return TaxBreakdown(
        regime_name="New Regime",
        gross_income=gross_income,
        standard_deduction=standard_deduction,
        total_deductions=standard_deduction,
        taxable_income=taxable_income,
        base_tax=base_tax,
        rebate=rebate,
        cess=cess,
        final_tax=final_tax,
    )


def calculate_old_regime_tax(
    annual_income: float,
    *,
    age: float,
    is_salaried: bool = True,
    deduction_80c: float = 0.0,
    deduction_80d: float = 0.0,
    home_loan_interest_24b: float = 0.0,
    deduction_80ccd_1b: float = 0.0,
) -> TaxBreakdown:
    gross_income = _require_number("annual income", annual_income)
    age = _require_number("age", age, maximum=MAX_AGE)
    capped_80c = min(_require_number("80C deduction", deduction_80c), 150000.0)
    capped_80d = min(_require_number("80D deduction", deduction_80d), 100000.0)
    capped_24b = min(_require_number("24b home loan interest", home_loan_interest_24b), 200000.0)
    capped_80ccd_1b = min(_require_number("80CCD(1B) deduction", deduction_80ccd_1b), 50000.0)
    standard_deduction = min(50000.0, gross_income) if is_salaried else 0.0

    total_deductions = standard_deduction + capped_80c + capped_80d + capped_24b + capped_80ccd_1b
    taxable_income = max(0.0, gross_income - total_deductions)

    basic_exemption = _old_regime_basic_exemption(age)
    slabs = [
        (basic_exemption, 0.00),
        (500000.0, 0.05),
        (1000000.0, 0.20),
        (None, 0.30),
    ]
    base_tax = _progressive_tax(taxable_income, slabs)

    rebate = base_tax if taxable_income <= 500000.0 else 0.0
    tax_after_rebate = max(0.0, base_tax - rebate)
    cess = tax_after_rebate * 0.04
    final_tax = tax_after_rebate + cess

    return TaxBreakdown(
        regime_name="Old Regime",
        gross_income=gross_income,
        standard_deduction=standard_deduction,
        total_deductions=total_deductions,
        taxable_income=taxable_income,
        base_tax=base_tax,
        rebate=rebate,
        cess=cess,
        final_tax=final_tax,
        capped_80c=capped_80c,
        capped_80d=capped_80d,
        capped_24b=capped_24b,
        capped_80ccd_1b=capped_80ccd_1b,
    )


def compare_tax_regimes(
    annual_income: float,
    *,
    age: float,
    is_salaried: bool = True,
    deduction_80c: float = 0.0,
    deduction_80d: float = 0.0,
    home_loan_interest_24b: float = 0.0,
    deduction_80ccd_1b: float = 0.0,
) -> TaxComparison:
    annual_income = _require_number("annual income", annual_income)
    age = _require_number("age", age, maximum=MAX_AGE)
    deduction_80c = _require_number("80C deduction", deduction_80c)
    deduction_80d = _require_number("80D deduction", deduction_80d)
    home_loan_interest_24b = _require_number("24b home loan interest", home_loan_interest_24b)
    deduction_80ccd_1b = _require_number("80CCD(1B) deduction", deduction_80ccd_1b)

    new_regime = calculate_new_regime_tax(
        annual_income,
        is_salaried=is_salaried,
    )
    old_regime = calculate_old_regime_tax(
        annual_income,
        age=age,
        is_salaried=is_salaried,
        deduction_80c=deduction_80c,
        deduction_80d=deduction_80d,
        home_loan_interest_24b=home_loan_interest_24b,
        deduction_80ccd_1b=deduction_80ccd_1b,
    )

    if new_regime.final_tax < old_regime.final_tax:
        recommended_regime = "New Regime"
        savings_amount = old_regime.final_tax - new_regime.final_tax
    elif old_regime.final_tax < new_regime.final_tax:
        recommended_regime = "Old Regime"
        savings_amount = new_regime.final_tax - old_regime.final_tax
    else:
        recommended_regime = "Either"
        savings_amount = 0.0

    return TaxComparison(
        new_regime=new_regime,
        old_regime=old_regime,
        recommended_regime=recommended_regime,
        savings_amount=savings_amount,
    )


def normalize_debts(raw_debts: list[dict[str, float | str]]) -> list[Debt]:
    normalized: list[Debt] = []
    for index, row in enumerate(raw_debts, start=1):
        name = str(row.get("Name") or row.get("name") or f"Debt {index}").strip()
        balance = _sanitize_number(row.get("Balance") or row.get("balance"), minimum=0.0)
        interest_rate = _sanitize_number(
            row.get("Interest Rate") or row.get("interest_rate"),
            minimum=0.0,
        )
        min_payment = _sanitize_number(
            row.get("Min Payment") or row.get("min_payment"),
            minimum=0.0,
        )
        if balance > 0:
            normalized.append(
                Debt(
                    name=name or f"Debt {index}",
                    balance=balance,
                    interest_rate=interest_rate,
                    min_payment=min_payment,
                )
            )
    return normalized


def _sorted_debts(active_debts: list[dict[str, float | str]], strategy: DebtStrategy) -> list[dict[str, float | str]]:
    if strategy == "avalanche":
        return sorted(
            active_debts,
            key=lambda item: (
                -float(item["interest_rate"]),
                float(item["balance"]),
                str(item["name"]).lower(),
            ),
        )
    return sorted(
        active_debts,
        key=lambda item: (
            float(item["balance"]),
            -float(item["interest_rate"]),
            str(item["name"]).lower(),
        ),
    )


def simulate_debt_payoff(
    debts: list[Debt],
    extra_monthly_payment: float = 0.0,
    *,
    strategy: DebtStrategy = "avalanche",
    max_months: int = 1200,
) -> DebtSimulationResult:
    extra_monthly_payment = _require_number("extra monthly payment", extra_monthly_payment)
    if max_months <= 0:
        raise ValueError("Invalid max_months.")

    cleaned_debts = [
        {
            "name": debt.name,
            "balance": _sanitize_number(debt.balance, minimum=0.0, maximum=MAX_FINANCIAL_VALUE),
            "interest_rate": _sanitize_number(debt.interest_rate, minimum=0.0, maximum=1000.0),
            "min_payment": _sanitize_number(debt.min_payment, minimum=0.0, maximum=MAX_FINANCIAL_VALUE),
        }
        for debt in debts
        if _sanitize_number(debt.balance, minimum=0.0, maximum=MAX_FINANCIAL_VALUE) > 0.0
    ]

    if not cleaned_debts:
        return DebtSimulationResult(
            strategy=strategy,
            completed=True,
            months_to_debt_free=0,
            total_interest_paid=0.0,
            total_paid=0.0,
            ending_balance=0.0,
            payoff_order=[],
            balance_history=[{"month": 0.0, "total_balance": 0.0, "strategy": strategy.title()}],
            message="No debt balances to simulate.",
        )

    extra_payment = _sanitize_number(extra_monthly_payment, minimum=0.0, maximum=MAX_FINANCIAL_VALUE)
    payment_budget = sum(float(item["min_payment"]) for item in cleaned_debts) + extra_payment
    if payment_budget <= 0:
        current_balance = sum(float(item["balance"]) for item in cleaned_debts)
        return DebtSimulationResult(
            strategy=strategy,
            completed=False,
            months_to_debt_free=0,
            total_interest_paid=0.0,
            total_paid=0.0,
            ending_balance=current_balance,
            payoff_order=[],
            balance_history=[{"month": 0.0, "total_balance": current_balance, "strategy": strategy.title()}],
            message="Monthly payments must be greater than zero.",
        )

    months = 0
    total_interest_paid = 0.0
    total_paid = 0.0
    payoff_order: list[str] = []
    balance_history: list[dict[str, float | str]] = [
        {
            "month": 0.0,
            "total_balance": sum(float(item["balance"]) for item in cleaned_debts),
            "strategy": strategy.title(),
        }
    ]

    while cleaned_debts and months < max_months:
        months += 1
        starting_balance = sum(float(item["balance"]) for item in cleaned_debts)
        month_interest = 0.0
        month_paid = 0.0

        for item in cleaned_debts:
            monthly_rate = float(item["interest_rate"]) / 100.0 / 12.0
            interest = float(item["balance"]) * monthly_rate
            item["balance"] = float(item["balance"]) + interest
            month_interest += interest
            total_interest_paid += interest

        remaining_budget = payment_budget
        prioritized = _sorted_debts(cleaned_debts, strategy)

        for item in prioritized:
            if remaining_budget <= 0:
                break
            min_payment = min(float(item["min_payment"]), float(item["balance"]), remaining_budget)
            item["balance"] = float(item["balance"]) - min_payment
            remaining_budget -= min_payment
            month_paid += min_payment
            total_paid += min_payment

        while remaining_budget > 1e-9:
            active_for_extra = [item for item in cleaned_debts if float(item["balance"]) > 1e-9]
            if not active_for_extra:
                break
            target = _sorted_debts(active_for_extra, strategy)[0]
            extra_payment_now = min(float(target["balance"]), remaining_budget)
            target["balance"] = float(target["balance"]) - extra_payment_now
            remaining_budget -= extra_payment_now
            month_paid += extra_payment_now
            total_paid += extra_payment_now

        survivors: list[dict[str, float | str]] = []
        for item in cleaned_debts:
            remaining_balance = max(float(item["balance"]), 0.0)
            item["balance"] = 0.0 if remaining_balance < 0.01 else remaining_balance
            if float(item["balance"]) <= 0.0:
                if str(item["name"]) not in payoff_order:
                    payoff_order.append(str(item["name"]))
            else:
                survivors.append(item)
        cleaned_debts = survivors

        ending_balance = sum(float(item["balance"]) for item in cleaned_debts)
        balance_history.append(
            {
                "month": float(months),
                "total_balance": ending_balance,
                "strategy": strategy.title(),
            }
        )

        principal_paid = month_paid - month_interest
        if cleaned_debts and principal_paid <= 0 and ending_balance >= starting_balance:
            return DebtSimulationResult(
                strategy=strategy,
                completed=False,
                months_to_debt_free=-1,
                total_interest_paid=total_interest_paid,
                total_paid=total_paid,
                ending_balance=ending_balance,
                payoff_order=payoff_order,
                balance_history=balance_history,
                message="Payments do not cover monthly interest. Increase minimum payments to make progress.",
            )

    ending_balance = sum(float(item["balance"]) for item in cleaned_debts)
    completed = ending_balance <= 0.0
    message = "" if completed else f"Not paid off within {max_months} months ({max_months // 12} years). Increase payments."

    return DebtSimulationResult(
        strategy=strategy,
        completed=completed,
        months_to_debt_free=months if completed else -1,
        total_interest_paid=total_interest_paid,
        total_paid=total_paid,
        ending_balance=ending_balance,
        payoff_order=payoff_order,
        balance_history=balance_history,
        message=message,
    )


def estimate_monthly_epf_contribution(monthly_basic_salary: float, contribution_rate: float = 0.12) -> float:
    basic_salary = _require_number("monthly basic salary", monthly_basic_salary)
    rate = _require_number("EPF contribution rate", contribution_rate, minimum=0.0, maximum=1.0)
    return basic_salary * rate


def project_retirement_corpus(
    *,
    current_age: float,
    target_retirement_age: float,
    current_market_investments: float,
    current_epf_balance: float,
    monthly_sip_amount: float,
    monthly_epf_contribution: float,
    expected_inflation_rate: float = 6.0,
    expected_market_return: float = 12.0,
    epf_return_rate: float = 8.25,
) -> RetirementProjection:
    age_now = _require_number("current age", current_age, maximum=MAX_AGE)
    retirement_age = _require_number("target retirement age", target_retirement_age, maximum=MAX_AGE)
    years_to_retirement = max(retirement_age - age_now, 0.0)
    months_to_retirement = max(int(round(years_to_retirement * 12.0)), 0)

    market_balance = _require_number("current market investments", current_market_investments)
    epf_principal_balance = _require_number("current EPF balance", current_epf_balance)
    epf_accrued_interest = 0.0
    monthly_sip = _require_number("monthly SIP amount", monthly_sip_amount)
    monthly_epf = _require_number("monthly EPF contribution", monthly_epf_contribution)

    market_monthly_rate = _annual_rate_to_monthly(
        _require_number("expected market return", expected_market_return, minimum=-99.0, maximum=100.0)
    )
    epf_monthly_simple_rate = _require_number("EPF return rate", epf_return_rate, minimum=0.0, maximum=100.0) / 100.0 / 12.0
    inflation_rate_decimal = _require_number("expected inflation rate", expected_inflation_rate, minimum=-99.0, maximum=100.0) / 100.0

    history: list[dict[str, float]] = [
        {
            "month": 0.0,
            "market_balance": market_balance,
            "epf_balance": epf_principal_balance,
            "total_balance": market_balance + epf_principal_balance,
            "age": age_now,
        }
    ]

    for month in range(1, months_to_retirement + 1):
        market_balance = market_balance * (1.0 + market_monthly_rate) + monthly_sip
        # EPF: interest accrues on the OPENING balance (before this month's contribution).
        # Per Indian EPF rules, the current month's deposit does not earn interest in that month.
        opening_epf_balance = epf_principal_balance
        epf_principal_balance += monthly_epf
        epf_accrued_interest += opening_epf_balance * epf_monthly_simple_rate
        if month % 12 == 0:
            epf_principal_balance += epf_accrued_interest
            epf_accrued_interest = 0.0
        epf_effective_balance = epf_principal_balance + epf_accrued_interest
        history.append(
            {
                "month": float(month),
                "market_balance": market_balance,
                "epf_balance": epf_effective_balance,
                "total_balance": market_balance + epf_effective_balance,
                "age": age_now + month / 12.0,
            }
        )

    epf_future_value = epf_principal_balance + epf_accrued_interest
    nominal_future_value = market_balance + epf_future_value
    inflation_adjusted_value = (
        nominal_future_value / ((1.0 + inflation_rate_decimal) ** years_to_retirement)
        if years_to_retirement > 0
        else nominal_future_value
    )

    return RetirementProjection(
        months_to_retirement=months_to_retirement,
        years_to_retirement=years_to_retirement,
        nominal_future_value=nominal_future_value,
        inflation_adjusted_value=inflation_adjusted_value,
        market_future_value=market_balance,
        epf_future_value=epf_future_value,
        history=history,
    )
