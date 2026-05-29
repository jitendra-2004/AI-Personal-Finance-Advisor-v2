from __future__ import annotations

import unittest

from calculators import calculate_dashboard_metrics, compare_tax_regimes, project_retirement_corpus, simulate_debt_payoff


class CalculatorTests(unittest.TestCase):
    def test_dashboard_metrics_handles_zero_income(self) -> None:
        metrics = calculate_dashboard_metrics(monthly_income=0.0, monthly_expenses=25000.0, total_debt=100000.0)

        self.assertEqual(metrics.savings_rate_pct, 0.0)
        self.assertEqual(metrics.debt_to_income_ratio_pct, 0.0)

    def test_dashboard_metrics_rejects_invalid_income(self) -> None:
        with self.assertRaises(ValueError):
            calculate_dashboard_metrics(monthly_income="abc", monthly_expenses=25000.0, total_debt=100000.0)

    def test_debt_simulation_returns_message_for_empty_debt_list(self) -> None:
        result = simulate_debt_payoff([], extra_monthly_payment=5000.0)

        self.assertTrue(result.completed)
        self.assertEqual(result.months_to_debt_free, 0)
        self.assertEqual(result.message, "No debt balances to simulate.")

    def test_tax_comparison_returns_known_regime_labels(self) -> None:
        comparison = compare_tax_regimes(
            1_200_000.0,
            age=30.0,
            is_salaried=True,
            deduction_80c=150_000.0,
            deduction_80d=25_000.0,
        )

        self.assertIn(comparison.recommended_regime, {"New Regime", "Old Regime", "Either"})

    def test_retirement_projection_handles_past_target_age(self) -> None:
        projection = project_retirement_corpus(
            current_age=60.0,
            target_retirement_age=55.0,
            current_market_investments=500_000.0,
            current_epf_balance=200_000.0,
            monthly_sip_amount=15_000.0,
            monthly_epf_contribution=6_000.0,
        )

        self.assertEqual(projection.months_to_retirement, 0)
        self.assertEqual(projection.nominal_future_value, 700_000.0)

    def test_retirement_projection_rejects_invalid_market_balance(self) -> None:
        with self.assertRaises(ValueError):
            project_retirement_corpus(
                current_age=60.0,
                target_retirement_age=65.0,
                current_market_investments="abc",
                current_epf_balance=200_000.0,
                monthly_sip_amount=15_000.0,
                monthly_epf_contribution=6_000.0,
            )


if __name__ == "__main__":
    unittest.main()
