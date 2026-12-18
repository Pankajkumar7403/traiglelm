"""Value normalisation for scoring (ADR-0007)."""

import pytest

from triagelm.evaluation.normalise import normalise_value


@pytest.mark.parametrize(
    ("key", "raw", "expected"),
    [
        ("product_name", "  Phone   Cover ", "phone cover"),
        ("product_name", "\uff30\uff28\uff2f\uff2e\uff25", "phone"),  # full-width PHONE, via NFKC
        ("order_id", "#4521", "4521"),
        ("order_id", "# 4521", "4521"),
        ("transaction_id", "TXN99", "txn99"),
        ("amount", "₹1,299", "1299"),
        ("amount", "Rs. 1,299.00", "1299"),
        ("amount", "1299.50", "1299.5"),
        ("amount", "1299.0", "1299"),
        ("amount", "two hundred", "two hundred"),
        ("amount", "\u20b9 1,29,999", "129999"),  # Indian grouping
        ("amount", "\u20b9\u0967\u0968\u096f\u096f", "1299"),  # Devanagari digits
        ("amount", "1299 + 500 delivery", "1299 + 500 delivery"),  # several numbers: no match
        ("phone_number", "98765", "98765"),
        ("phone_number", "n/a", "n/a"),
        ("pincode", "\u0967\u0967\u0966\u0966\u096f\u0968", "110092"),
        ("card_last4", "unknown", "unknown"),
        ("phone_number", "+91 98765 43210", "9876543210"),
        ("phone_number", "09876543210", "9876543210"),
        ("pincode", "110 092", "110092"),
        ("card_last4", "xx-1234", "1234"),
        ("billing_month", "2026-11", "2026-11"),
        ("reason", "fraud", "fraud"),
    ],
)
def test_normalise_value(key: str, raw: str, expected: str) -> None:
    assert normalise_value(key, raw) == expected
