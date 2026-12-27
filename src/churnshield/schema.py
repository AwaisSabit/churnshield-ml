"""The customer record schema: one source of truth for every module."""

TARGET = "churn"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "late_payments",
    "usage_gb",
    "download_speed_mbps",
]

BOOLEAN_FEATURES = [
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "paperless_billing",
]

CATEGORICAL_FEATURES = {
    "contract_type": ["month-to-month", "one-year", "two-year"],
    "payment_method": ["card", "bank-transfer", "cash", "auto-debit"],
    "internet_service": ["fiber", "dsl", "none"],
    "region": ["north", "central", "south", "east", "west"],
}

FEATURE_COLUMNS = NUMERIC_FEATURES + BOOLEAN_FEATURES + list(CATEGORICAL_FEATURES)
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET]

# Inclusive (min, max) ranges used for input validation.
NUMERIC_RANGES = {
    "tenure_months": (0, 120),
    "monthly_charges": (0, 20000),
    "total_charges": (0, 1000000),
    "support_tickets": (0, 50),
    "late_payments": (0, 24),
    "usage_gb": (0, 5000),
    "download_speed_mbps": (0, 2000),
}
