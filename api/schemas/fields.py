"""Column names of the customer feature table (no pydantic needed)."""

from __future__ import annotations

CORE_FEATURES = [
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_avg",
    "clv_historical",
    "avg_basket_qty",
    "avg_basket_lines",
    "frequency_trend",
    "gap_variance",
    "seasonal_concentration",
    "return_rate",
    "discount_sensitivity",
    "engagement_score",
    "product_popularity",
]
CATEGORY_SHARES = [
    "cat_share_christmas",
    "cat_share_lighting_candles",
    "cat_share_bags_storage",
    "cat_share_kitchen_dining",
    "cat_share_home_decor",
    "cat_share_stationery_cards",
    "cat_share_toys_games",
    "cat_share_garden_outdoor",
    "cat_share_jewellery_accessories",
]
REQUIRED_COLUMNS = list(CORE_FEATURES)
OPTIONAL_COLUMNS = ["customer_id", "country", *CATEGORY_SHARES]
ALLOWED_COLUMNS = [*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS]
