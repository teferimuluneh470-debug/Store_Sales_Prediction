# Store Sales Business Insights Report (Stage 5)

This report summarizes the key patterns discovered across **3,000,888 historical sales records** (54 stores, 33 product families, from January 2013 to August 2017) using the polished visualizations saved in `reports/figures/`.

## 1. Overall Growth & Time Trends
- **Consistent Multi-Year Growth:** Daily system-wide sales climbed steadily from 2013 through 2017:
- **2013**: 140,419,008 total units (385,767 units/day across 364 days)
- **2014**: 209,474,240 total units (575,479 units/day across 364 days)
- **2015**: 240,880,096 total units (661,759 units/day across 364 days)
- **2016**: 288,654,528 total units (790,834 units/day across 365 days)
- **2017**: 194,217,072 total units (855,582 units/day across 227 days)
- **Single Highest Sales Day:** `2017-04-01` reached **1,463,084 units** (average daily system sales across the whole period: **637,556 units**).
- **Strong December Holiday Seasonality:** Every year peaks sharply in December (especially `2016-12`), making year-end inventory and staffing planning critical.

## 2. Store & Product Category Performance
- **Top Performing Store:** Store **44 (Quito, Type A)** leads all 54 stores with **62,087,552 total sales**.
- **Store Type Matters:** Type `A` stores are the highest-volume locations, averaging more than twice the sales per record of Type `D` and over three times Type `C`.
- **High Revenue Concentration:** Just **5 product families** (`GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`) generate **78.72%** of all unit sales across the 33 categories.

## 3. Impact of Promotions
Promotions are one of the strongest levers store managers control:
- **0 items**: 158.2 average sales/row
- **1-5 items**: 645.3 average sales/row
- **6-20 items**: 1,254.4 average sales/row
- **21-50 items**: 2,167.0 average sales/row
- **51+ items**: 3,540.4 average sales/row

## 4. Impact of Holidays & Events
- **Active Holidays vs Regular Days:** Average sales on active holidays reach **423.5** vs **352.1** on regular days (and **417.1** during special events).
- **Scope Matters:** National holidays average **424.4** and regional holidays average **229.7**, compared to **354.3** on non-holidays.

## 5. Sales Distribution Takeaways for Modeling
- **31.30%** of store-family-day rows have zero sales, while the positive sales distribution is strongly right-skewed (Overall Median = **11.0**, Overall Mean = **357.8**, 99th percentile = **5,507.0**).
- Taking `log(1 + sales)` balances the wide spread of numbers, confirming that **RMSLE** and log-aware features will be valuable when we train our Machine Learning models in Stages 6–8.
