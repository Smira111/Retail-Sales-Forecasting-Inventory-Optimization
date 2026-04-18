# Interview Guide

One-minute explanation: I built a retail analytics system that forecasts product sales for each store and recommends when and how much inventory to reorder. Since real company data is private, I created a realistic simulation with products, stores, promotions, stock levels, stockouts and supplier lead times.

Technical explanation: The project uses SKU-store-date granularity, performs data quality checks, removes stockout-censored demand, engineers lag and rolling features, trains a Random Forest model, uses Croston/SBA-style fallback for intermittent demand, and converts forecasts into safety stock, reorder point and EOQ recommendations.

Business value: The project reduces stockout risk, supports demand planning, improves working-capital efficiency, and helps planners make faster replenishment decisions.

Key formulas:
- Safety Stock = z value times demand standard deviation during lead time
- Reorder Point = demand during lead time + safety stock
- EOQ = square root of ((2 times annual demand times ordering cost) / holding cost per unit)
