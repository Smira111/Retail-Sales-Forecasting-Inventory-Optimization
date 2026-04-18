import numpy as np
import pandas as pd
from scipy.stats import norm


def inventory_policy(forecast_values, residual_std: float, on_hand: float, lead_time_days: int, service_level: float, annual_demand: float, ordering_cost: float, unit_cost: float, holding_cost_rate: float) -> dict:
    forecast_values = np.asarray(forecast_values, dtype=float)
    lead_time_days = max(1, int(lead_time_days))
    lead_time_forecast = forecast_values[:lead_time_days] if len(forecast_values) >= lead_time_days else forecast_values
    mean_demand_lead_time = float(lead_time_forecast.sum())
    sigma_lead_time = float(max(residual_std, 1.0) * np.sqrt(lead_time_days))
    safety_stock = float(max(0, norm.ppf(service_level) * sigma_lead_time))
    reorder_point = float(mean_demand_lead_time + safety_stock)
    holding_cost_per_unit = float(max(unit_cost * holding_cost_rate, 0.01))
    eoq = float(np.sqrt((2 * max(annual_demand, 1) * max(ordering_cost, 1)) / holding_cost_per_unit))
    order_quantity = float(max(0, max(eoq, reorder_point - on_hand)))
    return {"lead_time_demand": mean_demand_lead_time, "demand_std_lead_time": sigma_lead_time, "safety_stock": safety_stock, "reorder_point": reorder_point, "eoq": eoq, "recommended_order_qty": order_quantity, "risk_status": "Reorder Now" if on_hand <= reorder_point else "Stock Sufficient"}


def build_inventory_recommendations(clean_df: pd.DataFrame, forecast_df: pd.DataFrame, residual_std: float, service_level: float = 0.95) -> pd.DataFrame:
    recommendations = []
    for (store_id, item_id), group in forecast_df.groupby(["store_id", "item_id"]):
        history = clean_df[(clean_df["store_id"] == store_id) & (clean_df["item_id"] == item_id)].sort_values("date")
        if history.empty:
            continue
        latest = history.iloc[-1]
        policy = inventory_policy(group.sort_values("date")["forecast_qty_sold"].to_numpy(), residual_std, float(latest["stock_on_hand"]), int(latest["supplier_lead_time_days"]), service_level, float(history.tail(365)["qty_sold"].sum()), float(latest["ordering_cost"]), float(latest["unit_cost"]), float(latest["holding_cost_rate"]))
        recommendations.append({"store_id": store_id, "store_name": latest["store_name"], "city": latest["city"], "item_id": item_id, "product_name": latest["product_name"], "category": latest["category"], "current_stock_on_hand": float(latest["stock_on_hand"]), "lead_time_days": int(latest["supplier_lead_time_days"]), "annual_demand_estimate": float(history.tail(365)["qty_sold"].sum()), "service_level": service_level, **policy})
    result = pd.DataFrame(recommendations)
    return result.sort_values(["risk_status", "recommended_order_qty"], ascending=[True, False]) if not result.empty else result
