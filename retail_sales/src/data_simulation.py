import numpy as np
import pandas as pd

from src.config import RANDOM_SEED


def generate_retail_sales_data(start_date: str = "2023-01-01", end_date: str = "2024-12-31", random_seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    stores = pd.DataFrame([
        {"store_id": "S001", "store_name": "Mumbai Central", "city": "Mumbai", "cluster": "Metro", "footfall_index": 1.20},
        {"store_id": "S002", "store_name": "Bengaluru East", "city": "Bengaluru", "cluster": "Metro", "footfall_index": 1.10},
        {"store_id": "S003", "store_name": "Jaipur City", "city": "Jaipur", "cluster": "Tier-2", "footfall_index": 0.85},
    ])
    products = pd.DataFrame([
        {"item_id": "P001", "product_name": "Basmati Rice 5kg", "category": "Grocery", "brand": "DailyMart", "pack_size": "5 kg", "shelf_life_days": 365, "base_demand": 34, "price": 520, "unit_cost": 385, "supplier_lead_time_days": 5},
        {"item_id": "P002", "product_name": "Sunflower Oil 1L", "category": "Grocery", "brand": "KitchenPlus", "pack_size": "1 L", "shelf_life_days": 270, "base_demand": 48, "price": 145, "unit_cost": 104, "supplier_lead_time_days": 4},
        {"item_id": "P003", "product_name": "Whole Wheat Atta 10kg", "category": "Grocery", "brand": "DailyMart", "pack_size": "10 kg", "shelf_life_days": 180, "base_demand": 38, "price": 460, "unit_cost": 335, "supplier_lead_time_days": 6},
        {"item_id": "P004", "product_name": "Milk 1L", "category": "Dairy", "brand": "FreshFarm", "pack_size": "1 L", "shelf_life_days": 3, "base_demand": 82, "price": 68, "unit_cost": 49, "supplier_lead_time_days": 1},
        {"item_id": "P005", "product_name": "Curd 500g", "category": "Dairy", "brand": "FreshFarm", "pack_size": "500 g", "shelf_life_days": 7, "base_demand": 56, "price": 42, "unit_cost": 29, "supplier_lead_time_days": 1},
        {"item_id": "P006", "product_name": "Shampoo 650ml", "category": "Personal Care", "brand": "GlowCare", "pack_size": "650 ml", "shelf_life_days": 730, "base_demand": 14, "price": 340, "unit_cost": 214, "supplier_lead_time_days": 9},
        {"item_id": "P007", "product_name": "Toothpaste 200g", "category": "Personal Care", "brand": "SmilePro", "pack_size": "200 g", "shelf_life_days": 730, "base_demand": 22, "price": 115, "unit_cost": 72, "supplier_lead_time_days": 7},
        {"item_id": "P008", "product_name": "Laundry Detergent 2kg", "category": "Home Care", "brand": "CleanMax", "pack_size": "2 kg", "shelf_life_days": 900, "base_demand": 20, "price": 285, "unit_cost": 188, "supplier_lead_time_days": 8},
        {"item_id": "P009", "product_name": "Dark Chocolate 100g", "category": "Snacks", "brand": "ChocoBite", "pack_size": "100 g", "shelf_life_days": 270, "base_demand": 24, "price": 95, "unit_cost": 51, "supplier_lead_time_days": 5},
        {"item_id": "P010", "product_name": "Potato Chips 150g", "category": "Snacks", "brand": "Crunchy", "pack_size": "150 g", "shelf_life_days": 180, "base_demand": 46, "price": 55, "unit_cost": 31, "supplier_lead_time_days": 4},
        {"item_id": "P011", "product_name": "Instant Coffee 200g", "category": "Beverages", "brand": "CafePeak", "pack_size": "200 g", "shelf_life_days": 540, "base_demand": 16, "price": 310, "unit_cost": 206, "supplier_lead_time_days": 8},
        {"item_id": "P012", "product_name": "Green Tea 100 Bags", "category": "Beverages", "brand": "HerbalLeaf", "pack_size": "100 bags", "shelf_life_days": 540, "base_demand": 12, "price": 260, "unit_cost": 158, "supplier_lead_time_days": 10},
    ])
    category_multiplier = {"Grocery": 1.08, "Dairy": 1.25, "Personal Care": 0.72, "Home Care": 0.78, "Snacks": 1.15, "Beverages": 0.88}
    rows = []
    stock_state = {}
    for _, store in stores.iterrows():
        for _, product in products.iterrows():
            key = (store.store_id, product.item_id)
            stock_state[key] = int(product.base_demand * product.supplier_lead_time_days * rng.uniform(2.0, 3.5))
            reorder_threshold = product.base_demand * product.supplier_lead_time_days * rng.uniform(1.4, 2.2)
            reorder_amount = product.base_demand * rng.uniform(14, 24)
            for date in dates:
                dow = date.dayofweek
                week = int(date.isocalendar().week)
                month = date.month
                is_weekend = int(dow >= 5)
                festive = int(month in [10, 11, 12])
                summer = int(month in [4, 5, 6])
                holiday_flag = int((date.month, date.day) in [(1, 26), (8, 15), (10, 2), (12, 25)] or festive)
                promo_probability = 0.10 + (0.08 if festive else 0.0) + (0.04 if product.category in ["Snacks", "Beverages"] else 0.0)
                on_promo = int(rng.random() < promo_probability)
                discount_pct = float(rng.choice([0, 5, 10, 15, 20], p=[0.15, 0.20, 0.35, 0.20, 0.10]) if on_promo else 0)
                campaign_flag = int(on_promo and rng.random() < 0.35)
                weekly_effect = 1.20 if is_weekend else 0.96
                yearly_effect = 1 + 0.12 * np.sin(2 * np.pi * week / 52)
                promo_effect = 1 + discount_pct / 100 * rng.uniform(1.2, 2.1)
                festive_effect = 1.18 if festive and product.category in ["Snacks", "Beverages", "Personal Care"] else 1.0
                summer_effect = 1.22 if summer and product.category in ["Beverages", "Dairy"] else 1.0
                slow_trend = 1 + ((date - dates[0]).days / max(1, len(dates))) * rng.uniform(0.02, 0.16)
                demand_mean = product.base_demand * store.footfall_index * category_multiplier[product.category] * weekly_effect * yearly_effect * promo_effect * festive_effect * summer_effect * slow_trend
                true_demand = int(round(max(0, rng.normal(demand_mean, max(2.0, demand_mean * 0.18)))))
                on_hand_before_sale = stock_state[key]
                qty_sold = min(true_demand, on_hand_before_sale)
                stock_state[key] = max(0, on_hand_before_sale - qty_sold)
                stockout_flag = int(true_demand > on_hand_before_sale)
                if stock_state[key] <= reorder_threshold:
                    stock_state[key] += int(max(0, reorder_amount * rng.normal(1.0, 0.08)))
                rows.append({
                    "date": date, "store_id": store.store_id, "store_name": store.store_name, "city": store.city,
                    "cluster": store.cluster, "footfall_index": float(store.footfall_index), "item_id": product.item_id,
                    "product_name": product.product_name, "category": product.category, "brand": product.brand,
                    "pack_size": product.pack_size, "shelf_life_days": int(product.shelf_life_days), "price": float(product.price),
                    "unit_cost": float(product.unit_cost), "holding_cost_rate": 0.18, "ordering_cost": float(rng.integers(250, 750)),
                    "supplier_lead_time_days": int(product.supplier_lead_time_days), "on_promo": on_promo, "discount_pct": discount_pct,
                    "campaign_flag": campaign_flag, "holiday_flag": holiday_flag, "stock_on_hand": int(on_hand_before_sale),
                    "qty_sold": int(qty_sold), "stockout_flag": stockout_flag, "true_demand_simulated": int(true_demand)
                })
    return pd.DataFrame(rows).sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
