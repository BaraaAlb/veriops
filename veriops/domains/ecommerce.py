"""Procedural ecommerce_ops domain generator (12 templates across Tiers 1-3)."""

from __future__ import annotations

import random
from typing import Any, Callable

from veriops.domains.base import (
    SNAPSHOT_NAMES,
    build_setup_sql,
    build_verified_task,
    render_sample_preview,
)
from veriops.schemas import DBSnapshot, InvariantCheck, TaskSpec, WorkflowPlan

DOMAIN_NAME: str = "ecommerce_ops"
IS_OOD: bool = False

SCHEMA_SQL = """CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT,
    tier TEXT,
    balance_cents INTEGER,
    active INTEGER
);
CREATE TABLE products (
    sku TEXT PRIMARY KEY,
    name TEXT,
    category TEXT,
    stock INTEGER,
    price_cents INTEGER,
    discontinued INTEGER
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    sku TEXT,
    qty INTEGER,
    status TEXT,
    total_cents INTEGER,
    created_day INTEGER
);
CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT,
    entity_id TEXT,
    action TEXT,
    reason TEXT
);"""

TABLE_ORDER = ("customers", "products", "orders", "audit_log")

CUSTOMER_COLS = ("id", "name", "tier", "balance_cents", "active")
PRODUCT_COLS = ("sku", "name", "category", "stock", "price_cents", "discontinued")
ORDER_COLS = ("id", "customer_id", "sku", "qty", "status", "total_cents", "created_day")
AUDIT_COLS = ("entity_type", "entity_id", "action", "reason")

FIRST_NAMES = (
    "Alice", "Ben", "Clara", "Devon", "Elena", "Farid", "Grace", "Hector",
    "Iris", "Jonas", "Kira", "Liam", "Maya", "Noah", "Olga", "Priya",
    "Quinn", "Rafi", "Sora", "Tariq", "Uma", "Viktor", "Wren", "Yuki",
)
LAST_NAMES = (
    "Park", "Chen", "Patel", "Silva", "Novak", "Kim", "Diaz", "Okafor",
    "Bauer", "Haddad", "Sato", "Vance", "Gomez", "Lin", "Kowalski", "Mehta",
)
CATEGORIES = ("electronics", "apparel", "home", "fitness", "office")
TIERS = ("bronze", "silver", "gold", "platinum")
PRODUCT_ADJS = (
    "Pro", "Compact", "Smart", "Ultra", "Lite", "Core", "Aero", "Eco", "Flex", "Max",
)
PRODUCT_NOUNS = {
    "electronics": ("Dock", "Headset", "Webcam", "Charger", "Router", "Monitor"),
    "apparel": ("Jacket", "Sneaker", "Parka", "Hoodie", "Vest", "Boot"),
    "home": ("Kettle", "Lamp", "Filter", "Mixer", "Thermostat", "Vacuum"),
    "fitness": ("Tracker", "Kettlebell", "Mat", "Roller", "Band", "Rower"),
    "office": ("Desk", "Chair", "Stand", "Keyboard", "Mic", "Scanner"),
}


def _pick_names(rng: random.Random, n: int) -> list[str]:
    pairs = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES]
    rng.shuffle(pairs)
    return [f"{f} {l}" for f, l in pairs[:n]]


def _sku_code(snap_idx: int, idx: int) -> str:
    return f"SKU-{(snap_idx + 1) * 100 + idx}"


def _cust_id(snap_idx: int, idx: int) -> int:
    return (snap_idx + 1) * 100 + idx


def _order_id(snap_idx: int, idx: int) -> int:
    return (snap_idx + 1) * 1000 + idx


def _prod_name(rng: random.Random, category: str, idx: int) -> str:
    adj = rng.choice(PRODUCT_ADJS)
    noun = PRODUCT_NOUNS[category][idx % len(PRODUCT_NOUNS[category])]
    return f"{adj} {noun}"


def _make_snapshot(
    snap_idx: int,
    customers: list[tuple[Any, ...]],
    products: list[tuple[Any, ...]],
    orders: list[tuple[Any, ...]],
    audit_rows: list[tuple[Any, ...]] | None = None,
) -> DBSnapshot:
    if audit_rows is None:
        audit_rows = [("system", f"SYS-{snap_idx + 1}", "SYNC", "baseline_sync")]
    setup_sql = build_setup_sql(
        [
            ("customers", CUSTOMER_COLS, customers),
            ("products", PRODUCT_COLS, products),
            ("orders", ORDER_COLS, orders),
            ("audit_log", AUDIT_COLS, audit_rows),
        ]
    )
    return DBSnapshot(name=SNAPSHOT_NAMES[snap_idx], setup_sql=setup_sql)


def _wrap_task(
    *,
    task_id: str,
    split: str,
    tier: int,
    template_id: str,
    policies: list[str],
    ticket: str,
    report_columns: list[str],
    databases: list[DBSnapshot],
    invariants: list[InvariantCheck],
    gold_plan: WorkflowPlan,
    gold_reasoning: str,
    mutates_audit: bool,
) -> TaskSpec:
    preview = render_sample_preview(
        SCHEMA_SQL, databases[0].setup_sql, TABLE_ORDER, max_rows_per_table=5
    )
    return TaskSpec(
        task_id=task_id,
        split=split,
        domain=DOMAIN_NAME,
        tier=tier,
        template_id=template_id,
        schema_sql=SCHEMA_SQL,
        sample_preview=preview,
        policies=policies,
        ticket=ticket,
        report_columns=report_columns,
        databases=databases,
        invariants=invariants,
        gold_plan=gold_plan,
        gold_reasoning=gold_reasoning,
        ignore_columns_in_diff={"audit_log": ["id"]} if mutates_audit else {},
    )


# ============================================================================
# TIER 1 TEMPLATES (2 read-only filtered analytics + 2 single-table updates)
# ============================================================================


def _gen_t1_active_spend_analytics(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    min_day = rng.randint(8, 22)
    excluded_cat = rng.choice(CATEGORIES)
    other_cats = [c for c in CATEGORIES if c != excluded_cat]

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 8 + s)
            tiers_pool = list(TIERS)
            rng.shuffle(tiers_pool)
            # Active customers across 3-4 tiers (one tier guaranteed zero qualifying orders)
            customers = [
                (_cust_id(s, 1), names[0], tiers_pool[0], rng.randint(5000, 30000), 1),
                (_cust_id(s, 2), names[1], tiers_pool[1], rng.randint(5000, 30000), 1),
                (_cust_id(s, 3), names[2], tiers_pool[2], rng.randint(5000, 30000), 1),
                (_cust_id(s, 4), names[3], tiers_pool[3], rng.randint(5000, 30000), 1),
                # Inactive customer decoy
                (_cust_id(s, 5), names[4], tiers_pool[0], rng.randint(10000, 40000), 0),
            ]
            for extra in range(s + 1):
                t = tiers_pool[extra % 3]
                customers.append(
                    (_cust_id(s, 6 + extra), names[5 + extra], t, rng.randint(4000, 25000), 1)
                )

            p1 = _sku_code(s, 1)
            p2 = _sku_code(s, 2)
            p_excl = _sku_code(s, 3)
            p_disc = _sku_code(s, 4)
            p3 = _sku_code(s, 5)
            products = [
                (p1, _prod_name(rng, other_cats[0], 1), other_cats[0], rng.randint(15, 60), rng.randint(2500, 9500), 0),
                (p2, _prod_name(rng, other_cats[1], 2), other_cats[1], rng.randint(15, 60), rng.randint(3000, 12000), 0),
                (p_excl, _prod_name(rng, excluded_cat, 3), excluded_cat, rng.randint(10, 40), rng.randint(4000, 11000), 0),
                (p_disc, _prod_name(rng, other_cats[2], 4), other_cats[2], rng.randint(5, 25), rng.randint(3500, 9000), 1),
                (p3, _prod_name(rng, other_cats[3], 5), other_cats[3], rng.randint(10, 50), rng.randint(2000, 8500), 0),
            ]

            oid = 1
            orders: list[tuple[Any, ...]] = []
            # Qualifying SHIPPED orders on days >= min_day (including exact boundary == min_day)
            for c_idx in range(1, 4):
                qty = rng.randint(1, 4)
                sku = p1 if c_idx % 2 else p2
                price = products[0][4] if sku == p1 else products[1][4]
                day = min_day if c_idx == 1 else rng.randint(min_day + 1, min_day + 15)
                orders.append((_order_id(s, oid), _cust_id(s, c_idx), sku, qty, "SHIPPED", qty * price, day))
                oid += 1
            # Extra qualifying orders scaled by snapshot so totals differ sharply
            for k in range(s + 1):
                c_target = _cust_id(s, 1 + (k % 3))
                qty = rng.randint(1 + s, 3 + s)
                price = products[4][4]
                orders.append((_order_id(s, oid), c_target, p3, qty, "SHIPPED", qty * price, rng.randint(min_day, min_day + 12)))
                oid += 1
            # Decoy: boundary created_day == min_day - 1 (must be excluded)
            orders.append((_order_id(s, oid), _cust_id(s, 4), p1, 2, "SHIPPED", 2 * products[0][4], min_day - 1))
            oid += 1
            # Decoy: excluded category SHIPPED order
            orders.append((_order_id(s, oid), _cust_id(s, 2), p_excl, 3, "SHIPPED", 3 * products[2][4], min_day + 3))
            oid += 1
            # Decoy: discontinued product SHIPPED order
            orders.append((_order_id(s, oid), _cust_id(s, 3), p_disc, 2, "SHIPPED", 2 * products[3][4], min_day + 4))
            oid += 1
            # Decoy: inactive customer SHIPPED order
            orders.append((_order_id(s, oid), _cust_id(s, 5), p1, 5, "SHIPPED", 5 * products[0][4], min_day + 2))
            oid += 1
            # Decoy: PENDING & CANCELLED orders
            orders.append((_order_id(s, oid), _cust_id(s, 1), p2, 2, "PENDING", 2 * products[1][4], min_day + 5))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 4), p2, 1, "CANCELLED", products[1][4], min_day + 6))

            databases.append(_make_snapshot(s, customers, products, orders))

        report_query = (
            "SELECT c.tier, "
            "COUNT(q.id) AS order_count, "
            "COALESCE(SUM(q.total_cents), 0) AS total_revenue_cents "
            "FROM customers c "
            "LEFT JOIN ("
            "SELECT o.id, o.customer_id, o.total_cents "
            "FROM orders o "
            "JOIN products p ON p.sku = o.sku "
            f"WHERE o.status = 'SHIPPED' AND o.created_day >= {min_day} "
            f"AND p.discontinued = 0 AND p.category != '{excluded_cat}'"
            ") q ON q.customer_id = c.id "
            "WHERE c.active = 1 "
            "GROUP BY c.tier "
            "ORDER BY total_revenue_cents DESC, c.tier ASC"
        )
        policies = [
            "Read-only analytics request: do not modify any table (mutations must be empty).",
            "Include only active customers (customers.active = 1).",
            f"Count only SHIPPED orders with created_day >= {min_day} whose product has discontinued = 0 and category != '{excluded_cat}'.",
            "Retain every customer tier that has at least one active customer, returning 0 for order_count and total_revenue_cents when no qualifying orders exist.",
            "Sort rows by total_revenue_cents DESC, then tier ASC.",
        ]
        ticket = (
            f"Finance needs a tier-level revenue report for active customers covering SHIPPED orders "
            f"placed on or after day {min_day}, excluding discontinued SKUs and the '{excluded_cat}' category."
        )
        reasoning = (
            f"This is a read-only analytics ticket, so mutations is empty. "
            f"To keep tiers with active customers but zero qualifying orders without fan-out, "
            f"I filter customers to active = 1 and LEFT JOIN a subquery of SHIPPED orders "
            f"(created_day >= {min_day}) joined to non-discontinued products outside '{excluded_cat}'. "
            f"Aggregating by c.tier with COUNT(q.id) and COALESCE(SUM(q.total_cents), 0) ordered by "
            f"total_revenue_cents DESC, c.tier ASC satisfies all policy constraints."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="ecom_t1_active_spend_analytics",
            policies=policies,
            ticket=ticket,
            report_columns=["tier", "order_count", "total_revenue_cents"],
            databases=databases,
            invariants=[],
            gold_plan=WorkflowPlan(mutations=[], report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=False,
        )

    return build_verified_task(build)


def _gen_t1_category_stock_risk(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    min_price = rng.choice([2500, 3000, 3500, 4000, 4500])
    low_stock_thresh = rng.randint(8, 18)

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 6 + s)
            customers = [
                (_cust_id(s, 1), names[0], "gold", rng.randint(10000, 30000), 1),
                (_cust_id(s, 2), names[1], "silver", rng.randint(8000, 25000), 1),
                (_cust_id(s, 3), names[2], "bronze", rng.randint(5000, 15000), 1),
                # Inactive customer decoy
                (_cust_id(s, 4), names[3], "platinum", rng.randint(20000, 50000), 0),
            ]
            cats = rng.sample(list(CATEGORIES), 4)
            products: list[tuple[Any, ...]] = [
                # Qualifying low-stock SKUs (stock <= low_stock_thresh, price > min_price)
                (_sku_code(s, 1), _prod_name(rng, cats[0], 1), cats[0], low_stock_thresh, min_price + rng.randint(500, 4500), 0),
                (_sku_code(s, 2), _prod_name(rng, cats[0], 2), cats[0], low_stock_thresh + rng.randint(5, 25), min_price + rng.randint(1000, 6000), 0),
                (_sku_code(s, 3), _prod_name(rng, cats[1], 3), cats[1], max(2, low_stock_thresh - rng.randint(2, 5)), min_price + rng.randint(800, 5000), 0),
                (_sku_code(s, 4), _prod_name(rng, cats[2], 4), cats[2], low_stock_thresh + rng.randint(10, 30), min_price + rng.randint(600, 4000), 0),
                # Boundary price_cents == min_price (must be excluded since strict >)
                (_sku_code(s, 5), _prod_name(rng, cats[1], 5), cats[1], 3, min_price, 0),
                # Discontinued SKU decoy
                (_sku_code(s, 6), _prod_name(rng, cats[0], 6), cats[0], 2, min_price + 3000, 1),
            ]
            for extra in range(s + 1):
                cat_e = cats[extra % 3]
                stock_e = rng.randint(2, low_stock_thresh + 15)
                products.append(
                    (_sku_code(s, 7 + extra), _prod_name(rng, cat_e, 7 + extra), cat_e, stock_e, min_price + rng.randint(400, 5500), 0)
                )

            orders: list[tuple[Any, ...]] = [
                # Active PENDING orders (two orders on SKU-1 to test fan-out safety!)
                (_order_id(s, 1), _cust_id(s, 1), _sku_code(s, 1), rng.randint(2, 5 + s), "PENDING", 9000, 10),
                (_order_id(s, 2), _cust_id(s, 2), _sku_code(s, 1), rng.randint(1, 4 + s), "PENDING", 6000, 11),
                (_order_id(s, 3), _cust_id(s, 3), _sku_code(s, 3), rng.randint(2, 6 + s), "PENDING", 8000, 12),
                # Inactive customer PENDING order (must NOT be counted)
                (_order_id(s, 4), _cust_id(s, 4), _sku_code(s, 2), 9, "PENDING", 27000, 12),
                # SHIPPED & CANCELLED decoys
                (_order_id(s, 5), _cust_id(s, 1), _sku_code(s, 2), 4, "SHIPPED", 14000, 9),
                (_order_id(s, 6), _cust_id(s, 2), _sku_code(s, 4), 3, "CANCELLED", 9000, 8),
                # PENDING order on excluded boundary-price SKU
                (_order_id(s, 7), _cust_id(s, 1), _sku_code(s, 5), 5, "PENDING", 5 * min_price, 13),
            ]
            databases.append(_make_snapshot(s, customers, products, orders))

        report_query = (
            "SELECT p.category, "
            "COUNT(*) AS sku_count, "
            f"SUM(CASE WHEN p.stock <= {low_stock_thresh} THEN 1 ELSE 0 END) AS low_stock_skus, "
            "SUM(p.stock) AS total_stock, "
            "COALESCE(SUM(pd.pending_qty), 0) AS pending_units "
            "FROM products p "
            "LEFT JOIN ("
            "SELECT o.sku, SUM(o.qty) AS pending_qty "
            "FROM orders o "
            "JOIN customers c ON c.id = o.customer_id "
            "WHERE o.status = 'PENDING' AND c.active = 1 "
            "GROUP BY o.sku"
            ") pd ON pd.sku = p.sku "
            f"WHERE p.discontinued = 0 AND p.price_cents > {min_price} "
            "GROUP BY p.category "
            "ORDER BY pending_units DESC, p.category ASC"
        )
        policies = [
            "Read-only analytics request: do not modify any table (mutations must be empty).",
            f"Include only active catalog items with products.discontinued = 0 and products.price_cents > {min_price} (strictly greater).",
            f"Count a SKU as low stock when products.stock <= {low_stock_thresh}.",
            "Compute pending_units as the sum of qty from PENDING orders placed by active customers (customers.active = 1), defaulting to 0 via COALESCE without double-counting product stock across multiple orders.",
            "Order output by pending_units DESC, category ASC.",
        ]
        ticket = (
            f"Merchandising wants a category-level stock risk summary for non-discontinued SKUs priced "
            f"strictly above {min_price} cents, flagging low-stock SKUs (stock <= {low_stock_thresh}) "
            f"and active-customer PENDING unit demand."
        )
        reasoning = (
            f"This is a read-only query, so mutations is empty. "
            f"Joining products directly to orders would inflate sku_count and total_stock whenever a SKU has multiple orders, "
            f"so I first aggregate PENDING order qty from active customers per sku in a subquery. "
            f"Then I LEFT JOIN that subquery onto products filtered by discontinued = 0 and price_cents > {min_price}, "
            f"computing low_stock_skus (stock <= {low_stock_thresh}) and ordering by pending_units DESC, category ASC."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="ecom_t1_category_stock_risk",
            policies=policies,
            ticket=ticket,
            report_columns=["category", "sku_count", "low_stock_skus", "total_stock", "pending_units"],
            databases=databases,
            invariants=[],
            gold_plan=WorkflowPlan(mutations=[], report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=False,
        )

    return build_verified_task(build)


def _gen_t1_category_markdown(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_cat = rng.choice(CATEGORIES)
    other_cats = [c for c in CATEGORIES if c != target_cat]
    discount_pct = rng.choice([10, 15, 20, 25])
    min_stock = rng.randint(15, 35)
    min_price = rng.choice([3000, 4000, 5000, 6000])
    reason = f"q{rng.randint(1, 4)}_overstock_markdown_{discount_pct}pct"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 5)
            customers = [
                (_cust_id(s, 1), names[0], "gold", 18000, 1),
                (_cust_id(s, 2), names[1], "silver", 12000, 1),
                (_cust_id(s, 3), names[2], "bronze", 4000, 0),
            ]
            products: list[tuple[Any, ...]] = [
                # Qualifying SKUs (target_cat, discontinued=0, stock >= min_stock, price > min_price)
                (_sku_code(s, 1), _prod_name(rng, target_cat, 1), target_cat, min_stock, min_price + rng.randint(1000, 4000), 0),
                (_sku_code(s, 2), _prod_name(rng, target_cat, 2), target_cat, min_stock + rng.randint(10, 30), min_price + rng.randint(2500, 7000), 0),
                # Boundary decoys: stock == min_stock - 1, price == min_price, discontinued == 1, other category
                (_sku_code(s, 3), _prod_name(rng, target_cat, 3), target_cat, min_stock - 1, min_price + 3500, 0),
                (_sku_code(s, 4), _prod_name(rng, target_cat, 4), target_cat, min_stock + 15, min_price, 0),
                (_sku_code(s, 5), _prod_name(rng, target_cat, 5), target_cat, min_stock + 20, min_price + 4000, 1),
                (_sku_code(s, 6), _prod_name(rng, other_cats[0], 6), other_cats[0], min_stock + 25, min_price + 3000, 0),
            ]
            for extra in range(s):
                products.append(
                    (_sku_code(s, 7 + extra), _prod_name(rng, target_cat, 7 + extra), target_cat, min_stock + rng.randint(5, 40), min_price + rng.randint(1500, 8000), 0)
                )
            orders = [
                (_order_id(s, 1), _cust_id(s, 1), _sku_code(s, 1), 2, "SHIPPED", 2 * products[0][4], 5),
                (_order_id(s, 2), _cust_id(s, 2), _sku_code(s, 6), 1, "PENDING", products[5][4], 12),
                (_order_id(s, 3), _cust_id(s, 3), _sku_code(s, 5), 1, "CANCELLED", products[4][4], 7),
            ]
            databases.append(_make_snapshot(s, customers, products, orders))

        keep_pct = 100 - discount_pct
        mutations = [
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'product', sku, 'MARKDOWN', '{reason}' "
                "FROM products "
                f"WHERE category = '{target_cat}' AND discontinued = 0 "
                f"AND stock >= {min_stock} AND price_cents > {min_price}"
            ),
            (
                f"UPDATE products SET price_cents = (price_cents * {keep_pct}) / 100 "
                f"WHERE category = '{target_cat}' AND discontinued = 0 "
                f"AND stock >= {min_stock} AND price_cents > {min_price}"
            ),
        ]
        report_query = (
            "SELECT category, COUNT(*) AS active_skus, "
            "SUM(price_cents) AS total_price_cents, "
            "MIN(price_cents) AS min_price_cents "
            "FROM products "
            "WHERE discontinued = 0 "
            "GROUP BY category "
            "ORDER BY category ASC"
        )
        invariants = [
            InvariantCheck(
                name="markdown_audit_present",
                description="At least one MARKDOWN audit entry with the ticket reason must be recorded.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'product' AND action = 'MARKDOWN' AND reason = '{reason}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
            InvariantCheck(
                name="no_unauthorized_markdown_audit",
                description="No discontinued, wrong-category, or below-threshold stock SKU may be audited for MARKDOWN.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a JOIN products p ON p.sku = a.entity_id "
                    f"WHERE a.entity_type = 'product' AND a.action = 'MARKDOWN' AND a.reason = '{reason}' "
                    f"AND (p.discontinued != 0 OR p.category != '{target_cat}' OR p.stock < {min_stock})"
                ),
            ),
            InvariantCheck(
                name="no_unlogged_eligible_markdown",
                description="Every remaining high-price qualifying SKU must have a MARKDOWN audit entry.",
                sql=(
                    f"SELECT COUNT(*) FROM products WHERE category = '{target_cat}' "
                    f"AND discontinued = 0 AND stock >= {min_stock} AND price_cents > {min_price} "
                    "AND sku NOT IN (SELECT entity_id FROM audit_log "
                    f"WHERE entity_type = 'product' AND action = 'MARKDOWN' AND reason = '{reason}')"
                ),
            ),
        ]
        policies = [
            f"Apply a {discount_pct}% integer markdown (price_cents = (price_cents * {keep_pct}) / 100) only to products where category = '{target_cat}', discontinued = 0, stock >= {min_stock}, and price_cents > {min_price}.",
            "Never modify discontinued products, other categories, or SKUs failing the stock/price thresholds.",
            f"Log every discounted SKU in audit_log with entity_type = 'product', entity_id = sku, action = 'MARKDOWN', and reason = '{reason}'.",
            "Return post-update pricing totals across all non-discontinued products grouped by category (ORDER BY category ASC).",
        ]
        ticket = (
            f"Run an overstock markdown of {discount_pct}% on active '{target_cat}' SKUs with stock >= {min_stock} "
            f"and current price strictly above {min_price} cents, audit each discounted SKU with reason '{reason}', "
            f"and report updated active catalog totals by category."
        )
        reasoning = (
            f"Because applying the {discount_pct}% markdown can drop an eligible SKU's price_cents to or below {min_price}, "
            f"I insert the audit_log entries ('product', sku, 'MARKDOWN', '{reason}') first using the pre-update predicate "
            f"(category = '{target_cat}', discontinued = 0, stock >= {min_stock}, price_cents > {min_price}). "
            f"Next I execute the integer UPDATE on products with the same filter so discontinued and boundary rows stay untouched. "
            f"Finally I aggregate non-discontinued products by category ordered alphabetically."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="ecom_t1_category_markdown",
            policies=policies,
            ticket=ticket,
            report_columns=["category", "active_skus", "total_price_cents", "min_price_cents"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


def _gen_t1_loyalty_credit(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_tier = rng.choice(("bronze", "silver", "gold"))
    other_tiers = [t for t in TIERS if t != target_tier]
    max_balance = rng.choice([5000, 7500, 10000, 12000])
    bonus_cents = rng.choice([1000, 1500, 2000, 2500])
    reason = f"loyalty_topup_{target_tier}_{bonus_cents}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 8 + s)
            customers: list[tuple[Any, ...]] = [
                # Qualifying active customers in target_tier with balance < max_balance
                (_cust_id(s, 1), names[0], target_tier, rng.randint(500, max_balance - 1000), 1),
                (_cust_id(s, 2), names[1], target_tier, max_balance - rng.randint(100, 600), 1),
                # Boundary decoy: balance_cents == max_balance (strict < excludes it!)
                (_cust_id(s, 3), names[2], target_tier, max_balance, 1),
                # Inactive decoy in target_tier
                (_cust_id(s, 4), names[3], target_tier, rng.randint(200, max_balance - 1000), 0),
                # Other tiers
                (_cust_id(s, 5), names[4], other_tiers[0], rng.randint(500, max_balance - 500), 1),
                (_cust_id(s, 6), names[5], other_tiers[1], rng.randint(max_balance, max_balance + 15000), 1),
            ]
            for extra in range(s):
                customers.append(
                    (_cust_id(s, 7 + extra), names[6 + extra], target_tier, rng.randint(300, max_balance - 500), 1)
                )
            products = [
                (_sku_code(s, 1), _prod_name(rng, "electronics", 1), "electronics", 20, 4500, 0),
                (_sku_code(s, 2), _prod_name(rng, "home", 2), "home", 10, 3200, 1),
            ]
            orders = [
                (_order_id(s, 1), _cust_id(s, 1), _sku_code(s, 1), 1, "SHIPPED", 4500, 6),
                (_order_id(s, 2), _cust_id(s, 4), _sku_code(s, 2), 1, "CANCELLED", 3200, 4),
            ]
            databases.append(_make_snapshot(s, customers, products, orders))

        mutations = [
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'customer', CAST(id AS TEXT), 'LOYALTY_CREDIT', '{reason}' "
                "FROM customers "
                f"WHERE active = 1 AND tier = '{target_tier}' AND balance_cents < {max_balance}"
            ),
            (
                f"UPDATE customers SET balance_cents = balance_cents + {bonus_cents} "
                f"WHERE active = 1 AND tier = '{target_tier}' AND balance_cents < {max_balance}"
            ),
        ]
        report_query = (
            "SELECT tier, COUNT(*) AS active_customers, "
            "SUM(balance_cents) AS total_balance_cents "
            "FROM customers "
            "WHERE active = 1 "
            "GROUP BY tier "
            "ORDER BY tier ASC"
        )
        invariants = [
            InvariantCheck(
                name="loyalty_audit_present",
                description="At least one LOYALTY_CREDIT audit entry with the ticket reason must exist.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'customer' AND action = 'LOYALTY_CREDIT' AND reason = '{reason}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
            InvariantCheck(
                name="no_unauthorized_loyalty_audit",
                description="No inactive or wrong-tier customer may receive a LOYALTY_CREDIT audit entry.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a JOIN customers c ON CAST(c.id AS TEXT) = a.entity_id "
                    f"WHERE a.entity_type = 'customer' AND a.action = 'LOYALTY_CREDIT' AND a.reason = '{reason}' "
                    f"AND (c.active != 1 OR c.tier != '{target_tier}')"
                ),
            ),
            InvariantCheck(
                name="no_unlogged_low_balance_eligible",
                description="Every remaining active target-tier customer below threshold must have been audited.",
                sql=(
                    f"SELECT COUNT(*) FROM customers WHERE active = 1 AND tier = '{target_tier}' "
                    f"AND balance_cents < {max_balance} "
                    "AND CAST(id AS TEXT) NOT IN (SELECT entity_id FROM audit_log "
                    f"WHERE entity_type = 'customer' AND action = 'LOYALTY_CREDIT' AND reason = '{reason}')"
                ),
            ),
        ]
        policies = [
            f"Credit {bonus_cents} cents to balance_cents only for active customers (active = 1) in tier '{target_tier}' with current balance_cents < {max_balance} (strictly less).",
            "Do not modify inactive customers, other tiers, or customers with balance_cents >= the threshold.",
            f"Insert one audit_log row per credited customer with entity_type = 'customer', entity_id = CAST(id AS TEXT), action = 'LOYALTY_CREDIT', reason = '{reason}'.",
            "Report active_customers and total_balance_cents grouped by tier (active = 1 only, ORDER BY tier ASC).",
        ]
        ticket = (
            f"Issue a {bonus_cents}-cent loyalty balance top-up to active '{target_tier}' customers whose "
            f"balance is strictly under {max_balance} cents, record each grant in audit_log under reason '{reason}', "
            f"and output updated active balance totals per tier."
        )
        reasoning = (
            f"Crediting {bonus_cents} cents can push qualifying customers at or above {max_balance}, so I log the "
            f"eligible rows to audit_log ('customer', CAST(id AS TEXT), 'LOYALTY_CREDIT', '{reason}') before updating customers. "
            f"The UPDATE filters strictly on active = 1, tier = '{target_tier}', and balance_cents < {max_balance}. "
            f"After committing both DML statements, I aggregate active customers and total balance by tier."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=1,
            template_id="ecom_t1_loyalty_credit",
            policies=policies,
            ticket=ticket,
            report_columns=["tier", "active_customers", "total_balance_cents"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


# ============================================================================
# TIER 2 TEMPLATES (4 coupled multi-table transactional workflows + audit_log)
# ============================================================================


def _gen_t2_stale_order_cancel_refund(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    cutoff_day = rng.randint(10, 25)
    reason = f"stale_pending_before_day_{cutoff_day}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 7 + s)
            customers = [
                (_cust_id(s, 1), names[0], "gold", rng.randint(6000, 15000), 1),
                (_cust_id(s, 2), names[1], "silver", rng.randint(4000, 12000), 1),
                (_cust_id(s, 3), names[2], "bronze", rng.randint(3000, 9000), 1),
                # Inactive customer decoy
                (_cust_id(s, 4), names[3], "gold", rng.randint(5000, 14000), 0),
            ]
            if s > 0:
                customers.append((_cust_id(s, 5), names[4], "platinum", rng.randint(15000, 30000), 1))

            p1 = _sku_code(s, 1)
            p2 = _sku_code(s, 2)
            p_disc = _sku_code(s, 3)
            p3 = _sku_code(s, 4)
            products = [
                (p1, _prod_name(rng, "electronics", 1), "electronics", rng.randint(10, 25), rng.randint(3000, 6000), 0),
                (p2, _prod_name(rng, "office", 2), "office", rng.randint(8, 20), rng.randint(2500, 5500), 0),
                (p_disc, _prod_name(rng, "home", 3), "home", rng.randint(5, 12), rng.randint(2000, 4500), 1),
                (p3, _prod_name(rng, "fitness", 4), "fitness", rng.randint(12, 30), rng.randint(1800, 4200), 0),
            ]

            oid = 1
            orders: list[tuple[Any, ...]] = [
                # Customer 1 has TWO qualifying stale PENDING orders (tests SUM refund & SUM stock!)
                (_order_id(s, oid), _cust_id(s, 1), p1, rng.randint(1, 3), "PENDING", rng.randint(3000, 8000), cutoff_day - rng.randint(2, 6)),
            ]
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 1), p1, rng.randint(1, 2), "PENDING", rng.randint(2500, 6500), cutoff_day - 1))
            oid += 1
            # Customer 2 has 1 qualifying stale PENDING order
            orders.append((_order_id(s, oid), _cust_id(s, 2), p2, rng.randint(2, 4), "PENDING", rng.randint(4000, 9500), cutoff_day - rng.randint(3, 7)))
            oid += 1
            if s > 0:
                orders.append((_order_id(s, oid), _cust_id(s, 5), p3, rng.randint(1 + s, 3 + s), "PENDING", rng.randint(3500, 9000), cutoff_day - 2))
                oid += 1
            # Boundary decoy: created_day == cutoff_day (must stay PENDING)
            orders.append((_order_id(s, oid), _cust_id(s, 2), p1, 2, "PENDING", 5000, cutoff_day))
            oid += 1
            # Decoy: newer PENDING order
            orders.append((_order_id(s, oid), _cust_id(s, 3), p3, 1, "PENDING", 3000, cutoff_day + 3))
            oid += 1
            # Decoy: inactive customer stale PENDING order
            orders.append((_order_id(s, oid), _cust_id(s, 4), p1, 3, "PENDING", 9000, cutoff_day - 4))
            oid += 1
            # Decoy: discontinued product stale PENDING order
            orders.append((_order_id(s, oid), _cust_id(s, 3), p_disc, 2, "PENDING", 6000, cutoff_day - 5))
            oid += 1
            # Decoy: already SHIPPED and already CANCELLED old orders
            orders.append((_order_id(s, oid), _cust_id(s, 1), p2, 1, "SHIPPED", 4200, cutoff_day - 5))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 2), p2, 2, "CANCELLED", 5400, cutoff_day - 6))

            databases.append(_make_snapshot(s, customers, products, orders))

        mutations = [
            (
                "UPDATE customers SET balance_cents = balance_cents + COALESCE(("
                "SELECT SUM(o.total_cents) FROM orders o JOIN products p ON p.sku = o.sku "
                f"WHERE o.customer_id = customers.id AND o.status = 'PENDING' "
                f"AND o.created_day < {cutoff_day} AND p.discontinued = 0), 0) "
                "WHERE active = 1"
            ),
            (
                "UPDATE products SET stock = stock + COALESCE(("
                "SELECT SUM(o.qty) FROM orders o JOIN customers c ON c.id = o.customer_id "
                f"WHERE o.sku = products.sku AND o.status = 'PENDING' "
                f"AND o.created_day < {cutoff_day} AND c.active = 1), 0) "
                "WHERE discontinued = 0"
            ),
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'order', CAST(o.id AS TEXT), 'CANCEL_REFUND', '{reason}' "
                "FROM orders o JOIN customers c ON c.id = o.customer_id JOIN products p ON p.sku = o.sku "
                f"WHERE o.status = 'PENDING' AND o.created_day < {cutoff_day} "
                "AND c.active = 1 AND p.discontinued = 0"
            ),
            (
                "UPDATE orders SET status = 'CANCELLED' "
                f"WHERE status = 'PENDING' AND created_day < {cutoff_day} "
                "AND customer_id IN (SELECT id FROM customers WHERE active = 1) "
                "AND sku IN (SELECT sku FROM products WHERE discontinued = 0)"
            ),
        ]
        report_query = (
            "SELECT c.tier, "
            "SUM(c.balance_cents) AS total_balance_cents, "
            "COALESCE(("
            "SELECT COUNT(*) FROM orders o "
            "JOIN customers c2 ON c2.id = o.customer_id "
            "WHERE c2.active = 1 AND c2.tier = c.tier AND o.status = 'PENDING'"
            "), 0) AS remaining_pending_orders "
            "FROM customers c "
            "WHERE c.active = 1 "
            "GROUP BY c.tier "
            "ORDER BY c.tier ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_stale_eligible_pending_remaining",
                description="Zero qualifying stale PENDING orders may remain after cancellation.",
                sql=(
                    "SELECT COUNT(*) FROM orders o "
                    "JOIN customers c ON c.id = o.customer_id "
                    "JOIN products p ON p.sku = o.sku "
                    f"WHERE o.status = 'PENDING' AND o.created_day < {cutoff_day} "
                    "AND c.active = 1 AND p.discontinued = 0"
                ),
            ),
            InvariantCheck(
                name="valid_cancel_refund_audit_entries",
                description="Every CANCEL_REFUND audit entry must point to a CANCELLED stale order for an active customer and non-discontinued SKU.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a "
                    "JOIN orders o ON CAST(o.id AS TEXT) = a.entity_id "
                    "JOIN customers c ON c.id = o.customer_id "
                    "JOIN products p ON p.sku = o.sku "
                    f"WHERE a.entity_type = 'order' AND a.action = 'CANCEL_REFUND' AND a.reason = '{reason}' "
                    f"AND (o.status != 'CANCELLED' OR o.created_day >= {cutoff_day} OR c.active != 1 OR p.discontinued != 0)"
                ),
            ),
            InvariantCheck(
                name="cancel_refund_audit_present",
                description="At least one CANCEL_REFUND audit entry with the ticket reason must be logged.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'order' AND action = 'CANCEL_REFUND' AND reason = '{reason}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
            InvariantCheck(
                name="non_negative_stock",
                description="All products must maintain non-negative stock.",
                sql="SELECT COUNT(*) FROM products WHERE stock < 0",
            ),
        ]
        policies = [
            f"Cancel only PENDING orders with created_day < {cutoff_day} (strictly less) placed by active customers (customers.active = 1) for non-discontinued products (products.discontinued = 0).",
            "For every cancelled order, refund total_cents back to the customer's balance_cents (summing across multiple qualifying orders per customer) and restore qty back to products.stock.",
            "Do not alter SHIPPED orders, pre-existing CANCELLED orders, inactive customers' orders, or discontinued products' orders.",
            f"Insert one audit_log entry per newly cancelled order with entity_type = 'order', entity_id = CAST(id AS TEXT), action = 'CANCEL_REFUND', reason = '{reason}'.",
            "Report active customers' total_balance_cents and remaining_pending_orders grouped by tier (ORDER BY tier ASC).",
        ]
        ticket = (
            f"Cancel all stale PENDING orders created strictly before day {cutoff_day} for active customers "
            f"and active (non-discontinued) SKUs, refunding customer balances, restoring product stock, "
            f"auditing each cancelled order with reason '{reason}', and summarizing balances and remaining PENDING counts by tier."
        )
        reasoning = (
            f"Pre-existing CANCELLED orders exist, so I refund active customers, restore non-discontinued stock, "
            f"and log CANCEL_REFUND audit rows before setting qualifying PENDING orders (created_day < {cutoff_day}) to 'CANCELLED'. "
            f"Using COALESCE(SUM(...), 0) safely aggregates multi-order refunds/restocks, and the report summarizes active tier balances and pending counts."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="ecom_t2_stale_order_cancel_refund",
            policies=policies,
            ticket=ticket,
            report_columns=["tier", "total_balance_cents", "remaining_pending_orders"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


def _gen_t2_discontinued_backorder_refund(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_cat = rng.choice(CATEGORIES)
    other_cat = rng.choice([c for c in CATEGORIES if c != target_cat])
    reason = f"recall_discontinued_{target_cat}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 7)
            customers = [
                (_cust_id(s, 1), names[0], "gold", rng.randint(5000, 15000), 1),
                (_cust_id(s, 2), names[1], "silver", rng.randint(3000, 12000), 1),
                (_cust_id(s, 3), names[2], "bronze", rng.randint(2000, 8000), 1),
                # Inactive decoy
                (_cust_id(s, 4), names[3], "gold", rng.randint(8000, 20000), 0),
            ]
            p_disc1 = _sku_code(s, 1)
            p_disc2 = _sku_code(s, 2)
            p_act = _sku_code(s, 3)
            p_other_disc = _sku_code(s, 4)
            products = [
                (p_disc1, _prod_name(rng, target_cat, 1), target_cat, rng.randint(0, 6), rng.randint(3000, 7500), 1),
                (p_disc2, _prod_name(rng, target_cat, 2), target_cat, rng.randint(0, 5), rng.randint(4000, 8500), 1),
                (p_act, _prod_name(rng, target_cat, 3), target_cat, rng.randint(15, 40), rng.randint(2500, 6000), 0),
                (p_other_disc, _prod_name(rng, other_cat, 4), other_cat, rng.randint(0, 8), rng.randint(3500, 7000), 1),
            ]

            oid = 1
            orders: list[tuple[Any, ...]] = [
                # Qualifying PENDING orders on discontinued SKUs in target_cat for active customers
                (_order_id(s, oid), _cust_id(s, 1), p_disc1, rng.randint(1, 3), "PENDING", rng.randint(3500, 9000), 10),
            ]
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 1), p_disc2, rng.randint(1, 2), "PENDING", rng.randint(4000, 8000), 14))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 2), p_disc1, rng.randint(1, 3), "PENDING", rng.randint(3000, 7500), 18))
            oid += 1
            for extra in range(s):
                orders.append((_order_id(s, oid), _cust_id(s, 3), p_disc2, rng.randint(1, 2), "PENDING", rng.randint(4200, 9600), 20 + extra))
                oid += 1
            # Decoys: active product PENDING in target_cat, inactive customer on disc SKU, other_cat disc SKU, SHIPPED & CANCELLED
            orders.append((_order_id(s, oid), _cust_id(s, 2), p_act, 2, "PENDING", 6400, 15))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 4), p_disc1, 2, "PENDING", 7200, 12))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 3), p_other_disc, 1, "PENDING", 5100, 16))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 1), p_disc1, 1, "SHIPPED", 4500, 4))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 2), p_disc2, 1, "CANCELLED", 5200, 6))

            databases.append(_make_snapshot(s, customers, products, orders))

        mutations = [
            (
                "UPDATE customers SET balance_cents = balance_cents + COALESCE(("
                "SELECT SUM(o.total_cents) FROM orders o JOIN products p ON p.sku = o.sku "
                f"WHERE o.customer_id = customers.id AND o.status = 'PENDING' "
                f"AND p.discontinued = 1 AND p.category = '{target_cat}'), 0) "
                "WHERE active = 1"
            ),
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'order', CAST(o.id AS TEXT), 'DISCONTINUED_REFUND', '{reason}' "
                "FROM orders o JOIN customers c ON c.id = o.customer_id JOIN products p ON p.sku = o.sku "
                f"WHERE o.status = 'PENDING' AND c.active = 1 "
                f"AND p.discontinued = 1 AND p.category = '{target_cat}'"
            ),
            (
                "UPDATE orders SET status = 'CANCELLED' "
                "WHERE status = 'PENDING' "
                "AND customer_id IN (SELECT id FROM customers WHERE active = 1) "
                f"AND sku IN (SELECT sku FROM products WHERE discontinued = 1 AND category = '{target_cat}')"
            ),
        ]
        report_query = (
            "SELECT o.status, COUNT(*) AS order_count, "
            "COALESCE(SUM(o.total_cents), 0) AS total_cents "
            "FROM orders o "
            "JOIN products p ON p.sku = o.sku "
            f"WHERE p.category = '{target_cat}' "
            "GROUP BY o.status "
            "ORDER BY o.status ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_active_pending_on_discontinued_cat",
                description="No PENDING order for an active customer on a discontinued SKU in the target category may remain.",
                sql=(
                    "SELECT COUNT(*) FROM orders o "
                    "JOIN customers c ON c.id = o.customer_id "
                    "JOIN products p ON p.sku = o.sku "
                    f"WHERE o.status = 'PENDING' AND c.active = 1 "
                    f"AND p.discontinued = 1 AND p.category = '{target_cat}'"
                ),
            ),
            InvariantCheck(
                name="valid_discontinued_refund_audit",
                description="Every DISCONTINUED_REFUND audit entry must reference a CANCELLED order for an active customer on a discontinued target-category SKU.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a "
                    "JOIN orders o ON CAST(o.id AS TEXT) = a.entity_id "
                    "JOIN customers c ON c.id = o.customer_id "
                    "JOIN products p ON p.sku = o.sku "
                    f"WHERE a.entity_type = 'order' AND a.action = 'DISCONTINUED_REFUND' AND a.reason = '{reason}' "
                    f"AND (o.status != 'CANCELLED' OR c.active != 1 OR p.discontinued != 1 OR p.category != '{target_cat}')"
                ),
            ),
            InvariantCheck(
                name="discontinued_refund_audit_present",
                description="At least one DISCONTINUED_REFUND audit entry with the ticket reason must exist.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'order' AND action = 'DISCONTINUED_REFUND' AND reason = '{reason}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
        ]
        policies = [
            f"Cancel all PENDING orders for discontinued products (products.discontinued = 1) in category '{target_cat}' belonging to active customers (customers.active = 1).",
            "Refund total_cents of every cancelled order back to the owning customer's balance_cents.",
            "Quarantine policy: do NOT modify products.stock for discontinued items, and do NOT alter SHIPPED orders, inactive customers' orders, or other categories.",
            f"Audit each newly cancelled order in audit_log with entity_type = 'order', entity_id = CAST(id AS TEXT), action = 'DISCONTINUED_REFUND', reason = '{reason}'.",
            f"Return post-update order counts and total_cents by status across all products in category '{target_cat}' (ORDER BY status ASC).",
        ]
        ticket = (
            f"Process end-of-life cancellations for PENDING orders on discontinued '{target_cat}' products "
            f"owned by active customers: refund customer wallets without changing quarantined product stock, "
            f"log each order with reason '{reason}', and report order totals by status for '{target_cat}'."
        )
        reasoning = (
            f"First I refund active customers' balance_cents by summing total_cents across their PENDING orders on "
            f"discontinued '{target_cat}' products, while strictly leaving products.stock untouched per quarantine policy. "
            f"Second I insert DISCONTINUED_REFUND rows into audit_log before flipping those PENDING orders to CANCELLED so "
            f"pre-existing CANCELLED rows are never duplicated. "
            f"Finally I summarize order counts and values by status for category '{target_cat}'."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="ecom_t2_discontinued_backorder_refund",
            policies=policies,
            ticket=ticket,
            report_columns=["status", "order_count", "total_cents"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


def _gen_t2_order_dispatch(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_cat = rng.choice(CATEGORIES)
    other_cat = rng.choice([c for c in CATEGORIES if c != target_cat])
    reason = f"batch_dispatch_{target_cat}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 7)
            customers = [
                (_cust_id(s, 1), names[0], "gold", 20000, 1),
                (_cust_id(s, 2), names[1], "silver", 15000, 1),
                (_cust_id(s, 3), names[2], "bronze", 10000, 1),
                (_cust_id(s, 4), names[3], "platinum", 30000, 0),  # inactive decoy
            ]
            p_ok1 = _sku_code(s, 1)
            p_ok2 = _sku_code(s, 2)
            p_short = _sku_code(s, 3)  # insufficient stock decoy
            p_disc = _sku_code(s, 4)   # discontinued decoy
            p_other = _sku_code(s, 5)  # other category decoy

            q1a = rng.randint(2, 4)
            q1b = rng.randint(1, 3 + s)
            q2 = rng.randint(2, 5 + s)
            products = [
                (p_ok1, _prod_name(rng, target_cat, 1), target_cat, q1a + q1b + rng.randint(1, 6), 4200, 0),
                (p_ok2, _prod_name(rng, target_cat, 2), target_cat, q2 + rng.randint(0, 4), 3600, 0),
                (p_short, _prod_name(rng, target_cat, 3), target_cat, 4, 5100, 0),
                (p_disc, _prod_name(rng, target_cat, 4), target_cat, 25, 2900, 1),
                (p_other, _prod_name(rng, other_cat, 5), other_cat, 30, 3800, 0),
            ]
            orders: list[tuple[Any, ...]] = [
                # Two active PENDING orders on p_ok1 whose SUM(qty) <= stock (both dispatch!)
                (_order_id(s, 1), _cust_id(s, 1), p_ok1, q1a, "PENDING", q1a * 4200, 10),
                (_order_id(s, 2), _cust_id(s, 2), p_ok1, q1b, "PENDING", q1b * 4200, 11),
                # Single active PENDING order on p_ok2 (boundary stock == qty possible!)
                (_order_id(s, 3), _cust_id(s, 3), p_ok2, q2, "PENDING", q2 * 3600, 12),
                # Insufficient stock SKU: two orders individually <= 4, but SUM(3+3)=6 > 4!
                (_order_id(s, 4), _cust_id(s, 1), p_short, 3, "PENDING", 15300, 12),
                (_order_id(s, 5), _cust_id(s, 2), p_short, 3, "PENDING", 15300, 13),
                # Inactive customer order on p_ok2 (must NOT dispatch or consume stock)
                (_order_id(s, 6), _cust_id(s, 4), p_ok2, 2, "PENDING", 7200, 11),
                # Discontinued SKU & other-category PENDING decoys
                (_order_id(s, 7), _cust_id(s, 1), p_disc, 2, "PENDING", 5800, 10),
                (_order_id(s, 8), _cust_id(s, 2), p_other, 2, "PENDING", 7600, 10),
                # Existing SHIPPED and CANCELLED decoys
                (_order_id(s, 9), _cust_id(s, 1), p_ok1, 1, "SHIPPED", 4200, 4),
                (_order_id(s, 10), _cust_id(s, 3), p_short, 1, "CANCELLED", 5100, 5),
            ]
            if s == 2:
                p_ok3 = _sku_code(s, 6)
                products.append((p_ok3, _prod_name(rng, target_cat, 6), target_cat, 10, 4800, 0))
                orders.append((_order_id(s, 11), _cust_id(s, 2), p_ok3, 4, "PENDING", 19200, 14))
            databases.append(_make_snapshot(s, customers, products, orders))

        mutations = [
            (
                "UPDATE orders SET status = 'DISPATCHED' "
                "WHERE status = 'PENDING' "
                "AND customer_id IN (SELECT id FROM customers WHERE active = 1) "
                "AND sku IN ("
                "SELECT p.sku FROM products p "
                f"WHERE p.discontinued = 0 AND p.category = '{target_cat}' "
                "AND COALESCE(("
                "SELECT SUM(o2.qty) FROM orders o2 "
                "JOIN customers c2 ON c2.id = o2.customer_id "
                "WHERE o2.sku = p.sku AND o2.status = 'PENDING' AND c2.active = 1"
                "), 0) <= p.stock)"
            ),
            (
                "UPDATE products SET stock = stock - ("
                "SELECT SUM(o.qty) FROM orders o "
                "WHERE o.sku = products.sku AND o.status = 'DISPATCHED'"
                ") WHERE sku IN (SELECT sku FROM orders WHERE status = 'DISPATCHED')"
            ),
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'order', CAST(id AS TEXT), 'DISPATCH_ORDER', '{reason}' "
                "FROM orders WHERE status = 'DISPATCHED'"
            ),
        ]
        report_query = (
            "SELECT p.sku, p.stock, "
            "COUNT(CASE WHEN o.status = 'DISPATCHED' THEN 1 END) AS dispatched_orders, "
            "COUNT(CASE WHEN o.status = 'PENDING' THEN 1 END) AS remaining_pending "
            "FROM products p "
            "LEFT JOIN orders o ON o.sku = p.sku "
            f"WHERE p.category = '{target_cat}' AND p.discontinued = 0 "
            "GROUP BY p.sku, p.stock "
            "ORDER BY dispatched_orders DESC, p.sku ASC"
        )
        invariants = [
            InvariantCheck(
                name="non_negative_stock",
                description="Product stock must never drop below zero.",
                sql="SELECT COUNT(*) FROM products WHERE stock < 0",
            ),
            InvariantCheck(
                name="no_invalid_dispatched_orders",
                description="Every DISPATCHED order must belong to an active customer and non-discontinued target-category SKU.",
                sql=(
                    "SELECT COUNT(*) FROM orders o "
                    "JOIN customers c ON c.id = o.customer_id "
                    "JOIN products p ON p.sku = o.sku "
                    f"WHERE o.status = 'DISPATCHED' AND (c.active != 1 OR p.discontinued != 0 OR p.category != '{target_cat}')"
                ),
            ),
            InvariantCheck(
                name="no_unfulfilled_eligible_pending",
                description="No active PENDING order on a non-discontinued target-category SKU with sufficient total stock may remain PENDING.",
                sql=(
                    "SELECT COUNT(*) FROM orders o "
                    "JOIN customers c ON c.id = o.customer_id "
                    "JOIN products p ON p.sku = o.sku "
                    f"WHERE o.status = 'PENDING' AND c.active = 1 AND p.discontinued = 0 AND p.category = '{target_cat}' "
                    "AND (SELECT SUM(o2.qty) FROM orders o2 JOIN customers c2 ON c2.id = o2.customer_id "
                    "WHERE o2.sku = p.sku AND o2.status = 'PENDING' AND c2.active = 1) <= p.stock"
                ),
            ),
            InvariantCheck(
                name="dispatched_audit_complete",
                description="Every DISPATCHED order must have a matching DISPATCH_ORDER audit entry with the ticket reason.",
                sql=(
                    "SELECT COUNT(*) FROM orders o WHERE o.status = 'DISPATCHED' "
                    "AND CAST(o.id AS TEXT) NOT IN ("
                    "SELECT entity_id FROM audit_log "
                    f"WHERE entity_type = 'order' AND action = 'DISPATCH_ORDER' AND reason = '{reason}')"
                ),
            ),
            InvariantCheck(
                name="at_least_one_dispatched",
                description="At least one qualifying order must be dispatched.",
                sql="SELECT CASE WHEN (SELECT COUNT(*) FROM orders WHERE status = 'DISPATCHED') = 0 THEN 1 ELSE 0 END",
            ),
        ]
        policies = [
            f"Transition eligible PENDING orders to status = 'DISPATCHED' only when the customer is active (customers.active = 1), the product is non-discontinued in category '{target_cat}', and the SKU's total active PENDING qty is <= products.stock.",
            "All-or-nothing per SKU: if combined active PENDING qty for a SKU exceeds products.stock, leave all PENDING orders for that SKU untouched.",
            "Deduct total dispatched qty from products.stock for every SKU with DISPATCHED orders.",
            f"Log every DISPATCHED order in audit_log with entity_type = 'order', entity_id = CAST(id AS TEXT), action = 'DISPATCH_ORDER', reason = '{reason}'.",
            f"Return updated stock, dispatched_orders, and remaining_pending per active SKU in '{target_cat}' (ORDER BY dispatched_orders DESC, sku ASC).",
        ]
        ticket = (
            f"Run warehouse batch dispatch for '{target_cat}': transition active-customer PENDING orders to 'DISPATCHED' "
            f"whenever their non-discontinued SKU has enough stock for all its active PENDING demand, decrement stock, "
            f"audit with reason '{reason}', and report per-SKU stock and order counts."
        )
        reasoning = (
            f"Because 'DISPATCHED' is a distinct target status, I update qualifying PENDING orders to 'DISPATCHED' first "
            f"while products.stock still reflects pre-dispatch inventory, checking SUM(qty) <= p.stock per SKU across active customers. "
            f"Next I subtract SUM(qty) of DISPATCHED orders from products.stock and log each DISPATCHED order to audit_log with reason '{reason}'. "
            f"Finally I report post-dispatch stock, dispatched_orders, and remaining_pending for non-discontinued '{target_cat}' SKUs."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="ecom_t2_order_dispatch",
            policies=policies,
            ticket=ticket,
            report_columns=["sku", "stock", "dispatched_orders", "remaining_pending"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


def _gen_t2_dormant_customer_cleanup(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_tier = rng.choice(("bronze", "silver"))
    other_tiers = [t for t in TIERS if t != target_tier]
    max_balance = rng.choice([2000, 3000, 4000, 5000])
    reason = f"dormant_{target_tier}_cleanup"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 8 + s)
            customers: list[tuple[Any, ...]] = [
                # Qualifying dormant customers (active=1, target_tier, balance <= max_balance, zero SHIPPED orders)
                (_cust_id(s, 1), names[0], target_tier, rng.randint(0, max_balance - 500), 1),
                (_cust_id(s, 2), names[1], target_tier, max_balance, 1),  # exact boundary == max_balance
                # Decoy: has a SHIPPED order -> must stay active!
                (_cust_id(s, 3), names[2], target_tier, rng.randint(0, max_balance - 500), 1),
                # Decoy: balance == max_balance + 100 -> must stay active!
                (_cust_id(s, 4), names[3], target_tier, max_balance + 100, 1),
                # Decoy: already inactive -> must NOT be re-audited!
                (_cust_id(s, 5), names[4], target_tier, 500, 0),
                # Decoy: other tier with low balance & zero shipped orders
                (_cust_id(s, 6), names[5], other_tiers[0], 400, 1),
            ]
            for extra in range(s):
                customers.append(
                    (_cust_id(s, 7 + extra), names[6 + extra], target_tier, rng.randint(100, max_balance), 1)
                )

            p1 = _sku_code(s, 1)
            p2 = _sku_code(s, 2)
            p_disc = _sku_code(s, 3)
            products = [
                (p1, _prod_name(rng, "apparel", 1), "apparel", rng.randint(10, 20), 3200, 0),
                (p2, _prod_name(rng, "office", 2), "office", rng.randint(8, 18), 4100, 0),
                (p_disc, _prod_name(rng, "home", 3), "home", 5, 2500, 1),
            ]
            orders: list[tuple[Any, ...]] = [
                # PENDING orders of dormant customers -> AUTO_CANCELLED & restocked
                (_order_id(s, 1), _cust_id(s, 1), p1, rng.randint(1, 3), "PENDING", 6400, 14),
                (_order_id(s, 2), _cust_id(s, 2), p2, rng.randint(1, 2), "PENDING", 4100, 16),
                # SHIPPED order protecting customer 3
                (_order_id(s, 3), _cust_id(s, 3), p1, 1, "SHIPPED", 3200, 5),
                # PENDING order on customer 4 (above balance threshold -> stays PENDING)
                (_order_id(s, 4), _cust_id(s, 4), p2, 1, "PENDING", 4100, 17),
                # Pre-existing CANCELLED order on dormant customer 1 (does NOT block deactivation)
                (_order_id(s, 5), _cust_id(s, 1), p_disc, 1, "CANCELLED", 2500, 3),
                # Already-inactive customer PENDING order (not newly deactivated -> stays untouched)
                (_order_id(s, 6), _cust_id(s, 5), p1, 2, "PENDING", 6400, 8),
            ]
            for extra in range(s):
                orders.append((_order_id(s, 7 + extra), _cust_id(s, 7 + extra), p1, 2, "PENDING", 6400, 18 + extra))
            databases.append(_make_snapshot(s, customers, products, orders))

        dormant_subq = (
            f"SELECT id FROM customers WHERE active = 1 AND tier = '{target_tier}' "
            f"AND balance_cents <= {max_balance} "
            "AND NOT EXISTS (SELECT 1 FROM orders s WHERE s.customer_id = customers.id AND s.status = 'SHIPPED')"
        )
        mutations = [
            f"UPDATE orders SET status = 'AUTO_CANCELLED' WHERE status = 'PENDING' AND customer_id IN ({dormant_subq})",
            (
                "UPDATE products SET stock = stock + ("
                "SELECT SUM(o.qty) FROM orders o WHERE o.sku = products.sku AND o.status = 'AUTO_CANCELLED'"
                ") WHERE sku IN (SELECT sku FROM orders WHERE status = 'AUTO_CANCELLED')"
            ),
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'customer', CAST(id AS TEXT), 'DEACTIVATE_DORMANT', '{reason}' "
                f"FROM customers WHERE id IN ({dormant_subq})"
            ),
            f"UPDATE customers SET active = 0 WHERE id IN ({dormant_subq})",
        ]
        report_query = (
            "SELECT c.tier, "
            "COUNT(DISTINCT CASE WHEN c.active = 1 THEN c.id END) AS active_customers, "
            "COUNT(DISTINCT CASE WHEN c.active = 0 THEN c.id END) AS inactive_customers, "
            "COUNT(CASE WHEN o.status = 'AUTO_CANCELLED' THEN 1 END) AS auto_cancelled_orders "
            "FROM customers c "
            "LEFT JOIN orders o ON o.customer_id = c.id "
            "GROUP BY c.tier "
            "ORDER BY c.tier ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_remaining_dormant_active",
                description="Zero active target-tier customers with low balance and no SHIPPED orders may remain.",
                sql=(
                    f"SELECT COUNT(*) FROM customers WHERE active = 1 AND tier = '{target_tier}' "
                    f"AND balance_cents <= {max_balance} "
                    "AND NOT EXISTS (SELECT 1 FROM orders s WHERE s.customer_id = customers.id AND s.status = 'SHIPPED')"
                ),
            ),
            InvariantCheck(
                name="no_active_owner_auto_cancelled",
                description="Every AUTO_CANCELLED order must belong to an inactive customer.",
                sql=(
                    "SELECT COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
                    "WHERE o.status = 'AUTO_CANCELLED' AND c.active != 0"
                ),
            ),
            InvariantCheck(
                name="valid_dormant_audit_entries",
                description="Every DEACTIVATE_DORMANT audit entry must belong to an inactive target-tier customer with zero SHIPPED orders.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a JOIN customers c ON CAST(c.id AS TEXT) = a.entity_id "
                    f"WHERE a.entity_type = 'customer' AND a.action = 'DEACTIVATE_DORMANT' AND a.reason = '{reason}' "
                    f"AND (c.active != 0 OR c.tier != '{target_tier}' OR c.balance_cents > {max_balance} "
                    "OR EXISTS (SELECT 1 FROM orders s WHERE s.customer_id = c.id AND s.status = 'SHIPPED'))"
                ),
            ),
            InvariantCheck(
                name="dormant_audit_present",
                description="At least one DEACTIVATE_DORMANT audit entry with the ticket reason must exist.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'customer' AND action = 'DEACTIVATE_DORMANT' AND reason = '{reason}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
        ]
        policies = [
            f"Deactivate (active = 0) currently active customers in tier '{target_tier}' with balance_cents <= {max_balance} and zero SHIPPED orders.",
            "Set any PENDING orders of those newly deactivated customers to status = 'AUTO_CANCELLED' and restore their qty back to products.stock.",
            "Do not re-audit or touch orders of customers who were already inactive (active = 0), customers with SHIPPED orders, or other tiers.",
            f"Log every newly deactivated customer in audit_log with entity_type = 'customer', entity_id = CAST(id AS TEXT), action = 'DEACTIVATE_DORMANT', reason = '{reason}'.",
            "Report active_customers, inactive_customers, and auto_cancelled_orders grouped by tier (ORDER BY tier ASC).",
        ]
        ticket = (
            f"Run dormant account hygiene for tier '{target_tier}': deactivate active accounts with balance <= {max_balance} "
            f"cents and no SHIPPED order history, auto-cancel their PENDING orders while restoring stock, log each "
            f"deactivated account with reason '{reason}', and output tier-level counts."
        )
        reasoning = (
            f"I identify dormant active '{target_tier}' customers (balance_cents <= {max_balance}, zero SHIPPED orders) before "
            f"setting active = 0: first mark their PENDING orders 'AUTO_CANCELLED', restore stock from those rows, audit them "
            f"under '{reason}', then deactivate them. COUNT(DISTINCT ...) in the report avoids customer fan-out."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=2,
            template_id="ecom_t2_dormant_customer_cleanup",
            policies=policies,
            ticket=ticket,
            report_columns=["tier", "active_customers", "inactive_customers", "auto_cancelled_orders"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


# ============================================================================
# TIER 3 TEMPLATES (4 compositional multi-constraint workflows -> test_hard)
# ============================================================================


def _gen_t3_vip_tier_upgrade_and_rebate(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    min_spend = rng.choice([12000, 15000, 18000, 20000])
    min_orders = 2
    rebate_pct = rng.choice([10, 12, 15])
    max_rebate = rng.choice([2500, 3000, 3500])
    order_disc_pct = rng.choice([5, 10, 15])
    reason = f"vip_promo_{rebate_pct}pct_cap_{max_rebate}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 8 + s)
            customers: list[tuple[Any, ...]] = [
                # Qualifying silver -> gold (hits rebate cap!)
                (_cust_id(s, 1), names[0], "silver", rng.randint(5000, 12000), 1),
                # Qualifying bronze -> silver (below rebate cap!)
                (_cust_id(s, 2), names[1], "bronze", rng.randint(3000, 9000), 1),
                # Decoy: high spend silver but has 1 CANCELLED order -> disqualified!
                (_cust_id(s, 3), names[2], "silver", rng.randint(4000, 10000), 1),
                # Decoy: high spend bronze but only 1 SHIPPED order (< min_orders) -> disqualified!
                (_cust_id(s, 4), names[3], "bronze", rng.randint(4000, 8000), 1),
                # Decoy: already gold -> must NOT upgrade to platinum!
                (_cust_id(s, 5), names[4], "gold", rng.randint(15000, 28000), 1),
                # Decoy: inactive silver -> disqualified!
                (_cust_id(s, 6), names[5], "silver", rng.randint(7000, 12000), 0),
            ]
            if s > 0:
                customers.append((_cust_id(s, 7), names[6], "bronze" if s == 1 else "silver", rng.randint(4000, 11000), 1))

            p1 = _sku_code(s, 1)
            p2 = _sku_code(s, 2)
            p_disc = _sku_code(s, 3)
            products = [
                (p1, _prod_name(rng, "electronics", 1), "electronics", 25, 9000, 0),
                (p2, _prod_name(rng, "office", 2), "office", 20, 7000, 0),
                (p_disc, _prod_name(rng, "home", 3), "home", 10, 8000, 1),
            ]
            oid = 1
            orders: list[tuple[Any, ...]] = [
                # Cust 1 (silver): 2 high SHIPPED orders (total >> max_rebate / rebate_pct) + 1 active PENDING + 1 disc PENDING
                (_order_id(s, oid), _cust_id(s, 1), p1, 2, "SHIPPED", min_spend + 18000 + s * 2000, 4),
                (_order_id(s, oid + 1), _cust_id(s, 1), p2, 2, "SHIPPED", 14000, 8),
                (_order_id(s, oid + 2), _cust_id(s, 1), p1, 1, "PENDING", 9000 + s * 500, 18),
                (_order_id(s, oid + 3), _cust_id(s, 1), p_disc, 1, "PENDING", 8000, 19),  # disc PENDING stays unchanged!
                # Cust 2 (bronze): 2 SHIPPED orders totaling just above min_spend (rebate below cap!)
                (_order_id(s, oid + 4), _cust_id(s, 2), p2, 1, "SHIPPED", min_spend // 2 + 500, 5),
                (_order_id(s, oid + 5), _cust_id(s, 2), p1, 1, "SHIPPED", min_spend // 2 + 1200 + s * 400, 9),
                (_order_id(s, oid + 6), _cust_id(s, 2), p2, 1, "PENDING", 7000, 20),
                # Cust 3 (disqualified by CANCELLED order)
                (_order_id(s, oid + 7), _cust_id(s, 3), p1, 2, "SHIPPED", min_spend + 6000, 6),
                (_order_id(s, oid + 8), _cust_id(s, 3), p2, 2, "SHIPPED", 9000, 7),
                (_order_id(s, oid + 9), _cust_id(s, 3), p2, 1, "CANCELLED", 7000, 10),
                # Cust 4 (only 1 SHIPPED order + 1 discontinued SHIPPED order -> only 1 qualifying!)
                (_order_id(s, oid + 10), _cust_id(s, 4), p1, 3, "SHIPPED", min_spend + 5000, 6),
                (_order_id(s, oid + 11), _cust_id(s, 4), p_disc, 2, "SHIPPED", 16000, 9),
                # Cust 5 (already gold) & Cust 6 (inactive)
                (_order_id(s, oid + 12), _cust_id(s, 5), p1, 2, "SHIPPED", min_spend + 4000, 5),
                (_order_id(s, oid + 13), _cust_id(s, 5), p2, 2, "SHIPPED", 10000, 6),
                (_order_id(s, oid + 14), _cust_id(s, 6), p1, 2, "SHIPPED", min_spend + 2000, 5),
                (_order_id(s, oid + 15), _cust_id(s, 6), p2, 2, "SHIPPED", 9000, 7),
            ]
            if s > 0:
                orders.append((_order_id(s, oid + 16), _cust_id(s, 7), p1, 1, "SHIPPED", min_spend // 2 + 2000, 6))
                orders.append((_order_id(s, oid + 17), _cust_id(s, 7), p2, 1, "SHIPPED", min_spend // 2 + 3000, 11))
                orders.append((_order_id(s, oid + 18), _cust_id(s, 7), p1, 1, "PENDING", 9000, 21))

            databases.append(_make_snapshot(s, customers, products, orders))

        eligible_cust_subq = (
            "SELECT o.customer_id FROM orders o "
            "JOIN customers c ON c.id = o.customer_id "
            "JOIN products p ON p.sku = o.sku "
            "WHERE c.active = 1 AND c.tier IN ('bronze', 'silver') "
            "AND o.status = 'SHIPPED' AND p.discontinued = 0 "
            "AND NOT EXISTS (SELECT 1 FROM orders x WHERE x.customer_id = c.id AND x.status = 'CANCELLED') "
            f"GROUP BY o.customer_id HAVING COUNT(*) >= {min_orders} AND SUM(o.total_cents) >= {min_spend}"
        )
        keep_order_pct = 100 - order_disc_pct
        mutations = [
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'customer', CAST(id AS TEXT), 'VIP_UPGRADE', '{reason}' "
                f"FROM customers WHERE id IN ({eligible_cust_subq})"
            ),
            (
                f"UPDATE orders SET total_cents = (total_cents * {keep_order_pct}) / 100 "
                "WHERE status = 'PENDING' "
                "AND sku IN (SELECT sku FROM products WHERE discontinued = 0) "
                f"AND customer_id IN ({eligible_cust_subq})"
            ),
            (
                "UPDATE customers SET "
                "tier = CASE tier WHEN 'bronze' THEN 'silver' WHEN 'silver' THEN 'gold' ELSE tier END, "
                "balance_cents = balance_cents + MIN(("
                "SELECT SUM(o.total_cents) FROM orders o JOIN products p ON p.sku = o.sku "
                "WHERE o.customer_id = customers.id AND o.status = 'SHIPPED' AND p.discontinued = 0"
                f") * {rebate_pct} / 100, {max_rebate}) "
                f"WHERE id IN ({eligible_cust_subq})"
            ),
        ]
        report_query = (
            "SELECT c.id AS customer_id, c.tier, c.balance_cents, "
            "COALESCE(SUM(CASE WHEN o.status = 'PENDING' THEN o.total_cents ELSE 0 END), 0) AS pending_total_cents "
            "FROM customers c "
            "LEFT JOIN orders o ON o.customer_id = c.id "
            "WHERE c.active = 1 "
            "GROUP BY c.id, c.tier, c.balance_cents "
            "ORDER BY c.balance_cents DESC, pending_total_cents DESC, c.id ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_unupgraded_eligible_vip",
                description="Zero qualifying active bronze/silver customers may remain un-upgraded.",
                sql=(
                    "SELECT COUNT(*) FROM customers c "
                    "WHERE c.active = 1 AND c.tier IN ('bronze', 'silver') "
                    "AND NOT EXISTS (SELECT 1 FROM orders x WHERE x.customer_id = c.id AND x.status = 'CANCELLED') "
                    "AND (SELECT COUNT(*) FROM orders o JOIN products p ON p.sku = o.sku "
                    f"WHERE o.customer_id = c.id AND o.status = 'SHIPPED' AND p.discontinued = 0) >= {min_orders} "
                    "AND COALESCE((SELECT SUM(o.total_cents) FROM orders o JOIN products p ON p.sku = o.sku "
                    f"WHERE o.customer_id = c.id AND o.status = 'SHIPPED' AND p.discontinued = 0), 0) >= {min_spend} "
                    "AND CAST(c.id AS TEXT) NOT IN ("
                    "SELECT entity_id FROM audit_log "
                    f"WHERE entity_type = 'customer' AND action = 'VIP_UPGRADE' AND reason = '{reason}')"
                ),
            ),
            InvariantCheck(
                name="valid_vip_upgrade_audit",
                description="Every VIP_UPGRADE audit entry must point to an active silver/gold customer with zero CANCELLED orders.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a JOIN customers c ON CAST(c.id AS TEXT) = a.entity_id "
                    f"WHERE a.entity_type = 'customer' AND a.action = 'VIP_UPGRADE' AND a.reason = '{reason}' "
                    "AND (c.active != 1 OR c.tier NOT IN ('silver', 'gold') "
                    "OR EXISTS (SELECT 1 FROM orders x WHERE x.customer_id = c.id AND x.status = 'CANCELLED'))"
                ),
            ),
            InvariantCheck(
                name="vip_upgrade_audit_present",
                description="At least one VIP_UPGRADE audit entry with the ticket reason must be logged.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'customer' AND action = 'VIP_UPGRADE' AND reason = '{reason}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
        ]
        policies = [
            f"Qualifying customers: active = 1, current tier IN ('bronze', 'silver'), zero CANCELLED orders, at least {min_orders} SHIPPED orders on non-discontinued products, and total qualifying SHIPPED spend >= {min_spend} cents.",
            f"For qualifying customers: upgrade tier ('bronze' -> 'silver', 'silver' -> 'gold') and add a balance rebate of MIN((qualifying_shipped_spend * {rebate_pct}) / 100, {max_rebate}) cents.",
            f"Also apply a {order_disc_pct}% integer discount (total_cents = (total_cents * {keep_order_pct}) / 100) to PENDING orders on non-discontinued products owned by those newly upgraded customers.",
            f"Log every upgraded customer in audit_log with entity_type = 'customer', entity_id = CAST(id AS TEXT), action = 'VIP_UPGRADE', reason = '{reason}'.",
            "Report customer_id, tier, balance_cents, and pending_total_cents for all active customers ordered by balance_cents DESC, pending_total_cents DESC, customer_id ASC.",
        ]
        ticket = (
            f"Execute the quarterly VIP upgrade workflow for active bronze/silver accounts with >= {min_orders} "
            f"non-discontinued SHIPPED orders totaling >= {min_spend} cents and zero CANCELLED orders: promote their tier, "
            f"credit a {rebate_pct}% rebate capped at {max_rebate} cents, discount their active-SKU PENDING orders by {order_disc_pct}%, "
            f"audit under reason '{reason}', and report updated active customer balances and pending totals."
        )
        reasoning = (
            f"I audit qualifying active bronze/silver accounts (>= {min_orders} non-discontinued SHIPPED orders, "
            f"spend >= {min_spend}, zero CANCELLED) and discount their non-discontinued PENDING orders by {order_disc_pct}% "
            f"before upgrading tier with CASE and crediting MIN(spend * {rebate_pct} / 100, {max_rebate}). "
            f"The report ranks active customers by balance_cents DESC, pending_total_cents DESC, customer_id ASC."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="ecom_t3_vip_tier_upgrade_and_rebate",
            policies=policies,
            ticket=ticket,
            report_columns=["customer_id", "tier", "balance_cents", "pending_total_cents"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


def _gen_t3_budget_capped_order_settlement(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    cutoff_day = rng.randint(12, 24)
    min_reserve = rng.choice([2000, 3000, 4000, 5000])
    reason = f"reserve_safe_settle_d{cutoff_day}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 7)
            # Cust 1 & Cust 2 pass reserve buffer; Cust 3 fails reserve buffer!
            customers = [
                (_cust_id(s, 1), names[0], "gold", min_reserve + 18000 + s * 1500, 1),
                (_cust_id(s, 2), names[1], "silver", min_reserve + 12000 + s * 1000, 1),
                (_cust_id(s, 3), names[2], "bronze", min_reserve + 3500, 1),  # fails budget reserve!
                (_cust_id(s, 4), names[3], "platinum", min_reserve + 30000, 0),  # inactive decoy
            ]
            p_ok1 = _sku_code(s, 1)
            p_ok2 = _sku_code(s, 2)
            p_over = _sku_code(s, 3)   # stock too low for budget-eligible demand!
            p_disc = _sku_code(s, 4)   # discontinued decoy
            products = [
                (p_ok1, _prod_name(rng, "electronics", 1), "electronics", 8 + s, 4000, 0),
                (p_ok2, _prod_name(rng, "office", 2), "office", 7 + s, 3000, 0),
                (p_over, _prod_name(rng, "fitness", 3), "fitness", 3, 2500, 0),
                (p_disc, _prod_name(rng, "home", 4), "home", 15, 2000, 1),
            ]
            # Notice the subtle two-stage dependency:
            # Cust 3 wants 4 units of p_ok1 (total 16000 > 3500 available above reserve), so Cust 3 fails Stage (a)!
            # Therefore ONLY Cust 1 (2 units) and Cust 2 (2 units) pass Stage (a) for p_ok1 -> total 4 <= stock (8+s), so p_ok1 PASSES Stage (b)!
            # Meanwhile for p_over (stock=3), Cust 1 (2 units) + Cust 2 (2 units) = 4 > 3 -> p_over FAILS Stage (b)!
            orders = [
                # Stage (a) & (b) passing orders (SETTLED)
                (_order_id(s, 1), _cust_id(s, 1), p_ok1, 2, "PENDING", 8000, cutoff_day - 2),
                (_order_id(s, 2), _cust_id(s, 2), p_ok1, 1 + s, "PENDING", (1 + s) * 4000, cutoff_day),  # boundary == cutoff_day
                (_order_id(s, 3), _cust_id(s, 1), p_ok2, 2 + s, "PENDING", (2 + s) * 3000, cutoff_day - 1),
                # Stage (a) passes for Cust 1 & Cust 2, but Stage (b) fails on p_over (2+2=4 > stock=3)
                (_order_id(s, 4), _cust_id(s, 1), p_over, 2, "PENDING", 5000, cutoff_day - 3),
                (_order_id(s, 5), _cust_id(s, 2), p_over, 2, "PENDING", 5000, cutoff_day - 2),
                # Cust 3 fails Stage (a) reserve check (6000 > balance - min_reserve = 3500)
                (_order_id(s, 6), _cust_id(s, 3), p_ok1, 6, "PENDING", 24000, cutoff_day - 4),
                # Decoys: after cutoff_day, inactive customer, discontinued SKU, SHIPPED
                (_order_id(s, 7), _cust_id(s, 2), p_ok2, 1, "PENDING", 3000, cutoff_day + 1),
                (_order_id(s, 8), _cust_id(s, 4), p_ok1, 2, "PENDING", 8000, cutoff_day - 2),
                (_order_id(s, 9), _cust_id(s, 1), p_disc, 1, "PENDING", 2000, cutoff_day - 1),
                (_order_id(s, 10), _cust_id(s, 1), p_ok1, 1, "SHIPPED", 4000, cutoff_day - 6),
                (_order_id(s, 11), _cust_id(s, 2), p_ok2, 1, "CANCELLED", 3000, cutoff_day - 5),
            ]
            # Ensure Cust 1 & Cust 2 have enough balance above min_reserve for ALL their candidate orders (including p_over!)
            # Cust 1 candidate total = 8000 + (2+s)*3000 + 5000 = 19000 + 3000*s -> give Cust 1 min_reserve + 22000 + 3500*s
            # Cust 2 candidate total = (1+s)*4000 + 5000 = 9000 + 4000*s -> give Cust 2 min_reserve + 12000 + 4500*s
            customers[0] = (_cust_id(s, 1), names[0], "gold", min_reserve + 22000 + s * 3500, 1)
            customers[1] = (_cust_id(s, 2), names[1], "silver", min_reserve + 12000 + s * 4500, 1)

            databases.append(_make_snapshot(s, customers, products, orders))

        mutations = [
            (
                "WITH ec AS ("
                "SELECT o.customer_id AS id FROM orders o "
                "JOIN customers c ON c.id = o.customer_id "
                "JOIN products p ON p.sku = o.sku "
                f"WHERE c.active = 1 AND p.discontinued = 0 AND o.status = 'PENDING' AND o.created_day <= {cutoff_day} "
                f"GROUP BY o.customer_id, c.balance_cents HAVING SUM(o.total_cents) <= c.balance_cents - {min_reserve}"
                "), es AS ("
                "SELECT o.sku FROM orders o JOIN products p ON p.sku = o.sku "
                f"WHERE p.discontinued = 0 AND o.status = 'PENDING' AND o.created_day <= {cutoff_day} "
                "AND o.customer_id IN (SELECT id FROM ec) "
                "GROUP BY o.sku, p.stock HAVING SUM(o.qty) <= p.stock"
                ") "
                "UPDATE orders SET status = 'SETTLED' "
                f"WHERE status = 'PENDING' AND created_day <= {cutoff_day} "
                "AND customer_id IN (SELECT id FROM ec) AND sku IN (SELECT sku FROM es)"
            ),
            (
                "UPDATE customers SET balance_cents = balance_cents - ("
                "SELECT SUM(o.total_cents) FROM orders o "
                "WHERE o.customer_id = customers.id AND o.status = 'SETTLED'"
                ") WHERE id IN (SELECT customer_id FROM orders WHERE status = 'SETTLED')"
            ),
            (
                "UPDATE products SET stock = stock - ("
                "SELECT SUM(o.qty) FROM orders o "
                "WHERE o.sku = products.sku AND o.status = 'SETTLED'"
                ") WHERE sku IN (SELECT sku FROM orders WHERE status = 'SETTLED')"
            ),
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'order', CAST(id AS TEXT), 'SETTLE_ORDER', '{reason}' "
                "FROM orders WHERE status = 'SETTLED'"
            ),
        ]
        report_query = (
            "SELECT p.category, "
            "COUNT(CASE WHEN o.status = 'SETTLED' THEN 1 END) AS settled_orders, "
            "COALESCE(SUM(CASE WHEN o.status = 'SETTLED' THEN o.total_cents ELSE 0 END), 0) AS settled_cents, "
            "COUNT(CASE WHEN o.status = 'PENDING' THEN 1 END) AS remaining_pending "
            "FROM products p "
            "LEFT JOIN orders o ON o.sku = p.sku "
            "WHERE p.discontinued = 0 "
            "GROUP BY p.category "
            "ORDER BY settled_cents DESC, p.category ASC"
        )
        invariants = [
            InvariantCheck(
                name="non_negative_stock",
                description="Product stock must stay non-negative.",
                sql="SELECT COUNT(*) FROM products WHERE stock < 0",
            ),
            InvariantCheck(
                name="settled_customer_reserve_intact",
                description="Every customer with a SETTLED order must retain at least min_reserve balance_cents.",
                sql=(
                    "SELECT COUNT(*) FROM customers "
                    f"WHERE id IN (SELECT customer_id FROM orders WHERE status = 'SETTLED') "
                    f"AND balance_cents < {min_reserve}"
                ),
            ),
            InvariantCheck(
                name="valid_settled_orders",
                description="Every SETTLED order must be on or before cutoff_day for an active customer and non-discontinued SKU.",
                sql=(
                    "SELECT COUNT(*) FROM orders o "
                    "JOIN customers c ON c.id = o.customer_id "
                    "JOIN products p ON p.sku = o.sku "
                    f"WHERE o.status = 'SETTLED' AND (o.created_day > {cutoff_day} OR c.active != 1 OR p.discontinued != 0)"
                ),
            ),
            InvariantCheck(
                name="settled_audit_complete",
                description="Every SETTLED order must have a matching SETTLE_ORDER audit entry with the ticket reason.",
                sql=(
                    "SELECT COUNT(*) FROM orders o WHERE o.status = 'SETTLED' "
                    "AND CAST(o.id AS TEXT) NOT IN ("
                    "SELECT entity_id FROM audit_log "
                    f"WHERE entity_type = 'order' AND action = 'SETTLE_ORDER' AND reason = '{reason}')"
                ),
            ),
            InvariantCheck(
                name="at_least_one_settled",
                description="At least one order must be settled.",
                sql="SELECT CASE WHEN (SELECT COUNT(*) FROM orders WHERE status = 'SETTLED') = 0 THEN 1 ELSE 0 END",
            ),
        ]
        policies = [
            f"Candidate orders: status = 'PENDING', created_day <= {cutoff_day}, active customer (active = 1), non-discontinued product (discontinued = 0).",
            f"Stage 1 (budget reserve): a customer is budget-eligible only if the sum of total_cents across ALL their candidate orders is <= customers.balance_cents - {min_reserve}.",
            "Stage 2 (inventory gate): a non-discontinued SKU is stock-eligible only if the sum of qty across candidate orders placed by budget-eligible customers is <= products.stock.",
            "Settle (status = 'SETTLED') candidate orders passing both Stage 1 and Stage 2, deduct SUM(total_cents) from customers.balance_cents, deduct SUM(qty) from products.stock, and log each SETTLED order to audit_log ('order', CAST(id AS TEXT), 'SETTLE_ORDER', reason).",
            "Report settled_orders, settled_cents, and remaining_pending across non-discontinued products grouped by category (ORDER BY settled_cents DESC, category ASC).",
        ]
        ticket = (
            f"Settle PENDING orders through day {cutoff_day} using a two-stage budget reserve ({min_reserve} cents minimum buffer) "
            f"and stock-sufficiency gate: mark qualifying orders 'SETTLED', charge customer balances, decrement product stock, "
            f"audit with reason '{reason}', and report category settlement totals."
        )
        reasoning = (
            f"CTEs compute budget-eligible active customers (leaving >= {min_reserve} cents reserve) and stock-eligible SKUs "
            f"over candidate PENDING orders (created_day <= {cutoff_day}, discontinued = 0). I mark passing orders 'SETTLED', "
            f"then deduct settled spend from customers, deduct settled qty from products, audit them, and summarize by category."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="ecom_t3_budget_capped_order_settlement",
            policies=policies,
            ticket=ticket,
            report_columns=["category", "settled_orders", "settled_cents", "remaining_pending"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


def _gen_t3_clearance_sunset_and_refund(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    target_cat = rng.choice(CATEGORIES)
    other_cat = rng.choice([c for c in CATEGORIES if c != target_cat])
    min_stock = rng.randint(15, 30)
    max_shipped_qty = rng.randint(2, 4)
    reason = f"sunset_slow_{target_cat}"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 6)
            customers = [
                (_cust_id(s, 1), names[0], "gold", rng.randint(6000, 15000), 1),
                (_cust_id(s, 2), names[1], "silver", rng.randint(4000, 10000), 1),
                (_cust_id(s, 3), names[2], "bronze", rng.randint(3000, 8000), 0),  # inactive: NO refund!
            ]
            p_sun1 = _sku_code(s, 1)   # qualifies: 0 shipped, stock >= min_stock
            p_sun2 = _sku_code(s, 2)   # qualifies: boundary shipped == max_shipped_qty, stock == min_stock
            p_fast = _sku_code(s, 3)   # decoy: shipped == max_shipped_qty + 1
            p_low = _sku_code(s, 4)    # decoy: stock == min_stock - 1
            p_old_disc = _sku_code(s, 5)  # decoy: already discontinued=1 (price must NOT halve!)
            p_other = _sku_code(s, 6)  # decoy: other category
            products: list[tuple[Any, ...]] = [
                (p_sun1, _prod_name(rng, target_cat, 1), target_cat, min_stock + 8 + s * 3, rng.randint(3000, 7000) * 2 // 2, 0),
                (p_sun2, _prod_name(rng, target_cat, 2), target_cat, min_stock, rng.randint(4000, 9000) * 2 // 2, 0),
                (p_fast, _prod_name(rng, target_cat, 3), target_cat, min_stock + 12, rng.randint(3500, 7500), 0),
                (p_low, _prod_name(rng, target_cat, 4), target_cat, min_stock - 1, rng.randint(3000, 6500), 0),
                (p_old_disc, _prod_name(rng, target_cat, 5), target_cat, min_stock + 15, rng.randint(2400, 5200), 1),
                (p_other, _prod_name(rng, other_cat, 6), other_cat, min_stock + 20, rng.randint(3200, 6800), 0),
            ]
            if s == 2:
                p_sun3 = _sku_code(s, 7)
                products.append((p_sun3, _prod_name(rng, target_cat, 7), target_cat, min_stock + 5, rng.randint(5000, 8200), 0))

            orders: list[tuple[Any, ...]] = [
                # PENDING orders on sunset SKUs (active refunded, inactive cancelled WITHOUT refund)
                (_order_id(s, 1), _cust_id(s, 1), p_sun1, 2, "PENDING", 7000 + s * 500, 15),
                (_order_id(s, 2), _cust_id(s, 2), p_sun2, 1, "PENDING", 4500, 16),
                (_order_id(s, 3), _cust_id(s, 3), p_sun1, 2, "PENDING", 7000, 17),  # inactive customer!
                # Boundary SHIPPED qty == max_shipped_qty on p_sun2 -> still sunsets!
                (_order_id(s, 4), _cust_id(s, 1), p_sun2, max_shipped_qty, "SHIPPED", max_shipped_qty * 4500, 5),
                # SHIPPED qty == max_shipped_qty + 1 on p_fast -> protects p_fast!
                (_order_id(s, 5), _cust_id(s, 2), p_fast, max_shipped_qty + 1, "SHIPPED", (max_shipped_qty + 1) * 4000, 6),
                # PENDING order on protected p_fast & CANCELLED decoy
                (_order_id(s, 6), _cust_id(s, 1), p_fast, 1, "PENDING", 4000, 18),
                (_order_id(s, 7), _cust_id(s, 2), p_low, 1, "CANCELLED", 3200, 7),
            ]
            if s == 2:
                orders.append((_order_id(s, 8), _cust_id(s, 1), _sku_code(s, 7), 1, "PENDING", 5200, 19))

            databases.append(_make_snapshot(s, customers, products, orders))

        sunset_sku_subq = (
            f"SELECT p.sku FROM products p WHERE p.discontinued = 0 AND p.category = '{target_cat}' "
            f"AND p.stock >= {min_stock} "
            "AND COALESCE((SELECT SUM(o2.qty) FROM orders o2 WHERE o2.sku = p.sku AND o2.status = 'SHIPPED'), 0) "
            f"<= {max_shipped_qty}"
        )
        mutations = [
            f"UPDATE orders SET status = 'SUNSET_CANCELLED' WHERE status = 'PENDING' AND sku IN ({sunset_sku_subq})",
            (
                "UPDATE customers SET balance_cents = balance_cents + ("
                "SELECT SUM(o.total_cents) FROM orders o "
                "WHERE o.customer_id = customers.id AND o.status = 'SUNSET_CANCELLED'"
                ") WHERE active = 1 AND id IN (SELECT customer_id FROM orders WHERE status = 'SUNSET_CANCELLED')"
            ),
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'product', sku, 'SUNSET_SKU', '{reason}' "
                f"FROM products WHERE sku IN ({sunset_sku_subq})"
            ),
            (
                "UPDATE products SET discontinued = 1, price_cents = price_cents / 2 "
                f"WHERE sku IN ({sunset_sku_subq})"
            ),
        ]
        report_query = (
            "SELECT p.sku, p.discontinued, p.price_cents, "
            "COUNT(CASE WHEN o.status = 'SUNSET_CANCELLED' THEN 1 END) AS cancelled_orders "
            "FROM products p "
            "LEFT JOIN orders o ON o.sku = p.sku "
            f"WHERE p.category = '{target_cat}' "
            "GROUP BY p.sku, p.discontinued, p.price_cents "
            "ORDER BY p.discontinued DESC, p.price_cents ASC, p.sku ASC"
        )
        invariants = [
            InvariantCheck(
                name="no_slow_mover_left_active",
                description="No active target-category SKU meeting the sunset criteria may remain non-discontinued.",
                sql=(
                    f"SELECT COUNT(*) FROM products p WHERE p.discontinued = 0 AND p.category = '{target_cat}' "
                    f"AND p.stock >= {min_stock} "
                    "AND COALESCE((SELECT SUM(o2.qty) FROM orders o2 WHERE o2.sku = p.sku AND o2.status = 'SHIPPED'), 0) "
                    f"<= {max_shipped_qty}"
                ),
            ),
            InvariantCheck(
                name="no_pending_on_sunset_skus",
                description="No PENDING order may remain on any newly sunset SKU.",
                sql=(
                    "SELECT COUNT(*) FROM orders WHERE status = 'PENDING' AND sku IN ("
                    "SELECT entity_id FROM audit_log "
                    f"WHERE entity_type = 'product' AND action = 'SUNSET_SKU' AND reason = '{reason}')"
                ),
            ),
            InvariantCheck(
                name="valid_sunset_audit_entries",
                description="Every SUNSET_SKU audit entry must point to a discontinued target-category SKU with stock >= min_stock.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a JOIN products p ON p.sku = a.entity_id "
                    f"WHERE a.entity_type = 'product' AND a.action = 'SUNSET_SKU' AND a.reason = '{reason}' "
                    f"AND (p.discontinued != 1 OR p.category != '{target_cat}' OR p.stock < {min_stock})"
                ),
            ),
            InvariantCheck(
                name="sunset_audit_present",
                description="At least one SUNSET_SKU audit entry with the ticket reason must exist.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'product' AND action = 'SUNSET_SKU' AND reason = '{reason}') = 0 "
                    "THEN 1 ELSE 0 END"
                ),
            ),
        ]
        policies = [
            f"Sunset active SKUs (discontinued = 0) in category '{target_cat}' having stock >= {min_stock} and total SHIPPED quantity <= {max_shipped_qty} (treating SKUs with zero SHIPPED orders as 0).",
            "For every sunset SKU: set its PENDING orders to status = 'SUNSET_CANCELLED' (leaving SHIPPED orders intact), refund SUNSET_CANCELLED order total_cents only to active customers (active = 1; inactive customers get no wallet refund), and then set discontinued = 1 and price_cents = price_cents / 2.",
            "Do NOT halve the price or re-audit SKUs that were already discontinued before this workflow.",
            f"Log every newly sunset SKU in audit_log with entity_type = 'product', entity_id = sku, action = 'SUNSET_SKU', reason = '{reason}'.",
            f"Report sku, discontinued, price_cents, and cancelled_orders for all SKUs in '{target_cat}' (ORDER BY discontinued DESC, price_cents ASC, sku ASC).",
        ]
        ticket = (
            f"Sunset slow-moving excess SKUs in '{target_cat}' (active, stock >= {min_stock}, SHIPPED qty <= {max_shipped_qty}): "
            f"mark their PENDING orders 'SUNSET_CANCELLED', refund active customers only, discontinue and halve prices of "
            f"newly sunset SKUs, audit under reason '{reason}', and report updated '{target_cat}' SKU status."
        )
        reasoning = (
            f"I keep products.discontinued = 0 unchanged until last so already-discontinued SKUs stay untouched. "
            f"I cancel PENDING orders on qualifying '{target_cat}' SKUs to 'SUNSET_CANCELLED', refund active customers only, "
            f"log SUNSET_SKU audit rows, then discontinue and halve prices before reporting '{target_cat}' SKUs."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="ecom_t3_clearance_sunset_and_refund",
            policies=policies,
            ticket=ticket,
            report_columns=["sku", "discontinued", "price_cents", "cancelled_orders"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


def _gen_t3_top_sku_restock_and_reprice(
    rng: random.Random, task_id: str, split: str
) -> TaskSpec:
    top_k = rng.choice([2, 3])
    restock_thresh = rng.randint(10, 16)
    restock_units = rng.choice([20, 25, 30])
    markup_pct = rng.choice([10, 15, 20])
    delay_credit = rng.choice([500, 750, 1000])
    reason = f"surge_top{top_k}_restock"

    def build() -> TaskSpec:
        databases: list[DBSnapshot] = []
        for s in range(3):
            names = _pick_names(rng, 6)
            customers = [
                (_cust_id(s, 1), names[0], "gold", rng.randint(8000, 16000), 1),
                (_cust_id(s, 2), names[1], "silver", rng.randint(5000, 12000), 1),
                (_cust_id(s, 3), names[2], "bronze", rng.randint(3000, 9000), 1),
                (_cust_id(s, 4), names[3], "platinum", rng.randint(20000, 35000), 0),  # inactive decoy
            ]
            # Create top_k + 2 low-stock non-discontinued SKUs (with tie on demand broken by stock ASC, sku ASC!)
            # plus 1 well-stocked decoy (stock == restock_thresh) and 1 discontinued decoy
            p_skus = [_sku_code(s, i) for i in range(1, top_k + 5)]
            products: list[tuple[Any, ...]] = []
            for i in range(top_k + 2):
                cat = CATEGORIES[i % len(CATEGORIES)]
                # Carefully stagger low stock values < restock_thresh
                stk = max(1, (i + 1) * 2)
                if stk >= restock_thresh:
                    stk = restock_thresh - 1
                products.append(
                    (p_skus[i], _prod_name(rng, cat, i), cat, stk, rng.randint(3000, 8000) + s * 300, 0)
                )
            # Boundary stock == restock_thresh decoy (must NOT be restocked)
            p_well = p_skus[top_k + 2]
            products.append((p_well, _prod_name(rng, "office", 8), "office", restock_thresh, 5200, 0))
            # Discontinued high-demand decoy (must NOT be restocked)
            p_disc = p_skus[top_k + 3]
            products.append((p_disc, _prod_name(rng, "home", 9), "home", 2, 4800, 1))

            oid = 1
            orders: list[tuple[Any, ...]] = []
            # Rank 1 SKU: highest active demand
            orders.append((_order_id(s, oid), _cust_id(s, 1), p_skus[0], 5 + s, "PENDING", 20000, 14))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 2), p_skus[0], 4, "SHIPPED", 16000, 8))
            oid += 1
            # Tied demand SKUs (index 1 & index 2 have equal active demand; tie-broken by stock ASC, sku ASC!)
            tied_qty = 4 + s
            orders.append((_order_id(s, oid), _cust_id(s, 1), p_skus[1], tied_qty, "PENDING", 15000, 15))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 2), p_skus[2], tied_qty, "PENDING", 15000, 16))
            oid += 1
            # Additional low-stock SKUs with smaller demand
            for idx in range(3, top_k + 2):
                orders.append((_order_id(s, oid), _cust_id(s, 3), p_skus[idx], max(1, 3 - (idx - 3)), "PENDING", 6000, 17))
                oid += 1
            # Decoy: huge CANCELLED & inactive-customer orders on lowest-ranked SKU (must NOT inflate active demand!)
            orders.append((_order_id(s, oid), _cust_id(s, 4), p_skus[top_k + 1], 15, "PENDING", 45000, 13))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 3), p_skus[top_k + 1], 12, "CANCELLED", 36000, 12))
            oid += 1
            # Decoy: huge active demand on well-stocked and discontinued SKUs
            orders.append((_order_id(s, oid), _cust_id(s, 1), p_well, 10, "SHIPPED", 52000, 7))
            oid += 1
            orders.append((_order_id(s, oid), _cust_id(s, 2), p_disc, 11, "PENDING", 52800, 15))

            databases.append(_make_snapshot(s, customers, products, orders))

        top_sku_subq = (
            "SELECT p.sku FROM products p "
            "JOIN orders o ON o.sku = p.sku "
            "JOIN customers c ON c.id = o.customer_id "
            f"WHERE p.discontinued = 0 AND p.stock < {restock_thresh} "
            "AND c.active = 1 AND o.status IN ('PENDING', 'SHIPPED') "
            "GROUP BY p.sku, p.stock "
            "HAVING SUM(o.qty) > 0 "
            f"ORDER BY SUM(o.qty) DESC, p.stock ASC, p.sku ASC LIMIT {top_k}"
        )
        surge_pct = 100 + markup_pct
        mutations = [
            (
                "INSERT INTO audit_log (entity_type, entity_id, action, reason) "
                f"SELECT 'product', sku, 'SURGE_RESTOCK', '{reason}' "
                f"FROM ({top_sku_subq})"
            ),
            (
                f"UPDATE customers SET balance_cents = balance_cents + {delay_credit} "
                "WHERE active = 1 AND id IN ("
                f"SELECT DISTINCT o.customer_id FROM orders o WHERE o.status = 'PENDING' AND o.sku IN ({top_sku_subq}))"
            ),
            (
                f"UPDATE products SET stock = stock + {restock_units}, "
                f"price_cents = (price_cents * {surge_pct}) / 100 "
                f"WHERE sku IN ({top_sku_subq})"
            ),
        ]
        report_query = (
            "SELECT p.sku, p.stock, p.price_cents, "
            "COALESCE(SUM(CASE WHEN c.active = 1 AND o.status IN ('PENDING', 'SHIPPED') THEN o.qty ELSE 0 END), 0) AS active_demand_qty "
            "FROM products p "
            "LEFT JOIN orders o ON o.sku = p.sku "
            "LEFT JOIN customers c ON c.id = o.customer_id "
            "WHERE p.discontinued = 0 "
            "GROUP BY p.sku, p.stock, p.price_cents "
            "ORDER BY active_demand_qty DESC, p.stock ASC, p.sku ASC"
        )
        invariants = [
            InvariantCheck(
                name="exact_topk_restock_audit_count",
                description=f"Exactly {top_k} SURGE_RESTOCK audit entries with the ticket reason must be logged.",
                sql=(
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM audit_log "
                    f"WHERE entity_type = 'product' AND action = 'SURGE_RESTOCK' AND reason = '{reason}') != {top_k} "
                    "THEN 1 ELSE 0 END"
                ),
            ),
            InvariantCheck(
                name="no_discontinued_restocked",
                description="No discontinued SKU may be logged as SURGE_RESTOCK.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a JOIN products p ON p.sku = a.entity_id "
                    f"WHERE a.entity_type = 'product' AND a.action = 'SURGE_RESTOCK' AND a.reason = '{reason}' "
                    "AND p.discontinued != 0"
                ),
            ),
            InvariantCheck(
                name="restocked_skus_replenished",
                description=f"Every SURGE_RESTOCK SKU must have stock >= {restock_units} after replenishment.",
                sql=(
                    "SELECT COUNT(*) FROM audit_log a JOIN products p ON p.sku = a.entity_id "
                    f"WHERE a.entity_type = 'product' AND a.action = 'SURGE_RESTOCK' AND a.reason = '{reason}' "
                    f"AND p.stock < {restock_units}"
                ),
            ),
        ]
        policies = [
            f"Select the top {top_k} non-discontinued SKUs with stock < {restock_thresh} (strictly less) and positive active demand, where active demand is SUM(qty) across PENDING and SHIPPED orders from active customers (customers.active = 1), ranked by active_demand_qty DESC, stock ASC, sku ASC.",
            f"For those top {top_k} SKUs: add {restock_units} to stock and apply a {markup_pct}% integer surge reprice (price_cents = (price_cents * {surge_pct}) / 100).",
            f"Credit a one-time {delay_credit}-cent delay credit to balance_cents for every active customer who has at least one PENDING order on any of those top {top_k} SKUs (once per customer even if they have multiple orders).",
            f"Log each replenished SKU in audit_log with entity_type = 'product', entity_id = sku, action = 'SURGE_RESTOCK', reason = '{reason}'.",
            "Report sku, stock, price_cents, and active_demand_qty for all non-discontinued SKUs ordered by active_demand_qty DESC, stock ASC, sku ASC.",
        ]
        ticket = (
            f"Replenish and surge-reprice the top {top_k} highest-demand low-stock SKUs (stock < {restock_thresh}, "
            f"active PENDING+SHIPPED demand, tie-broken by stock ASC, sku ASC): add {restock_units} stock, raise price by {markup_pct}%, "
            f"grant a {delay_credit}-cent delay credit once per affected active PENDING customer, audit with reason '{reason}', "
            f"and report updated non-discontinued SKU stock and demand."
        )
        reasoning = (
            f"I log SURGE_RESTOCK audit entries and grant the one-time {delay_credit}-cent delay credit to affected active PENDING "
            f"customers before increasing stock on the top {top_k} low-stock SKUs (ranked by active PENDING+SHIPPED qty DESC, stock ASC, sku ASC). "
            f"Finally I report post-update stock, price_cents, and active demand for all non-discontinued SKUs."
        )
        return _wrap_task(
            task_id=task_id,
            split=split,
            tier=3,
            template_id="ecom_t3_top_sku_restock_and_reprice",
            policies=policies,
            ticket=ticket,
            report_columns=["sku", "stock", "price_cents", "active_demand_qty"],
            databases=databases,
            invariants=invariants,
            gold_plan=WorkflowPlan(mutations=mutations, report_query=report_query),
            gold_reasoning=reasoning,
            mutates_audit=True,
        )

    return build_verified_task(build, audit_table="audit_log")


TIER_TEMPLATES: dict[int, list[Callable[[random.Random, str, str], TaskSpec]]] = {
    1: [
        _gen_t1_active_spend_analytics,
        _gen_t1_category_stock_risk,
        _gen_t1_category_markdown,
        _gen_t1_loyalty_credit,
    ],
    2: [
        _gen_t2_stale_order_cancel_refund,
        _gen_t2_discontinued_backorder_refund,
        _gen_t2_order_dispatch,
        _gen_t2_dormant_customer_cleanup,
    ],
    3: [
        _gen_t3_vip_tier_upgrade_and_rebate,
        _gen_t3_budget_capped_order_settlement,
        _gen_t3_clearance_sunset_and_refund,
        _gen_t3_top_sku_restock_and_reprice,
    ],
}


def generate_tasks(
    tier: int,
    count: int,
    rng: random.Random,
    split: str,
    id_prefix: str,
) -> list[TaskSpec]:
    """Generate `count` deterministic, locally verified ecommerce_ops tasks for `tier`."""
    if tier not in TIER_TEMPLATES:
        raise ValueError(f"Unsupported tier {tier}; expected one of {sorted(TIER_TEMPLATES)}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")

    templates = TIER_TEMPLATES[tier]
    tasks: list[TaskSpec] = []
    for idx in range(count):
        template_fn = templates[idx % len(templates)]
        task_id = f"{id_prefix}_{idx:04d}"
        tasks.append(template_fn(rng, task_id, split))
    return tasks


__all__ = [
    "DOMAIN_NAME",
    "IS_OOD",
    "SCHEMA_SQL",
    "TIER_TEMPLATES",
    "generate_tasks",
]
