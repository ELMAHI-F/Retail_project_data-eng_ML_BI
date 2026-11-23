
with items as (

    -- Aggregate products belonging to each order
    select
        i.order_id,

        sum(i.price) as price,
        sum(i.freight_value) as freight,
        count(*) as n_items,
        sum(p.product_weight_g) as weight_g,

        count(distinct i.seller_id) as n_sellers,
        count(distinct p.category) as n_categories,

        mode() within group (
            order by p.category
        ) as main_category

    from {{ ref('stg_order_items') }} i

    join {{ ref('stg_products') }} p
        on i.product_id = p.product_id

    group by i.order_id

),

-- One row per order and seller
seller_order as (

    select distinct
        i.order_id,
        i.seller_id,
        s.seller_state

    from {{ ref('stg_order_items') }} i

    join {{ ref('stg_sellers') }} s
        on i.seller_id = s.seller_id

),

-- Order-level seller geography
seller_geo as (

    select
        so.order_id,

        count(distinct so.seller_id) as n_sellers,

        count(distinct so.seller_state)
            as seller_state_count,

        mode() within group (
            order by so.seller_state
        ) as main_seller_state,

        avg(
            case
                when so.seller_state = c.customer_state
                then 1.0
                else 0.0
            end
        ) as same_state_seller_ratio

    from seller_order so

    join {{ ref('stg_orders') }} o
        on so.order_id = o.order_id

    join {{ ref('stg_customers') }} c
        on o.customer_id = c.customer_id

    group by
        so.order_id,
        c.customer_state

),

-- Historical seller performance
-- Only previously completed deliveries are considered
seller_history as (

    select
        current_so.order_id,
        current_so.seller_id,

        count(previous_f.order_id)
            as seller_history_orders,

        avg(previous_f.is_late::numeric)
            as seller_late_rate,

        avg(previous_f.delivery_days)
            as seller_avg_delivery_days

    from seller_order current_so

    join {{ ref('stg_orders') }} current_o
        on current_so.order_id = current_o.order_id

    left join seller_order previous_so
        on current_so.seller_id = previous_so.seller_id
       and previous_so.order_id <> current_so.order_id

    left join {{ ref('stg_orders') }} previous_o
        on previous_so.order_id = previous_o.order_id
       and previous_o.delivered_at < current_o.purchased_at
       and previous_o.order_status = 'delivered'
       and previous_o.has_valid_dates

    -- IMPORTANT: join through previous_o, not previous_so
    left join {{ ref('fct_orders') }} previous_f
        on previous_o.order_id = previous_f.order_id
       and previous_f.is_late is not null

    where current_o.purchased_at is not null

    group by
        current_so.order_id,
        current_so.seller_id

),

-- Aggregate seller history to order level
order_seller_history as (

    select
        order_id,

        avg(seller_late_rate)
            as seller_late_rate_avg,

        max(seller_late_rate)
            as seller_late_rate_max,

        avg(seller_avg_delivery_days)
            as seller_avg_delivery_days,

        avg(seller_history_orders::numeric)
            as seller_history_orders_avg

    from seller_history

    group by order_id

),

-- One row per order and product category
category_order as (

    select distinct
        i.order_id,
        p.category

    from {{ ref('stg_order_items') }} i

    join {{ ref('stg_products') }} p
        on i.product_id = p.product_id

    where p.category is not null

),

-- Historical category delivery performance
category_history as (

    select
        current_co.order_id,
        current_co.category,

        count(previous_f.order_id)
            as category_history_orders,

        avg(previous_f.is_late::numeric)
            as category_late_rate,

        avg(previous_f.delivery_days)
            as category_avg_delivery_days

    from category_order current_co

    join {{ ref('stg_orders') }} current_o
        on current_co.order_id = current_o.order_id

    left join category_order previous_co
        on current_co.category = previous_co.category
       and previous_co.order_id <> current_co.order_id

    left join {{ ref('stg_orders') }} previous_o
        on previous_co.order_id = previous_o.order_id
       and previous_o.delivered_at < current_o.purchased_at
       and previous_o.order_status = 'delivered'
       and previous_o.has_valid_dates

    -- IMPORTANT: join through previous_o, not previous_co
    left join {{ ref('fct_orders') }} previous_f
        on previous_o.order_id = previous_f.order_id
       and previous_f.is_late is not null

    where current_o.purchased_at is not null

    group by
        current_co.order_id,
        current_co.category

),

-- Aggregate category history to order level
order_category_history as (

    select
        order_id,

        avg(category_late_rate)
            as category_late_rate_avg,

        max(category_late_rate)
            as category_late_rate_max,

        avg(category_avg_delivery_days)
            as category_avg_delivery_days,

        avg(category_history_orders::numeric)
            as category_history_orders_avg

    from category_history

    group by order_id

)

-- Final ML dataset
select

    o.order_id,

    o.purchased_at::date as order_date,

    extract(isodow from o.purchased_at)::int
        as purchase_dow,

    extract(month from o.purchased_at)::int
        as purchase_month,

    extract(week from o.purchased_at)::int
        as purchase_week,

    (
        o.estimated_delivery_at::date -
        o.purchased_at::date
    ) as estimated_days,

    c.customer_state,

    sg.main_seller_state,

    sg.seller_state_count,

    sg.same_state_seller_ratio,

    it.main_category,

    it.price,
    it.freight,
    it.n_items,
    it.weight_g,

    it.n_sellers,
    it.n_categories,

    it.freight / nullif(it.price, 0)
        as freight_to_price_ratio,

    it.weight_g / nullif(it.n_items, 0)
        as avg_item_weight_g,

    -- Historical seller features
    sh.seller_late_rate_avg,
    sh.seller_late_rate_max,
    sh.seller_avg_delivery_days,
    sh.seller_history_orders_avg,

    -- Historical category features
    ch.category_late_rate_avg,
    ch.category_late_rate_max,
    ch.category_avg_delivery_days,
    ch.category_history_orders_avg,

    -- Target: late if actual delivery date
    -- is later than estimated delivery date
    f.is_late as label_is_late

from {{ ref('stg_orders') }} o

join {{ ref('stg_customers') }} c
    on o.customer_id = c.customer_id

join items it
    on o.order_id = it.order_id

join seller_geo sg
    on o.order_id = sg.order_id

join {{ ref('fct_orders') }} f
    on o.order_id = f.order_id

left join order_seller_history sh
    on o.order_id = sh.order_id

left join order_category_history ch
    on o.order_id = ch.order_id

where o.order_status = 'delivered'
  and o.has_valid_dates
  and f.is_late is not null
