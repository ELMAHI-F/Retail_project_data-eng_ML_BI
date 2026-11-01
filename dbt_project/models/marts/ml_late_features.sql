with items as (
    select
        i.order_id,
        sum(i.price)            as price,
        sum(i.freight_value)    as freight,
        count(*)                as n_items,
        sum(p.product_weight_g) as weight_g,
        min(i.seller_id)        as seller_id,
        min(p.category)         as category
    from {{ ref('stg_order_items') }} i
    join {{ ref('stg_products') }} p on i.product_id = p.product_id
    group by 1
)
select
    o.order_id,
    o.purchased_at::date                                     as order_date,
    extract(isodow from o.purchased_at)::int                 as purchase_dow,
    extract(month from o.purchased_at)::int                  as purchase_month,
    (o.estimated_delivery_at::date - o.purchased_at::date)   as estimated_days,
    c.customer_state,
    s.seller_state,
    (c.customer_state = s.seller_state)                      as same_state,
    it.price, it.freight, it.n_items, it.weight_g, it.category,
    f.is_late                                                as label_is_late
from {{ ref('stg_orders') }} o
join {{ ref('stg_customers') }} c on o.customer_id = c.customer_id
join items it on o.order_id = it.order_id
join {{ ref('stg_sellers') }} s on it.seller_id = s.seller_id
join {{ ref('fct_orders') }} f on o.order_id = f.order_id
where o.order_status = 'delivered'
  and o.has_valid_dates
  and f.is_late is not null