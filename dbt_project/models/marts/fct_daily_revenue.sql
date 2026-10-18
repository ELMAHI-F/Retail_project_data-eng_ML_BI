select
    cast(o.purchased_at as date)                    as order_date,
    count(distinct o.order_id)                      as orders,
    sum(i.price)                                    as revenue,
    sum(i.price) / count(distinct o.order_id)       as avg_order_value
from {{ ref('stg_orders') }} o
join {{ ref('stg_order_items') }} i using (order_id)
where o.order_status = 'delivered'
group by 1
