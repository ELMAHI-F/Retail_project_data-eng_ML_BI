select
    i.order_id, i.order_item_id, i.product_id, i.seller_id, o.customer_id,
    o.purchased_at::date as order_date,
    o.order_status,
    i.price, i.freight_value
from {{ ref('stg_order_items') }} i
join {{ ref('stg_orders') }} o on i.order_id = o.order_id