select
    order_id, customer_id, order_status,
    order_purchase_timestamp       as purchased_at,
    order_delivered_customer_date  as delivered_at,
    order_estimated_delivery_date  as estimated_delivery_at,
    not (
        order_status = 'delivered'
        and (order_delivered_customer_date is null
             or order_delivered_customer_date < order_purchase_timestamp)
    ) as has_valid_dates
from {{ source('raw', 'orders') }}