select
    order_id,
    case when payment_type = 'not_defined' then 'unknown' else payment_type end as payment_type,
    greatest(payment_installments, 1) as payment_installments,
    payment_value
from {{ source('raw', 'order_payments') }}
where payment_value > 0